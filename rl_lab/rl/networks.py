import math
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
from torch.distributions import Normal


# Lower bound on the PPO actor's log_std. With entropy_coeff = 0 nothing opposes
# the surrogate loss shrinking log_std monotonically, and on PickCubeSO100-v1
# every run collapsed to std 0.09-0.17 within ~150 iterations. Under
# pd_joint_delta_pos (a +-0.05 rad joint delta) that leaves ~+-0.005 rad of
# per-step exploration -- far too little to ever discover the multi-joint motion
# that lifts the cube, so training stalled at grasp-and-hold with 0% success.
# Flooring log_std at -1.2 (std >= 0.30) was the change that unblocked it.
PPO_LOG_STD_FLOOR = -1.2


@dataclass(frozen=True)
class TokenSpec:
    """An observation that ends in n_tokens Object tokens of token_dim numbers each, read by TokenMLP."""

    n_tokens: int
    token_dim: int


def build_mlp(
    input_dim: int,
    hidden_sizes: Sequence[int],
    output_dim: int,
    activation=nn.ReLU,
    output_activation=nn.Identity,
) -> nn.Sequential:
    """
    Build a simple MLP.
    """
    layers = []
    prev_dim = input_dim

    for hidden_dim in hidden_sizes:
        layers.append(nn.Linear(prev_dim, hidden_dim))
        layers.append(activation())
        prev_dim = hidden_dim

    layers.append(nn.Linear(prev_dim, output_dim))
    layers.append(output_activation())

    return nn.Sequential(*layers)


class TokenMLP(nn.Module):
    """
    MLP on [state, pooled tokens] for observations laid out as state followed by n_tokens x token_dim.

    Each token is embedded by one linear layer and mixed by self-attention without slot positions, then
    mean-pooled, so the output does not depend on the slot order (SuperDec's slots carry no identity).
    """

    def __init__(self, obs_dim, hidden_sizes, output_dim, n_tokens, token_dim, embed_dim=64, n_layers=2, n_heads=4):
        super().__init__()
        self.n_tokens, self.token_dim = n_tokens, token_dim
        self.state_dim = obs_dim - n_tokens * token_dim
        self.embed = nn.Linear(token_dim, embed_dim)
        layer = nn.TransformerEncoderLayer(
            embed_dim, n_heads, dim_feedforward=2 * embed_dim, dropout=0.0, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = build_mlp(self.state_dim + embed_dim, hidden_sizes, output_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        tokens = obs[..., self.state_dim :].unflatten(-1, (self.n_tokens, self.token_dim))
        pooled = self.encoder(self.embed(tokens)).mean(-2)
        return self.head(torch.cat([obs[..., : self.state_dim], pooled], -1))


def build_net(obs_dim, hidden_sizes, output_dim, token_spec=None, obs_keys=None):
    """
    Plain MLP, or a TokenMLP when the observation ends in Object tokens.

    With obs_keys, obs_dim maps each key of a dict observation to its per-env shape, and the net reads only those
    keys, flattened and concatenated in order (so a token_spec reads the last key).
    """
    if obs_keys is not None:
        input_dim = sum(math.prod(obs_dim[key]) for key in obs_keys)
        return SelectKeys(obs_keys, build_net(input_dim, hidden_sizes, output_dim, token_spec))
    if token_spec is None:
        return build_mlp(obs_dim, hidden_sizes, output_dim)
    if obs_dim <= token_spec.n_tokens * token_spec.token_dim:
        raise ValueError(f"obs_dim {obs_dim} leaves no state before {token_spec}")
    return TokenMLP(obs_dim, hidden_sizes, output_dim, token_spec.n_tokens, token_spec.token_dim)


class SelectKeys(nn.Module):
    """Feeds net the concatenation of the flattened obs[key] for key in keys (bool masks as 0/1)."""

    def __init__(self, keys, net):
        super().__init__()
        self.keys = tuple(keys)
        self.net = net

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.net(torch.cat([obs[key].flatten(1).float() for key in self.keys], -1))


class ValueNet(nn.Module):
    """
    State-value network V(s), used by PPO.
    """

    def __init__(self, obs_dim, hidden_sizes: Sequence[int], token_spec=None, obs_keys=None):
        super().__init__()
        self.net = build_net(obs_dim, hidden_sizes, 1, token_spec, obs_keys)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)


class GaussianActor(nn.Module):
    """
    Gaussian policy for PPO.

    Outputs a Normal distribution with:
        mean = network(obs)
        std  = exp(log_std), where log_std is a learned parameter vector
    """

    @property
    def action_mean(self):
        return self.distribution.mean
    
    @property
    def action_std(self):
        return self.distribution.stddev
    
    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def __init__(self, obs_dim, act_dim: int, hidden_sizes: Sequence[int], token_spec=None, obs_keys=None):
        super().__init__()
        self.mu_net = build_net(obs_dim, hidden_sizes, act_dim, token_spec, obs_keys)
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.0, dtype=torch.float32))
        self.distribution = None

    def forward(self):
        # GaussianActor does not support forward pass
        pass
        
    def update_distribution(self, obs: torch.Tensor):
        mu = self.mu_net(obs)
        std = torch.exp(self.log_std).expand_as(mu)
        self.distribution = Normal(mu, std)

    def act(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Returns:
            action: sampled or deterministic action
            log_prob: log pi(a|s)
        """
        self.update_distribution(obs)
        return self.distribution.sample()

    def get_actions_log_prob(self, action: torch.Tensor) -> torch.Tensor:
        return self.distribution.log_prob(action).sum(dim=-1)

    def act_inference(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mu_net(obs)

    def clamp_log_std(self, floor: float = PPO_LOG_STD_FLOOR) -> None:
        """
        Clamp log_std up to `floor` in-place, keeping a minimum amount of
        exploration alive. Call after each optimizer step. The parameter is set
        *to* the floor rather than clamped inside the forward pass, so it can
        still be pushed back up later if the objective favours a wider policy.
        """
        with torch.no_grad():
            self.log_std.clamp_(min=floor)
