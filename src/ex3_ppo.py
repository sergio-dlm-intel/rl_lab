from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.optim as optim
from itertools import chain
from collections.abc import Generator

from rl.networks import GaussianActor, ValueNet
from rl.buffers import RolloutBatch


def _grad_norm(module: nn.Module) -> torch.Tensor:
    """
    L2 norm of a module's gradients, matching clip_grad_norm_'s convention.

    Returns a 0-dim CUDA tensor, NOT a float: converting to Python here would
    force a GPU->CPU sync on every minibatch (512 per iteration at the current
    config), which measurably slows training. Callers accumulate the tensors and
    convert once per update. Wall-clock is a reported axis for this project, so
    a diagnostic must not distort it.
    """
    grads = [p.grad for p in module.parameters() if p.grad is not None]
    if not grads:
        return torch.zeros((), device=next(module.parameters()).device)
    return torch.norm(torch.stack([g.detach().norm(2) for g in grads]), 2)


@dataclass
class PPOUpdateStats:
    mean_kl: float
    mean_surrogate_loss: float
    mean_value_loss: float
    mean_entropy: float
    # Pre-clip gradient norms, reported separately for actor and critic. The
    # update clips the two jointly (one clip_grad_norm_ over the chained
    # parameters), so a large critic gradient scales the actor's update down
    # too. Logging both makes that coupling visible instead of silent.
    mean_grad_norm_actor: float = 0.0
    mean_grad_norm_critic: float = 0.0


class PPOAgent:
    """
    Proximal Policy Optimization (PPO) agent for continuous action spaces.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_sizes,
        n_steps: int = 2048,
        mini_batch_size: int = 64,
        n_epochs: int = 10,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        surrogate_loss_coeff: float = 1.0,
        value_loss_coeff: float = 1.0,
        entropy_coeff: float = 0.0,
        clip_ratio: float = 0.2,
        learning_rate: float = 1.0e-3,
        target_kl: float = 0.05,
        max_grad_norm: float = 1.0,
        min_lr: float = 1.0e-5,
        max_lr: float = 1.0e-3,
        device: torch.device = torch.device("cpu"),
        token_spec=None,
    ):
        self.n_steps = n_steps
        self.mini_batch_size = mini_batch_size
        self.n_epochs = n_epochs
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.surrogate_loss_coeff = surrogate_loss_coeff
        self.value_loss_coeff = value_loss_coeff
        self.entropy_coeff = entropy_coeff
        self.clip_ratio = clip_ratio
        self.learning_rate = learning_rate
        self.target_kl = target_kl
        self.max_grad_norm = max_grad_norm
        self.min_lr = min_lr
        self.max_lr = max_lr
        self.device = device

        self.actor = GaussianActor(obs_dim, act_dim, hidden_sizes, token_spec).to(self.device)
        self.critic = ValueNet(obs_dim, hidden_sizes, token_spec).to(self.device)

        # Combined optimizer for actor and critic
        self.optimizer = optim.Adam(
            chain(self.actor.parameters(), self.critic.parameters()),
            lr=self.learning_rate,
        )

    def select_action(self, obs: torch.Tensor):
        """
        Sample an action from the current policy.

        Args:
            obs (torch.Tensor): observation tensor

        Returns:
            action (torch.Tensor): sampled action
            action_clipped (torch.Tensor): action clipped into [-1, 1]
            value (float): critic prediction V(s)
            action_log_prob (float): log pi(a|s)
            action_mu (torch.Tensor): mean of Gaussian policy
            action_std (torch.Tensor): std of Gaussian policy
        """
        with torch.inference_mode():
            # TODO: Sample an action from the actor and compute the
            # corresponding outputs.
            #
            # You should:
            # 1. sample an action with self.actor.act(obs)
            # 2. clip the action into [-1, 1]
            # 3. compute the action log probability
            # 4. read the current policy mean and std
            # 5. compute the state value from the critic
            action = self.actor.act(obs)
            action_clipped = torch.clamp(action, -1.0, 1.0)
            action_log_prob = self.actor.get_actions_log_prob(action)
            action_mu = self.actor.act_inference(obs)
            action_std = torch.exp(self.actor.log_std).expand_as(action_mu)
            value =self.critic(obs)

        return action, action_clipped, value, action_log_prob, action_mu, action_std

    def predict_action(self, obs: torch.Tensor):
        """
        Deterministic action for evaluation.
        """
        action = self.actor.act_inference(obs)
        return torch.clamp(action, -1.0, 1.0)

    def compute_kl_mean(self, old_mu_batch, old_std_batch, mu_batch, std_batch):
        """
        Compute the mean KL divergence between two Gaussian action distributions.

        Args:
            old_mu_batch (torch.Tensor): old policy mean
            old_std_batch (torch.Tensor): old policy std
            mu_batch (torch.Tensor): new policy mean
            std_batch (torch.Tensor): new policy std

        Returns:
            torch.Tensor: scalar mean KL divergence
        """
        # TODO: Implement the KL divergence between two Gaussian action distributions.
        #
        # Hint:
        # For each action dimension:
        #   KL = log(std / old_std)
        #        + (old_std^2 + (old_mu - mu)^2) / (2 * std^2)
        #        - 0.5
        #
        # Then:
        # - sum over action dimensions
        # - average over the mini-batch
        kl_per_dim = torch.log(std_batch / old_std_batch) +  \
            (old_std_batch ** 2 + (old_mu_batch - mu_batch) ** 2) / (2 * std_batch ** 2) - 0.5
        kl_per_sample = kl_per_dim.sum(dim=1)
    
        return kl_per_sample.mean()
        

    def adjust_learning_rate(self, kl, current_lr, min_lr=1e-5, max_lr=1e-3):
        """
        Adjust learning rate according to KL divergence.
        """
        new_lr = current_lr
        if kl > self.target_kl * 2.0:
            new_lr = max(current_lr / 1.5, min_lr)
        elif kl < self.target_kl / 1.5 and kl > 0:
            new_lr = min(current_lr * 1.5, max_lr)
        return new_lr

    def compute_surrogate_loss(self, logp_batch, old_logp_batch, adv_batch):
        """
        Compute the PPO clipped surrogate loss.

        Args:
            logp_batch (torch.Tensor): new log probabilities
            old_logp_batch (torch.Tensor): old log probabilities
            adv_batch (torch.Tensor): advantage estimates

        Returns:
            torch.Tensor: scaled surrogate loss
        """
        # TODO: Implement PPO clipped surrogate objective.
        #
        # Hint:
        # 1. ratio = exp(new_logp - old_logp)
        # 2. clipped_ratio = clamp(ratio, 1 - clip_ratio, 1 + clip_ratio)
        # 3. objective = min(ratio * adv, clipped_ratio * adv)
        # 4. PPO minimizes loss, so use the negative mean objective
        ratio = torch.exp(logp_batch - old_logp_batch)
        clipped_ratio = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio)
        surrogate_loss = - torch.min(ratio * adv_batch, clipped_ratio * adv_batch).mean()
        
        return self.surrogate_loss_coeff * surrogate_loss

    def compute_value_loss(self, val_batch, old_val_batch, ret_batch):
        """
        Compute value loss with clipping.
        """
        # TODO: Implement PPO value loss with clipping.
        #
        # Hint:
        # 1. Compute unclipped value loss: (val - ret)^2
        # 2. Clip value prediction:
        #    old_val + clamp(val - old_val, -clip_ratio, clip_ratio)
        # 3. Compute clipped loss
        # 4. Take max of clipped and unclipped loss
        # 5. Take mean and scale by value_loss_coeff
        value_loss_unclipped = (val_batch - ret_batch) ** 2
        value_clipped = old_val_batch + torch.clamp(val_batch - old_val_batch, -self.clip_ratio, self.clip_ratio)
        value_loss_clipped = (value_clipped - ret_batch) ** 2
        value_loss = torch.max(value_loss_clipped, value_loss_unclipped).mean()
        
        return self.value_loss_coeff * value_loss

    def compute_entropy_loss(self, entropy_batch):
        """
        Compute entropy regularization term.
        """
        # TODO: Implement PPO entropy loss.
        # Hint: PPO maximizes entropy
        return - entropy_batch.mean()

    def mini_batch_generator(self, batch) -> Generator:
        """
        Generate mini-batches of data for PPO update.
        """
        for _ in range(self.n_epochs):
            indices = torch.randperm(
                self.n_steps, requires_grad=False, device=self.device
            )
            for start in range(0, self.n_steps, self.mini_batch_size):
                end = start + self.mini_batch_size
                batch_indices = indices[start:end]
                yield RolloutBatch(
                    obs=batch.obs[batch_indices],
                    act=batch.act[batch_indices],
                    logp=batch.logp[batch_indices],
                    mu=batch.mu[batch_indices],
                    std=batch.std[batch_indices],
                    val=batch.val[batch_indices],
                    ret=batch.ret[batch_indices],
                    adv=batch.adv[batch_indices],
                )

    def update(self, rollout_batch) -> PPOUpdateStats:
        """
        Update PPO actor and critic using a full rollout batch.

        Args:
            rollout_batch: a full batch collected from environment interaction

        Returns:
            PPOUpdateStats: statistics averaged over all mini-batch updates
        """
        mean_kl = 0
        mean_surrogate_loss = 0
        mean_value_loss = 0
        mean_entropy = 0
        # Accumulated on-device; converted to Python floats once, after the loop.
        sum_grad_norm_actor = torch.zeros((), device=self.device)
        sum_grad_norm_critic = torch.zeros((), device=self.device)
        num_updates = 0

        for mini_batch in self.mini_batch_generator(rollout_batch):
            obs_batch = mini_batch.obs
            act_batch = mini_batch.act
            old_logp_batch = mini_batch.logp
            old_mu_batch = mini_batch.mu
            old_std_batch = mini_batch.std
            old_val_batch = mini_batch.val
            ret_batch = mini_batch.ret
            adv_batch = mini_batch.adv

            self.actor.update_distribution(obs_batch)
            logp_batch = self.actor.get_actions_log_prob(act_batch)
            mu_batch = self.actor.action_mean
            std_batch = self.actor.action_std
            val_batch = self.critic(obs_batch)
            entropy_batch = self.actor.entropy

            # TODO: Complete one PPO update step.
            #
            # You should:
            # 1. compute KL divergence between old and new policy
            # 2. adjust the learning rate and update optimizer.param_groups
            # 3. compute surrogate loss
            # 4. compute value loss
            # 5. compute entropy loss
            # 6. sum them into the final loss
            # 7. zero grad, backward, gradient clipping, optimizer step
            kl = self.compute_kl_mean(
                old_mu_batch, 
                old_std_batch, 
                mu_batch, 
                std_batch
            )
            self.learning_rate = self.adjust_learning_rate(
                kl,
                current_lr=self.learning_rate,
                min_lr=self.min_lr,
                max_lr=self.max_lr,
            )
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = self.learning_rate
            surrogate_loss = self.compute_surrogate_loss(
                logp_batch, 
                old_logp_batch, 
                adv_batch
            )
            value_loss = self.compute_value_loss(
                val_batch, 
                old_val_batch, 
                ret_batch
            )
            entropy_loss = self.compute_entropy_loss(entropy_batch)
            loss = surrogate_loss + value_loss + self.entropy_coeff * entropy_loss

            self.optimizer.zero_grad()
            loss.backward()
            # Measure each network's gradient norm before the shared clip, so
            # the two can be compared (diagnostic only; does not alter the update).
            with torch.no_grad():
                sum_grad_norm_actor += _grad_norm(self.actor)
                sum_grad_norm_critic += _grad_norm(self.critic)
            nn.utils.clip_grad_norm_(chain(self.actor.parameters(), self.critic.parameters()), self.max_grad_norm)
            self.optimizer.step()
            # Keep a floor under the policy std. With entropy_coeff = 0 the
            # surrogate loss shrinks log_std monotonically and exploration
            # collapses long before a manipulation task is solved.
            self.actor.clamp_log_std()

            mean_kl += kl.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_value_loss += value_loss.item()
            mean_entropy += entropy_batch.mean().item()
            num_updates += 1

        mean_kl /= num_updates
        mean_surrogate_loss /= num_updates
        mean_value_loss /= num_updates
        mean_entropy /= num_updates
        # The single GPU->CPU sync for both diagnostics, once per update.
        mean_grad_norm_actor = float(sum_grad_norm_actor) / num_updates
        mean_grad_norm_critic = float(sum_grad_norm_critic) / num_updates

        return PPOUpdateStats(
            mean_kl=mean_kl,
            mean_surrogate_loss=mean_surrogate_loss,
            mean_value_loss=mean_value_loss,
            mean_entropy=mean_entropy,
            mean_grad_norm_actor=mean_grad_norm_actor,
            mean_grad_norm_critic=mean_grad_norm_critic,
        )

    def save(self, path, iteration: int = 0) -> None:
        """
        Save model parameters and full training state (optimizer, adaptive
        learning rate, iteration counter) so training can be resumed.
        """
        checkpoint = {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "learning_rate": self.learning_rate,
            "iteration": iteration,
        }
        torch.save(checkpoint, path)

    def load(self, path) -> int:
        """
        Load model parameters and training state.

        Returns the iteration the checkpoint was saved at (0 for checkpoints
        created before iteration tracking existed), so callers can resume
        the training loop from there.
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        # Restore the KL-adaptive learning rate; older checkpoints carry it
        # only inside the optimizer state.
        self.learning_rate = checkpoint.get(
            "learning_rate", self.optimizer.param_groups[0]["lr"]
        )
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.learning_rate
        return int(checkpoint.get("iteration", 0))

    def train_mode(self) -> None:
        """
        Set actor and critic to training mode.
        """
        self.actor.train()
        self.critic.train()

    def eval_mode(self) -> None:
        """
        Set actor and critic to evaluation mode.
        """
        self.actor.eval()
        self.critic.eval()