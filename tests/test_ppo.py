"""PPOAgent and VecRolloutBuffer on dict observations; flat observations are covered by the Genesis training runs."""

import pytest
import torch

from rl_lab.rl.buffers import VecRolloutBuffer
from rl_lab.rl.ppo import PPOAgent
from rl_lab.rl.ppo_config import PPOConfig

NUM_ENVS, NUM_STEPS, ACT_DIM = 4, 6, 2
SHAPES = {"policy": (3,), "goal": (2, 4), "mask": (5,), "privileged": (6,)}
CONFIG = PPOConfig(
    env_id="test",
    hidden_sizes=(16,),
    num_envs=NUM_ENVS,
    num_steps=NUM_STEPS,
    mini_batch_size=8,
    n_epochs=2,
    actor_keys=("policy", "goal", "mask"),
    critic_keys=("policy", "goal", "mask", "privileged"),
)


def random_obs(n=NUM_ENVS):
    obs = {key: torch.randn(n, *shape) for key, shape in SHAPES.items()}
    obs["mask"] = torch.rand(n, *SHAPES["mask"]) > 0.5
    return obs


def make_agent():
    torch.manual_seed(0)
    return PPOAgent(CONFIG, SHAPES, ACT_DIM, torch.device("cpu"))


def test_actor_and_critic_read_their_own_keys():
    agent = make_agent()
    obs = random_obs()
    other = dict(obs, privileged=obs["privileged"] + 1.0)
    torch.testing.assert_close(agent.predict_action(obs), agent.predict_action(other))
    assert not torch.allclose(agent.critic(obs), agent.critic(other))

    flipped = dict(obs, mask=~obs["mask"])
    assert not torch.allclose(agent.predict_action(obs), agent.predict_action(flipped))


def test_dict_rollout_is_sampled_with_its_shapes_and_dtypes():
    agent = make_agent()
    buffer = VecRolloutBuffer(ACT_DIM, NUM_STEPS, NUM_ENVS, CONFIG.gamma, CONFIG.gae_lambda, torch.device("cpu"))
    stored = []
    for _ in range(NUM_STEPS):
        obs = random_obs()
        stored.append(obs)
        action, _, value, logp, mu, std = agent.select_action(obs)
        buffer.store(obs=obs, act=action, rew=torch.rand(NUM_ENVS), done=torch.zeros(NUM_ENVS, dtype=torch.bool),
                     val=value, logp=logp, mu=mu, std=std)
    with torch.no_grad():
        buffer.compute_returns(agent.critic(random_obs()))
    batch = buffer.get(torch.device("cpu"))

    n = NUM_STEPS * NUM_ENVS
    for key, shape in SHAPES.items():
        assert batch.obs[key].shape == (n, *shape)
    assert batch.obs["mask"].dtype == torch.bool
    # step-major flattening: row s * num_envs + e is env e at step s
    torch.testing.assert_close(batch.obs["goal"][2 * NUM_ENVS + 1], stored[2]["goal"][1])

    stats = agent.update(batch)
    assert torch.isfinite(torch.tensor([stats.mean_kl, stats.mean_value_loss, stats.mean_surrogate_loss])).all()


def test_dict_observations_need_actor_keys():
    with pytest.raises(ValueError):
        PPOAgent(PPOConfig(env_id="test"), SHAPES, ACT_DIM, torch.device("cpu"))
