"""
The VectorTaskEnv contract (rl_lab/envs/vector_env.py) on an in-memory adapter, plus the frozen evaluate() on top.
The Genesis adapter is checked at the end when Genesis and a GPU are available.
"""

import importlib.util

import pytest
import torch

from rl_lab.envs.vector_env import VectorTaskEnv
from rl_lab.rl.evaluation import evaluate

GOAL = 1.0  # one full push, since the contract clamps actions to [-1, 1]


class LineEnv(VectorTaskEnv):
    """Each env is a point on a line, moved by the action; success at x >= GOAL. diverge[i] makes env i's obs NaN."""

    OBS_DIM = 1

    def __init__(self, num_envs, max_episode_steps=5, ignore_terminations=False):
        super().__init__(num_envs, self.OBS_DIM, 1, torch.device("cpu"), 0.05, max_episode_steps, ignore_terminations)
        self.x = torch.zeros(num_envs)
        self.diverge = torch.zeros(num_envs, dtype=torch.bool)

    def _reset_idx(self, env_idx):
        self.x[env_idx] = 0.1 * torch.rand(self.num_envs, generator=self._rng)[env_idx]
        self.diverge[env_idx] = False

    def _apply_action(self, action):
        self.x += action[:, 0]

    def _evaluate(self, fresh=None, update=True):
        return {"success": self.x >= GOAL, "elapsed_steps": self.elapsed_steps.clone()}

    def _observe(self):
        return torch.where(self.diverge, torch.nan, self.x)[:, None]

    def _reward(self, info):
        return self.x.clone()


def push(n, value=1.0):
    return torch.full((n, 1), value)


def test_reset_returns_first_observation():
    env = LineEnv(4)
    obs, info = env.reset(seed=0)
    assert obs.shape == (4, 1)
    assert not info["success"].any()
    assert (env.elapsed_steps == 0).all()


def test_reset_is_reproducible_from_seed():
    a, b = LineEnv(4), LineEnv(4)
    assert torch.equal(a.reset(seed=7)[0], b.reset(seed=7)[0])


def test_truncation_auto_resets_and_reports_the_finished_episode():
    env = LineEnv(2, max_episode_steps=2)
    env.reset(seed=0)
    env.step(push(2, 0.0))
    obs, reward, terminated, truncated, info = env.step(push(2, 0.5))
    assert truncated.all() and not terminated.any()
    final = info["final_info"]["episode"]
    assert final["episode_len"].tolist() == [2, 2]
    torch.testing.assert_close(info["final_observation"], reward[:, None])  # LineEnv's reward is its position
    assert (env.elapsed_steps == 0).all()
    assert (obs < 0.1).all()  # the new episode's first observation


def test_success_terminates_unless_ignored():
    env = LineEnv(2, max_episode_steps=10)
    env.reset(seed=0)
    _, _, terminated, _, info = env.step(push(2, GOAL))
    assert terminated.all()
    assert info["final_info"]["episode"]["success_once"].all()

    env = LineEnv(2, max_episode_steps=10, ignore_terminations=True)
    env.reset(seed=0)
    _, _, terminated, truncated, info = env.step(push(2, GOAL))
    assert not (terminated | truncated).any()
    assert info["episode"]["success_once"].all() and info["episode"]["success_at_end"].all()


def test_partial_reset_leaves_other_envs_running():
    env = LineEnv(2, max_episode_steps=10)
    env.reset(seed=0)
    env.step(torch.tensor([[GOAL], [0.0]]))
    assert env.elapsed_steps.tolist() == [0, 1]


def test_diverged_env_is_truncated_with_zero_reward_and_last_observation():
    env = LineEnv(2, max_episode_steps=10)
    obs0, _ = env.reset(seed=0)
    env.diverge[1] = True
    _, reward, _, truncated, info = env.step(push(2, 0.5))
    assert truncated.tolist() == [False, True]
    assert info["final_info"]["sim_error"].tolist() == [False, True]
    assert reward[1] == 0.0
    torch.testing.assert_close(info["final_observation"][1], obs0[1])


class PushAgent:
    """Duck-typed agent for evaluate(): always pushes by `step`."""

    def __init__(self, step):
        self.step = step
        self.device = torch.device("cpu")
        self.actor = torch.nn.Module()
        self.actor.log_std = torch.nn.Parameter(torch.full((1,), -20.0))

    def predict_action(self, obs):
        return torch.full_like(obs, self.step)

    def eval_mode(self):
        self.actor.eval()

    def train_mode(self):
        self.actor.train()


def test_evaluate_scores_every_env_equally():
    env = LineEnv(4, max_episode_steps=5)
    result = evaluate(PushAgent(1.0), env, n_episodes=8)
    assert result.n_episodes == 8 and result.success_rate == 1.0
    assert result.deterministic.mean_steps_to_success == 1.0
    assert evaluate(PushAgent(0.1), env, n_episodes=8).success_rate == 0.0


def test_evaluate_rejects_uneven_quota():
    with pytest.raises(ValueError):
        evaluate(PushAgent(1.0), LineEnv(4), n_episodes=6)


class DictLineEnv(LineEnv):
    """LineEnv observed as a dict of mixed shapes: position, a goal history and a bool mask."""

    OBS_DIM = {"policy": (1,), "goal": (3, 1), "mask": (4,)}

    def _observe(self):
        x = super()._observe()
        return {
            "policy": x,
            "goal": (GOAL - x)[:, None, :].expand(-1, 3, -1).clone(),
            "mask": torch.ones(self.num_envs, 4, dtype=torch.bool),
        }


class DictPushAgent(PushAgent):
    def predict_action(self, obs):
        return torch.full_like(obs["policy"], self.step)


def test_dict_observation_space_matches_observations():
    env = DictLineEnv(4)
    obs, _ = env.reset(seed=0)
    assert set(obs) == set(env.single_observation_space.spaces)
    for key, space in env.single_observation_space.spaces.items():
        assert obs[key].shape == (4, *space.shape)


def test_dict_observation_auto_resets_and_reports_the_finished_episode():
    env = DictLineEnv(2, max_episode_steps=2)
    env.reset(seed=0)
    env.step(push(2, 0.0))
    obs, reward, _, truncated, info = env.step(push(2, 0.5))
    assert truncated.all()
    torch.testing.assert_close(info["final_observation"]["policy"], reward[:, None])
    assert info["final_observation"]["mask"].dtype == torch.bool
    assert (obs["policy"] < 0.1).all()


def test_diverged_dict_env_is_truncated_with_its_last_observation():
    env = DictLineEnv(2, max_episode_steps=10)
    obs0, _ = env.reset(seed=0)
    env.diverge[1] = True
    _, reward, _, truncated, info = env.step(push(2, 0.5))
    assert truncated.tolist() == [False, True]
    assert reward[1] == 0.0
    torch.testing.assert_close(info["final_observation"]["goal"][1], obs0["goal"][1])


def test_evaluate_works_with_dict_observations():
    env = DictLineEnv(4, max_episode_steps=5)
    result = evaluate(DictPushAgent(1.0), env, n_episodes=8)
    assert result.n_episodes == 8 and result.success_rate == 1.0
    assert evaluate(DictPushAgent(0.1), env, n_episodes=8).success_rate == 0.0


@pytest.mark.skipif(
    importlib.util.find_spec("genesis") is None or not torch.cuda.is_available(), reason="needs Genesis and a GPU"
)
@pytest.mark.parametrize("task", ["cube", "drill"])
def test_genesis_adapter_follows_the_contract(task):
    from rl_lab.envs.registry import make_env

    env = make_env(task, 4)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (4, *env.single_observation_space.shape)
    action = torch.zeros(4, *env.single_action_space.shape, device=env.device)
    for _ in range(env.max_episode_steps - 1):
        obs, reward, terminated, truncated, info = env.step(action)
        assert torch.isfinite(obs).all() and torch.isfinite(reward).all()
    obs, reward, terminated, truncated, info = env.step(action)
    assert truncated.all()
    assert (info["final_info"]["episode"]["episode_len"] == env.max_episode_steps).all()
    assert (env.elapsed_steps == 0).all()
