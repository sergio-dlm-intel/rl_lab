"""Stack Tracking env on the VectorTaskEnv contract (#4). Runs in .venv-mjw only."""

import importlib.util

import pytest
import torch

mjw = pytest.importorskip("mujoco_warp")


@pytest.fixture(scope="module")
def env4():
    from rl_lab.mimic.tracking_env import StackTrackingEnv

    env = StackTrackingEnv(4)
    yield env
    env.close()


def test_reset_returns_correct_shapes(env4):
    obs, info = env4.reset(seed=0)
    n, d = env4.num_envs, env4.single_observation_space.shape[0]
    assert obs.shape == (n, d)
    assert not info["success"].any()
    assert (env4.elapsed_steps == 0).all()


def test_step_returns_correct_shapes(env4):
    env4.reset(seed=0)
    action = torch.zeros(env4.num_envs, 8, device=env4.device)
    obs, reward, terminated, truncated, info = env4.step(action)
    assert obs.shape[0] == env4.num_envs
    assert reward.shape == (env4.num_envs,)
    assert terminated.shape == (env4.num_envs,)
    assert torch.isfinite(obs).all()
    assert torch.isfinite(reward).all()


def test_truncation_auto_resets(env4):
    env4.reset(seed=0)
    action = torch.zeros(env4.num_envs, 8, device=env4.device)
    for _ in range(env4.max_episode_steps - 1):
        obs, reward, terminated, truncated, info = env4.step(action)
        assert not truncated.any()
    obs, reward, terminated, truncated, info = env4.step(action)
    assert truncated.all()
    assert (env4.elapsed_steps == 0).all()
    assert "final_observation" in info
    final_ep = info["final_info"]["episode"]
    assert (final_ep["episode_len"] == env4.max_episode_steps).all()


def test_partial_reset_leaves_other_envs(env4):
    env4.reset(seed=0)
    action = torch.zeros(env4.num_envs, 8, device=env4.device)
    env4.step(action)
    env4.step(action)
    env4.reset(options={"env_idx": torch.tensor([0, 2])})
    assert env4.elapsed_steps[0] == 0
    assert env4.elapsed_steps[1] == 2
    assert env4.elapsed_steps[2] == 0
    assert env4.elapsed_steps[3] == 2


def test_diverged_world_is_reset_others_untouched():
    """Inject NaN into one world's qvel; the env should truncate it and auto-reset, leaving others running."""
    import warp as wp
    from rl_lab.mimic.tracking_env import StackTrackingEnv

    env = StackTrackingEnv(4, max_episode_steps=50)
    env.reset(seed=0)
    action = torch.zeros(4, 8, device=env.device)
    env.step(action)
    # Poison world 1's velocity so it diverges on the next step.
    qv = env._d.qvel.numpy()
    qv[1, :] = 1e15
    wp.copy(env._d.qvel, wp.array(qv, dtype=float))
    obs, reward, terminated, truncated, info = env.step(action)
    # World 1 must be truncated as a sim error; its reward is 0 and obs is finite.
    assert info["final_info"]["sim_error"][1].item()
    assert truncated[1].item()
    assert reward[1] == 0.0
    assert torch.isfinite(obs[1]).all()
    assert env.elapsed_steps[1] == 0  # auto-reset happened
    # Other worlds are still running.
    assert not truncated[0].item()
    assert env.elapsed_steps[0] == 2
    assert not truncated[3].item()
    assert env.elapsed_steps[3] == 2
    env.close()


@pytest.mark.slow
def test_throughput_at_2048_envs():
    import time
    from rl_lab.mimic.tracking_env import StackTrackingEnv

    n_envs = 2048
    env = StackTrackingEnv(n_envs)
    env.reset(seed=0)
    action = torch.zeros(n_envs, 8, device=env.device)
    # Warmup
    for _ in range(10):
        env.step(action)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_steps = 200
    for _ in range(n_steps):
        env.step(action)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    throughput = n_steps * n_envs / dt
    print(f"\nThroughput: {throughput:.0f} env-steps/s ({n_steps} steps x {n_envs} envs in {dt:.2f}s)")
    assert throughput >= 100_000, f"throughput {throughput:.0f} < 100k"
    env.close()
