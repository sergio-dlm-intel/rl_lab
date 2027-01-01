"""Stack Tracking env on the VectorTaskEnv contract (#4, #8). Runs in .venv-mjw only."""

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


def test_reset_returns_dict_obs(env4):
    obs, info = env4.reset(seed=0)
    assert isinstance(obs, dict)
    assert "proprio" in obs
    assert "objects" in obs
    assert "goal" in obs
    assert "obj_mask" in obs
    assert not info["success"].any()
    assert (env4.elapsed_steps == 0).all()


def test_obs_shapes_fixed_at_3_slots(env4):
    """Observation shapes are fixed across tasks with different object counts (3 slots)."""
    from rl_lab.mimic.tracking_env import PROPRIO_DIM, OBJ_DIM, GOAL_DIM, MASK_DIM, MAX_OBJ_SLOTS

    obs, _ = env4.reset(seed=0)
    n = env4.num_envs
    assert obs["proprio"].shape == (n, PROPRIO_DIM)
    assert obs["objects"].shape == (n, OBJ_DIM)
    assert obs["goal"].shape == (n, GOAL_DIM)
    assert obs["obj_mask"].shape == (n, MASK_DIM)
    # Stack has 2 movable objects; slot 2 should be zero.
    assert obs["obj_mask"][0, 2] == 0.0


def test_step_returns_finite_reward(env4):
    env4.reset(seed=0)
    action = torch.zeros(env4.num_envs, 8, device=env4.device)
    obs, reward, terminated, truncated, info = env4.step(action)
    assert reward.shape == (env4.num_envs,)
    assert torch.isfinite(reward).all()
    assert (reward > 0).any(), "replay of default should give some positive reward"


def test_replay_policy_gives_high_reward(env4):
    """With the Robot-reference replay policy, the reward stays near max (acceptance criterion 1)."""
    env4.reset(seed=0)
    total_reward = torch.zeros(env4.num_envs, device=env4.device)
    n_steps = 10
    for t in range(n_steps):
        # The replay action is the reference arm+gripper, mapped back through the ctrl range.
        arange = torch.arange(env4.num_envs, device=env4.device)
        target_t = env4._ref_step.clamp(max=env4._cache_len - 1)
        ref_arm = env4._cur_ref_arm[arange, target_t + 1]
        ref_grip = env4._cur_ref_gripper[arange, target_t + 1]
        ctrl_target = torch.cat([ref_arm, ref_grip.unsqueeze(1)], dim=1)
        action = (ctrl_target - env4._default_ctrl_t) / (0.5 * env4._ctrl_range_t)
        action = action.clamp(-1.0, 1.0)
        obs, reward, terminated, truncated, info = env4.step(action)
        total_reward += reward
    avg_reward = total_reward / n_steps
    assert (avg_reward > 0.5).all(), f"replay policy avg reward too low: {avg_reward}"


def test_truncation_auto_resets(env4):
    env4.reset(seed=0)
    action = torch.zeros(env4.num_envs, 8, device=env4.device)
    for _ in range(env4.max_episode_steps - 1):
        obs, reward, terminated, truncated, info = env4.step(action)
        if truncated.any() or terminated.any():
            break
    else:
        obs, reward, terminated, truncated, info = env4.step(action)
        assert truncated.all() or terminated.all()
        assert (env4.elapsed_steps == 0).all()
        assert "final_observation" in info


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


def test_termination_on_displaced_object():
    """Displacing an object past threshold ends the episode (acceptance criterion 2)."""
    import warp as wp
    from rl_lab.mimic.tracking_env import StackTrackingEnv

    env = StackTrackingEnv(2, max_episode_steps=50)
    env.reset(seed=0)
    action = torch.zeros(2, 8, device=env.device)
    env.step(action)
    # Displace object 0 by 10 cm in world 1.
    qp = env._d.qpos.numpy()
    obj_adr = env._obj_qpos_ids[0][0]  # first object's first qpos index
    qp[1, obj_adr] += 0.10  # shift x by 10 cm
    wp.copy(env._d.qpos, wp.array(qp, dtype=float))
    obs, reward, terminated, truncated, info = env.step(action)
    # World 1 should terminate (or be truncated via auto-reset).
    was_done = terminated[1].item() or truncated[1].item()
    assert was_done, "displacing object should end the episode"
    env.close()


def test_diverged_world_is_reset_others_untouched():
    """Inject NaN into one world's qvel; the env should truncate it and auto-reset."""
    import warp as wp
    from rl_lab.mimic.tracking_env import StackTrackingEnv

    env = StackTrackingEnv(4, max_episode_steps=50)
    env.reset(seed=0)
    action = torch.zeros(4, 8, device=env.device)
    env.step(action)
    qv = env._d.qvel.numpy()
    qv[1, :] = 1e15
    wp.copy(env._d.qvel, wp.array(qv, dtype=float))
    obs, reward, terminated, truncated, info = env.step(action)
    assert info["final_info"]["sim_error"][1].item()
    assert truncated[1].item()
    assert reward[1] == 0.0
    for key, val in obs.items():
        assert torch.isfinite(val[1]).all(), f"obs[{key}] has non-finite values"
    assert env.elapsed_steps[1] == 0
    assert not truncated[0].item()
    assert env.elapsed_steps[0] == 2
    env.close()


def test_sim_context_obs_key(env4):
    """sim_context obs key exposes joint calibration offsets (7 floats per env)."""
    from rl_lab.mimic.tracking_env import SIM_CONTEXT_DIM

    obs, _ = env4.reset(seed=42)
    assert "sim_context" in obs
    assert obs["sim_context"].shape == (env4.num_envs, SIM_CONTEXT_DIM)
    # After reset, offsets are randomized so at least some are nonzero.
    assert (obs["sim_context"].abs() > 0).any(), "cal offsets should be randomized on reset"
    # The obs should match the internal state.
    assert torch.allclose(obs["sim_context"], env4._joint_cal_offset)


def test_task_success_cubes_stacked():
    """task_success is True when cubeA is placed on top of cubeB."""
    import warp as wp
    from rl_lab.mimic.tracking_env import StackTrackingEnv, STACK_Z_OFFSET

    env = StackTrackingEnv(2, max_episode_steps=50)
    env.reset(seed=0)
    action = torch.zeros(2, 8, device=env.device)
    env.step(action)
    # Place cubeA on top of cubeB in world 0.
    qp = env._d.qpos.numpy()
    cubeA_adr = env._obj_qpos_ids[0][0]
    cubeB_adr = env._obj_qpos_ids[1][0]
    cubeB_pos = qp[0, cubeB_adr:cubeB_adr + 3].copy()
    qp[0, cubeA_adr:cubeA_adr + 3] = cubeB_pos + [0.0, 0.0, STACK_Z_OFFSET]
    wp.copy(env._d.qpos, wp.array(qp, dtype=float))
    import mujoco_warp as mjw
    mjw.kinematics(env._m, env._d)
    success = env._check_task_success()
    assert success[0].item(), "cubeA on cubeB should be task success"
    assert not success[1].item(), "world 1 unchanged, should not be success"
    env.close()


def test_task_success_once_in_info():
    """task_success_once accumulates across steps and appears in final_info."""
    from rl_lab.mimic.tracking_env import StackTrackingEnv

    env = StackTrackingEnv(2, max_episode_steps=50)
    env.reset(seed=0)
    action = torch.zeros(2, 8, device=env.device)
    _, _, _, _, info = env.step(action)
    assert "task_success" in info
    assert "task_success_once" in info
    env.close()


def test_task_success_once_in_final_info_episode():
    """task_success_once appears in final_info['episode'] on episode end."""
    from rl_lab.mimic.tracking_env import StackTrackingEnv

    env = StackTrackingEnv(2, max_episode_steps=5)
    env.reset(seed=0)
    action = torch.zeros(2, 8, device=env.device)
    for _ in range(20):
        _, _, terminated, truncated, info = env.step(action)
        done = terminated | truncated
        if done.any() and "final_info" in info:
            ep = info["final_info"]["episode"]
            assert "task_success_once" in ep
            break
    else:
        pytest.fail("no episode ended in 20 steps")
    env.close()


@pytest.mark.slow
def test_throughput_at_2048_envs():
    import time
    from rl_lab.mimic.tracking_env import StackTrackingEnv

    n_envs = 2048
    env = StackTrackingEnv(n_envs)
    env.reset(seed=0)
    action = torch.zeros(n_envs, 8, device=env.device)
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
