import numpy as np

from envs.rotation_utils import (
    quat_mul,
    quat_conjugate,
    quat_normalize,
    rot_mat_to_quat,
)

def reset_robot(default_qpos: np.ndarray) -> np.ndarray:
    """
    Reset robot joint positions around the default configuration with small
    uniform noise in [-0.5, 0.5] for each joint.
    """
    default_qpos = np.asarray(default_qpos, dtype=np.float64)
    noise = np.random.uniform(-0.5, 0.5, size=default_qpos.shape)
    return default_qpos + noise


def reset_object_position(base_pos: np.ndarray) -> np.ndarray:
    """
    Sample a random object position on the floor within the robot's workspace.
    Z is fixed at 0.02 (box half-height) so the object rests flush on the floor.
    """
    base_pos = np.asarray(base_pos, dtype=np.float64)
    xy = np.random.uniform(
        low=np.array([0.15, -0.15]),
        high=np.array([0.35,  0.15]),
    )
    return np.array([base_pos[0] + xy[0], base_pos[1] + xy[1], 0.02])


def reset_goal_position(base_pos: np.ndarray, object_pos: np.ndarray, min_dist: float = 0.10) -> np.ndarray:
    """
    Sample a random goal position on the floor, at least min_dist (XY) from the object.
    Z is fixed at 0.02 (cube resting center height) so obj_to_goal_dist can reach ~0
    when the cube is placed; a floor-level goal keeps a placed cube 0.019 m away.
    Uses rejection sampling; falls back to a fixed offset if all samples fail.
    """
    base_pos = np.asarray(base_pos, dtype=np.float64)
    for _ in range(50):
        xy = np.random.uniform(
            low=np.array([0.15, -0.15]),
            high=np.array([0.35,  0.15]),
        )
        goal_pos = np.array([base_pos[0] + xy[0], base_pos[1] + xy[1], _TABLE_Z])
        if np.linalg.norm(goal_pos[:2] - object_pos[:2]) >= min_dist:
            return goal_pos
    return np.array([base_pos[0] + 0.35, base_pos[1] - 0.15, _TABLE_Z])


def process_action(action: np.ndarray, jnt_range: np.ndarray) -> np.ndarray:
    """
    Map normalized action in [-1, 1] linearly to the physical joint range.
    """
    action = np.asarray(action, dtype=np.float64)
    jnt_range = np.asarray(jnt_range, dtype=np.float64)
    action = np.clip(action, -1.0, 1.0)
    low = jnt_range[:, 0]
    high = jnt_range[:, 1]
    return (action + 1.0) * 0.5 * (high - low) + low


_TABLE_Z     = 0.02  # object resting height (box half-size)
_LIFT_HEIGHT = 0.04  # metres above floor to consider object clearly lifted
_SUCCESS_DIST = 0.025


def compute_reward(
    ee_to_obj_dist: float,
    obj_to_goal_dist: float,
    obj_z: float,
    q_vel: np.ndarray,
    grasp_score: float,
) -> float:
    """
    Staged reward with strict dominance: each stage's floor exceeds the previous
    stage's ceiling, so progressing is always more profitable than camping.
    Per-step ceilings: hover 0.1 -> touch 0.4 -> hold+lift 0.9 -> carry ~1.9
    -> placed ~5.2.

    grasp_score in {0.0, 0.5, 1.0}: fraction of jaw sides (fixed/moving) currently
    in contact with the object. holding requires both jaws — a real pinch, not a
    one-finger push. Lift and transport only pay while the object is held, so the
    agent can't get paid for flicking or wedging the cube.
    """
    lifted  = obj_z > _LIFT_HEIGHT
    holding = grasp_score >= 1.0

    # Stage 1 — reach: breadcrumb only, ceiling 0.1
    reward = 0.1 * (1.0 - np.tanh(10.0 * ee_to_obj_dist))

    # Stage 2 — grasp: both pads = 0.3 > reach ceiling
    reward += 0.3 * grasp_score

    # Stage 3 — lift: binary bonus once clearly off the floor while held.
    # Binary (not proportional to height) so lowering the cube over the goal
    # to place it does not cost reward.
    if holding and lifted:
        reward += 0.5

    # Stage 4 — transport: dense while holding, coarse + fine kernels, ceiling 1.0
    if holding:
        reward += 0.7 * (1.0 - np.tanh(3.0 * obj_to_goal_dist))
        reward += 0.3 * (1.0 - np.tanh(15.0 * obj_to_goal_dist))

    # Stage 5 — success: dominates everything and keeps paying every step,
    # so placing the cube and staying put is the best remaining policy
    if obj_to_goal_dist < _SUCCESS_DIST:
        reward += 5.0

    reward -= 0.01 * float(np.max(np.square(q_vel[:6])))
    return float(reward)


def get_obs(
    qpos: np.ndarray,
    ee_pos_w: np.ndarray,
    ee_rot_w: np.ndarray,
    base_pos_w: np.ndarray,
    base_rot_w: np.ndarray,
    obj_pos_w: np.ndarray,
    goal_pos_w: np.ndarray,
    grasp_score: float,
) -> np.ndarray:
    """
    Build observation vector in the robot base frame.

    Observation layout (26D):
        qpos          [6]  joint positions (includes gripper jaw)
        ee_pos_base   [3]  end-effector position in base frame
        ee_quat_base  [4]  end-effector orientation in base frame
        obj_pos_base  [3]  object position in base frame
        ee_to_obj     [3]  object - ee  (approach vector)
        goal_pos_base [3]  placement goal position in base frame
        obj_to_goal   [3]  goal - object  (placement vector)
        grasp_score   [1]  fraction of jaw sides in contact with the object
    """
    qpos = np.asarray(qpos[:6], dtype=np.float64)
    ee_pos_w = np.asarray(ee_pos_w, dtype=np.float64)
    ee_rot_w = np.asarray(ee_rot_w, dtype=np.float64)
    base_pos_w = np.asarray(base_pos_w, dtype=np.float64)
    base_rot_w = np.asarray(base_rot_w, dtype=np.float64)
    obj_pos_w = np.asarray(obj_pos_w, dtype=np.float64)
    goal_pos_w = np.asarray(goal_pos_w, dtype=np.float64)

    R = base_rot_w.T  # world-to-base rotation

    ee_pos_base = R @ (ee_pos_w - base_pos_w)

    base_quat_w = rot_mat_to_quat(base_rot_w)
    ee_quat_w = rot_mat_to_quat(ee_rot_w)
    ee_quat_base = quat_normalize(quat_mul(quat_conjugate(base_quat_w), ee_quat_w))

    obj_pos_base  = R @ (obj_pos_w  - base_pos_w)
    goal_pos_base = R @ (goal_pos_w - base_pos_w)

    ee_to_obj   = obj_pos_base  - ee_pos_base
    obj_to_goal = goal_pos_base - obj_pos_base

    obs = np.concatenate([
        qpos,
        ee_pos_base,
        ee_quat_base,
        obj_pos_base,
        ee_to_obj,
        goal_pos_base,
        obj_to_goal,
        np.array([grasp_score], dtype=np.float64),
    ])
    return obs.astype(np.float32)
