"""BeyondMimic-style exponential tracking reward for the Tracking task (#8).

All functions are pure torch, batched over a leading num_envs dimension, and
testable without a simulator.
"""

import torch

from rl_lab.geometry import quat_angle

# Reward term weights from the spec (issue #8).
W_OBJ_POS = 1.0
W_OBJ_ORI = 1.0
W_EE_POS = 0.5
W_EE_ORI = 0.5
W_JOINT_POS = 0.25
W_GRIPPER = 0.25

# Exponential kernel widths (tunable defaults for Stack).
K_OBJ_POS = 40.0   # 1/m
K_OBJ_ORI = 5.0    # 1/rad
K_EE_POS = 40.0    # 1/m
K_EE_ORI = 5.0     # 1/rad
K_JOINT_POS = 5.0  # 1/rad
K_GRIPPER = 100.0  # 1/m

# Penalty coefficients.
P_SMOOTHNESS = 0.1
P_JOINT_LIMITS = 1.0

# Termination thresholds from the spec.
OBJ_POS_TERM_M = 0.05
OBJ_ORI_TERM_RAD = 0.8
EE_POS_TERM_M = 0.15

MAX_OBJ_SLOTS = 3


def _exp_term(error: torch.Tensor, k: float) -> torch.Tensor:
    """exp(-k * error), where error >= 0."""
    return torch.exp(-k * error)


def tracking_reward(
    obj_pos_err: torch.Tensor,    # (B, N_obj)  metres
    obj_ori_err: torch.Tensor,    # (B, N_obj)  radians
    obj_mask: torch.Tensor,       # (B, N_obj)  bool — True for real objects
    ee_pos_err: torch.Tensor,     # (B,)  metres
    ee_ori_err: torch.Tensor,     # (B,)  radians
    joint_pos_err: torch.Tensor,  # (B,)  radians (mean over joints)
    gripper_err: torch.Tensor,    # (B,)  metres
    action: torch.Tensor,         # (B, A)
    prev_action: torch.Tensor,    # (B, A)
    joint_pos: torch.Tensor,      # (B, 7)
    joint_lo: torch.Tensor,       # (7,)
    joint_hi: torch.Tensor,       # (7,)
) -> torch.Tensor:
    """Scalar reward per env, in [penalty, 1]."""
    # Object terms: mean over real objects.
    n_real = obj_mask.float().sum(dim=1).clamp(min=1.0)
    r_obj_pos = (_exp_term(obj_pos_err, K_OBJ_POS) * obj_mask.float()).sum(dim=1) / n_real
    r_obj_ori = (_exp_term(obj_ori_err, K_OBJ_ORI) * obj_mask.float()).sum(dim=1) / n_real

    r_ee_pos = _exp_term(ee_pos_err, K_EE_POS)
    r_ee_ori = _exp_term(ee_ori_err, K_EE_ORI)
    r_joint = _exp_term(joint_pos_err, K_JOINT_POS)
    r_grip = _exp_term(gripper_err, K_GRIPPER)

    total_w = W_OBJ_POS + W_OBJ_ORI + W_EE_POS + W_EE_ORI + W_JOINT_POS + W_GRIPPER
    reward = (
        W_OBJ_POS * r_obj_pos
        + W_OBJ_ORI * r_obj_ori
        + W_EE_POS * r_ee_pos
        + W_EE_ORI * r_ee_ori
        + W_JOINT_POS * r_joint
        + W_GRIPPER * r_grip
    ) / total_w

    # Smoothness penalty.
    smoothness = (action - prev_action).pow(2).mean(dim=1)
    reward = reward - P_SMOOTHNESS * smoothness

    # Joint-limit penalty: penalise proximity to limits.
    margin = 0.05  # rad
    lo_violation = (joint_lo + margin - joint_pos).clamp(min=0.0).pow(2).mean(dim=1)
    hi_violation = (joint_pos - joint_hi + margin).clamp(min=0.0).pow(2).mean(dim=1)
    reward = reward - P_JOINT_LIMITS * (lo_violation + hi_violation)

    return reward


def check_termination(
    obj_pos_err: torch.Tensor,  # (B, N_obj) metres
    obj_ori_err: torch.Tensor,  # (B, N_obj) radians
    obj_mask: torch.Tensor,     # (B, N_obj) bool
    ee_pos_err: torch.Tensor,   # (B,) metres
) -> torch.Tensor:
    """Bool per env: True if the episode should terminate."""
    obj_pos_over = (obj_pos_err > OBJ_POS_TERM_M) & obj_mask
    obj_ori_over = (obj_ori_err > OBJ_ORI_TERM_RAD) & obj_mask
    ee_over = ee_pos_err > EE_POS_TERM_M
    return obj_pos_over.any(dim=1) | obj_ori_over.any(dim=1) | ee_over
