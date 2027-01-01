"""Tests for the BeyondMimic tracking reward and termination (#8).

Seam: tracking_reward() and check_termination() — pure torch functions that
take error tensors and return scalar reward / bool termination.
"""

import torch
import pytest

from rl_lab.mimic.tracking_reward import (
    tracking_reward,
    check_termination,
    W_OBJ_POS, W_OBJ_ORI, W_EE_POS, W_EE_ORI, W_JOINT_POS, W_GRIPPER,
    OBJ_POS_TERM_M, OBJ_ORI_TERM_RAD, EE_POS_TERM_M,
    MAX_OBJ_SLOTS,
)


def _zeros(B=4, A=8, N=MAX_OBJ_SLOTS):
    return dict(
        obj_pos_err=torch.zeros(B, N),
        obj_ori_err=torch.zeros(B, N),
        obj_mask=torch.tensor([[True, True, False]] * B),
        ee_pos_err=torch.zeros(B),
        ee_ori_err=torch.zeros(B),
        joint_pos_err=torch.zeros(B),
        gripper_err=torch.zeros(B),
        action=torch.zeros(B, A),
        prev_action=torch.zeros(B, A),
        joint_pos=torch.zeros(B, 7),
        joint_lo=torch.full((7,), -2.0),
        joint_hi=torch.full((7,), 2.0),
    )


class TestTrackingReward:
    def test_perfect_tracking_gives_one(self):
        kw = _zeros()
        r = tracking_reward(**kw)
        assert r.shape == (4,)
        torch.testing.assert_close(r, torch.ones(4))

    def test_large_error_gives_lower_reward(self):
        kw_good = _zeros()
        kw_bad = _zeros()
        kw_bad["obj_pos_err"][:, 0] = 1.0
        kw_bad["ee_pos_err"][:] = 1.0
        kw_bad["joint_pos_err"][:] = 3.0
        r_good = tracking_reward(**kw_good)
        r_bad = tracking_reward(**kw_bad)
        assert (r_bad < r_good).all()
        assert (r_bad < 0.7).all()

    def test_object_mask_excludes_ghost_slots(self):
        kw = _zeros()
        # Slot 2 is masked out (ghost); give it huge error.
        kw["obj_pos_err"][:, 2] = 100.0
        kw["obj_ori_err"][:, 2] = 100.0
        r = tracking_reward(**kw)
        # Ghost slot should not affect reward.
        torch.testing.assert_close(r, torch.ones(4))

    def test_smoothness_penalty(self):
        kw = _zeros()
        r_smooth = tracking_reward(**kw)
        kw["action"] = torch.ones(4, 8)
        kw["prev_action"] = -torch.ones(4, 8)
        r_rough = tracking_reward(**kw)
        assert (r_rough < r_smooth).all()

    def test_joint_limit_penalty(self):
        kw = _zeros()
        kw["joint_lo"] = torch.full((7,), -1.0)
        kw["joint_hi"] = torch.full((7,), 1.0)
        r_safe = tracking_reward(**kw)
        kw["joint_pos"] = torch.full((4, 7), 0.99)  # near upper limit
        r_near = tracking_reward(**kw)
        assert (r_near < r_safe).all()

    def test_weights_sum_correctly(self):
        total = W_OBJ_POS + W_OBJ_ORI + W_EE_POS + W_EE_ORI + W_JOINT_POS + W_GRIPPER
        assert total == pytest.approx(3.5)


class TestCheckTermination:
    def test_no_error_no_termination(self):
        t = check_termination(
            obj_pos_err=torch.zeros(4, MAX_OBJ_SLOTS),
            obj_ori_err=torch.zeros(4, MAX_OBJ_SLOTS),
            obj_mask=torch.tensor([[True, True, False]] * 4),
            ee_pos_err=torch.zeros(4),
        )
        assert not t.any()

    def test_object_position_over_threshold_terminates(self):
        obj_pos = torch.zeros(4, MAX_OBJ_SLOTS)
        obj_pos[1, 0] = OBJ_POS_TERM_M + 0.01
        t = check_termination(
            obj_pos_err=obj_pos,
            obj_ori_err=torch.zeros(4, MAX_OBJ_SLOTS),
            obj_mask=torch.tensor([[True, True, False]] * 4),
            ee_pos_err=torch.zeros(4),
        )
        assert t[1].item()
        assert not t[0].item()

    def test_object_orientation_over_threshold_terminates(self):
        obj_ori = torch.zeros(4, MAX_OBJ_SLOTS)
        obj_ori[2, 1] = OBJ_ORI_TERM_RAD + 0.01
        t = check_termination(
            obj_pos_err=torch.zeros(4, MAX_OBJ_SLOTS),
            obj_ori_err=obj_ori,
            obj_mask=torch.tensor([[True, True, False]] * 4),
            ee_pos_err=torch.zeros(4),
        )
        assert t[2].item()

    def test_ee_position_over_threshold_terminates(self):
        ee_err = torch.zeros(4)
        ee_err[3] = EE_POS_TERM_M + 0.01
        t = check_termination(
            obj_pos_err=torch.zeros(4, MAX_OBJ_SLOTS),
            obj_ori_err=torch.zeros(4, MAX_OBJ_SLOTS),
            obj_mask=torch.tensor([[True, True, False]] * 4),
            ee_pos_err=ee_err,
        )
        assert t[3].item()

    def test_ghost_slot_error_does_not_terminate(self):
        obj_pos = torch.zeros(4, MAX_OBJ_SLOTS)
        obj_pos[:, 2] = 1.0  # huge error on masked slot
        t = check_termination(
            obj_pos_err=obj_pos,
            obj_ori_err=torch.zeros(4, MAX_OBJ_SLOTS),
            obj_mask=torch.tensor([[True, True, False]] * 4),
            ee_pos_err=torch.zeros(4),
        )
        assert not t.any()
