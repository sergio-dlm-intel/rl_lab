"""
Object perception for ManiSkill PickCubeSO100-v1, packaged as an env wrapper.

The policy keeps the 36-d contract of obs_mode="state"; only the source of the
object slots changes. PPOAgent and rl/evaluation.py see the same interface, so
every configuration is scored by the same protocol. Build envs with `make_env`
so the state and perception configurations differ only there.

The wrapped env runs with obs_mode=OBS_MODE, whose observation carries no object
state. Every reset/step the wrapper:
  1. flattens agent + extra (qpos, qvel, is_grasped, tcp_pose, goal_pos) into the
     23-d proprio/goal block, identical to obs[:, :23] of obs_mode="state";
  2. back-projects the base-camera depth to world points and segments the cube:
       oracle: the simulator's segmentation id of the cube (privileged);
       honest: points above the table plane that are not on the robot, where the
               robot is its own link meshes posed by its link poses
               (forward kinematics of qpos, i.e. proprioception);
  3. appends the object slots: obj_pose (7), tcp_to_obj (3), obj_to_goal (3).
     They are still read from the simulator, so the output equals
     obs_mode="state" bit for bit; a mask-based estimator will replace them.

The intermediates of the last reset/step are kept in `wrapper.perception`.
"""

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from mani_skill.utils import common
from mani_skill.utils.geometry.rotation_conversions import quaternion_to_matrix
from mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper

OBS_MODE = "depth+segmentation"
CAMERA = "base_camera"
STATE_DIM = 36


def make_env(config, num_envs, sim_backend, perception=False, camera_resolution=None, **perception_kwargs):
    """Build PickCubeSO100 with the state contract; `perception` swaps in ObjectPerceptionWrapper."""
    kwargs = dict(
        num_envs=num_envs,
        obs_mode=OBS_MODE if perception else config["obs_mode"],
        control_mode=config["control_mode"],
        reward_mode=config["reward_mode"],
        sim_backend=sim_backend,
    )
    if perception and camera_resolution is not None:
        kwargs["sensor_configs"] = {CAMERA: dict(width=camera_resolution, height=camera_resolution)}
    env = gym.make(config["env_id"], **kwargs)
    if isinstance(env.action_space, gym.spaces.Dict):
        env = FlattenActionSpaceWrapper(env)
    if perception:
        env = ObjectPerceptionWrapper(env, **perception_kwargs)
    return env


def backproject(depth_mm, intrinsic_cv, extrinsic_cv):
    """(B,H,W) int16 depth in mm -> (B,H,W,3) world points, OpenCV camera convention."""
    _, H, W = depth_mm.shape
    device = depth_mm.device
    z = depth_mm.float() / 1000.0
    v, u = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32) + 0.5,
        torch.arange(W, device=device, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    fx, fy = intrinsic_cv[:, 0, 0, None, None], intrinsic_cv[:, 1, 1, None, None]
    cx, cy = intrinsic_cv[:, 0, 2, None, None], intrinsic_cv[:, 1, 2, None, None]
    p_cam = torch.stack([(u - cx) / fx * z, (v - cy) / fy * z, z], dim=-1)
    R, t = extrinsic_cv[:, :, :3], extrinsic_cv[:, :, 3]
    return torch.einsum("bji,bhwj->bhwi", R, p_cam - t[:, None, None, :])


def sample_object_surface(mesh, poses, n, camera_pos=None, seed=0):
    """
    Privileged dense cloud: n area-uniform samples of `mesh` (object frame) posed by
    poses (B,7) [p, wxyz]. With camera_pos (B,3), back-facing samples are dropped (exact
    self-occlusion for convex objects; occlusion by other objects is ignored).
    Returns a list of (n_i, 3) world clouds.
    """
    pts, face = trimesh.sample.sample_surface(mesh, n, seed=seed)
    pts = torch.as_tensor(pts, dtype=torch.float32, device=poses.device)
    normals = torch.as_tensor(mesh.face_normals[face], dtype=torch.float32, device=poses.device)
    R = quaternion_to_matrix(poses[:, 3:])
    world = torch.einsum("bij,nj->bni", R, pts) + poses[:, None, :3]
    if camera_pos is None:
        return list(world)
    facing = ((camera_pos[:, None] - world) * torch.einsum("bij,nj->bni", R, normals)).sum(-1) > 0
    return [w[v] for w, v in zip(world, facing)]


class RobotSelfModel:
    """Per-link surface occupancy grids (link frame), dilated by `margin`."""

    def __init__(self, links, pitch, margin, device):
        self.pitch = pitch
        self.grids = []  # (link index, grid origin, occupancy)
        r = int(np.ceil(margin / pitch))
        for i, link in enumerate(links):
            # Link.get_visual_meshes is broken in mani_skill 3.0.1 (shadows builtin filter).
            meshes = link.generate_mesh(lambda _l, _s: True, "visual")
            if not meshes or meshes[0] is None or len(meshes[0].faces) == 0:
                continue
            mesh = meshes[0]
            n = int(4 * mesh.area / pitch**2) + 1000
            pts, _ = trimesh.sample.sample_surface(mesh, n, seed=0)
            lo = pts.min(0) - (r + 1) * pitch
            idx = np.floor((pts - lo) / pitch).astype(np.int64)
            occ = torch.zeros(tuple(idx.max(0) + r + 2), dtype=torch.float32)
            occ[idx[:, 0], idx[:, 1], idx[:, 2]] = 1.0
            occ = F.max_pool3d(occ[None, None], 2 * r + 1, stride=1, padding=r)[0, 0] > 0
            self.grids.append((i, torch.as_tensor(lo, dtype=torch.float32, device=device), occ.to(device)))

    def contains(self, points, link_poses):
        """points (B,N,3) world, link_poses (B,L,7) [p, wxyz] -> (B,N) bool."""
        hit = torch.zeros(points.shape[:2], dtype=torch.bool, device=points.device)
        for i, lo, occ in self.grids:
            R = quaternion_to_matrix(link_poses[:, i, 3:])
            p_link = torch.einsum("bji,bnj->bni", R, points - link_poses[:, i, None, :3])
            idx = torch.floor((p_link - lo) / self.pitch).long()
            size = torch.tensor(occ.shape, device=points.device)
            inside = ((idx >= 0) & (idx < size)).all(-1)
            idx = torch.minimum(idx.clamp(min=0), size - 1)
            hit |= inside & occ[idx[..., 0], idx[..., 1], idx[..., 2]]
        return hit


class ObjectPerceptionWrapper(gym.Wrapper):
    def __init__(self, env, table_z=0.0, table_margin=0.003, robot_margin=0.004, voxel_pitch=0.002):
        super().__init__(env)
        self.table_z = table_z
        self.table_margin = table_margin
        self.robot_margin = robot_margin
        self.voxel_pitch = voxel_pitch
        # ManiSkillVectorEnv reads these through get_wrapper_attr.
        self.single_observation_space = gym.spaces.Box(-np.inf, np.inf, (STATE_DIM,), np.float32)
        self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, self.unwrapped.num_envs)
        self._self_model = None
        self.perception = {}

    def reset(self, **kwargs):
        raw, info = self.env.reset(**kwargs)
        return self._observe(raw), info

    def step(self, action):
        raw, reward, terminated, truncated, info = self.env.step(action)
        return self._observe(raw), reward, terminated, truncated, info

    def _observe(self, raw):
        u = self.unwrapped
        links = u.agent.robot.links
        if self._self_model is None:
            self._self_model = RobotSelfModel(links, self.voxel_pitch, self.robot_margin, u.device)

        proprio = common.flatten_state_dict({"agent": raw["agent"], "extra": raw["extra"]}, use_torch=True)

        cam, par = raw["sensor_data"][CAMERA], raw["sensor_param"][CAMERA]
        depth = cam["depth"][..., 0]
        seg = cam["segmentation"][..., 0]
        points = backproject(depth, par["intrinsic_cv"], par["extrinsic_cv"])
        valid = depth > 0
        link_poses = torch.stack([link.pose.raw_pose for link in links], dim=1)
        on_robot = self._self_model.contains(points.flatten(1, 2), link_poses).view(depth.shape)
        above_table = points[..., 2] > self.table_z + self.table_margin
        self.perception = dict(
            depth=depth,
            segmentation=seg,
            points=points,
            mask_oracle=valid & (seg == u.cube.per_scene_id[:, None, None]),
            mask_honest=valid & above_table & ~on_robot,
            mask_robot=valid & on_robot,
            link_poses=link_poses,
            intrinsic_cv=par["intrinsic_cv"],
            extrinsic_cv=par["extrinsic_cv"],
        )

        obj = u.cube.pose.raw_pose
        tcp_p = raw["extra"]["tcp_pose"][:, :3]
        goal = raw["extra"]["goal_pos"]
        return torch.cat([proprio, obj, obj[:, :3] - tcp_p, goal - obj[:, :3]], dim=1)
