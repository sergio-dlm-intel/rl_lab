PPO_PARAMETERS = {
    "seed": 42,
    "hidden_sizes": [256, 256, 128],
    "total_iterations": 30_000, # 3x more iterations for the harder pick-and-place task
    "n_steps": 512,
    "mini_batch_size": 256,   # smaller mini-batches for better gradient variance
    "n_epochs": 10,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "surrogate_loss_coeff": 1.0,
    "value_loss_coeff": 0.5,  # higher to stabilize value estimates across staged reward
    "entropy_coeff": 0.01,    # more exploration needed to discover the lift phase
    "clip_ratio": 0.2,
    "learning_rate": 3e-4,
    "target_kl": 0.01,
    "max_grad_norm": 0.5,
    "save_interval": 5000,
    "eval_interval": 50,      # evaluate every N iterations
    "eval_episodes": 20,      # fixed-seed placements, comparable across evals
}


# GPU-parallel training on ManiSkill's PickCubeSO100-v1 task.
# Seeded from the official ManiSkill PPO baseline defaults for state-based
# manipulation tasks (num_envs=512, num_steps=50, gamma=0.8, gae_lambda=0.9,
# 4 epochs x 32 minibatches, lr=3e-4, 10M total env steps).
PPO_MANISKILL_PARAMETERS = {
    "seed": 44,
    "env_id": "PickCubeSO100-v1",
    "obs_mode": "state",
    "control_mode": "pd_joint_delta_pos",
    "reward_mode": "normalized_dense",
    "hidden_sizes": [256, 256, 128],
    # v4: aligned to the official ManiSkill PPO recipe for state-based PickCube
    # (num_envs=1024, update_epochs=8, num_minibatches=32, gamma=0.8,
    # gae_lambda=0.9, ent_coef=0, constant lr=3e-4). Prior configs (v1-v3) all
    # plateaued at 0% success (grasp-and-hold); ent_coef>0 kept inflating the
    # policy std instead of contracting toward the transport gradient.
    "num_envs": 1024,
    "num_steps": 50,            # rollout length per env = one full episode
    "total_iterations": 2_500,    # official solves in ~195 iters (10M steps)
    "mini_batch_size": 1600,    # 1024*50 / 32 minibatches
    "n_epochs": 8,
    "gamma": 0.95,               # official default for short 50-step episodes
    "gae_lambda": 0.9,
    "surrogate_loss_coeff": 1.0,
    "value_loss_coeff": 0.5,
    "entropy_coeff": 0.0,        # official uses 0; any bonus inflated std to noise
    "clip_ratio": 0.2,
    "learning_rate": 3e-4,
    "target_kl": 0.01,           # only feeds the (now-pinned) LR controller
    # Constant LR: pin min_lr == max_lr == learning_rate so the KL-adaptive
    # controller cannot change it. The official recipe uses a constant lr=3e-4
    # (anneal_lr=False), not the throttle that froze v1-v3.
    "min_lr": 3e-4,
    "max_lr": 3e-4,
    "max_grad_norm": 0.5,
    # Checkpoint often enough that a run killed early still leaves a usable
    # policy. At 5000 no run ever reached a save, so no checkpoint existed for
    # this config at all. Matched to eval_interval so every evaluated point on
    # the curve has a checkpoint behind it.
    "save_interval": 100,
    "eval_interval": 100,        # evaluate every N iterations
    # Frozen eval protocol (Peldaño 0). DEFAULT_N_EVAL_EPISODES must be a
    # multiple of this: every env contributes an equal quota of episodes, because
    # successful episodes end early and a "first N to finish" sample would
    # over-count them. The protocol's constants live in rl/evaluation.py
    # (EVAL_SEED_BASE, EVAL_ACTION_SEED, DEFAULT_N_EVAL_EPISODES); see PROTOCOL.md.
    "num_eval_envs": 128,       # parallel eval envs
}


# Step 2 of docs/2026-10-06_superquadric-grasping-plan.md: Franka PickCube on
# Genesis (envs/genesis_pick_cube.py), ground-truth state. Same PPO recipe as the
# frozen SO100 baseline above, so only the robot and the simulator change.
PPO_GENESIS_FRANKA_PARAMETERS = {
    "seed": 42,
    "env_id": "FrankaPickCube-Genesis",
    "hidden_sizes": [256, 256, 128],
    "num_envs": 1024,
    "num_steps": 50,
    "total_iterations": 500,  # det success saturates by ~100; the step-2 baseline stops here
    "mini_batch_size": 1600,
    "n_epochs": 8,
    "gamma": 0.95,
    "gae_lambda": 0.9,
    "surrogate_loss_coeff": 1.0,
    "value_loss_coeff": 0.5,
    "entropy_coeff": 0.0,
    "clip_ratio": 0.2,
    "learning_rate": 3e-4,
    "target_kl": 0.01,
    "min_lr": 3e-4,
    "max_lr": 3e-4,
    "max_grad_norm": 0.5,
    "save_interval": 100,
    "eval_interval": 100,
    "num_eval_envs": 128,
}

# Stage S1 of the drill plan: HANDAL drill pick-and-place, 150-step episodes, 45-D state + 16 SuperDec tokens.
PPO_GENESIS_DRILL_PARAMETERS = {
    **PPO_GENESIS_FRANKA_PARAMETERS,
    "env_id": "FrankaPlaceDrill-Genesis",
    "total_iterations": 1000,
    "eval_interval": 50,
    "token_spec": {"n_tokens": 16, "token_dim": 18},
}