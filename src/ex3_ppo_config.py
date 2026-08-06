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
    "seed": 42,
    "env_id": "PickCubeSO100-v1",
    "obs_mode": "state",
    "control_mode": "pd_joint_delta_pos",
    "reward_mode": "normalized_dense",
    "hidden_sizes": [256, 256, 128],
    "num_envs": 512,
    "num_steps": 50,            # rollout length per env = one full episode
    "total_iterations": 30000,    # 400 * 512 * 50 = 10.24M env steps
    "mini_batch_size": 800,     # 512*50 / 32 minibatches
    "n_epochs": 4,
    "gamma": 0.8,               # short 50-step episodes; baseline value
    "gae_lambda": 0.9,
    "surrogate_loss_coeff": 1.0,
    "value_loss_coeff": 0.5,
    "entropy_coeff": 0.01,       # dense staged reward; no entropy bonus needed
    "clip_ratio": 0.2,
    "learning_rate": 3e-4,
    "target_kl": 0.01,           # drives the agent's KL-adaptive learning rate
    "max_grad_norm": 0.5,
    "save_interval": 6000,
    "eval_interval": 25,        # evaluate every N iterations
    "num_eval_envs": 8,         # parallel eval envs, one episode each
}