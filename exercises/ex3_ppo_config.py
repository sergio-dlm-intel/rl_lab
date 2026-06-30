PPO_PARAMETERS = {
    "seed": 42,
    "hidden_sizes": [256, 256, 128],
    "total_iterations": 1500, # 3x more iterations for the harder pick-and-place task
    "n_steps": 2048,
    "mini_batch_size": 512,   # smaller mini-batches for better gradient variance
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
    "save_interval": 100,
}