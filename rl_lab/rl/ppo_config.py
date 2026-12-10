"""PPO hyperparameters for the Genesis Franka tasks, keyed by task name (see scripts/train_ppo.py)."""

from dataclasses import dataclass, replace

from rl_lab.rl.networks import TokenSpec


@dataclass(frozen=True)
class PPOConfig:
    env_id: str
    seed: int = 42
    hidden_sizes: tuple[int, ...] = (256, 256, 128)
    num_envs: int = 1024
    num_steps: int = 50  # rollout length per env and iteration
    total_iterations: int = 500
    mini_batch_size: int = 1600
    n_epochs: int = 8
    gamma: float = 0.95
    gae_lambda: float = 0.9
    surrogate_loss_coeff: float = 1.0
    value_loss_coeff: float = 0.5
    entropy_coeff: float = 0.0  # any bonus inflated the std to noise on PickCube (ManiSkill baseline)
    clip_ratio: float = 0.2
    learning_rate: float = 3e-4
    target_kl: float = 0.01  # only feeds the KL-adaptive learning rate, which min_lr == max_lr pins
    min_lr: float = 3e-4
    max_lr: float = 3e-4
    max_grad_norm: float = 0.5
    save_interval: int = 100
    eval_interval: int = 100
    num_eval_envs: int = 128  # DEFAULT_N_EVAL_EPISODES must be a multiple of it (rl_lab.rl.evaluation)
    token_spec: TokenSpec | None = None
    # Dict observations only: the keys each network reads, flattened and concatenated in this order. critic_keys
    # defaults to actor_keys; the critic may add privileged keys the actor never sees.
    actor_keys: tuple[str, ...] | None = None
    critic_keys: tuple[str, ...] | None = None


# Step 2 of docs/2026-10-06_superquadric-grasping-plan.md: Franka PickCube, ground-truth state. Same recipe as the
# frozen ManiSkill SO100 baseline (tag archive/pre-mimic), so only the robot and the simulator changed.
CUBE = PPOConfig(env_id="FrankaPickCube-Genesis")

# Stage S1 of the drill plan: HANDAL drill pick-and-place, 150-step episodes, 45-D state + 16 SuperDec tokens.
DRILL = replace(
    CUBE,
    env_id="FrankaPlaceDrill-Genesis",
    total_iterations=1000,
    eval_interval=50,
    token_spec=TokenSpec(n_tokens=16, token_dim=18),
)

CONFIGS = {"cube": CUBE, "drill": DRILL}
