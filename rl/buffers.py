from dataclasses import dataclass
import torch


@dataclass
class ReplayBatch:
    obs: torch.Tensor
    act: torch.Tensor
    rew: torch.Tensor
    next_obs: torch.Tensor
    done: torch.Tensor


class ReplayBuffer:
    """
    A simple FIFO replay buffer for off-policy algorithms such as SAC.
    """

    def __init__(self, obs_dim: int, act_dim: int, max_size: int, device: torch.device):
        self.obs_buf = torch.zeros((max_size, obs_dim), dtype=torch.float, device=device)
        self.next_obs_buf = torch.zeros((max_size, obs_dim), dtype=torch.float, device=device)
        self.act_buf = torch.zeros((max_size, act_dim), dtype=torch.float, device=device)
        self.rew_buf = torch.zeros(max_size, dtype=torch.float, device=device)
        self.done_buf = torch.zeros(max_size, dtype=torch.float, device=device)

        self.max_size = max_size
        self.ptr = 0
        self.size = 0

    def store(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        rew: float,
        next_obs: torch.Tensor,
        done: bool,
    ) -> None:
        self.obs_buf[self.ptr] = obs
        self.act_buf[self.ptr] = act
        self.rew_buf[self.ptr] = rew
        self.next_obs_buf[self.ptr] = next_obs
        self.done_buf[self.ptr] = float(done)

        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample_batch(self, batch_size: int) -> ReplayBatch:
        idxs = torch.randint(0, self.size, size=[batch_size])

        return ReplayBatch(
            obs=self.obs_buf[idxs],
            act=self.act_buf[idxs],
            rew=self.rew_buf[idxs],
            next_obs=self.next_obs_buf[idxs],
            done=self.done_buf[idxs],
        )


@dataclass
class RolloutBatch:
    obs: torch.Tensor
    act: torch.Tensor
    logp: torch.Tensor
    mu: torch.Tensor
    std: torch.Tensor
    val: torch.Tensor
    ret: torch.Tensor
    adv: torch.Tensor


class RolloutBuffer:
    """
    Rollout buffer for on-policy algorithms such as PPO.
    Stores one rollout of fixed length.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        size: int,
        gamma: float,
        gae_lambda: float,
        device: torch.device,
    ):
        self.obs_buf = torch.zeros((size, obs_dim), dtype=torch.float, device=device)
        self.act_buf = torch.zeros((size, act_dim), dtype=torch.float, device=device)
        self.rew_buf = torch.zeros(size, dtype=torch.float, device=device)
        self.done_buf = torch.zeros(size, dtype=torch.bool, device=device)
        self.val_buf = torch.zeros(size, dtype=torch.float, device=device)
        self.logp_buf = torch.zeros(size, dtype=torch.float, device=device)
        self.mu_buf = torch.zeros((size, act_dim), dtype=torch.float, device=device)
        self.std_buf = torch.zeros((size, act_dim), dtype=torch.float, device=device)

        self.adv_buf = torch.zeros(size, dtype=torch.float, device=device)
        self.ret_buf = torch.zeros(size, dtype=torch.float, device=device)

        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.max_size = size

        self.ptr = 0

    def store(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        rew: float,
        done: bool,
        val: float,
        logp: float,
        mu: torch.Tensor,
        std: torch.Tensor,
    ) -> None:
        if self.ptr >= self.max_size:
            raise ValueError("RolloutBuffer is full. Call get() before storing more data.")

        self.obs_buf[self.ptr] = obs
        self.act_buf[self.ptr] = act
        self.rew_buf[self.ptr] = rew
        self.done_buf[self.ptr] = done
        self.val_buf[self.ptr] = val
        self.logp_buf[self.ptr] = logp
        self.mu_buf[self.ptr] = mu
        self.std_buf[self.ptr] = std
        self.ptr += 1

    def compute_returns(self, last_val: float) -> None:
        """
        Compute GAE-Lambda advantages and rewards-to-go returns for the current trajectory.
        Should be called at the end of a rollout or when an episode ends.
        """
        advantage = 0
        for step in reversed(range(self.max_size)):
            if step == self.max_size - 1:
                next_val = last_val
            else:
                next_val = self.val_buf[step + 1]
            not_terminal = 1.0 - self.done_buf[step].float()
            delta = self.rew_buf[step] + self.gamma * next_val * not_terminal - self.val_buf[step]
            advantage = delta + self.gamma * self.gae_lambda * advantage * not_terminal
            self.adv_buf[step] = advantage
            self.ret_buf[step] = advantage + self.val_buf[step]

        self.adv_buf = (self.adv_buf - self.adv_buf.mean()) / (self.adv_buf.std() + 1e-8)

    def get(self, device: torch.device) -> RolloutBatch:
        """
        Get all data from the buffer. Buffer must be full.
        Advantages are normalized here.
        """
        if self.ptr != self.max_size:
            raise ValueError(
                f"RolloutBuffer must be full before calling get(). "
                f"Current size: {self.ptr}, expected: {self.max_size}"
            )

        batch = RolloutBatch(
            obs=self.obs_buf,
            act=self.act_buf,
            logp=self.logp_buf,
            mu=self.mu_buf,
            std=self.std_buf,
            val=self.val_buf,
            ret=self.ret_buf,
            adv=self.adv_buf,
        )
        # Reset buffer
        self.ptr = 0

        return batch


class VecRolloutBuffer:
    """
    Rollout buffer for on-policy algorithms with vectorized (batched) environments.
    Stores one rollout of fixed length for all environments at once, shaped
    (num_steps, num_envs, ...). get() flattens to (num_steps * num_envs, ...),
    which PPOAgent consumes directly when constructed with
    n_steps = num_steps * num_envs.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        num_steps: int,
        num_envs: int,
        gamma: float,
        gae_lambda: float,
        device: torch.device,
    ):
        self.obs_buf = torch.zeros((num_steps, num_envs, obs_dim), dtype=torch.float, device=device)
        self.act_buf = torch.zeros((num_steps, num_envs, act_dim), dtype=torch.float, device=device)
        self.rew_buf = torch.zeros((num_steps, num_envs), dtype=torch.float, device=device)
        self.done_buf = torch.zeros((num_steps, num_envs), dtype=torch.bool, device=device)
        self.val_buf = torch.zeros((num_steps, num_envs), dtype=torch.float, device=device)
        self.logp_buf = torch.zeros((num_steps, num_envs), dtype=torch.float, device=device)
        self.mu_buf = torch.zeros((num_steps, num_envs, act_dim), dtype=torch.float, device=device)
        self.std_buf = torch.zeros((num_steps, num_envs, act_dim), dtype=torch.float, device=device)

        # Bootstrap values V(s_final) for environments that were auto-reset at a
        # given step (nonzero only at (step, env) entries where an episode was
        # truncated). Used during GAE so a timeout does not zero out the value
        # of the true next state.
        self.final_val_buf = torch.zeros((num_steps, num_envs), dtype=torch.float, device=device)

        self.adv_buf = torch.zeros((num_steps, num_envs), dtype=torch.float, device=device)
        self.ret_buf = torch.zeros((num_steps, num_envs), dtype=torch.float, device=device)

        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.num_steps = num_steps
        self.num_envs = num_envs

        self.ptr = 0

    def store(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        done: torch.Tensor,
        val: torch.Tensor,
        logp: torch.Tensor,
        mu: torch.Tensor,
        std: torch.Tensor,
    ) -> None:
        """Store one transition for all environments at once."""
        if self.ptr >= self.num_steps:
            raise ValueError("VecRolloutBuffer is full. Call get() before storing more data.")

        self.obs_buf[self.ptr] = obs
        self.act_buf[self.ptr] = act
        self.rew_buf[self.ptr] = rew
        self.done_buf[self.ptr] = done
        self.val_buf[self.ptr] = val.view(-1)
        self.logp_buf[self.ptr] = logp.view(-1)
        self.mu_buf[self.ptr] = mu
        self.std_buf[self.ptr] = std
        self.ptr += 1

    def set_final_values(self, env_mask: torch.Tensor, values: torch.Tensor) -> None:
        """
        Register bootstrap values for environments that were auto-reset at the
        step just stored. env_mask is a (num_envs,) bool mask; values are
        V(final_obs) for the masked environments.
        """
        step = self.ptr - 1
        self.final_val_buf[step, env_mask] = values.view(-1)

    def compute_returns(self, last_val: torch.Tensor) -> None:
        """
        Compute GAE-Lambda advantages and returns for all environments.
        last_val: (num_envs,) critic values for the observation after the
        final stored step.
        """
        advantage = torch.zeros(self.num_envs, dtype=torch.float, device=self.rew_buf.device)
        last_val = last_val.view(-1)
        for step in reversed(range(self.num_steps)):
            if step == self.num_steps - 1:
                next_val = last_val
            else:
                next_val = self.val_buf[step + 1]
            not_terminal = 1.0 - self.done_buf[step].float()
            # For auto-reset envs, next_val belongs to the new episode; replace
            # it with the stored bootstrap value of the true final observation
            # (zero for genuine terminations).
            real_next_val = not_terminal * next_val + self.final_val_buf[step]
            delta = self.rew_buf[step] + self.gamma * real_next_val - self.val_buf[step]
            advantage = delta + self.gamma * self.gae_lambda * advantage * not_terminal
            self.adv_buf[step] = advantage
            self.ret_buf[step] = advantage + self.val_buf[step]

        self.adv_buf = (self.adv_buf - self.adv_buf.mean()) / (self.adv_buf.std() + 1e-8)

    def get(self, device: torch.device) -> RolloutBatch:
        """
        Get all data flattened to (num_steps * num_envs, ...). Buffer must be full.
        """
        if self.ptr != self.num_steps:
            raise ValueError(
                f"VecRolloutBuffer must be full before calling get(). "
                f"Current size: {self.ptr}, expected: {self.num_steps}"
            )

        n = self.num_steps * self.num_envs
        batch = RolloutBatch(
            obs=self.obs_buf.reshape(n, -1).to(device),
            act=self.act_buf.reshape(n, -1).to(device),
            logp=self.logp_buf.reshape(n).to(device),
            mu=self.mu_buf.reshape(n, -1).to(device),
            std=self.std_buf.reshape(n, -1).to(device),
            val=self.val_buf.reshape(n).to(device),
            ret=self.ret_buf.reshape(n).to(device),
            adv=self.adv_buf.reshape(n).to(device),
        )
        # Reset buffer
        self.ptr = 0
        self.final_val_buf.zero_()

        return batch