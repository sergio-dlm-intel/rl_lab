"""
Training script for DQN on CartPole-v1 with a frozen image encoder.

States are produced by:
  1. Maintaining a sliding window of NUM_FRAMES grayscale frames.
  2. Stacking them into a (NUM_FRAMES, 64, 64) tensor.
  3. Passing through the frozen CartpoleEncoder to get a latent_dim-D embedding.

The agent repeats each action for TIME_STEP environment steps before rendering
the next frame, matching the temporal stride used during encoder pre-training.
"""

import sys
from pathlib import Path
import random
from collections import deque

import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from envs.cartpole_wrapper import CartPoleWrapper
from exercises.ex2_dqn import ReplayBuffer, DQN
from exercises.ex2_dqn_config import DQN_PARAMETERS
from utils.train import CartpoleEncoder

# Path to the trained encoder checkpoint (edit to match your saved file)
ENCODER_PATH = ROOT_DIR / "logs" / "dqn" / "debug" / "best_encoder_0.8523.pt"
LATENT_DIM = 4
IMG_SIZE = (64, 64)   # (W, H) for cv2.resize
NUM_FRAMES = 4        # frames stacked per observation — must match encoder pre-training
TIME_STEP = 2         # action repeat between frames — must match encoder pre-training


def preprocess_frame(frame):
    """Convert an RGB render to a normalised grayscale array of shape (1, H, W)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # match training preprocessing
    gray = cv2.resize(gray, IMG_SIZE)
    return (gray.astype(np.float32) / 127.5 - 1.0)[np.newaxis]  # (1, 64, 64)


def encode_obs(encoder, frame_buffer, device):
    """Stack the frame buffer and encode it to a latent embedding."""
    obs = np.concatenate(list(frame_buffer), axis=0)              # (NUM_FRAMES, 64, 64)
    obs_t = torch.FloatTensor(obs).unsqueeze(0).to(device)        # (1, NUM_FRAMES, 64, 64)
    with torch.no_grad():
        embedding = encoder(obs_t).squeeze(0).cpu().numpy()        # (latent_dim,)
    return embedding


def load_encoder(path, device):
    encoder = CartpoleEncoder(latent_dim=LATENT_DIM, img_channels=NUM_FRAMES)
    encoder.load_state_dict(torch.load(path, map_location=device))
    encoder.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    return encoder


def train_off_policy_agent(env, agent, encoder, num_episodes, replay_buffer,
                           minimal_size, batch_size, device):
    """
    Train an off-policy agent with a replay buffer using encoded image states.
    """
    return_list = []

    for i in range(10):
        print(f"Iteration {i}")

        for i_episode in range(int(num_episodes / 10)):
            episode_return = 0.0

            env.env.reset()
            frame_buffer = deque(
                [np.zeros((1, IMG_SIZE[1], IMG_SIZE[0]), dtype=np.float32)] * NUM_FRAMES,
                maxlen=NUM_FRAMES,
            )
            frame_buffer.append(preprocess_frame(env.env.render()))
            state = encode_obs(encoder, frame_buffer, device)
            done = False

            while not done:
                action = agent.take_action(state)

                # Repeat the action TIME_STEP times, accumulate reward
                step_reward = 0.0
                for _ in range(TIME_STEP):
                    _, reward, done, _ = env.step(action)
                    step_reward += reward
                    if done:
                        break

                frame_buffer.append(preprocess_frame(env.env.render()))
                next_state = encode_obs(encoder, frame_buffer, device)

                replay_buffer.add(state, action, step_reward, next_state, done)
                state = next_state
                episode_return += step_reward

                if replay_buffer.size() > minimal_size:
                    b_s, b_a, b_r, b_ns, b_d = replay_buffer.sample(batch_size)
                    transition_dict = {
                        "states": b_s,
                        "actions": b_a,
                        "rewards": b_r,
                        "next_states": b_ns,
                        "dones": b_d,
                    }
                    agent.update(transition_dict)

            return_list.append(episode_return)

            if (i_episode + 1) % 10 == 0:
                episode_id = int(num_episodes / 10) * i + i_episode + 1
                mean_return = np.mean(return_list[-10:])
                print(f"Episode {episode_id}, Average Return: {mean_return:.3f}")

    return return_list


def main():
    # Hyperparameters
    lr = DQN_PARAMETERS["lr"]
    epsilon = DQN_PARAMETERS["epsilon"]
    target_update = DQN_PARAMETERS["target_update"]
    hidden_dim = DQN_PARAMETERS["hidden_dim"]

    gamma = DQN_PARAMETERS["gamma"]
    num_episodes = DQN_PARAMETERS["num_episodes"]
    buffer_size = DQN_PARAMETERS["buffer_size"]
    minimal_size = DQN_PARAMETERS["minimal_size"]
    batch_size = DQN_PARAMETERS["batch_size"]
    seed = DQN_PARAMETERS["seed"]

    # Random seeds
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU name: {torch.cuda.get_device_name(0)}")

    # Frozen encoder
    print(f"Loading encoder from {ENCODER_PATH}")
    encoder = load_encoder(ENCODER_PATH, device)

    # Environment (rgb_array mode required for rendering)
    env = CartPoleWrapper(seed=seed, render_mode="rgb_array")

    # Replay buffer
    replay_buffer = ReplayBuffer(buffer_size)

    # Agent — state_dim is now the encoder's latent dimension
    agent = DQN(
        state_dim=LATENT_DIM,
        hidden_dim=hidden_dim,
        action_dim=env.action_dim,
        learning_rate=lr,
        gamma=gamma,
        epsilon=epsilon,
        target_update=target_update,
        device=device,
    )

    # Train
    return_list = train_off_policy_agent(
        env=env,
        agent=agent,
        encoder=encoder,
        num_episodes=num_episodes,
        replay_buffer=replay_buffer,
        minimal_size=minimal_size,
        batch_size=batch_size,
        device=device,
    )

    env.close()

    # Logging
    log_dir = ROOT_DIR / "logs" / "dqn"
    model_dir = log_dir / "models"
    result_dir = log_dir / "results"

    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    # Save model
    model_path = model_dir / "dqn_cartpole.pth"
    agent.save(model_path)
    print(f"Model saved to: {model_path}")

    # Plot raw training curve
    episodes_list = list(range(len(return_list)))
    plt.figure()
    plt.plot(episodes_list, return_list)
    plt.xlabel("Episodes")
    plt.ylabel("Returns")
    plt.title("DQN on CartPole-v1 (encoded image states)")

    train_curve_path = result_dir / "dqn_training_curve.png"
    plt.savefig(train_curve_path, bbox_inches="tight")
    plt.close()
    print(f"Training curve saved to: {train_curve_path}")


if __name__ == "__main__":
    main()