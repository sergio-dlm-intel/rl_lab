import sys, os 
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))
debug_path = f"{ROOT_DIR}/logs/dqn/debug"
dataset_path = "/media/jbhayet/Data/datasets/croco-experiments"

import numpy as np
import cv2
from tqdm import tqdm
from envs.cartpole_wrapper import CartPoleWrapper

env = CartPoleWrapper(render_mode="rgb_array")
env.reset()

def get_true_latents(env):
    # Direct access to internal simulator state
    x, x_dot, theta, theta_dot = env.env.unwrapped.state
    return np.array([x, x_dot, theta, theta_dot])

def set_state(env, state):
    env.env.unwrapped.state = state
    return env.env.render()

def collect_normalization_stats(env, n_samples=10000):
    states = []
    obs = env.reset()
    for _ in range(n_samples):
        action = env.sample_action()
        obs, _, done, _ = env.step(action)
        states.append(get_true_latents(env))
        if done:
            env.reset()
    states = np.array(states)
    return states.mean(axis=0), states.std(axis=0)

def normalize_latent(z, mu, sigma):
    return (z - mu) / sigma

def denormalize_latent(z_norm, mu, sigma):
    return z_norm * sigma + mu

def _rollout_branch(env, start_state, action, num_frames, time_step, mu, sigma):
    """Render a temporal window from start_state, stepping with the given action."""
    env.env.unwrapped.state = start_state
    frames, latents = [], []
    for _ in range(num_frames):
        frames.append(env.env.render())
        latents.append(
            normalize_latent(env.env.unwrapped.state.copy(), mu, sigma)
        )
        for _ in range(time_step):
            env.env.step(action)
    return frames, latents


def generate_temporal_ou_pair(env, rho, mu, sigma, img_size=(64, 64), debug=False, num_frames=4, time_step=2):
    # Same random action for both branches — keeps marginals isotropic
    action = env.env.action_space.sample()

    # Sample correlated latent pair via OU transition
    z = np.random.randn(4)
    z_prime = rho * z + np.sqrt(1 - rho**2) * np.random.randn(4)

    z_world = clip_to_valid_range(denormalize_latent(z, mu, sigma))
    z_prime_world = clip_to_valid_range(denormalize_latent(z_prime, mu, sigma))

    obs, latents = _rollout_branch(env, z_world, action, num_frames, time_step, mu, sigma)
    obs_prime, latents_prime = _rollout_branch(env, z_prime_world, action, num_frames, time_step, mu, sigma)

    if debug:
        os.makedirs(debug_path, exist_ok=True)
        grid = np.vstack([np.hstack(obs), np.hstack(obs_prime)])
        cv2.imwrite(f"{debug_path}/debug_pair.png", grid)
        print(f"Debug grid saved to {debug_path}/debug_pair.png")

    x = np.concatenate([preprocess_image(f, img_size) for f in obs], axis=0)
    x_prime = np.concatenate([preprocess_image(f, img_size) for f in obs_prime], axis=0)
    l = np.concatenate(latents, axis=0)
    l_prime = np.concatenate(latents_prime, axis=0)

    return x, x_prime, l, l_prime

def clip_to_valid_range(z_world):
    # CartPole valid ranges
    z_world[0] = np.clip(z_world[0], -2.4, 2.4)   # cart position
    z_world[1] = np.clip(z_world[1], -3.0, 3.0)   # cart velocity  
    z_world[2] = np.clip(z_world[2], -0.3, 0.3)   # pole angle
    z_world[3] = np.clip(z_world[3], -3.0, 3.0)   # pole angular velocity
    return z_world

def preprocess_image(img, size):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, size)
    img = img.astype(np.float32) / 127.5 - 1.0
    return img[np.newaxis]  # (1, H, W)

def generate_dataset(env, n_pairs, rho, mu, sigma, num_frames, time_step, mode="train"):
    observations = []
    observations_prime = []
    latents = []
    latents_prime = []
    
    for _ in tqdm(range(n_pairs), desc="Generating dataset"):
        x, x_prime, z, z_prime = generate_temporal_ou_pair(
            env, rho, mu, sigma, num_frames=num_frames, time_step=time_step
        )
        observations.append(x)
        observations_prime.append(x_prime)
        latents.append(z)
        latents_prime.append(z_prime)
    
    # write the dataset to a folder     
    os.makedirs(dataset_path, exist_ok=True)
    np.savez(
        f"{dataset_path}/{mode}_dataset_cartpole.npz", 
        observations=observations, 
        observations_prime=observations_prime, 
        latents=latents, latents_prime=latents_prime
    )
    return f"{dataset_path}/{mode}_dataset_cartpole.npz"

if __name__ == "__main__":
    mu, sigma = collect_normalization_stats(env)
    # generate_temporal_ou_pair(env, rho=0.2, mu=mu, sigma=sigma, debug=True, num_frames=4, time_step=2)
    dataset = generate_dataset(
        env, 
        n_pairs=100000, 
        rho=0.3, 
        mu=mu, 
        sigma=sigma, 
        num_frames=2,
        time_step=1,
        mode="train"
    )
    dataset_val = generate_dataset(
        env, 
        n_pairs=10000, 
        rho=0.3, 
        mu=mu, 
        sigma=sigma, 
        num_frames=2,
        time_step=1,
        mode="val"
    )
    env.close()
    print(f"[DATA GENERATION] dataset saved to: {dataset} | {dataset_val}")