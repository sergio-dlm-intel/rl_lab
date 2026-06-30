import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import argparse

dataset_path = "/media/jbhayet/Data/datasets/croco-experiments/train_dataset_cartpole.npz"

DIM_NAMES = ["x", "x_dot", "θ", "θ_dot"]


def load_dataset(path, max_samples=None):
    data = np.load(path)
    z   = data["latents"]
    zp  = data["latents_prime"]
    obs = data["observations"]
    if max_samples is not None:
        idx = np.random.choice(len(z), size=min(max_samples, len(z)), replace=False)
        z, zp, obs = z[idx], zp[idx], obs[idx]
    return z, zp, obs


def compute_encoder_latents(encoder_path, obs, batch_size=256):
    import torch
    from utils.train import CartpoleEncoder

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = CartpoleEncoder()
    encoder.load_state_dict(torch.load(encoder_path, map_location=device))
    encoder.to(device).eval()

    obs_t = torch.FloatTensor(obs).to(device)
    embeddings = []
    with torch.no_grad():
        for i in range(0, len(obs_t), batch_size):
            embeddings.append(encoder(obs_t[i:i + batch_size]).cpu().numpy())
    return np.concatenate(embeddings, axis=0)


def compute_r2_matrix(enc, gt):
    """R2[i, j] = R² of predicting GT dim j from encoder dim i via linear regression."""
    n_enc, n_gt = enc.shape[1], gt.shape[1]
    r2 = np.zeros((n_enc, n_gt))
    for i in range(n_enc):
        A = np.column_stack([enc[:, i], np.ones(len(enc))])
        for j in range(n_gt):
            w, _, _, _ = np.linalg.lstsq(A, gt[:, j], rcond=None)
            pred = A @ w
            ss_res = np.sum((gt[:, j] - pred) ** 2)
            ss_tot = np.sum((gt[:, j] - gt[:, j].mean()) ** 2)
            r2[i, j] = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return r2


def plot_encoder_comparison(enc, gt, fig):
    from sklearn.decomposition import PCA

    n_enc, n_gt = enc.shape[1], gt.shape[1]
    r2 = compute_r2_matrix(enc, gt)
    best_enc = np.argmax(r2, axis=0)  # best encoder dim per GT dim

    enc_2d = PCA(n_components=2).fit_transform(enc)

    # ── Row 1: PCA scatter colored by each GT dim ───────────────────────
    for col, (gt_j, gt_name) in enumerate([(0, "x"), (1, "x_dot"), (2, "θ"), (3, "θ_dot")]):
        ax = fig.add_subplot(2, 4, 1 + col)
        sc = ax.scatter(enc_2d[:, 0], enc_2d[:, 1], c=gt[:, gt_j],
                        cmap="coolwarm", alpha=0.4, s=4)
        plt.colorbar(sc, ax=ax, label=gt_name)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_title(f"Encoder PCA colored by GT {gt_name}")

    # ── Row 2: enc_j vs GT dim j ────────────────────────────────────────
    for j in range(n_gt):
        ax = fig.add_subplot(2, 4, 5 + j)
        ax.scatter(enc[:, j], gt[:, j], alpha=0.15, s=3, color="steelblue")
        ax.set_xlabel(f"enc_{j}")
        ax.set_ylabel(f"GT {DIM_NAMES[j]}")
        ax.set_title(f"{DIM_NAMES[j]}  R²={r2[j, j]:.3f}")


def plot_x_theta_colored_by_xdot(z, ax):
    sc = ax.scatter(z[:, 0], z[:, 2], c=z[:, 1], cmap="coolwarm", alpha=0.4, s=4)
    plt.colorbar(sc, ax=ax, label="x_dot")
    ax.set_xlabel("x (cart position)")
    ax.set_ylabel("θ (pole angle)")
    ax.set_title("State distribution: x vs θ, colored by x_dot")


def plot_transition_arrows(z, zp, ax, n_arrows=800):
    idx = np.random.choice(len(z), size=min(n_arrows, len(z)), replace=False)
    z_s, zp_s = z[idx], zp[idx]

    ax.scatter(z_s[:, 0], z_s[:, 2], s=6, alpha=0.4, color="steelblue", label="z")
    dx = zp_s[:, 0] - z_s[:, 0]
    dtheta = zp_s[:, 2] - z_s[:, 2]
    ax.quiver(
        z_s[:, 0], z_s[:, 2], dx, dtheta,
        angles="xy", scale_units="xy", scale=1,
        width=0.002, alpha=0.5, color="darkorange"
    )
    ax.set_xlabel("x (cart position)")
    ax.set_ylabel("θ (pole angle)")
    ax.set_title(f"OU transitions in (x, θ) space  (n={n_arrows})")
    ax.legend(loc="upper right")


def plot_ou_correlation(z, zp, axes):
    for i, (ax, name) in enumerate(zip(axes, DIM_NAMES)):
        ax.scatter(z[:, i], zp[:, i], alpha=0.15, s=3, color="mediumseagreen")
        lims = [min(z[:, i].min(), zp[:, i].min()),
                max(z[:, i].max(), zp[:, i].max())]
        ax.plot(lims, lims, "k--", linewidth=0.8, label="y=x")
        corr = np.corrcoef(z[:, i], zp[:, i])[0, 1]
        ax.set_title(f"{name}: corr(z, z') = {corr:.3f}")
        ax.set_xlabel(f"z  [{name}]")
        ax.set_ylabel(f"z' [{name}]")


def main(args):
    print(f"Loading dataset from {dataset_path} ...")
    z, zp, obs = load_dataset(dataset_path, max_samples=args.max_samples)
    print(f"Loaded {len(z)} samples.")

    # ── Figure 1: GT latent visualizations ─────────────────────────────────
    fig = plt.figure(figsize=(18, 12))
    fig.suptitle("CartPole latent variable visualizations", fontsize=14)

    ax1 = fig.add_subplot(2, 3, 1)
    ax2 = fig.add_subplot(2, 3, 2)
    plot_x_theta_colored_by_xdot(z, ax1)
    plot_transition_arrows(z, zp, ax2, n_arrows=args.n_arrows)

    ax3 = fig.add_subplot(2, 3, 3)
    for i, name in enumerate(DIM_NAMES):
        ax3.hist(z[:, i], bins=80, alpha=0.5, label=name, density=True)
    ax3.set_title("Marginal distributions of z")
    ax3.set_xlabel("Normalized value")
    ax3.legend()

    axes_corr = [fig.add_subplot(2, 4, 5 + i) for i in range(4)]
    plot_ou_correlation(z, zp, axes_corr)

    plt.tight_layout()

    save_path = Path(args.save) if args.save else None
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Saved figure to {save_path}")
    else:
        plt.show()

    # ── Figure 2: Encoder vs GT comparison ────────────────────────────────
    if args.encoder:
        print(f"Computing encoder latents from {args.encoder} ...")
        enc = compute_encoder_latents(args.encoder, obs)
        print(f"Encoder latents shape: {enc.shape}")

        fig2 = plt.figure(figsize=(22, 10))
        fig2.suptitle(f"Encoder vs GT latent comparison  [{Path(args.encoder).name}]",
                      fontsize=14)
        plot_encoder_comparison(enc, z, fig2)
        plt.tight_layout()

        if save_path:
            out2 = save_path.with_name(save_path.stem + "_encoder" + save_path.suffix)
            plt.savefig(out2, dpi=150)
            print(f"Saved encoder comparison figure to {out2}")
        else:
            plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_samples", type=int, default=20000,
                        help="Max samples to load (default: 20000)")
    parser.add_argument("--n_arrows", type=int, default=800,
                        help="Arrows to draw in transition plot (default: 800)")
    parser.add_argument("--save", type=str, default=None,
                        help="Path to save figure instead of showing it")
    parser.add_argument("--encoder", type=str, default=None,
                        help="Path to a trained encoder .pt checkpoint for comparison")
    main(parser.parse_args())
