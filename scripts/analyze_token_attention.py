"""
Token-encoder diagnostics for a drill PPO checkpoint, on both TokenMLPs (actor mean and critic).

A (is the encoder used?): output change under token ablations on recorded deterministic rollouts (open loop),
  success under the same ablations (closed loop, frozen protocol), and input-scaled norms of the head's first layer.
B (attention structure): per layer and head, row entropy and attention mass on ghost slots (exist < 0.5), the
  real-slot share of attention rollout, heatmaps, and a sweep over the token cache (resting pose x yaw bin).

The state's obj_pose rotation is relative to reset, so the resting pose and yaw reach the policy only via the tokens.

    python scripts/analyze_token_attention.py
    python scripts/analyze_token_attention.py --ckpt logs/ppo_genesis_drill/<run>/iter_1000.pt --no-closed-loop
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from rl_lab import superquadrics  # noqa: E402
from rl_lab.envs.genesis_franka import ACT_DIM, SPAWN_CENTER  # noqa: E402
from rl_lab.envs.genesis_place_drill import MAX_EPISODE_STEPS, N_TOKENS, OBS_DIM, STATE_DIM  # noqa: E402
from rl_lab.envs.registry import make_env  # noqa: E402
from rl_lab.rl.evaluation import EVAL_SEED_BASE, evaluate  # noqa: E402
from rl_lab.rl.ppo import PPOAgent  # noqa: E402
from rl_lab.rl.ppo_config import DRILL  # noqa: E402
from rl_lab.superquadrics import EXIST, TOKEN_DIM, TRANSLATION  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CKPT = ROOT_DIR / "logs/ppo_genesis_drill/26_10_26_11_10_47_drill_reach-surface_seed42_gamma0.98/iter_1000.pt"
DEFAULT_OUT = ROOT_DIR / "logs/drill_s1/analysis/attention"
OBJ_POS = slice(32, 35)
STATE_GROUPS = {
    "q_arm": slice(0, 7),
    "qd_arm": slice(7, 14),
    "gripper": slice(14, 15),
    "tau_ext": slice(15, 22),
    "tcp_pose": slice(22, 29),
    "goal": slice(29, 32),
    "obj_pos": slice(32, 35),
    "obj_rel_quat": slice(35, 39),
    "tcp_to_obj": slice(39, 42),
    "obj_to_goal": slice(42, 45),
}
ABLATIONS = ("slot_perm", "yaw_rot", "fixed_ref", "ghost_zero")
PHASES = ("before_lift", "after_lift")


def split(obs):
    return obs[..., :STATE_DIM], obs[..., STATE_DIM:].unflatten(-1, (N_TOKENS, TOKEN_DIM))


def join(state, tok):
    return torch.cat([state, tok.flatten(-2)], -1)


def rotate_about_z(tok, center, yaw):
    """Rotate token sets (..., 16, 18) about the vertical axis through center (..., 3) by yaw (...)."""
    c, s = yaw.cos(), yaw.sin()
    z, o = torch.zeros_like(c), torch.ones_like(c)
    Rz = torch.stack([c, -s, z, s, c, z, z, z, o], -1).unflatten(-1, (3, 3))
    to_center = superquadrics.transform(tok, torch.eye(3, device=tok.device).expand_as(Rz), -center)
    return superquadrics.transform(to_center, Rz, center)


class Ablation:
    """Token corruption with per-env parameters fixed over an episode; obs is (..., num_envs, OBS_DIM)."""

    def __init__(self, name, num_envs, ref_tok, device, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.name = name
        self.perm = torch.stack([torch.randperm(N_TOKENS, generator=g) for _ in range(num_envs)]).to(device)
        # at least 90 degrees off, so the tokens describe a clearly wrong orientation
        self.yaw = (math.pi / 2 + math.pi * torch.rand(num_envs, generator=g)).to(device)
        self.ref = ref_tok  # (16, 18), translations relative to its object position

    def __call__(self, obs):
        if self.name == "none":
            return obs
        state, tok = split(obs)
        p = obs[..., OBJ_POS]
        if self.name == "slot_perm":
            tok = tok.gather(-2, self.perm[..., None].expand(tok.shape))
        elif self.name == "yaw_rot":
            tok = rotate_about_z(tok, p, self.yaw)
        elif self.name == "fixed_ref":
            tok = self.ref.expand(tok.shape).clone()
            tok[..., TRANSLATION] += p[..., None, :]
        elif self.name == "ghost_zero":
            tok = tok * superquadrics.real_mask(tok)[..., None]
        return join(state, tok)


class AblatedAgent:
    """Duck-typed agent for rl.evaluation.evaluate that corrupts the tokens before the actor sees them."""

    def __init__(self, agent, ablation):
        self.agent, self.actor, self.device, self.ablation = agent, agent.actor, agent.device, ablation
        self.eval_mode, self.train_mode = agent.eval_mode, agent.train_mode

    def predict_action(self, obs):
        return self.agent.predict_action(self.ablation(obs))


def encode_with_attention(net, tokens):
    """TokenMLP encoder pass that keeps the attention maps: output (..., 16, E), maps (L, ..., H, 16, 16)."""
    x = net.embed(tokens)
    lead = x.shape[:-2]
    x = x.flatten(0, -3)
    maps = []
    for layer in net.encoder.layers:  # post-norm, as nn.TransformerEncoderLayer(norm_first=False)
        a, w = layer.self_attn(x, x, x, need_weights=True, average_attn_weights=False)
        x = layer.norm1(x + a)
        x = layer.norm2(x + layer._ff_block(x))
        maps.append(w)
    return x.unflatten(0, lead), torch.stack(maps).unflatten(1, lead)


def per_sample_attention(net, tokens, chunk=8192):
    """Per sample (N, L, H): entropy / log 16 and mass on real keys, averaged over real (and ghost) queries;
    per sample (N,): real-slot share of the attention-rollout importance under the mean pool."""
    res = {k: [] for k in ("entropy", "real_from_real", "real_from_ghost", "rollout_real")}
    eye = torch.eye(N_TOKENS, device=tokens.device)
    for tok in tokens.split(chunk):
        _, A = encode_with_attention(net, tok)
        real = (tok[..., EXIST] > 0.5).float()
        qr, qg = real[None, :, None, :], 1 - real[None, :, None, :]
        ent = -(A * A.clamp_min(1e-12).log()).sum(-1) / math.log(N_TOKENS)
        to_real = (A * real[None, :, None, None, :]).sum(-1)
        res["entropy"].append(((ent * qr).sum(-1) / qr.sum(-1)).permute(1, 0, 2))
        res["real_from_real"].append(((to_real * qr).sum(-1) / qr.sum(-1)).permute(1, 0, 2))
        res["real_from_ghost"].append(((to_real * qg).sum(-1) / qg.sum(-1).clamp_min(1)).permute(1, 0, 2))
        R = eye
        for Al in A.mean(2):
            R = (0.5 * Al + 0.5 * eye) @ R
        res["rollout_real"].append((R.mean(-2) * real).sum(-1))
    return {k: torch.cat(v) for k, v in res.items()}


def summarize_attention(stats, tokens, mask):
    n_real = (tokens[mask][..., EXIST] > 0.5).float().sum(-1)
    out = {k: v[mask].mean(0).cpu().numpy().round(3).tolist() for k, v in stats.items()}
    out["uniform_real_share"] = round(float((n_real / N_TOKENS).mean()), 3)
    out["n_samples"] = int(mask.sum())
    return out


def scaled_head_shares(net, obs):
    """Share of ||W[:, j]|| * std(x_j) of the head's first layer per input group (sums over each group's features)."""
    _, tok = split(obs)
    pooled = net.encoder(net.embed(tok)).mean(-2)
    x = torch.cat([obs[..., :STATE_DIM], pooled], -1)
    s = net.head[0].weight.norm(dim=0) * x.std(0)
    groups = {k: s[v].sum().item() for k, v in STATE_GROUPS.items()}
    groups["tokens_pooled(64)"] = s[STATE_DIM:].sum().item()
    total = sum(groups.values())
    return {k: round(v / total, 3) for k, v in groups.items()}


def record_rollout(agent, env):
    """Deterministic rollout from the frozen eval reset: obs (T, B, OBS_DIM) and lifted_once (T, B) after each step."""
    obs, _ = env.reset(seed=EVAL_SEED_BASE, options={"reconfigure": True})
    all_obs, lifted = [], []
    for _ in range(MAX_EPISODE_STEPS):
        obs, _, _, _, info = env.step(agent.predict_action(obs))
        all_obs.append(obs.clone())
        lifted.append(info["lifted_once"].clone())
    return torch.stack(all_obs), torch.stack(lifted)


def plot_ablations(open_loop, closed, path):
    fig, axes = plt.subplots(1, 3 if closed else 2, figsize=(16 if closed else 11, 4))
    x, w = np.arange(len(ABLATIONS)), 0.38
    for ax, net in zip(axes, ("actor", "critic")):
        for k, phase in enumerate(PHASES):
            vals = [open_loop[net][a][phase]["delta_over_spread"] for a in ABLATIONS]
            ax.bar(x + (k - 0.5) * w, vals, w, label=phase)
        ax.set_xticks(x, ABLATIONS)
        ax.set_title(f"{net}: mean |d output| / std(output)")
        ax.legend()
    if closed:
        ax, cond = axes[2], list(closed)
        xc = np.arange(len(cond))
        ax.bar(xc - w / 2, [closed[c]["det"] for c in cond], w, label="det")
        ax.bar(xc + w / 2, [closed[c]["stoch"] for c in cond], w, label="stoch")
        ax.set_xticks(xc, cond)
        ax.set_ylim(0, 1)
        ax.set_title("closed-loop success (128 episodes)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_head_shares(shares, path):
    fig, ax = plt.subplots(figsize=(8, 4))
    names = list(shares["actor"])
    y, h = np.arange(len(names)), 0.4
    for k, net in enumerate(("actor", "critic")):
        ax.barh(y + (k - 0.5) * h, [shares[net][n] for n in names], h, label=net)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlabel("share of input-scaled weight norm, head layer 0")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_heatmaps(net, tok, title, path):
    """tok (16, 18): one figure, rows = layers, cols = heads, slots ordered real first."""
    _, A = encode_with_attention(net, tok[None])
    A = A[:, 0].cpu().numpy()
    real = (tok[:, EXIST] > 0.5).cpu().numpy()
    order = np.argsort(~real, kind="stable")
    n_real = int(real.sum())
    labels = [f"{i}*" if real[i] else str(i) for i in order]
    L, H = A.shape[:2]
    fig, axes = plt.subplots(L, H, figsize=(3.2 * H, 3.2 * L), squeeze=False)
    vmax = A.max()
    for l in range(L):
        for h in range(H):
            ax = axes[l, h]
            im = ax.imshow(A[l, h][np.ix_(order, order)], vmin=0, vmax=vmax, cmap="viridis")
            ax.axhline(n_real - 0.5, color="w", lw=0.8)
            ax.axvline(n_real - 0.5, color="w", lw=0.8)
            ax.set_xticks(range(N_TOKENS), labels, fontsize=6, rotation=90)
            ax.set_yticks(range(N_TOKENS), labels, fontsize=6)
            ax.set_title(f"layer {l} head {h}", fontsize=9)
            if h == 0:
                ax.set_ylabel("query slot")
            if l == L - 1:
                ax.set_xlabel("key slot")
    fig.colorbar(im, ax=axes, shrink=0.6)
    fig.suptitle(f"{title}  (* = real slot)")
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_sweep(sweep, yaws_deg, n_real, path):
    """sweep[net] = per_sample_attention output on (n_poses * n_yaws) cache token sets."""
    n_poses = n_real.shape[0]
    fig, axes = plt.subplots(3, 2, figsize=(13, 9), sharex=True)
    for c, net in enumerate(("actor", "critic")):
        s = {k: v.cpu().numpy().reshape(n_poses, len(yaws_deg), *v.shape[1:]) for k, v in sweep[net].items()}
        L = s["entropy"].shape[2]
        for p in range(n_poses):
            for l in range(L):
                kw = dict(label=f"pose {p} layer {l}", ls="-" if l == 0 else "--", color=f"C{p}")
                axes[0, c].plot(yaws_deg, 1 - s["real_from_real"][p, :, l].mean(-1), **kw)
                axes[1, c].plot(yaws_deg, s["entropy"][p, :, l].mean(-1), **kw)
            axes[0, c].plot(yaws_deg, 1 - n_real[p] / N_TOKENS, color=f"C{p}", lw=0.6, alpha=0.5)
            axes[2, c].plot(yaws_deg, s["rollout_real"][p], color=f"C{p}", label=f"pose {p}")
            axes[2, c].plot(yaws_deg, n_real[p] / N_TOKENS, color=f"C{p}", ls=":", lw=1, label=f"pose {p} uniform")
        axes[0, c].set_title(f"{net}: ghost mass from real queries (thin = uniform)")
        axes[1, c].set_title(f"{net}: entropy / log16, real queries")
        axes[2, c].set_title(f"{net}: rollout importance share of real slots")
        axes[2, c].set_xlabel("yaw at reset (deg)")
        for r in range(3):
            axes[r, c].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--reach", default="surface", choices=("surface", "grasp"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--closed-loop", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    env = make_env("drill", args.num_envs, reach=args.reach)
    agent = PPOAgent(DRILL, OBS_DIM, ACT_DIM, torch.device("cuda"))
    agent.load(args.ckpt)
    agent.eval_mode()
    nets = {"actor": agent.actor.mu_net, "critic": agent.critic.net}
    sigma = agent.actor.log_std.detach().exp()

    with torch.inference_mode():
        obs, lifted = record_rollout(agent, env)
    phase_masks = {"before_lift": ~lifted, "after_lift": lifted}
    ref = split(obs[0, 0])[1].clone()
    ref[:, TRANSLATION] -= obs[0, 0, OBJ_POS]
    ablations = {a: Ablation(a, args.num_envs, ref, obs.device) for a in ("none", *ABLATIONS)}
    summary = {"ckpt": str(args.ckpt), "n_rollout_samples": int(lifted.numel()),
               "after_lift_fraction": round(float(lifted.float().mean()), 3)}

    with torch.no_grad():
        # sanity: the manual encoder pass reproduces nn.TransformerEncoder
        tok = split(obs[0])[1]
        for net in nets.values():
            ref_out = net.encoder(net.embed(tok))
            assert torch.allclose(encode_with_attention(net, tok)[0], ref_out, atol=1e-4), "attention pass mismatch"

        # A1: open loop
        open_loop = {}
        flat_masks = {k: v.flatten() for k, v in phase_masks.items()}
        for name, net in nets.items():
            base = net(obs.flatten(0, 1))
            spread = base.std(0)
            open_loop[name] = {}
            for a in ABLATIONS:
                d = (net(ablations[a](obs).flatten(0, 1)) - base).abs()
                open_loop[name][a] = {}
                for phase, m in flat_masks.items():
                    r = {"delta_over_spread": round(float((d[m] / spread).mean()), 4),
                         "delta_abs": round(float(d[m].mean()), 4)}
                    if name == "actor":
                        r["delta_over_sigma"] = round(float((d[m] / sigma).mean()), 4)
                    open_loop[name][a][phase] = r
        summary["open_loop"] = open_loop

        # A3: head input shares
        shares = {name: scaled_head_shares(net, obs.flatten(0, 1)) for name, net in nets.items()}
        summary["head_input_share"] = shares
        plot_head_shares(shares, args.out / "A_head_input_share.png")

        # B: attention on the rollout, split by phase
        tokens = split(obs)[1].flatten(0, 1)
        flat_masks["all"] = torch.ones_like(flat_masks["before_lift"])
        summary["attention_rollout"] = {}
        for name, net in nets.items():
            stats = per_sample_attention(net, tokens)
            summary["attention_rollout"][name] = {k: summarize_attention(stats, tokens, m) for k, m in flat_masks.items()}

        # B: token cache sweep at rest (no motion since reset), frame O at the spawn centre
        cache = env._token_cache.clone()
        p0 = torch.cat([cache.new_tensor(SPAWN_CENTER).expand(len(env._rest_z), 2), env._rest_z[:, None]], -1)
        cache[..., TRANSLATION] += p0[:, None, None]
        n_real = (cache[..., EXIST] > 0.5).float().sum(-1).cpu().numpy()
        flat_cache = cache.flatten(0, 1)
        sweep = {name: per_sample_attention(net, flat_cache) for name, net in nets.items()}
        all_cache = torch.ones(len(flat_cache), dtype=torch.bool, device=flat_cache.device)
        summary["attention_cache_sweep"] = {name: summarize_attention(s, flat_cache, all_cache) for name, s in sweep.items()}
        plot_sweep(sweep, np.rad2deg(env._yaws.cpu().numpy()), n_real, args.out / "B_cache_sweep.png")
        for name, net in nets.items():
            for p in range(cache.shape[0]):
                plot_heatmaps(net, cache[p, 0], f"{name}, pose {p}, yaw 0", args.out / f"B_heatmap_{name}_pose{p}.png")

    # A2: closed loop, frozen protocol
    closed = {}
    if args.closed_loop:
        for a, abl in ablations.items():
            res = evaluate(AblatedAgent(agent, abl), env)
            closed[a] = {"det": round(res.deterministic.success_rate, 3), "stoch": round(res.stochastic.success_rate, 3)}
            print(f"[closed-loop] {a}: {closed[a]}", flush=True)
        summary["closed_loop"] = closed
    plot_ablations(open_loop, closed, args.out / "A_ablations.png")

    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("open_loop", "head_input_share", "closed_loop") if k in summary}, indent=1))


if __name__ == "__main__":
    main()
