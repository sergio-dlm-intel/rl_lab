# PROTOCOL — frozen evaluation instrument (Peldaño 0)

Companion to `plan_swifttd_percepcion.md` and `guia_peldano0.md`.

**Regla de oro.** Everything in "Frozen constants" below is fixed until Peldaño 4.
Peldaños 1 and 2 import `rl.evaluation.evaluate` unchanged. Any change here
invalidates every number measured before it.

Status: constants frozen, γ = 0.95 decided (see below). Baseline table has seed 42;
seeds 43 and 44 pending.

---

## Environment

| Field | Value |
|---|---|
| Task | `PickCubeSO100-v1` (ManiSkill) |
| `obs_mode` | `state` (privileged: proprioception + object pose) |
| `control_mode` | `pd_joint_delta_pos` |
| `reward_mode` | `normalized_dense` |
| `sim_backend` | `physx_cuda` |
| `max_episode_steps` | 50 |
| Eval env | `ignore_terminations=False` (terminate on success), `auto_reset=True`, `record_metrics=True` |
| Train env | `ignore_terminations=True` — see the `make_vec_env` docstring; success must keep paying or stalling dominates finishing |

## Frozen constants

| Constant | Value | Notes |
|---|---|---|
| `EVAL_SEED_BASE` | 90 000 | Reserved range; training must never use it |
| `EVAL_ACTION_SEED` | 90 017 | Seeds the stochastic pass's action noise; separate stream from placement |
| `DEFAULT_N_EVAL_EPISODES` | 128 | Must be a multiple of `num_eval_envs` (128) |
| `PPO_LOG_STD_FLOOR` | −1.2 (σ = 0.301) | **Part of the policy definition, not a tunable** — see below |

## Metric definitions

- **success_rate** — fraction of episodes with `success_once=True`, over exactly
  `n_episodes` episodes, with **every env contributing an equal quota**
  (`n_episodes // num_envs` each).
- **mean_return** — ManiSkill's `episode["return"]`, an **undiscounted** sum of
  rewards. Independent of γ.
- **steps_to_success** — mean length-to-first-success **over successful episodes
  only**. Failures never enter this average, or it would measure how long the
  policy takes to give up.
- **mean_length** — mean episode length over all episodes.

Every metric is reported in **two modes**:

| Mode | Action | Role |
|---|---|---|
| `deterministic` | policy mean (`predict_action`) | **Headline.** What you would deploy; what the literature reports. |
| `stochastic` | `mean + σ·ε`, σ = 0.301, seeded | The policy as actually trained. Commensurable with `train/success_once`. |

Report both. Never compare a deterministic number from one stage to a stochastic
number from another.

---

## Three properties that are load-bearing

Each was established by measurement on `iter_1500.pt`, seed 42
(`logs/ppo_maniskill/26_08_30_16_03_50_model_seed42`).

### 1. Equal per-env quota (bias)

Successful episodes end at ~32 steps; failures run the full 50. Collecting "the
first N episodes to finish" therefore over-samples successes. Same checkpoint:

| N | success rate |
|---|---|
| 100 (truncated from a 128-env wave) | 0.470 |
| 128 (complete wave) | 0.375 |
| 256 | 0.441 |

`evaluate` now gives every env an identical quota and **rejects** an `n_episodes`
that is not a multiple of the env count.

### 2. `reconfigure=True` on reset (reproducibility)

`env.reset(seed=...)` does not clear residual GPU-sim state. On a reused env —
the path the training loop takes — four consecutive calls on one checkpoint gave
**0.383 / 0.469 / 0.453 / 0.414** (σ ≈ 3.4 pts). Repeating the reset did not
help; the residue is physics state, not RNG position.

Resetting with `options={"reconfigure": True}` fixes it, at ~2 s per pass.

**Measured noise floor: 0.** 12 of 13 repeats bit-exact, with a single observed
deviation of one episode (0.8 pts). Treat ≤1 episode as the floor; anything
larger is signal.

### 3. Dual mode (the σ floor)

`log_std` sits at its floor from iteration 100 onward — every checkpoint from
`iter_100.pt` to `iter_1500.pt` reads `log_std = [-1.2]×6`, σ = 0.301. This is
**deliberate and load-bearing**: without it the agent learns to pick but never
to place.

It is also not fixable with an entropy bonus, for a structural reason. `log_std`
is state-independent, so entropy is exactly `H = Σᵢ log σᵢ + 6·½log(2πe)` —
confirmed: `6·(−1.2) + 8.514 = 1.3137` vs the logged `1.31363`. Hence
`∂H/∂log σᵢ = 1`, a **constant**: the entropy bonus pushes with fixed force
while the surrogate's downward push scales with advantage magnitude, which grows
as the policy improves. A constant force against a growing one always loses;
tuning `entropy_coeff` only moves the iteration at which it does. For a global σ
vector a hard floor is the correct instrument, not a workaround.

Consequence for measurement: the sampled policy and the policy mean are
materially different controllers — **0.438 vs 0.367** on `iter_1500` under this
protocol. Hence two modes, both frozen.

---

## Reference measurements on `iter_1500.pt` (seed 42, γ = 0.8)

Not the baseline — a single under-trained run, kept as the instrument's
calibration point.

| Metric | deterministic | stochastic |
|---|---|---|
| Success rate | 0.367 (47/128) | 0.438 (56/128) |
| Mean return (undiscounted) | 18.015 | 15.838 |
| Mean episode length | 43.57 | 43.34 |
| Steps-to-success | 32.49 | 34.79 |

---

## Decided: γ = 0.95

γ is **not** part of this protocol — success rate, steps-to-success and
undiscounted return are all γ-free, so settling γ changed the baseline *numbers*
but not the instrument. It is recorded here because it decides what Peldaño 2
can detect, and because the baseline is now defined at γ = 0.95.

### Why it was questioned

512 episodes under the trained γ=0.8 policy; held-out R² predicting Monte-Carlo
return-to-go:

| γ | eff. horizon | trace t½ (γλ) | reward-only | linear on state (36-d) |
|---|---|---|---|---|
| 0.80 | 5 | 2.11 | **0.554** | 0.518 |
| 0.90 | 10 | 3.29 | 0.223 | 0.454 |
| 0.95 | 20 | 4.42 | **0.018** | 0.450 |
| 0.99 | 100 | 6.01 | 0.033 | 0.512 |

At γ = 0.8 the value function is essentially the current shaped reward: reading
`r_t` alone explains 55% of the return-to-go, and a linear fit on the entire
privileged state cannot beat it. Success lands at ~32 steps, where γ³² ≈ 8×10⁻⁴.
The eligibility trace is 2.1 steps. SwiftTD's credit-assignment machinery would
be close to inert.

(Caveat: linear-on-state is 36 privileged dimensions — a *lower bound* proxy for
a linear head on pooled DINOv2 tokens, not an estimate of it.)

### What the pilot found

Seed 42, both arms. Data: `results/gamma_pilot_0.8_seed42.csv` (2362 iterations)
and `results/gamma_pilot_0.95_seed42.csv` (1714 iterations). Both arms were cut
short by external kills, but both had plateaued.

`train/success_once` by 200-iteration block:

| iters | γ=0.80 | γ=0.95 |
|---|---|---|
| 0–199 | 0.013 | 0.065 |
| 400–599 | 0.232 | 0.378 |
| 600–799 | 0.409 | 0.858 |
| 800–999 | 0.510 | 0.970 |
| 1200–1399 | 0.545 | 0.985 |
| 1600–1799 | 0.593 | 0.987 |
| **plateau** | **0.611** | **0.986** |

Final eval (frozen protocol, 128 episodes per mode):

| | γ=0.80 | γ=0.95 |
|---|---|---|
| deterministic | 0.45 | **0.91** |
| stochastic | 0.52 | **0.95** |
| steps_to_success | 30.8 | **28.7** |
| env-steps to eval-stoch 0.50 | 92.2M | **30.7M** |

γ = 0.95 wins on all three axes at once — roughly **2× the success rate**,
**3× the sample efficiency**, and it is the setting that makes the value-learning
problem non-trivial in the first place. γ = 0.8 was capping the privileged
baseline at about half its achievable success rate.

KL spikes above 0.2 occurred on 21 iterations in *each* arm, so the longer
horizon introduced no extra instability.

**Decision: γ = 0.95.** Not pursuing γ = 0.99 — 0.95 already nearly solves the
task, and the extra horizon buys nothing measurable while risking GAE variance.

Caveat: one seed per arm, and the γ=0.8 arm was resumed mid-run (its RNG stream
and wall-clock accumulator were reset). The effect size is far too large to be
conditioning noise, but the 3-seed baseline is what fixes the numbers.

The seed-42 baseline below confirms the pilot's γ=0.95 arm on a clean run:
0.891 det / 0.944 stoch, against the pilot's 0.91 / 0.95.

---

## Reference table (3-seed baseline — 1/3 seeds in)

Headline = deterministic; stochastic in parentheses.

| Metric | Seed 42 | Seed 43 | Seed 44 | Mean ± std |
|---|---|---|---|---|
| Success rate final | **0.891** (0.944) | | | |
| Mean return final | 11.07 (11.40) | | | |
| Steps-to-success (successes only) | 28.04 (32.94) | | | |
| Env-steps to 80% success | 61.4 M (41.0 M) | | | |
| Wall-clock to 80% success | 59.8 min (39.5 min) | | | |

Seed 42 run: `logs/ppo_maniskill/26_09_01_21_06_36_model_seed42_gamma0.95`
(γ = 0.95, 2 500 iterations = 128 M env-steps, 2.07 h wall-clock, single RTX A6000,
`--seed 42 --gamma 0.95 --total_iterations 2500 --track --wandb_group baseline_gamma0.95`).
Eval every 100 iterations (5.12 M env-steps) through the frozen `rl.evaluation.evaluate`,
128 episodes per mode.

Supporting numbers for this seed, in case they are wanted later:
mean episode length 30.44; `train/success_once` plateau 0.985; first det-eval ≥ 0.50 at
30.7 M steps / 30.0 min; first det-eval ≥ 0.90 at 76.8 M steps / 74.6 min.
Throughput was stable end-to-end (median 19.8 k steps/s, no contention step like the
26_08_30 run), so the wall-clock column is trustworthy for this seed.

### Two definitions this table adds (freeze them with the rest)

- **"final"** = mean of the **last 5 eval points** (iterations 2100–2500, the last
  25.6 M env-steps), not the last single point. The measurement noise floor is 0
  (§2 above), but consecutive checkpoints still swing ±3 pts of success rate — that
  is real checkpoint-to-checkpoint variation, not the instrument. Averaging 5
  evaluated checkpoints estimates the plateau; the last point alone does not. For
  seed 42 the difference is material: last-point det success is 0.859, plateau 0.891.
  The per-seed spread over those 5 points was ±0.031 (det) / ±0.017 (stoch).
- **"steps to 80% success"** = the **first evaluated** env-step whose success rate
  is ≥ 0.80 *and stays ≥ 0.80 for every later eval*. Both crossings on seed 42 are
  stable under that rule. Resolution is the eval interval, 5.12 M env-steps, so the
  number is an upper bound to within one interval.

### Reading the mean-return row

`mean_return` is undiscounted and the eval env terminates on success, so a *better*
policy accrues reward for fewer steps and scores a *lower* return: this run's return
falls monotonically from 20.7 to 11.1 while success rises from 0.00 to 0.89. Mean
return is therefore **not** a quality axis to compare stages on — success rate and
steps-to-success are. It is kept in the table as a sanity check, not as a headline.

**Wall-clock caveat.** The 26_08_30 run's throughput jumped 5× mid-run
(13.36 → 2.67 s/iter at ~iter 392) from GPU contention. Wall-clock is a primary
axis for the SwiftTD comparison, so baseline runs must have the GPU to
themselves. This is why the γ pilot runs its arms sequentially.

**Wall-clock caveat.** The 26_08_30 run's throughput jumped 5× mid-run
(13.36 → 2.67 s/iter at ~iter 392) from GPU contention. Wall-clock is a primary
axis for the SwiftTD comparison, so baseline runs must have the GPU to
themselves. This is why the γ pilot runs its arms sequentially.
