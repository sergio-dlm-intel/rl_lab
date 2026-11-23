# PROTOCOL — frozen evaluation instrument (Peldaño 0)

Companion to `plan_swifttd_percepcion.md` and `guia_peldano0.md`.

**Regla de oro.** Everything in "Frozen constants" below is fixed until Peldaño 4.
Peldaños 1 and 2 import `rl.evaluation.evaluate` unchanged. Any change here
invalidates every number measured before it.

Status: **Peldaño 0 closed.** Constants frozen, γ = 0.95 decided (see below),
privileged baseline measured on 3 seeds. The numbers below are the project's
upper bound; Peldaños 1 and 2 are measured against them with this same module.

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

The baseline below confirms the pilot's γ=0.95 arm on three clean runs:
0.909 ± 0.030 det, 0.944 ± 0.005 stoch, against the pilot's 0.91 / 0.95 — the
pilot's single seed was accurate. The γ=0.8 vs γ=0.95 gap (0.45 → 0.91 det) is
**15× the seed-to-seed std** now measured at γ=0.95, so the one-seed-per-arm
caveat on that decision is settled: γ = 0.95 stands.

---

## Reference table — privileged baseline, 3 seeds (FROZEN)

**This is the project's upper bound.** Headline = deterministic; stochastic in
parentheses.

| Metric | Seed 42 | Seed 43 | Seed 44 | Mean ± std |
|---|---|---|---|---|
| Success rate final | 0.891 (0.944) | 0.894 (0.939) | 0.944 (0.948) | **0.909 ± 0.030** (0.944 ± 0.005) |
| Mean return final | 11.07 (11.40) | 11.06 (11.45) | 10.46 (11.22) | 10.86 ± 0.35 (11.35 ± 0.12) |
| Steps-to-success (successes only) | 28.04 (32.94) | 28.16 (32.90) | 28.34 (32.72) | **28.18 ± 0.15** (32.85 ± 0.11) |
| Env-steps to 80% success | 61.4 M (41.0 M) | 46.1 M (41.0 M) | 61.4 M (30.7 M) | 56.3 ± 8.9 M (37.5 ± 5.9 M) |
| Wall-clock to 80% success | 59.8 min (39.5 min) | 45.3 min (40.3 min) | 57.6 min (28.4 min) | 54.2 ± 7.8 min (36.1 ± 6.7 min) |

Runs — all on a single RTX A6000, γ = 0.95, 2 500 iterations = 128 M env-steps, eval
every 100 iterations (5.12 M env-steps) through the frozen `rl.evaluation.evaluate`,
128 episodes per mode:

| Seed | Run dir | Wall-clock | Invocation |
|---|---|---|---|
| 42 | `26_09_01_21_06_36_model_seed42_gamma0.95` | 2.07 h | `--seed 42 --gamma 0.95 --total_iterations 2500 --track` |
| 43 | `26_09_12_12_05_32_model_seed43_gamma0.95` | 2.08 h | `--track` (seed/γ/iterations from the edited config) |
| 44 | `26_09_12_14_33_59_model_seed44_gamma0.95` | 2.02 h | `--track` (same) |

All three logged configs are **identical except `seed`** — verified field by field from
the three `wandb/config.yaml`s, not assumed from the run-dir names. Seeds 43 and 44
passed the seed through the config file rather than the CLI; same resulting value, but
the CLI form is the one a run-dir name can be checked against, so prefer it in
Peldaños 1–2. The three runs were sequential on an otherwise idle GPU and their
throughputs agree to within 2%, so the wall-clock row is comparable across seeds.

Supporting numbers:

| | Seed 42 | Seed 43 | Seed 44 |
|---|---|---|---|
| Mean episode length (final) | 30.44 | 30.48 | 29.56 |
| `train/success_once` plateau | 0.985 | 0.985 | 0.987 |
| First det-eval ≥ 0.50 | 30.7 M / 30.0 min | 25.6 M / 25.1 min | 25.6 M / 23.7 min |
| Det success sustained ≥ 0.90 | never (peaks 0.938) | never (peaks 0.922) | 107.5 M / 101.5 min |
| Median throughput | 19.8 k steps/s | 19.6 k steps/s | 19.9 k steps/s |
| Iterations with KL > 0.2 | 41 / 2500 | 61 / 2500 | **494 / 2500** |

### What the three seeds show

**1. The headline number is 0.909 ± 0.030 det success, and the ±0.030 is the number
that matters for Peldaños 1–2.** Any visual-policy or SwiftTD-critic result must clear
roughly 2× that seed spread before it means anything at n = 3. Concretely: the exit
criterion of Peldaño 1 ("≥70–80% of baseline") is 0.64–0.73 det success, and a
difference of less than ~0.06 between two 3-seed arms is not a difference.

**2. Deterministic mode is far more seed-variable than stochastic mode** — 0.030 vs
0.005 std, a 6× gap, on the same three runs. The sampled policy lands at 0.944 ± 0.005
on every seed while the policy mean ranges 0.891–0.944. The σ = 0.301 action noise is
evidently smoothing over a seed-dependent brittleness in the mean action. Det stays the
headline (it is what you deploy and what the literature reports), but **report both, and
expect the det column to carry most of the seed noise in later stages too.**

**3. Steps-to-success is the tightest metric on the board** — 28.18 ± 0.15 det, a 0.5%
spread, versus 3.3% for success rate and 16% for env-steps-to-80%. If Peldaño 2 needs a
sensitive quality axis, this is it. Note it measures only the successes, so it must
always be read next to the success rate: a policy that succeeds rarely but quickly would
score well here alone.

**4. Env-steps-to-80% remains the blunt row** (±8.9 M, 16%). Seed 43 crossed 15.4 M
steps earlier than the other two and still finished level, so crossing sooner did not
predict ending higher even inside the baseline. Treat sample-efficiency claims from
three seeds with suspicion unless the effect is large.

### Two anomalies on seed 44, recorded rather than smoothed over

**The 80% crossing needed the "sustained" rule.** Seed 44 first touched ≥ 0.80 det at
46.1 M steps, fell back to 0.797 at 56.3 M, and only held from 61.4 M on. The frozen
definition (first eval that is ≥ 0.80 *and stays* ≥ 0.80) gives 61.4 M — 15.4 M later
than the naive first-touch reading. The rule earned its keep on the first seed that
tested it; keep it.

**Seed 44 spent ~1 000 iterations in a high-KL regime.** 494 iterations exceeded
KL > 0.2, against 41 and 61 for the other two seeds, concentrated in iterations
1 000–2 000 (up to 159 of any 250). Three things to note: the adaptive-LR damping in
`adjust_learning_rate` is **inert in this config** (`min_lr = max_lr = 3e-4`, and the
logged learning rate is a flat 3e-4 on all three runs), so nothing was pushing back;
value loss and actor grad norms stayed in family (median 0.116 / 4.54 vs 0.105 / 4.33
on seed 42); and the run nonetheless produced the *best* final success of the three.
So this is a seed-level difference in the optimisation path, not an instability that
cost anything — but it is the one knob that would damp it, and it is switched off.
Worth remembering if a later stage trains less stably.

**One caveat on seed 44's plateau.** Its det curve was still climbing at cutoff: the
last 5-eval window averages 0.944 against 0.895 for the preceding window (+0.048, ≈ 2.9σ
on the eval noise), while seeds 42 and 43 were flat-to-falling (−0.030, −0.016) over the
same span. Seed 44 is both the high seed and the one that had not settled, so the
0.909 mean may be a slight underestimate and the ±0.030 a slight overestimate. Not worth
re-running 2 500 iterations to chase — but if Peldaño 2 ever needs a tighter baseline,
extending seed 44 is the cheapest place to get it.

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

---

# Step 2 — Franka PickCube on Genesis (re-frozen 2026-10-08)

Step 2 of `docs/2026-10-06_superquadric-grasping-plan.md` (visual_grasping repo): the
same task and PPO recipe as above, moved to a Franka Panda in Genesis. Everything above
stays valid for `PickCubeSO100-v1`; this section is the instrument for every later step
of the superquadric plan.

Status: **closed 2026-10-08.** Protocol frozen, noise floor 0, 3-seed baseline measured
(seeds 42/43/44, one RTX 2080 Ti each). **Budget: 500 iterations (25.6 M env-steps)**, cut
from 2 500 once det success saturated; the runs were stopped after their `iter_500.pt`
(the logs run 10–17 iterations past 500, with no checkpoint).

## Environment

| Field | Value |
|---|---|
| Task | `FrankaPickCube-Genesis` — `envs/genesis_pick_cube.py`, a port of ManiSkill `PickCube-v1` with its Panda config |
| Simulator | Genesis 1.4.3, 100 Hz physics (`dt` 0.01, 5 steps per action), elliptic friction cone, robot self-collision on |
| Robot | Franka Panda + Hand, Genesis `xml/franka_emika_panda/panda.xml`, base at the world origin, gravity compensated |
| Arm PD | MJCF gains: kp 4500/4500/3500/3500/2000/2000/2000, kv = kp/10, torque ±87 (joints 1–4) / ±12 (5–7) N·m |
| Finger PD | kp 2000, kv 100, force ±20 N (step 1 spike: pure force control tunnels) |
| Control | 8-D in [−1, 1] at 20 Hz: 7 arm deltas × 0.1 rad added to the **current** joint positions (clamped to limits); 1 delta × 0.01 m added to the current half-width, applied to both fingers (target clamped to [−0.01, 0.04] m) |
| Reward | ManiSkill PickCube `normalized_dense` (reach + grasped + place·grasped + static·placed; 5 on success; ÷5) |
| `max_episode_steps` | 50 (2.5 s) |
| Eval env | terminate on success, auto-reset, metrics recorded — same contract as `ManiSkillVectorEnv(auto_reset=True, ignore_terminations=False, record_metrics=True)` |
| Train env | `ignore_terminations=True`, same reason as above |

Task constants (ManiSkill Panda config): cube 4 cm, 64 g (ρ = 1000); cube xy uniform in
±0.1 m around the TCP's rest xy (0.615, 0), random yaw; goal xy in the same square, goal z
uniform in [0.02, 0.32] m; `goal_thresh` 0.025 m; rest pose
[0, π/8, 0, −5π/8, 0, 3π/4, π/4] + N(0, 0.02²), fingers open; success = cube within
`goal_thresh` of the goal **and** every arm joint |q̇| ≤ 0.2 rad/s; grasped = both fingers
pushed open by the cube with ≥ 0.5 N within 85° of the opening direction (ManiSkill's
`Panda.is_grasping`, from pairwise finger–cube contacts).

## Frozen constants

Unchanged: `rl/evaluation.py` is byte-identical, so `EVAL_SEED_BASE` 90 000,
`EVAL_ACTION_SEED` 90 017, `DEFAULT_N_EVAL_EPISODES` 128 over 128 eval envs, the σ floor,
the metric definitions, the dual mode and the "steps to 80%" definition all carry over.
**"Final" changes: it is the single eval at iteration 500**, not the mean of the last 5
(with eval every 100 iterations those would span 100–500, transient included). PPO recipe:
`PPO_GENESIS_FRANKA_PARAMETERS`, identical to the frozen SO100
recipe (γ 0.95, λ 0.9, 1024 envs × 50 steps, 8 epochs × 32 minibatches, lr 3e-4 constant),
except the budget: 500 iterations. The LR is constant, so stopping at 500 is the same run
as launching with `--total_iterations 500`.

## Observation (45-D, ground-truth state)

Positions in the robot base frame (= world), quaternions wxyz.

| Slice | Field | dims | Note |
|---|---|---|---|
| 0:7 | arm `q` | 7 | |
| 7:14 | arm `q̇` | 7 | |
| 14 | gripper width | 1 | sum of the finger joints |
| 15:22 | τ_ext / torque limit | 7 | generalized constraint (contact + limit) torque on the arm joints, ÷ (87,87,87,87,12,12,12); 0 on the reset step |
| 22:29 | TCP pose | 7 | hand + 0.1034 m along its z |
| 29:32 | goal position | 3 | task specification, as before |
| 32:39 | cube pose | 7 | body orientation (absolute) |
| 39:42 | TCP → cube | 3 | |
| 42:45 | cube → goal | 3 | |

Changes against the SO100 36-D state, all from the plan: **`is_grasped` is gone** (it is
privileged; it still shapes the reward), **τ_ext and gripper width are added** (the real
Franka reports both). The cube's rotation is absolute here; the plan's object frame
(rotation since reset, shape in the tokens) arrives with the object tokens in step 4 and
carries the same information for a single box.

## Reproducibility

- `reset(options={"reconfigure": True})` is a plain full reset: Genesis resets are
  history-free (step 1 spike), so no scene rebuild is needed.
- Episode draws: one fixed-size draw for every env per reset event from a generator
  seeded by `reset(seed=...)`, so the stream does not depend on which envs reset.
- **Noise floor: 0.** `iter_100.pt` (seed 42) scored 5 times in a fresh process: per-episode
  returns bit-identical in both modes, and equal to the in-training eval of the same
  checkpoint (det 0.992, stoch 0.453). Unlike ManiSkill, partial auto-resets do not perturb
  the other envs.

## Throughput (RTX 2080 Ti, 1 024 envs, one run per GPU)

~8 k env-steps/s at the start, falling to ~3.5–4 k once the policy grasps: carrying the
cube is ~10× costlier per physics step than free motion (multi-contact on the finger
pads). ≈ 14 s/iteration, ≈ 2 h per 500-iteration seed, 1.6 GB of GPU memory. Measured
alternatives, not adopted because they cost fidelity: multi-contact off (2.1× faster, but
a resting cube rocks up to 3.5 mm / 3.2° in 0.55 s, against 0.1 mm / 0.04° with it on);
self-collision off (1.45×). Scripted IK expert through the 8-D action space: 0.97–0.98
success, so the action bounds, grasp detection and success are consistent
(`scripts/check_genesis_pick_cube.py`).

## Learning curves (3 seeds, frozen protocol, 128 episodes per mode)

| Iteration (env-steps) | det success | stoch success | det steps-to-success |
|---|---|---|---|
| 100 (5.1 M) | 0.992 / 1.000 / 1.000 | 0.453 / 0.617 / 0.586 | 26.2 / 20.9 / 20.8 |
| 200 (10.2 M) | 1.000 / 1.000 / 1.000 | 0.766 / 0.719 / 0.766 | 18.7 / 17.5 / 17.9 |
| 300 (15.4 M) | 1.000 / 1.000 / 1.000 | 0.852 / 0.844 / 0.828 | 18.6 / 18.0 / 17.8 |
| 400 (20.5 M) | 1.000 / 1.000 / 1.000 | 0.828 / 0.820 / 0.867 | 18.2 / 17.9 / 18.2 |
| 500 (25.6 M) | 1.000 / 1.000 / 1.000 | 0.789 / 0.812 / 0.836 | 18.2 / 17.7 / 18.4 |

Deterministic success saturates by 5 M env-steps (the SO100 baseline needed ~56 M to
reach 0.80), so on this task **steps-to-success and the stochastic column are the
discriminating metrics**; det success only says whether a later step breaks the task.

**The det/stoch gap is the static condition.** On `iter_200.pt` (seed 42), 50-step
rollouts: the cube reaches the goal in 100% (det) vs 89% (stoch) of episodes, but while
it is there the arm satisfies |q̇| ≤ 0.2 rad/s on 87% (det) vs 9.5% (stoch) of steps
(median max |q̇| 0.17 vs 0.34 rad/s). The σ = 0.301 floor on a 0.1 rad action scale is
±0.03 rad of noise per 50 ms step, which the stiff arm PD turns into joint velocity.

## Reference table — Franka privileged baseline, 3 seeds (FROZEN)

**The upper bound for every later step of the superquadric plan.** "Final" = the eval at
iteration 500. Headline = deterministic; stochastic in parentheses. Std over seeds (ddof 1).

| Metric | Seed 42 | Seed 43 | Seed 44 | Mean ± std |
|---|---|---|---|---|
| Success rate final | 1.000 (0.789) | 1.000 (0.812) | 1.000 (0.836) | **1.000 ± 0.000** (0.813 ± 0.023) |
| Mean return final | 7.16 (12.42) | 6.89 (12.52) | 7.20 (12.64) | 7.08 ± 0.17 (12.52 ± 0.11) |
| Steps-to-success (successes only) | 18.18 (28.64) | 17.73 (27.38) | 18.39 (28.05) | **18.10 ± 0.34** (28.02 ± 0.63) |
| Env-steps to 80% success | ≤ 5.1 M (never) | ≤ 5.1 M (15.4 M) | ≤ 5.1 M (15.4 M) | ≤ 5.1 M (2 of 3 seeds) |
| Wall-clock to 80% success | 26.2 min (never) | 28.2 min (69.2 min) | 26.3 min (74.0 min) | 26.9 ± 1.1 min |

Runs (`logs/ppo_genesis/`, invocation `--seed S`, defaults otherwise):

| Seed | Run dir | Wall-clock to iter 500 | Median throughput | `train/success_once` (iters 401–500) | Iterations with KL > 0.2 |
|---|---|---|---|---|---|
| 42 | `26_10_08_13_19_49_franka_seed42_gamma0.95` | 1.82 h | 3.98 k steps/s | 0.935 | 0 (max 0.053) |
| 43 | `26_10_08_13_19_49_franka_seed43_gamma0.95` | 1.71 h | 4.57 k steps/s | 0.932 | 0 (max 0.045) |
| 44 | `26_10_08_13_19_49_franka_seed44_gamma0.95` | 1.95 h | 3.69 k steps/s | 0.922 | 0 (max 0.135) |

The three runs shared the machine (GPUs 0–2 at once, plus checks on GPU 3), so wall-clock
is comparable within this table only roughly (median throughput spreads 24%).

### What the three seeds show

- **Det success is saturated (1.000 on every seed from iteration 200).** For later steps
  it is a pass/fail signal: any drop below 1.000 means the change broke something.
- **Det steps-to-success is the sensitive axis:** 18.10 ± 0.34 (1.9% spread), flat from
  iteration 200 on. It is the first metric to read when comparing later steps.
- **The stochastic column is still moving:** it peaks at 300–400 and dips at 500 on two
  seeds (seed 42: 0.852 → 0.789). The ±0.023 seed spread is about the size of the
  checkpoint-to-checkpoint swing, so compare stochastic numbers only at differences well
  above ~0.05. Under the sustained-crossing rule seed 42 never holds ≥ 0.80 stochastic,
  because of that last-point dip.
- **Training is calm:** no iteration with KL > 0.2 on any seed (the SO100 runs had
  41–494).
