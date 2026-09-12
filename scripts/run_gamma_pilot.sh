#!/usr/bin/env bash
# Peldaño 0 — gamma pilot.
#
# WHY: gamma decides which study Peldaño 2 can run. Measured on the trained
# seed-42 policy (512 episodes, held-out R^2 on Monte-Carlo return-to-go):
#
#   gamma  eff.horizon  trace t1/2  reward-only R^2  linear-on-state R^2
#    0.80          5.0        2.11            0.554                0.518
#    0.95         20.0        4.42            0.018                0.450
#
# At gamma=0.8 the value function is essentially the current shaped reward — a
# linear fit on the whole privileged state cannot even beat reading off r_t, and
# the eligibility trace is 2 steps long against a success that lands at ~32. The
# credit-assignment machinery SwiftTD is built around is close to inert. At 0.95
# the trivial baseline collapses and V has to integrate over the episode.
#
# So: does gamma=0.95 hold up on CONTROL? If yes, take it and Peldaño 2 becomes
# the study the plan describes. If it degrades, keep 0.8 and scope the research
# question honestly to short-horizon value approximation.
#
# STATUS (2026-09-01): the gamma=0.8 arm is ALREADY MEASURED. It ran to
# iteration 2362 and plateaued at train/success_once ~0.60 from ~iteration 1800
# (eval: deterministic 0.41-0.45, stochastic 0.49-0.52, flat from ~1400). Its
# run directory was deleted mid-run by an admin error, so its checkpoints are
# gone, but every scalar survived in logs/pilot_gamma_260831_090031/gamma_0.8.log
# and on the W&B server. Default below is therefore the 0.95 arm only.
#
# Arms run SEQUENTIALLY on purpose. The 26_08_30 run had its throughput jump 5x
# mid-run from GPU contention, which made its wall-clock axis unusable — and
# wall-clock is a primary axis for the SwiftTD comparison.
#
# Arms are also INDEPENDENT: one failing no longer aborts the others (an earlier
# version used `set -e`, so when arm 1 died arm 2 never started).
#
# Usage:  bash scripts/run_gamma_pilot.sh [ITERATIONS] [SEED] [GAMMA ...]
#   bash scripts/run_gamma_pilot.sh                 # 2500 iters, seed 42, gamma 0.95
#   bash scripts/run_gamma_pilot.sh 2500 42 0.8 0.95  # both arms
set -uo pipefail

ITERS="${1:-2500}"
SEED="${2:-42}"
shift 2 2>/dev/null || true
GAMMAS=("$@")
[ ${#GAMMAS[@]} -eq 0 ] && GAMMAS=(0.95)

PY="${PYTHON:-/home/sergio/anaconda3/bin/python}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAMP="$(date +%y%m%d_%H%M%S)"
OUT="$ROOT/logs/pilot_gamma_$STAMP"
mkdir -p "$OUT"
cd "$ROOT"

echo "gamma pilot: iterations=$ITERS seed=$SEED arms=${GAMMAS[*]}  -> $OUT"
echo "~2.0 h per arm at the measured ~19.9k steps/s steady state"
echo

declare -a RESULTS=()
for GAMMA in "${GAMMAS[@]}"; do
  echo "=== arm gamma=$GAMMA  start $(date) ==="
  "$PY" scripts/train_ppo_maniskill.py \
      --seed "$SEED" \
      --gamma "$GAMMA" \
      --total_iterations "$ITERS" \
      --track \
      --wandb_group "gamma_pilot_$STAMP" \
      2>&1 | tee "$OUT/gamma_$GAMMA.log"
  STATUS=${PIPESTATUS[0]}
  if [ "$STATUS" -eq 0 ]; then
    echo "=== arm gamma=$GAMMA OK  $(date) ==="
    RESULTS+=("gamma=$GAMMA OK")
  else
    # Deliberately NOT fatal: a later arm is still worth running, and the
    # stdout log above is a complete record of whatever this arm did manage.
    echo "=== arm gamma=$GAMMA FAILED (exit $STATUS)  $(date) ==="
    echo "    partial log kept at $OUT/gamma_$GAMMA.log"
    RESULTS+=("gamma=$GAMMA FAILED(exit $STATUS)")
  fi
  echo
done

echo "both arms complete"
printf '  %s\n' "${RESULTS[@]}"
echo
echo "compare against the recovered gamma=0.8 curve in"
echo "  logs/pilot_gamma_260831_090031/gamma_0.8.log   (plateau ~0.60 from iter ~1800)"
echo "metrics: eval/success_rate (deterministic headline), eval/success_rate_stoch,"
echo "         train/success_once, train/grad_norm_{actor,critic}"
