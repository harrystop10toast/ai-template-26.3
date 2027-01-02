#!/bin/sh
# Champion foundation + pearl catch + intercept grapple. Never touches champion zips.
# Progress: learned.log  Checkpoints: pvprl_arsenal_learned_*.zip
cd "$(dirname "$0")" || exit 1
set -e

M=pvprl_arsenal_learned.zip
B=pvprl_arsenal_before_grapple.zip
GROWN=pvprl_arsenal_grapple_grown.zip
LOG=learned.log

export SMOOTH=0.0 POT_GUARD=0.6 DET_OPP=0.55 PING_MIN=1 PING_MAX=5
export GRAPPLE_MISS=0.35 GRAPPLE_AIM=0.16 CRUTCH=0.35

if [ ! -f "$B" ]; then echo "missing $B" >&2; exit 1; fi
if [ ! -f "$GROWN" ]; then echo "missing grown $GROWN" >&2; exit 1; fi

if [ ! -f "$M" ]; then
  cp "$GROWN" "$M"
  echo "start model $(md5 -q "$M") from $GROWN" | tee -a "$LOG"
fi

measure() {
  tag=$1
  zip=$2
  echo "== measure $tag $(date)" | tee -a "$LOG"
  ./venv/bin/python3 examples/exam_grapple.py "$zip" 160 2>&1 | tee -a "$LOG"
  ./venv/bin/python3 examples/exam.py "$zip" 2>&1 | tee -a "$LOG"
  ./venv/bin/python3 examples/exam_strict.py "$zip" 2>&1 | tee -a "$LOG"
  ./venv/bin/python3 examples/h2h_pressure.py "$zip" "$B" 600 2>&1 | tee -a "$LOG"
}

h2h_quick() {
  ./venv/bin/python3 examples/h2h_pressure.py "$1" "$B" 500 2>&1 | tee -a "$LOG"
}

run() { # name steps bonus entropy lr stage drill_scale crutch
  name=$1 steps=$2 bonus=$3 entropy=$4 lr=$5 stage=$6 dscale=$7 crutch=$8
  echo "== learned_$name  $(date)" | tee -a "$LOG"
  LEARNED_STAGE=$stage DRILL_SCALE=$dscale CRUTCH=$crutch \
    ./venv/bin/python3 examples/train_learned.py \
      --steps "$steps" --bonus "$bonus" --entropy "$entropy" --learning-rate "$lr" \
      --arenas 1024 --threads 3 --model "$M" --league "$B" "$GROWN" \
      2>&1 | tee -a "$LOG" || { echo "stage $name failed" | tee -a "$LOG"; exit 1; }
  cp "$M" "pvprl_arsenal_learned_${name}.zip"
  h2h_quick "pvprl_arsenal_learned_${name}.zip"
  if ! ./venv/bin/python3 - "$B" "pvprl_arsenal_learned_${name}.zip" <<'PY'
import re, subprocess, sys
champ, cand = sys.argv[1:3]
out = subprocess.check_output(
    ["./venv/bin/python3", "examples/h2h_pressure.py", cand, champ, "400"],
    text=True,
)
argmax = [l for l in out.splitlines() if "argmax" in l][-1]
m = re.search(r"(\d+\.\d+)% won, (\d+\.\d+)% lost", argmax)
won, lost = map(float, m.groups())
print(f"H2H gate argmax: {won:.1f}% won {lost:.1f}% lost", flush=True)
if lost > won + 18.0:
    sys.exit(2)
PY
  then
    echo "H2H collapsed on $name; restoring grown champion copy" | tee -a "$LOG"
    cp "$GROWN" "$M"
    exit 1
  fi
}

if [ "$SKIP_BASELINE" != 1 ]; then
  measure baseline "$GROWN"
else
  echo "== skipped baseline measure" | tee -a "$LOG"
fi

# ~3.5B additional steps in six stages (checkpoint + H2H after each).
run s1  350000000 0.85 0.0090 0.00022 1 1.00 0.40
run s2  500000000 0.65 0.0075 0.00018 1 0.92 0.35
run s3  650000000 0.45 0.0065 0.00015 2 0.85 0.30
run s4  800000000 0.30 0.0055 0.00012 2 0.78 0.25
run s5  900000000 0.15 0.0045 0.00009 3 0.70 0.20
run s6 1100000000 0.05 0.0035 0.00006 3 0.62 0.15

measure final "$M"

echo "== finished $(date)" | tee -a "$LOG"