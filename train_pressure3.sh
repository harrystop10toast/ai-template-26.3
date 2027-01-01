#!/bin/sh
# Continue the closest pressure candidate with a long pure-win polish.
# Never writes pvprl_arsenal_best_ppo.zip or pvprl_arsenal_ppo.zip.
# Progress: pressure3.log
cd "$(dirname "$0")" || exit 1
M=pvprl_arsenal_pressure3.zip
B=pvprl_arsenal_before_pressure.zip
S=pvprl_arsenal_pressure2_s3.zip
export SMOOTH=0.0 POT_GUARD=0.6 DET_OPP=0.6 PING_MIN=1 PING_MAX=5 PITCH=0.0 SWING_OFF=0.0

if [ ! -f "$B" ] || [ ! -f "$S" ]; then
    echo "missing $B or $S" >&2
    exit 1
fi
cp "$S" "$M"

echo "== pressure3_s1  $(date)"
DRILL_SCALE=0.15 ./venv/bin/python3 examples/train_pressure.py --steps 20000000 --bonus 0.0 \
    --entropy 0.003 --learning-rate 0.00005 --model "$M" --league "$B" "$S" \
    || echo "stage s1 failed"
cp "$M" pvprl_arsenal_pressure3_s1.zip
echo "== comparing  $(date)"
./venv/bin/python3 examples/h2h_pressure.py pvprl_arsenal_pressure3_s1.zip "$B" 2000
echo "== finished  $(date)"
