#!/bin/sh
# Second pressure fine-tune from the saved champion. No melee look tax.
# Never writes pvprl_arsenal_best_ppo.zip or pvprl_arsenal_ppo.zip.
# Progress: pressure2.log
cd "$(dirname "$0")" || exit 1
M=pvprl_arsenal_pressure2.zip
B=pvprl_arsenal_before_pressure.zip
export SMOOTH=0.0 POT_GUARD=0.6 DET_OPP=0.6 PING_MIN=1 PING_MAX=5 PITCH=0.0 SWING_OFF=0.0

if [ ! -f "$B" ]; then
    echo "missing saved champion $B" >&2
    exit 1
fi
cp "$B" "$M"

run() {   # name, steps, bonus, entropy, drill_scale, learning_rate, earlier versions...
    name=$1 steps=$2 bonus=$3 entropy=$4 scale=$5 lr=$6; shift 6
    echo "== pressure2_$name  $(date)"
    DRILL_SCALE=$scale ./venv/bin/python3 examples/train_pressure.py --steps "$steps" --bonus "$bonus" \
        --entropy "$entropy" --learning-rate "$lr" --model "$M" --league "$@" || echo "stage $name failed"
    cp "$M" "pvprl_arsenal_pressure2_${name}.zip"
}

run s1 15000000 0.20 0.006 0.70 0.00025 "$B"
run s2 15000000 0.00 0.004 0.30 0.00012 "$B" pvprl_arsenal_pressure2_s1.zip
run s3 12000000 0.00 0.003 0.20 0.00008 "$B" pvprl_arsenal_pressure2_s1.zip pvprl_arsenal_pressure2_s2.zip
echo "== comparing  $(date)"
./venv/bin/python3 examples/h2h_pressure.py pvprl_arsenal_pressure2_s1.zip "$B"
./venv/bin/python3 examples/h2h_pressure.py pvprl_arsenal_pressure2_s2.zip "$B"
./venv/bin/python3 examples/h2h_pressure.py pvprl_arsenal_pressure2_s3.zip "$B"
echo "== finished  $(date)"
