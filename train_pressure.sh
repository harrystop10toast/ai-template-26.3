#!/bin/sh
# Fine-tunes a copy of the spear / mace champion on fight-pressure techniques.
# Never writes pvprl_arsenal_best_ppo.zip or pvprl_arsenal_ppo.zip.
# Progress: pressure.log
cd "$(dirname "$0")" || exit 1
M=pvprl_arsenal_pressure.zip
B=pvprl_arsenal_before_pressure.zip
export SMOOTH=0.0 POT_GUARD=0.6 DET_OPP=0.6 PING_MIN=1 PING_MAX=5

if [ ! -f "$B" ]; then
    echo "missing saved champion $B" >&2
    exit 1
fi
if [ ! -f "$M" ]; then
    cp "$B" "$M"
fi

run() {   # name, steps, bonus, entropy, drill_scale, learning_rate, earlier versions...
    name=$1 steps=$2 bonus=$3 entropy=$4 scale=$5 lr=$6; shift 6
    echo "== pressure_$name  $(date)"
    DRILL_SCALE=$scale ./venv/bin/python3 examples/train_pressure.py --steps "$steps" --bonus "$bonus" \
        --entropy "$entropy" --learning-rate "$lr" --model "$M" --league "$@" || echo "stage $name failed"
    cp "$M" "pvprl_arsenal_pressure_${name}.zip"
}

run s1 20000000 0.35 0.008 1.00 0.0004 "$B"
run s2 15000000 0.12 0.006 0.45 0.00025 "$B" pvprl_arsenal_pressure_s1.zip
run s3 15000000 0.00 0.005 0.25 0.00015 "$B" pvprl_arsenal_pressure_s1.zip pvprl_arsenal_pressure_s2.zip
echo "== comparing  $(date)"
./venv/bin/python3 examples/h2h_pressure.py pvprl_arsenal_pressure_s1.zip "$B"
./venv/bin/python3 examples/h2h_pressure.py pvprl_arsenal_pressure_s2.zip "$B"
./venv/bin/python3 examples/h2h_pressure.py pvprl_arsenal_pressure_s3.zip "$B"
echo "== finished  $(date)"
