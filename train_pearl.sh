#!/bin/sh
# Fine-tunes a copy of the spear / mace champion so pearls can land on an airborne opponent.
# Never writes pvprl_arsenal_best_ppo.zip or pvprl_arsenal_ppo.zip.
# Progress: pearl.log
cd "$(dirname "$0")" || exit 1
M=pvprl_arsenal_pearl.zip
B=pvprl_arsenal_before_pearl.zip
export SMOOTH=0.0 POT_GUARD=0.6 DET_OPP=0.6 PING_MIN=1 PING_MAX=5 PEARL_MISS=0.04

if [ ! -f "$B" ]; then
    echo "missing saved champion $B" >&2
    exit 1
fi
if [ ! -f "$M" ]; then
    cp "$B" "$M"
fi

run() {   # name, steps, bonus, entropy, drill_scale, learning_rate, earlier versions...
    name=$1 steps=$2 bonus=$3 entropy=$4 scale=$5 lr=$6; shift 6
    echo "== pearl_$name  $(date)"
    DRILL_SCALE=$scale ./venv/bin/python3 examples/train_pearl.py --steps "$steps" --bonus "$bonus" \
        --entropy "$entropy" --learning-rate "$lr" --arenas 1024 --threads 3 \
        --model "$M" --league "$@" || echo "stage $name failed"
    cp "$M" "pvprl_arsenal_pearl_${name}.zip"
}

if [ ! -f pvprl_arsenal_pearl_s1.zip ]; then
    run s1 8000000 0.40 0.008 1.00 0.0004 "$B"
fi
if [ ! -f pvprl_arsenal_pearl_s2.zip ]; then
    # s1 still threw without looking up and lost head-to-head, so restart from the champion.
    cp "$B" "$M"
    run s2 16000000 0.35 0.007 0.75 0.0002 "$B"
fi
# s2 faced better but still threw level, so pay looking up at the lead point.
cp "$B" "$M"
export PEARL_MISS=0.10
run s3 10000000 0.35 0.007 0.80 0.0002 "$B"
echo "== comparing  $(date)"
./venv/bin/python3 examples/exam.py "pvprl_arsenal_pearl_s3.zip"
./venv/bin/python3 examples/h2h_pressure.py pvprl_arsenal_pearl_s3.zip "$B" 800
echo "== finished  $(date)"
