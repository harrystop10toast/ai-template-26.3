#!/bin/sh
# Fine-tunes a grown copy of the spear / mace champion so pearls can land on an
# airborne opponent. Never writes pvprl_arsenal_best_ppo.zip or pvprl_arsenal_ppo.zip.
# Progress: grapple.log
cd "$(dirname "$0")" || exit 1
M=pvprl_arsenal_grapple.zip
B=pvprl_arsenal_before_grapple.zip
export SMOOTH=0.0 POT_GUARD=0.6 DET_OPP=0.6 PING_MIN=1 PING_MAX=5
export GRAPPLE_MISS=0.55 GRAPPLE_AIM=0.18

if [ ! -f "$B" ]; then
    echo "missing saved champion $B" >&2
    exit 1
fi
if [ ! -f "$M" ]; then
    echo "missing grown start model $M" >&2
    exit 1
fi

run() {   # name, steps, bonus, entropy, drill_scale, learning_rate, stage
    name=$1 steps=$2 bonus=$3 entropy=$4 scale=$5 lr=$6 stage=$7
    echo "== grapple_$name  $(date)"
    GRAPPLE_STAGE=$stage DRILL_SCALE=$scale ./venv/bin/python3 examples/train_grapple.py \
        --steps "$steps" --bonus "$bonus" --entropy "$entropy" --learning-rate "$lr" \
        --arenas 1024 --threads 3 --model "$M" --league "$B" || echo "stage $name failed"
    cp "$M" "pvprl_arsenal_grapple_${name}.zip"
}

if [ ! -f pvprl_arsenal_grapple_s1.zip ]; then
    run s1 4000000 0.20 0.010 1.00 0.00025 1
fi
if [ ! -f pvprl_arsenal_grapple_s2.zip ]; then
    run s2 6000000 0.15 0.008 0.85 0.00018 2
fi
if [ ! -f pvprl_arsenal_grapple_s3.zip ]; then
    run s3 6000000 0.10 0.006 0.70 0.00012 3
fi
echo "== comparing  $(date)"
./venv/bin/python3 examples/exam_grapple.py pvprl_arsenal_grapple_s3.zip 240
./venv/bin/python3 examples/exam.py pvprl_arsenal_grapple_s3.zip
./venv/bin/python3 examples/h2h_pressure.py pvprl_arsenal_grapple_s3.zip "$B" 800
echo "== finished  $(date)"
