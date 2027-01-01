#!/bin/sh
# Fine-tunes the spear / mace bot to recover aim and stop the live look-away loop.
# Progress: recover.log
cd "$(dirname "$0")" || exit 1
M=pvprl_arsenal_ppo.zip
B=pvprl_arsenal_before_recover.zip
export SMOOTH=0.0 POT_GUARD=0.6 DET_OPP=0.65 PING_MIN=1 PING_MAX=5 REVERSE=0.008 LOST=0.003

run() {   # name, steps, bonus, entropy, drill_scale, earlier versions...
    name=$1 steps=$2 bonus=$3 entropy=$4 scale=$5; shift 5
    echo "== recover_$name  $(date)"
    DRILL_SCALE=$scale ./venv/bin/python3 examples/train_recover.py --steps "$steps" --bonus "$bonus" \
        --entropy "$entropy" --model "$M" --league "$@" || echo "stage $name failed"
    cp "$M" "pvprl_arsenal_recover_${name}.zip"
}

run s1 8000000 0.08 0.004 0.35 "$B"
run s2 6000000 0.00 0.003 0.20 "$B" pvprl_arsenal_recover_s1.zip
echo "== comparing  $(date)"
./venv/bin/python3 examples/exam_recover.py pvprl_arsenal_recover_s2.zip "$B"
./venv/bin/python3 examples/exam_sword.py pvprl_arsenal_recover_s2.zip "$B"
./venv/bin/python3 examples/exam_strict.py pvprl_arsenal_recover_s2.zip
echo "== finished  $(date)"
