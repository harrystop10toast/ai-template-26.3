#!/bin/sh
# Fine-tunes the spear / mace bot on advanced sword techniques, then keeps the strongest.
# Progress: sword.log
cd "$(dirname "$0")" || exit 1
M=pvprl_arsenal_ppo.zip
B=pvprl_arsenal_before_sword.zip
export SMOOTH=0.0 POT_GUARD=0.6 DET_OPP=0.6 PING_MIN=1 PING_MAX=5

run() {   # name, steps, bonus, entropy, drill_scale, earlier versions...
    name=$1 steps=$2 bonus=$3 entropy=$4 scale=$5; shift 5
    echo "== sword_$name  $(date)"
    DRILL_SCALE=$scale ./venv/bin/python3 examples/train_sword.py --steps "$steps" --bonus "$bonus" \
        --entropy "$entropy" --model "$M" --league "$@" || echo "stage $name failed"
    cp "$M" "pvprl_arsenal_sword_${name}.zip"
}

run s1 20000000 0.40 0.008 1.00 "$B" pvprl_arsenal_gm5_final.zip
run s2 15000000 0.15 0.006 0.45 "$B" pvprl_arsenal_sword_s1.zip
run s3 15000000 0.00 0.005 0.25 "$B" pvprl_arsenal_sword_s1.zip pvprl_arsenal_sword_s2.zip
echo "== comparing  $(date)"
./venv/bin/python3 examples/exam_sword.py pvprl_arsenal_sword_s3.zip "$B"
./venv/bin/python3 examples/exam_strict.py pvprl_arsenal_sword_s3.zip
./venv/bin/python3 examples/night_report.py "$B" pvprl_arsenal_sword_s1.zip \
    pvprl_arsenal_sword_s2.zip pvprl_arsenal_sword_s3.zip
echo "== finished  $(date)"
