#!/bin/sh
# Trains the spear / mace bot in stages, then keeps the strongest. Progress: night.log
cd "$(dirname "$0")" || exit 1
M=pvprl_arsenal_ppo.zip
run() {   # name, steps, bonus, entropy, earlier versions...
    name=$1 steps=$2 bonus=$3 entropy=$4; shift 4
    echo "== stage $name  $(date)"
    ./venv/bin/python3 examples/train_arsenal.py --steps "$steps" --bonus "$bonus" \
        --entropy "$entropy" --league "$@" || echo "stage $name failed"
    cp "$M" "pvprl_arsenal_stage${name}_ppo.zip"
}
run 1 200000000 0.6 0.014 pvprl_arsenal_before_reach_ppo.zip
run 2 250000000 0.25 0.010 pvprl_arsenal_before_reach_ppo.zip pvprl_arsenal_stage1_ppo.zip
run 3 350000000 0.0 0.006 pvprl_arsenal_stage1_ppo.zip pvprl_arsenal_stage2_ppo.zip
echo "== comparing  $(date)"
./venv/bin/python3 examples/night_report.py pvprl_arsenal_before_drills_ppo.zip \
    pvprl_arsenal_stage1_ppo.zip pvprl_arsenal_stage2_ppo.zip pvprl_arsenal_stage3_ppo.zip
echo "== finished  $(date)"
