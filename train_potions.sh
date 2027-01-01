#!/bin/sh
# Continues the spear / mace bot with potions and the tank sparring partner. Progress: potions.log
cd "$(dirname "$0")" || exit 1
M=pvprl_arsenal_ppo.zip
OLD=pvprl_arsenal_before_potions_ppo.zip
run() {   # name, steps, bonus, entropy, earlier versions...
    name=$1 steps=$2 bonus=$3 entropy=$4; shift 4
    echo "== stage $name  $(date)"
    ./venv/bin/python3 examples/train_arsenal.py --steps "$steps" --bonus "$bonus" \
        --entropy "$entropy" --league "$@" || echo "stage $name failed"
    cp "$M" "pvprl_arsenal_potions${name}_ppo.zip"
    # the newest stage is usable straight away
    cp "$M" pvprl_arsenal_best_ppo.zip
}
run 1 150000000 0.4 0.012 "$OLD"
run 2 150000000 0.0 0.007 "$OLD" pvprl_arsenal_potions1_ppo.zip
echo "== comparing  $(date)"
./venv/bin/python3 examples/night_report.py "$OLD" \
    pvprl_arsenal_potions1_ppo.zip pvprl_arsenal_potions2_ppo.zip
echo "== finished  $(date)"
