#!/bin/sh
# Teaches the vanilla potions, then hardens the bot against changing and exploiting opponents.
# Progress: dynamic.log
cd "$(dirname "$0")" || exit 1
M=pvprl_arsenal_ppo.zip
START=pvprl_arsenal_vanilla_start_ppo.zip
main() {   # name, steps, bonus, entropy, league...
    name=$1 steps=$2 bonus=$3 entropy=$4; shift 4
    echo "== $name  $(date)"
    ./venv/bin/python3 examples/train_drills.py --steps "$steps" --bonus "$bonus" \
        --entropy "$entropy" --league "$@" || echo "$name failed"
    cp "$M" "pvprl_arsenal_$name.zip"
}
exploit() {   # name, target, steps
    echo "== $1  $(date)"
    ./venv/bin/python3 examples/train_exploiter.py "$2" "pvprl_arsenal_$1.zip" --steps "$3" \
        || echo "$1 failed"
}
cp "$START" "$M"
main dyn1 80000000 0.3 0.012 $START
exploit exploiter1 pvprl_arsenal_dyn1.zip 40000000
main dyn2 100000000 0.1 0.01 pvprl_arsenal_exploiter1.zip pvprl_arsenal_dyn1.zip $START
exploit exploiter2 pvprl_arsenal_dyn2.zip 40000000
main dyn3 80000000 0.0 0.007 pvprl_arsenal_exploiter2.zip pvprl_arsenal_exploiter1.zip pvprl_arsenal_dyn2.zip
echo "== measuring  $(date)"
# the same effort spent beating the final bot: the less it wins, the fewer holes are left
exploit probe_final pvprl_arsenal_dyn3.zip 40000000
exploit probe_start pvprl_arsenal_dyn1.zip 40000000
./venv/bin/python3 examples/night_report.py $START pvprl_arsenal_dyn2.zip pvprl_arsenal_dyn3.zip
echo "== finished  $(date)"
