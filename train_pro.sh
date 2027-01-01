#!/bin/sh
# After train_dynamic.sh: drills for every technique, then hardening against exploiters,
# with a price on key mashing. Progress: pro.log
cd "$(dirname "$0")" || exit 1
while ! grep -q "== finished" dynamic.log; do
    pgrep -f train_dynamic.sh >/dev/null || break
    sleep 60
done
M=pvprl_arsenal_ppo.zip
cp pvprl_arsenal_best_ppo.zip pvprl_arsenal_before_pro_ppo.zip
cp pvprl_arsenal_best_ppo.zip "$M"
main() {   # name, steps, bonus, entropy, smooth, league...
    name=$1 steps=$2 bonus=$3 entropy=$4 smooth=$5; shift 5
    echo "== $name  $(date)"
    SMOOTH=$smooth ./venv/bin/python3 examples/train_pro.py --steps "$steps" --bonus "$bonus" \
        --entropy "$entropy" --league "$@" || echo "$name failed"
    cp "$M" "pvprl_arsenal_$name.zip"
    ./venv/bin/python3 examples/exam.py "pvprl_arsenal_$name.zip"
}
exploit() {   # name, target
    echo "== $1  $(date)"
    ./venv/bin/python3 examples/train_exploiter.py "$2" "pvprl_arsenal_$1.zip" --steps 40000000 \
        || echo "$1 failed"
}
B=pvprl_arsenal_before_pro_ppo.zip
main pro1 180000000 1.0 0.014 0.001 $B
exploit exploiter3 pvprl_arsenal_pro1.zip
main pro2 180000000 0.5 0.01 0.003 pvprl_arsenal_exploiter3.zip pvprl_arsenal_pro1.zip $B
exploit exploiter4 pvprl_arsenal_pro2.zip
main pro3 150000000 0.15 0.006 0.004 pvprl_arsenal_exploiter4.zip pvprl_arsenal_exploiter3.zip pvprl_arsenal_pro2.zip $B
echo "== comparing  $(date)"
./venv/bin/python3 examples/night_report.py $B pvprl_arsenal_pro2.zip pvprl_arsenal_pro3.zip
echo "== finished  $(date)"
