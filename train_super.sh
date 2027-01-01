#!/bin/sh
# Golden apples, shield, grapple, pearl catches and the choice of mace. Progress: super.log
cd "$(dirname "$0")" || exit 1
M=pvprl_arsenal_ppo.zip
B=pvprl_arsenal_before_super_ppo.zip
cp pvprl_arsenal_best_ppo.zip "$B"
cp "$B" "$M"
main() {   # name, steps, bonus, entropy, smooth, league...
    name=$1 steps=$2 bonus=$3 entropy=$4 smooth=$5; shift 5
    echo "== $name  $(date)"
    SMOOTH=$smooth ./venv/bin/python3 examples/train_super.py --steps "$steps" --bonus "$bonus" \
        --entropy "$entropy" --league "$@" || echo "$name failed"
    cp "$M" "pvprl_arsenal_$name.zip"
    ./venv/bin/python3 examples/exam.py "pvprl_arsenal_$name.zip"
}
main super1 220000000 1.0 0.014 0.001 $B pvprl_arsenal_pro3.zip
main super2 220000000 0.6 0.01 0.002 $B pvprl_arsenal_super1.zip
echo "== exploiter5  $(date)"
./venv/bin/python3 examples/train_exploiter.py pvprl_arsenal_super2.zip pvprl_arsenal_exploiter5.zip \
    --steps 40000000 || echo "exploiter5 failed"
main super3 220000000 0.25 0.007 0.003 pvprl_arsenal_exploiter5.zip pvprl_arsenal_super2.zip $B
echo "== comparing  $(date)"
./venv/bin/python3 examples/night_report.py $B pvprl_arsenal_super2.zip pvprl_arsenal_super3.zip
echo "== finished  $(date)"
