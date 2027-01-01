#!/bin/sh
# Waits for train_potions.sh, then adds the apple and spear-charge drills. Progress: drills.log
cd "$(dirname "$0")" || exit 1
while ! grep -q "== finished" potions.log; do
    pgrep -f train_potions.sh >/dev/null || break
    sleep 60
done
M=pvprl_arsenal_ppo.zip
cp "$M" pvprl_arsenal_before_drills2_ppo.zip
run() {   # name, steps, bonus, entropy
    echo "== stage $1  $(date)"
    ./venv/bin/python3 examples/train_drills.py --steps "$2" --bonus "$3" --entropy "$4" \
        --league pvprl_arsenal_before_drills2_ppo.zip || echo "stage $1 failed"
    cp "$M" "pvprl_arsenal_drills$1_ppo.zip"
}
run 1 200000000 0.6 0.012
run 2 80000000 0.1 0.007
echo "== comparing  $(date)"
# keeps whichever wins head to head, so a worse result does not replace the best
./venv/bin/python3 examples/night_report.py pvprl_arsenal_before_drills2_ppo.zip \
    pvprl_arsenal_drills1_ppo.zip pvprl_arsenal_drills2_ppo.zip
echo "== finished  $(date)"
