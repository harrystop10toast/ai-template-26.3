#!/bin/sh
# Train the learned pearl grapple from the champion (examples/train_grapple_win.py).
# Detaches itself under caffeinate, restarts after a crash and resumes from the saved state.
# Never writes the champion files.
#
#   ./train_grapple_win.sh [extra trainer arguments]
#   tail -f runs/grapple/train.log
#
# ROOT is the checkout that holds the champion zips and venv (default: this one).
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${ROOT:-$HERE}
PY=$ROOT/venv/bin/python3
RUN=$HERE/runs/grapple
LOG=$RUN/train.log
CHAMPION=$ROOT/pvprl_arsenal_best_ppo.zip
mkdir -p "$RUN"

if [ "${GRAPPLE_DETACHED:-}" != 1 ]; then
    if [ -f "$RUN/pid" ] && kill -0 "$(cat "$RUN/pid")" 2>/dev/null; then
        echo "already running as pid $(cat "$RUN/pid")" >&2
        exit 1
    fi
    GRAPPLE_DETACHED=1 ROOT=$ROOT "$PY" - "$HERE/train_grapple_win.sh" "$LOG" "$RUN/pid" "$@" <<'PY'
import subprocess, sys
script, log, pidfile, *extra = sys.argv[1:]
child = subprocess.Popen(["/usr/bin/caffeinate", "-ims", "/bin/sh", script, *extra],
                         stdin=subprocess.DEVNULL, stdout=open(log, "a"),
                         stderr=subprocess.STDOUT, start_new_session=True)
open(pidfile, "w").write(f"{child.pid}\n")
print(f"training detached as pid {child.pid}; log: {log}")
PY
    exit 0
fi

cd "$HERE"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
[ -f "$RUN/aim.pt" ] || "$PY" examples/train_grapple_aim.py "$CHAMPION" "$RUN/aim.pt"

OLDER=""
for name in before_recover sword_s5 gm3 pro3; do
    [ -f "$ROOT/pvprl_arsenal_$name.zip" ] && OLDER="$OLDER $ROOT/pvprl_arsenal_$name.zip"
done

failures=0
while [ "$failures" -lt 20 ]; do
    # shellcheck disable=SC2086
    if "$PY" examples/train_grapple_win.py --champion "$CHAMPION" --aim "$RUN/aim.pt" \
        --out "$RUN/pvprl_arsenal_grapplewin_ppo.zip" --older $OLDER "$@"; then
        exit 0
    fi
    failures=$((failures + 1))
    echo "$(date '+%H:%M:%S') trainer exited with an error; restart $failures in 30s"
    sleep 30
done
exit 1
