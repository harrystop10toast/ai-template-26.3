#!/bin/sh
# One command: start a local server, two Fabric clients, and two play processes
# so the current spear/mace champion fights itself. Leaves the windows open.
# Does not write pvprl_arsenal_best_ppo.zip or pvprl_arsenal_ppo.zip.
#
# To watch another checkpoint against the champion:
#   HOST_MODEL=/path/to/candidate.zip ./fight_bots.sh
# GAME_ROOT is the checkout holding the venv, champion and game files, when it is not this one.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
cd "${GAME_ROOT:-$HERE}" || exit 1
ROOT=$PWD
MODEL=$ROOT/pvprl_arsenal_best_ppo.zip
HOST_MODEL=${HOST_MODEL:-$MODEL}
GUEST_MODEL=${GUEST_MODEL:-$MODEL}
JAVA_BIN=${JAVA_HOME:+$JAVA_HOME/bin/java}
if [ ! -x "${JAVA_BIN:-}" ]; then
    JAVA_BIN=$(command -v java)
fi
HOST=BotHost
GUEST=BotGuest
PORT=25565
LOGDIR=$ROOT/run-fight
mkdir -p "$LOGDIR"

die() { echo "$*" >&2; exit 1; }

listening() {
    "$ROOT/venv/bin/python3" - "$1" <<'PY'
import socket, sys
port = int(sys.argv[1])
s = socket.socket()
s.settimeout(0.2)
try:
    s.connect(("127.0.0.1", port))
except OSError:
    sys.exit(1)
finally:
    s.close()
PY
}

wait_port() {
    port=$1
    label=$2
    i=0
    while [ "$i" -lt 180 ]; do
        if listening "$port"; then
            return 0
        fi
        i=$((i + 1))
        sleep 1
    done
    die "$label did not open port $port. See $LOGDIR"
}

log_has_since() {
    file=$1
    pattern=$2
    start=$3
    [ -f "$file" ] || return 1
    size=$(wc -c < "$file" | tr -d ' ')
    [ "$size" -gt "$start" ] || return 1
    tail -c +"$((start + 1))" "$file" | grep -q "$pattern"
}

wait_log_since() {
    file=$1
    pattern=$2
    start=$3
    label=$4
    i=0
    while [ "$i" -lt 180 ]; do
        if log_has_since "$file" "$pattern" "$start"; then
            return 0
        fi
        i=$((i + 1))
        sleep 1
    done
    die "$label did not become ready. See $file"
}

file_size() {
    if [ -f "$1" ]; then
        wc -c < "$1" | tr -d ' '
    else
        echo 0
    fi
}

stop_fight() {
    pkill -f "examples/arsenal_play.py --opponent $HOST" 2>/dev/null || true
    pkill -f "examples/arsenal_play.py --opponent $GUEST" 2>/dev/null || true
    pkill -f -- "--username $HOST" 2>/dev/null || true
    pkill -f -- "--username $GUEST" 2>/dev/null || true
    pkill -f "$ROOT/run-server/launch.cfg" 2>/dev/null || true
    i=0
    while [ "$i" -lt 30 ]; do
        if ! listening 25565 && ! listening 8765 && ! listening 8766; then
            return 0
        fi
        i=$((i + 1))
        sleep 1
    done
}

ensure_launch_files() {
    if [ -f "$ROOT/.gradle/loom-cache/launch.cfg" ] && [ -f "$ROOT/build/loom-cache/argFiles/runClient" ]; then
        return 0
    fi
    echo "Writing Fabric client launch files..."
    ./gradlew classes >/dev/null
    PVPRL_AUTOSTART=1 ./gradlew runClient --args="--username LaunchProbe" \
        >"$LOGDIR/launch-probe.log" 2>&1 &
    probe=$!
    i=0
    ready=0
    while [ "$i" -lt 180 ]; do
        if [ -f "$ROOT/.gradle/loom-cache/launch.cfg" ] && [ -f "$ROOT/build/loom-cache/argFiles/runClient" ]; then
            ready=1
            break
        fi
        i=$((i + 1))
        sleep 1
    done
    pkill -f -- "--username LaunchProbe" 2>/dev/null || true
    kill "$probe" 2>/dev/null || true
    sleep 2
    [ "$ready" -eq 1 ] || die "Gradle did not write the client launch files. See $LOGDIR/launch-probe.log"
}

prepare_guest() {
    mkdir -p "$ROOT/run2/config"
    [ -f "$ROOT/run/config/pvp-rl-env.json" ] || die "missing run/config/pvp-rl-env.json"
    cp "$ROOT/run/config/pvp-rl-env.json" "$ROOT/run2/config/pvp-rl-env.json"
    "$ROOT/venv/bin/python3" - "$ROOT/run2/config/pvp-rl-env.json" <<'PY'
import json, sys
path = sys.argv[1]
with open(path) as f:
    cfg = json.load(f)
cfg["port"] = 8766
with open(path, "w") as f:
    json.dump(cfg, f, indent=2)
    f.write("\n")
PY
}

prepare_server() {
    mkdir -p "$ROOT/run-server"
    printf 'eula=true\n' > "$ROOT/run-server/eula.txt"
    cat > "$ROOT/run-server/ops.json" <<EOF
[
  {"uuid": "1eba8ad2-a36e-32ef-95b9-50b7aebbef37", "name": "$HOST", "level": 4, "bypassesPlayerLimit": true},
  {"uuid": "310c916c-7771-3c20-bd1b-3ed1d255c9f1", "name": "$GUEST", "level": 4, "bypassesPlayerLimit": true}
]
EOF
    cat > "$ROOT/run-server/launch.cfg" <<EOF
commonProperties
	fabric.development=true
	log4j.configurationFile=$ROOT/.gradle/loom-cache/log4j.xml
	log4j2.formatMsgNoLookups=true
	fabric.defaultModDistributionNamespace=official
	fabric.defaultMixinRemapType=static
	fabric.log.disableAnsi=false
EOF
    if [ ! -f "$ROOT/run-server/server.properties" ]; then
        cat > "$ROOT/run-server/server.properties" <<'EOF'
online-mode=false
enforce-secure-profile=false
white-list=false
enforce-whitelist=false
server-port=25565
gamemode=survival
difficulty=hard
level-type=minecraft\:flat
generator-settings={}
spawn-protection=0
pause-when-empty-seconds=0
player-idle-timeout=0
pvp=true
enable-command-block=true
motd=pvprl bot fight
max-players=4
view-distance=8
simulation-distance=8
EOF
    else
        # Keep an existing world, but make sure the two offline bot names can join and kit.
        "$ROOT/venv/bin/python3" - "$ROOT/run-server/server.properties" <<'PY'
from pathlib import Path
import sys
path = Path(sys.argv[1])
text = path.read_text()
repl = {
    "online-mode": "false",
    "enforce-secure-profile": "false",
    "white-list": "false",
    "enforce-whitelist": "false",
    "pause-when-empty-seconds": "0",
    "spawn-protection": "0",
    "pvp": "true",
}
lines = []
seen = set()
for line in text.splitlines():
    key = line.split("=", 1)[0] if "=" in line and not line.startswith("#") else None
    if key in repl:
        lines.append(f"{key}={repl[key]}")
        seen.add(key)
    else:
        lines.append(line)
for key, value in repl.items():
    if key not in seen:
        lines.append(f"{key}={value}")
path.write_text("\n".join(lines) + "\n")
PY
    fi
}

# Start a process in its own session so it keeps running after this script exits.
start_bg() {
    name=$1
    shift
    "$ROOT/venv/bin/python3" - "$LOGDIR/$name.log" "$LOGDIR/$name.pid" "${FIGHT_CWD:-$ROOT}" "$@" <<'PY'
import os, sys
log, pidfile, cwd = sys.argv[1:4]
cmd = sys.argv[4:]
if os.fork() > 0:
    os._exit(0)
os.setsid()
if os.fork() > 0:
    os._exit(0)
os.chdir(cwd)
os.umask(0)
fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
os.dup2(fd, 1)
os.dup2(fd, 2)
devnull = os.open("/dev/null", os.O_RDONLY)
os.dup2(devnull, 0)
with open(pidfile, "w") as f:
    f.write(str(os.getpid()))
os.execvp(cmd[0], cmd)
PY
    i=0
    while [ "$i" -lt 20 ]; do
        if [ -s "$LOGDIR/$name.pid" ]; then
            return 0
        fi
        i=$((i + 1))
        sleep 0.1
    done
    die "failed to start $name"
}

[ -x "$ROOT/venv/bin/python3" ] || die "missing venv/bin/python3"
[ -f "$HOST_MODEL" ] || die "missing $HOST_MODEL"
[ -f "$GUEST_MODEL" ] || die "missing $GUEST_MODEL"
[ -n "$JAVA_BIN" ] || die "Java 25 is required"
"$JAVA_BIN" -version 2>&1 | grep -q 'version "25' || die "Java 25 is required, found: $("$JAVA_BIN" -version 2>&1 | head -1)"

echo "Stopping any earlier bot fight..."
stop_fight
ensure_launch_files
prepare_guest
prepare_server

echo "Starting the local server..."
server_log=$ROOT/run-server/logs/latest.log
server_mark=$(file_size "$server_log")
# The dedicated server must run with cwd run-server so it uses that world.
FIGHT_CWD=$ROOT/run-server start_bg server "$JAVA_BIN" \
    -Dfabric.dli.config="$ROOT/run-server/launch.cfg" \
    -Dfabric.dli.env=server \
    -Dfabric.dli.main=net.fabricmc.loader.impl.launch.knot.KnotServer \
    @"$ROOT/build/loom-cache/argFiles/runClient" \
    --sun-misc-unsafe-memory-access=allow --enable-native-access=ALL-UNNAMED \
    -Dfile.encoding=UTF-8 net.fabricmc.devlaunchinjector.Main nogui
unset FIGHT_CWD
# Minecraft usually rotates latest.log on boot. If it does, search the new file from the start.
i=0
server_ready=0
while [ "$i" -lt 180 ]; do
    if listening 25565 && [ -f "$server_log" ] && grep -q 'Done (' "$server_log"; then
        if [ "$(file_size "$server_log")" -le "$server_mark" ] || log_has_since "$server_log" 'Done (' "$server_mark"; then
            server_ready=1
            break
        fi
    fi
    i=$((i + 1))
    sleep 1
done
[ "$server_ready" -eq 1 ] || die "server did not become ready. See $LOGDIR/server.log"

echo "Starting $HOST..."
join_mark=$(file_size "$server_log")
start_bg host env PVPRL_AUTOSTART=1 ./gradlew runClient \
    --args="--username $HOST --quickPlayMultiplayer 127.0.0.1:$PORT"
wait_port 8765 "$HOST"

echo "Starting $GUEST..."
start_bg guest env PVPRL_AUTOSTART=1 "$JAVA_BIN" \
    -Dfabric.dli.config="$ROOT/.gradle/loom-cache/launch.cfg" \
    -Dfabric.dli.env=client \
    -Dfabric.dli.main=net.fabricmc.loader.impl.launch.knot.KnotClient \
    @"$ROOT/build/loom-cache/argFiles/runClient" \
    -XX:StackShadowPages=32 -XstartOnFirstThread \
    --sun-misc-unsafe-memory-access=allow --enable-native-access=ALL-UNNAMED \
    -Dfile.encoding=UTF-8 net.fabricmc.devlaunchinjector.Main \
    --username "$GUEST" \
    --gameDir "$ROOT/run2" \
    --quickPlayMultiplayer "127.0.0.1:$PORT"
wait_port 8766 "$GUEST"
wait_log_since "$server_log" "$HOST joined the game" "$join_mark" "$HOST"
wait_log_since "$server_log" "$GUEST joined the game" "$join_mark" "$GUEST"

echo "Starting both bots..."
start_bg play-host env PYTHONUNBUFFERED=1 "$ROOT/venv/bin/python3" "$HERE/examples/arsenal_play.py" \
    --opponent "$GUEST" --setup --log-pearls --model "$HOST_MODEL" ${HOST_ARGS:-}
start_bg play-guest env PYTHONUNBUFFERED=1 "$ROOT/venv/bin/python3" "$HERE/examples/arsenal_play.py" \
    --opponent "$HOST" --url ws://127.0.0.1:8766 --own-kit --log-pearls --model "$GUEST_MODEL" ${GUEST_ARGS:-}

echo
echo "$HOST ($(basename "$HOST_MODEL")) and $GUEST ($(basename "$GUEST_MODEL")) are fighting."
echo "Leave the two Minecraft windows open to watch."
echo "Logs: $LOGDIR"
