#!/usr/bin/env bash
# Run on hermit, from any directory. Only replace built artifacts after a clean link.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
host=100.73.247.126
port=8741
node=fungj@$host
dest=projects/pcb-placer/cloister/cpp
python=../../.venv/bin/python
ssh_opts=(-o BatchMode=yes -o ConnectTimeout=5)
export RSYNC_RSH="ssh ${ssh_opts[*]}"

# Do not build stale remote sources if the checkout is incomplete.
for file in Makefile rf_{geom,router,prep,solver,capi,server}.cpp rf_{types,wire}.hpp rf_capi.h; do
    [[ -s $file ]] || { printf 'missing %s/%s\n' "$PWD" "$file" >&2; exit 1; }
done
[[ -x $python ]] || { printf 'missing interpreter: %s\n' "$python" >&2; exit 1; }
exec 9<.
flock -n 9 || { printf 'another deployment is active\n' >&2; exit 1; }
ssh "${ssh_opts[@]}" "$node" "mkdir -p '$dest'"
rsync -az --checksum --exclude='*.o' --exclude='*.so' --exclude='*.new' \
    --exclude='routeflow_server*' --exclude='*.log' --exclude='*.pid' ./ "$node:$dest/"
ssh "${ssh_opts[@]}" "$node" "cd '$dest' && make -B -j2 all"

# Never write into the inode of a library already mapped by a local Python process.
staged=$(mktemp "$PWD/librouteflow.so.XXXXXXXX.new")
trap 'rm -f -- "$staged"' EXIT
rsync -a "$node:$dest/librouteflow.so" "$staged"
version=$("$python" -B - "$staged" <<'PY'
import ctypes, sys
lib = ctypes.CDLL(sys.argv[1])
lib.rf_version_string.restype = ctypes.c_char_p
lib.rf_solve_binary, lib.rf_free_buffer
print(lib.rf_version_string().decode())
PY
)
mv -f -- "$staged" librouteflow.so

ssh "${ssh_opts[@]}" "$node" bash -s -- "$dest" "$host" "$port" <<'REMOTE'
set -euo pipefail
cd -- "$1"
pidfile=routeflow_server.pid
if [[ -s $pidfile ]]; then
    read -r pid < "$pidfile"
    [[ $pid =~ ^[1-9][0-9]*$ ]] || { printf 'invalid %s\n' "$pidfile" >&2; exit 1; }
    if kill -0 "$pid" 2>/dev/null; then
        # make atomically renamed the executable, so the old mapping may be unlinked.
        exe=$(readlink "/proc/$pid/exe")
        [[ ${exe% (deleted)} == "$PWD/routeflow_server" ]] || {
            printf 'refusing to stop unrelated PID %s (%s)\n' "$pid" "$exe" >&2; exit 1;
        }
        kill -TERM "$pid"
        for ((i=0; i<100; i++)); do
            [[ -e /proc/$pid/exe ]] || break
            sleep .05
        done
        [[ ! -e /proc/$pid/exe ]] || { printf 'stop timed out\n' >&2; exit 1; }
    fi
fi
nohup ./routeflow_server "$2" "$3" </dev/null >routeflow_server.log 2>&1 &
pid=$!
printf '%s\n' "$pid" > "$pidfile"
sleep .1
kill -0 "$pid" || { printf 'startup failed: %s/routeflow_server.log\n' "$PWD" >&2; exit 1; }
REMOTE

# Exercise the real transport from hermit, not a remote loopback or local fallback.
cd ../..
.venv/bin/python -B - "$host:$port" "$version" <<'PY'
import sys, time
from cloister.routeflow import RemoteSolverClient
with RemoteSolverClient(sys.argv[1], connect_timeout=.5) as client:
    for attempt in range(10):
        try:
            health = client.health()
            break
        except OSError:
            if attempt == 9:
                raise
            time.sleep(.2)
    prefix, version, threads = health.split(':', 2)
    if prefix != 'OK' or version != sys.argv[2] or int(threads) < 1:
        raise SystemExit(f'unexpected health response: {health!r}')
    print(f'{sys.argv[1]} {health}')
PY
