#!/usr/bin/env bash
# Build libslime.so (x86-64-v3) + CUDA/C++20 slime_server on a remote Linux build/GPU host,
# pull libslime.so back locally, restart slime_server, and verify health + CUDA Physarum RPC.
#
# Usage:
#   SLIME_REMOTE_HOST=<host-or-ip> [SLIME_REMOTE_USER=$USER] [SLIME_REMOTE_PORT=8741] \
#     [SLIME_REMOTE_DIR=projects/slime/slime/cpp] ./slime/cpp/build_and_deploy.sh
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

host="${SLIME_REMOTE_HOST:-${1:-}}"
if [[ -z $host ]]; then
    printf 'usage: SLIME_REMOTE_HOST=<host-or-ip> %s\n' "$0" >&2
    exit 1
fi
user="${SLIME_REMOTE_USER:-$USER}"
port="${SLIME_REMOTE_PORT:-8741}"
dest="${SLIME_REMOTE_DIR:-projects/slime/slime/cpp}"
node="${user}@${host}"

if [[ -n ${SLIME_PYTHON:-} ]]; then
    python="$SLIME_PYTHON"
elif [[ -x ../../.venv/bin/python ]]; then
    python="$(cd ../.. && pwd)/.venv/bin/python"
else
    python="$(command -v python3)"
fi

ssh_opts=(-o BatchMode=yes -o ConnectTimeout=5)
export RSYNC_RSH="ssh ${ssh_opts[*]}"

for file in Makefile slime_{geom,router,prep,solver,capi,server}.cpp slime_{types,wire}.hpp slime_capi.h physarum_cuda.cu; do
    [[ -s $file ]] || { printf 'missing %s/%s\n' "$PWD" "$file" >&2; exit 1; }
done
[[ -x $python ]] || { printf 'missing interpreter: %s\n' "$python" >&2; exit 1; }
exec 9<.
flock -n 9 || { printf 'another deployment is active\n' >&2; exit 1; }

ssh "${ssh_opts[@]}" "$node" "mkdir -p '$dest'"
rsync -az --checksum --exclude='*.o' --exclude='*.so' --exclude='*.new' \
    --exclude='slime_server' --exclude='*.log' --exclude='*.pid' ./ "$node:$dest/"
ssh "${ssh_opts[@]}" "$node" "cd '$dest' && make -B -j2 all"

staged=$(mktemp "$PWD/libslime.so.XXXXXXXX.new")
trap 'rm -f -- "$staged"' EXIT
rsync -a "$node:$dest/libslime.so" "$staged"
version=$("$python" -B - "$staged" <<'PY'
import ctypes, sys
lib = ctypes.CDLL(sys.argv[1])
lib.slime_version_string.restype = ctypes.c_char_p
lib.slime_solve_binary, lib.slime_free_buffer, lib.slime_physarum_solve_binary
print(lib.slime_version_string().decode())
PY
)
mv -f -- "$staged" libslime.so

ssh "${ssh_opts[@]}" "$node" bash -s -- "$dest" "$host" "$port" <<'REMOTE'
set -euo pipefail
cd -- "$1"
pidfile=slime_server.pid
if [[ -s $pidfile ]]; then
    read -r pid < "$pidfile"
    [[ $pid =~ ^[1-9][0-9]*$ ]] || { printf 'invalid %s\n' "$pidfile" >&2; exit 1; }
    if kill -0 "$pid" 2>/dev/null; then
        exe=$(readlink "/proc/$pid/exe")
        [[ ${exe% (deleted)} == "$PWD/slime_server" ]] || {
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
nohup ./slime_server "$2" "$3" </dev/null >slime_server.log 2>&1 &
pid=$!
printf '%s\n' "$pid" > "$pidfile"
sleep .15
kill -0 "$pid" || { printf 'startup failed: %s/slime_server.log\n' "$PWD" >&2; exit 1; }
REMOTE

cd ../..
"$python" -B - "$host:$port" "$version" <<'PY'
import sys, time
import numpy as np
from slime.engine import RemoteSolverClient
from slime.route.physarum import decode_physarum_response, encode_physarum_request

with RemoteSolverClient(sys.argv[1], connect_timeout=.5, timeout=15.0) as client:
    for attempt in range(10):
        try:
            health = client.health()
            break
        except OSError:
            if attempt == 9:
                raise
            time.sleep(.2)
    parts = health.split(':')
    if parts[0] != 'OK' or parts[1] != sys.argv[2] or int(parts[2]) < 1:
        raise SystemExit(f'unexpected health response: {health!r}')
    print(f'{sys.argv[1]} {health}')

    if ':cuda=1' in health:
        nx, ny, nl, K = 32, 24, 2, 4
        valid = np.ones((nl, ny, nx), dtype=np.uint8)
        resist = np.ones((nl, ny, nx), dtype=np.float32)
        sources = np.zeros((K, nl, ny, nx), dtype=np.float32)
        for k in range(K):
            sources[k, 0, 3 + k * 4, 3] = +0.5
            sources[k, 0, 3 + k * 4, nx - 4] = -0.5
        req = encode_physarum_request(nx, ny, nl, 1.0, 10, 1.24, 0.45, 2.8, valid, resist, sources)
        tot, flw, gpu_ms = decode_physarum_response(client.physarum_binary(req), nx, ny, nl, K)
        assert tot.shape == (nl, ny, nx) and flw.shape == (K, nl, ny, nx)
        assert float(tot.max()) > 0.5 and float(flw.max()) > 0.5
        print(f'CUDA Physarum live check OK: {nx}x{ny}x{nl} x {K} comms -> {gpu_ms:.2f} ms')
PY
