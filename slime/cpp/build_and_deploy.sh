#!/usr/bin/env bash
# Build libslime.so (x86-64-v3) + CUDA/C++20 slime_server on a remote Linux build/GPU host,
# pull libslime.so back locally, restart slime_server (with rollback on health failure),
# and verify health (op=0), SL01 solve (op=1), and CUDA Physarum RPC (op=2, KT=1 and KT=4).
#
# Usage:
#   SLIME_REMOTE_HOST=<host-or-ip> [SLIME_REMOTE_USER=$USER] [SLIME_REMOTE_PORT=8741] \
#     [SLIME_REMOTE_DIR=projects/slime/slime/cpp] ./slime/cpp/build_and_deploy.sh
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
cpp_dir="$PWD"

host="${SLIME_REMOTE_HOST:-${1:-}}"
if [[ -z $host ]]; then
    printf 'usage: SLIME_REMOTE_HOST=<host-or-ip> %s\n' "$0" >&2
    exit 1
fi
user="${SLIME_REMOTE_USER:-$USER}"
port="${SLIME_REMOTE_PORT:-8741}"
dest="${SLIME_REMOTE_DIR:-projects/slime/slime/cpp}"

validate_ascii_re() {
    local LC_ALL=C
    [[ $1 =~ $2 ]]
}

sh_quote() {
    printf "'%s'" "${1//\'/\'\\\'\'}"
}

validate_ascii_re "$host" '^[A-Za-z0-9:][A-Za-z0-9._:-]*$' || {
    printf 'invalid SLIME_REMOTE_HOST: %q\n' "$host" >&2
    exit 1
}
validate_ascii_re "$user" '^[A-Za-z0-9_.-][A-Za-z0-9_.@-]*$' || {
    printf 'invalid SLIME_REMOTE_USER: %q\n' "$user" >&2
    exit 1
}
validate_ascii_re "$port" '^[1-9][0-9]*$' && (( port >= 1 && port <= 65535 )) || {
    printf 'invalid SLIME_REMOTE_PORT: %q\n' "$port" >&2
    exit 1
}
if [[ -z $dest || $dest == / || $dest == -* ]] || validate_ascii_re "$dest" '[[:cntrl:]]'; then
    printf 'invalid SLIME_REMOTE_DIR: %q\n' "$dest" >&2
    exit 1
fi

node="${user}@${host}"
q_dest=$(sh_quote "$dest")
q_host=$(sh_quote "$host")
q_port=$(sh_quote "$port")

if [[ -n ${SLIME_PYTHON:-} ]]; then
    python="$SLIME_PYTHON"
elif [[ -x ../../.venv/bin/python ]]; then
    python="$(cd ../.. && pwd)/.venv/bin/python"
else
    python="$(command -v python3)"
fi

ssh_opts=(-o BatchMode=yes -o ConnectTimeout=5)
export RSYNC_RSH="ssh -o BatchMode=yes -o ConnectTimeout=5"

for file in Makefile slime_{geom,router,prep,solver,capi,server}.cpp slime_{types,wire}.hpp slime_{capi,proto}.h physarum_cuda.cu; do
    [[ -s $file ]] || { printf 'missing %s/%s\n' "$cpp_dir" "$file" >&2; exit 1; }
done
[[ -x $python ]] || { printf 'missing interpreter: %s\n' "$python" >&2; exit 1; }
exec 9<.
flock -n 9 || { printf 'another deployment is active\n' >&2; exit 1; }

ssh "${ssh_opts[@]}" "$node" "bash -s -- $q_dest" <<'REMOTE'
set -euo pipefail
mkdir -p -- "$1"
REMOTE

rsync -azs --checksum --delete \
    --exclude='*.o' --exclude='*.d' --exclude='*.so' --exclude='*.so.bak' --exclude='*.new' \
    --exclude='slime_server' --exclude='slime_server.bak' \
    --exclude='*.log' --exclude='*.pid' \
    --exclude='test_geom_router' --exclude='test_prep' --exclude='test_solver' \
    ./ "$node:$dest/"

# Build into staging targets (.new) so a build failure leaves the running slime_server intact.
ssh "${ssh_opts[@]}" "$node" "bash -s -- $q_dest" <<'REMOTE'
set -euo pipefail
cd -- "$1"
rm -f -- slime_server.new libslime.so.new
make -j"$(nproc)" slime_server.new libslime.so.new
REMOTE

staged=$(mktemp "$cpp_dir/libslime.so.XXXXXXXX.new")
trap 'rm -f -- "$staged"' EXIT
rsync -as "$node:$dest/libslime.so.new" "$staged"
version=$("$python" -B - "$staged" <<'PY'
import ctypes, sys
lib = ctypes.CDLL(sys.argv[1])
lib.slime_version_string.restype = ctypes.c_char_p
lib.slime_solve_binary, lib.slime_free_buffer, lib.slime_physarum_solve_binary
print(lib.slime_version_string().decode())
PY
)

had_local_bak=0
if [[ -f "$cpp_dir/libslime.so" ]]; then
    cp -fp -- "$cpp_dir/libslime.so" "$cpp_dir/libslime.so.bak"
    had_local_bak=1
fi

remote_bak_flags=$(ssh "${ssh_opts[@]}" "$node" "bash -s -- $q_dest" <<'REMOTE'
set -euo pipefail
cd -- "$1"
had_srv_bak=0
had_lib_bak=0
if [[ -x slime_server ]]; then
    cp -fp -- slime_server slime_server.bak
    had_srv_bak=1
fi
if [[ -f libslime.so ]]; then
    cp -fp -- libslime.so libslime.so.bak
    had_lib_bak=1
fi
mv -f -- slime_server.new slime_server
mv -f -- libslime.so.new libslime.so
printf '%s %s\n' "$had_srv_bak" "$had_lib_bak"
REMOTE
)
read -r had_remote_srv_bak had_remote_lib_bak <<< "$remote_bak_flags"

mv -f -- "$staged" "$cpp_dir/libslime.so"

stop_remote() {
    ssh "${ssh_opts[@]}" "$node" "bash -s -- $q_dest" <<'REMOTE'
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
        # Wait up to 12 s (exceeds slime_server's 10 s clean drain deadline).
        for ((i=0; i<240; i++)); do
            kill -0 "$pid" 2>/dev/null || break
            sleep .05
        done
        if kill -0 "$pid" 2>/dev/null; then
            printf 'stop timed out for PID %s\n' "$pid" >&2
            exit 1
        fi
    fi
fi
REMOTE
}

restart_remote() {
    stop_remote
    ssh "${ssh_opts[@]}" "$node" "bash -s -- $q_dest $q_host $q_port" <<'REMOTE'
set -euo pipefail
cd -- "$1"
pidfile=slime_server.pid
nohup ./slime_server "$2" "$3" </dev/null >slime_server.log 2>&1 &
pid=$!
printf '%s\n' "$pid" > "$pidfile"
sleep .25
if ! kill -0 "$pid" 2>/dev/null; then
    printf 'startup failed: %s/slime_server.log\n' "$PWD" >&2
    cat slime_server.log >&2 || true
    exit 1
fi
REMOTE
}

rollback_remote() {
    printf 'deploy verification failed; rolling back local libslime.so and remote slime_server/libslime.so\n' >&2
    if [[ $had_local_bak -eq 1 && -f "$cpp_dir/libslime.so.bak" ]]; then
        local rb_tmp
        rb_tmp=$(mktemp "$cpp_dir/libslime.so.XXXXXXXX.rb")
        if cp -fp -- "$cpp_dir/libslime.so.bak" "$rb_tmp"; then
            mv -f -- "$rb_tmp" "$cpp_dir/libslime.so"
        else
            rm -f -- "$rb_tmp"
        fi
    else
        rm -f -- "$cpp_dir/libslime.so"
    fi

    if [[ $had_remote_lib_bak == "1" ]]; then
        ssh "${ssh_opts[@]}" "$node" "bash -s -- $q_dest" <<'REMOTE'
set -euo pipefail
cd -- "$1"
[[ -f libslime.so.bak ]] || { printf 'no backup libslime.so.bak available for rollback\n' >&2; exit 1; }
cp -fp -- libslime.so.bak libslime.so.rb
mv -f -- libslime.so.rb libslime.so
REMOTE
    else
        ssh "${ssh_opts[@]}" "$node" "bash -s -- $q_dest" <<'REMOTE' || true
set -euo pipefail
cd -- "$1"
rm -f -- libslime.so
REMOTE
    fi

    if [[ $had_remote_srv_bak == "1" ]]; then
        ssh "${ssh_opts[@]}" "$node" "bash -s -- $q_dest" <<'REMOTE'
set -euo pipefail
cd -- "$1"
[[ -x slime_server.bak ]] || { printf 'no backup binary available for rollback\n' >&2; exit 1; }
cp -fp -- slime_server.bak slime_server.rb
mv -f -- slime_server.rb slime_server
REMOTE
        restart_remote
    else
        stop_remote || true
        ssh "${ssh_opts[@]}" "$node" "bash -s -- $q_dest" <<'REMOTE' || true
set -euo pipefail
cd -- "$1"
rm -f -- slime_server
REMOTE
    fi
}

if ! restart_remote; then
    rollback_remote
    exit 1
fi

cd ../..
if ! "$python" -B - "$host:$port" "$version" <<'PY'
import struct, sys, time
import numpy as np
from slime.engine import RemoteSolverClient
from slime.route.physarum import decode_physarum_response, encode_physarum_request

def pack_str(s: str) -> bytes:
    b = s.encode('utf-8')
    return struct.pack('<I', len(b)) + b

def pack_rect(x0: int, y0: int, x1: int, y1: int) -> bytes:
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    out = [struct.pack('<I', len(pts))]
    for x, y in pts:
        out.append(struct.pack('<qq', x, y))
    out.append(struct.pack('<I', 0))  # 0 holes
    return b''.join(out)

def build_smoke_sl01() -> bytes:
    NM = 1_000_000
    w = [
        struct.pack('<4sI', b'SL01', 1),  # mode=1 (single seed)
        pack_str('smoke'),
        struct.pack('<c4qBqq', b'F', 250_000, 150_000, 150_000, 50_000, 0, 0, 0),
        struct.pack('<II', 0, 0),  # datum_x, datum_y
        struct.pack('<I', 1), pack_rect(0, 0, 20 * NM, 12 * NM),  # edge_polys
        struct.pack('<I', 1), pack_rect(NM, NM, 19 * NM, 11 * NM),  # allowed_polys
        struct.pack('<I', 0),  # ink_polys
        struct.pack('<I', 2),  # 2 parts: 1 fixed, 1 movable
    ]
    # Part 0: fixed at (4, 6)
    w += [
        struct.pack('<i', 0), pack_str('J1'), struct.pack('<Bqqd', 0x01, 4 * NM, 6 * NM, 0.0),
        pack_str('connector'), pack_rect(3 * NM, 5 * NM, 5 * NM, 7 * NM),
        struct.pack('<I', 0),  # allowed_angles
        struct.pack('<I', 0),  # pads
    ]
    # Part 1: movable at (10, 6)
    w += [
        struct.pack('<i', 1), pack_str('R1'), struct.pack('<Bqqd', 0x06, 10 * NM, 6 * NM, 0.0),
        pack_str('passive'), pack_rect(9 * NM, 5 * NM, 11 * NM, 7 * NM),
        struct.pack('<I', 0),  # allowed_angles
        struct.pack('<I', 0),  # pads
    ]
    # obstacles, moving_rules, nets, explicit_branches
    w += [struct.pack('<IIII', 0, 0, 0, 0)]
    # SolverConfig: 1 seed, cardinal, 0.25mm sat, 0.20mm detour, no ALNS
    w += [
        struct.pack('<II', 1, 42),
        struct.pack('<iqdBdiidi', 0, 250_000, 0.20, 0, 0.0, 2, 4, 1.0, 1),
    ]
    # explicit_nuclei, explicit_couples, incremental=0, warm_poses, dirty_parts
    w += [struct.pack('<II', 0, 0), struct.pack('<BII', 0, 0, 0)]
    return b''.join(w)

def run_cuda_smoke(client: RemoteSolverClient, nx: int, ny: int, nl: int, K: int, label: str) -> None:
    valid = np.ones((nl, ny, nx), dtype=np.uint8)
    resist = np.ones((nl, ny, nx), dtype=np.float32)
    sources = np.zeros((K, nl, ny, nx), dtype=np.float32)
    stride = max(1, (ny - 6) // max(1, K))
    for k in range(K):
        row = 3 + (k * stride) % max(1, ny - 6)
        sources[k, k % nl, row, 3] = +0.5
        sources[k, (k + 1) % nl, row, nx - 4] = -0.5
    req = encode_physarum_request(nx, ny, nl, 1.0, 10, 1.24, 0.45, 2.8, valid, resist, sources)
    tot, flw, gpu_ms = decode_physarum_response(client.physarum_binary(req), nx, ny, nl, K)
    if tot.shape != (nl, ny, nx) or flw.shape != (K, nl, ny, nx):
        raise SystemExit(f'{label}: unexpected shapes tot={tot.shape} flw={flw.shape}')
    if not (np.isfinite(tot).all() and np.isfinite(flw).all()):
        raise SystemExit(f'{label}: non-finite CUDA output')
    if float(tot.max()) <= 0.5 or not all(float(flw[k].max()) > 0.5 for k in range(K)):
        raise SystemExit(f'{label}: weak/missing flow tot_max={float(tot.max()):.4f}')
    print(f'CUDA Physarum live check OK ({label}): {nx}x{ny}x{nl} x {K} comms -> {gpu_ms:.2f} ms')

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

    # op=1 (SL01) live smoke check
    sl_resp = client.solve_binary(build_smoke_sl01())
    if len(sl_resp) < 9 or sl_resp[:4] != b'SLR1':
        raise SystemExit(f'unexpected SL01 response header: {sl_resp[:16]!r}')
    status, hard_ok = struct.unpack_from('<IB', sl_resp, 4)
    if status != 0 or hard_ok != 1:
        raise SystemExit(f'SL01 smoke failed: status={status} hard_ok={hard_ok}')
    print('SL01 live smoke check OK')

    # op=2 (PH01) live CUDA checks: KT=1 baseline, KT=4 tiled (K=20), and KT=4 partial-tile boundary (K=21, odd M)
    if ':cuda=1' in health:
        run_cuda_smoke(client, 32, 24, 2, 4, 'KT=1')
        run_cuda_smoke(client, 64, 56, 2, 20, 'KT=4 K=20')
        run_cuda_smoke(client, 63, 53, 2, 21, 'KT=4 K=21 partial-tile')
PY
then
    rollback_remote
    exit 1
fi
