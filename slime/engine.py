"""Slime C++ solver bridge. No library load or network I/O at import time.

Coordinates stay in integer nm; angles are KiCad degrees on both faces. SL01
part ids follow BoardSpec.parts insertion order, not sorted reference order.
Runs locally via `libslime.so` by default; set `SLIME_SOLVER_REMOTE=host:port`
(or pass `remote_url='host:port'`) to offload to a networked `slime_server`.
"""
from __future__ import annotations

import ctypes
import math
import socket
import struct
import threading
import time
import warnings
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from urllib.parse import urlsplit

import numpy as np
import shapely as sh

from .config import (
    DEFAULT_CONNECT_TIMEOUT_S,
    DEFAULT_DETOUR_GRID_MM,
    DEFAULT_GRID_NM,
    DEFAULT_REMOTE,
    MAX_WIRE_FRAME_BYTES,
    resolve_remote_url,
    resolve_slime_lib,
)
from .detour import BranchSpec, DetourResult
from .model import BoardSpec, NetSpec, Pose, architectural_metrics, verify_hard_geometry

# Bounds mirrored from slime/cpp/slime_proto.h so bad requests fail fast before transport.
_MAX_COORD_NM = 1_000_000_000_000
_MAX_GAP_NM = 1_000_000_000
_MAX_SEEDS = 32
_MAX_NUM_THREADS = 64
_MAX_PATHFINDER_ITERS = 200
_MAX_OT_ITERS = 500
_MAX_ALNS_BUDGET_MS = 600_000.0


_PIN_ROLE_TO_U8 = {
    '': 0,
    'unknown': 0,
    'gnd': 1,
    'power_in': 2,
    'power_out': 3,
    'output': 4,
    'input': 5,
    'bidirectional': 6,
    'passive': 7,
}


@dataclass(frozen=True)
class RelationHints:
    """Optional schematic-derived pin-relation hints serialized in SL02 frames."""

    decap_ties: Sequence[tuple[str, str, str]] = ()   # (cap_ref, owner_ref, owner_pad_num_or_empty)
    pin_roles: Sequence[tuple[str, str, str]] = ()    # (ref, pad_num, role_name)
    esd_parts: Sequence[str] = ()                     # ESD clamp refs


@dataclass(frozen=True)
class SlimeConfig:
    seeds: Sequence[int] = (42, 7, 13, 29)
    angle_mode: str | int = 'cardinal'
    sat_step_nm: int = DEFAULT_GRID_NM
    detour_grid_mm: float = DEFAULT_DETOUR_GRID_MM
    enable_cg_alns: bool = True
    alns_budget_ms: float = 250.
    pathfinder_iters: int = 4
    ot_max_iters: int = 12
    porosity_strength: float = 1.
    num_threads: int = 0
    explicit_nuclei: Sequence[str] = ()
    explicit_couples: Sequence[Sequence[str]] = ()
    circle_center_nm: tuple[int, int] | None = None
    warm_poses: Mapping[str, Pose] | None = None
    dirty_parts: Sequence[str] = ()
    remote_url: str | None = None
    verify: bool = False
    compute_metrics: bool = True
    physarum_feedback_epochs: int = 1
    relation_hints: RelationHints | None = None


def _polygons(g):
    """Flatten only where SL01 has a vector of polygons; never drop islands."""
    if g.is_empty:
        return
    if isinstance(g, sh.Polygon):
        yield g
    elif isinstance(g, (sh.MultiPolygon, sh.GeometryCollection)):
        for item in g.geoms:
            yield from _polygons(item)
    else:
        raise TypeError(f'expected polygonal geometry, got {g.geom_type}')


class _Writer:
    def __init__(self):
        self.buf = bytearray()

    def put(self, fmt, *args):
        self.buf.extend(struct.pack('<' + fmt, *args))

    def string(self, s):
        b = s.encode('utf-8')
        self.put('I', len(b))
        self.buf.extend(b)

    def vector(self, fmt, values):
        self.put('I', len(values))
        if len(values):
            self.put(f'{len(values)}{fmt}', *values)

    def ring(self, ring):
        # Shapely closes every ring. Slime accepts open rings, avoiding a zero-length edge.
        xy = sh.get_coordinates(ring)[:-1]
        if not 3 <= len(xy) <= 1_000_000 or not np.isfinite(xy).all():
            raise ValueError('invalid SL01 ring')
        if float(np.abs(xy).max()) > _MAX_COORD_NM:
            raise ValueError('SL01 ring coordinate exceeds +/-1 km bound')
        self.put('I', len(xy))
        self.buf.extend(np.rint(xy).astype('<i8').tobytes())

    def poly(self, g):
        if g.is_empty:
            self.put('II', 0, 0)
            return
        if not isinstance(g, sh.Polygon):
            pieces = list(_polygons(g))
            if len(pieces) != 1:
                raise ValueError('SL01 requires one polygon per court, fab or pad')
            g = pieces[0]
        self.ring(g.exterior)
        self.put('I', len(g.interiors))
        for hole in g.interiors:
            self.ring(hole)

    def polys(self, geoms):
        pieces = [p for g in geoms for p in _polygons(g)]
        self.put('I', len(pieces))
        for p in pieces:
            self.poly(p)


def _is_nonneg_int(value) -> bool:
    return type(value) is int and value >= 0


def _is_nonneg_finite(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def encode_board_request(spec: BoardSpec, config: SlimeConfig | None = None, *,
                         mode: int = 0, branches: Sequence[BranchSpec] = ()) -> bytes:
    """Serialize SL01 (0 portfolio, 1 single, 2 incremental) exactly as slime_wire.hpp."""
    cfg = config or SlimeConfig()
    if isinstance(cfg.angle_mode, bool):
        raise ValueError('angle_mode must not be a bool')
    if isinstance(mode, bool) or mode not in (0, 1, 2):
        raise ValueError('invalid solve mode')
    angle = {'cardinal': 0, 'octilinear': 1, 'radial_rim': 2}.get(cfg.angle_mode, cfg.angle_mode)
    if spec.face not in ('F', 'B') or type(angle) is not int or angle not in (0, 1, 2):
        raise ValueError('invalid face or angle mode')
    if (
        isinstance(cfg.seeds, (str, bytes))
        or not cfg.seeds
        or len(cfg.seeds) > _MAX_SEEDS
        or any(type(s) is not int or not 0 <= s <= 0xFFFFFFFF for s in cfg.seeds)
    ):
        raise ValueError(f'seeds must be 1..{_MAX_SEEDS} uint32 integers')
    if (
        type(cfg.sat_step_nm) is not int
        or cfg.sat_step_nm <= 0
        or not _is_nonneg_finite(cfg.detour_grid_mm)
        or cfg.detour_grid_mm < 1e-6
        or not _is_nonneg_int(cfg.num_threads)
        or cfg.num_threads > _MAX_NUM_THREADS
        or not _is_nonneg_finite(cfg.alns_budget_ms)
        or cfg.alns_budget_ms > _MAX_ALNS_BUDGET_MS
        or not _is_nonneg_finite(cfg.porosity_strength)
        or not _is_nonneg_int(cfg.pathfinder_iters)
        or cfg.pathfinder_iters > _MAX_PATHFINDER_ITERS
        or not _is_nonneg_int(cfg.ot_max_iters)
        or cfg.ot_max_iters > _MAX_OT_ITERS
    ):
        raise ValueError('invalid grid, thread count, iteration count, porosity or ALNS budget')
    for gap_name, gap_val in (
        ('gap_nm', spec.gap_nm),
        ('copper_gap_nm', spec.copper_gap_nm),
        ('ink_pad_gap_nm', spec.ink_pad_gap_nm),
        ('ink_fab_gap_nm', spec.ink_fab_gap_nm),
    ):
        if type(gap_val) is not int or not 0 <= gap_val <= _MAX_GAP_NM:
            raise ValueError(f'invalid {gap_name}: {gap_val!r}')
    if (spec.edge_poly is None or spec.edge_poly.is_empty) and (
        spec.allowed_poly is None or spec.allowed_poly.is_empty
    ):
        raise ValueError('missing board outline')
    if (
        spec.symmetry_x_nm is not None
        or spec.symmetry_y_nm is not None
        or spec.fixed_pair_exceptions
    ):
        warnings.warn(
            'SL01 wire format does not serialize symmetry_x_nm, symmetry_y_nm, '
            'or fixed_pair_exceptions; these fields will be ignored by the C++ solver.',
            UserWarning,
            stacklevel=2,
        )
    warm = cfg.warm_poses or {}
    if warm and warm.keys() != spec.parts.keys():
        raise ValueError('warm_poses must be empty or contain exactly the board references')
    if mode != 2 and (warm or cfg.dirty_parts):
        raise ValueError('warm_poses and dirty_parts require incremental mode')
    ids = {ref: i for i, ref in enumerate(spec.parts)}

    def part_id(ref):
        if ref not in ids:
            raise ValueError(f'unknown part: {ref}')
        return ids[ref]

    nets = list(spec.nets)
    net_ids = {n.name: i for i, n in enumerate(nets)}
    if len(nets) != len(net_ids):
        raise ValueError('duplicate net name')
    pins = {}
    for ref, part in spec.parts.items():
        for j, pad in enumerate(part.pads):
            # Match model.py's first-pad lookup for stacked pins. Geometry needs a
            # shared net id even for unscored copper (notably omitted GND nets).
            pins.setdefault((ref, pad.num), (ids[ref], j))
            if pad.net and pad.net not in net_ids:
                net_ids[pad.net] = len(nets)
                nets.append(NetSpec(pad.net, 3, 1., []))

    def pin(key):
        if key not in pins:
            raise ValueError(f'unknown pad: {key}')
        return pins[key]

    hints = cfg.relation_hints
    use_sl02 = hints is not None and bool(hints.decap_ties or hints.pin_roles or hints.esd_parts)
    w = _Writer()
    w.put('4sI', b'SL02' if use_sl02 else b'SL01', mode)
    w.string(spec.name)
    center = cfg.circle_center_nm
    w.put('c4qBqq', spec.face.encode('ascii'), spec.gap_nm, spec.copper_gap_nm,
          spec.ink_pad_gap_nm, spec.ink_fab_gap_nm, center is not None, *(center or (0, 0)))
    w.vector('q', spec.datum_x_nm)
    w.vector('q', spec.datum_y_nm)
    w.polys([spec.edge_poly])
    w.polys([spec.allowed_poly])
    w.polys(g for _, g in spec.ink_polys)
    w.put('I', len(ids))
    for ref, part in spec.parts.items():
        if not math.isfinite(part.ang0_deg) or any(not math.isfinite(a) for a in part.allowed_angles):
            raise ValueError(f'non-finite angle on part {ref}')
        w.put('i', ids[ref])
        w.string(ref)
        fab = part.fab0 is not None and not part.fab0.is_empty
        flags = part.fixed | (part.can_rotate << 1) | (part.is_two_pin << 2) | (fab << 3)
        w.put('Bqqd', flags, part.x0_nm, part.y0_nm, part.ang0_deg)
        w.string(part.role)
        w.poly(part.court0)
        if fab:
            w.poly(part.fab0)
        w.vector('d', part.allowed_angles)
        w.put('I', len(part.pads))
        for pad in part.pads:
            w.string(pad.num)
            w.put('i', net_ids[pad.net] if pad.net else -1)
            w.string(pad.net)
            w.put('qqi', pad.x0_nm, pad.y0_nm, pad.index)
            w.poly(pad.poly0)
    obstacles = [(ob, p) for ob in spec.obstacles for p in _polygons(ob.poly)]
    w.put('I', len(obstacles))
    for ob, p in obstacles:
        if type(ob.gap_nm) is not int or not 0 <= ob.gap_nm <= _MAX_GAP_NM:
            raise ValueError(f'invalid obstacle gap_nm on {ob.id}: {ob.gap_nm!r}')
        w.string(ob.id)
        w.string(ob.kind)
        w.put('q', ob.gap_nm)
        w.poly(p)
    rules = [(rule, p) for rule in spec.moving_rules for p in _polygons(rule.poly0)]
    w.put('I', len(rules))
    for rule, p in rules:
        if not rule.owners:
            raise ValueError(f'empty rule owners on {rule.id}')
        if type(rule.gap_nm) is not int or not 0 <= rule.gap_nm <= _MAX_GAP_NM:
            raise ValueError(f'invalid moving rule gap_nm on {rule.id}: {rule.gap_nm!r}')
        w.string(rule.id)
        w.put('Bq', rule.keep_angle_fixed, rule.gap_nm)
        w.vector('i', [part_id(r) for r in rule.owners])
        w.poly(p)
    w.put('I', len(nets))
    for i, net in enumerate(nets):
        if not math.isfinite(net.weight) or not math.isfinite(net.width_mm):
            raise ValueError(f'non-finite weight or width_mm on net {net.name}')
        w.put('i', i)
        w.string(net.name)
        w.put('iddI', net.tier, net.weight, net.width_mm, len(net.pins))
        for key in net.pins:
            w.put('ii', *pin(key))
    w.put('I', len(branches))
    for br in branches:
        if not math.isfinite(br.width_mm) or not math.isfinite(br.weight):
            raise ValueError(f'non-finite width_mm or weight on branch {br.id}')
        w.string(br.id)
        w.put('i', net_ids.get(br.net, -1))
        w.string(br.net)
        w.put('4iddB', *pin(br.a), *pin(br.b), br.width_mm, br.weight, br.front_only)
    w.vector('I', cfg.seeds)
    w.put('iqdBdiidi', angle, cfg.sat_step_nm, cfg.detour_grid_mm, cfg.enable_cg_alns,
          cfg.alns_budget_ms, cfg.pathfinder_iters, cfg.ot_max_iters, cfg.porosity_strength,
          cfg.num_threads)
    w.vector('i', [part_id(r) for r in cfg.explicit_nuclei])
    w.put('I', len(cfg.explicit_couples))
    for group in cfg.explicit_couples:
        w.vector('i', [part_id(r) for r in group])
    w.put('BI', mode == 2, len(warm))
    if warm:
        for ref in ids:
            q = warm[ref]
            if not math.isfinite(q.ang_deg):
                raise ValueError(f'non-finite warm pose angle on {ref}')
            w.put('qqd', q.x_nm, q.y_nm, q.ang_deg)
    w.vector('i', [part_id(r) for r in cfg.dirty_parts])
    if use_sl02 and hints is not None:
        decap_rows = []
        for cap_r, own_r, own_pn in hints.decap_ties:
            if cap_r not in ids or own_r not in ids:
                continue
            opad = pins[(own_r, own_pn)][1] if (own_pn and (own_r, own_pn) in pins) else -1
            decap_rows.append((ids[cap_r], ids[own_r], opad))
        w.put('I', len(decap_rows))
        for cid, oid, opad in decap_rows:
            w.put('iii', cid, oid, opad)

        role_rows = []
        for ref, pnum, rname in hints.pin_roles:
            if (ref, pnum) not in pins:
                continue
            rc = _PIN_ROLE_TO_U8.get(rname, 0)
            if rc:
                pid, pdi = pins[(ref, pnum)]
                role_rows.append((pid, pdi, rc))
        w.put('I', len(role_rows))
        for pid, pdi, rc in role_rows:
            w.put('iiB', pid, pdi, rc)

        esd_ids = [ids[r] for r in hints.esd_parts if r in ids]
        w.vector('i', esd_ids)
    return bytes(w.buf)


@dataclass(frozen=True)
class BranchRouteResult(DetourResult):
    via_count: int
    congestion_cost: float


@dataclass(frozen=True)
class NegotiatedSummary:
    unroutable_count: int
    total_vias: int
    worst_detour_ratio: float
    mean_detour_ratio: float
    overlap_cells: int
    runtime_ms: float
    results: list[BranchRouteResult]


@dataclass
class SlimeResult:
    poses: dict[str, Pose]
    owner1: dict[str, str | None]
    shell: dict[str, int]
    is_bridge: dict[str, bool]
    voronoi_centers_mm: dict[str, tuple[float, float]]
    voronoi_weights_mm2: dict[str, float]
    route_summary: NegotiatedSummary
    total_wl_mm: float
    tier1_wl_mm: float
    crossings: int
    hard_ok: bool
    hard_error: str
    seed_used: int
    alns_accepted: int
    runtime_ms: float
    timings: dict[str, float]
    metrics: dict[str, float]
    backend: str = 'decoded'
    fallback_reason: str | None = None

    @property
    def detour_results(self) -> dict[str, BranchRouteResult]:
        return {br.branch_id: br for br in self.route_summary.results}


class _Reader:
    def __init__(self, data):
        self.data = memoryview(data)
        self.pos = 0

    def take(self, n):
        start = self.pos
        self.pos += n
        if self.pos > len(self.data):
            raise ValueError('truncated SLR1 response')
        return self.data[start:self.pos]

    def get(self, fmt):
        return struct.unpack('<' + fmt, self.take(struct.calcsize('<' + fmt)))

    def count(self):
        return self.get('I')[0]

    def string(self):
        return bytes(self.take(self.count())).decode('utf-8')

    def records(self, fmt):
        item = struct.Struct('<' + fmt)
        return item.iter_unpack(self.take(self.count() * item.size))

    def finish(self):
        if self.pos != len(self.data):
            raise ValueError('trailing bytes in SLR1 response')


def decode_solve_response(data: bytes, spec: BoardSpec, *, verify: bool = False,
                          compute_metrics: bool = True) -> SlimeResult:
    """Decode SLR1 against the same spec used for SL01. Native errors are not transport errors."""
    r = _Reader(data)
    magic, status = r.get('4sI')
    if magic != b'SLR1':
        raise ValueError('bad SLR1 magic')
    if status:
        error = r.string()
        r.finish()
        raise RuntimeError(f'Slime: {error}')
    hard_ok = bool(r.get('B')[0])
    hard_error = r.string()
    seed, accepted, runtime = r.get('Iid')
    stages = ('prep_ms', 'ot_ms', 'growth_ms', 'alns_ms', 'route_ms')
    timings = dict(zip(stages, r.get('5d')))
    wl, tier1, crossings = r.get('ddi')
    refs = tuple(spec.parts)

    def ref(i):
        if not 0 <= i < len(refs):
            raise ValueError(f'invalid SLR1 part id: {i}')
        return refs[i]

    def per_part(fmt, convert):
        n = r.count()
        if not n and fmt != 'qqd':
            return {}
        if n != len(refs):
            raise ValueError('SLR1 part count mismatch')
        return {key: convert(*r.get(fmt)) for key in refs}

    poses = per_part('qqd', Pose)
    owners = per_part('i', lambda i: None if i == -1 else ref(i))
    shell = per_part('i', int)
    bridges = per_part('B', bool)
    centers, weights = {}, {}
    for i, x, y, weight in r.records('iddd'):
        centers[ref(i)] = (x, y)
        weights[ref(i)] = weight
    summary = r.get('iiddid')
    routes = []
    for _ in range(r.count()):
        name = r.string()
        found, length, straight, clear, ratio, vias, cost = r.get('BddBdid')
        path = list(r.records('dd'))
        routes.append(BranchRouteResult(name, bool(found), length, straight, bool(clear),
                                        ratio, path, vias, cost))
    r.finish()
    if verify:
        issues = verify_hard_geometry(spec, poses)
        if issues:
            hard_ok = False
            hard_error = '; '.join(filter(None, [hard_error, 'Shapely: ' + '; '.join(issues)]))
    modules = {key: owner for key, owner in owners.items() if owner is not None}
    metrics = architectural_metrics(spec, poses, modules) if compute_metrics else {}
    return SlimeResult(poses, owners, shell, bridges, centers, weights,
                           NegotiatedSummary(*summary, routes), wl, tier1, crossings, hard_ok,
                           hard_error, seed, accepted, runtime, timings, metrics)


_LIBRARY = resolve_slime_lib()
_MAX_FRAME = MAX_WIRE_FRAME_BYTES


@lru_cache(maxsize=1)
def _library():
    lib_path = _LIBRARY
    try:
        lib = ctypes.CDLL(str(lib_path))
    except OSError as e:
        raise RuntimeError(f'cannot load {lib_path}; run {lib_path.with_name("build_and_deploy.sh")}: {e}') from e
    lib.slime_solve_binary.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p),
                                    ctypes.POINTER(ctypes.c_size_t)]
    lib.slime_solve_binary.restype = ctypes.c_int
    lib.slime_free_buffer.argtypes = [ctypes.c_void_p]
    lib.slime_free_buffer.restype = None
    return lib


def _solve_local(request: bytes) -> bytes:
    if not isinstance(request, bytes):
        request = bytes(request)
    lib = _library()
    out, n = ctypes.c_void_p(), ctypes.c_size_t()
    status = lib.slime_solve_binary(request, len(request), ctypes.byref(out), ctypes.byref(n))
    try:
        # Even a nonzero return can carry an SLR1 diagnostic that the caller needs.
        if not out or n.value < 8:
            raise RuntimeError(f'slime_solve_binary returned {status} without an SLR1 response')
        return ctypes.string_at(out, n.value)
    finally:
        if out:
            lib.slime_free_buffer(out)


class _CleanZeroByteEOF(ConnectionError):
    """Raised when a reused keep-alive peer closed cleanly before sending any reply bytes."""


def _recv_exact(sock: socket.socket, size: int, *, deadline: float | None = None,
                flag_zero_eof: bool = False) -> bytes:
    buf = bytearray(size)
    rest = memoryview(buf)
    received = 0
    while rest:
        if deadline is not None:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError('Slime frame receive deadline exceeded')
            sock.settimeout(rem)
        count = sock.recv_into(rest)
        if not count:
            if flag_zero_eof and received == 0:
                raise _CleanZeroByteEOF('EOF before Slime reply header')
            raise ConnectionError('EOF during Slime frame')
        received += count
        rest = rest[count:]
    return bytes(buf)


class RemoteSolverClient:
    """Persistent SLT1 connection. Raw methods never disguise a local solve as remote.

    Pass client= to solve_slime* for automatic fallback. A reply to either op
    is a u32 little-endian size followed by that many payload bytes.
    """
    def __init__(self, remote_url: str = DEFAULT_REMOTE, *,
                 connect_timeout: float = DEFAULT_CONNECT_TIMEOUT_S,
                 timeout: float = 60.):
        cleaned = str(remote_url).strip()
        endpoint = urlsplit(cleaned if '://' in cleaned else 'tcp://' + cleaned)
        if (endpoint.scheme != 'tcp' or not endpoint.hostname or not endpoint.port
                or endpoint.username is not None or endpoint.path or endpoint.query or endpoint.fragment):
            raise ValueError('expected Slime host:port or tcp://host:port')
        if (not _is_nonneg_finite(connect_timeout) or connect_timeout <= 0
                or not _is_nonneg_finite(timeout) or timeout <= 0):
            raise ValueError('connect_timeout and timeout must be positive finite numbers')
        self.remote_url = cleaned
        self.address = (endpoint.hostname, endpoint.port)
        self.connect_timeout = float(connect_timeout)
        self.timeout = float(timeout)
        self._lock = threading.RLock()
        self._sock: socket.socket | None = None

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._sock is not None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        with self._lock:
            if self._sock is not None:
                self._release()
                self._sock = None

    def _call(self, op, data):
        if len(data) > _MAX_FRAME:
            raise ValueError('request exceeds SLT1 frame limit')
        with self._lock:
            for attempt in range(2):
                reused = self._sock is not None
                call_timeout = self.timeout if op else self.connect_timeout
                deadline = time.monotonic() + call_timeout
                try:
                    if self._sock is None:
                        self._sock = socket.create_connection(self.address, self.connect_timeout)
                        self._release = weakref.finalize(self, self._sock.close)
                        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    sock = self._sock
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise TimeoutError('Slime call deadline exceeded')
                    sock.settimeout(rem)
                    sock.sendall(struct.pack('<4sII', b'SLT1', op, len(data)))
                    if data:
                        sock.sendall(data)
                    hdr = _recv_exact(sock, 4, deadline=deadline, flag_zero_eof=reused)
                    size, = struct.unpack('<I', hdr)
                    if not 0 < size <= (_MAX_FRAME if op else 4096):
                        raise ConnectionError(f'invalid SLT1 reply length: {size}')
                    return _recv_exact(sock, size, deadline=deadline)
                except (_CleanZeroByteEOF, BrokenPipeError, ConnectionResetError):
                    # Idle keep-alive socket was recycled by the server before replying: retry once fresh.
                    self.close()
                    if reused and attempt == 0:
                        continue
                    raise
                except BaseException:
                    # Never reuse a failed or interrupted frame.
                    self.close()
                    raise

    def health(self) -> str:
        payload = self._call(0, b'')
        if not payload.startswith(b'OK:'):
            raise ConnectionError('invalid Slime health response')
        parts = payload.decode('utf-8').split(':')
        if len(parts) < 3 or not parts[2].isdigit():
            raise ConnectionError('invalid Slime health response')
        return ':'.join(parts)

    def solve_binary(self, request: bytes) -> bytes:
        return self._call(1, request)

    def physarum_binary(self, request: bytes) -> bytes:
        return self._call(2, request)


class _Connections(threading.local):
    """One reusable connection per calling thread; limit retries on a down host."""
    client = None
    retry_at = 0.
    failure = None

    def get(self, url):
        if self.client is None or self.client.remote_url != url:
            if self.client:
                self.client.close()
            self.client = RemoteSolverClient(url)
            self.retry_at = 0.
            self.failure = None
        return self.client


_connections = _Connections()


def _solve(spec, cfg, mode, branches, remote_url, client, verify):
    request = encode_board_request(spec, cfg, mode=mode, branches=branches)
    options = {'verify': cfg.verify if verify is None else verify, 'compute_metrics': cfg.compute_metrics}
    raw_url = cfg.remote_url if remote_url is None else remote_url
    url = resolve_remote_url(raw_url)
    if url.lower() in ('off', '0'):
        url = ''
    fallback = None
    cached = client is None
    if cached and url:
        client = _connections.get(url)
        if time.monotonic() < _connections.retry_at:
            fallback = _connections.failure
            client = None
    if client is not None:
        raw_reply = None
        try:
            # Probe once per auto-connection, before disclosing the board or
            # committing to the longer solve timeout. Keep hot calls to one RTT.
            if cached and not client.is_connected:
                client.health()
            raw_reply = client.solve_binary(request)
        except OSError as e:
            client.close()
            fallback = f'{client.remote_url}: {e}'
            if cached:
                _connections.failure = fallback
                _connections.retry_at = time.monotonic() + 2.
        else:
            if cached:
                _connections.failure = None
                _connections.retry_at = 0.
            # Do not conflate wire-format decode errors with remote transport outages.
            try:
                result = decode_solve_response(raw_reply, spec, **options)
            except RuntimeError as e:
                if cfg.relation_hints is not None and 'bad magic' in str(e).lower():
                    # Older remote Slime 2 server doesn't speak SL02 yet; retry with SL01.
                    req_v1 = encode_board_request(spec, replace(cfg, relation_hints=None), mode=mode, branches=branches)
                    raw_reply = client.solve_binary(req_v1)
                    result = decode_solve_response(raw_reply, spec, **options)
                else:
                    raise
            result.backend = 'remote'
            return result
    try:
        result = decode_solve_response(_solve_local(request), spec, **options)
    except RuntimeError as e:
        if fallback:
            e.add_note('remote unavailable: ' + fallback)
        raise
    result.backend = 'local'
    result.fallback_reason = fallback
    return result


def solve_slime(spec: BoardSpec, config: SlimeConfig | None = None, *,
                    seed: int | None = None, branches: Sequence[BranchSpec] = (),
                    remote_url: str | None = None, client: RemoteSolverClient | None = None,
                    verify: bool | None = None) -> SlimeResult:
    """Single-seed solve (uses the first configured seed unless overridden)."""
    cfg = config or SlimeConfig()
    if seed is not None:
        cfg = replace(cfg, seeds=(seed,))
    return _solve(spec, cfg, 1, branches, remote_url, client, verify)


def solve_slime_portfolio(spec: BoardSpec, config: SlimeConfig | None = None, *,
                              seeds: Sequence[int] | None = None, branches: Sequence[BranchSpec] = (),
                              remote_url: str | None = None, client: RemoteSolverClient | None = None,
                              verify: bool | None = None) -> SlimeResult:
    """Run one native OpenMP portfolio and return its best placement."""
    cfg = config or SlimeConfig()
    if seeds is not None:
        cfg = replace(cfg, seeds=tuple(seeds))
    return _solve(spec, cfg, 0, branches, remote_url, client, verify)


def solve_slime_incremental(spec: BoardSpec, warm_poses: Mapping[str, Pose] | None = None,
                                dirty_parts: Sequence[str] | None = None, config: SlimeConfig | None = None, *,
                                branches: Sequence[BranchSpec] = (), remote_url: str | None = None,
                                client: RemoteSolverClient | None = None,
                                verify: bool | None = None) -> SlimeResult:
    """Re-place dirty refs and coupled partners; empty poses use the board's original positions.

    Omitted arguments inherit the config. Fixed parts always use their board poses.
    """
    cfg = config or SlimeConfig()
    if warm_poses is not None:
        cfg = replace(cfg, warm_poses=warm_poses)
    if dirty_parts is not None:
        cfg = replace(cfg, dirty_parts=tuple(dirty_parts))
    return _solve(spec, cfg, 2, branches, remote_url, client, verify)
