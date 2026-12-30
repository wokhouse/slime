"""Multi-commodity 2-layer Physarum (slime mold) vascular global routing guide.

Supports optional remote CUDA offload (`SLIME_SOLVER_REMOTE=host:port`, SLT1 op=2,
PH01/PHR1 binary protocol) with automatic local SciPy sparse LU fallback.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
import re
import struct
import time
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import shapely as sh

from slime.engine import DEFAULT_REMOTE, RemoteSolverClient
from slime.route.extract import ExtractedBoard


@dataclass
class PhysarumGuide:
    x0_mm: float
    y0_mm: float
    pitch_mm: float
    nx: int
    ny: int
    n_layers: int
    total_vein: np.ndarray              # float32[L, ny, nx] in [0, 1]
    net_flow: Dict[str, np.ndarray]     # net_name -> float32[L, ny, nx] in [0, 1]
    runtime_ms: float
    n_nodes: int
    backend: str                        # 'cuda' or 'scipy'

    def build_net_cost_bias(
        self,
        eb: ExtractedBoard,
        net_name: str,
        *,
        own_gain: float = 0.36,
        foreign_gain: float = 0.65,
        lo: float = 0.64,
        hi: float = 1.85,
    ) -> np.ndarray:
        """Upsample Physarum guidance onto the fine C-router grid as a float32[L*H*W] multiplier."""
        L_eb = len(eb.route_layers)
        step_mm = eb.step_um / 1000.0
        xs_r = eb.x0_mm + np.arange(eb.W) * step_mm
        ys_r = eb.y0_mm + np.arange(eb.H) * step_mm
        ix_p = np.clip(np.floor((xs_r - self.x0_mm) / self.pitch_mm).astype(np.int32), 0, self.nx - 1)
        iy_p = np.clip(np.floor((ys_r - self.y0_mm) / self.pitch_mm).astype(np.int32), 0, self.ny - 1)

        # Map board routing layers cleanly to Physarum's 2-layer field (layer 0 = top/front, rest = inner/back)
        lay_map = [0 if li == 0 else min(self.n_layers - 1, 1) for li in range(L_eb)]
        tot_up = self.total_vein[lay_map][:, iy_p[:, None], ix_p[None, :]]
        own_src = self.net_flow.get(net_name)
        if own_src is not None:
            own_up = own_src[lay_map][:, iy_p[:, None], ix_p[None, :]]
        else:
            own_up = np.zeros_like(tot_up)
        foreign_up = np.maximum(0.0, tot_up - own_up)
        mod = np.clip(1.0 - own_gain * own_up + foreign_gain * foreign_up, lo, hi).astype(np.float32)
        return np.ascontiguousarray(mod.ravel())


_POWER_RE = re.compile(r"(^|[^A-Z])(VBUS|VBAT|BAT|SYS|VIN|VDD|VCC|V33|3V3|5V|V18|1V8|PWR|SW|LX)", re.I)
_FAST_RE = re.compile(r"(CLK|MCLK|BCLK|LRCLK|SCK|SCLK|I2S|SPI|MIC|DATA|DIN|DOUT|HP[LR]|TIP|RING|BOOT|USB|D[PM])", re.I)


def infer_board_net_currents(eb: ExtractedBoard) -> Dict[str, List[Tuple[str, float]]]:
    """Infer signed Kirchhoff current injections (Amps, balanced per net) for all multi-pad non-plane nets."""
    out: Dict[str, List[Tuple[str, float]]] = {}
    skip = {"GND", *eb.plane_nets.keys()}

    for net_name, pks_all in sorted(eb.net_pads.items()):
        if net_name in skip or net_name.startswith("unconnected-"):
            continue
        pks = [pk for pk in pks_all if pk in eb.pin_nodes]
        if len(pks) < 2:
            continue

        # Heuristic source selection: connectors/regulators/ICs first, passives last
        def src_rank(pk: str) -> Tuple[int, str]:
            ref = eb.pads[pk].ref
            if ref.startswith("J"):
                return (0, pk)
            if ref.startswith("U"):
                return (1, pk)
            if ref.startswith(("L", "Q", "SW")):
                return (2, pk)
            return (3, pk)

        pks_s = sorted(pks, key=src_rank)
        if _POWER_RE.search(net_name):
            amp = 0.50 if len(pks_s) <= 12 else 0.40
        elif _FAST_RE.search(net_name):
            amp = 0.14
        else:
            amp = 0.06

        # Weight multi-pin power sinks so big ICs draw proportionally more current than decoupling/pull-ups
        sinks = pks_s[1:]
        ws = [8.0 if eb.pads[pk].ref.startswith(("U", "J", "D")) else 1.0 for pk in sinks]
        wsum = sum(ws) or 1.0
        entries = [(pks_s[0], +amp)]
        for pk, w in zip(sinks, ws):
            entries.append((pk, -amp * (w / wsum)))
        out[net_name] = entries
    return out


# ---------------------------------------------------------------------------
# Binary PH01/PHR1 Codec for Optional Remote CUDA Physarum Worker (op=2)
# ---------------------------------------------------------------------------

def encode_physarum_request(
    nx: int,
    ny: int,
    n_layers: int,
    pitch_mm: float,
    n_iters: int,
    gamma: float,
    dt: float,
    via_len_mm: float,
    valid: np.ndarray,       # uint8[L, ny, nx]
    resist: np.ndarray,      # float32[L, ny, nx] (local edge resistance multiplier)
    sources: np.ndarray,     # float32[K, L, ny, nx] (current injection per commodity)
) -> bytes:
    """Encode PH01 binary frame for CUDA 2-layer multi-commodity Physarum solver."""
    K = int(sources.shape[0])
    hdr = struct.pack(
        "<4sIIIIIffff",
        b"PH01", int(nx), int(ny), int(n_layers), K, int(n_iters),
        float(pitch_mm), float(gamma), float(dt), float(via_len_mm),
    )
    v_b = np.ascontiguousarray(valid, dtype=np.uint8).tobytes()
    r_b = np.ascontiguousarray(resist, dtype=np.float32).tobytes()
    s_b = np.ascontiguousarray(sources, dtype=np.float32).tobytes()
    return hdr + v_b + r_b + s_b


def decode_physarum_response(data: bytes, nx: int, ny: int, n_layers: int, K: int) -> Tuple[np.ndarray, np.ndarray, float]:
    """Decode PHR1 binary frame -> (total_vein[L,ny,nx], comm_flow[K,L,ny,nx], gpu_ms)."""
    if len(data) < 12:
        raise ValueError("truncated PHR1 header")
    magic, status, gpu_ms = struct.unpack_from("<4sIf", data, 0)
    if magic != b"PHR1":
        raise ValueError(f"bad PHR1 magic: {magic!r}")
    if status != 0:
        msg = data[12:].decode("utf-8", errors="replace")
        raise RuntimeError(f"CUDA Physarum server error: {msg}")
    n_cells = n_layers * ny * nx
    expected = 12 + (1 + K) * n_cells * 4
    if len(data) != expected:
        raise ValueError(f"PHR1 length mismatch: got {len(data)}, expected {expected}")
    arr = np.frombuffer(data, dtype=np.float32, offset=12)
    total = arr[:n_cells].reshape((n_layers, ny, nx)).copy()
    flows = arr[n_cells:].reshape((K, n_layers, ny, nx)).copy()
    return total, flows, float(gpu_ms)


def _solve_physarum_scipy(
    nx: int,
    ny: int,
    n_layers: int,
    pitch_mm: float,
    n_iters: int,
    gamma: float,
    dt: float,
    via_len_mm: float,
    valid: np.ndarray,
    resist: np.ndarray,
    sources: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Exact local SciPy sparse LU 2-layer multi-commodity Physarum solver."""
    layer_size = ny * nx
    cell_to_node = np.full(n_layers * layer_size, -1, dtype=np.int32)
    active_cells = np.nonzero(valid.ravel())[0]
    n_nodes = len(active_cells)
    if n_nodes < 4:
        K = sources.shape[0]
        return np.zeros((n_layers, ny, nx), dtype=np.float32), np.zeros((K, n_layers, ny, nx), dtype=np.float32), n_nodes
    cell_to_node[active_cells] = np.arange(n_nodes, dtype=np.int32)

    u_l, v_l, len_l, cap_l = [], [], [], []

    def add_edges(lay: int, dx: int, dy: int, bl: float, dp: float):
        y_s = slice(max(0, -dy), ny - max(0, dy))
        x_s = slice(max(0, -dx), nx - max(0, dx))
        y_d = slice(max(0, dy), ny - max(0, -dy))
        x_d = slice(max(0, dx), nx - max(0, -dx))
        m = (valid[lay, y_s, x_s] > 0) & (valid[lay, y_d, x_d] > 0)
        ys_i, xs_i = np.nonzero(m)
        if len(xs_i) == 0:
            return
        sy_i, sx_i = ys_i + max(0, -dy), xs_i + max(0, -dx)
        dy_i, dx_i = ys_i + max(0, dy), xs_i + max(0, dx)
        n1 = cell_to_node[lay * layer_size + sy_i * nx + sx_i]
        n2 = cell_to_node[lay * layer_size + dy_i * nx + dx_i]
        pen = 0.5 * (resist[lay, sy_i, sx_i] + resist[lay, dy_i, dx_i])
        u_l.append(n1)
        v_l.append(n2)
        len_l.append(bl * dp * pen)
        cap_l.append(np.full(len(n1), 0.75, dtype=np.float64))

    for lay in range(n_layers):
        add_edges(lay, 1, 0, pitch_mm, 1.0)
        add_edges(lay, 0, 1, pitch_mm, 1.0)
        add_edges(lay, 1, 1, pitch_mm * math.sqrt(2.0), 1.06)
        add_edges(lay, 1, -1, pitch_mm * math.sqrt(2.0), 1.06)

    if n_layers >= 2:
        both = (valid[0] > 0) & (valid[1] > 0) & (resist[0] < 2.5)
        ys_i, xs_i = np.nonzero(both)
        if len(xs_i):
            c0 = ys_i * nx + xs_i
            u_l.append(cell_to_node[c0])
            v_l.append(cell_to_node[layer_size + c0])
            len_l.append(np.full(len(c0), via_len_mm, dtype=np.float64))
            cap_l.append(np.full(len(c0), 0.55, dtype=np.float64))

    eu = np.concatenate(u_l)
    ev = np.concatenate(v_l)
    elen = np.concatenate(len_l)
    ecap = np.concatenate(cap_l)
    K = sources.shape[0]

    S = sources.reshape((K, n_layers * layer_size))[:, active_cells].T.astype(np.float64, copy=True)
    for k_i in range(K):
        nz = np.nonzero(S[:, k_i])[0]
        if len(nz) >= 2:
            S[nz[-1], k_i] -= S[:, k_i].sum()

    D = np.ones(len(eu), dtype=np.float64)
    pin_diag = np.full(n_nodes, 1e-5, dtype=np.float64)
    rows_sp = np.concatenate([eu, ev, np.arange(n_nodes)])
    cols_sp = np.concatenate([ev, eu, np.arange(n_nodes)])
    Q_comm = np.zeros((len(eu), K), dtype=np.float64)

    for _ in range(n_iters):
        w = D / elen
        deg = np.bincount(eu, weights=w, minlength=n_nodes) + np.bincount(ev, weights=w, minlength=n_nodes) + pin_diag
        L_mat = sp.csc_matrix((np.concatenate([-w, -w, deg]), (rows_sp, cols_sp)), shape=(n_nodes, n_nodes))
        P = spla.splu(
            L_mat,
            permc_spec="MMD_AT_PLUS_A",
            options={"SymmetricMode": True, "DiagPivotThresh": 0.0},
        ).solve(S)
        Q_comm = w[:, None] * (P[eu, :] - P[ev, :])
        Q_mag = np.sqrt(np.sum(Q_comm * Q_comm, axis=1))
        ratio = Q_mag / ecap
        f_q = (Q_mag ** gamma) / (1.0 + 0.55 * (ratio ** gamma))
        D = np.clip((1.0 - dt) * D + dt * f_q, 1e-3, 6.0)

    nv = np.zeros(n_nodes, dtype=np.float64)
    np.add.at(nv, eu, D)
    np.add.at(nv, ev, D)
    tot_g = np.zeros(n_layers * layer_size, dtype=np.float64)
    tot_g[active_cells] = nv
    tot_2l = tot_g.reshape((n_layers, ny, nx))
    vmax_all = float(np.percentile(tot_2l[tot_2l > 0], 98.5)) if np.any(tot_2l > 0) else 1.0
    total_norm = np.clip(tot_2l / max(vmax_all, 1e-6), 0.0, 1.0).astype(np.float32)

    flows_norm = np.zeros((K, n_layers, ny, nx), dtype=np.float32)
    for k_i in range(K):
        nf = np.zeros(n_nodes, dtype=np.float64)
        qk = np.abs(Q_comm[:, k_i])
        np.add.at(nf, eu, 0.5 * qk)
        np.add.at(nf, ev, 0.5 * qk)
        fg = np.zeros(n_layers * layer_size, dtype=np.float64)
        fg[active_cells] = nf
        f2 = fg.reshape((n_layers, ny, nx))
        fmax = float(np.percentile(f2[f2 > 0], 99.0)) if np.any(f2 > 0) else 1.0
        flows_norm[k_i] = np.clip(f2 / max(fmax, 1e-6), 0.0, 1.0).astype(np.float32)
    return total_norm, flows_norm, n_nodes


def solve_physarum_2layer(
    eb: ExtractedBoard,
    *,
    net_currents: Optional[Dict[str, List[Tuple[str, float]]]] = None,
    rule_keepouts: Sequence[sh.Geometry] = (),
    fp_bodies: Sequence[sh.Geometry] = (),
    pitch_mm: float = 0.85,
    n_iters: int = 14,
    gamma: float = 1.24,
    dt: float = 0.45,
    via_len_mm: float = 2.8,
    remote_url: Optional[str] = None,
) -> PhysarumGuide:
    """Solve 2-layer multi-commodity Physarum global corridors for a KiCad board.

    Uses a remote CUDA `slime_server` worker (`SLIME_SOLVER_REMOTE=host:port`, SLT1 op=2)
    when configured and reachable, falling back transparently to local SciPy sparse LU.
    """
    t0 = time.perf_counter()
    currents = net_currents if net_currents is not None else infer_board_net_currents(eb)
    bx0, by0, bx1, by1 = eb.board_poly.bounds
    nx = max(6, int(math.ceil((bx1 - bx0) / pitch_mm)))
    ny = max(6, int(math.ceil((by1 - by0) / pitch_mm)))
    n_layers = 2
    xs = bx0 + (np.arange(nx) + 0.5) * pitch_mm
    ys = by0 + (np.arange(ny) + 0.5) * pitch_mm
    gx, gy = np.meshgrid(xs, ys, indexing="xy")

    interior = sh.contains_xy(eb.board_poly.buffer(-0.20), gx, gy)
    keep_mask = np.zeros((ny, nx), dtype=bool)
    for kg in rule_keepouts:
        if not kg.is_empty:
            keep_mask |= sh.intersects_xy(kg, gx, gy)
    for hg in eb.holes:
        if not hg.is_empty:
            keep_mask |= sh.intersects_xy(hg.buffer(0.18), gx, gy)

    front_body = np.zeros((ny, nx), dtype=bool)
    for bg in fp_bodies:
        if not bg.is_empty:
            front_body |= sh.intersects_xy(bg, gx, gy)

    valid = np.zeros((n_layers, ny, nx), dtype=np.uint8)
    valid[0] = (interior & (~keep_mask)).astype(np.uint8)
    valid[1] = (interior & (~keep_mask)).astype(np.uint8)

    net_names = sorted(k for k, v in currents.items() if len(v) >= 2)
    K = len(net_names)
    sources = np.zeros((K, n_layers, ny, nx), dtype=np.float32)
    for k_i, nn in enumerate(net_names):
        for pk, cur in currents[nn]:
            pad = eb.pads[pk]
            px, py = pad.xy_mm
            ix = int(np.clip(round((px - bx0) / pitch_mm - 0.5), 0, nx - 1))
            iy = int(np.clip(round((py - by0) / pitch_mm - 0.5), 0, ny - 1))
            lay = 0 if (0 in pad.layers or not pad.layers) else 1
            valid[lay, iy, ix] = 1
            if lay == 0:
                front_body[iy, ix] = False
            sources[k_i, lay, iy, ix] += float(cur)
        # Ensure exact zero-sum per commodity after grid binning
        s_sum = float(sources[k_i].sum())
        if abs(s_sum) > 1e-7:
            nz = np.argwhere(sources[k_i] != 0)
            if len(nz) >= 2:
                l0, y0, x0 = nz[-1]
                sources[k_i, l0, y0, x0] -= s_sum

    resist = np.ones((n_layers, ny, nx), dtype=np.float32)
    resist[0] = np.where(front_body, 3.2, 1.0).astype(np.float32)
    resist[1] = np.full((ny, nx), 1.28, dtype=np.float32)

    n_nodes = int(valid.sum())
    url = remote_url if remote_url is not None else os.environ.get("SLIME_SOLVER_REMOTE", os.environ.get("PCB_SOLVER_REMOTE", DEFAULT_REMOTE))

    # Try remote CUDA Physarum worker when configured via remote_url or SLIME_SOLVER_REMOTE!
    if K > 0 and url and url.strip().lower() not in ("", "local", "off", "0"):
        try:
            req = encode_physarum_request(nx, ny, n_layers, pitch_mm, n_iters, gamma, dt, via_len_mm, valid, resist, sources)
            with RemoteSolverClient(url, connect_timeout=0.35, timeout=30.0) as client:
                raw = client.physarum_binary(req)
            total_2l, flows_2l, _gpu_ms = decode_physarum_response(raw, nx, ny, n_layers, K)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return PhysarumGuide(
                x0_mm=bx0, y0_mm=by0, pitch_mm=pitch_mm, nx=nx, ny=ny, n_layers=n_layers,
                total_vein=total_2l,
                net_flow={nn: flows_2l[i] for i, nn in enumerate(net_names)},
                runtime_ms=elapsed_ms, n_nodes=n_nodes, backend="cuda",
            )
        except Exception:
            pass

    # Fallback: exact local SciPy sparse LU
    total_2l, flows_2l, n_nodes = _solve_physarum_scipy(
        nx, ny, n_layers, pitch_mm, n_iters, gamma, dt, via_len_mm, valid, resist, sources
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return PhysarumGuide(
        x0_mm=bx0, y0_mm=by0, pitch_mm=pitch_mm, nx=nx, ny=ny, n_layers=n_layers,
        total_vein=total_2l,
        net_flow={nn: flows_2l[i] for i, nn in enumerate(net_names)},
        runtime_ms=elapsed_ms, n_nodes=n_nodes, backend="scipy",
    )


def solve_physarum_for_board_spec(
    spec,
    poses: Mapping[str, object],
    *,
    pitch_mm: float = 0.85,
    n_iters: int = 14,
    gamma: float = 1.24,
    dt: float = 0.45,
    via_len_mm: float = 2.8,
    remote_url: Optional[str] = None,
) -> Tuple[PhysarumGuide, Dict[str, float]]:
    """Run 2-layer multi-commodity Physarum directly on a placed BoardSpec (no pcbnew needed).

    Returns `(PhysarumGuide, foreign_congestion_by_part)` for placement-routing feedback.
    """
    from slime.model import NM, part_court_at, part_pad_xy_at

    t0 = time.perf_counter()
    xmin_nm, ymin_nm, xmax_nm, ymax_nm = spec.edge_poly.bounds
    bx0 = xmin_nm / NM - 1.5
    by0 = ymin_nm / NM - 1.5
    bx1 = xmax_nm / NM + 1.5
    by1 = ymax_nm / NM + 1.5
    nx = max(12, math.ceil((bx1 - bx0) / pitch_mm))
    ny = max(12, math.ceil((by1 - by0) / pitch_mm))
    n_layers = 2

    xs = bx0 + (np.arange(nx, dtype=np.float64) + 0.5) * pitch_mm
    ys = by0 + (np.arange(ny, dtype=np.float64) + 0.5) * pitch_mm
    gx_nm, gy_nm = np.meshgrid(xs * NM, ys * NM)

    edge_inner = spec.edge_poly.buffer(-0.20 * NM)
    if edge_inner.is_empty:
        edge_inner = spec.edge_poly
    valid_2d = sh.intersects_xy(edge_inner, gx_nm, gy_nm)
    for obs in spec.obstacles:
        if obs.kind in ("rule", "drill"):
            g = obs.poly.buffer(0.18 * NM) if obs.kind == "drill" else obs.poly
            valid_2d &= ~sh.intersects_xy(g, gx_nm, gy_nm)
    valid = np.broadcast_to(valid_2d[None, :, :], (n_layers, ny, nx)).copy()

    resist = np.ones((n_layers, ny, nx), dtype=np.float32)
    resist[1] = 1.28
    for ref, part in spec.parts.items():
        if ref.startswith("OPP_") or ref not in poses or len(part.pads) < 6 or ref.startswith("J"):
            continue
        court = part_court_at(part, poses[ref])
        if not court.is_empty:
            resist[0, sh.intersects_xy(court, gx_nm, gy_nm)] = 3.2

    pad_xy_mm: Dict[Tuple[str, str], Tuple[float, float]] = {}
    for ref, part in spec.parts.items():
        if ref not in poses:
            continue
        for pd in part.pads:
            px_nm, py_nm = part_pad_xy_at(part, pd, poses[ref])
            pad_xy_mm[(ref, pd.num)] = (px_nm / NM, py_nm / NM)

    net_names: List[str] = []
    src_list: List[np.ndarray] = []
    for net in spec.nets:
        if net.name == "GND" or len(net.pins) < 2:
            continue
        pts = [(r, pnum, pad_xy_mm[(r, pnum)]) for r, pnum in net.pins if (r, pnum) in pad_xy_mm]
        if len(pts) < 2:
            continue
        amp = 0.50 if net.tier == 1 else (0.14 if net.tier == 2 else 0.06)
        src_idx = min(range(len(pts)), key=lambda i: (0 if pts[i][0].startswith("J") else (1 if pts[i][0].startswith("U") else 2), pts[i][0]))
        s_grid = np.zeros((n_layers, ny, nx), dtype=np.float32)
        s_pts = [pts[i] for i in range(len(pts)) if i != src_idx]
        weights = [8.0 if p[0].startswith(("U", "J", "D")) else 1.0 for p in s_pts]
        wsum = sum(weights) or 1.0

        def _cell(xy: Tuple[float, float]) -> Tuple[int, int]:
            ix = max(0, min(nx - 1, int((xy[0] - bx0) / pitch_mm)))
            iy = max(0, min(ny - 1, int((xy[1] - by0) / pitch_mm)))
            if not valid_2d[iy, ix]:
                best_d = 1e18
                bi, bj = ix, iy
                for dj in range(-2, 3):
                    for di in range(-2, 3):
                        jj, ii = iy + dj, ix + di
                        if 0 <= jj < ny and 0 <= ii < nx and valid_2d[jj, ii]:
                            d = dj * dj + di * di
                            if d < best_d:
                                best_d, bi, bj = d, ii, jj
                return bi, bj
            return ix, iy

        sx, sy = _cell(pts[src_idx][2])
        s_grid[0, sy, sx] += amp
        for (r, _pn, xy), w_i in zip(s_pts, weights):
            tx, ty = _cell(xy)
            s_grid[0, ty, tx] -= amp * (w_i / wsum)
        if np.count_nonzero(s_grid) < 2:
            continue
        net_names.append(net.name)
        src_list.append(s_grid)

    K = len(src_list)
    if K == 0:
        guide = PhysarumGuide(
            x0_mm=bx0, y0_mm=by0, pitch_mm=pitch_mm, nx=nx, ny=ny, n_layers=n_layers,
            total_vein=np.zeros((n_layers, ny, nx), dtype=np.float32),
            net_flow={}, runtime_ms=(time.perf_counter() - t0) * 1000.0, n_nodes=int(valid.sum()), backend="empty",
        )
        return guide, {}

    sources = np.stack(src_list, axis=0)
    n_nodes = int(valid.sum())
    url = remote_url if remote_url is not None else os.environ.get("SLIME_SOLVER_REMOTE", os.environ.get("PCB_SOLVER_REMOTE", DEFAULT_REMOTE))
    total_2l, flows_2l, backend = None, None, "scipy"
    if url and url.strip().lower() not in ("", "local", "off", "0"):
        try:
            req = encode_physarum_request(nx, ny, n_layers, pitch_mm, n_iters, gamma, dt, via_len_mm, valid, resist, sources)
            with RemoteSolverClient(url, connect_timeout=0.35, timeout=30.0) as client:
                raw = client.physarum_binary(req)
            total_2l, flows_2l, _ = decode_physarum_response(raw, nx, ny, n_layers, K)
            backend = "cuda"
        except Exception:
            total_2l = None
    if total_2l is None or flows_2l is None:
        total_2l, flows_2l, n_nodes = _solve_physarum_scipy(
            nx, ny, n_layers, pitch_mm, n_iters, gamma, dt, via_len_mm, valid, resist, sources
        )

    guide = PhysarumGuide(
        x0_mm=bx0, y0_mm=by0, pitch_mm=pitch_mm, nx=nx, ny=ny, n_layers=n_layers,
        total_vein=total_2l,
        net_flow={nn: flows_2l[i] for i, nn in enumerate(net_names)},
        runtime_ms=(time.perf_counter() - t0) * 1000.0, n_nodes=n_nodes, backend=backend,
    )

    # Integrate foreign Physarum vein density over each movable part's courtyard + 0.5 mm halo
    part_nets: Dict[str, Set[str]] = {}
    for net in spec.nets:
        for r, _pn in net.pins:
            part_nets.setdefault(r, set()).add(net.name)

    congestion_by_part: Dict[str, float] = {}
    vein_2d = total_2l.sum(axis=0)
    for ref, part in spec.parts.items():
        if part.fixed or ref.startswith("OPP_") or ref not in poses:
            continue
        halo = part_court_at(part, poses[ref]).buffer(0.5 * NM)
        mask = sh.intersects_xy(halo, gx_nm, gy_nm)
        if not np.any(mask):
            congestion_by_part[ref] = 0.0
            continue
        own_2d = np.zeros_like(vein_2d)
        for nn in part_nets.get(ref, ()):
            if nn in guide.net_flow:
                own_2d += guide.net_flow[nn].sum(axis=0)
        foreign = np.maximum(0.0, vein_2d - own_2d)
        congestion_by_part[ref] = float(np.mean(foreign[mask]))

    return guide, congestion_by_part
