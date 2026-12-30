"""Pin-Relation Driven Micro-Cell Placement + C++ PathFinder / Physarum Hybrid Engine.

Replaces flat-netlist onion peeling and optimal-transport Voronoi territory allocation
with an explicit `PinRelationGraph` intermediate representation (`slime.relations`):
  1. Active macro graph Laplacian + local passive-area halos (zero Voronoi)
  2. Pin-edge bus alignment + cyclic DPS pin-order IC placement & 2nd-pass re-orientation
  3. Signal-only pin-escape porosity field (protects fine-pitch QFN fanout rows)
  4. Relation-priority micro-cell & octilinear (0/45/90) satellite packing
     (`flying_cap`/`hot_loop` -> `esd_guard` -> `decoupling` -> `motif` -> `inline` -> `bias`)
  5. Multi-seed C++ PathFinder-lite selection + bounded CG-ALNS hotspot polish +
     closed-loop 2-layer Physarum feedback + schematic-truth bypass tightening.

Headless-importable (zero `pcbnew` dependency).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
import math
import random
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import shapely as sh

from slime import engine
from slime.config import NM, branch_refs
from slime.detour import BranchSpec, DetourRouter
from slime.engine import BranchRouteResult, NegotiatedSummary, SlimeConfig, SlimeResult
from slime.model import (
    BoardSpec,
    NetSpec,
    PadSpec,
    Pose,
    architectural_metrics,
    count_ratsnest_crossings,
    norm_angle,
    part_court_at,
    part_pad_xy_at,
    part_pads_at,
    verify_hard_geometry,
)
from slime.nets import is_ground_net
from slime.plugins.bus_corridor_polish import rank_key as _slime_rank_key
from slime.plugins.bypass_loop_guard import bypass_loop_stats, tighten_bypass_loops
from slime.relations import MicroCell, PinRef, PinRelationGraph
from slime.spatial import (
    FastStaticEnv,
    PartLocalCache,
    build_integral_image,
    fine_pitch_escape_standoff_nm,
    part_legal_exact,
    query_free_sat_from_integral,
)


def _extract_slot_boxes_mm(spec: BoardSpec) -> List[Tuple[float, float, float, float, bool]]:
    slots: List[Tuple[float, float, float, float, bool]] = []
    if spec.edge_poly is None or spec.edge_poly.is_empty:
        return slots
    polys = [spec.edge_poly] if isinstance(spec.edge_poly, sh.Polygon) else list(getattr(spec.edge_poly, "geoms", ()))
    for poly in polys:
        if not isinstance(poly, sh.Polygon):
            continue
        for hole in poly.interiors:
            coords = list(hole.coords)
            if len(coords) < 3:
                continue
            xs = [c[0] / NM for c in coords]
            ys = [c[1] / NM for c in coords]
            x0, x1 = min(xs), max(xs)
            y0, y1 = min(ys), max(ys)
            w, h = x1 - x0, y1 - y0
            if max(w, h) >= 3.0:
                slots.append((x0, y0, x1, y1, w >= h))
    return slots


def _seg_hits_slot(x0: float, y0: float, x1: float, y1: float, slot: Tuple[float, float, float, float, bool]) -> bool:
    sx0, sy0, sx1, sy1, _ = slot
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x0 - sx0), (dx, sx1 - x0), (-dy, y0 - sy0), (dy, sy1 - y0)):
        if abs(p) < 1e-12:
            if q < 0.0:
                return False
            continue
        r = q / p
        if p < 0.0:
            if r > t1:
                return False
            if r > t0:
                t0 = r
        else:
            if r < t0:
                return False
            if r < t1:
                t1 = r
    return t0 <= t1


def _geodesic_mm(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    slots: Sequence[Tuple[float, float, float, float, bool]],
) -> float:
    d = math.hypot(x1 - x0, y1 - y0)
    if not slots:
        return d
    pad = 0.5
    for slot in slots:
        if not _seg_hits_slot(x0, y0, x1, y1, slot):
            continue
        sx0, sy0, sx1, sy1, horiz = slot
        if horiz:
            yc = 0.5 * (sy0 + sy1)
            lx, rx = sx0 - pad, sx1 + pad
            dl = math.hypot(x0 - lx, y0 - yc) + math.hypot(x1 - lx, y1 - yc)
            dr = math.hypot(x0 - rx, y0 - yc) + math.hypot(x1 - rx, y1 - yc)
            d = max(d, min(dl, dr))
        else:
            xc = 0.5 * (sx0 + sx1)
            ty, by = sy0 - pad, sy1 + pad
            dt = math.hypot(x0 - xc, y0 - ty) + math.hypot(x1 - xc, y1 - ty)
            db = math.hypot(x0 - xc, y0 - by) + math.hypot(x1 - xc, y1 - by)
            d = max(d, min(dt, db))
    return d


def _stamp_part_on_grid(
    grid: np.ndarray,
    env: FastStaticEnv,
    court: sh.Geometry,
    ang_deg: float,
    gap_nm: int,
) -> None:
    step = env.sat_step
    pad = gap_nm + 10_000
    ny, nx = grid.shape
    rem = norm_angle(ang_deg) % 90.0
    if min(rem, 90.0 - rem) < 0.5:
        bx0, by0, bx1, by1 = court.bounds
        ix0 = max(0, (math.floor(bx0) - pad - env.sat_x0) // step)
        iy0 = max(0, (math.floor(by0) - pad - env.sat_y0) // step)
        ix1 = min(nx, (math.ceil(bx1) + pad - env.sat_x0 + step - 1) // step)
        iy1 = min(ny, (math.ceil(by1) + pad - env.sat_y0 + step - 1) // step)
        if ix0 < ix1 and iy0 < iy1:
            grid[iy0:iy1, ix0:ix1] = True
        return
    cbuf = court.buffer(pad, join_style="round", quad_segs=4)
    bx0, by0, bx1, by1 = cbuf.bounds
    ix0 = max(0, (math.floor(bx0) - env.sat_x0) // step)
    iy0 = max(0, (math.floor(by0) - env.sat_y0) // step)
    ix1 = min(nx, (math.ceil(bx1) - env.sat_x0 + step - 1) // step)
    iy1 = min(ny, (math.ceil(by1) - env.sat_y0 + step - 1) // step)
    if ix0 >= ix1 or iy0 >= iy1:
        return
    xs_g = env.sat_x0 + (np.arange(ix0, ix1, dtype=np.float64) + 0.5) * step
    ys_g = env.sat_y0 + (np.arange(iy0, iy1, dtype=np.float64) + 0.5) * step
    gx, gy = np.meshgrid(xs_g, ys_g, indexing="xy")
    grid[iy0:iy1, ix0:ix1] |= sh.intersects_xy(cbuf, gx, gy)


def _auto_critical_branches(spec: BoardSpec, max_branches: int = 24) -> List[BranchSpec]:
    pad_idx_map = {(r, pd.num): pd for r, p in spec.parts.items() for pd in p.pads}
    cands: List[Tuple[int, float, BranchSpec]] = []
    for net in spec.nets:
        if is_ground_net(net.name) or len(net.pins) < 2 or len(net.pins) > 20 or net.weight <= 0:
            continue
        uniq: List[Tuple[str, str]] = []
        seen_r: Set[str] = set()
        for r, pn in net.pins:
            if r in spec.parts and (r, pn) in pad_idx_map and r not in seen_r:
                seen_r.add(r)
                uniq.append((r, pn))
        if len(uniq) < 2:
            continue
        lead_i = next((i for i, (r, _) in enumerate(uniq) if not spec.parts[r].is_two_pin), 0)
        if lead_i > 0:
            uniq[0], uniq[lead_i] = uniq[lead_i], uniq[0]
        a = uniq[0]
        name_u = net.name.upper()
        diff = name_u.endswith(("_P", "_N", "+", "-"))
        for b in uniq[1:]:
            bus = (not spec.parts[a[0]].is_two_pin) and (not spec.parts[b[0]].is_two_pin or spec.parts[b[0]].fixed)
            rank = 4 if net.tier == 1 else (3 if diff else (2 if (net.tier == 2 and net.weight > 1.0) else (1 if bus else 0)))
            if rank == 0:
                continue
            bid = f"relbr:{net.name}:{a[0]}:{b[0]}"
            cands.append((rank, net.weight, BranchSpec(bid, net.name, a, b, net.width_mm, net.weight, False)))
    cands.sort(key=lambda x: (-x[0], -x[1], x[2].id))
    return [c[2] for c in cands[:max_branches]]


class _MiniHookCtx:
    def __init__(self, config: SlimeConfig, decoupling_owners: Mapping[str, str]):
        self.config = config
        self.decoupling_owners = dict(decoupling_owners)
        self.notes: List[str] = []
        self._bypass_loop_guard_ran = False


@dataclass
class RelationPackMetadata:
    mode: str
    seeds_tried: int
    best_seed: int
    relation_counts: Dict[str, int]
    micro_cell_counts: Dict[str, int]
    timings_ms: Dict[str, float]
    polish_notes: List[str] = field(default_factory=list)
    decoupling_stats_before: Tuple[int, float, float, int] = (0, 0.0, 0.0, 0)
    decoupling_stats_after: Tuple[int, float, float, int] = (0, 0.0, 0.0, 0)
    ir_summary: Dict[str, Any] = field(default_factory=dict)


def _segments_cross(
    ax0: float, ay0: float, ax1: float, ay1: float,
    bx0: float, by0: float, bx1: float, by1: float,
) -> bool:
    if max(ax0, ax1) <= min(bx0, bx1) or max(bx0, bx1) <= min(ax0, ax1):
        return False
    if max(ay0, ay1) <= min(by0, by1) or max(by0, by1) <= min(ay0, ay1):
        return False
    d1 = (ax1 - ax0) * (by0 - ay0) - (ay1 - ay0) * (bx0 - ax0)
    d2 = (ax1 - ax0) * (by1 - ay0) - (ay1 - ay0) * (bx1 - ax0)
    if d1 * d2 >= 0.0:
        return False
    d3 = (bx1 - bx0) * (ay0 - by0) - (by1 - by0) * (ax0 - bx0)
    d4 = (bx1 - bx0) * (ay1 - by0) - (by1 - by0) * (ax1 - bx0)
    return (d3 * d4) < 0.0


def _cyclic_pin_order_cost(wires: List[Tuple[float, float, float]]) -> float:
    """Circular pin-order displacement penalty (matches slime_prep.cpp:cyclic_cost)."""
    n = len(wires)
    if n < 3:
        return 0.0
    ordered = sorted(wires, key=lambda x: (x[0], x[1]))
    targets = sorted(range(n), key=lambda i: (ordered[i][1], i))
    votes = [0.0] * n
    for rank, idx in enumerate(targets):
        votes[(rank + n - idx) % n] += ordered[idx][2]
    best = math.inf
    for shift in range(n):
        c = 0.0
        for k in range(n):
            d = abs(k - shift)
            c += votes[k] * min(d, n - d)
        if c < best:
            best = c
    return best / n


def _compute_active_laplacian_targets(
    spec: BoardSpec,
    env: FastStaticEnv,
    ir: PinRelationGraph,
    movable_ics: Sequence[str],
    seed: int,
) -> Dict[str, Tuple[float, float]]:
    """Active-device Laplacian + local passive-area halo spreading (zero Voronoi!)."""
    if not movable_ics:
        return {}
    n = len(movable_ics)
    idx = {r: i for i, r in enumerate(movable_ics)}

    free_mask = ~env.static_grid[::2, ::2]
    fy, fx = np.nonzero(free_mask)
    if len(fx) > 0:
        free_x = env.sat_x0 + (fx.astype(np.float64) * 2.0 + 0.5) * env.sat_step
        free_y = env.sat_y0 + (fy.astype(np.float64) * 2.0 + 0.5) * env.sat_step
        board_cx, board_cy = float(np.mean(free_x)), float(np.mean(free_y))
    else:
        bx0, by0, bx1, by1 = spec.allowed_poly.bounds
        free_x = np.asarray([(bx0 + bx1) * 0.5], dtype=np.float64)
        free_y = np.asarray([(by0 + by1) * 0.5], dtype=np.float64)
        board_cx, board_cy = float(free_x[0]), float(free_y[0])

    L = np.zeros((n, n), dtype=np.float64)
    bx = np.zeros(n, dtype=np.float64)
    by = np.zeros(n, dtype=np.float64)
    for i in range(n):
        L[i, i] += 0.20
        bx[i] += 0.20 * board_cx
        by[i] += 0.20 * board_cy

    for (a, b), w in ir.active_edges.items():
        if w <= 0.0:
            continue
        if a in idx and b in idx:
            ia, ib = idx[a], idx[b]
            L[ia, ia] += w
            L[ib, ib] += w
            L[ia, ib] -= w
            L[ib, ia] -= w
        elif a in idx and b in spec.parts and (spec.parts[b].fixed or b.startswith("OPP_")):
            ia = idx[a]
            wf = w * 1.8
            L[ia, ia] += wf
            bx[ia] += wf * spec.parts[b].x0_nm
            by[ia] += wf * spec.parts[b].y0_nm
        elif b in idx and a in spec.parts and (spec.parts[a].fixed or a.startswith("OPP_")):
            ib = idx[b]
            wf = w * 1.8
            L[ib, ib] += wf
            bx[ib] += wf * spec.parts[a].x0_nm
            by[ib] += wf * spec.parts[a].y0_nm

    sol_x = np.linalg.solve(L, bx)
    sol_y = np.linalg.solve(L, by)

    # Spread targets inside free space using each IC's own area + local Tier-0/1 reserve halo!
    cx = sol_x.copy()
    cy = sol_y.copy()
    rng = random.Random(seed)
    radii_nm = np.array(
        [
            max(
                1.5 * NM,
                0.62 * math.sqrt(spec.parts[r].court0.area / 1e12 + 0.85 * ir.local_area_reserve_mm2.get(r, 0.0)) * NM,
            )
            for r in movable_ics
        ],
        dtype=np.float64,
    )

    def _proj(x: float, y: float) -> Tuple[float, float]:
        j = int(np.argmin((free_x - x) ** 2 + (free_y - y) ** 2))
        return float(free_x[j]), float(free_y[j])

    for i in range(n):
        cx[i] += rng.uniform(-350_000.0, 350_000.0)
        cy[i] += rng.uniform(-350_000.0, 350_000.0)
        cx[i], cy[i] = _proj(cx[i], cy[i])

    for it in range(16):
        fx_r = np.zeros(n, dtype=np.float64)
        fy_r = np.zeros(n, dtype=np.float64)
        for i in range(n):
            for j in range(i + 1, n):
                dx = cx[i] - cx[j]
                dy = cy[i] - cy[j]
                dist = math.hypot(dx, dy)
                min_sep = radii_nm[i] + radii_nm[j]
                if dist < min_sep:
                    if dist < 1e-3:
                        ang = rng.uniform(0.0, 2.0 * math.pi)
                        ux, uy = math.cos(ang), math.sin(ang)
                    else:
                        ux, uy = dx / dist, dy / dist
                    push = 0.35 * (min_sep - dist)
                    fx_r[i] += ux * push
                    fy_r[i] += uy * push
                    fx_r[j] -= ux * push
                    fy_r[j] -= uy * push
        pull = 0.25 if it < 11 else 0.45
        for i in range(n):
            cx[i], cy[i] = _proj((1.0 - pull) * (cx[i] + fx_r[i]) + pull * sol_x[i],
                                 (1.0 - pull) * (cy[i] + fy_r[i]) + pull * sol_y[i])

    return {movable_ics[i]: (float(cx[i]), float(cy[i])) for i in range(n)}


def _compute_signal_porosity_field(
    spec: BoardSpec,
    env: FastStaticEnv,
    ir: PinRelationGraph,
    poses: Mapping[str, Pose],
    placed_refs: Set[str],
    strength: float = 1.0,
) -> np.ndarray:
    """Compute pin-escape porosity ONLY along dense non-power signal pin rows of >=8-pad ICs."""
    ny, nx = env.static_grid.shape
    field = np.zeros((ny, nx), dtype=np.float32)
    if strength <= 0.0:
        return field

    # Identify pins belonging to flying_cap / hot_loop so we never penalize their escape spot
    exempt_pins: Set[Tuple[str, str]] = set()
    for rel in ir.relations:
        if rel.kind in ("flying_cap", "hot_loop", "osc_tank", "decouples"):
            for pr in rel.src_pins:
                exempt_pins.add((pr.ref, pr.pad))

    step_mm = env.sat_step / NM
    for r in placed_refs:
        part = spec.parts[r]
        if r.startswith("OPP_") or len(part.pads) < 8:
            continue
        q = poses[r]
        bx0, by0, bx1, by1 = part.court0.bounds
        # Estimate pin pitch to boost porosity on fine-pitch (<=0.55 mm) QFNs!
        fine_boost = 1.35 if fine_pitch_escape_standoff_nm(part, spec.gap_nm) > spec.gap_nm + 50_000 else 1.0
        depth_mm = 0.85 * fine_boost
        width_mm = 0.72
        rad_cells = int(math.ceil(math.hypot(depth_mm, width_mm) / step_mm)) + 1

        da = math.radians(part.ang0_deg - q.ang_deg)
        c_ang, s_ang = math.cos(da), math.sin(da)
        normals = (
            (s_ang, -c_ang),   # N edge (y = by0)
            (-s_ang, c_ang),   # S edge (y = by1)
            (c_ang, s_ang),    # E edge (x = bx1)
            (-c_ang, -s_ang),  # W edge (x = bx0)
        )
        for pd in part.pads:
            if not pd.net or is_ground_net(pd.net):
                continue
            if (r, pd.num) in exempt_pins:
                continue
            role = ir.pin_roles.get((r, pd.num), "")
            if role in ("gnd", "power_in", "power_out"):
                continue
            dists = (abs(pd.y0_nm - by0), abs(by1 - pd.y0_nm), abs(bx1 - pd.x0_nm), abs(pd.x0_nm - bx0))
            side = int(np.argmin(dists))
            px_nm, py_nm = part_pad_xy_at(part, pd, q)
            px = (px_nm - env.sat_x0) / env.sat_step
            py = (py_nm - env.sat_y0) / env.sat_step
            ux, uy = normals[side]
            ix0 = max(0, int(px) - rad_cells)
            ix1 = min(nx, int(px) + rad_cells + 1)
            iy0 = max(0, int(py) - rad_cells)
            iy1 = min(ny, int(py) + rad_cells + 1)
            if ix0 >= ix1 or iy0 >= iy1:
                continue
            xs = (np.arange(ix0, ix1, dtype=np.float64) + 0.5 - px) * step_mm
            ys = (np.arange(iy0, iy1, dtype=np.float64) + 0.5 - py) * step_mm
            dx = xs[None, :]
            dy = ys[:, None]
            d_n = dx * ux + dy * uy
            along = np.abs(dx * uy - dy * ux)
            mask = (d_n >= 0.0) & (d_n < depth_mm) & (along < width_mm) & (~env.static_grid[iy0:iy1, ix0:ix1])
            if np.any(mask):
                add = 0.65 * strength * fine_boost * (1.0 - d_n / depth_mm) * (1.0 - along / width_mm)
                sub = field[iy0:iy1, ix0:ix1]
                sub[mask] = np.minimum(1.2, sub[mask] + add[mask].astype(np.float32))
    return field


class _RelationBoardState:
    """Mutable exact-geometry placement state with fast SAT + incremental pad & ratsnest tracking."""

    def __init__(self, spec: BoardSpec, env: FastStaticEnv, local_cache: PartLocalCache):
        self.spec = spec
        self.env = env
        self.local_cache = local_cache
        self.poses: Dict[str, Pose] = {r: Pose(p.x0_nm, p.y0_nm, p.ang0_deg) for r, p in spec.parts.items()}
        self.placed_refs: Set[str] = set()
        self.placed_courts: Dict[str, sh.Geometry] = {}
        self.placed_pads: Dict[str, List[Tuple[str, sh.Geometry]]] = {}
        self.placed_court_bounds: Dict[str, Tuple[float, float, float, float]] = {}
        self.placed_pad_bounds: Dict[str, List[Tuple[str, float, float, float, float, sh.Geometry]]] = {}
        self.placed_pad_envelopes: Dict[str, Tuple[float, float, float, float]] = {}
        self.pad_xy: Dict[Tuple[str, str], Tuple[int, int]] = {}
        self.grid = env.static_grid.copy()
        self._integral: Optional[np.ndarray] = None

        # Pre-register fixed and opposite-face anchors
        for r, p in spec.parts.items():
            if p.fixed or r.startswith("OPP_"):
                self.placed_refs.add(r)
                for pd in p.pads:
                    self.pad_xy[(r, pd.num)] = (pd.x0_nm, pd.y0_nm)

    def integral(self) -> np.ndarray:
        if self._integral is None:
            self._integral = build_integral_image(self.grid)
        return self._integral

    def rebuild_grid(self) -> None:
        self.grid = self.env.static_grid.copy()
        for r in self.placed_refs:
            p = self.spec.parts[r]
            if p.fixed or r.startswith("OPP_"):
                continue
            _stamp_part_on_grid(self.grid, self.env, self.placed_courts[r], self.poses[r].ang_deg, self.spec.gap_nm)
        self._integral = None

    def commit(self, r: str, q: Pose) -> None:
        self.poses[r] = q
        self.placed_refs.add(r)
        p = self.spec.parts[r]
        for pd in p.pads:
            self.pad_xy[(r, pd.num)] = part_pad_xy_at(p, pd, q)
        if p.fixed or r.startswith("OPP_"):
            return
        c = part_court_at(p, q)
        self.placed_courts[r] = c
        self.placed_court_bounds[r] = c.bounds
        p_list: List[Tuple[str, sh.Geometry]] = []
        pb_list: List[Tuple[str, float, float, float, float, sh.Geometry]] = []
        min_x = min_y = math.inf
        max_x = max_y = -math.inf
        for pd, _, _, pg in part_pads_at(p, q):
            if pg.is_empty:
                continue
            b = pg.bounds
            p_list.append((pd.net, pg))
            pb_list.append((pd.net, b[0], b[1], b[2], b[3], pg))
            min_x = min(min_x, b[0])
            min_y = min(min_y, b[1])
            max_x = max(max_x, b[2])
            max_y = max(max_y, b[3])
        self.placed_pads[r] = p_list
        self.placed_pad_bounds[r] = pb_list
        if pb_list:
            self.placed_pad_envelopes[r] = (min_x, min_y, max_x, max_y)
        else:
            self.placed_pad_envelopes.pop(r, None)
        _stamp_part_on_grid(self.grid, self.env, c, q.ang_deg, self.spec.gap_nm)
        self._integral = None

    def lift(self, refs: Sequence[str]) -> Dict[str, Pose]:
        saved: Dict[str, Pose] = {}
        for r in refs:
            if r in self.placed_refs and not self.spec.parts[r].fixed and not r.startswith("OPP_"):
                saved[r] = self.poses[r]
                self.placed_refs.discard(r)
                self.placed_courts.pop(r, None)
                self.placed_court_bounds.pop(r, None)
                self.placed_pads.pop(r, None)
                self.placed_pad_bounds.pop(r, None)
                self.placed_pad_envelopes.pop(r, None)
        if saved:
            self.rebuild_grid()
        return saved

    def legal(self, ref: str, q: Pose, rigid_extra: Optional[List[Tuple[str, Pose]]] = None) -> bool:
        return part_legal_exact(
            self.spec,
            self.env,
            self.placed_courts,
            self.placed_pads,
            ref,
            q,
            rigid_extra=rigid_extra,
            placed_poses=self.poses,
            local_cache=self.local_cache,
            placed_court_bounds=self.placed_court_bounds,
            placed_pad_bounds=self.placed_pad_bounds,
            placed_pad_envelopes=self.placed_pad_envelopes,
        )

    def current_segments_mm(self, net_links: Sequence[Tuple[int, str, List[Tuple[str, str]]]]) -> List[Tuple[float, float, float, float, int]]:
        """Build lightweight Prim MST ratsnest segments (mm) among currently placed pins."""
        segs: List[Tuple[float, float, float, float, int]] = []
        for nid, _nname, pins in net_links:
            pts = []
            seen_r: Set[str] = set()
            for r, pn in pins:
                if r in self.placed_refs and r not in seen_r and (r, pn) in self.pad_xy:
                    seen_r.add(r)
                    px, py = self.pad_xy[(r, pn)]
                    pts.append((px / NM, py / NM))
            k = len(pts)
            if k < 2:
                continue
            if k == 2:
                segs.append((pts[0][0], pts[0][1], pts[1][0], pts[1][1], nid))
                continue
            # Tiny Prim MST
            in_t = [False] * k
            in_t[0] = True
            for _ in range(k - 1):
                best_d2 = math.inf
                bu = bv = 0
                for u in range(k):
                    if not in_t[u]:
                        continue
                    ux, uy = pts[u]
                    for v in range(k):
                        if in_t[v]:
                            continue
                        dx = pts[v][0] - ux
                        dy = pts[v][1] - uy
                        d2 = dx * dx + dy * dy
                        if d2 < best_d2:
                            best_d2 = d2
                            bu, bv = u, v
                in_t[bv] = True
                segs.append((pts[bu][0], pts[bu][1], pts[bv][0], pts[bv][1], nid))
        return segs


def _peak_porosity(
    porosity: Optional[np.ndarray],
    env: FastStaticEnv,
    q: Pose,
    loc_bounds: Tuple[float, float, float, float],
) -> float:
    if porosity is None:
        return 0.0
    ny, nx = porosity.shape
    bx0, by0, bx1, by1 = loc_bounds
    mx = 0.5 * (bx0 + bx1)
    my = 0.5 * (by0 + by1)
    peak = 0.0
    for dy in (by0, my, by1 - 1.0):
        iy = int(math.floor((q.y_nm + dy - env.sat_y0) / env.sat_step))
        if iy < 0 or iy >= ny:
            continue
        for dx in (bx0, mx, bx1 - 1.0):
            ix = int(math.floor((q.x_nm + dx - env.sat_x0) / env.sat_step))
            if 0 <= ix < nx:
                v = float(porosity[iy, ix])
                if v > peak:
                    peak = v
    return peak


def _pack_single_seed_relations(
    spec: BoardSpec,
    env: FastStaticEnv,
    ir: PinRelationGraph,
    cfg: SlimeConfig,
    seed: int,
    slots: Sequence[Tuple[float, float, float, float, bool]],
) -> Tuple[Dict[str, Pose], bool]:
    """Run one complete Voronoi-free, onion-free pin-relation placement seed."""
    rng = random.Random(seed)
    local_cache = PartLocalCache(spec)
    st = _RelationBoardState(spec, env, local_cache)

    # Local non-GND nets (<= 20 pins) indexed per part for fast pad-to-pad scoring
    net_links: List[Tuple[int, str, List[Tuple[str, str]]]] = []
    part_net_peers: Dict[str, List[Tuple[int, str, int, float, str, str, str]]] = defaultdict(list)
    # tuple: (net_id, net_name, tier, edge_weight, my_pad, peer_ref, peer_pad)
    for nid, net in enumerate(spec.nets):
        if is_ground_net(net.name) or len(net.pins) < 2 or len(net.pins) > 20 or net.weight <= 0:
            continue
        valid_pins = [(r, pn) for r, pn in net.pins if r in spec.parts]
        uniq_refs = list(dict.fromkeys(r for r, _ in valid_pins))
        if len(uniq_refs) < 2:
            continue
        net_links.append((nid, net.name, valid_pins))
        ew = net.weight / max(1.0, len(uniq_refs) - 1)
        for ra, pa in valid_pins:
            for rb, pb in valid_pins:
                if ra != rb:
                    part_net_peers[ra].append((nid, net.name, net.tier, ew, pa, rb, pb))

    # Indirect 1-hop active-to-active pin links through series_inline / rc_snubber bridges!
    indirect_peers: Dict[str, List[Tuple[str, str, str, float]]] = defaultdict(list)
    # my_ref -> [(my_pad, peer_ref, peer_pad, weight)]
    for rel in ir.relations:
        if rel.kind == "series_inline" and rel.src_pins and rel.dst_pins:
            for sp in rel.src_pins:
                for dp in rel.dst_pins:
                    if sp.ref != dp.ref:
                        indirect_peers[sp.ref].append((sp.pad, dp.ref, dp.pad, rel.weight * 0.55))
                        indirect_peers[dp.ref].append((dp.pad, sp.ref, sp.pad, rel.weight * 0.55))

    pad_lookup = {(r, pd.num): pd for r, p in spec.parts.items() for pd in p.pads}

    def _allowed_angles_for(ref: str, *, allow_oct: bool = True) -> Tuple[float, ...]:
        p = spec.parts[ref]
        if not p.can_rotate:
            return (norm_angle(p.ang0_deg),)
        angs = list(dict.fromkeys(norm_angle(a) for a in (p.allowed_angles or (0.0, 90.0, 180.0, 270.0))))
        if not allow_oct and len(angs) > 4:
            card = [a for a in angs if a in (0.0, 90.0, 180.0, 270.0)]
            if card:
                angs = card
        return tuple(angs)

    # ---- STAGE 1: MACRO ACTIVE DEVICES (ic_core) ----
    ic_cells = [c for c in ir.micro_cells if c.kind == "ic_core"]
    ic_leads = [c.members[0] for c in ic_cells]
    ic_by_lead = {c.members[0]: c for c in ic_cells}
    macro_targets = _compute_active_laplacian_targets(spec, env, ir, ic_leads, seed=seed)

    # Order movable ICs: largest (area + local reserve + active degree) first, with mild per-seed perturbation
    ic_order = sorted(
        ic_leads,
        key=lambda r: -(
            (spec.parts[r].court0.area / 1e12 + 0.8 * ir.local_area_reserve_mm2.get(r, 0.0))
            * (1.0 + 0.04 * sum(w for (a, b), w in ir.active_edges.items() if a == r or b == r))
            * rng.uniform(0.88, 1.12)
        ),
    )

    def _place_ic_cell(lead: str, target_xy: Tuple[float, float], existing_segs: List[Tuple[float, float, float, float, int]]) -> bool:
        cell = ic_by_lead[lead]
        grp = cell.members
        part = spec.parts[lead]
        tx, ty = target_xy
        tx_mm, ty_mm = tx / NM, ty / NM
        cand_angs = (norm_angle(part.ang0_deg),) if len(grp) > 1 else _allowed_angles_for(lead, allow_oct=False)
        integ = st.integral()

        # Precompute placed ICs for soft local-area-reserve breathing halo
        placed_ics = [
            (
                other,
                st.poses[other].x_nm / NM,
                st.poses[other].y_nm / NM,
                0.55 * math.sqrt(spec.parts[other].court0.area / 1e12 + 0.7 * ir.local_area_reserve_mm2.get(other, 0.0)),
            )
            for other in ic_leads
            if other != lead and other in st.placed_refs
        ]
        my_halo = 0.55 * math.sqrt(part.court0.area / 1e12 + 0.7 * ir.local_area_reserve_mm2.get(lead, 0.0))

        shortlist: List[Tuple[float, Pose]] = []
        for ang in cand_angs:
            loc = local_cache.get(lead, ang)
            bx0, by0, bx1, by1 = loc.court_bounds
            if len(grp) > 1:
                for g in grp[1:]:
                    gp = spec.parts[g]
                    dx_g, dy_g = gp.x0_nm - part.x0_nm, gp.y0_nm - part.y0_nm
                    gl = local_cache.get(g, gp.ang0_deg).court_bounds
                    bx0, by0 = min(bx0, gl[0] + dx_g), min(by0, gl[1] + dy_g)
                    bx1, by1 = max(bx1, gl[2] + dx_g), max(by1, gl[3] + dy_g)
            w_nm = math.ceil(bx1) - math.floor(bx0)
            h_nm = math.ceil(by1) - math.floor(by0)
            free_xy = query_free_sat_from_integral(
                integ, env.sat_ny, env.sat_nx, env.sat_x0, env.sat_y0, env.sat_step, w_nm, h_nm
            )
            if len(free_xy) == 0:
                continue
            cand_x = free_xy[:, 0] - math.floor(bx0)
            cand_y = free_xy[:, 1] - math.floor(by0)
            if slots:
                d_t = np.array(
                    [_geodesic_mm(float(x) / NM, float(y) / NM, tx_mm, ty_mm, slots) for x, y in zip(cand_x, cand_y)],
                    dtype=np.float64,
                )
            else:
                d_t = np.hypot(cand_x - tx, cand_y - ty) / NM
            top_idx = np.argsort(d_t)[:32]
            for i_c in top_idx:
                q = Pose(int(cand_x[i_c]), int(cand_y[i_c]), ang)
                cx_mm, cy_mm = q.x_nm / NM, q.y_nm / NM
                # 1) Distance to active Laplacian target + breathing halo from other placed ICs
                sc = 1.6 * float(d_t[i_c])
                for _o, ox, oy, o_halo in placed_ics:
                    sep = math.hypot(cx_mm - ox, cy_mm - oy)
                    want = my_halo + o_halo
                    if sep < want:
                        sc += 2.2 * (want - sep)
                # 2) Exact pad-to-pad wirelength, directional pin alignment, cyclic pin order, and crossings!
                wires: List[Tuple[float, float, float]] = []
                added_segs: List[Tuple[float, float, float, float, int]] = []
                # Direct net peers
                for nid, _nn, tier, ew, my_pn, peer_r, peer_pn in part_net_peers.get(lead, ()):
                    if peer_r in st.placed_refs and (peer_r, peer_pn) in st.pad_xy:
                        px, py = part_pad_xy_at(part, pad_lookup[(lead, my_pn)], q)
                        qx, qy = st.pad_xy[(peer_r, peer_pn)]
                        px_m, py_m, qx_m, qy_m = px / NM, py / NM, qx / NM, qy / NM
                        w_mult = 1.6 if spec.parts[peer_r].fixed else 1.2
                        geo = _geodesic_mm(px_m, py_m, qx_m, qy_m, slots)
                        straight = math.hypot(qx_m - px_m, qy_m - py_m)
                        sc += (0.28 if tier == 1 else 0.16) * ew * w_mult * geo
                        if geo > straight + 1.0:
                            sc += (2.5 if tier == 1 else 1.0) * ew
                        ax, ay = px_m - cx_mm, py_m - cy_mm
                        bx_, by_ = qx_m - cx_mm, qy_m - cy_mm
                        if (ax or ay) and (bx_ or by_):
                            sa = math.atan2(ay, ax)
                            ta = math.atan2(by_, bx_)
                            sc += 0.45 * ew * w_mult * (1.0 - math.cos(ta - sa))
                            wires.append((sa, ta, ew * w_mult))
                        added_segs.append((px_m, py_m, qx_m, qy_m, nid))
                    elif peer_r in macro_targets:
                        px, py = part_pad_xy_at(part, pad_lookup[(lead, my_pn)], q)
                        qx_m, qy_m = macro_targets[peer_r][0] / NM, macro_targets[peer_r][1] / NM
                        px_m, py_m = px / NM, py / NM
                        sc += 0.10 * ew * math.hypot(qx_m - px_m, qy_m - py_m)
                        ax, ay = px_m - cx_mm, py_m - cy_mm
                        bx_, by_ = qx_m - cx_mm, qy_m - cy_mm
                        if (ax or ay) and (bx_ or by_):
                            sa = math.atan2(ay, ax)
                            ta = math.atan2(by_, bx_)
                            sc += 0.25 * ew * (1.0 - math.cos(ta - sa))
                            wires.append((sa, ta, ew * 0.5))
                # Indirect 1-hop series_inline peers (e.g. U5 <-> J3 via C39/R45, U1 <-> D1 via R9/10/11)
                for my_pn, peer_r, peer_pn, ew in indirect_peers.get(lead, ()):
                    if (lead, my_pn) not in pad_lookup:
                        continue
                    px, py = part_pad_xy_at(part, pad_lookup[(lead, my_pn)], q)
                    px_m, py_m = px / NM, py / NM
                    if peer_r in st.placed_refs and (peer_r, peer_pn) in st.pad_xy:
                        qx_m, qy_m = st.pad_xy[(peer_r, peer_pn)][0] / NM, st.pad_xy[(peer_r, peer_pn)][1] / NM
                        sc += 0.14 * ew * _geodesic_mm(px_m, py_m, qx_m, qy_m, slots)
                    elif peer_r in macro_targets:
                        qx_m, qy_m = macro_targets[peer_r][0] / NM, macro_targets[peer_r][1] / NM
                        sc += 0.08 * ew * math.hypot(qx_m - px_m, qy_m - py_m)
                sc += 2.2 * _cyclic_pin_order_cost(wires)
                # Crossings against existing + self-added segments
                xng = 0
                for si, sa_seg in enumerate(added_segs):
                    for sb_seg in added_segs[si + 1 :]:
                        if sa_seg[4] != sb_seg[4] and _segments_cross(
                            sa_seg[0], sa_seg[1], sa_seg[2], sa_seg[3],
                            sb_seg[0], sb_seg[1], sb_seg[2], sb_seg[3],
                        ):
                            xng += 1
                    for eb_seg in existing_segs:
                        if sa_seg[4] != eb_seg[4] and _segments_cross(
                            sa_seg[0], sa_seg[1], sa_seg[2], sa_seg[3],
                            eb_seg[0], eb_seg[1], eb_seg[2], eb_seg[3],
                        ):
                            xng += 1
                sc += 3.2 * xng
                shortlist.append((sc, q))

        shortlist.sort(key=lambda item: item[0])
        chosen: Optional[Pose] = None
        for _, q in shortlist[:40]:
            extras = (
                [
                    (
                        g,
                        Pose(
                            q.x_nm + spec.parts[g].x0_nm - part.x0_nm,
                            q.y_nm + spec.parts[g].y0_nm - part.y0_nm,
                            spec.parts[g].ang0_deg,
                        ),
                    )
                    for g in grp[1:]
                ]
                if len(grp) > 1
                else None
            )
            if st.legal(lead, q, extras):
                chosen = q
                break

        if chosen is None:
            # Conservative fallback: try native pose if legal, else sweep free pixels
            q_nat = Pose(part.x0_nm, part.y0_nm, part.ang0_deg)
            if norm_angle(q_nat.ang_deg) in cand_angs and st.legal(lead, q_nat):
                chosen = q_nat
            else:
                ny_g, nx_g = st.grid.shape
                pts_fb: List[Tuple[float, int, int]] = []
                for iy in range(ny_g):
                    py = env.sat_y0 + iy * env.sat_step
                    for ix in range(nx_g):
                        if not st.grid[iy, ix]:
                            px = env.sat_x0 + ix * env.sat_step
                            pts_fb.append((math.hypot(px - tx, py - ty), px, py))
                pts_fb.sort()
                for _, px, py in pts_fb[:200]:
                    for ang in cand_angs:
                        q = Pose(px, py, ang)
                        if st.legal(lead, q):
                            chosen = q
                            break
                    if chosen is not None:
                        break
        if chosen is None:
            return False

        st.commit(lead, chosen)
        for g in grp[1:]:
            st.commit(
                g,
                Pose(
                    chosen.x_nm + spec.parts[g].x0_nm - part.x0_nm,
                    chosen.y_nm + spec.parts[g].y0_nm - part.y0_nm,
                    spec.parts[g].ang0_deg,
                ),
            )
        return True

    for lead in ic_order:
        existing_segs = st.current_segments_mm(net_links)
        if not _place_ic_cell(lead, macro_targets[lead], existing_segs):
            return dict(st.poses), False

    # 2nd-pass IC re-orientation/coordinate polish against ALL now-placed neighbor ICs!
    for lead in ic_order:
        cell = ic_by_lead[lead]
        if len(cell.members) > 1:
            continue
        old_q = st.poses[lead]
        st.lift(cell.members)
        existing_segs = st.current_segments_mm(net_links)
        # Re-aim at actual placed electrical neighbor centroid blended with macro target
        sx = sy = sw = 0.0
        for _nid, _nn, tier, ew, _mp, pr, ppn in part_net_peers.get(lead, ()):
            if pr in st.placed_refs and (pr, ppn) in st.pad_xy:
                w = ew * (1.8 if tier == 1 else 1.0)
                sx += w * st.pad_xy[(pr, ppn)][0]
                sy += w * st.pad_xy[(pr, ppn)][1]
                sw += w
        t_new = (sx / sw, sy / sw) if sw > 0.0 else macro_targets[lead]
        t_mix = (0.65 * t_new[0] + 0.35 * macro_targets[lead][0], 0.65 * t_new[1] + 0.35 * macro_targets[lead][1])
        if not _place_ic_cell(lead, t_mix, existing_segs):
            st.commit(lead, old_q)

    # ---- STAGE 2: SIGNAL PIN-ESCAPE POROSITY FIELD ----
    porosity = _compute_signal_porosity_field(spec, env, ir, st.poses, st.placed_refs, strength=cfg.porosity_strength)

    # ---- STAGE 3: RELATION-PRIORITY MICRO-CELL & OCTILINEAR SATELLITE PACKING ----
    kind_rank = {"pin_loop": 0, "esd_guard": 1, "decoupling": 2, "motif": 3, "inline": 4, "bias": 5, "misc": 6}
    sat_cells = [c for c in ir.micro_cells if c.kind != "ic_core"]
    sat_cells.sort(
        key=lambda c: (
            c.priority,
            kind_rank.get(c.kind, 9),
            -sum(spec.parts[m].court0.area for m in c.members),
            c.cell_id,
        )
    )

    def _pin_xy_or_center(pr: PinRef) -> Optional[Tuple[float, float]]:
        if (pr.ref, pr.pad) in st.pad_xy:
            xy = st.pad_xy[(pr.ref, pr.pad)]
            return (float(xy[0]), float(xy[1]))
        if pr.ref in st.placed_refs:
            q = st.poses[pr.ref]
            return (float(q.x_nm), float(q.y_nm))
        return None

    def _cell_target_xy(cell: MicroCell, ref: str) -> Tuple[float, float]:
        src_pts = [pt for pr in cell.src_pins if (pt := _pin_xy_or_center(pr)) is not None]
        dst_pts = [pt for pr in cell.dst_pins if (pt := _pin_xy_or_center(pr)) is not None]
        if src_pts and dst_pts:
            sx = sum(p[0] for p in src_pts) / len(src_pts)
            sy = sum(p[1] for p in src_pts) / len(src_pts)
            dx = sum(p[0] for p in dst_pts) / len(dst_pts)
            dy = sum(p[1] for p in dst_pts) / len(dst_pts)
            b = cell.target_bias
            return ((1.0 - b) * sx + b * dx, (1.0 - b) * sy + b * dy)
        if src_pts:
            if len(src_pts) >= 2 and cell.target_bias > 0.0:
                b = cell.target_bias
                return ((1.0 - b) * src_pts[0][0] + b * src_pts[1][0], (1.0 - b) * src_pts[0][1] + b * src_pts[1][1])
            return (sum(p[0] for p in src_pts) / len(src_pts), sum(p[1] for p in src_pts) / len(src_pts))
        if cell.anchor_ref and cell.anchor_ref in st.placed_refs:
            q = st.poses[cell.anchor_ref]
            return (float(q.x_nm), float(q.y_nm))
        # Fallback: placed electrical neighbors
        sx = sy = sw = 0.0
        for _nid, _nn, tier, ew, _mp, pr, ppn in part_net_peers.get(ref, ()):
            if pr in st.placed_refs and (pr, ppn) in st.pad_xy:
                w = ew * (2.0 if tier == 1 else 1.0)
                sx += w * st.pad_xy[(pr, ppn)][0]
                sy += w * st.pad_xy[(pr, ppn)][1]
                sw += w
        if sw > 0.0:
            return (sx / sw, sy / sw)
        return (float(spec.parts[ref].x0_nm), float(spec.parts[ref].y0_nm))

    # Track placed sibling positions per anchor for crisp rank alignment bonus
    siblings_by_anchor: Dict[str, List[str]] = defaultdict(list)

    def _place_satellite_part(
        ref: str,
        cell: MicroCell,
        existing_segs: List[Tuple[float, float, float, float, int]],
        *,
        extra_partner_ref: Optional[str] = None,
    ) -> bool:
        part = spec.parts[ref]
        tx, ty = _cell_target_xy(cell, ref)
        if extra_partner_ref and extra_partner_ref in st.placed_refs:
            pq = st.poses[extra_partner_ref]
            tx = 0.45 * tx + 0.55 * pq.x_nm
            ty = 0.45 * ty + 0.55 * pq.y_nm
        tx_mm, ty_mm = tx / NM, ty / NM
        cand_angs = _allowed_angles_for(ref, allow_oct=True)
        integ = st.integral()
        sibs = siblings_by_anchor.get(cell.anchor_ref or "", [])

        # Decoupling / pin-loop explicit target pad
        decap_target_xy: Optional[Tuple[float, float]] = None
        decap_rail_pad: Optional[PadSpec] = None
        decap_gnd_pad: Optional[PadSpec] = None
        if cell.kind == "decoupling" and ref in ir.decoupling_pins:
            own_r, own_pn = ir.decoupling_pins[ref]
            decap_target_xy = _pin_xy_or_center(PinRef(own_r, own_pn)) if own_pn else (
                (float(st.poses[own_r].x_nm), float(st.poses[own_r].y_nm)) if own_r in st.placed_refs else None
            )
            decap_gnd_pad = next((pd for pd in part.pads if is_ground_net(pd.net)), None)
            decap_rail_pad = next((pd for pd in part.pads if pd.net and not is_ground_net(pd.net)), None)

        # Fine-pitch escape standoff around decoupling parent IC (keeps 0.40 mm QFN pins escapable!)
        decap_min_standoff_mm = 0.0
        decap_parent_box: Optional[Tuple[float, float, float, float]] = None
        if cell.kind == "decoupling" and cell.anchor_ref and cell.anchor_ref in st.placed_court_bounds:
            stand_nm = fine_pitch_escape_standoff_nm(spec.parts[cell.anchor_ref], spec.gap_nm)
            if stand_nm > spec.gap_nm + 30_000:
                decap_min_standoff_mm = (stand_nm - spec.gap_nm) / NM
                decap_parent_box = st.placed_court_bounds[cell.anchor_ref]

        # Precompute ESD ordering vector (connector -> downstream IC)
        esd_src_mm = None
        esd_dir = None
        if cell.kind == "esd_guard" and cell.src_pins and cell.dst_pins:
            sp0 = _pin_xy_or_center(cell.src_pins[0])
            dp0 = _pin_xy_or_center(cell.dst_pins[0])
            if sp0 and dp0:
                esd_src_mm = (sp0[0] / NM, sp0[1] / NM)
                vx, vy = dp0[0] - sp0[0], dp0[1] - sp0[1]
                vl = math.hypot(vx, vy)
                if vl > 1.0:
                    esd_dir = (vx / vl, vy / vl)

        # Precompute placed neighbor endpoints for fast inner-loop Euclidean scoring!
        my_links: List[Tuple[int, int, float, PadSpec, float, float]] = []
        # (nid, tier, ew, my_pad, peer_x_mm, peer_y_mm)
        for nid, _nn, tier, ew, my_pn, pr, ppn in part_net_peers.get(ref, ()):
            if pr in st.placed_refs and (pr, ppn) in st.pad_xy and (ref, my_pn) in pad_lookup:
                qx, qy = st.pad_xy[(pr, ppn)]
                my_links.append((nid, tier, ew, pad_lookup[(ref, my_pn)], qx / NM, qy / NM))

        # Group orientations by identical local bbox so SAT is queried at most once per distinct shape!
        by_box: Dict[Tuple[int, int, int, int], List[float]] = defaultdict(list)
        for ang in cand_angs:
            b = local_cache.get(ref, ang).court_bounds
            key = (math.floor(b[0]), math.floor(b[1]), math.ceil(b[2]), math.ceil(b[3]))
            by_box[key].append(ang)

        shortlist: List[Tuple[float, Pose]] = []
        for (bx0, by0, bx1, by1), angs_grp in by_box.items():
            w_nm, h_nm = bx1 - bx0, by1 - by0
            free_xy = query_free_sat_from_integral(
                integ, env.sat_ny, env.sat_nx, env.sat_x0, env.sat_y0, env.sat_step, w_nm, h_nm
            )
            if len(free_xy) == 0:
                continue
            cand_x = free_xy[:, 0] - bx0
            cand_y = free_xy[:, 1] - by0
            if slots:
                d_t = np.array(
                    [_geodesic_mm(float(x) / NM, float(y) / NM, tx_mm, ty_mm, slots) for x, y in zip(cand_x, cand_y)],
                    dtype=np.float64,
                )
            else:
                d_t = np.hypot(cand_x - tx, cand_y - ty) / NM
            top_idx = np.argsort(d_t)[:28]

            for ang in angs_grp:
                loc = local_cache.get(ref, ang)
                loc_b = loc.court_bounds
                for i_c in top_idx:
                    q = Pose(int(cand_x[i_c]), int(cand_y[i_c]), ang)
                    sc = 1.15 * float(d_t[i_c])

                    # 1) Exact decoupling rail-pad distance & outward-GND polarity!
                    if decap_target_xy is not None and decap_rail_pad is not None:
                        rx, ry = part_pad_xy_at(part, decap_rail_pad, q)
                        d_rail = math.hypot(rx - decap_target_xy[0], ry - decap_target_xy[1]) / NM
                        sc += 4.5 * d_rail
                        if decap_gnd_pad is not None:
                            gx, gy = part_pad_xy_at(part, decap_gnd_pad, q)
                            d_gnd = math.hypot(gx - decap_target_xy[0], gy - decap_target_xy[1]) / NM
                            if d_gnd < d_rail - 0.12:
                                sc += 2.2  # penalize backwards polarity
                        if decap_parent_box is not None and decap_min_standoff_mm > 0.0:
                            cx0, cy0, cx1, cy1 = (
                                loc_b[0] + q.x_nm,
                                loc_b[1] + q.y_nm,
                                loc_b[2] + q.x_nm,
                                loc_b[3] + q.y_nm,
                            )
                            dx_p = max(0.0, max(cx0 - decap_parent_box[2], decap_parent_box[0] - cx1)) / NM
                            dy_p = max(0.0, max(cy0 - decap_parent_box[3], decap_parent_box[1] - cy1)) / NM
                            gap_p = math.hypot(dx_p, dy_p)
                            if gap_p < decap_min_standoff_mm:
                                sc += 1.6 * (decap_min_standoff_mm - gap_p)

                    # 2) ESD ordering penalty: stay on the IC-facing side of the connector pin!
                    if esd_src_mm is not None and esd_dir is not None:
                        proj = ((q.x_nm / NM) - esd_src_mm[0]) * esd_dir[0] + ((q.y_nm / NM) - esd_src_mm[1]) * esd_dir[1]
                        if proj < -0.5:
                            sc += 3.5 * abs(proj)

                    # 3) Exact Euclidean pad-to-pad distance + slot penalty + incremental crossings
                    added_s: List[Tuple[float, float, float, float, int]] = []
                    for nid, tier, ew, my_pd, qx_m, qy_m in my_links:
                        px, py = part_pad_xy_at(part, my_pd, q)
                        px_m, py_m = px / NM, py / NM
                        geo = _geodesic_mm(px_m, py_m, qx_m, qy_m, slots)
                        straight = math.hypot(qx_m - px_m, qy_m - py_m)
                        gain = 0.35 if tier == 1 else 0.18
                        sc += gain * ew * geo
                        if geo > straight + 1.0:
                            sc += (2.5 if tier == 1 else 0.9) * ew
                        added_s.append((px_m, py_m, qx_m, qy_m, nid))

                    # 4) Signal pin-escape porosity (keeps fine-pitch QFN signal rows open!)
                    if not cell.porosity_exempt:
                        peak_p = _peak_porosity(porosity, env, q, loc_b)
                        if peak_p > 0.0:
                            sc += 4.2 * peak_p

                    # 5) Sibling alignment & clean orientation bonus
                    for s_ref in sibs:
                        sq = st.poses[s_ref]
                        dx_s = abs(q.x_nm - sq.x_nm)
                        dy_s = abs(q.y_nm - sq.y_nm)
                        if dx_s + dy_s <= 4 * NM and min(dx_s, dy_s) <= 120_000:
                            sc -= 0.75
                            if abs(norm_angle(q.ang_deg - sq.ang_deg)) in (0.0, 180.0):
                                sc -= 0.35
                            break

                    # 6) Incremental ratsnest crossings
                    if added_s:
                        xng = 0
                        for si, sa_seg in enumerate(added_s):
                            for sb_seg in added_s[si + 1 :]:
                                if sa_seg[4] != sb_seg[4] and _segments_cross(
                                    sa_seg[0], sa_seg[1], sa_seg[2], sa_seg[3],
                                    sb_seg[0], sb_seg[1], sb_seg[2], sb_seg[3],
                                ):
                                    xng += 1
                            for eb_seg in existing_segs:
                                if sa_seg[4] != eb_seg[4] and _segments_cross(
                                    sa_seg[0], sa_seg[1], sa_seg[2], sa_seg[3],
                                    eb_seg[0], eb_seg[1], eb_seg[2], eb_seg[3],
                                ):
                                    xng += 1
                        sc += 3.0 * xng

                    shortlist.append((sc, q))

        shortlist.sort(key=lambda item: item[0])
        chosen: Optional[Pose] = None
        for _, q in shortlist[:36]:
            if st.legal(ref, q):
                chosen = q
                break

        if chosen is None:
            # Conservative fallback: native pose if legal, else exact free-grid sweep
            q_nat = Pose(part.x0_nm, part.y0_nm, part.ang0_deg)
            if norm_angle(q_nat.ang_deg) in cand_angs and st.legal(ref, q_nat):
                chosen = q_nat
            else:
                ny_g, nx_g = st.grid.shape
                pts_fb: List[Tuple[float, int, int]] = []
                for iy in range(ny_g):
                    py = env.sat_y0 + iy * env.sat_step
                    for ix in range(nx_g):
                        if not st.grid[iy, ix]:
                            px = env.sat_x0 + ix * env.sat_step
                            pts_fb.append((math.hypot(px - tx, py - ty), px, py))
                pts_fb.sort()
                for _, px, py in pts_fb[:250]:
                    for ang in cand_angs:
                        q = Pose(px, py, ang)
                        if st.legal(ref, q):
                            chosen = q
                            break
                    if chosen is not None:
                        break
        if chosen is None:
            return False

        st.commit(ref, chosen)
        if cell.anchor_ref:
            siblings_by_anchor[cell.anchor_ref].append(ref)
        return True

    for cell in sat_cells:
        existing_segs = st.current_segments_mm(net_links)
        prev_member: Optional[str] = None
        for m in cell.members:
            if m in st.placed_refs:
                prev_member = m
                continue
            if not _place_satellite_part(m, cell, existing_segs, extra_partner_ref=prev_member):
                return dict(st.poses), False
            prev_member = m

    # Quick Euclidean 180-deg polarity polish on all movable 2-pin passives
    for r, p in spec.parts.items():
        if p.fixed or r.startswith("OPP_") or not p.is_two_pin or not p.can_rotate:
            continue
        cur_q = st.poses[r]
        flip_ang = norm_angle(cur_q.ang_deg + 180.0)
        if flip_ang not in _allowed_angles_for(r, allow_oct=True):
            continue
        links_r = part_net_peers.get(r, ())
        if not links_r:
            continue

        def _pad_len(q: Pose) -> float:
            tot = 0.0
            for _nid, _nn, tier, ew, mp, pr, ppn in links_r:
                if pr in st.placed_refs and (pr, ppn) in st.pad_xy and (r, mp) in pad_lookup:
                    px, py = part_pad_xy_at(p, pad_lookup[(r, mp)], q)
                    qx, qy = st.pad_xy[(pr, ppn)]
                    tot += ew * (1.8 if tier == 1 else 1.0) * math.hypot(qx - px, qy - py) / NM
            return tot

        flip_q = Pose(cur_q.x_nm, cur_q.y_nm, flip_ang)
        if _pad_len(flip_q) + 0.05 < _pad_len(cur_q):
            st.lift([r])
            if st.legal(r, flip_q):
                st.commit(r, flip_q)
            else:
                st.commit(r, cur_q)

    return dict(st.poses), True


def _with_relation_decoupling_ties(
    spec: BoardSpec,
    ir: PinRelationGraph,
    *,
    tier: int = 3,
    weight: float = 6.0,
) -> BoardSpec:
    """Shallow BoardSpec copy with synthetic `tier=3` 2-pin ties for wide-rail decoupling & flying loops.

    Using `tier=3` keeps `rank == 0` in `slime_prep.cpp:auto_condition_board` so synthetic ties
    never steal critical-branch slots while still pulling decoupling caps toward their true schematic pins.
    """
    if not ir.decoupling_pins:
        return spec
    existing = {n.name for n in spec.nets}
    pad_keys = {(r, pd.num) for r, p in spec.parts.items() for pd in p.pads}
    net_by_name = {n.name: n for n in spec.nets}
    extra: List[NetSpec] = []
    for cap_ref, (own_ref, own_pad) in sorted(ir.decoupling_pins.items()):
        if cap_ref not in spec.parts or own_ref not in spec.parts or not own_pad:
            continue
        rpad = next((pd for pd in spec.parts[cap_ref].pads if pd.net and not is_ground_net(pd.net)), None)
        if rpad is None:
            continue
        rnet = net_by_name.get(rpad.net)
        if rnet is not None and len(rnet.pins) <= 3:
            continue
        a = (cap_ref, rpad.num)
        b = (own_ref, own_pad)
        if a not in pad_keys or b not in pad_keys:
            continue
        sname = f"__rel_decap__:{cap_ref}:{own_ref}:{own_pad}"
        if sname in existing:
            continue
        existing.add(sname)
        extra.append(NetSpec(name=sname, tier=tier, weight=weight, pins=[a, b], width_mm=0.22))
    if not extra:
        return spec
    return replace(spec, nets=[*spec.nets, *extra])


def _audit_relation_poses(
    spec: BoardSpec,
    poses: Dict[str, Pose],
    ir: PinRelationGraph,
    cfg: SlimeConfig,
    seed: int,
) -> SlimeResult:
    """Audit poses via C++ `solve_slime_incremental(..., dirty_parts=())` with pure-Python fallback."""
    owner1: Dict[str, Optional[str]] = {}
    shell: Dict[str, int] = {}
    is_bridge: Dict[str, bool] = {}
    for r, p in spec.parts.items():
        if p.fixed or r.startswith("OPP_"):
            owner1[r] = r
            shell[r] = 0
            is_bridge[r] = False
    for c in ir.micro_cells:
        for m in c.members:
            owner1[m] = c.anchor_ref or c.members[0]
            shell[m] = 0 if c.kind == "ic_core" else (1 if c.priority <= 1 else 2)
            is_bridge[m] = c.kind == "inline"
    for r in spec.parts:
        owner1.setdefault(r, r)
        shell.setdefault(r, 2)
        is_bridge.setdefault(r, False)
    modules_map = {r: (owner1[r] or r) for r in spec.parts}

    use_cpp = engine._LIBRARY.is_file() or bool(cfg.remote_url)
    if use_cpp:
        try:
            audit_cfg = replace(
                cfg,
                seeds=(seed,),
                num_threads=1,
                enable_cg_alns=False,
                alns_budget_ms=0.0,
                warm_poses=poses,
                dirty_parts=(),
                verify=False,
                physarum_feedback_epochs=0,
            )
            res = engine.solve_slime_incremental(spec, warm_poses=poses, dirty_parts=(), config=audit_cfg, verify=False)
            return replace(
                res,
                owner1=owner1,
                shell=shell,
                is_bridge=is_bridge,
                voronoi_centers_mm={},
                voronoi_weights_mm2={},
                metrics=architectural_metrics(spec, res.poses, modules_map),
            )
        except Exception:
            pass

    t0 = time.perf_counter()
    issues = verify_hard_geometry(spec, poses)
    metrics = architectural_metrics(spec, poses, modules_map)
    branches = _auto_critical_branches(spec, max_branches=24)
    router = DetourRouter(spec, grid_mm=cfg.detour_grid_mm)
    dres = router.evaluate_branches(poses, branches)
    items: List[BranchRouteResult] = []
    unrt = 0
    ratios: List[float] = []
    for br in branches:
        dr = dres[br.id]
        if not dr.found:
            unrt += 1
        elif math.isfinite(dr.detour_ratio):
            ratios.append(dr.detour_ratio)
        items.append(
            BranchRouteResult(dr.branch_id, dr.found, dr.length_mm, dr.straight_mm, dr.straight_clear, dr.detour_ratio, dr.path_mm, 0, 0.0)
        )
    rt_ms = (time.perf_counter() - t0) * 1000.0
    summary = NegotiatedSummary(
        unroutable_count=unrt,
        total_vias=0,
        worst_detour_ratio=max(ratios) if ratios else 1.0,
        mean_detour_ratio=(sum(ratios) / len(ratios)) if ratios else 1.0,
        overlap_cells=0,
        runtime_ms=rt_ms,
        results=items,
    )
    return SlimeResult(
        poses=dict(poses),
        owner1=owner1,
        shell=shell,
        is_bridge=is_bridge,
        voronoi_centers_mm={},
        voronoi_weights_mm2={},
        route_summary=summary,
        total_wl_mm=float(metrics.get("weighted_hpwl_mm", 0.0)),
        tier1_wl_mm=float(metrics.get("tier1_hpwl_mm", 0.0)),
        crossings=int(metrics.get("crossings", count_ratsnest_crossings(spec, poses))),
        hard_ok=len(issues) == 0,
        hard_error="; ".join(issues),
        seed_used=seed,
        alns_accepted=0,
        runtime_ms=rt_ms,
        timings={"route_ms": rt_ms},
        metrics=metrics,
        backend="python-relations",
    )


def solve_pin_relations(
    spec: BoardSpec,
    ir: PinRelationGraph,
    config: Optional[SlimeConfig] = None,
    *,
    mode: str = "hybrid",
) -> Tuple[SlimeResult, RelationPackMetadata]:
    """Pack `spec` directly from `PinRelationGraph` (zero onion, zero Voronoi), optionally polishing in C++.

    Modes:
      - `"relations"`: multi-seed pin-relation micro-cell packing -> C++ PathFinder-lite audit
      - `"hybrid"`: `"relations"` + schematic-truth bypass tightening + bounded C++ CG-ALNS
        hotspot & IC-neighborhood polish + closed-loop 2-layer Physarum feedback
    """
    if mode not in ("relations", "hybrid"):
        raise ValueError(f"unsupported relation pack mode: {mode!r} (expected 'relations' or 'hybrid')")
    cfg = config or SlimeConfig()
    seeds = tuple(cfg.seeds) if cfg.seeds else (42,)
    t_all = time.perf_counter()

    env = FastStaticEnv(spec)
    slots = _extract_slot_boxes_mm(spec)

    t_pack0 = time.perf_counter()
    best_res: Optional[SlimeResult] = None
    best_rk = None
    for sd in seeds:
        poses, ok = _pack_single_seed_relations(spec, env, ir, cfg, sd, slots)
        if not ok:
            continue
        res = _audit_relation_poses(spec, poses, ir, cfg, sd)
        rk = _slime_rank_key(spec, res)
        if best_res is None or rk < best_rk:
            best_res = res
            best_rk = rk
    t_pack_ms = (time.perf_counter() - t_pack0) * 1000.0

    if best_res is None:
        # Fallback audit of native poses so callers always get a clean SlimeResult diagnostic
        nat = {r: Pose(p.x0_nm, p.y0_nm, p.ang0_deg) for r, p in spec.parts.items()}
        best_res = _audit_relation_poses(spec, nat, ir, cfg, seeds[0])

    result = best_res
    best_seed = result.seed_used
    decap_before = bypass_loop_stats(
        spec,
        result.poses,
        parent_overrides=ir.decoupling_owners,
        explicit_nuclei=cfg.explicit_nuclei,
        threshold_mm=2.0,
    )
    notes: List[str] = []
    timings_ms: Dict[str, float] = {"relation_pack_ms": round(t_pack_ms, 2)}

    owner1 = dict(result.owner1)
    shell = dict(result.shell)
    is_bridge = dict(result.is_bridge)
    modules_map = {r: (owner1[r] or r) for r in spec.parts}

    def _restore(res: SlimeResult) -> SlimeResult:
        return replace(
            res,
            owner1=owner1,
            shell=shell,
            is_bridge=is_bridge,
            voronoi_centers_mm={},
            voronoi_weights_mm2={},
            metrics=architectural_metrics(spec, res.poses, modules_map),
        )

    if mode == "hybrid" and result.hard_ok:
        t_pol0 = time.perf_counter()
        use_cpp = engine._LIBRARY.is_file() or bool(cfg.remote_url)
        cpp_spec = _with_relation_decoupling_ties(spec, ir, tier=3, weight=6.0)
        ic_nuclei = tuple(c.members[0] for c in ir.micro_cells if c.kind == "ic_core")
        eff_nuclei = cfg.explicit_nuclei if cfg.explicit_nuclei else ic_nuclei

        # 1) Schematic-truth decoupling tightening first
        if ir.decoupling_owners:
            mctx = _MiniHookCtx(cfg, ir.decoupling_owners)
            t1 = tighten_bypass_loops(
                spec,
                result,
                mctx,
                trigger_dist_mm=2.0,
                target_dist_mm=1.8,
                source_name="relation_bypass",
                parent_overrides=ir.decoupling_owners,
            )
            if t1 is not result and t1.hard_ok:
                result = _restore(t1)
                notes.extend(mctx.notes)

        if use_cpp:
            rel_hints = ir.to_engine_hints()

            def _try_polish(dirty: Tuple[str, ...], *, alns_ms: float, label: str, porosity_mult: float = 1.0) -> bool:
                nonlocal result
                if not dirty:
                    return False
                cur_rk = _slime_rank_key(spec, result)
                pcfg = replace(
                    cfg,
                    seeds=(best_seed,),
                    num_threads=1,
                    explicit_nuclei=eff_nuclei,
                    porosity_strength=cfg.porosity_strength * porosity_mult,
                    enable_cg_alns=cfg.enable_cg_alns,
                    alns_budget_ms=alns_ms,
                    warm_poses=result.poses,
                    dirty_parts=dirty,
                    verify=False,
                    physarum_feedback_epochs=0,
                    relation_hints=rel_hints,
                )
                try:
                    raw = engine.solve_slime_incremental(
                        cpp_spec, warm_poses=result.poses, dirty_parts=dirty, config=pcfg, verify=False
                    )
                    if not raw.hard_ok:
                        return False
                    aud = _audit_relation_poses(spec, raw.poses, ir, cfg, best_seed)
                    if not aud.hard_ok:
                        return False
                    new_rk = _slime_rank_key(spec, aud)
                    hard_fix = (
                        aud.route_summary.unroutable_count < result.route_summary.unroutable_count
                        or aud.route_summary.overlap_cells < result.route_summary.overlap_cells
                    )
                    if hard_fix:
                        accept = True
                    elif (
                        aud.route_summary.unroutable_count > result.route_summary.unroutable_count
                        or aud.route_summary.overlap_cells > result.route_summary.overlap_cells
                    ):
                        accept = False
                    elif new_rk < cur_rk:
                        # Do not trade huge WL / crossing bloat for a minor via or detour-band wiggle
                        wl_bloated = aud.total_wl_mm > result.total_wl_mm * 1.03 + 3.0
                        xng_bloated = aud.crossings > result.crossings + 5
                        accept = not (wl_bloated or xng_bloated)
                    else:
                        # Also accept clear wirelength + crossing wins if vias don't rise and detour stays close
                        same_vias_ok = aud.route_summary.total_vias <= result.route_summary.total_vias
                        det_close = aud.route_summary.worst_detour_ratio <= result.route_summary.worst_detour_ratio + 0.15
                        strong_elec_win = (
                            (aud.crossings <= result.crossings - 5 and aud.total_wl_mm <= result.total_wl_mm + 2.0)
                            or (aud.total_wl_mm <= result.total_wl_mm - 15.0 and aud.crossings <= result.crossings)
                        )
                        accept = same_vias_ok and det_close and strong_elec_win
                    if not accept:
                        return False
                    result = _restore(aud)
                    notes.append(f"{label}: improved via {len(dirty)} parts ({', '.join(dirty[:6])})")
                    return True
                except Exception as exc:
                    notes.append(f"{label} skipped: {exc}")
                return False

            # 2) Trouble-branch & crossing hotspot polish
            heat: Dict[str, float] = defaultdict(float)
            for br in result.route_summary.results:
                w_b = 100.0 if not br.found else (
                    (18.0 + br.congestion_cost if result.route_summary.overlap_cells > 0 else 0.0)
                    + 10.0 * max(0.0, br.detour_ratio - 1.15)
                    + 3.0 * br.via_count
                )
                if w_b <= 0.0:
                    continue
                for ref in branch_refs(spec, br.branch_id):
                    if ref in spec.parts and not spec.parts[ref].fixed and not ref.startswith("OPP_"):
                        heat[ref] += w_b * (1.0 if len(spec.parts[ref].pads) < 16 else 0.6)
            hot = tuple(r for r, _ in sorted(heat.items(), key=lambda kv: (-kv[1], kv[0]))[:16])
            _try_polish(hot, alns_ms=min(160.0, max(50.0, cfg.alns_budget_ms * 0.65)), label="hotspot_polish")

            # 3) Top hottest IC neighborhoods (IC + its anchored micro-cell members)
            by_anc: Dict[str, List[str]] = defaultdict(list)
            for c in ir.micro_cells:
                if c.anchor_ref:
                    by_anc[c.anchor_ref].extend(c.members)
            ic_heat = sorted(
                ic_nuclei,
                key=lambda ic_r: (
                    -sum(heat.get(m, 0.0) for m in by_anc.get(ic_r, [ic_r])),
                    -spec.parts[ic_r].court0.area,
                    ic_r,
                ),
            )
            for ic_r in ic_heat[:4]:
                nb = tuple(dict.fromkeys(m for m in [ic_r, *by_anc.get(ic_r, ())] if not spec.parts[m].fixed))
                if 2 <= len(nb) <= 18:
                    _try_polish(nb, alns_ms=min(100.0, max(40.0, cfg.alns_budget_ms * 0.4)), label=f"ic_hood({ic_r})")

            # 4) Outer inline/bias passive polish (lets C++ uncross remaining 2-pin bridges)
            outer_2p = [
                m
                for c in ir.micro_cells
                if c.kind in ("inline", "bias")
                for m in c.members
                if not spec.parts[m].fixed
            ]
            if outer_2p:
                pad_lkp = {(r, pd.num): pd for r, p in spec.parts.items() for pd in p.pads}
                stretch: Dict[str, float] = defaultdict(float)
                for net in spec.nets:
                    if is_ground_net(net.name) or len(net.pins) < 2 or len(net.pins) > 20:
                        continue
                    pts = [
                        (r, *part_pad_xy_at(spec.parts[r], pad_lkp[(r, pn)], result.poses[r]))
                        for r, pn in net.pins
                        if (r, pn) in pad_lkp and r in result.poses
                    ]
                    if len(pts) < 2:
                        continue
                    hpwl = ((max(p[1] for p in pts) - min(p[1] for p in pts)) + (max(p[2] for p in pts) - min(p[2] for p in pts))) / NM
                    for r, _, _ in pts:
                        if r in outer_2p:
                            stretch[r] += hpwl * net.weight / max(1.0, len(pts) - 1)
                top_outer = tuple(r for r, _ in sorted(stretch.items(), key=lambda kv: (-kv[1], kv[0]))[:22])
                _try_polish(top_outer, alns_ms=min(130.0, max(45.0, cfg.alns_budget_ms * 0.5)), label="outer_polish")

            # 5) Closed-loop 2-layer Physarum feedback
            if cfg.physarum_feedback_epochs > 0 and result.hard_ok:
                from slime.route.physarum import solve_physarum_for_board_spec

                for _ep in range(cfg.physarum_feedback_epochs):
                    try:
                        _guide, cong = solve_physarum_for_board_spec(spec, result.poses, remote_url=cfg.remote_url)
                        dirty = tuple(ref for ref, val in sorted(cong.items(), key=lambda kv: -kv[1]) if val > 0.05)[:8]
                        if not _try_polish(
                            dirty,
                            alns_ms=min(100.0, cfg.alns_budget_ms),
                            label="physarum_feedback",
                            porosity_mult=1.25,
                        ):
                            break
                    except Exception as exc:
                        notes.append(f"physarum_feedback skipped: {exc}")
                        break

        # 6) Final schematic-truth decoupling check
        if ir.decoupling_owners and result.hard_ok:
            mctx2 = _MiniHookCtx(cfg, ir.decoupling_owners)
            t2 = tighten_bypass_loops(
                spec,
                result,
                mctx2,
                trigger_dist_mm=2.0,
                target_dist_mm=1.8,
                source_name="relation_bypass_final",
                parent_overrides=ir.decoupling_owners,
            )
            if t2 is not result and t2.hard_ok:
                result = _restore(t2)
                notes.extend(mctx2.notes)

        timings_ms["hybrid_polish_ms"] = round((time.perf_counter() - t_pol0) * 1000.0, 2)

    decap_after = bypass_loop_stats(
        spec,
        result.poses,
        parent_overrides=ir.decoupling_owners,
        explicit_nuclei=cfg.explicit_nuclei,
        threshold_mm=2.0,
    )
    total_ms = (time.perf_counter() - t_all) * 1000.0
    timings_ms["total_ms"] = round(total_ms, 2)
    merged_timings = dict(result.timings)
    merged_timings.update(timings_ms)
    result = replace(
        result,
        runtime_ms=total_ms,
        timings=merged_timings,
        backend=f"relations-{mode}({result.backend})",
    )
    ir_dict = ir.to_dict()
    meta = RelationPackMetadata(
        mode=mode,
        seeds_tried=len(seeds),
        best_seed=best_seed,
        relation_counts=ir_dict["relation_counts"],
        micro_cell_counts=ir_dict["micro_cell_counts"],
        timings_ms=timings_ms,
        polish_notes=notes,
        decoupling_stats_before=decap_before,
        decoupling_stats_after=decap_after,
        ir_summary={
            "relation_counts": ir_dict["relation_counts"],
            "micro_cell_counts": ir_dict["micro_cell_counts"],
            "active_count": ir_dict["active_count"],
            "active_edge_count": ir_dict["active_edge_count"],
            "decoupling_count": ir_dict["decoupling_count"],
        },
    )
    return result, meta
