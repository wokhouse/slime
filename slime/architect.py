"""Global Architectural Floorplanner: Masterplan -> Joint SA + Datum Snap -> Detour Polish.

Optimizes macro module positions AND pin-directed architectural templates simultaneously
across the full allowed face, balancing:
  1. Hard legality (0 courtyard/pad/drill/keepout/outline/moving-rule/ink violations)
  2. Electrical physics (tight Tier-1 loops, short Tier-2 buses, minimal ratsnest crossings,
     actual width-aware 2D grid detour lengths on critical branches)
  3. Architectural craft (Swiss-grid datum alignment, clean inter-module routing avenues,
     uniform soldier-rank orientations, breathable pitch rhythm, 0.25 mm grid snap)
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import shapely as sh
from shapely.affinity import translate

from slime.config import (
    DEFAULT_ALIGN_TOL_NM,
    DEFAULT_AVENUE_NM,
    DEFAULT_DETOUR_GRID_MM,
    DEFAULT_GRID_NM,
    NM,
)
from slime.detour import BranchSpec, DetourResult, DetourRouter
from slime.model import (
    BoardSpec,
    PadSpec,
    Pose,
    architectural_metrics,
    count_ratsnest_crossings,
    part_pad_xy_at,
    verify_hard_geometry,
)
from slime.spatial import (
    FastStaticEnv,
    datum_alignment_bonus,
    local_net_score,
    two_pin_flip_angle,
)
from slime.synth import MacroTemplate, ModuleSpec, synthesize_macro_templates

logger = logging.getLogger(__name__)
_FastStaticEnv = FastStaticEnv


@dataclass
class ArchitectResult:
    poses: Dict[str, Pose]
    selected_templates: Dict[str, str]
    module_boxes_mm: Dict[str, Tuple[float, float, float, float]]
    metrics: Dict[str, float]
    detour_results: Dict[str, DetourResult]
    score: float
    accepted_moves: int
    evaluated_states: int


def _compute_external_targets(spec: BoardSpec, modules: List[ModuleSpec]) -> Dict[str, Dict[str, Tuple[float, float]]]:
    """For each module, estimate external target coordinates per net from fixed anchors & other modules' seeds."""
    pad_xy = {}
    for r, p in spec.parts.items():
        for pd in p.pads:
            pad_xy.setdefault((r, pd.num), (pd.x0_nm, pd.y0_nm))

    out: Dict[str, Dict[str, Tuple[float, float]]] = {}
    for m in modules:
        mset = set(m.members)
        tmap: Dict[str, Tuple[float, float]] = {}
        for net in spec.nets:
            ext_pts = []
            for r, pnum in net.pins:
                if r not in mset and (r, pnum) in pad_xy:
                    w = 3.0 if spec.parts[r].fixed else 1.0
                    ext_pts.append((pad_xy[(r, pnum)][0], pad_xy[(r, pnum)][1], w))
            if ext_pts:
                sw = sum(x[2] for x in ext_pts)
                tmap[net.name] = (sum(x[0] * x[2] for x in ext_pts) / sw, sum(x[1] * x[2] for x in ext_pts) / sw)
        out[m.id] = tmap
    return out


def _boxes_overlap_gap(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int], gap: int) -> bool:
    dx = max(0, max(a[0] - b[2], b[0] - a[2]))
    dy = max(0, max(a[1] - b[3], b[1] - a[3]))
    return dx * dx + dy * dy < gap * gap


def _placed_sub_boxes(state_items) -> List[Tuple[int, int, int, int]]:
    """Collect tight non-convex sub-rectangles for all placed modules (keeps slime corners open!)."""
    out = []
    for ot, (ox, oy) in state_items:
        sbs = ot.sub_boxes_nm or ((0, 0, ot.width_nm, ot.height_nm),)
        for sx0, sy0, sx1, sy1 in sbs:
            out.append((ox + sx0, oy + sy0, ox + sx1, oy + sy1))
    return out


def _templates_pair_legal(
    spec: BoardSpec,
    t1: MacroTemplate,
    o1: Tuple[int, int],
    t2: MacroTemplate,
    o2: Tuple[int, int],
    enforce_exclusive_box: bool = True,
) -> bool:
    """Fast exact non-convex pairwise check using tight sub-boxes (frees slime corners!)."""
    b1 = (o1[0], o1[1], o1[0] + t1.width_nm, o1[1] + t1.height_nm)
    b2 = (o2[0], o2[1], o2[0] + t2.width_nm, o2[1] + t2.height_nm)
    # Fast outer-bbox early accept!
    if not _boxes_overlap_gap(b1, b2, max(spec.gap_nm, spec.copper_gap_nm) + 5_000):
        return True
    sbs1 = t1.sub_boxes_nm or ((0, 0, t1.width_nm, t1.height_nm),)
    sbs2 = t2.sub_boxes_nm or ((0, 0, t2.width_nm, t2.height_nm),)
    if enforce_exclusive_box:
        for sx0, sy0, sx1, sy1 in sbs1:
            a = (o1[0] + sx0, o1[1] + sy0, o1[0] + sx1, o1[1] + sy1)
            for tx0, ty0, tx1, ty1 in sbs2:
                b = (o2[0] + tx0, o2[1] + ty0, o2[0] + tx1, o2[1] + ty1)
                if _boxes_overlap_gap(a, b, spec.gap_nm):
                    return False
    # Check copper clearance only for pad bboxes that could come within copper_gap_nm!
    cg = spec.copper_gap_nm
    pb1 = t1.rel_pad_bounds if len(t1.rel_pad_bounds) == len(t1.rel_pads) else None
    pb2 = t2.rel_pad_bounds if len(t2.rel_pad_bounds) == len(t2.rel_pads) else None
    o1x, o1y = o1
    o2x, o2y = o2
    b2x0, b2y0, b2x1, b2y1 = b2
    for i1, (_r1, n1, p1) in enumerate(t1.rel_pads):
        x0, y0, x1, y1 = pb1[i1] if pb1 is not None else p1.bounds
        ax0, ay0, ax1, ay1 = x0 + o1x, y0 + o1y, x1 + o1x, y1 + o1y
        if ax1 + cg < b2x0 or ax0 - cg > b2x1 or ay1 + cg < b2y0 or ay0 - cg > b2y1:
            continue
        tp1 = None
        for i2, (_r2, n2, p2) in enumerate(t2.rel_pads):
            if n1 and n1 == n2:
                continue
            u0, v0, u1, v1 = pb2[i2] if pb2 is not None else p2.bounds
            dx = max(0.0, max(ax0 - (u1 + o2x), (u0 + o2x) - ax1))
            dy = max(0.0, max(ay0 - (v1 + o2y), (v0 + o2y) - ay1))
            if dx * dx + dy * dy < cg * cg:
                if tp1 is None:
                    tp1 = translate(p1, o1x, o1y)
                if tp1.distance(translate(p2, o2x, o2y)) < cg - 1:
                    return False
    return True


def _build_poses(
    spec: BoardSpec,
    modules: List[ModuleSpec],
    state: Dict[str, Tuple[MacroTemplate, Tuple[int, int]]],
) -> Dict[str, Pose]:
    poses = {r: Pose(p.x0_nm, p.y0_nm, p.ang0_deg) for r, p in spec.parts.items()}
    for m in modules:
        tpl, (ox, oy) = state[m.id]
        for r, rp in tpl.rel_poses.items():
            poses[r] = Pose(ox + rp.x_nm, oy + rp.y_nm, rp.ang_deg)
    return poses


def _fast_state_energy(
    spec: BoardSpec,
    modules: List[ModuleSpec],
    state: Dict[str, Tuple[MacroTemplate, Tuple[int, int]]],
    pad_lookup: Dict[Tuple[str, str], PadSpec],
    fixed_pad_xy: Dict[Tuple[str, str], Tuple[int, int]],
    datum_x: List[int],
    datum_y: List[int],
    weights: Dict[str, float],
) -> Tuple[float, Dict[str, float]]:
    """Fast unified Electrical + Architectural Craft energy (sub-millisecond per state!)."""
    # 1. Compute all pad coordinates directly from cached template relative pad centers (O(1) per pad!)
    mov_pad_xy: Dict[Tuple[str, str], Tuple[int, int]] = {}
    poses_fallback: Optional[Dict[str, Pose]] = None
    for m in modules:
        tpl, (ox, oy) = state[m.id]
        if tpl.rel_pad_xy:
            for key, (rx, ry) in tpl.rel_pad_xy.items():
                mov_pad_xy[key] = (ox + rx, oy + ry)
        else:
            if poses_fallback is None:
                poses_fallback = _build_poses(spec, modules, state)
            for r in m.members:
                part = spec.parts[r]
                q = poses_fallback[r]
                for pd in part.pads:
                    mov_pad_xy.setdefault((r, pd.num), part_pad_xy_at(part, pd, q))

    # Tiered wirelength
    e_local = 0.0
    e_bus = 0.0
    e_sig = 0.0
    for net in spec.nets:
        xs = []
        ys = []
        for r, pnum in net.pins:
            key = (r, pnum)
            xy = fixed_pad_xy.get(key)
            if xy is None:
                xy = mov_pad_xy.get(key)
            if xy is not None:
                xs.append(xy[0])
                ys.append(xy[1])
        if len(xs) >= 2:
            hpwl = ((max(xs) - min(xs)) + (max(ys) - min(ys))) / NM
            if net.tier == 1:
                e_local += net.weight * hpwl
            elif net.tier == 2:
                e_bus += net.weight * hpwl
            else:
                e_sig += net.weight * hpwl

    # 2. Architectural Craft:
    # (a) Cross-module datum & edge alignment (Swiss Grid!)
    boxes = []
    coherence_pen = 0.0
    rhythm_pen = 0.0
    wrap_bonus = 0.0
    grid_pen = 0.0
    datum_pen = 0.0
    x_edges = []
    y_edges = []

    for m in modules:
        tpl, (ox, oy) = state[m.id]
        bx0, by0, bx1, by1 = ox, oy, ox + tpl.width_nm, oy + tpl.height_nm
        boxes.append((bx0, by0, bx1, by1))
        cx, cy = (bx0 + bx1) // 2, (by0 + by1) // 2
        x_edges.append((bx0, cx, bx1))
        y_edges.append((by0, cy, by1))

        # Snap to primary board datums (closest of left/center/right within 2 mm)
        if datum_x:
            dx = min(abs(val - d) for val in (bx0, cx, bx1) for d in datum_x) / NM
            datum_pen += min(dx, 2.0)
        if datum_y:
            dy = min(abs(val - d) for val in (by0, cy, by1) for d in datum_y) / NM
            datum_pen += min(dy, 2.0)

        # Clean 0.25 mm grid snap reward
        gx = min(ox % DEFAULT_GRID_NM, DEFAULT_GRID_NM - (ox % DEFAULT_GRID_NM)) / NM
        gy = min(oy % DEFAULT_GRID_NM, DEFAULT_GRID_NM - (oy % DEFAULT_GRID_NM)) / NM
        grid_pen += gx + gy

        # Internal passive orientation coherence, breathable rhythm, and IC slime wrapping!
        coherence_pen += (1.0 - tpl.orientation_coherence) * len(m.members)
        rhythm_pen += (1.0 - tpl.pitch_rhythm_score) * len(m.members)
        if m.anchor_ic is not None and len(m.members) >= 4:
            wrap_bonus += tpl.wrap_score * len(m.members)

    # (b) Pairwise alignment between neighboring modules (shared X or Y edges/centers!)
    align_bonus = 0.0
    avenue_pen = 0.0
    target_avenue_nm = DEFAULT_AVENUE_NM  # 0.65 mm crisp routing avenue between distinct districts!
    n_mod = len(boxes)
    for i in range(n_mod):
        a = boxes[i]
        nearest_d = 10**12
        for j in range(n_mod):
            if i == j:
                continue
            b = boxes[j]
            dx = max(0, max(a[0] - b[2], b[0] - a[2]))
            dy = max(0, max(a[1] - b[3], b[1] - a[3]))
            d = math.hypot(dx, dy)
            if d < nearest_d:
                nearest_d = d
            if i < j:
                # Reward exact alignment of edges or centers between blocks!
                if min(abs(x_edges[i][k] - x_edges[j][k]) for k in (0, 1, 2)) <= DEFAULT_ALIGN_TOL_NM:
                    align_bonus += 1.0
                if min(abs(y_edges[i][k] - y_edges[j][k]) for k in (0, 1, 2)) <= DEFAULT_ALIGN_TOL_NM:
                    align_bonus += 1.0
        # Penalize cramping below 0.65 mm avenue (softly, so tight pockets still fit!)
        if nearest_d < target_avenue_nm:
            avenue_pen += (target_avenue_nm - nearest_d) / NM

    # (c) Symmetry balance gently around symmetry axis/axes if defined
    sym_pen = 0.0
    if (spec.symmetry_x_nm is not None or spec.symmetry_y_nm is not None) and boxes:
        total_area = sum((b[2] - b[0]) * (b[3] - b[1]) for b in boxes)
        if total_area > 0:
            if spec.symmetry_x_nm is not None:
                mean_x = sum(((b[0] + b[2]) / 2.0) * (b[2] - b[0]) * (b[3] - b[1]) for b in boxes) / total_area
                sym_pen += abs(mean_x - spec.symmetry_x_nm) / NM
            if spec.symmetry_y_nm is not None:
                mean_y = sum(((b[1] + b[3]) / 2.0) * (b[2] - b[0]) * (b[3] - b[1]) for b in boxes) / total_area
                sym_pen += abs(mean_y - spec.symmetry_y_nm) / NM

    total = (
        weights["local"] * e_local
        + weights["bus"] * e_bus
        + weights["sig"] * e_sig
        + weights["datum"] * datum_pen
        + weights["grid"] * grid_pen
        + weights["coherence"] * coherence_pen
        + weights["rhythm"] * rhythm_pen
        + weights["avenue"] * avenue_pen
        + weights["sym"] * sym_pen
        - weights["align"] * align_bonus
        - weights.get("wrap", 0.0) * wrap_bonus
    )
    return total, {
        "e_local": e_local,
        "e_bus": e_bus,
        "e_sig": e_sig,
        "datum_pen": datum_pen,
        "avenue_pen": avenue_pen,
        "align_bonus": align_bonus,
    }


def _compute_laplacian_masterplan(spec: BoardSpec, modules: List[ModuleSpec]) -> Dict[str, Tuple[float, float]]:
    """Solve the exact weighted graph Laplacian L*X = b with fixed anchors as Dirichlet boundary conditions!

    In < 0.5 ms, discovers the globally untangled topological position of every functional module
    (e.g., placing U1 -> DAC -> AC_coupling -> Amp -> J3 in exact sequential signal-flow order!).
    """
    n = len(modules)
    if n == 0:
        return {}
    m_idx = {m.id: i for i, m in enumerate(modules)}
    mod_of = {r: m.id for m in modules for r in m.members}
    pad_xy = {(r, pd.num): (float(pd.x0_nm), float(pd.y0_nm)) for r, p in spec.parts.items() for pd in p.pads}

    L = np.zeros((n, n), dtype=np.float64)
    bx = np.zeros(n, dtype=np.float64)
    by = np.zeros(n, dtype=np.float64)

    # Tiny regularization toward native centroid so disconnected/floating modules stay sensible
    for i, m in enumerate(modules):
        sc = sh.union_all([spec.parts[r].court0 for r in m.members]).centroid
        reg = 0.08
        L[i, i] += reg
        bx[i] += reg * sc.x
        by[i] += reg * sc.y

    for net in spec.nets:
        if len(net.pins) < 2 or len(net.pins) > 20:
            continue
        # Clique weight normalized by net degree
        k_deg = len(net.pins)
        ew = net.weight / max(1.0, (k_deg - 1))
        # Collect unique module & fixed-pin endpoints on this net
        m_nodes = []
        f_pts = []
        for r, pnum in net.pins:
            if r not in spec.parts:
                continue
            if spec.parts[r].fixed:
                xy = pad_xy.get((r, pnum))
                if xy is not None:
                    f_pts.append(xy)
            elif r in mod_of:
                m_nodes.append(m_idx[mod_of[r]])
        m_uniq = list(dict.fromkeys(m_nodes))
        # Fixed-to-module springs (stronger anchor pull)
        for mi in m_uniq:
            for fx, fy in f_pts:
                w_f = ew * 2.2
                L[mi, mi] += w_f
                bx[mi] += w_f * fx
                by[mi] += w_f * fy
        # Module-to-module springs
        for a_i in range(len(m_uniq)):
            for b_i in range(a_i + 1, len(m_uniq)):
                u, v = m_uniq[a_i], m_uniq[b_i]
                L[u, u] += ew
                L[v, v] += ew
                L[u, v] -= ew
                L[v, u] -= ew

    sol_x = np.linalg.solve(L, bx)
    sol_y = np.linalg.solve(L, by)
    return {modules[i].id: (float(sol_x[i]), float(sol_y[i])) for i in range(n)}


def _anchor_tether_strength(spec: BoardSpec, mod: ModuleSpec) -> float:
    """How strongly a module is directly pulled to fixed mechanical/port anchors."""
    mset = set(mod.members)
    pull = 0.0
    for net in spec.nets:
        if len(net.pins) > 20:
            continue
        has_mod = any(r in mset for r, _ in net.pins)
        has_fix = any(r in spec.parts and spec.parts[r].fixed for r, _ in net.pins)
        if has_mod and has_fix:
            pull += net.weight
    return pull


def _find_initial_feasible_state_dual_sat(
    spec: BoardSpec,
    env: FastStaticEnv,
    modules: List[ModuleSpec],
    templates_by_mod: Dict[str, List[MacroTemplate]],
    targets: Dict[str, Tuple[float, float]],
    rng: random.Random,
    sweep: Tuple[float, float, float] = (1.0, 1.0, 0.35),
    anchor_first: bool = True,
) -> Optional[Dict[str, Tuple[MacroTemplate, Tuple[int, int]]]]:
    """Pack ALL modules on the exact 0.25 mm grid via Anchor-First + Dual-SAT + 1-peer eviction (<0.5s!)."""
    sx, sy, w_targ = sweep
    tethers = {m.id: _anchor_tether_strength(spec, m) for m in modules}
    min_areas = {m.id: min((t.width_nm * t.height_nm / 1e12 for t in templates_by_mod[m.id]), default=10.0) for m in modules}

    for attempt in range(8):
        placed: Dict[str, Tuple[MacroTemplate, Tuple[int, int]]] = {}
        if anchor_first and attempt % 2 == 0:
            # Place tightly anchor-tethered compact blocks first (so mic/radio/USB/RGB sit right at their ports!),
            # followed by largest ICs, then remaining blocks!
            order = sorted(
                [m.id for m in modules],
                key=lambda mid: (
                    0 if (tethers[mid] >= 25.0 and min_areas[mid] <= 36.0) else 1,
                    -min_areas[mid] * rng.uniform(0.90, 1.10),
                ),
            )
        else:
            order = sorted(
                [m.id for m in modules],
                key=lambda mid: -min_areas[mid] * rng.uniform(0.88, 1.12),
            )
        queue = list(order)
        evictions = 0
        max_evictions = 32
        while queue and evictions <= max_evictions:
            mid = queue.pop(0)
            if mid in placed:
                continue
            placed_boxes = _placed_sub_boxes(placed.values())
            tx, ty = targets[mid]
            tpls = sorted(
                templates_by_mod[mid],
                key=lambda t: (
                    0 if t.style not in ("native", "native_pol") else 1,
                    0.45 * t.internal_wire_mm + 0.25 * (sum((b[2]-b[0])*(b[3]-b[1]) for b in (t.sub_boxes_nm or ((0,0,t.width_nm,t.height_nm),))) / 1e12) - 4.0 * t.wrap_score,
                ),
            )
            best_choice = None
            best_key = math.inf
            placed_integral = env.build_dynamic_integral(placed_boxes, spec.gap_nm)
            for tpl in tpls[:14]:
                free_xy = env.find_all_free_origins_from_integral(tpl, placed_integral)
                if len(free_xy) == 0:
                    continue
                cx = free_xy[:, 0] + tpl.width_nm * 0.5
                cy = free_xy[:, 1] + tpl.height_nm * 0.5
                dist_mm = np.hypot(cx - tx, cy - ty) / NM
                sweep_mm = (sx * cx + sy * cy) / NM
                # Prefer tight internal-wire templates (keeps QFN charge pump & LDO loops short!)
                scores = w_targ * dist_mm + (1.0 - w_targ) * sweep_mm + 0.22 * (tpl.width_nm * tpl.height_nm / 1e12) + 0.35 * tpl.internal_wire_mm
                if tpl.style in ("native", "native_pol"):
                    scores = scores + 20.0
                top_idx = np.argsort(scores)[:60]
                for idx in top_idx:
                    ox, oy = int(free_xy[idx, 0]), int(free_xy[idx, 1])
                    sc_val = float(scores[idx])
                    if sc_val >= best_key:
                        break
                    if not all(_templates_pair_legal(spec, tpl, (ox, oy), ot, oo, enforce_exclusive_box=True) for ot, oo in placed.values()):
                        continue
                    if env.template_origin_legal(tpl, ox, oy):
                        best_key = sc_val
                        best_choice = (tpl, (ox, oy))
                        break
            if best_choice is not None:
                placed[mid] = best_choice
                continue
            if not placed:
                break
            peers_by_dist = sorted(
                placed.keys(),
                key=lambda om: math.hypot(placed[om][1][0] + placed[om][0].width_nm * 0.5 - tx,
                                          placed[om][1][1] + placed[om][0].height_nm * 0.5 - ty),
            )
            evicted = False
            for victim in peers_by_dist[:6]:
                sub_boxes = _placed_sub_boxes(v for om, v in placed.items() if om != victim)
                sub_integral = env.build_dynamic_integral(sub_boxes, spec.gap_nm)
                for tpl in tpls[:8]:
                    free_xy = env.find_all_free_origins_from_integral(tpl, sub_integral)
                    if len(free_xy) == 0:
                        continue
                    cx = free_xy[:, 0] + tpl.width_nm * 0.5
                    cy = free_xy[:, 1] + tpl.height_nm * 0.5
                    top_idx = np.argsort(np.hypot(cx - tx, cy - ty))[:24]
                    for idx in top_idx:
                        ox, oy = int(free_xy[idx, 0]), int(free_xy[idx, 1])
                        if all(_templates_pair_legal(spec, tpl, (ox, oy), ot, oo) for om, (ot, oo) in placed.items() if om != victim) and env.template_origin_legal(tpl, ox, oy):
                            del placed[victim]
                            placed[mid] = (tpl, (ox, oy))
                            queue.append(victim)
                            evictions += 1
                            evicted = True
                            break
                    if evicted:
                        break
                if evicted:
                    break
            if not evicted:
                break
        if len(placed) == len(modules):
            return placed
    return None


def _prune_module_templates(
    spec: BoardSpec,
    modules: List[ModuleSpec],
    ext_targets: Dict[str, Dict[str, Tuple[float, float]]],
) -> Dict[str, List[MacroTemplate]]:
    """Synthesize and prune compact, slime-wrapped, and low-wire templates per module."""

    def aspect(t: MacroTemplate) -> float:
        return max(t.width_nm, t.height_nm) / max(1, min(t.width_nm, t.height_nm))

    def eff_area(t: MacroTemplate) -> int:
        sbs = t.sub_boxes_nm or ((0, 0, t.width_nm, t.height_nm),)
        return sum((b[2] - b[0]) * (b[3] - b[1]) for b in sbs)

    templates_by_mod: Dict[str, List[MacroTemplate]] = {}
    for m in modules:
        tpls = synthesize_macro_templates(spec, m, ext_targets=ext_targets.get(m.id, {}))
        # Ensure slime wraps, compact blocks, and lowest internal-wire templates are ALL represented!
        by_slime = sorted(
            tpls,
            key=lambda t: (0 if t.style.startswith("slime_") else 1, -t.wrap_score, t.internal_wire_mm, eff_area(t)),
        )
        by_compact = sorted(
            tpls,
            key=lambda t: (
                0 if t.style not in ("native", "native_pol") else 1,
                eff_area(t) * (1.0 + 0.25 * max(0.0, aspect(t) - 2.2)),
                t.internal_wire_mm,
            ),
        )
        by_wire = sorted(
            tpls,
            key=lambda t: (
                0 if t.style not in ("native", "native_pol") else 1,
                t.internal_wire_mm - 4.0 * t.wrap_score - 3.0 * t.orientation_coherence,
                eff_area(t),
            ),
        )
        kept: List[MacroTemplate] = []
        seen_ids = set()
        for pool in (by_slime[:10], by_wire[:7], by_compact[:6], tpls):
            for t in pool:
                if t.template_id not in seen_ids:
                    seen_ids.add(t.template_id)
                    kept.append(t)
                if len(kept) >= 22:
                    break
            if len(kept) >= 22:
                break
        templates_by_mod[m.id] = kept
    return templates_by_mod


def _eval_full_state(
    spec: BoardSpec,
    modules: List[ModuleSpec],
    state: Dict[str, Tuple[MacroTemplate, Tuple[int, int]]],
    pad_lookup: Dict[Tuple[str, str], PadSpec],
    fixed_pad_xy: Dict[Tuple[str, str], Tuple[int, int]],
    w: Dict[str, float],
    router: Optional[DetourRouter],
    branches: List[BranchSpec],
) -> Tuple[float, float, int, float]:
    """Evaluate exact energy including ratsnest crossings and branch detours."""
    fe, _ = _fast_state_energy(spec, modules, state, pad_lookup, fixed_pad_xy, spec.datum_x_nm, spec.datum_y_nm, w)
    ps = _build_poses(spec, modules, state)
    cr = count_ratsnest_crossings(spec, ps, pad_lookup=pad_lookup)
    det = 0.0
    if router is not None:
        dr = router.evaluate_branches(ps, branches)
        det = sum(
            (w["detour"] * b.weight * dr[b.id].length_mm) if dr[b.id].found else (w["detour_miss"] * b.weight)
            for b in branches
        )
    return fe + w["cross"] * cr + det, fe + w["cross"] * cr, cr, det


def _propose_single_module_move(
    spec: BoardSpec,
    env: FastStaticEnv,
    modules: List[ModuleSpec],
    mod_by_id: Dict[str, ModuleSpec],
    mod_ids: List[str],
    templates_by_mod: Dict[str, List[MacroTemplate]],
    targets: Dict[str, Tuple[float, float]],
    pad_lookup: Dict[Tuple[str, str], PadSpec],
    cur_state: Dict[str, Tuple[MacroTemplate, Tuple[int, int]]],
    rng: random.Random,
    *,
    mod_ext_pins: Optional[Dict[str, List[Tuple[str, str]]]] = None,
    fixed_pad_xy: Optional[Dict[Tuple[str, str], Tuple[int, int]]] = None,
    ref_to_mod: Optional[Dict[str, str]] = None,
) -> Optional[Dict[str, Tuple[MacroTemplate, Tuple[int, int]]]]:
    """Lift one module and query all exact 0.25 mm free spots on the full face."""
    mid = rng.choice(mod_ids)
    other_sub = _placed_sub_boxes(v for omid, v in cur_state.items() if omid != mid)
    other_boxes = [
        (oo[0], oo[1], oo[0] + ot.width_nm, oo[1] + ot.height_nm)
        for omid, (ot, oo) in cur_state.items()
        if omid != mid
    ]
    cur_tpl, (cox, coy) = cur_state[mid]
    cand_tpls = [cur_tpl]
    if len(templates_by_mod[mid]) > 1:
        cand_tpls.extend(rng.sample(templates_by_mod[mid], min(2, len(templates_by_mod[mid]))))
    tx, ty = targets[mid]
    n_xs: List[float] = []
    n_ys: List[float] = []
    if mod_ext_pins is not None and fixed_pad_xy is not None and ref_to_mod is not None:
        for r, pnum in mod_ext_pins.get(mid, ()):
            xy = fixed_pad_xy.get((r, pnum))
            if xy is not None:
                n_xs.append(xy[0])
                n_ys.append(xy[1])
            else:
                omid = ref_to_mod.get(r)
                if omid is not None and omid in cur_state:
                    otpl, (oox, ooy) = cur_state[omid]
                    rxy = otpl.rel_pad_xy.get((r, pnum))
                    if rxy is not None:
                        n_xs.append(oox + rxy[0])
                        n_ys.append(ooy + rxy[1])
                    else:
                        pd = pad_lookup.get((r, pnum))
                        if pd is not None:
                            rp = otpl.rel_poses[r]
                            px, py = part_pad_xy_at(spec.parts[r], pd, Pose(oox + rp.x_nm, ooy + rp.y_nm, rp.ang_deg))
                            n_xs.append(px)
                            n_ys.append(py)
    else:
        mset = set(mod_by_id[mid].members)
        cur_poses = _build_poses(spec, modules, cur_state)
        for net in spec.nets:
            if any(r in mset for r, _ in net.pins):
                for r, pnum in net.pins:
                    if r not in mset and r in spec.parts:
                        pd = pad_lookup.get((r, pnum))
                        if pd is not None:
                            px, py = part_pad_xy_at(spec.parts[r], pd, cur_poses[r])
                            n_xs.append(px)
                            n_ys.append(py)
    if n_xs:
        tx = sum(n_xs) / len(n_xs)
        ty = sum(n_ys) / len(n_ys)

    other_integral = env.build_dynamic_integral(other_sub, spec.gap_nm)
    for tpl in cand_tpls:
        free_xy = env.find_all_free_origins_from_integral(tpl, other_integral)
        if len(free_xy) == 0:
            continue
        if rng.random() < 0.80:
            cx = free_xy[:, 0] + tpl.width_nm * 0.5
            cy = free_xy[:, 1] + tpl.height_nm * 0.5
            d_mm = np.hypot(cx - tx, cy - ty) / NM
            d_bonus = datum_alignment_bonus(
                cx,
                cy,
                spec.datum_x_nm,
                spec.datum_y_nm,
                tol_nm=125_000,
                weight_x=1.2,
                weight_y=1.2,
                edge_x=free_xy[:, 0],
                edge_weight_x=0.8,
            )
            for ob in other_boxes:
                d_bonus += (np.abs(free_xy[:, 0] - ob[0]) <= DEFAULT_ALIGN_TOL_NM).astype(np.float64) * 0.7
                d_bonus += (np.abs(free_xy[:, 1] - ob[1]) <= DEFAULT_ALIGN_TOL_NM).astype(np.float64) * 0.7
            order_idx = np.argsort(d_mm - d_bonus)[:8]
            pick_i = int(order_idx[rng.randrange(len(order_idx))])
        else:
            pick_i = rng.randrange(len(free_xy))
        ox, oy = int(free_xy[pick_i, 0]), int(free_xy[pick_i, 1])
        if tpl.template_id == cur_tpl.template_id and ox == cox and oy == coy:
            continue
        if not all(
            _templates_pair_legal(spec, tpl, (ox, oy), ot, oo, enforce_exclusive_box=True)
            for omid, (ot, oo) in cur_state.items()
            if omid != mid
        ):
            continue
        if env.template_origin_legal(tpl, ox, oy):
            return {mid: (tpl, (ox, oy))}
    return None


def _propose_pair_swap_move(
    spec: BoardSpec,
    env: FastStaticEnv,
    mod_ids: List[str],
    templates_by_mod: Dict[str, List[MacroTemplate]],
    cur_state: Dict[str, Tuple[MacroTemplate, Tuple[int, int]]],
    rng: random.Random,
) -> Optional[Dict[str, Tuple[MacroTemplate, Tuple[int, int]]]]:
    """2-module LNS ruin-and-recreate allowing template changes so modules cleanly trade bays."""
    m1, m2 = rng.sample(mod_ids, 2)
    other_sub = _placed_sub_boxes(v for omid, v in cur_state.items() if omid not in (m1, m2))
    t1_cur, o1 = cur_state[m1]
    t2_cur, o2 = cur_state[m2]
    c1x, c1y = o1[0] + t1_cur.width_nm * 0.5, o1[1] + t1_cur.height_nm * 0.5
    c2x, c2y = o2[0] + t2_cur.width_nm * 0.5, o2[1] + t2_cur.height_nm * 0.5

    p1 = t1_pick = None
    integral_1 = env.build_dynamic_integral(other_sub, spec.gap_nm)
    for t1 in [t1_cur] + rng.sample(templates_by_mod[m1], min(3, len(templates_by_mod[m1]))):
        f1 = env.find_all_free_origins_from_integral(t1, integral_1)
        if len(f1) == 0:
            continue
        idx1 = np.argsort(np.hypot(f1[:, 0] + t1.width_nm * 0.5 - c2x, f1[:, 1] + t1.height_nm * 0.5 - c2y))[:8]
        for i in idx1:
            ox, oy = int(f1[i, 0]), int(f1[i, 1])
            if all(
                _templates_pair_legal(spec, t1, (ox, oy), ot, oo)
                for omid, (ot, oo) in cur_state.items()
                if omid not in (m1, m2)
            ) and env.template_origin_legal(t1, ox, oy):
                p1, t1_pick = (ox, oy), t1
                break
        if p1 is not None:
            break
    if p1 is None or t1_pick is None:
        return None

    boxes_with_1 = other_sub + _placed_sub_boxes([(t1_pick, p1)])
    integral_2 = env.build_dynamic_integral(boxes_with_1, spec.gap_nm)
    p2 = t2_pick = None
    for t2 in [t2_cur] + rng.sample(templates_by_mod[m2], min(3, len(templates_by_mod[m2]))):
        f2 = env.find_all_free_origins_from_integral(t2, integral_2)
        if len(f2) == 0:
            continue
        idx2 = np.argsort(np.hypot(f2[:, 0] + t2.width_nm * 0.5 - c1x, f2[:, 1] + t2.height_nm * 0.5 - c1y))[:8]
        for i in idx2:
            ox, oy = int(f2[i, 0]), int(f2[i, 1])
            if (
                _templates_pair_legal(spec, t2, (ox, oy), t1_pick, p1)
                and all(
                    _templates_pair_legal(spec, t2, (ox, oy), ot, oo)
                    for omid, (ot, oo) in cur_state.items()
                    if omid not in (m1, m2)
                )
                and env.template_origin_legal(t2, ox, oy)
            ):
                p2, t2_pick = (ox, oy), t2
                break
        if p2 is not None:
            break
    if p2 is None or t2_pick is None:
        return None
    return {m1: (t1_pick, p1), m2: (t2_pick, p2)}


def _run_sa_restart(
    spec: BoardSpec,
    env: FastStaticEnv,
    modules: List[ModuleSpec],
    mod_by_id: Dict[str, ModuleSpec],
    mod_ids: List[str],
    templates_by_mod: Dict[str, List[MacroTemplate]],
    targets: Dict[str, Tuple[float, float]],
    pad_lookup: Dict[Tuple[str, str], PadSpec],
    fixed_pad_xy: Dict[Tuple[str, str], Tuple[int, int]],
    w: Dict[str, float],
    router: Optional[DetourRouter],
    branches: List[BranchSpec],
    init_state: Dict[str, Tuple[MacroTemplate, Tuple[int, int]]],
    iters_per: int,
    rng: random.Random,
    eval_offset: int,
    *,
    mod_ext_pins: Optional[Dict[str, List[Tuple[str, str]]]] = None,
    ref_to_mod: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, Tuple[MacroTemplate, Tuple[int, int]]], float, int, int]:
    """Run one Dual-SAT LNS + simulated annealing restart without stale detour acceptance."""
    cur_state = dict(init_state)
    cur_score, cur_fast, _, _ = _eval_full_state(spec, modules, cur_state, pad_lookup, fixed_pad_xy, w, router, branches)
    best_state = dict(cur_state)
    best_score = cur_score
    best_fast = cur_fast
    restart_evals = 0
    restart_accepts = 0

    t_start = max(25.0, 0.008 * abs(cur_score))
    t_end = max(0.2, 0.00005 * abs(cur_score))

    for step in range(iters_per):
        frac = step / max(1, iters_per - 1)
        temp = 0.0 if frac > 0.78 else t_start * ((t_end / t_start) ** (frac / 0.78))
        if rng.random() < 0.78 or len(mod_ids) < 2:
            chosen = _propose_single_module_move(
                spec,
                env,
                modules,
                mod_by_id,
                mod_ids,
                templates_by_mod,
                targets,
                pad_lookup,
                cur_state,
                rng,
                mod_ext_pins=mod_ext_pins,
                fixed_pad_xy=fixed_pad_xy,
                ref_to_mod=ref_to_mod,
            )
        else:
            chosen = _propose_pair_swap_move(spec, env, mod_ids, templates_by_mod, cur_state, rng)
        if chosen is None:
            continue

        restart_evals += 1
        global_evals = eval_offset + restart_evals
        trial_state = dict(cur_state)
        trial_state.update(chosen)
        fe, _ = _fast_state_energy(spec, modules, trial_state, pad_lookup, fixed_pad_xy, spec.datum_x_nm, spec.datum_y_nm, w)
        tp = _build_poses(spec, modules, trial_state)
        tc = count_ratsnest_crossings(spec, tp, pad_lookup=pad_lookup)
        prelim = fe + w["cross"] * tc
        if router is not None:
            # Never accept a move using a stale cur_det from the previous state.
            if prelim >= best_fast + 8.0 and global_evals % 60 != 0:
                fast_delta = prelim - cur_fast
                if fast_delta > (temp * 12.0 if temp > 1e-6 else 0.0):
                    continue
            dr = router.evaluate_branches(tp, branches)
            td = sum(
                (w["detour"] * b.weight * dr[b.id].length_mm) if dr[b.id].found else (w["detour_miss"] * b.weight)
                for b in branches
            )
        else:
            td = 0.0
        trial_score = prelim + td
        delta = trial_score - cur_score
        if delta <= 0.0 or (temp > 1e-6 and rng.random() < math.exp(-delta / temp)):
            cur_state = trial_state
            cur_score = trial_score
            cur_fast = prelim
            restart_accepts += 1
            if prelim < best_fast:
                best_fast = prelim
            if trial_score < best_score:
                best_score = trial_score
                best_state = dict(trial_state)
    return best_state, best_score, restart_evals, restart_accepts


def _local_coordinate_polish(
    spec: BoardSpec,
    env: FastStaticEnv,
    modules: List[ModuleSpec],
    mod_ids: List[str],
    pad_lookup: Dict[Tuple[str, str], PadSpec],
    fixed_pad_xy: Dict[Tuple[str, str], Tuple[int, int]],
    w: Dict[str, float],
    router: Optional[DetourRouter],
    branches: List[BranchSpec],
    state: Dict[str, Tuple[MacroTemplate, Tuple[int, int]]],
) -> Tuple[Dict[str, Tuple[MacroTemplate, Tuple[int, int]]], float]:
    """Deterministic coordinate and flush-alignment polish around the restart best state."""
    best_state = dict(state)
    best_score, best_prelim, _, _ = _eval_full_state(
        spec, modules, best_state, pad_lookup, fixed_pad_xy, w, router, branches
    )
    for _ in range(2):
        for mid in mod_ids:
            other_boxes = [
                (oo[0], oo[1], oo[0] + ot.width_nm, oo[1] + ot.height_nm)
                for omid, (ot, oo) in best_state.items()
                if omid != mid
            ]
            cur_tpl, (ox, oy) = best_state[mid]
            cands = set()
            for dx in (-500_000, -250_000, 0, 250_000, 500_000):
                for dy in (-500_000, -250_000, 0, 250_000, 500_000):
                    cands.add((ox + dx, oy + dy))
            for ob in other_boxes:
                cands.add((ob[0], oy))
                cands.add((ox, ob[1]))
                cands.add((ob[2] - cur_tpl.width_nm, oy))
                cands.add((ox, ob[3] - cur_tpl.height_nm))
            best_loc = None
            for nx, ny in sorted(cands):
                if (nx, ny) == (ox, oy):
                    continue
                if not all(
                    _templates_pair_legal(spec, cur_tpl, (nx, ny), ot, oo)
                    for omid, (ot, oo) in best_state.items()
                    if omid != mid
                ):
                    continue
                if not env.template_origin_legal(cur_tpl, nx, ny):
                    continue
                ts = dict(best_state)
                ts[mid] = (cur_tpl, (nx, ny))
                fe, _ = _fast_state_energy(spec, modules, ts, pad_lookup, fixed_pad_xy, spec.datum_x_nm, spec.datum_y_nm, w)
                tp = _build_poses(spec, modules, ts)
                tc = count_ratsnest_crossings(spec, tp, pad_lookup=pad_lookup)
                pr = fe + w["cross"] * tc
                if pr < best_prelim - 1e-4 and (best_loc is None or pr < best_loc[0]):
                    best_loc = (pr, ts, tp)
            if best_loc is not None:
                pr, ts, tp = best_loc
                td = 0.0
                if router is not None:
                    dr = router.evaluate_branches(tp, branches)
                    td = sum(
                        (w["detour"] * b.weight * dr[b.id].length_mm) if dr[b.id].found else (w["detour_miss"] * b.weight)
                        for b in branches
                    )
                if pr + td < best_score - 1e-6:
                    best_score = pr + td
                    best_prelim = pr
                    best_state = ts
    return best_state, best_score


def _polish_two_pin_polarity(
    spec: BoardSpec,
    poses: Dict[str, Pose],
    pad_lookup: Dict[Tuple[str, str], PadSpec],
) -> Dict[str, Pose]:
    """Zero-footprint-change 180-deg polarity polish on every movable 2-pin passive."""
    final_poses = dict(poses)
    cur_cross = count_ratsnest_crossings(spec, final_poses, pad_lookup=pad_lookup)
    for r, part in sorted(spec.parts.items()):
        cur_p = final_poses[r]
        flip_ang = two_pin_flip_angle(part, cur_p.ang_deg)
        if flip_ang is None:
            continue
        r_nets = [n for n in spec.nets if any(ref == r for ref, _ in n.pins)]
        if not r_nets:
            continue
        q_flip = Pose(cur_p.x_nm, cur_p.y_nm, flip_ang)
        cur_score = local_net_score(spec, r_nets, final_poses, pad_lookup)
        flip_score = local_net_score(spec, r_nets, final_poses, pad_lookup, override_ref=r, override_pose=q_flip)
        if flip_score < cur_score - 0.05:
            cand_poses = dict(final_poses)
            cand_poses[r] = q_flip
            if not verify_hard_geometry(spec, cand_poses):
                cand_cross = count_ratsnest_crossings(spec, cand_poses, pad_lookup=pad_lookup)
                if cand_cross <= cur_cross:
                    final_poses = cand_poses
                    cur_cross = cand_cross
    return final_poses


def solve_architectural(
    spec: BoardSpec,
    modules: List[ModuleSpec],
    branches: Optional[List[BranchSpec]] = None,
    seed: int = 42,
    budget_iters: int = 1200,
    detour_grid_mm: float = DEFAULT_DETOUR_GRID_MM,
    weights: Optional[Dict[str, float]] = None,
    restarts: int = 4,
) -> ArchitectResult:
    """Full-face Dual-SAT Architectural Floorplanner + LNS + Detour Verification."""
    rng = random.Random(seed)
    branches = branches or []
    w = {
        "local": 1.0,
        "bus": 1.1,
        "sig": 0.45,
        "cross": 32.0,
        "detour": 6.0,
        "detour_miss": 140.0,
        "datum": 25.0,
        "grid": 12.0,
        "coherence": 85.0,
        "rhythm": 40.0,
        "avenue": 70.0,
        "align": 45.0,
        "sym": 12.0,
        "wrap": 28.0,
    }
    if weights:
        w.update(weights)

    t_start_all = time.perf_counter()
    env = FastStaticEnv(spec)
    ext_targets = _compute_external_targets(spec, modules)
    router = DetourRouter(spec, grid_mm=detour_grid_mm) if branches else None

    pad_lookup = {(r, pd.num): pd for r, p in spec.parts.items() for pd in p.pads}
    fixed_pad_xy = {
        (r, pd.num): (pd.x0_nm, pd.y0_nm)
        for r, p in spec.parts.items()
        if p.fixed
        for pd in p.pads
    }

    targets = _compute_laplacian_masterplan(spec, modules)
    templates_by_mod = _prune_module_templates(spec, modules, ext_targets)
    logger.info("synthesized templates for %d mods in %.2fs", len(modules), time.perf_counter() - t_start_all)

    sweeps = [
        (1.0, 1.0, 0.68),   # NW-docked Laplacian masterplan
        (-1.0, 1.0, 0.72),  # NE-docked Laplacian masterplan
        (1.0, -1.0, 0.78),  # SW-docked Laplacian masterplan
        (-1.0, -1.0, 0.75), # SE-docked Laplacian masterplan
        (0.0, 1.0, 0.78),   # North-gallery masterplan
    ]
    native_targets = {}
    for m in modules:
        sc = sh.union_all([spec.parts[r].court0 for r in m.members]).centroid
        native_targets[m.id] = (sc.x, sc.y)

    restarts = max(1, restarts)
    global_best_state = None
    global_best_score = math.inf
    total_evals = 0
    total_accepts = 0
    mod_ids = [m.id for m in modules]
    mod_by_id = {m.id: m for m in modules}
    ref_to_mod = {r: m.id for m in modules for r in m.members}
    mod_ext_pins: Dict[str, List[Tuple[str, str]]] = {}
    for m in modules:
        mset = set(m.members)
        ext_p: List[Tuple[str, str]] = []
        for net in spec.nets:
            if any(r in mset for r, _ in net.pins):
                for r, pnum in net.pins:
                    if r not in mset and r in spec.parts:
                        ext_p.append((r, pnum))
        mod_ext_pins[m.id] = ext_p
    iters_per = max(140, budget_iters // restarts)

    for restart in range(restarts):
        _tr = time.perf_counter()
        sw = sweeps[restart % len(sweeps)]
        t_use = native_targets if restart == 0 else targets
        init_state = _find_initial_feasible_state_dual_sat(spec, env, modules, templates_by_mod, t_use, rng, sweep=sw)
        if init_state is None and restart == 0:
            init_state = _find_initial_feasible_state_dual_sat(
                spec, env, modules, templates_by_mod, native_targets, rng, sweep=(1.0, 1.0, 0.65)
            )
        logger.info("restart %d: init=%s (%.2fs)", restart, "OK" if init_state else "NONE", time.perf_counter() - _tr)
        if init_state is None:
            continue

        best_state, _, restart_evals, restart_accepts = _run_sa_restart(
            spec,
            env,
            modules,
            mod_by_id,
            mod_ids,
            templates_by_mod,
            targets,
            pad_lookup,
            fixed_pad_xy,
            w,
            router,
            branches,
            init_state,
            iters_per,
            rng,
            total_evals,
            mod_ext_pins=mod_ext_pins,
            ref_to_mod=ref_to_mod,
        )
        total_evals += restart_evals
        total_accepts += restart_accepts

        best_state, _ = _local_coordinate_polish(
            spec, env, modules, mod_ids, pad_lookup, fixed_pad_xy, w, router, branches, best_state
        )
        exact_total, _, final_cross, _ = _eval_full_state(
            spec, modules, best_state, pad_lookup, fixed_pad_xy, w, router, branches
        )
        logger.info(
            "restart %d: LNS+polish done (%.2fs) score=%.1f cross=%d evals=%d",
            restart,
            time.perf_counter() - _tr,
            exact_total,
            final_cross,
            restart_evals,
        )
        if exact_total < global_best_score:
            global_best_score = exact_total
            global_best_state = dict(best_state)

    if global_best_state is None:
        raise RuntimeError("Failed to find any legal architectural placement")

    final_poses = _polish_two_pin_polarity(spec, _build_poses(spec, modules, global_best_state), pad_lookup)
    hard_issues = verify_hard_geometry(spec, final_poses)
    if hard_issues:
        raise RuntimeError(f"Internal bug: final pose failed hard geometry: {hard_issues[:5]}")

    mod_map = {r: m.id for m in modules for r in m.members}
    metrics = architectural_metrics(spec, final_poses, module_map=mod_map)
    det_results = router.evaluate_branches(final_poses, branches) if router is not None else {}
    boxes_mm = {
        m.id: (
            global_best_state[m.id][1][0] / NM,
            global_best_state[m.id][1][1] / NM,
            (global_best_state[m.id][1][0] + global_best_state[m.id][0].width_nm) / NM,
            (global_best_state[m.id][1][1] + global_best_state[m.id][0].height_nm) / NM,
        )
        for m in modules
    }
    return ArchitectResult(
        poses=final_poses,
        selected_templates={m.id: global_best_state[m.id][0].template_id for m in modules},
        module_boxes_mm=boxes_mm,
        metrics=metrics,
        detour_results=det_results,
        score=global_best_score,
        accepted_moves=total_accepts,
        evaluated_states=total_evals,
    )
