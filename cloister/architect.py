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

from collections import defaultdict
from dataclasses import dataclass
import math
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import shapely as sh
from shapely.affinity import translate

from cloister.detour import BranchSpec, DetourResult, DetourRouter
from cloister.model import (
    NM,
    BoardSpec,
    Pose,
    architectural_metrics,
    count_ratsnest_crossings,
    norm_angle,
    part_pad_xy_at,
    verify_hard_geometry,
)
from cloister.synth import MacroTemplate, ModuleSpec, synthesize_macro_templates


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
    mod_of = {r: m.id for m in modules for r in m.members}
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


class _FastStaticEnv:
    """Precomputed Shapely STRtrees + fixed-pad / obstacle masks for fast exact legality."""

    def __init__(self, spec: BoardSpec):
        self.spec = spec
        self.allowed = spec.allowed_poly
        sh.prepare(self.allowed)

        # Static obstacle boxes inflated by their gap
        self.static_obs: List[Tuple[sh.Geometry, int]] = []
        for ob in spec.obstacles:
            self.static_obs.append((ob.poly, ob.gap_nm))
        for r, p in spec.parts.items():
            if p.fixed:
                self.static_obs.append((p.court0, spec.gap_nm))
        self.obs_geoms = [g for g, _ in self.static_obs]
        self.obs_gaps = [gap for _, gap in self.static_obs]
        self.obs_tree = sh.STRtree(self.obs_geoms) if self.obs_geoms else None
        self.max_obs_gap = max(self.obs_gaps, default=0)

        # Fixed pads for copper clearance checks
        self.fixed_pads: List[Tuple[str, sh.Geometry]] = []
        for r, p in spec.parts.items():
            if p.fixed:
                for pd in p.pads:
                    if not pd.poly0.is_empty:
                        self.fixed_pads.append((pd.net, pd.poly0))
        self.fpad_geoms = [g for _, g in self.fixed_pads]
        self.fpad_tree = sh.STRtree(self.fpad_geoms) if self.fpad_geoms else None

        # Preserved ink polys
        self.ink_geoms = [g for _, g in spec.ink_polys]
        self.ink_tree = sh.STRtree(self.ink_geoms) if self.ink_geoms else None

        # Moving rule lookup by owner ref
        self.rules_by_ref: Dict[str, List] = defaultdict(list)
        for mr in spec.moving_rules:
            for owner in mr.owners:
                self.rules_by_ref[owner].append(mr)

        # Summed-area table (0.25 mm architectural grid!) for ultra-fast full-face Dual-SAT placement!
        self.sat_step = 250_000  # 0.25 mm Swiss grid!
        xmin, ymin, xmax, ymax = self.allowed.bounds
        self.sat_x0 = math.floor(xmin / self.sat_step) * self.sat_step
        self.sat_y0 = math.floor(ymin / self.sat_step) * self.sat_step
        self.sat_nx = int(math.ceil((xmax - self.sat_x0) / self.sat_step)) + 2
        self.sat_ny = int(math.ceil((ymax - self.sat_y0) / self.sat_step)) + 2
        xs = self.sat_x0 + (np.arange(self.sat_nx, dtype=np.float64) + 0.5) * self.sat_step
        ys = self.sat_y0 + (np.arange(self.sat_ny, dtype=np.float64) + 0.5) * self.sat_step
        gx, gy = np.meshgrid(xs, ys, indexing="xy")
        # Exact slightly-safe static mask on 0.25 mm grid so top corner-hugging pixels pass Shapely on try #1!
        ok_board = sh.contains_xy(self.allowed.buffer(-10_000), gx.ravel(), gy.ravel()).reshape(self.sat_ny, self.sat_nx)
        blocked = ~ok_board
        for og, ogap in self.static_obs:
            infl = og.buffer(ogap + 10_000)
            if not infl.is_empty:
                blocked |= sh.contains_xy(infl, gx.ravel(), gy.ravel()).reshape(self.sat_ny, self.sat_nx)
        self.static_grid = blocked
        self.sat_integral = np.pad(blocked.astype(np.int32), ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)

    def find_all_free_origins_dual_sat(
        self,
        tpl: MacroTemplate,
        placed_boxes: List[Tuple[int, int, int, int]],
        gap_nm: int,
    ) -> np.ndarray:
        """In ~0.3 ms, find ALL 0.25 mm origins (ox, oy) clear of static + placed non-convex sub-boxes!

        Checks EVERY tight sub-box in `tpl.sub_boxes_nm` (e.g. IC core + up to 4 wrapped edge ranks),
        so chamfered empty corners of cloisters stay open and packable around mounts & neighbors!
        """
        step = self.sat_step
        nx, ny = self.sat_nx, self.sat_ny
        dyn = self.static_grid.copy()
        pad = gap_nm + 10_000
        for bx0, by0, bx1, by1 in placed_boxes:
            ix0 = max(0, (bx0 - pad - self.sat_x0) // step)
            iy0 = max(0, (by0 - pad - self.sat_y0) // step)
            ix1 = min(nx, (bx1 + pad - self.sat_x0 + step - 1) // step)
            iy1 = min(ny, (by1 + pad - self.sat_y0 + step - 1) // step)
            if ix0 < ix1 and iy0 < iy1:
                dyn[iy0:iy1, ix0:ix1] = True
        I = np.pad(dyn.astype(np.int32), ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
        w_cells = max(1, (tpl.width_nm + step - 1) // step)
        h_cells = max(1, (tpl.height_nm + step - 1) // step)
        if w_cells >= nx or h_cells >= ny:
            return np.empty((0, 2), dtype=np.int64)
        out_ny = ny + 1 - h_cells
        out_nx = nx + 1 - w_cells
        sub_boxes = tpl.sub_boxes_nm or ((0, 0, tpl.width_nm, tpl.height_nm),)
        if len(sub_boxes) == 1:
            rect_sum = (
                I[h_cells : h_cells + out_ny, w_cells : w_cells + out_nx]
                - I[0 : out_ny, w_cells : w_cells + out_nx]
                - I[h_cells : h_cells + out_ny, 0 : out_nx]
                + I[0 : out_ny, 0 : out_nx]
            )
            ys_idx, xs_idx = np.nonzero(rect_sum == 0)
        else:
            ok = np.ones((out_ny, out_nx), dtype=bool)
            for sx0, sy0, sx1, sy1 in sub_boxes:
                dx0 = max(0, sx0 // step)
                dy0 = max(0, sy0 // step)
                dx1 = min(w_cells, max(dx0 + 1, (sx1 + step - 1) // step))
                dy1 = min(h_cells, max(dy0 + 1, (sy1 + step - 1) // step))
                s = (
                    I[dy1 : dy1 + out_ny, dx1 : dx1 + out_nx]
                    - I[dy0 : dy0 + out_ny, dx1 : dx1 + out_nx]
                    - I[dy1 : dy1 + out_ny, dx0 : dx0 + out_nx]
                    + I[dy0 : dy0 + out_ny, dx0 : dx0 + out_nx]
                )
                ok &= (s == 0)
                if not ok.any():
                    return np.empty((0, 2), dtype=np.int64)
            ys_idx, xs_idx = np.nonzero(ok)
        if len(xs_idx) == 0:
            return np.empty((0, 2), dtype=np.int64)
        ox = self.sat_x0 + xs_idx.astype(np.int64) * step
        oy = self.sat_y0 + ys_idx.astype(np.int64) * step
        return np.column_stack((ox, oy))

    def sat_filter_origins(self, tpl: MacroTemplate, origins: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """Vectorized O(1)-per-courtyard prefilter over thousands of candidate (ox, oy) origins."""
        if not origins:
            return []
        arr = np.asarray(origins, dtype=np.int64)
        ox, oy = arr[:, 0], arr[:, 1]
        step = self.sat_step
        nx, ny = self.sat_nx, self.sat_ny
        I = self.sat_integral
        alive = np.ones(len(origins), dtype=bool)
        for c in tpl.rel_courts.values():
            rx0, ry0, rx1, ry1 = c.bounds
            # Shrink courtyard bbox slightly (+100 um inward) for conservative zero-false-negative check
            ix0 = ((ox + round(rx0) + 100_000) - self.sat_x0) // step
            iy0 = ((oy + round(ry0) + 100_000) - self.sat_y0) // step
            ix1 = ((ox + round(rx1) - 100_000) - self.sat_x0) // step + 1
            iy1 = ((oy + round(ry1) - 100_000) - self.sat_y0) // step + 1
            in_b = (ix0 >= 0) & (iy0 >= 0) & (ix1 <= nx) & (iy1 <= ny) & (ix1 > ix0) & (iy1 > iy0)
            alive &= in_b
            if not alive.any():
                return []
            idx = np.flatnonzero(alive)
            s = I[iy1[idx], ix1[idx]] - I[iy0[idx], ix1[idx]] - I[iy1[idx], ix0[idx]] + I[iy0[idx], ix0[idx]]
            alive[idx[s > 0]] = False
            if not alive.any():
                return []
        return [origins[i] for i in np.flatnonzero(alive)]

    def template_origin_legal(self, tpl: MacroTemplate, ox: int, oy: int) -> bool:
        """Exact static legality of placing template `tpl` with bbox min corner at (ox, oy)."""
        box = sh.box(ox, oy, ox + tpl.width_nm, oy + tpl.height_nm)
        # Fast bounding check against allowed_poly
        if not self.allowed.covers(box):
            # Fall back to checking individual courtyards (for curved board edges like N19 disk!)
            for c in tpl.rel_courts.values():
                if not self.allowed.covers(translate(c, ox, oy)):
                    return False

        # Check static obstacles against individual courtyards
        if self.obs_tree is not None:
            hits = self.obs_tree.query(box, predicate="dwithin", distance=self.max_obs_gap + 1000)
            if len(hits):
                shifted_courts = [translate(c, ox, oy) for c in tpl.rel_courts.values()]
                for idx in hits:
                    og = self.obs_geoms[idx]
                    ogap = self.obs_gaps[idx]
                    for sc in shifted_courts:
                        d = sc.distance(og)
                        if d < ogap - 1 or (ogap == 0 and sh.relate_pattern(sc, og, "T********")):
                            return False

        # Check fixed copper pads
        if self.fpad_tree is not None:
            phits = self.fpad_tree.query(box, predicate="dwithin", distance=self.spec.copper_gap_nm + 1000)
            if len(phits):
                for r, net, pg in tpl.rel_pads:
                    spg = translate(pg, ox, oy)
                    for idx in phits:
                        fnet = self.fixed_pads[idx][0]
                        if net and fnet == net:
                            continue
                        if spg.distance(self.fpad_geoms[idx]) < self.spec.copper_gap_nm - 1:
                            return False

        # Check preserved permanent ink against moved pads and fab
        if self.ink_tree is not None:
            ihits = self.ink_tree.query(box, predicate="dwithin", distance=self.spec.ink_pad_gap_nm + 1000)
            if len(ihits):
                for r, _, pg in tpl.rel_pads:
                    spg = translate(pg, ox, oy)
                    for idx in ihits:
                        if spg.distance(self.ink_geoms[idx]) < self.spec.ink_pad_gap_nm - 1:
                            return False
                for r, fb in tpl.rel_fabs.items():
                    sfb = translate(fb, ox, oy)
                    for idx in ihits:
                        if sfb.distance(self.ink_geoms[idx]) < self.spec.ink_fab_gap_nm - 1:
                            return False

        # Check any moving rule zones owned by members of this template
        checked_rules = set()
        for r in tpl.rel_poses:
            for mr in self.rules_by_ref.get(r, ()):
                if mr.id in checked_rules:
                    continue
                checked_rules.add(mr.id)
                owner0 = mr.owners[0]
                if owner0 not in tpl.rel_poses:
                    continue
                p0 = self.spec.parts[owner0]
                q0 = tpl.rel_poses[owner0]
                dx = (ox + q0.x_nm) - p0.x0_nm
                dy = (oy + q0.y_nm) - p0.y0_nm
                mpoly = translate(mr.poly0, dx, dy)
                if not self.spec.edge_poly.covers(mpoly):
                    return False
                if self.obs_tree is not None:
                    for idx in self.obs_tree.query(mpoly, predicate="dwithin", distance=mr.gap_nm + 1000):
                        if mpoly.distance(self.obs_geoms[idx]) < mr.gap_nm - 1:
                            return False
        return True


def _sample_legal_sites_for_template(
    env: _FastStaticEnv,
    tpl: MacroTemplate,
    target_xy: Tuple[float, float],
    datum_x: List[int],
    datum_y: List[int],
    grid_nm: int = 500_000,
    max_sites: int = 240,
) -> List[Tuple[int, int]]:
    """Sample full-face legal (ox, oy) origins for a template, prioritized by electrical gravity + datum alignment."""
    xmin, ymin, xmax, ymax = env.allowed.bounds
    xs = list(range(math.ceil(xmin / grid_nm) * grid_nm, math.floor((xmax - tpl.width_nm) / grid_nm) * grid_nm + 1, grid_nm))
    ys = list(range(math.ceil(ymin / grid_nm) * grid_nm, math.floor((ymax - tpl.height_nm) / grid_nm) * grid_nm + 1, grid_nm))

    # Always include exact seed origin and datum-aligned origins!
    cand_set = set()
    cand_set.add(tpl.seed_origin_nm)
    # Fine 0.25 mm grid around target_xy and seed_origin
    tx_c = round((target_xy[0] - tpl.width_nm / 2) / 250_000) * 250_000
    ty_c = round((target_xy[1] - tpl.height_nm / 2) / 250_000) * 250_000
    for dx in range(-4, 5):
        for dy in range(-4, 5):
            cand_set.add((tx_c + dx * 250_000, ty_c + dy * 250_000))
            cand_set.add((tpl.seed_origin_nm[0] + dx * 250_000, tpl.seed_origin_nm[1] + dy * 250_000))

    # Full-face lattice
    for x in xs:
        for y in ys:
            cand_set.add((x, y))

    # Datum-snapped origins (align left edge, center, or right edge to primary board datums)
    for dx in datum_x:
        for ox in (dx, dx - tpl.width_nm // 2, dx - tpl.width_nm):
            for y in ys[::2]:
                cand_set.add((ox, y))
    for dy in datum_y:
        for oy in (dy, dy - tpl.height_nm // 2, dy - tpl.height_nm):
            for x in xs[::2]:
                cand_set.add((x, oy))

    # Stratified spatially diverse sampling across the ENTIRE board face!
    # Bucket SAT-passing origins into 2.0 mm coarse spatial bins so we never pile all sites in one corner!
    tx0, ty0 = target_xy[0] - tpl.width_nm / 2, target_xy[1] - tpl.height_nm / 2
    all_cands = [
        (ox, oy) for (ox, oy) in cand_set
        if not (ox < xmin - 1000 or oy < ymin - 1000 or ox + tpl.width_nm > xmax + 1000 or oy + tpl.height_nm > ymax + 1000)
    ]
    sat_pass = env.sat_filter_origins(tpl, all_cands)
    if tpl.seed_origin_nm in cand_set and tpl.seed_origin_nm not in sat_pass:
        sat_pass.append(tpl.seed_origin_nm)

    # Sort all SAT survivors by distance to natural electrical target
    ordered = sorted(sat_pass, key=lambda p: (p[0] - tx0) ** 2 + (p[1] - ty0) ** 2)

    # Round-robin across 2.5 mm spatial cells so we cover EVERY open bay on the whole face first!
    cell_nm = 2_500_000
    buckets: Dict[Tuple[int, int], List[Tuple[int, int]]] = defaultdict(list)
    for pt in ordered:
        buckets[(pt[0] // cell_nm, pt[1] // cell_nm)].append(pt)
    # Order buckets by their closest point to target
    b_keys = sorted(buckets.keys(), key=lambda k: (buckets[k][0][0] - tx0) ** 2 + (buckets[k][0][1] - ty0) ** 2)

    probe: List[Tuple[int, int]] = []
    # First take 1 representative per spatial cell across the entire board, then 2nd, 3rd...
    max_depth = max((len(v) for v in buckets.values()), default=0)
    for depth in range(min(max_depth, 8)):
        for bk in b_keys:
            if depth < len(buckets[bk]):
                probe.append(buckets[bk][depth])
        if len(probe) >= max_sites * 4:
            break

    legal: List[Tuple[int, int]] = []
    # Keep at most 3 sites per 2.5mm cell so `max_sites` stays spread across the entire board!
    cell_hits: Dict[Tuple[int, int], int] = defaultdict(int)
    for ox, oy in probe:
        ck = (ox // cell_nm, oy // cell_nm)
        if cell_hits[ck] >= 3:
            continue
        if env.template_origin_legal(tpl, ox, oy):
            legal.append((ox, oy))
            cell_hits[ck] += 1
            if len(legal) >= max_sites:
                break
    return legal


def _boxes_overlap_gap(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int], gap: int) -> bool:
    dx = max(0, max(a[0] - b[2], b[0] - a[2]))
    dy = max(0, max(a[1] - b[3], b[1] - a[3]))
    return dx * dx + dy * dy < gap * gap


def _placed_sub_boxes(state_items) -> List[Tuple[int, int, int, int]]:
    """Collect tight non-convex sub-rectangles for all placed modules (keeps cloister corners open!)."""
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
    """Fast exact non-convex pairwise check using tight sub-boxes (frees cloister corners!)."""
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
    for r1, n1, p1 in t1.rel_pads:
        x0, y0, x1, y1 = p1.bounds
        ax0, ay0, ax1, ay1 = x0 + o1[0], y0 + o1[1], x1 + o1[0], y1 + o1[1]
        if ax1 + cg < b2[0] or ax0 - cg > b2[2] or ay1 + cg < b2[1] or ay0 - cg > b2[3]:
            continue
        for r2, n2, p2 in t2.rel_pads:
            if n1 and n1 == n2:
                continue
            u0, v0, u1, v1 = p2.bounds
            dx = max(0.0, max(ax0 - (u1 + o2[0]), (u0 + o2[0]) - ax1))
            dy = max(0.0, max(ay0 - (v1 + o2[1]), (v0 + o2[1]) - ay1))
            if dx * dx + dy * dy < cg * cg:
                if translate(p1, o1[0], o1[1]).distance(translate(p2, o2[0], o2[1])) < cg - 1:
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
    pad_lookup: Dict[Tuple[str, str], object],
    fixed_pad_xy: Dict[Tuple[str, str], Tuple[int, int]],
    datum_x: List[int],
    datum_y: List[int],
    weights: Dict[str, float],
) -> Tuple[float, Dict[str, float]]:
    """Fast unified Electrical + Architectural Craft energy (sub-millisecond per state!)."""
    # 1. Compute all pad coordinates for moved parts
    poses = _build_poses(spec, modules, state)
    # Tiered wirelength
    e_local = 0.0
    e_bus = 0.0
    e_sig = 0.0
    for net in spec.nets:
        xs = []
        ys = []
        for r, pnum in net.pins:
            if r not in spec.parts:
                continue
            if spec.parts[r].fixed:
                xy = fixed_pad_xy.get((r, pnum))
            else:
                pd = pad_lookup.get((r, pnum))
                xy = part_pad_xy_at(spec.parts[r], pd, poses[r]) if pd is not None else None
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
        gx = min(ox % 250_000, 250_000 - (ox % 250_000)) / NM
        gy = min(oy % 250_000, 250_000 - (oy % 250_000)) / NM
        grid_pen += gx + gy

        # Internal passive orientation coherence, breathable rhythm, and IC cloister wrapping!
        coherence_pen += (1.0 - tpl.orientation_coherence) * len(m.members)
        rhythm_pen += (1.0 - tpl.pitch_rhythm_score) * len(m.members)
        if m.anchor_ic is not None and len(m.members) >= 4:
            wrap_bonus += tpl.wrap_score * len(m.members)

    # (b) Pairwise alignment between neighboring modules (shared X or Y edges/centers!)
    align_bonus = 0.0
    avenue_pen = 0.0
    target_avenue_nm = 650_000  # 0.65 mm crisp routing avenue between distinct districts!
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
                if min(abs(x_edges[i][k] - x_edges[j][k]) for k in (0, 1, 2)) <= 100_000:
                    align_bonus += 1.0
                if min(abs(y_edges[i][k] - y_edges[j][k]) for k in (0, 1, 2)) <= 100_000:
                    align_bonus += 1.0
        # Penalize cramping below 0.65 mm avenue (softly, so tight pockets still fit!)
        if nearest_d < target_avenue_nm:
            avenue_pen += (target_avenue_nm - nearest_d) / NM

    # (c) Symmetry balance gently around symmetry axis if defined
    sym_pen = 0.0
    if spec.symmetry_x_nm is not None and boxes:
        total_area = sum((b[2] - b[0]) * (b[3] - b[1]) for b in boxes)
        if total_area > 0:
            mean_x = sum(((b[0] + b[2]) / 2.0) * (b[2] - b[0]) * (b[3] - b[1]) for b in boxes) / total_area
            sym_pen = abs(mean_x - spec.symmetry_x_nm) / NM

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
    env: _FastStaticEnv,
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
            for tpl in tpls[:14]:
                free_xy = env.find_all_free_origins_dual_sat(tpl, placed_boxes, spec.gap_nm)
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
                for tpl in tpls[:8]:
                    free_xy = env.find_all_free_origins_dual_sat(tpl, sub_boxes, spec.gap_nm)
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


def solve_architectural(
    spec: BoardSpec,
    modules: List[ModuleSpec],
    branches: Optional[List[BranchSpec]] = None,
    seed: int = 42,
    budget_iters: int = 1200,
    detour_grid_mm: float = 0.25,
    weights: Optional[Dict[str, float]] = None,
    restarts: int = 4,
) -> ArchitectResult:
    """Full-face Dual-SAT Architectural Floorplanner + LNS + Detour Verification."""
    import time as _time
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

    t_start_all = _time.perf_counter()
    env = _FastStaticEnv(spec)
    ext_targets = _compute_external_targets(spec, modules)
    router = DetourRouter(spec, grid_mm=detour_grid_mm) if branches else None

    pad_lookup = {(r, pd.num): pd for r, p in spec.parts.items() for pd in p.pads}
    fixed_pad_xy = {
        (r, pd.num): (pd.x0_nm, pd.y0_nm)
        for r, p in spec.parts.items() if p.fixed for pd in p.pads
    }

    # 1. Synthesize compact, well-proportioned architectural soldier-rank templates per module
    templates_by_mod: Dict[str, List[MacroTemplate]] = {}
    targets: Dict[str, Tuple[float, float]] = {}

    # Compute exact Quadratic Laplacian Masterplan targets (globally untangled topological flow!)
    targets = _compute_laplacian_masterplan(spec, modules)
    for m in modules:
        tpls = synthesize_macro_templates(spec, m, ext_targets=ext_targets.get(m.id, {}))
        def aspect(t):
            return max(t.width_nm, t.height_nm) / max(1, min(t.width_nm, t.height_nm))
        # Ensure cloister wraps, compact blocks, and lowest internal-wire templates are ALL represented!
        def eff_area(t):
            sbs = t.sub_boxes_nm or ((0, 0, t.width_nm, t.height_nm),)
            return sum((b[2] - b[0]) * (b[3] - b[1]) for b in sbs)
        by_cloister = sorted(tpls, key=lambda t: (0 if t.style.startswith("cloister_") else 1, -t.wrap_score, t.internal_wire_mm, eff_area(t)))
        by_compact = sorted(tpls, key=lambda t: (0 if t.style not in ("native", "native_pol") else 1, eff_area(t) * (1.0 + 0.25 * max(0.0, aspect(t) - 2.2)), t.internal_wire_mm))
        by_wire = sorted(tpls, key=lambda t: (0 if t.style not in ("native", "native_pol") else 1, t.internal_wire_mm - 4.0 * t.wrap_score - 3.0 * t.orientation_coherence, eff_area(t)))
        kept: List[MacroTemplate] = []
        seen_ids = set()
        for pool in (by_cloister[:10], by_wire[:7], by_compact[:6], tpls):
            for t in pool:
                if t.template_id not in seen_ids:
                    seen_ids.add(t.template_id)
                    kept.append(t)
                if len(kept) >= 22:
                    break
            if len(kept) >= 22:
                break
        templates_by_mod[m.id] = kept

    print(f"  [architect] synthesized templates for {len(modules)} mods in {_time.perf_counter()-t_start_all:.2f}s", flush=True)

    # 2. Multi-start Dual-SAT Initial Packing + Large Neighborhood Search (LNS) + SA!
    # Blend restarts: (0) native-topology architectural elevation, (1,2) Laplacian spectral masterplan,
    # (3) NW/SE corner-hugging global masterplans!
    sweeps = [
        (1.0, 1.0, 0.68),   # NW-docked Laplacian masterplan
        (-1.0, 1.0, 0.72),  # NE-docked Laplacian masterplan
        (1.0, -1.0, 0.78),  # SW-docked Laplacian masterplan
        (-1.0, -1.0, 0.75), # SE-docked Laplacian masterplan
        (0.0, 1.0, 0.78),   # North-gallery masterplan
    ]
    global_best_state = None
    global_best_score = math.inf
    total_evals = 0
    total_accepts = 0
    mod_ids = [m.id for m in modules]

    def eval_full(st):
        fe, _ = _fast_state_energy(spec, modules, st, pad_lookup, fixed_pad_xy, spec.datum_x_nm, spec.datum_y_nm, w)
        ps = _build_poses(spec, modules, st)
        cr = count_ratsnest_crossings(spec, ps)
        det = 0.0
        if router is not None:
            dr = router.evaluate_branches(ps, branches)
            det = sum(
                (w["detour"] * b.weight * dr[b.id].length_mm) if dr[b.id].found else (w["detour_miss"] * b.weight)
                for b in branches
            )
        return fe + w["cross"] * cr + det, fe + w["cross"] * cr, cr, det

    # For restart 0, target each module's native centroid closely so we get a clean untangled architectural elevation!
    native_targets = {}
    for m in modules:
        sc = sh.union_all([spec.parts[r].court0 for r in m.members]).centroid
        native_targets[m.id] = (sc.x, sc.y)

    for restart in range(restarts):
        _tr = _time.perf_counter()
        sw = sweeps[restart % len(sweeps)]
        t_use = native_targets if restart == 0 else targets
        init_state = _find_initial_feasible_state_dual_sat(spec, env, modules, templates_by_mod, t_use, rng, sweep=sw)
        if init_state is None and restart == 0:
            # Fallback to balanced corner-hug if pure target-gravity jammed
            init_state = _find_initial_feasible_state_dual_sat(spec, env, modules, templates_by_mod, native_targets, rng, sweep=(1.0, 1.0, 0.65))
        print(f"  [architect] restart {restart}: init={'OK' if init_state else 'NONE'} ({_time.perf_counter()-_tr:.2f}s)", flush=True)
        if init_state is None:
            continue

        cur_state = dict(init_state)
        cur_score, cur_fast, cur_cross, cur_det = eval_full(cur_state)
        best_state = dict(cur_state)
        best_score = cur_score
        best_fast = cur_fast
        iters_per = max(140, budget_iters // restarts)
        # Well-calibrated SA schedule: warm start (~0.8% of energy) -> cool greedy endgame in final 25%!
        t_start = max(25.0, 0.008 * abs(cur_score))
        t_end = max(0.2, 0.00005 * abs(cur_score))

        for step in range(iters_per):
            frac = step / max(1, iters_per - 1)
            temp = 0.0 if frac > 0.78 else t_start * ((t_end / t_start) ** (frac / 0.78))
            roll = rng.random()

            # Dual-SAT LNS move: lift 1 module and query ALL exact 0.25 mm free spots on the whole face!
            if roll < 0.78 or len(mod_ids) < 2:
                mid = rng.choice(mod_ids)
                other_sub = _placed_sub_boxes(v for omid, v in cur_state.items() if omid != mid)
                other_boxes = [(oo[0], oo[1], oo[0] + ot.width_nm, oo[1] + ot.height_nm) for omid, (ot, oo) in cur_state.items() if omid != mid]
                # Try 2-3 templates (current template + 1-2 random architectural alternatives!)
                cur_tpl, (cox, coy) = cur_state[mid]
                cand_tpls = [cur_tpl]
                if len(templates_by_mod[mid]) > 1:
                    cand_tpls.extend(rng.sample(templates_by_mod[mid], min(2, len(templates_by_mod[mid]))))
                tx, ty = targets[mid]
                # Compute dynamic current-neighbor electrical centroid for `mid`!
                m_obj = next(m for m in modules if m.id == mid)
                mset = set(m_obj.members)
                cur_poses = _build_poses(spec, modules, cur_state)
                n_xs, n_ys = [], []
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
                    tx = float(np.mean(n_xs))
                    ty = float(np.mean(n_ys))

                chosen = None
                for tpl in cand_tpls:
                    free_xy = env.find_all_free_origins_dual_sat(tpl, other_sub, spec.gap_nm)
                    if len(free_xy) == 0:
                        continue
                    # Pick from top electrical/datum sites OR explore a random free bay!
                    if rng.random() < 0.80:
                        cx = free_xy[:, 0] + tpl.width_nm * 0.5
                        cy = free_xy[:, 1] + tpl.height_nm * 0.5
                        d_mm = np.hypot(cx - tx, cy - ty) / NM
                        # Datum alignment bonus in NumPy!
                        d_bonus = np.zeros(len(free_xy), dtype=np.float64)
                        for dx_r in spec.datum_x_nm:
                            d_bonus += (np.abs(cx - dx_r) <= 125_000).astype(np.float64) * 1.2
                            d_bonus += (np.abs(free_xy[:, 0] - dx_r) <= 125_000).astype(np.float64) * 0.8
                        for dy_r in spec.datum_y_nm:
                            d_bonus += (np.abs(cy - dy_r) <= 125_000).astype(np.float64) * 1.2
                        # Peer edge flush alignment bonus!
                        for ob in other_boxes:
                            d_bonus += (np.abs(free_xy[:, 0] - ob[0]) <= 100_000).astype(np.float64) * 0.7
                            d_bonus += (np.abs(free_xy[:, 1] - ob[1]) <= 100_000).astype(np.float64) * 0.7
                        order_idx = np.argsort(d_mm - d_bonus)[:8]
                        pick_i = int(order_idx[rng.randrange(len(order_idx))])
                    else:
                        pick_i = rng.randrange(len(free_xy))
                    ox, oy = int(free_xy[pick_i, 0]), int(free_xy[pick_i, 1])
                    if (tpl.template_id == cur_tpl.template_id and ox == cox and oy == coy):
                        continue
                    if not all(_templates_pair_legal(spec, tpl, (ox, oy), ot, oo, enforce_exclusive_box=True) for omid, (ot, oo) in cur_state.items() if omid != mid):
                        continue
                    if env.template_origin_legal(tpl, ox, oy):
                        chosen = {mid: (tpl, (ox, oy))}
                        break
                if chosen is None:
                    continue
            else:
                # 2-module LNS ruin-and-recreate (lifts BOTH modules AND allows template changes so they cleanly trade bays!)
                m1, m2 = rng.sample(mod_ids, 2)
                other_sub = _placed_sub_boxes(v for omid, v in cur_state.items() if omid not in (m1, m2))
                t1_cur, o1 = cur_state[m1]
                t2_cur, o2 = cur_state[m2]
                c1x, c1y = o1[0] + t1_cur.width_nm * 0.5, o1[1] + t1_cur.height_nm * 0.5
                c2x, c2y = o2[0] + t2_cur.width_nm * 0.5, o2[1] + t2_cur.height_nm * 0.5
                p1 = t1_pick = None
                for t1 in [t1_cur] + rng.sample(templates_by_mod[m1], min(3, len(templates_by_mod[m1]))):
                    f1 = env.find_all_free_origins_dual_sat(t1, other_sub, spec.gap_nm)
                    if len(f1) == 0:
                        continue
                    idx1 = np.argsort(np.hypot(f1[:, 0] + t1.width_nm * 0.5 - c2x, f1[:, 1] + t1.height_nm * 0.5 - c2y))[:8]
                    for i in idx1:
                        ox, oy = int(f1[i, 0]), int(f1[i, 1])
                        if all(_templates_pair_legal(spec, t1, (ox, oy), ot, oo) for omid, (ot, oo) in cur_state.items() if omid not in (m1, m2)) and env.template_origin_legal(t1, ox, oy):
                            p1, t1_pick = (ox, oy), t1
                            break
                    if p1 is not None:
                        break
                if p1 is None:
                    continue
                boxes_with_1 = other_sub + _placed_sub_boxes([(t1_pick, p1)])
                p2 = t2_pick = None
                for t2 in [t2_cur] + rng.sample(templates_by_mod[m2], min(3, len(templates_by_mod[m2]))):
                    f2 = env.find_all_free_origins_dual_sat(t2, boxes_with_1, spec.gap_nm)
                    if len(f2) == 0:
                        continue
                    idx2 = np.argsort(np.hypot(f2[:, 0] + t2.width_nm * 0.5 - c1x, f2[:, 1] + t2.height_nm * 0.5 - c1y))[:8]
                    for i in idx2:
                        ox, oy = int(f2[i, 0]), int(f2[i, 1])
                        if _templates_pair_legal(spec, t2, (ox, oy), t1_pick, p1) and all(_templates_pair_legal(spec, t2, (ox, oy), ot, oo) for omid, (ot, oo) in cur_state.items() if omid not in (m1, m2)) and env.template_origin_legal(t2, ox, oy):
                            p2, t2_pick = (ox, oy), t2
                            break
                    if p2 is not None:
                        break
                if p2 is None:
                    continue
                chosen = {m1: (t1_pick, p1), m2: (t2_pick, p2)}

            total_evals += 1
            trial_state = dict(cur_state)
            trial_state.update(chosen)
            fe, _ = _fast_state_energy(spec, modules, trial_state, pad_lookup, fixed_pad_xy, spec.datum_x_nm, spec.datum_y_nm, w)
            tp = _build_poses(spec, modules, trial_state)
            tc = count_ratsnest_crossings(spec, tp)
            prelim = fe + w["cross"] * tc
            td = cur_det
            if router is not None and (prelim < best_fast + 8.0 or total_evals % 60 == 0):
                dr = router.evaluate_branches(tp, branches)
                td = sum(
                    (w["detour"] * b.weight * dr[b.id].length_mm) if dr[b.id].found else (w["detour_miss"] * b.weight)
                    for b in branches
                )
            trial_score = prelim + td
            delta = trial_score - cur_score
            if delta <= 0.0 or (temp > 1e-6 and rng.random() < math.exp(-delta / temp)):
                cur_state = trial_state
                cur_score = trial_score
                cur_det = td
                total_accepts += 1
                if prelim < best_fast:
                    best_fast = prelim
                if trial_score < best_score:
                    best_score = trial_score
                    best_state = dict(trial_state)

        # Deterministic final coordinate + template + flush-alignment polish on best_state
        best_score, best_prelim, _, _ = eval_full(best_state)
        for _ in range(2):
            for mid in mod_ids:
                other_boxes = [(oo[0], oo[1], oo[0] + ot.width_nm, oo[1] + ot.height_nm) for omid, (ot, oo) in best_state.items() if omid != mid]
                cur_tpl, (ox, oy) = best_state[mid]
                # Try best flush-aligned local shifts & best alternative templates around current spot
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
                for nx, ny in cands:
                    if (nx, ny) == (ox, oy):
                        continue
                    if not all(_templates_pair_legal(spec, cur_tpl, (nx, ny), ot, oo) for omid, (ot, oo) in best_state.items() if omid != mid):
                        continue
                    if not env.template_origin_legal(cur_tpl, nx, ny):
                        continue
                    ts = dict(best_state)
                    ts[mid] = (cur_tpl, (nx, ny))
                    fe, _ = _fast_state_energy(spec, modules, ts, pad_lookup, fixed_pad_xy, spec.datum_x_nm, spec.datum_y_nm, w)
                    tp = _build_poses(spec, modules, ts)
                    tc = count_ratsnest_crossings(spec, tp)
                    pr = fe + w["cross"] * tc
                    if pr < best_prelim - 1e-4 and (best_loc is None or pr < best_loc[0]):
                        best_loc = (pr, ts, tp)
                if best_loc is not None:
                    pr, ts, tp = best_loc
                    td = 0.0
                    if router is not None:
                        dr = router.evaluate_branches(tp, branches)
                        td = sum((w["detour"] * b.weight * dr[b.id].length_mm) if dr[b.id].found else (w["detour_miss"] * b.weight) for b in branches)
                    if pr + td < best_score - 1e-6:
                        best_score = pr + td
                        best_prelim = pr
                        best_state = ts

        exact_total, _, final_cross, _ = eval_full(best_state)
        print(f"  [architect] restart {restart}: LNS+polish done ({_time.perf_counter()-_tr:.2f}s) score={exact_total:.1f} cross={final_cross} evals={total_evals}", flush=True)
        if exact_total < global_best_score:
            global_best_score = exact_total
            global_best_state = dict(best_state)

    if global_best_state is None:
        raise RuntimeError("Failed to find any legal architectural placement")

    final_poses = _build_poses(spec, modules, global_best_state)
    # Final zero-footprint-change 180-deg polarity polish on every movable 2-pin passive!
    for r, part in sorted(spec.parts.items()):
        if part.fixed or not part.is_two_pin or not part.can_rotate:
            continue
        cur_p = final_poses[r]
        flip_ang = norm_angle(cur_p.ang_deg + 180.0)
        if flip_ang not in {norm_angle(a) for a in part.allowed_angles}:
            continue
        cand_poses = dict(final_poses)
        cand_poses[r] = Pose(cur_p.x_nm, cur_p.y_nm, flip_ang)
        r_nets = [n for n in spec.nets if any(ref == r for ref, _ in n.pins)]
        def local_net_score(pmap):
            s_val = 0.0
            for net in r_nets:
                xs, ys = [], []
                for ref, pnum in net.pins:
                    pd = pad_lookup.get((ref, pnum))
                    if pd is not None and ref in pmap:
                        px, py = part_pad_xy_at(spec.parts[ref], pd, pmap[ref])
                        xs.append(px)
                        ys.append(py)
                if len(xs) >= 2:
                    s_val += net.weight * ((max(xs) - min(xs)) + (max(ys) - min(ys))) / NM
            return s_val
        if local_net_score(cand_poses) < local_net_score(final_poses) - 0.05:
            if not verify_hard_geometry(spec, cand_poses):
                if count_ratsnest_crossings(spec, cand_poses) <= count_ratsnest_crossings(spec, final_poses):
                    final_poses = cand_poses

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
