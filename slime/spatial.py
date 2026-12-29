"""Shared pure-geometry spatial legality, SAT occupancy, and scoring helpers.

Pure NumPy + Shapely + slime.config/slime.model (zero pcbnew imports).
"""
from __future__ import annotations

from collections import defaultdict
import math
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

import numpy as np
import shapely as sh
from shapely.affinity import translate

from slime.config import DEFAULT_GRID_NM, NM
from slime.model import (
    BoardSpec,
    NetSpec,
    PadSpec,
    PartSpec,
    Pose,
    norm_angle,
    part_pad_xy_at,
    transformed_poly,
)

if TYPE_CHECKING:
    from slime.synth import MacroTemplate

RULE_BLOCKING_KINDS = frozenset({"drill", "rule", "service"})


def build_integral_image(mask: np.ndarray) -> np.ndarray:
    """Build a 1-padded 2D summed-area table (int32) over a boolean/numeric occupancy grid."""
    return np.pad(mask.astype(np.int32), ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)


def query_free_sat_from_integral(
    integral: np.ndarray,
    ny: int,
    nx: int,
    x0: int,
    y0: int,
    step: int,
    w_nm: int,
    h_nm: int,
) -> np.ndarray:
    """Query ALL grid-aligned origins (ox, oy) where a w_nm x h_nm box is completely free."""
    wc = max(1, (w_nm + step - 1) // step)
    hc = max(1, (h_nm + step - 1) // step)
    if wc >= nx or hc >= ny:
        return np.empty((0, 2), dtype=np.int64)
    out_ny, out_nx = ny + 1 - hc, nx + 1 - wc
    s = (
        integral[hc : hc + out_ny, wc : wc + out_nx]
        - integral[0:out_ny, wc : wc + out_nx]
        - integral[hc : hc + out_ny, 0:out_nx]
        + integral[0:out_ny, 0:out_nx]
    )
    ys_i, xs_i = np.nonzero(s == 0)
    if len(xs_i) == 0:
        return np.empty((0, 2), dtype=np.int64)
    return np.column_stack((x0 + xs_i.astype(np.int64) * step, y0 + ys_i.astype(np.int64) * step))


def query_free_sat(
    dyn_grid: np.ndarray,
    x0: int,
    y0: int,
    step: int,
    w_nm: int,
    h_nm: int,
) -> np.ndarray:
    """Compute a summed-area table on `dyn_grid` and return all free origins (ox, oy)."""
    ny, nx = dyn_grid.shape
    return query_free_sat_from_integral(build_integral_image(dyn_grid), ny, nx, x0, y0, step, w_nm, h_nm)


def datum_alignment_bonus(
    cx: np.ndarray,
    cy: np.ndarray,
    datum_x_nm: Sequence[int],
    datum_y_nm: Sequence[int],
    *,
    tol_nm: int = 125_000,
    weight_x: float = 1.0,
    weight_y: float = 1.0,
    edge_x: Optional[np.ndarray] = None,
    edge_weight_x: float = 0.0,
) -> np.ndarray:
    """Vectorized alignment bonus for candidate centers (and optional left edge) near board datums."""
    bonus = np.zeros(len(cx), dtype=np.float64)
    for dx_r in datum_x_nm:
        if weight_x:
            bonus += (np.abs(cx - dx_r) <= tol_nm).astype(np.float64) * weight_x
        if edge_x is not None and edge_weight_x:
            bonus += (np.abs(edge_x - dx_r) <= tol_nm).astype(np.float64) * edge_weight_x
    if weight_y:
        for dy_r in datum_y_nm:
            bonus += (np.abs(cy - dy_r) <= tol_nm).astype(np.float64) * weight_y
    return bonus


def two_pin_flip_angle(part: PartSpec, cur_ang_deg: float) -> Optional[float]:
    """Return the normalized 180-deg flip angle if legal and distinct for a movable 2-pin part."""
    if part.fixed or not part.is_two_pin or not part.can_rotate:
        return None
    cur_norm = norm_angle(cur_ang_deg)
    flip = norm_angle(cur_norm + 180.0)
    if flip == cur_norm or flip not in {norm_angle(a) for a in part.allowed_angles}:
        return None
    return flip


def local_net_score(
    spec: BoardSpec,
    nets: Sequence[NetSpec],
    poses: Dict[str, Pose],
    pad_lookup: Dict[Tuple[str, str], PadSpec],
    *,
    override_ref: Optional[str] = None,
    override_pose: Optional[Pose] = None,
) -> float:
    """Weighted HPWL (in mm) over `nets`, optionally overriding one part's pose without copying `poses`."""
    total = 0.0
    for net in nets:
        xs: List[int] = []
        ys: List[int] = []
        for ref, pnum in net.pins:
            pd = pad_lookup.get((ref, pnum))
            if pd is not None and ref in poses:
                q = override_pose if (override_pose is not None and ref == override_ref) else poses[ref]
                px, py = part_pad_xy_at(spec.parts[ref], pd, q)
                xs.append(px)
                ys.append(py)
        if len(xs) >= 2:
            total += net.weight * ((max(xs) - min(xs)) + (max(ys) - min(ys))) / NM
    return total


class FastStaticEnv:
    """Precomputed Shapely STRtrees + fixed-pad / obstacle masks for fast exact legality."""

    def __init__(self, spec: BoardSpec):
        self.spec = spec
        self.allowed = spec.allowed_poly
        sh.prepare(self.allowed)

        # Static obstacle boxes inflated by their gap
        self.static_obs: List[Tuple[sh.Geometry, int]] = []
        self.rule_obs_geoms: List[sh.Geometry] = []
        self.rule_obs_gaps: List[int] = []
        for ob in spec.obstacles:
            self.static_obs.append((ob.poly, ob.gap_nm))
            if ob.kind in RULE_BLOCKING_KINDS:
                self.rule_obs_geoms.append(ob.poly)
                self.rule_obs_gaps.append(ob.gap_nm)
        for _r, p in spec.parts.items():
            if p.fixed:
                self.static_obs.append((p.court0, spec.gap_nm))
        self.obs_geoms = [g for g, _ in self.static_obs]
        self.obs_gaps = [gap for _, gap in self.static_obs]
        self.obs_tree = sh.STRtree(self.obs_geoms) if self.obs_geoms else None
        self.rule_obs_tree = sh.STRtree(self.rule_obs_geoms) if self.rule_obs_geoms else None
        self.max_obs_gap = max(self.obs_gaps, default=0)

        # Fixed pads for copper clearance checks
        self.fixed_pads: List[Tuple[str, sh.Geometry]] = []
        for _r, p in spec.parts.items():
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
        self.sat_step = DEFAULT_GRID_NM  # 0.25 mm Swiss grid!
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
        self.sat_integral = build_integral_image(blocked)

    def find_all_free_origins_dual_sat(
        self,
        tpl: MacroTemplate,
        placed_boxes: List[Tuple[int, int, int, int]],
        gap_nm: int,
    ) -> np.ndarray:
        """In ~0.3 ms, find ALL 0.25 mm origins (ox, oy) clear of static + placed non-convex sub-boxes!

        Checks EVERY tight sub-box in `tpl.sub_boxes_nm` (e.g. IC core + up to 4 wrapped edge ranks),
        so chamfered empty corners of slimes stay open and packable around mounts & neighbors!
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
        integral = build_integral_image(dyn)
        w_cells = max(1, (tpl.width_nm + step - 1) // step)
        h_cells = max(1, (tpl.height_nm + step - 1) // step)
        if w_cells >= nx or h_cells >= ny:
            return np.empty((0, 2), dtype=np.int64)
        out_ny = ny + 1 - h_cells
        out_nx = nx + 1 - w_cells
        sub_boxes = tpl.sub_boxes_nm or ((0, 0, tpl.width_nm, tpl.height_nm),)
        if len(sub_boxes) == 1:
            return query_free_sat_from_integral(
                integral, ny, nx, self.sat_x0, self.sat_y0, step, tpl.width_nm, tpl.height_nm
            )
        ok = np.ones((out_ny, out_nx), dtype=bool)
        for sx0, sy0, sx1, sy1 in sub_boxes:
            dx0 = max(0, sx0 // step)
            dy0 = max(0, sy0 // step)
            dx1 = min(w_cells, max(dx0 + 1, (sx1 + step - 1) // step))
            dy1 = min(h_cells, max(dy0 + 1, (sy1 + step - 1) // step))
            s = (
                integral[dy1 : dy1 + out_ny, dx1 : dx1 + out_nx]
                - integral[dy0 : dy0 + out_ny, dx1 : dx1 + out_nx]
                - integral[dy1 : dy1 + out_ny, dx0 : dx0 + out_nx]
                + integral[dy0 : dy0 + out_ny, dx0 : dx0 + out_nx]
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
                for _r, net, pg in tpl.rel_pads:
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
                for _r, _, pg in tpl.rel_pads:
                    spg = translate(pg, ox, oy)
                    for idx in ihits:
                        if spg.distance(self.ink_geoms[idx]) < self.spec.ink_pad_gap_nm - 1:
                            return False
                for _r, fb in tpl.rel_fabs.items():
                    sfb = translate(fb, ox, oy)
                    for idx in ihits:
                        if sfb.distance(self.ink_geoms[idx]) < self.spec.ink_fab_gap_nm - 1:
                            return False

        # Check any moving rule zones owned by members of this template (matching model.py obstacle filter).
        checked_rules = set()
        for r in tpl.rel_poses:
            for mr in self.rules_by_ref.get(r, ()):
                if mr.id in checked_rules:
                    continue
                checked_rules.add(mr.id)
                if not mr.owners:
                    continue
                owner0 = mr.owners[0]
                if owner0 in tpl.rel_poses:
                    p0 = self.spec.parts[owner0]
                    q0 = tpl.rel_poses[owner0]
                    px, py = ox + q0.x_nm, oy + q0.y_nm
                    da = norm_angle(q0.ang_deg - p0.ang0_deg)
                    if mr.keep_angle_fixed and da != 0.0:
                        return False
                    if mr.keep_angle_fixed or da == 0.0:
                        mpoly = translate(mr.poly0, px - p0.x0_nm, py - p0.y0_nm)
                    else:
                        mpoly = transformed_poly(mr.poly0, p0.x0_nm, p0.y0_nm, p0.ang0_deg, px, py, q0.ang_deg)
                else:
                    # Split moving rule whose primary owner lives outside this template:
                    # reject shear if the primary owner is fixed while a secondary owner moves.
                    p0 = self.spec.parts.get(owner0)
                    if p0 is None or not p0.fixed:
                        continue
                    pr = self.spec.parts[r]
                    qr = tpl.rel_poses[r]
                    if (ox + qr.x_nm - pr.x0_nm, oy + qr.y_nm - pr.y0_nm, norm_angle(qr.ang_deg - pr.ang0_deg)) != (0, 0, 0.0):
                        return False
                    mpoly = mr.poly0
                if not self.spec.edge_poly.covers(mpoly):
                    return False
                if self.rule_obs_tree is not None:
                    for idx in self.rule_obs_tree.query(mpoly, predicate="dwithin", distance=mr.gap_nm + 1000):
                        if mpoly.distance(self.rule_obs_geoms[idx]) < mr.gap_nm - 1:
                            return False
        return True
