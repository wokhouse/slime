"""Tighten IC decoupling capacitors near their supply pins with fine-pitch escape clearance."""
from __future__ import annotations

from dataclasses import replace
import math
import time
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import shapely as sh
from shapely.affinity import translate

from slime import engine
from slime.config import NM
from slime.model import (
    BoardSpec,
    PadSpec,
    Pose,
    architectural_metrics,
    count_ratsnest_crossings,
    norm_angle,
    part_court_at,
    part_pad_xy_at,
    part_pads_at,
    transformed_bounds,
    verify_hard_geometry,
)
from slime.nets import is_ground_net
from slime.spatial import (
    DecouplingAssignment,
    FastStaticEnv,
    PartLocalCache,
    build_integral_image,
    find_decoupling_assignments,
    fine_pitch_escape_standoff_nm,
    part_legal_exact,
    query_free_sat_from_integral,
)

NAME = "bypass_loop_guard"
DESCRIPTION = "Pull IC decoupling capacitors tight to supply pins with fine-pitch escape clearance."


def _cap_rail_gnd_dists_mm(
    spec: BoardSpec,
    poses: Dict[str, Pose],
    pad_lookup: Dict[Tuple[str, str], PadSpec],
    info: DecouplingAssignment,
    pose_override: Optional[Pose] = None,
) -> Tuple[float, float]:
    """Return (rail_pad_to_ic_pin_mm, gnd_pad_to_ic_pin_mm) for an assigned decoupling cap."""
    cap_part = spec.parts[info.cap_ref]
    par_part = spec.parts[info.parent_ref]
    q_cap = pose_override if pose_override is not None else poses[info.cap_ref]
    q_par = poses[info.parent_ref]
    rpad = pad_lookup.get((info.cap_ref, info.cap_rail_pad))
    ppad = pad_lookup.get((info.parent_ref, info.parent_pad)) if info.parent_pad else None
    if rpad is None:
        return (math.inf, math.inf)
    if ppad is not None:
        tx, ty = part_pad_xy_at(par_part, ppad, q_par)
    else:
        tx, ty = q_par.x_nm, q_par.y_nm
    rx, ry = part_pad_xy_at(cap_part, rpad, q_cap)
    d_rail = math.hypot(rx - tx, ry - ty) / NM
    gpad = pad_lookup.get((info.cap_ref, info.cap_gnd_pad)) if info.cap_gnd_pad else None
    if gpad is not None:
        gx, gy = part_pad_xy_at(cap_part, gpad, q_cap)
        d_gnd = math.hypot(gx - tx, gy - ty) / NM
    else:
        d_gnd = d_rail
    return d_rail, d_gnd


def _part_stamp_slice(
    env: FastStaticEnv,
    court: sh.Geometry,
    cb: Tuple[float, float, float, float],
    ang_deg: float,
    gap_nm: int,
) -> Tuple[int, int, int, int, Optional[np.ndarray]]:
    """Return (iy0, iy1, ix0, ix1, sub_mask_or_None) for fast ref-counted occupancy stamping."""
    step = env.sat_step
    pad = gap_nm + 10_000
    ny_g, nx_g = env.static_grid.shape
    rem = norm_angle(ang_deg) % 90.0
    if min(rem, 90.0 - rem) < 0.5:
        ix0 = max(0, (math.floor(cb[0]) - pad - env.sat_x0) // step)
        iy0 = max(0, (math.floor(cb[1]) - pad - env.sat_y0) // step)
        ix1 = min(nx_g, (math.ceil(cb[2]) + pad - env.sat_x0 + step - 1) // step)
        iy1 = min(ny_g, (math.ceil(cb[3]) + pad - env.sat_y0 + step - 1) // step)
        return (iy0, iy1, ix0, ix1, None)
    cbuf = court.buffer(pad, join_style="round", quad_segs=4)
    bx0, by0, bx1, by1 = cbuf.bounds
    ix0 = max(0, (math.floor(bx0) - env.sat_x0) // step)
    iy0 = max(0, (math.floor(by0) - env.sat_y0) // step)
    ix1 = min(nx_g, (math.ceil(bx1) - env.sat_x0 + step - 1) // step)
    iy1 = min(ny_g, (math.ceil(by1) - env.sat_y0 + step - 1) // step)
    if ix0 >= ix1 or iy0 >= iy1:
        return (0, 0, 0, 0, None)
    xs_g = env.sat_x0 + (np.arange(ix0, ix1, dtype=np.float64) + 0.5) * step
    ys_g = env.sat_y0 + (np.arange(iy0, iy1, dtype=np.float64) + 0.5) * step
    gx, gy = np.meshgrid(xs_g, ys_g, indexing="xy")
    mask = sh.intersects_xy(cbuf, gx, gy)
    return (iy0, iy1, ix0, ix1, mask)


def _apply_stamp(occ_count: np.ndarray, stamp: Tuple[int, int, int, int, Optional[np.ndarray]], delta: int) -> None:
    iy0, iy1, ix0, ix1, mask = stamp
    if ix0 >= ix1 or iy0 >= iy1:
        return
    if mask is None:
        occ_count[iy0:iy1, ix0:ix1] += delta
    else:
        occ_count[iy0:iy1, ix0:ix1] += mask.astype(np.int16) * delta


class _BoardOverlay:
    """Mutable overlay holding ref-counted SAT occupancy + lazy pad geometry for fast moves."""

    def __init__(self, spec: BoardSpec, env: FastStaticEnv, poses: Dict[str, Pose]):
        self.spec = spec
        self.env = env
        self.local_cache = PartLocalCache(spec)
        self.poses: Dict[str, Pose] = dict(poses)
        self.placed_courts: Dict[str, sh.Geometry] = {}
        self.placed_court_bounds: Dict[str, Tuple[float, float, float, float]] = {}
        self.placed_pads: Dict[str, List[Tuple[str, sh.Geometry]]] = {}
        self.placed_pad_bounds: Dict[str, List[Tuple[str, float, float, float, float, sh.Geometry]]] = {}
        self.placed_pad_envelopes: Dict[str, Tuple[float, float, float, float]] = {}
        self._native_pad_envelopes: Dict[str, Tuple[float, float, float, float]] = {}
        self.occ_count: np.ndarray = env.static_grid.astype(np.int16)
        self._stamps: Dict[str, Tuple[int, int, int, int, Optional[np.ndarray]]] = {}
        # Precompute native pad envelopes cheaply so multi-pin ICs (e.g. 69-pad QFNs) only
        # materialize full rotated pad polygons lazily when a candidate cap approaches them!
        for r, p in spec.parts.items():
            if not p.fixed:
                p_x0 = p_y0 = math.inf
                p_x1 = p_y1 = -math.inf
                has_p = False
                for pd in p.pads:
                    if not pd.poly0.is_empty:
                        pb = pd.poly0.bounds
                        has_p = True
                        if pb[0] < p_x0:
                            p_x0 = pb[0]
                        if pb[1] < p_y0:
                            p_y0 = pb[1]
                        if pb[2] > p_x1:
                            p_x1 = pb[2]
                        if pb[3] > p_y1:
                            p_y1 = pb[3]
                if has_p:
                    self._native_pad_envelopes[r] = (p_x0, p_y0, p_x1, p_y1)
                self._commit_court_only(r, self.poses[r])

    def _commit_court_only(self, ref: str, q: Pose) -> None:
        old = self._stamps.pop(ref, None)
        if old is not None:
            _apply_stamp(self.occ_count, old, -1)
        self.poses[ref] = q
        part = self.spec.parts[ref]
        c = part_court_at(part, q)
        cb = c.bounds
        self.placed_courts[ref] = c
        self.placed_court_bounds[ref] = cb
        self.placed_pads.pop(ref, None)
        self.placed_pad_bounds.pop(ref, None)
        env0 = self._native_pad_envelopes.get(ref)
        if env0 is not None:
            tb = transformed_bounds(env0, part.x0_nm, part.y0_nm, part.ang0_deg, q.x_nm, q.y_nm, q.ang_deg)
            if tb is not None:
                self.placed_pad_envelopes[ref] = tb
            else:
                # Non-cardinal angle: conservative circle envelope around court bounds
                pad_m = max(env0[2] - env0[0], env0[3] - env0[1]) * 0.5
                cx = 0.5 * (cb[0] + cb[2])
                cy = 0.5 * (cb[1] + cb[3])
                self.placed_pad_envelopes[ref] = (cx - pad_m, cy - pad_m, cx + pad_m, cy + pad_m)
        else:
            self.placed_pad_envelopes.pop(ref, None)
        stamp = _part_stamp_slice(self.env, c, cb, q.ang_deg, self.spec.gap_nm)
        _apply_stamp(self.occ_count, stamp, +1)
        self._stamps[ref] = stamp

    def _ensure_pads(self, ref: str) -> None:
        if ref in self.placed_pad_bounds:
            return
        q = self.poses[ref]
        part = self.spec.parts[ref]
        pg_list: List[Tuple[str, sh.Geometry]] = []
        pb_list: List[Tuple[str, float, float, float, float, sh.Geometry]] = []
        for pd, _px, _py, pg in part_pads_at(part, q):
            if not pg.is_empty:
                pb = pg.bounds
                pg_list.append((pd.net, pg))
                pb_list.append((pd.net, pb[0], pb[1], pb[2], pb[3], pg))
        self.placed_pads[ref] = pg_list
        self.placed_pad_bounds[ref] = pb_list

    def lift(self, ref: str) -> None:
        old = self._stamps.pop(ref, None)
        if old is not None:
            _apply_stamp(self.occ_count, old, -1)
        self.placed_courts.pop(ref, None)
        self.placed_court_bounds.pop(ref, None)
        self.placed_pads.pop(ref, None)
        self.placed_pad_bounds.pop(ref, None)
        self.placed_pad_envelopes.pop(ref, None)

    def commit(self, ref: str, q: Pose) -> None:
        old = self._stamps.pop(ref, None)
        if old is not None:
            _apply_stamp(self.occ_count, old, -1)
        self.poses[ref] = q
        loc = self.local_cache.get(ref, q.ang_deg)
        lcb = loc.court_bounds
        cb = (lcb[0] + q.x_nm, lcb[1] + q.y_nm, lcb[2] + q.x_nm, lcb[3] + q.y_nm)
        c = sh.box(*cb) if loc.is_court_rect else translate(loc.court, q.x_nm, q.y_nm)
        self.placed_courts[ref] = c
        self.placed_court_bounds[ref] = cb
        pg_list: List[Tuple[str, sh.Geometry]] = []
        pb_list: List[Tuple[str, float, float, float, float, sh.Geometry]] = []
        for _pnum, pnet, _px, _py, lpg, lpb in loc.pads:
            pg = translate(lpg, q.x_nm, q.y_nm)
            pg_list.append((pnet, pg))
            pb_list.append((pnet, lpb[0] + q.x_nm, lpb[1] + q.y_nm, lpb[2] + q.x_nm, lpb[3] + q.y_nm, pg))
        self.placed_pads[ref] = pg_list
        self.placed_pad_bounds[ref] = pb_list
        if loc.pads_bounds is not None:
            pb = loc.pads_bounds
            self.placed_pad_envelopes[ref] = (pb[0] + q.x_nm, pb[1] + q.y_nm, pb[2] + q.x_nm, pb[3] + q.y_nm)
        else:
            self.placed_pad_envelopes.pop(ref, None)
        stamp = _part_stamp_slice(self.env, c, cb, q.ang_deg, self.spec.gap_nm)
        _apply_stamp(self.occ_count, stamp, +1)
        self._stamps[ref] = stamp

    def integral(self) -> np.ndarray:
        return build_integral_image(self.occ_count > 0)

    def legal(self, ref: str, q: Pose, ignore_refs: Set[str]) -> bool:
        loc = self.local_cache.get(ref, q.ang_deg)
        if loc.pads_bounds is not None:
            cg = self.spec.copper_gap_nm
            pe0 = loc.pads_bounds[0] + q.x_nm
            pe1 = loc.pads_bounds[1] + q.y_nm
            pe2 = loc.pads_bounds[2] + q.x_nm
            pe3 = loc.pads_bounds[3] + q.y_nm
            for pr, pb in self.placed_pad_envelopes.items():
                if pr not in ignore_refs and pr != ref and pr not in self.placed_pad_bounds:
                    if not (pe2 + cg < pb[0] or pe0 - cg > pb[2] or pe3 + cg < pb[1] or pe1 - cg > pb[3]):
                        self._ensure_pads(pr)
        return part_legal_exact(
            self.spec,
            self.env,
            self.placed_courts,
            self.placed_pads,
            ref,
            q,
            placed_poses=self.poses,
            local_cache=self.local_cache,
            placed_court_bounds=self.placed_court_bounds,
            placed_pad_bounds=self.placed_pad_bounds,
            placed_pad_envelopes=self.placed_pad_envelopes,
            ignore_refs=ignore_refs,
        )


def _find_best_cap_pose(
    ov: _BoardOverlay,
    pad_lookup: Dict[Tuple[str, str], PadSpec],
    info: DecouplingAssignment,
    tx: int,
    ty: int,
    parent_gnd_pts: Sequence[Tuple[int, int]],
    fp_boxes: Sequence[Tuple[float, float, float, float, int]],
    max_search_mm: float,
    skip_refs: Set[str],
    integral: np.ndarray,
) -> Optional[Tuple[Pose, float, float]]:
    """Find the closest legal pose for `info.cap_ref` around `(tx, ty)` respecting escape standoff."""
    spec, env = ov.spec, ov.env
    cap = info.cap_ref
    part = spec.parts[cap]
    cur = ov.poses[cap]
    if part.can_rotate and part.allowed_angles:
        allowed_set = {norm_angle(a) for a in part.allowed_angles}
        cand_angs = list(dict.fromkeys(norm_angle(a) for a in part.allowed_angles))
    else:
        allowed_set = {norm_angle(cur.ang_deg)}
        cand_angs = [norm_angle(cur.ang_deg)]

    ny_g, nx_g = ov.occ_count.shape
    rpad = pad_lookup[(cap, info.cap_rail_pad)]
    gpad = pad_lookup.get((cap, info.cap_gnd_pad)) if info.cap_gnd_pad else None

    best_score = math.inf
    best_pose: Optional[Pose] = None
    best_d_rail = math.inf

    # Check in-place polarity flips first (zero footprint change!)
    for ang in cand_angs:
        q0 = Pose(cur.x_nm, cur.y_nm, ang)
        if ov.legal(cap, q0, skip_refs):
            d_r, d_g = _cap_rail_gnd_dists_mm(spec, ov.poses, pad_lookup, info, pose_override=q0)
            pol_pen = 0.35 if d_g < d_r - 0.15 else 0.0
            sc = d_r + pol_pen
            if sc < best_score:
                best_score = sc
                best_pose = q0
                best_d_rail = d_r

    checked_axes: Set[float] = set()
    step = env.sat_step
    for ang in cand_angs:
        axis_tag = round(ang % 180.0, 2)
        if axis_tag in checked_axes:
            continue
        checked_axes.add(axis_tag)
        loc = ov.local_cache.get(cap, ang)
        lx0, ly0, lx1, ly1 = loc.extents
        w_nm, h_nm = lx1 - lx0, ly1 - ly0
        free_xy = query_free_sat_from_integral(integral, ny_g, nx_g, env.sat_x0, env.sat_y0, step, w_nm, h_nm)
        if len(free_xy) == 0:
            continue
        cx = free_xy[:, 0] - lx0
        cy = free_xy[:, 1] - ly0
        d_center = np.hypot(cx - tx, cy - ty) / NM
        near_mask = d_center <= max_search_mm
        if not near_mask.any():
            continue
        cx = cx[near_mask]
        cy = cy[near_mask]
        d_center = d_center[near_mask]

        # Soft fine-pitch QFN/SOIC pin-escape & refdes breathing standoff
        esc_pen = np.zeros(len(cx), dtype=np.float64)
        if fp_boxes:
            px0_a = cx + lx0
            py0_a = cy + ly0
            px1_a = cx + lx1
            py1_a = cy + ly1
            for ib0, ib1, ib2, ib3, standoff in fp_boxes:
                gdx = np.maximum(0.0, np.maximum(px0_a - ib2, ib0 - px1_a))
                gdy = np.maximum(0.0, np.maximum(py0_a - ib3, ib1 - py1_a))
                gap_nm_a = np.hypot(gdx, gdy)
                esc_pen += np.maximum(0.0, (standoff - gap_nm_a) / NM) * 0.9

        approx_score = d_center + esc_pen
        k_top = min(36, len(cx))
        if len(cx) > k_top:
            pidx = np.argpartition(approx_score, k_top - 1)[:k_top]
            top_idx = pidx[np.argsort(approx_score[pidx])]
        else:
            top_idx = np.argsort(approx_score)

        test_angs = [ang]
        flip = norm_angle(ang + 180.0)
        if flip != ang and flip in allowed_set:
            test_angs.append(flip)

        legal_hits = 0
        for idx in top_idx:
            if float(d_center[idx]) > best_score + 1.4:
                break
            cand_x, cand_y = int(cx[idx]), int(cy[idx])
            e_pen = float(esc_pen[idx])
            for ta in test_angs:
                q = Pose(cand_x, cand_y, ta)
                if not ov.legal(cap, q, skip_refs):
                    continue
                legal_hits += 1
                rx, ry = part_pad_xy_at(part, rpad, q)
                d_r = math.hypot(rx - tx, ry - ty) / NM
                d_g_term = 0.0
                pol_pen = 0.0
                if gpad is not None:
                    gx, gy = part_pad_xy_at(part, gpad, q)
                    if math.hypot(gx - tx, gy - ty) / NM < d_r - 0.15:
                        pol_pen = 0.35
                    if parent_gnd_pts:
                        d_g_min = min(math.hypot(gx - pgx, gy - pgy) for pgx, pgy in parent_gnd_pts) / NM
                        d_g_term = 0.08 * min(d_g_min, 4.0)
                sc = d_r + 0.45 * e_pen + d_g_term + pol_pen
                if sc < best_score - 1e-6:
                    best_score = sc
                    best_pose = q
                    best_d_rail = d_r
            if legal_hits >= 10:
                break

    # Compact 0.125 mm local pocket probe only when 0.25 mm SAT left cap > 2.2 mm from supply pin
    if best_d_rail > 2.2:
        fine_step = 125_000
        span_nm = 3_000_000 if not math.isfinite(best_d_rail) else min(round((best_d_rail - 0.1) * NM), 3_000_000)
        if span_nm >= fine_step:
            fine_cands: List[Tuple[float, int, int]] = []
            for fx in range(tx - span_nm, tx + span_nm + 1, fine_step):
                for fy in range(ty - span_nm, ty + span_nm + 1, fine_step):
                    d_mm = math.hypot(fx - tx, fy - ty) / NM
                    if d_mm < min(best_d_rail, 3.2):
                        fine_cands.append((d_mm, fx, fy))
            fine_cands.sort()
            fine_hits = 0
            for d_mm, fx, fy in fine_cands[:28]:
                if d_mm > best_score + 1.0:
                    break
                for ta in cand_angs[:4]:
                    q = Pose(fx, fy, ta)
                    if not ov.legal(cap, q, skip_refs):
                        continue
                    fine_hits += 1
                    rx, ry = part_pad_xy_at(part, rpad, q)
                    d_r = math.hypot(rx - tx, ry - ty) / NM
                    pol_pen = 0.0
                    if gpad is not None:
                        gx, gy = part_pad_xy_at(part, gpad, q)
                        if math.hypot(gx - tx, gy - ty) / NM < d_r - 0.15:
                            pol_pen = 0.35
                    sc = d_r + pol_pen
                    if sc < best_score - 1e-6:
                        best_score = sc
                        best_pose = q
                        best_d_rail = d_r
                if fine_hits >= 4:
                    break

    if best_pose is None:
        return None
    return best_pose, best_d_rail, best_score


def _find_best_relocation_for_blocker(
    ov: _BoardOverlay,
    pad_lookup: Dict[Tuple[str, str], PadSpec],
    nets_of: Dict[str, List],
    ref: str,
    integral: np.ndarray,
) -> Optional[Pose]:
    """Relocate a displaced non-bypass passive cleanly near its own electrical net centroid."""
    spec, env = ov.spec, ov.env
    part = spec.parts[ref]
    cur = ov.poses[ref]
    pts: List[Tuple[float, float, float]] = []
    for net in nets_of.get(ref, ()):
        for pr, pn in net.pins:
            if pr != ref and pr in ov.poses and (pr, pn) in pad_lookup:
                px, py = part_pad_xy_at(spec.parts[pr], pad_lookup[(pr, pn)], ov.poses[pr])
                pts.append((float(px), float(py), net.weight))
    if pts:
        sw = sum(w for _, _, w in pts)
        tx = sum(x * w for x, _, w in pts) / sw
        ty = sum(y * w for _, y, w in pts) / sw
    else:
        tx, ty = float(cur.x_nm), float(cur.y_nm)
    cur_d = math.hypot(cur.x_nm - tx, cur.y_nm - ty) / NM

    ny_g, nx_g = ov.occ_count.shape
    angs = (
        list(dict.fromkeys(norm_angle(a) for a in part.allowed_angles))
        if (part.can_rotate and part.allowed_angles)
        else [norm_angle(cur.ang_deg)]
    )
    step = env.sat_step
    best_q: Optional[Pose] = None
    best_d = cur_d + 3.5
    for ang in angs[:4]:
        loc = ov.local_cache.get(ref, ang)
        lx0, ly0, lx1, ly1 = loc.extents
        free_xy = query_free_sat_from_integral(integral, ny_g, nx_g, env.sat_x0, env.sat_y0, step, lx1 - lx0, ly1 - ly0)
        if len(free_xy) == 0:
            continue
        cx = free_xy[:, 0] - lx0
        cy = free_xy[:, 1] - ly0
        dc = np.hypot(cx - tx, cy - ty) / NM
        top_idx = np.argsort(dc)[:18]
        for idx in top_idx:
            dv = float(dc[idx])
            if dv >= best_d:
                break
            q = Pose(int(cx[idx]), int(cy[idx]), ang)
            if ov.legal(ref, q, {ref}):
                best_d = dv
                best_q = q
                break
    return best_q


def bypass_loop_stats(
    spec: BoardSpec,
    poses: Dict[str, Pose],
    *,
    explicit_nuclei: Optional[Sequence[str]] = None,
    parent_overrides: Optional[Mapping[str, str]] = None,
    threshold_mm: float = 2.0,
) -> Tuple[int, float, float, int]:
    """Return (over_threshold_count, max_mm, mean_mm, total_caps) for decoupling caps."""
    if poses.keys() != spec.parts.keys():
        return (0, 0.0, 0.0, 0)
    assignments = find_decoupling_assignments(
        spec,
        poses,
        parent_overrides=parent_overrides,
        explicit_nuclei=explicit_nuclei,
    )
    if not assignments:
        return (0, 0.0, 0.0, 0)
    pad_lookup = {(r, pd.num): pd for r, p in spec.parts.items() for pd in p.pads}
    dists = [_cap_rail_gnd_dists_mm(spec, poses, pad_lookup, info)[0] for info in assignments.values()]
    finite = [d for d in dists if math.isfinite(d)]
    if not finite:
        return (0, 0.0, 0.0, 0)
    over = sum(1 for d in finite if d > threshold_mm)
    return (over, max(finite), sum(finite) / len(finite), len(finite))


def tighten_bypass_loops(
    spec: BoardSpec,
    result: engine.SlimeResult,
    ctx,
    *,
    trigger_dist_mm: float = 2.0,
    target_dist_mm: float = 2.0,
    source_name: str = NAME,
    parent_overrides: Optional[Mapping[str, str]] = None,
) -> engine.SlimeResult:
    """Pull strayed IC decoupling caps tightly to their parent IC supply pins and re-audit cleanly."""
    if not result.hard_ok or result.poses.keys() != spec.parts.keys():
        return result
    t0 = time.perf_counter()
    config = getattr(ctx, "config", None) or engine.SlimeConfig()
    allowed_dirty = set(config.dirty_parts) if config.dirty_parts else None
    locked_refs: Set[str] = {r for grp in config.explicit_couples if len(grp) > 1 for r in grp}
    for mr in spec.moving_rules:
        locked_refs.update(mr.owners)

    if parent_overrides is None and ctx is not None:
        parent_overrides = getattr(ctx, "decoupling_owners", None)

    assignments = find_decoupling_assignments(
        spec,
        result.poses,
        parent_overrides=parent_overrides,
        explicit_nuclei=config.explicit_nuclei,
    )
    if not assignments:
        return result

    pad_lookup = {(r, pd.num): pd for r, p in spec.parts.items() for pd in p.pads}
    eligible: List[Tuple[int, float, DecouplingAssignment]] = []
    before_dists: Dict[str, float] = {}
    for cap, info in assignments.items():
        if cap in locked_refs or spec.parts[cap].fixed:
            continue
        if allowed_dirty is not None and cap not in allowed_dirty:
            continue
        d_r, d_g = _cap_rail_gnd_dists_mm(spec, result.poses, pad_lookup, info)
        before_dists[cap] = d_r
        backwards = d_g < d_r - 0.15 and d_r > 1.0
        if d_r > trigger_dist_mm or backwards:
            tier_prio = 0 if info.rail_pin_count <= 3 else 1
            eligible.append((tier_prio, -d_r, info))

    if not eligible:
        return result

    env = FastStaticEnv(spec)
    ov = _BoardOverlay(spec, env, result.poses)
    net_by_name = {n.name: n for n in spec.nets}

    def _net_hpwl_mm(net_name: str, cur_poses: Dict[str, Pose], override: Optional[Tuple[str, Pose]] = None) -> float:
        net = net_by_name.get(net_name)
        if net is None:
            return 0.0
        xs: List[int] = []
        ys: List[int] = []
        ov_r, ov_q = override if override is not None else (None, None)
        for pr, pn in net.pins:
            pd = pad_lookup.get((pr, pn))
            if pd is not None and pr in cur_poses:
                q = ov_q if (ov_q is not None and pr == ov_r) else cur_poses[pr]
                px, py = part_pad_xy_at(spec.parts[pr], pd, q)
                xs.append(px)
                ys.append(py)
        if len(xs) < 2:
            return 0.0
        return ((max(xs) - min(xs)) + (max(ys) - min(ys))) / NM

    nets_of: Dict[str, List] = {r: [] for r in spec.parts}
    tier1_refs: Set[str] = set()
    for net in spec.nets:
        if is_ground_net(net.name) or len(net.pins) > 20:
            continue
        for r, _ in net.pins:
            if r in nets_of:
                nets_of[r].append(net)
                if net.tier == 1:
                    tier1_refs.add(r)

    fine_pitch_standoffs = {
        r: st_nm
        for r, p in spec.parts.items()
        if (st_nm := fine_pitch_escape_standoff_nm(p, spec.gap_nm)) > spec.gap_nm
    }
    fp_boxes: List[Tuple[float, float, float, float, int]] = []
    for ic_r, standoff in fine_pitch_standoffs.items():
        if spec.parts[ic_r].fixed:
            if not spec.parts[ic_r].court0.is_empty:
                b = spec.parts[ic_r].court0.bounds
                fp_boxes.append((b[0], b[1], b[2], b[3], standoff))
        elif ic_r in ov.placed_court_bounds:
            b = ov.placed_court_bounds[ic_r]
            fp_boxes.append((b[0], b[1], b[2], b[3], standoff))

    parent_gnd_pts: Dict[str, List[Tuple[int, int]]] = {}
    for info in assignments.values():
        par = info.parent_ref
        if par not in parent_gnd_pts:
            pp = spec.parts[par]
            parent_gnd_pts[par] = [
                part_pad_xy_at(pp, pd, ov.poses[par]) for pd in pp.pads if is_ground_net(pd.net)
            ]

    cur_cross = count_ratsnest_crossings(spec, ov.poses, pad_lookup=pad_lookup)
    moved_caps: List[str] = []
    eligible.sort(key=lambda item: (item[0], item[1], item[2].cap_ref))

    for _, _, info in eligible:
        cap = info.cap_ref
        par = info.parent_ref
        ppad = pad_lookup.get((par, info.parent_pad)) if info.parent_pad else None
        if ppad is not None:
            tx, ty = part_pad_xy_at(spec.parts[par], ppad, ov.poses[par])
        else:
            tx, ty = ov.poses[par].x_nm, ov.poses[par].y_nm
        cur_d_r, cur_d_g = _cap_rail_gnd_dists_mm(spec, ov.poses, pad_lookup, info)
        cur_backwards = cur_d_g < cur_d_r - 0.15
        old_cap_q = ov.poses[cap]

        ov.lift(cap)
        integ = ov.integral()
        search_r = max(cur_d_r + 1.5, 6.5)
        cand = _find_best_cap_pose(
            ov,
            pad_lookup,
            info,
            tx,
            ty,
            parent_gnd_pts.get(par, ()),
            fp_boxes,
            search_r,
            {cap},
            integ,
        )

        best_q: Optional[Pose] = cand[0] if cand is not None else None
        best_d = cand[1] if cand is not None else cur_d_r
        swap_move: Optional[Tuple[str, Pose]] = None

        # If still > target + 0.5 mm, try displacing 1 non-bypass, non-Tier-1 passive blocking the supply pin
        if best_d > target_dist_mm + 0.5:
            blockers: List[Tuple[float, str]] = []
            for pr, pb in ov.placed_court_bounds.items():
                if pr == cap or pr in locked_refs or pr in assignments or pr in tier1_refs:
                    continue
                if allowed_dirty is not None and pr not in allowed_dirty:
                    continue
                if not spec.parts[pr].is_two_pin:
                    continue
                bd = math.hypot(0.5 * (pb[0] + pb[2]) - tx, 0.5 * (pb[1] + pb[3]) - ty) / NM
                if bd <= 3.2:
                    blockers.append((bd, pr))
            blockers.sort()
            for _, blk in blockers[:2]:
                old_blk_q = ov.poses[blk]
                ov.lift(blk)
                integ2 = ov.integral()
                cand2 = _find_best_cap_pose(
                    ov,
                    pad_lookup,
                    info,
                    tx,
                    ty,
                    parent_gnd_pts.get(par, ()),
                    fp_boxes,
                    min(best_d + 0.5, 4.2),
                    {cap, blk},
                    integ2,
                )
                new_blk_q: Optional[Pose] = None
                if cand2 is not None and cand2[1] < best_d - 0.55:
                    ov.commit(cap, cand2[0])
                    integ3 = ov.integral()
                    new_blk_q = _find_best_relocation_for_blocker(ov, pad_lookup, nets_of, blk, integ3)
                    ov.lift(cap)
                ov.commit(blk, old_blk_q)
                if new_blk_q is not None and cand2 is not None:
                    best_q = cand2[0]
                    best_d = cand2[1]
                    swap_move = (blk, new_blk_q)
                    if best_d <= target_dist_mm:
                        break

        improved = best_q is not None and (
            best_d <= cur_d_r - 0.25 or (cur_backwards and best_d <= cur_d_r - 0.08)
        )
        if improved and best_q is not None:
            # Per-cap HPWL & crossing non-regression check so one bad cap never blocks other wins!
            old_rail_hpwl = _net_hpwl_mm(info.rail, ov.poses)
            new_rail_hpwl = _net_hpwl_mm(info.rail, ov.poses, override=(cap, best_q))
            if new_rail_hpwl > old_rail_hpwl + 0.35:
                improved = False

        if improved and best_q is not None:
            ov.commit(cap, best_q)
            old_blk_q_saved: Optional[Pose] = None
            if swap_move is not None:
                old_blk_q_saved = ov.poses[swap_move[0]]
                ov.commit(swap_move[0], swap_move[1])
            # Check crossings whenever the cap's rail or displaced blocker affects <= 16-pin nets
            need_cross_chk = info.rail_pin_count <= 16 or swap_move is not None
            if need_cross_chk:
                new_cross = count_ratsnest_crossings(spec, ov.poses, pad_lookup=pad_lookup)
                if new_cross > cur_cross:
                    # Roll back just this single cap move
                    ov.commit(cap, old_cap_q)
                    if swap_move is not None and old_blk_q_saved is not None:
                        ov.commit(swap_move[0], old_blk_q_saved)
                    continue
                cur_cross = new_cross
            moved_caps.append(cap)
        else:
            ov.commit(cap, old_cap_q)

    if not moved_caps:
        return result

    poses = dict(ov.poses)
    if verify_hard_geometry(spec, poses):
        return result

    # Fast exact C++ re-audit (dirty_parts=() performs zero search, ~15 ms) preserving updated poses.
    trial: Optional[engine.SlimeResult] = None
    if engine._LIBRARY.is_file() or result.backend == "remote":
        try:
            audit_cfg = replace(
                config,
                seeds=(result.seed_used,),
                num_threads=1,
                enable_cg_alns=False,
                alns_budget_ms=0.0,
                verify=False,
            )
            trial = engine.solve_slime_incremental(
                spec, warm_poses=poses, dirty_parts=(), config=audit_cfg
            )
        except Exception:
            trial = None

    if trial is None:
        modules = {k: v for k, v in result.owner1.items() if v is not None}
        metrics = architectural_metrics(spec, poses, modules)
        cross = count_ratsnest_crossings(spec, poses, pad_lookup=pad_lookup)
        trial = replace(result, poses=poses, crossings=cross, metrics=metrics)

    rs_old = result.route_summary
    rs_new = trial.route_summary
    old_hpwl = result.metrics.get("weighted_hpwl_mm")
    new_hpwl = trial.metrics.get("weighted_hpwl_mm")
    hpwl_regressed = (
        old_hpwl is not None
        and new_hpwl is not None
        and new_hpwl > old_hpwl + 0.5
    )
    if (
        not trial.hard_ok
        or rs_new.unroutable_count > rs_old.unroutable_count
        or rs_new.overlap_cells > rs_old.overlap_cells
        or trial.crossings > result.crossings
        or hpwl_regressed
    ):
        return result

    bypass_ms = (time.perf_counter() - t0) * 1000.0
    merged_timings = dict(result.timings)
    merged_timings["bypass_ms"] = round(bypass_ms, 3)
    trial = replace(
        trial,
        alns_accepted=result.alns_accepted,
        runtime_ms=result.runtime_ms + bypass_ms,
        timings=merged_timings,
        backend=result.backend,
        fallback_reason=result.fallback_reason,
    )

    after_dists = {
        cap: _cap_rail_gnd_dists_mm(spec, trial.poses, pad_lookup, info)[0]
        for cap, info in assignments.items()
        if cap in before_dists
    }
    b_vals = list(before_dists.values())
    a_vals = [after_dists[c] for c in before_dists]
    if ctx is not None and hasattr(ctx, "notes"):
        ctx.notes.append(
            f"{source_name}: tightened {len(moved_caps)} bypass cap(s) "
            f"(max {max(b_vals):.2f}mm -> {max(a_vals):.2f}mm, "
            f"median {float(np.median(b_vals)):.2f}mm -> {float(np.median(a_vals)):.2f}mm)"
        )
    if ctx is not None:
        ctx._bypass_loop_guard_ran = True
    return trial


def post_solve(spec: BoardSpec, result: engine.SlimeResult, ctx) -> engine.SlimeResult:
    if getattr(ctx, "_bypass_loop_guard_ran", False):
        return result
    return tighten_bypass_loops(spec, result, ctx, trigger_dist_mm=2.0, target_dist_mm=2.0, source_name=NAME)


def rank_key(spec: BoardSpec, result: engine.SlimeResult):
    if spec is None or result is None or not result.poses:
        return None
    over, max_mm, mean_mm, count = bypass_loop_stats(spec, result.poses, threshold_mm=2.0)
    if count == 0:
        return None
    return (not result.hard_ok, over, round(max_mm, 3), round(mean_mm, 3))
