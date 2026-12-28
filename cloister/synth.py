"""Pin-directed Architectural Macro Compiler ('Circuit-Aware Soldier Ranks').

Synthesizes crisp, uniform-pitch, orientation-coherent rectilinear templates for each
functional module, automatically choosing cardinal IC orientations, pin-edge rank
assignments, monotone zero-crossing passive orderings, and 180-degree passive flips.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
import math
from typing import Dict, List, Optional, Sequence, Tuple

import shapely as sh
from shapely.affinity import translate

from cloister.model import (
    NM,
    BoardSpec,
    PartSpec,
    Pose,
    norm_angle,
    part_court_at,
    part_pad_xy_at,
    part_pads_at,
)


@dataclass(frozen=True)
class ModuleSpec:
    id: str
    anchor_ic: Optional[str]  # Primary IC ref, or None for a standalone passive/satellite bank
    members: Tuple[str, ...]
    # Rigidly coupled subsets (e.g. U1+L1 on CARTBOY where board-owned LX relief ties them)
    rigid_couples: Tuple[Tuple[str, ...], ...] = ()
    # Optional secondary ICs inside the same module
    secondary_ics: Tuple[str, ...] = ()
    role: str = ""


@dataclass
class MacroTemplate:
    module_id: str
    template_id: str
    style: str
    # Relative integer-nm poses anchored at template origin (0, 0) = bbox min corner!
    rel_poses: Dict[str, Pose]
    width_nm: int
    height_nm: int
    # Seed-relative reference offset (where origin sits when placed at seed)
    seed_origin_nm: Tuple[int, int]
    internal_wire_mm: float
    min_internal_gap_nm: int
    orientation_coherence: float
    pitch_rhythm_score: float
    # Precomputed union of courtyards at origin (0, 0) for ultra-fast collision checks
    rel_courts: Dict[str, sh.Geometry]
    rel_pads: List[Tuple[str, str, sh.Geometry]]  # (ref, net, poly)
    rel_fabs: Dict[str, sh.Geometry]
    # Non-convex tight sub-rectangles (IC core + each wrapped edge rank) so empty cloister corners stay open!
    sub_boxes_nm: Tuple[Tuple[int, int, int, int], ...] = ()
    wrap_score: float = 0.0


def _local_bbox_at_angle(part: PartSpec, ang_deg: float) -> Tuple[int, int, int, int]:
    """Courtyard bounding box centered around origin (0,0) when footprint is at (0,0,ang_deg)."""
    c = part_court_at(part, Pose(0, 0, ang_deg))
    x0, y0, x1, y1 = c.bounds
    return round(x0), round(y0), round(x1), round(y1)


def _best_two_pin_polarity(
    part: PartSpec,
    cx_nm: int,
    cy_nm: int,
    axis: str,  # 'H' (0 or 180) or 'V' (90 or 270)
    net_targets: Dict[str, Tuple[float, float]],
) -> float:
    """Choose 0 vs 180 (for H) or 90 vs 270 (for V) to face each pad toward its electrical target."""
    # First detect which cardinal angle actually makes the part wide (H) vs tall (V)
    b0 = _local_bbox_at_angle(part, 0.0)
    w0, h0 = b0[2] - b0[0], b0[3] - b0[1]
    if w0 >= h0:
        cand_angles = (0.0, 180.0) if axis == "H" else (90.0, 270.0)
    else:
        cand_angles = (90.0, 270.0) if axis == "H" else (0.0, 180.0)

    cand_angles = tuple(a for a in cand_angles if norm_angle(a) in {norm_angle(x) for x in part.allowed_angles})
    if not cand_angles:
        return norm_angle(part.ang0_deg)
    if not part.can_rotate:
        return norm_angle(part.ang0_deg)

    best_ang = cand_angles[0]
    best_score = math.inf
    for ang in cand_angles:
        pose = Pose(cx_nm, cy_nm, ang)
        score = 0.0
        for pd in part.pads:
            if pd.net in net_targets:
                tx, ty = net_targets[pd.net]
                px, py = part_pad_xy_at(part, pd, pose)
                # Signal/non-GND target weighted 3x higher than GND so signal always faces the IC
                w = 1.0 if pd.net == "GND" else 3.0
                score += w * math.hypot(px - tx, py - ty)
        if score < best_score - 1e-3:
            best_score = score
            best_ang = ang
    return best_ang


def _validate_and_pack_template(
    spec: BoardSpec,
    mod: ModuleSpec,
    template_id: str,
    style: str,
    abs_poses: Dict[str, Pose],
    sub_groups: Optional[List[List[str]]] = None,
    wrap_score: float = 0.0,
    per_edge_coherent: bool = False,
) -> Optional[MacroTemplate]:
    """Verify internal courtyard & copper clearance, normalize to (0,0) bbox origin, score."""
    members = mod.members
    courts = {r: part_court_at(spec.parts[r], abs_poses[r]) for r in members}
    # Check rigid couples
    for grp in mod.rigid_couples:
        if len(grp) < 2:
            continue
        p0 = spec.parts[grp[0]]
        q0 = abs_poses[grp[0]]
        dx0, dy0, da0 = q0.x_nm - p0.x0_nm, q0.y_nm - p0.y0_nm, norm_angle(q0.ang_deg - p0.ang0_deg)
        for r in grp[1:]:
            pr = spec.parts[r]
            qr = abs_poses[r]
            if (qr.x_nm - pr.x0_nm, qr.y_nm - pr.y0_nm, norm_angle(qr.ang_deg - pr.ang0_deg)) != (dx0, dy0, da0):
                return None

    # Check any moving rule zones owned by this module don't collide with non-owner members of the same module!
    for mr in spec.moving_rules:
        if set(mr.owners) <= set(members):
            o0 = mr.owners[0]
            dx = abs_poses[o0].x_nm - spec.parts[o0].x0_nm
            dy = abs_poses[o0].y_nm - spec.parts[o0].y0_nm
            mpoly = translate(mr.poly0, dx, dy)
            for r in members:
                if r not in mr.owners and mpoly.distance(courts[r]) < mr.gap_nm - 1:
                    return None

    # Internal courtyard minimum gap
    min_gap = 10**12
    for a, b in combinations(members, 2):
        d = round(courts[a].distance(courts[b]))
        if d < spec.gap_nm:
            return None
        if d < min_gap:
            min_gap = d
    if len(members) == 1:
        min_gap = spec.gap_nm

    # Internal foreign-net copper clearance
    pads_all: List[Tuple[str, str, sh.Geometry]] = []
    for r in members:
        for pd, _, _, pg in part_pads_at(spec.parts[r], abs_poses[r]):
            if not pg.is_empty:
                pads_all.append((r, pd.net, pg))
    for i in range(len(pads_all)):
        ra, na, ga = pads_all[i]
        for j in range(i + 1, len(pads_all)):
            rb, nb, gb = pads_all[j]
            if ra == rb or (na and na == nb):
                continue
            if ga.distance(gb) < spec.copper_gap_nm - 1:
                return None

    # Normalize to origin (0, 0) at tight AABB min corner
    ub = sh.union_all(list(courts.values())).bounds
    ox, oy = math.floor(ub[0]), math.floor(ub[1])
    width_nm = math.ceil(ub[2]) - ox
    height_nm = math.ceil(ub[3]) - oy

    rel_poses = {
        r: Pose(abs_poses[r].x_nm - ox, abs_poses[r].y_nm - oy, norm_angle(abs_poses[r].ang_deg))
        for r in members
    }
    rel_courts = {r: translate(courts[r], -ox, -oy) for r in members}
    rel_pads = [(r, net, translate(pg, -ox, -oy)) for r, net, pg in pads_all]
    rel_fabs = {}
    for r in members:
        p = spec.parts[r]
        if p.fab0 is not None and not p.fab0.is_empty:
            from cloister.model import part_fab_at
            fb = part_fab_at(p, abs_poses[r])
            if fb is not None:
                rel_fabs[r] = translate(fb, -ox, -oy)

    # Tight non-convex sub-rectangles for cloister/L/U packing (frees empty corners!)
    if sub_groups:
        sboxes = []
        for sg in sub_groups:
            if not sg:
                continue
            sb = sh.union_all([rel_courts[r] for r in sg]).bounds
            sboxes.append((math.floor(sb[0]), math.floor(sb[1]), math.ceil(sb[2]), math.ceil(sb[3])))
        sub_boxes_nm = tuple(sboxes) if sboxes else ((0, 0, width_nm, height_nm),)
    else:
        sub_boxes_nm = ((0, 0, width_nm, height_nm),)

    # Seed origin: where would origin sit at native seed?
    seed_courts = [spec.parts[r].court0 for r in members]
    sb = sh.union_all(seed_courts).bounds
    seed_origin = (math.floor(sb[0]), math.floor(sb[1]))

    # Internal weighted wirelength (weighted by net importance so critical local loops stay ultra-short!)
    mset = set(members)
    pad_lookup = {(r, pd.num): pd for r in members for pd in spec.parts[r].pads}
    internal_wire = 0.0
    for net in spec.nets:
        pts = []
        for r, pnum in net.pins:
            if r in mset and (r, pnum) in pad_lookup:
                pts.append(part_pad_xy_at(spec.parts[r], pad_lookup[(r, pnum)], rel_poses[r]))
        if len(pts) >= 2:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            w_mult = max(1.0, net.weight / 6.0)
            internal_wire += w_mult * (((max(xs) - min(xs)) + (max(ys) - min(ys))) / NM)

    # Orientation coherence: cloisters where every passive stands perpendicular to its IC edge are 100% coherent!
    if per_edge_coherent:
        coherence = 1.0
    else:
        two_pins = [r for r in members if spec.parts[r].is_two_pin]
        if two_pins:
            axes = [0 if norm_angle(rel_poses[r].ang_deg) in (0.0, 180.0) else 1 for r in two_pins]
            coherence = max(axes.count(0), axes.count(1)) / len(two_pins)
        else:
            coherence = 1.0

    # Pitch rhythm score: rewards breathable spacing up to 0.25 mm
    rhythm = min(1.0, min_gap / 250_000.0)

    return MacroTemplate(
        module_id=mod.id,
        template_id=template_id,
        style=style,
        rel_poses=rel_poses,
        width_nm=width_nm,
        height_nm=height_nm,
        seed_origin_nm=seed_origin,
        internal_wire_mm=internal_wire,
        min_internal_gap_nm=min_gap,
        orientation_coherence=coherence,
        pitch_rhythm_score=rhythm,
        rel_courts=rel_courts,
        rel_pads=rel_pads,
        rel_fabs=rel_fabs,
        sub_boxes_nm=sub_boxes_nm,
        wrap_score=wrap_score,
    )


def _pack_rank_line(
    spec: BoardSpec,
    refs: List[str],
    orientation_axis: str,  # 'H' (parts laid horizontally in a vertical column) or 'V' (parts vertical in a horizontal row)
    stack_dir: str,  # 'X' (horizontal row) or 'Y' (vertical column)
    gap_nm: int,
    net_targets: Dict[str, Tuple[float, float]],
    max_span_nm: Optional[int] = None,
) -> Dict[str, Pose]:
    """Place a list of parts in 1 or 2 crisp flush-aligned soldier ranks with uniform spacing."""
    if not refs:
        return {}
    # Determine local extents of each part at its aligned orientation
    items = []
    for r in refs:
        part = spec.parts[r]
        ang = _best_two_pin_polarity(part, 0, 0, orientation_axis, net_targets) if part.is_two_pin else (
            norm_angle(part.ang0_deg)
        )
        x0, y0, x1, y1 = _local_bbox_at_angle(part, ang)
        items.append((r, ang, x0, y0, x1, y1, x1 - x0, y1 - y0))

    # Split into rows/cols if exceeding max_span_nm
    tiers: List[List[tuple]] = [[]]
    cur_span = 0
    for it in items:
        dim = it[6] if stack_dir == "X" else it[7]
        if max_span_nm is not None and tiers[-1] and cur_span + gap_nm + dim > max_span_nm:
            tiers.append([it])
            cur_span = dim
        else:
            if tiers[-1]:
                cur_span += gap_nm
            tiers[-1].append(it)
            cur_span += dim

    poses: Dict[str, Pose] = {}
    perp_cursor = 0
    for tier in tiers:
        # Uniform pitch inside the tier: use max item dimension along stack_dir if parts are similar size!
        along_dims = [it[6] if stack_dir == "X" else it[7] for it in tier]
        perp_dims = [it[7] if stack_dir == "X" else it[6] for it in tier]
        max_perp = max(perp_dims)
        eff_gap = gap_nm
        # If parts are same package (within 15% width), use uniform center-to-center pitch!
        uniform = max(along_dims) <= 1.15 * min(along_dims)
        cell_along = max(along_dims)
        along_cursor = 0
        for it in tier:
            r, ang, x0, y0, x1, y1, w, h = it
            step = cell_along if uniform else (w if stack_dir == "X" else h)
            if stack_dir == "X":
                # Center inside uniform cell, align Y centerlines flush across the entire tier!
                cx = along_cursor + step // 2 - (x0 + x1) // 2
                cy = perp_cursor + max_perp // 2 - (y0 + y1) // 2
            else:
                cx = perp_cursor + max_perp // 2 - (x0 + x1) // 2
                cy = along_cursor + step // 2 - (y0 + y1) // 2
            # Re-check 180-deg polarity at exact placed coordinates
            if spec.parts[r].is_two_pin:
                ang = _best_two_pin_polarity(spec.parts[r], cx, cy, orientation_axis, net_targets)
            poses[r] = Pose(cx, cy, ang)
            along_cursor += step + eff_gap
        perp_cursor += max_perp + eff_gap
    return poses


def _ic_net_pin_map(spec: BoardSpec, ic_ref: str, ic_pose: Pose) -> Dict[str, List[Tuple[int, int]]]:
    part = spec.parts[ic_ref]
    by_net: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    for pd in part.pads:
        if pd.net:
            by_net[pd.net].append(part_pad_xy_at(part, pd, ic_pose))
    return by_net


def _synthesize_ic_anchored(
    spec: BoardSpec,
    mod: ModuleSpec,
    ic_ref: str,
    ic_ang: float,
    gap_nm: int,
    layout_mode: str,  # 'pin_halo', 'flank_E', 'flank_W', 'flank_N', 'flank_S', 'straddle_NS'
    ext_targets: Dict[str, Tuple[float, float]],
) -> Optional[MacroTemplate]:
    """Lay out an IC (plus any rigid partners) at (0,0,ic_ang) with pin-aligned soldier ranks."""
    ic_part = spec.parts[ic_ref]
    ic_pose = Pose(0, 0, ic_ang)
    abs_poses: Dict[str, Pose] = {ic_ref: ic_pose}

    # Place any rigid couple partners with exact native relative offset (only valid when ic_ang == ic_part.ang0_deg)
    coupled_refs = {ic_ref}
    for grp in mod.rigid_couples:
        if ic_ref in grp:
            if norm_angle(ic_ang) != norm_angle(ic_part.ang0_deg):
                return None
            for r in grp:
                if r == ic_ref:
                    continue
                pr = spec.parts[r]
                abs_poses[r] = Pose(pr.x0_nm - ic_part.x0_nm, pr.y0_nm - ic_part.y0_nm, norm_angle(pr.ang0_deg))
                coupled_refs.add(r)

    core_courts = [part_court_at(spec.parts[r], abs_poses[r]) for r in coupled_refs]
    cx0, cy0, cx1, cy1 = sh.union_all(core_courts).bounds
    ic_cx, ic_cy = (cx0 + cx1) / 2.0, (cy0 + cy1) / 2.0
    ic_w, ic_h = cx1 - cx0, cy1 - cy0

    # Collect target pad coordinates on the core IC(s)
    ic_nets: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    for r in coupled_refs:
        for nn, pts in _ic_net_pin_map(spec, r, abs_poses[r]).items():
            ic_nets[nn].extend(pts)

    net_targets: Dict[str, Tuple[float, float]] = {}
    for nn, pts in ic_nets.items():
        net_targets[nn] = (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
    # Add external targets for nets not on the IC
    for nn, xy in ext_targets.items():
        net_targets.setdefault(nn, xy)

    satellites = [r for r in mod.members if r not in coupled_refs]
    if not satellites:
        return _validate_and_pack_template(spec, mod, f"{mod.id}_{layout_mode}_{int(ic_ang)}_{gap_nm//1000}", layout_mode, abs_poses)

    # Sort secondary ICs first if any, and assign each satellite to an IC edge (N, S, E, W)
    sides: Dict[str, List[Tuple[float, str]]] = {"N": [], "S": [], "E": [], "W": []}

    for r in satellites:
        part = spec.parts[r]
        # Find best non-GND pin target on the IC; fallback to GND or external target
        sig_pts = []
        gnd_pts = []
        for pd in part.pads:
            if pd.net in ic_nets:
                if pd.net == "GND":
                    gnd_pts.extend(ic_nets[pd.net])
                else:
                    sig_pts.extend(ic_nets[pd.net])

        # Special straddle check: 2-pin part whose two nets sit on OPPOSITE X-edges of the IC!
        if layout_mode == "straddle_NS" and part.is_two_pin and sig_pts and gnd_pts:
            sx = sum(p[0] for p in sig_pts) / len(sig_pts)
            gx = sum(p[0] for p in gnd_pts) / len(gnd_pts)
            sy = sum(p[1] for p in sig_pts) / len(sig_pts)
            if (sx - ic_cx) * (gx - ic_cx) < 0:
                # Place horizontally along North or South edge bridging directly from signal pad to GND pad!
                side = "N" if sy <= ic_cy else "S"
                sides[side].append(((sx + gx) / 2.0, r))
                continue

        if layout_mode.startswith("flank_") or layout_mode.startswith("block_"):
            side = layout_mode.split("_")[1]
            pts = sig_pts or gnd_pts
            key = (sum(p[0] for p in pts) / len(pts)) if (pts and side in ("N", "S")) else (
                (sum(p[1] for p in pts) / len(pts)) if pts else 0.0
            )
            sides[side].append((key, r))
            continue

        pts = sig_pts or gnd_pts
        if pts:
            tx = sum(p[0] for p in pts) / len(pts)
            ty = sum(p[1] for p in pts) / len(pts)
            dx = (tx - ic_cx) / max(ic_w / 2.0, 1.0)
            dy = (ty - ic_cy) / max(ic_h / 2.0, 1.0)
            if abs(dx) >= abs(dy):
                side = "E" if dx >= 0 else "W"
                sides[side].append((ty, r))
            else:
                side = "S" if dy >= 0 else "N"
                sides[side].append((tx, r))
        else:
            # Secondary satellite (e.g. pullup on another satellite): put on least crowded side
            side = min(("S", "N", "E", "W"), key=lambda s: len(sides[s]))
            sides[side].append((0.0, r))

    # Place each side's soldier rank flush against the IC bounding box!
    # Keep track of placed rank extents so N/S and E/W corners never collide
    placed_boxes = [sh.box(cx0, cy0, cx1, cy1)]

    def place_side(side: str, ranked_refs: List[str]):
        if not ranked_refs:
            return
        if side in ("N", "S"):
            # Horizontal rank along X; parts stand vertically ('V') EXCEPT in straddle_NS mode where straddlers lie 'H'
            orient = "H" if layout_mode == "straddle_NS" else "V"
            if layout_mode.startswith("block_"):
                # Match the IC width (with slight room for a clean 3-4 part soldier bar!) so no wasted cross corners!
                span_cap = max(round(ic_w + 500_000), round(5.5 * NM))
            else:
                span_cap = max(round(ic_w + 2.5 * NM), round(7.0 * NM))
            sub = _pack_rank_line(spec, ranked_refs, orient, "X", gap_nm, net_targets, max_span_nm=span_cap)
        else:
            orient = "H"
            if layout_mode.startswith("block_"):
                span_cap = max(round(ic_h + 500_000), round(5.5 * NM))
            else:
                span_cap = max(round(ic_h + 2.5 * NM), round(7.0 * NM))
            sub = _pack_rank_line(spec, ranked_refs, orient, "Y", gap_nm, net_targets, max_span_nm=span_cap)
        sub_courts = [part_court_at(spec.parts[r], sub[r]) for r in ranked_refs]
        sx0, sy0, sx1, sy1 = sh.union_all(sub_courts).bounds
        sw, sh_ = sx1 - sx0, sy1 - sy0
        # Center along the IC edge
        if side == "N":
            tx = round(ic_cx - (sx0 + sx1) / 2.0)
            ty = round(cy0 - gap_nm - sy1)
        elif side == "S":
            tx = round(ic_cx - (sx0 + sx1) / 2.0)
            ty = round(cy1 + gap_nm - sy0)
        elif side == "W":
            tx = round(cx0 - gap_nm - sx1)
            ty = round(ic_cy - (sy0 + sy1) / 2.0)
        else:  # E
            tx = round(cx1 + gap_nm - sx0)
            ty = round(ic_cy - (sy0 + sy1) / 2.0)

        # Ensure zero collision with already-placed perpendicular ranks by pushing outward if needed
        for _ in range(8):
            cand_box = sh.box(sx0 + tx, sy0 + ty, sx1 + tx, sy1 + ty)
            hit = False
            for pb in placed_boxes:
                if cand_box.distance(pb) < gap_nm - 1:
                    hit = True
                    px0, py0, px1, py1 = pb.bounds
                    if side == "N":
                        ty = round(min(ty, py0 - gap_nm - sy1))
                    elif side == "S":
                        ty = round(max(ty, py1 + gap_nm - sy0))
                    elif side == "W":
                        tx = round(min(tx, px0 - gap_nm - sx1))
                    else:
                        tx = round(max(tx, px1 + gap_nm - sx0))
            if not hit:
                break

        # Apply offset & re-check 180-deg polarity at final coordinates; if any foreign pad is too close
        # to the core IC's pads, nudge the entire rank cleanly outward by the exact shortfall + 20 um.
        core_pads = [(r, pd.net, pg) for r in coupled_refs for pd, _, _, pg in part_pads_at(spec.parts[r], abs_poses[r]) if not pg.is_empty]
        for _ in range(6):
            cand_poses = {}
            for r in ranked_refs:
                p = sub[r]
                fx, fy = p.x_nm + tx, p.y_nm + ty
                orient = ("H" if layout_mode == "straddle_NS" else "V") if side in ("N", "S") else "H"
                ang = _best_two_pin_polarity(spec.parts[r], fx, fy, orient, net_targets) if spec.parts[r].is_two_pin else p.ang_deg
                cand_poses[r] = Pose(fx, fy, ang)
            shortfall = 0
            for r, rp in cand_poses.items():
                for pd, _, _, pg in part_pads_at(spec.parts[r], rp):
                    if pg.is_empty:
                        continue
                    for cr, cnet, cpg in core_pads:
                        if pd.net and cnet == pd.net:
                            continue
                        d = pg.distance(cpg)
                        if d < spec.copper_gap_nm:
                            shortfall = max(shortfall, math.ceil(spec.copper_gap_nm - d) + 20_000)
            if shortfall == 0:
                abs_poses.update(cand_poses)
                break
            if side == "N":
                ty -= shortfall
            elif side == "S":
                ty += shortfall
            elif side == "W":
                tx -= shortfall
            else:
                tx += shortfall
        else:
            abs_poses.update(cand_poses)
        placed_boxes.append(sh.box(sx0 + tx, sy0 + ty, sx1 + tx, sy1 + ty))

    # Place N & S first, then E & W; group non-two-pin parts (secondary ICs / RNs) at end so 2-pin soldiers stay uninterrupted!
    for s in ("N", "S", "E", "W"):
        ranked = [r for _, r in sorted(sides[s], key=lambda x: (0 if spec.parts[x[1]].is_two_pin else 1, x[0], x[1]))]
        place_side(s, ranked)

    tid = f"{mod.id}_{layout_mode}_{int(ic_ang)}_{gap_nm // 1000}"
    return _validate_and_pack_template(spec, mod, tid, layout_mode, abs_poses)


def _synthesize_ic_square_grid(
    spec: BoardSpec,
    mod: ModuleSpec,
    ic_ref: str,
    ic_ang: float,
    gap_nm: int,
    flank_side: str,  # 'E', 'W', 'N', 'S'
    ext_targets: Dict[str, Tuple[float, float]],
) -> Optional[MacroTemplate]:
    """Synthesize a compact, near-square architectural macro: IC flush alongside a balanced 2D soldier matrix!

    Eliminates 13x4 mm planks and empty '+' cross corners: fills the rectangle beside the IC cleanly
    so even 7-9 part modules fit effortlessly in ~7x7 mm bays with 100% aligned passive ranks.
    """
    ic_part = spec.parts[ic_ref]
    ic_pose = Pose(0, 0, ic_ang)
    abs_poses: Dict[str, Pose] = {ic_ref: ic_pose}
    coupled_refs = {ic_ref}
    for grp in mod.rigid_couples:
        if ic_ref in grp:
            if norm_angle(ic_ang) != norm_angle(ic_part.ang0_deg):
                return None
            for r in grp:
                if r != ic_ref:
                    pr = spec.parts[r]
                    abs_poses[r] = Pose(pr.x0_nm - ic_part.x0_nm, pr.y0_nm - ic_part.y0_nm, norm_angle(pr.ang0_deg))
                    coupled_refs.add(r)

    core_courts = [part_court_at(spec.parts[r], abs_poses[r]) for r in coupled_refs]
    cx0, cy0, cx1, cy1 = sh.union_all(core_courts).bounds
    ic_cx, ic_cy = (cx0 + cx1) / 2.0, (cy0 + cy1) / 2.0
    ic_w, ic_h = cx1 - cx0, cy1 - cy0

    ic_nets: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    for r in coupled_refs:
        for nn, pts in _ic_net_pin_map(spec, r, abs_poses[r]).items():
            ic_nets[nn].extend(pts)
    net_targets = {nn: (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)) for nn, pts in ic_nets.items()}
    for nn, xy in ext_targets.items():
        net_targets.setdefault(nn, xy)

    sats = [r for r in mod.members if r not in coupled_refs]
    if not sats:
        return None
    # Sort satellites by their target pin coordinate along the shared IC edge (zero-crossing!)
    def sort_key(r: str):
        pts = [pt for pd in spec.parts[r].pads if pd.net in ic_nets and pd.net != "GND" for pt in ic_nets[pd.net]]
        if not pts:
            pts = [pt for pd in spec.parts[r].pads if pd.net in ic_nets for pt in ic_nets[pd.net]]
        coord = (sum(p[0] for p in pts) / len(pts)) if (pts and flank_side in ("N", "S")) else (
            (sum(p[1] for p in pts) / len(pts)) if pts else 0.0
        )
        return (0 if spec.parts[r].is_two_pin else 1, coord, r)

    sats.sort(key=sort_key)
    # Choose balanced matrix span so total macro stays close to square!
    # Estimate total satellite area -> target flank span = max(ic_edge, sqrt(sat_area * 1.4))
    sat_area = sum(spec.parts[r].court0.area for r in sats)
    target_span = round(max(ic_w if flank_side in ("N", "S") else ic_h, math.sqrt(sat_area * 1.65)))
    orient = "V" if flank_side in ("N", "S") else "H"
    stack = "X" if flank_side in ("N", "S") else "Y"
    sub = _pack_rank_line(spec, sats, orient, stack, gap_nm, net_targets, max_span_nm=target_span)
    sub_courts = [part_court_at(spec.parts[r], sub[r]) for r in sats]
    sx0, sy0, sx1, sy1 = sh.union_all(sub_courts).bounds

    if flank_side == "N":
        tx, ty = round(ic_cx - (sx0 + sx1) / 2.0), round(cy0 - gap_nm - sy1)
    elif flank_side == "S":
        tx, ty = round(ic_cx - (sx0 + sx1) / 2.0), round(cy1 + gap_nm - sy0)
    elif flank_side == "W":
        tx, ty = round(cx0 - gap_nm - sx1), round(ic_cy - (sy0 + sy1) / 2.0)
    else:
        tx, ty = round(cx1 + gap_nm - sx0), round(ic_cy - (sy0 + sy1) / 2.0)

    # Copper-safe outward nudge if core IC pads sit near courtyard edge
    core_pads = [(r, pd.net, pg) for r in coupled_refs for pd, _, _, pg in part_pads_at(spec.parts[r], abs_poses[r]) if not pg.is_empty]
    for _ in range(5):
        cand = {}
        for r in sats:
            p = sub[r]
            fx, fy = p.x_nm + tx, p.y_nm + ty
            ang = _best_two_pin_polarity(spec.parts[r], fx, fy, orient, net_targets) if spec.parts[r].is_two_pin else p.ang_deg
            cand[r] = Pose(fx, fy, ang)
        shortfall = 0
        for r, rp in cand.items():
            for pd, _, _, pg in part_pads_at(spec.parts[r], rp):
                if pg.is_empty:
                    continue
                for _, cnet, cpg in core_pads:
                    if pd.net and cnet == pd.net:
                        continue
                    d = pg.distance(cpg)
                    if d < spec.copper_gap_nm:
                        shortfall = max(shortfall, math.ceil(spec.copper_gap_nm - d) + 20_000)
        if shortfall == 0:
            abs_poses.update(cand)
            break
        if flank_side == "N":
            ty -= shortfall
        elif flank_side == "S":
            ty += shortfall
        elif flank_side == "W":
            tx -= shortfall
        else:
            tx += shortfall
    else:
        abs_poses.update(cand)

    return _validate_and_pack_template(spec, mod, f"{mod.id}_sq_{flank_side}_{int(ic_ang)}_{gap_nm//1000}", f"sq_{flank_side}", abs_poses)


def _synthesize_ic_cloister(
    spec: BoardSpec,
    mod: ModuleSpec,
    ic_ref: str,
    ic_ang: float,
    gap_nm: int,
    allowed_edges: Tuple[str, ...],
    style_name: str,
    ext_targets: Dict[str, Tuple[float, float]],
) -> Optional[MacroTemplate]:
    """Synthesize a true architectural Pin-Colonnade / Cloister wrapping around an IC's edges!

    Distributes satellites across `allowed_edges` (4-side peristyle, 3-side U-cloister leaving an
    open signal escape edge, or 2-side L/parallel cloister) according to actual per-pin affinity
    and balanced edge capacity, with every passive standing perpendicular to its IC edge (comb-rank)
    and tight non-convex `sub_boxes_nm` so the 4 chamfered corners stay free for neighboring blocks!
    """
    ic_part = spec.parts[ic_ref]
    ic_pose = Pose(0, 0, ic_ang)
    abs_poses: Dict[str, Pose] = {ic_ref: ic_pose}
    coupled_refs = [ic_ref]
    for grp in mod.rigid_couples:
        if ic_ref in grp:
            if norm_angle(ic_ang) != norm_angle(ic_part.ang0_deg):
                return None
            for r in grp:
                if r != ic_ref:
                    pr = spec.parts[r]
                    abs_poses[r] = Pose(pr.x0_nm - ic_part.x0_nm, pr.y0_nm - ic_part.y0_nm, norm_angle(pr.ang0_deg))
                    coupled_refs.append(r)

    coupled_set = set(coupled_refs)
    # Use the anchor IC's own body box for tight edge hugging (and check coupled partners separately!)
    ic_court = part_court_at(ic_part, ic_pose)
    ux0, uy0, ux1, uy1 = ic_court.bounds
    ic_cx, ic_cy = (ux0 + ux1) / 2.0, (uy0 + uy1) / 2.0
    ic_w, ic_h = ux1 - ux0, uy1 - uy0

    # Collect exact per-pin coordinates on the anchor IC (both general nets AND explicit Tier-1 local pair nets!)
    ic_pad_xy = {pd.num: part_pad_xy_at(ic_part, pd, ic_pose) for pd in ic_part.pads}
    ic_nets = _ic_net_pin_map(spec, ic_ref, ic_pose)
    net_targets = {nn: (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)) for nn, pts in ic_nets.items()}
    for nn, xy in ext_targets.items():
        net_targets.setdefault(nn, xy)

    # Map each satellite directly to its explicit Tier-1 connected IC pin(s) if any!
    sat_pin_targets: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    sats = [r for r in mod.members if r not in coupled_set]
    if not sats:
        return None
    sat_set = set(sats)
    for net in spec.nets:
        ic_hits = [ic_pad_xy[pnum] for r, pnum in net.pins if r == ic_ref and pnum in ic_pad_xy]
        if not ic_hits:
            continue
        for r, _ in net.pins:
            if r in sat_set:
                # Explicit local pairs (2-pin nets!) have exact 1-to-1 pin assignment — weight 3x!
                if len(net.pins) <= 3:
                    sat_pin_targets[r].extend(ic_hits * 3)
                elif net.name != "GND":
                    sat_pin_targets[r].extend(ic_hits)

    # Also compute per-edge capacity (keep each colonnade edge flush within IC body span + 0.8 mm!)
    edge_cap = {
        "N": max(round(ic_w + 800_000), round(4.2 * NM)),
        "S": max(round(ic_w + 800_000), round(4.2 * NM)),
        "E": max(round(ic_h + 800_000), round(4.2 * NM)),
        "W": max(round(ic_h + 800_000), round(4.2 * NM)),
    }
    # If rigid coupled partners (e.g. L1, C3, C4 on CARTBOY) sit on an edge, reduce its remaining span!
    coupled_courts = [part_court_at(spec.parts[r], abs_poses[r]) for r in coupled_refs]
    extra_coupled = [part_court_at(spec.parts[r], abs_poses[r]) for r in coupled_refs if r != ic_ref]
    edge_used = {s: 0 for s in ("N", "S", "E", "W")}
    for ec in extra_coupled:
        ebx0, eby0, ebx1, eby1 = ec.bounds
        if eby0 >= uy1 - 500_000:
            edge_used["S"] += round(ebx1 - ebx0) + gap_nm
        elif eby1 <= uy0 + 500_000:
            edge_used["N"] += round(ebx1 - ebx0) + gap_nm
        elif ebx0 >= ux1 - 500_000:
            edge_used["E"] += round(eby1 - eby0) + gap_nm
        elif ebx1 <= ux0 + 500_000:
            edge_used["W"] += round(eby1 - eby0) + gap_nm

    def sat_along_width(r: str, side: str) -> int:
        p = spec.parts[r]
        b0 = _local_bbox_at_angle(p, 0.0)
        w0, h0 = b0[2] - b0[0], b0[3] - b0[1]
        if p.is_two_pin and p.can_rotate:
            # Perpendicular to edge -> narrow dimension runs along edge!
            return min(w0, h0)
        return w0 if side in ("N", "S") else h0

    # Assign each satellite to its best allowed edge considering both pin affinity AND balanced perimeter capacity!
    sides: Dict[str, List[Tuple[float, str]]] = {s: [] for s in allowed_edges}
    # Order satellites with strongest explicit pin targets first so they claim their exact pin edge!
    def pin_specificity(r: str) -> Tuple[int, str]:
        return (-len(sat_pin_targets[r]), r)

    for r in sorted(sats, key=pin_specificity):
        pts = sat_pin_targets[r]
        if pts:
            tx = sum(p[0] for p in pts) / len(pts)
            ty = sum(p[1] for p in pts) / len(pts)
            edge_centers = {
                "N": (ic_cx, uy0),
                "S": (ic_cx, uy1),
                "E": (ux1, ic_cy),
                "W": (ux0, ic_cy),
            }
            # Score every allowed edge: pin proximity + overflow penalty if edge already full!
            def edge_cost(s: str) -> float:
                ex, ey = edge_centers[s]
                d_mm = math.hypot(tx - ex, ty - ey) / NM
                w_item = sat_along_width(r, s)
                overflow = max(0, edge_used[s] + w_item - edge_cap[s]) / NM
                # Gentle balance bonus so caps wrap symmetrically around all allowed edges
                fill_frac = edge_used[s] / max(edge_cap[s], 1)
                return d_mm + 4.5 * overflow + 1.2 * fill_frac
            best_s = min(allowed_edges, key=edge_cost)
            coord = tx if best_s in ("N", "S") else ty
        else:
            best_s = min(allowed_edges, key=lambda s: edge_used[s] / max(edge_cap[s], 1))
            coord = 0.0
        sides[best_s].append((coord, r))
        edge_used[best_s] += sat_along_width(r, best_s) + gap_nm

    # Require genuine multi-edge wrapping for multi-edge cloisters!
    occupied_edges = [s for s in allowed_edges if sides[s]]
    if len(allowed_edges) >= 3 and len(occupied_edges) < min(3, len(sats)):
        return None
    if len(allowed_edges) == 2 and len(occupied_edges) < min(2, len(sats)):
        return None

    # Place each edge's crisp comb-rank directly against the IC body (respecting any coupled partners & moving rules!)
    placed_polys = list(coupled_courts)
    for mr in spec.moving_rules:
        if set(mr.owners) <= coupled_set:
            placed_polys.append(mr.poly0.buffer(mr.gap_nm))
    core_pads = [(r, pd.net, pg) for r in coupled_refs for pd, _, _, pg in part_pads_at(spec.parts[r], abs_poses[r]) if not pg.is_empty]
    sub_groups: List[List[str]] = [list(coupled_refs)]

    for side in allowed_edges:
        ranked = [r for _, r in sorted(sides[side], key=lambda x: (0 if spec.parts[x[1]].is_two_pin else 1, x[0], x[1]))]
        if not ranked:
            continue
        orient = "V" if side in ("N", "S") else "H"
        stack = "X" if side in ("N", "S") else "Y"
        sub = _pack_rank_line(spec, ranked, orient, stack, gap_nm, net_targets, max_span_nm=edge_cap[side])
        sub_courts = [part_court_at(spec.parts[r], sub[r]) for r in ranked]
        sx0, sy0, sx1, sy1 = sh.union_all(sub_courts).bounds

        # Center rank flush along the IC's own edge!
        if side == "N":
            tx, ty = round(ic_cx - (sx0 + sx1) / 2.0), round(uy0 - gap_nm - sy1)
        elif side == "S":
            tx, ty = round(ic_cx - (sx0 + sx1) / 2.0), round(uy1 + gap_nm - sy0)
        elif side == "W":
            tx, ty = round(ux0 - gap_nm - sx1), round(ic_cy - (sy0 + sy1) / 2.0)
        else:
            tx, ty = round(ux1 + gap_nm - sx0), round(ic_cy - (sy0 + sy1) / 2.0)

        # Nudge outward cleanly if touching coupled partners (like L1/C3/C4 on South) or copper pads!
        for _ in range(8):
            cand = {}
            for r in ranked:
                p = sub[r]
                fx, fy = p.x_nm + tx, p.y_nm + ty
                ang = _best_two_pin_polarity(spec.parts[r], fx, fy, orient, net_targets) if spec.parts[r].is_two_pin else p.ang_deg
                cand[r] = Pose(fx, fy, ang)
            shortfall = 0
            for r, rp in cand.items():
                rc = part_court_at(spec.parts[r], rp)
                for pp in placed_polys:
                    d = rc.distance(pp)
                    if d < gap_nm - 1:
                        # Compute exact push distance along side normal
                        pb = pp.bounds
                        rb = rc.bounds
                        if side == "N":
                            shortfall = max(shortfall, math.ceil(rb[3] - pb[1]) + gap_nm + 10_000)
                        elif side == "S":
                            shortfall = max(shortfall, math.ceil(pb[3] - rb[1]) + gap_nm + 10_000)
                        elif side == "W":
                            shortfall = max(shortfall, math.ceil(rb[2] - pb[0]) + gap_nm + 10_000)
                        else:
                            shortfall = max(shortfall, math.ceil(pb[2] - rb[0]) + gap_nm + 10_000)
                for pd, _, _, pg in part_pads_at(spec.parts[r], rp):
                    if pg.is_empty:
                        continue
                    for _, cnet, cpg in core_pads:
                        if pd.net and cnet == pd.net:
                            continue
                        d = pg.distance(cpg)
                        if d < spec.copper_gap_nm:
                            shortfall = max(shortfall, math.ceil(spec.copper_gap_nm - d) + 20_000)
            if shortfall == 0:
                abs_poses.update(cand)
                break
            if side == "N":
                ty -= shortfall
            elif side == "S":
                ty += shortfall
            elif side == "W":
                tx -= shortfall
            else:
                tx += shortfall
        else:
            abs_poses.update(cand)
        placed_polys.extend(part_court_at(spec.parts[r], abs_poses[r]) for r in ranked)
        sub_groups.append(ranked)

    w_score = 1.0 if len(occupied_edges) >= 3 else (0.75 if len(occupied_edges) == 2 else 0.3)
    tid = f"{mod.id}_{style_name}_{int(ic_ang)}_{gap_nm // 1000}"
    return _validate_and_pack_template(
        spec, mod, tid, style_name, abs_poses,
        sub_groups=sub_groups, wrap_score=w_score, per_edge_coherent=True,
    )


def synthesize_macro_templates(
    spec: BoardSpec,
    mod: ModuleSpec,
    ext_targets: Optional[Dict[str, Tuple[float, float]]] = None,
) -> List[MacroTemplate]:
    """Generate a rich family of crisp architectural templates for any functional module."""
    ext_targets = ext_targets or {}
    templates: List[MacroTemplate] = []
    seen_sigs = set()

    def add_if_valid(tpl: Optional[MacroTemplate]):
        if tpl is None:
            return
        sig = tuple((r, tpl.rel_poses[r].x_nm, tpl.rel_poses[r].y_nm, tpl.rel_poses[r].ang_deg) for r in mod.members)
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            templates.append(tpl)

    # 1. Always include exact native/seed relative layout (if internally legal!)
    seed_poses = {r: Pose(spec.parts[r].x0_nm, spec.parts[r].y0_nm, spec.parts[r].ang0_deg) for r in mod.members}
    add_if_valid(_validate_and_pack_template(spec, mod, f"{mod.id}_native", "native", seed_poses))

    # 2. Single-member module: cardinal rotations
    if len(mod.members) == 1:
        r = mod.members[0]
        p = spec.parts[r]
        angs = p.allowed_angles if p.can_rotate else (norm_angle(p.ang0_deg),)
        for a in angs:
            add_if_valid(_validate_and_pack_template(spec, mod, f"{mod.id}_rot_{int(a)}", "single", {r: Pose(0, 0, a)}))
        return templates

    # 3. IC-anchored module
    if mod.anchor_ic is not None and mod.anchor_ic in mod.members:
        ic = spec.parts[mod.anchor_ic]
        in_rigid = any(mod.anchor_ic in g and len(g) > 1 for g in mod.rigid_couples)
        ic_angles = (norm_angle(ic.ang0_deg),) if (not ic.can_rotate or in_rigid) else tuple(dict.fromkeys(norm_angle(a) for a in ic.allowed_angles))

        for ang in ic_angles:
            for gap_nm in (180_000, 100_000):
                # True multi-edge architectural cloisters (4-side peristyle, 3-side U-wraps, 2-side L-wraps!)
                add_if_valid(_synthesize_ic_cloister(spec, mod, mod.anchor_ic, ang, gap_nm, ("N", "S", "E", "W"), "cloister_4", ext_targets))
                for open_s, edges in (
                    ("cloister_3noW", ("N", "S", "E")),
                    ("cloister_3noE", ("N", "S", "W")),
                    ("cloister_3noN", ("S", "E", "W")),
                    ("cloister_3noS", ("N", "E", "W")),
                ):
                    add_if_valid(_synthesize_ic_cloister(spec, mod, mod.anchor_ic, ang, gap_nm, edges, open_s, ext_targets))
                for name2, edges in (
                    ("cloister_2NE", ("N", "E")),
                    ("cloister_2NW", ("N", "W")),
                    ("cloister_2SE", ("S", "E")),
                    ("cloister_2SW", ("S", "W")),
                    ("cloister_2NS", ("N", "S")),
                    ("cloister_2EW", ("E", "W")),
                ):
                    add_if_valid(_synthesize_ic_cloister(spec, mod, mod.anchor_ic, ang, gap_nm, edges, name2, ext_targets))
                for fs in ("E", "W", "N", "S"):
                    add_if_valid(_synthesize_ic_square_grid(spec, mod, mod.anchor_ic, ang, gap_nm, fs, ext_targets))
                for mode in ("straddle_NS", "pin_halo"):
                    add_if_valid(_synthesize_ic_anchored(spec, mod, mod.anchor_ic, ang, gap_nm, mode, ext_targets))

        # Also try clean 180-deg polarity-fixed native template (keeps native relative positions, flips backwards 2-pin passives)
        ic_pose = seed_poses[mod.anchor_ic]
        ic_nets = _ic_net_pin_map(spec, mod.anchor_ic, ic_pose)
        nt = {nn: (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)) for nn, pts in ic_nets.items()}
        pol_poses = dict(seed_poses)
        for r in mod.members:
            if r != mod.anchor_ic and spec.parts[r].is_two_pin and spec.parts[r].can_rotate:
                p = spec.parts[r]
                b = _local_bbox_at_angle(p, p.ang0_deg)
                axis = "H" if (b[2] - b[0]) >= (b[3] - b[1]) else "V"
                new_a = _best_two_pin_polarity(p, p.x0_nm, p.y0_nm, axis, nt)
                pol_poses[r] = Pose(p.x0_nm, p.y0_nm, new_a)
        add_if_valid(_validate_and_pack_template(spec, mod, f"{mod.id}_native_pol", "native_pol", pol_poses))
        return templates

    # 4. Standalone passive / satellite bank module (e.g. ESD clamps, RGB ballasts, mic support, bulk cap column)
    # Sort members by external net target coordinate for zero-crossing order
    def member_key(r: str, coord: int) -> float:
        vals = []
        for pd in spec.parts[r].pads:
            if pd.net in ext_targets and pd.net != "GND":
                vals.append(ext_targets[pd.net][coord])
        return sum(vals) / len(vals) if vals else (spec.parts[r].x0_nm if coord == 0 else spec.parts[r].y0_nm)

    by_x = sorted(mod.members, key=lambda r: (member_key(r, 0), r))
    by_y = sorted(mod.members, key=lambda r: (member_key(r, 1), r))

    for gap_nm in (180_000, 100_000):
        # Horizontal soldier row (vertical parts || || ||) — iconic architectural rank!
        add_if_valid(_validate_and_pack_template(
            spec, mod, f"{mod.id}_rowV_{gap_nm//1000}", "row_soldier",
            _pack_rank_line(spec, by_x, "V", "X", gap_nm, ext_targets),
        ))
        # Vertical soldier column (horizontal parts = = = stacked vertically!)
        add_if_valid(_validate_and_pack_template(
            spec, mod, f"{mod.id}_colH_{gap_nm//1000}", "col_soldier",
            _pack_rank_line(spec, by_y, "H", "Y", gap_nm, ext_targets),
        ))
        # 2-row / 2-col crisp rectangular matrices for banks >= 4 parts (compact & geometric!)
        if len(mod.members) >= 4:
            half = max(2, (len(mod.members) + 1) // 2)
            # Compute actual narrow-side width of each part for crisp 2-row/2-col wrap
            narrow_v = sorted(_local_bbox_at_angle(spec.parts[r], 90.0) for r in by_x)
            w_avg_v = sum(min(b[2] - b[0], b[3] - b[1]) for b in narrow_v) / len(narrow_v)
            cap = round(half * w_avg_v + (half - 1) * gap_nm + 150_000)
            add_if_valid(_validate_and_pack_template(
                spec, mod, f"{mod.id}_mat2V_{gap_nm//1000}", "matrix_2row",
                _pack_rank_line(spec, by_x, "V", "X", gap_nm, ext_targets, max_span_nm=cap),
            ))
            add_if_valid(_validate_and_pack_template(
                spec, mod, f"{mod.id}_mat2H_{gap_nm//1000}", "matrix_2col",
                _pack_rank_line(spec, by_y, "H", "Y", gap_nm, ext_targets, max_span_nm=cap),
            ))
        # For tiny banks (<= 3 parts), also include clean compact inline bar as an option
        if len(mod.members) <= 3:
            add_if_valid(_validate_and_pack_template(
                spec, mod, f"{mod.id}_rowH_{gap_nm//1000}", "row_flat",
                _pack_rank_line(spec, by_x, "H", "X", gap_nm, ext_targets),
            ))
            add_if_valid(_validate_and_pack_template(
                spec, mod, f"{mod.id}_colV_{gap_nm//1000}", "col_tall",
                _pack_rank_line(spec, by_y, "V", "Y", gap_nm, ext_targets),
            ))

    return templates
