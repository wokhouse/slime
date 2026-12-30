"""Exact Shapely octilinear (0/45/90-degree) mitering and mid-line jog-pushing straightener."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import shapely as sh

from slime.config import DEFAULT_MARGINS
from slime.nets import is_ground_net
from slime.route.extract import ExtractedBoard, effective_via_clearance_mm


TrackSeg = Tuple[str, int, float, Tuple[float, float], Tuple[float, float]]
ViaPt = Tuple[str, float, float]
RulePolysArg = Union[Sequence[sh.Geometry], Mapping[int, Sequence[sh.Geometry]]]


@dataclass
class _Chain:
    net: str
    layer: int
    width: float
    pts: List[Tuple[float, float]]


def _is_octilinear(dx: float, dy: float, tol_deg: float = 0.05) -> bool:
    if math.hypot(dx, dy) < 1e-5:
        return True
    ang = abs(math.degrees(math.atan2(dy, dx))) % 45.0
    return min(ang, 45.0 - ang) <= tol_deg


def audit_octilinear_angles(tracks: Sequence[TrackSeg], tol_deg: float = 0.05) -> Tuple[int, float]:
    """Return (non_octilinear_count, max_error_deg) against exact 0/45/90-degree increments."""
    non_oct = 0
    max_err = 0.0
    for _, _, _, u, v in tracks:
        dx, dy = v[0] - u[0], v[1] - u[1]
        if math.hypot(dx, dy) < 1e-4:
            continue
        ang = abs(math.degrees(math.atan2(dy, dx))) % 45.0
        err = min(ang, 45.0 - ang)
        if err > max_err:
            max_err = err
        if err > tol_deg:
            non_oct += 1
    return non_oct, max_err


def _pt_key(p: Tuple[float, float]) -> Tuple[int, int]:
    return (round(p[0] * 1000), round(p[1] * 1000))


def _resolve_rule_geoms_by_layer(
    eb: ExtractedBoard,
    rule_polys: RulePolysArg,
) -> Dict[int, List[sh.Geometry]]:
    n_layers = len(eb.route_layers)
    out: Dict[int, List[sh.Geometry]] = {li: [] for li in range(n_layers)}
    if isinstance(rule_polys, Mapping):
        for li in range(n_layers):
            out[li] = [g for g in rule_polys.get(li, ()) if g is not None and not g.is_empty]
        return out
    if rule_polys:
        shared = [g for g in rule_polys if g is not None and not g.is_empty]
        for li in range(n_layers):
            out[li] = list(shared)
        return out
    for li in range(n_layers):
        out[li] = [g for g in eb.keep_tracks.get(li, ()) if g is not None and not g.is_empty]
    return out


def enforce_octilinear_tracks(
    eb: ExtractedBoard,
    tracks: Sequence[TrackSeg],
    vias: Sequence[ViaPt] = (),
    rule_polys: RulePolysArg = (),
    *,
    tol_deg: float = 0.05,
    extra_tracks: Sequence[TrackSeg] = (),
    extra_vias: Sequence[ViaPt] = (),
    extra_cu_geoms: Sequence[Tuple[str, int, sh.Geometry]] = (),
    extra_via_specs: Sequence[Tuple[str, float, float, float, float, Optional[Set[int]]]] = (),
) -> Tuple[List[TrackSeg], int]:
    """Convert any off-grid segment (e.g. rotated or fractional pad escape stub) into two exact
    0/45/90-degree legs, accepting a miter ONLY when edge-contained with nonnegative clearance
    against current geometry (including earlier replacements in this pass).
    """
    n_layers = len(eb.route_layers)
    clr_mm = eb.clearance_um / 1000.0
    hole_clr_mm = max(eb.hole_clr_um, eb.clearance_um) / 1000.0
    edge_clr_mm = eb.edge_clr_um / 1000.0
    via_r_mm = eb.via_od_um / 2000.0
    via_eff_clr_mm = effective_via_clearance_mm(eb, clr_mm=clr_mm, hole_clr_mm=hole_clr_mm)

    # Per-layer spatial obstacle list: (owner_net_or_empty, required_clr_mm, half_width_mm, geom)
    obs_by_layer: Dict[int, List[Tuple[str, float, float, sh.Geometry]]] = {li: [] for li in range(n_layers)}
    rule_by_layer = _resolve_rule_geoms_by_layer(eb, rule_polys)
    hole_geoms = [h for h in eb.holes if h is not None and not h.is_empty]
    slot_geoms = [s for s in eb.slot_holes if s is not None and not s.is_empty]
    use_slot_clr = bool(slot_geoms and eb.slot_clr_mm > hole_clr_mm)

    for li in range(n_layers):
        lst = obs_by_layer[li]
        for hg in hole_geoms:
            lst.append(("", hole_clr_mm, 0.0, hg))
        if use_slot_clr and eb.route_layers[li].startswith("In"):
            for sg in slot_geoms:
                lst.append(("", eb.slot_clr_mm, 0.0, sg))
        for kg in rule_by_layer[li]:
            lst.append(("", DEFAULT_MARGINS.straighten_cushion_mm, 0.0, kg))

    for pad in eb.pads.values():
        p_clr = max(clr_mm, pad.clearance_mm)
        for li, pg in pad.cu_polys.items():
            if li in obs_by_layer and pg is not None and not pg.is_empty:
                obs_by_layer[li].append((pad.net, p_clr, 0.0, pg))

    for vnet, vx, vy in vias:
        vg = sh.Point(vx, vy).buffer(via_r_mm, quad_segs=8)
        for li in range(n_layers):
            obs_by_layer[li].append((vnet, via_eff_clr_mm, 0.0, vg))
    for vnet, vx, vy in extra_vias:
        vg = sh.Point(vx, vy).buffer(via_r_mm, quad_segs=8)
        for li in range(n_layers):
            obs_by_layer[li].append((vnet, via_eff_clr_mm, 0.0, vg))
    for vnet, vx, vy, v_od, v_drill, v_lays in extra_via_specs:
        vr_i = max(via_r_mm, 0.5 * v_od)
        veff_i = max(clr_mm, hole_clr_mm + 0.5 * v_drill - vr_i)
        vg = sh.Point(vx, vy).buffer(vr_i, quad_segs=8)
        for li in range(n_layers):
            if v_lays is None or li in v_lays:
                obs_by_layer[li].append((vnet, veff_i, 0.0, vg))

    for nn, li, w, u, v in extra_tracks:
        if li in obs_by_layer and math.hypot(v[0] - u[0], v[1] - u[1]) >= 1e-5:
            obs_by_layer[li].append((nn, clr_mm, 0.5 * w, sh.LineString([u, v])))
    for nn, li, geom in extra_cu_geoms:
        if li in obs_by_layer and geom is not None and not geom.is_empty:
            obs_by_layer[li].append((nn, clr_mm, 0.0, geom))

    track_obs_pos: Dict[int, Tuple[int, int]] = {}
    for idx_t, (nn, li, w, u, v) in enumerate(tracks):
        if li in obs_by_layer and math.hypot(v[0] - u[0], v[1] - u[1]) >= 1e-5:
            track_obs_pos[idx_t] = (li, len(obs_by_layer[li]))
            obs_by_layer[li].append((nn, clr_mm, 0.5 * w, sh.LineString([u, v])))

    obs_trees: Dict[int, Optional[sh.STRtree]] = {}
    max_obs_pad: Dict[int, float] = {}
    for li, lst in obs_by_layer.items():
        obs_trees[li] = sh.STRtree([x[3] for x in lst]) if lst else None
        max_obs_pad[li] = max((x[1] + x[2] for x in lst), default=clr_mm)

    superseded_obs: Dict[int, Set[int]] = {li: set() for li in range(n_layers)}
    recent_obs: Dict[int, List[Tuple[str, float, float, sh.Geometry]]] = {li: [] for li in range(n_layers)}
    edge_inset_cache: Dict[float, sh.Geometry] = {}

    def score_elbow(
        nn: str,
        li: int,
        hw: float,
        cand_pts: List[Tuple[float, float]],
        own_obs_qi: Optional[int],
    ) -> Tuple[int, float]:
        line = sh.LineString(cand_pts)
        key_hw = round(hw, 4)
        if key_hw not in edge_inset_cache:
            edge_inset_cache[key_hw] = eb.board_poly.buffer(-(edge_clr_mm + hw))
        edge_ok = 1 if edge_inset_cache[key_hw].covers(line) else 0
        min_margin = 10.0
        tree = obs_trees.get(li)
        sup_li = superseded_obs.get(li, set())
        if tree is not None:
            lst = obs_by_layer[li]
            q_dist = hw + max_obs_pad[li] + 0.02
            for qi in tree.query(line, predicate="dwithin", distance=q_dist):
                if qi == own_obs_qi or qi in sup_li:
                    continue
                onet, oclr, ohw, og = lst[qi]
                if onet and onet == nn:
                    continue
                d = line.distance(og) - (oclr + ohw + hw)
                if d < min_margin:
                    min_margin = d
        for onet, oclr, ohw, og in recent_obs.get(li, ()):
            if onet and onet == nn:
                continue
            d = line.distance(og) - (oclr + ohw + hw)
            if d < min_margin:
                min_margin = d
        return (edge_ok, min_margin)

    out: List[TrackSeg] = []
    converted = 0
    for idx_t, (nn, li, w, u, v) in enumerate(tracks):
        dx = v[0] - u[0]
        dy = v[1] - u[1]
        if math.hypot(dx, dy) < 1e-5:
            continue
        if _is_octilinear(dx, dy, tol_deg=tol_deg):
            out.append((nn, li, w, u, v))
            continue

        adx, ady = abs(dx), abs(dy)
        d = min(adx, ady)
        sx = math.copysign(d, dx)
        sy = math.copysign(d, dy)
        mid_a = (round(u[0] + sx, 6), round(u[1] + sy, 6))
        mid_b = (round(v[0] - sx, 6), round(v[1] - sy, 6))

        hw = 0.5 * w
        own_pos = track_obs_pos.get(idx_t)
        own_qi = own_pos[1] if (own_pos is not None and own_pos[0] == li) else None
        sa = score_elbow(nn, li, hw, [u, mid_a, v], own_qi)
        sb = score_elbow(nn, li, hw, [u, mid_b, v], own_qi)

        legal_cands: List[Tuple[Tuple[int, float], Tuple[float, float]]] = []
        if sa[0] == 1 and sa[1] >= 0.0:
            legal_cands.append((sa, mid_a))
        if sb[0] == 1 and sb[1] >= 0.0:
            legal_cands.append((sb, mid_b))

        if not legal_cands:
            # Neither miter elbow is DRC-legal: retain the original segment untouched
            out.append((nn, li, w, u, v))
            continue

        legal_cands.sort(key=lambda item: item[0], reverse=True)
        mid = legal_cands[0][1]

        new_legs: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
        if math.hypot(mid[0] - u[0], mid[1] - u[1]) >= 1e-5:
            new_legs.append((u, mid))
        if math.hypot(v[0] - mid[0], v[1] - mid[1]) >= 1e-5:
            new_legs.append((mid, v))
        for lu, lv in new_legs:
            out.append((nn, li, w, lu, lv))
        if own_qi is not None and li in superseded_obs:
            superseded_obs[li].add(own_qi)
        if li in recent_obs:
            for lu, lv in new_legs:
                recent_obs[li].append((nn, clr_mm, hw, sh.LineString([lu, lv])))
            if clr_mm + hw > max_obs_pad.get(li, 0.0):
                max_obs_pad[li] = clr_mm + hw
        converted += 1
    return out, converted


def straighten_octilinear_chains(
    eb: ExtractedBoard,
    tracks: Sequence[TrackSeg],
    vias: Sequence[ViaPt],
    rule_polys: RulePolysArg = (),
    *,
    max_passes: int = 3,
    preseed_donor_nets: Sequence[str] = (),
    extra_tracks: Sequence[TrackSeg] = (),
    extra_vias: Sequence[ViaPt] = (),
    extra_cu_geoms: Sequence[Tuple[str, int, sh.Geometry]] = (),
    extra_via_specs: Sequence[Tuple[str, float, float, float, float, Optional[Set[int]]]] = (),
) -> Tuple[List[TrackSeg], Dict[str, int]]:
    """Collapse multi-segment staircases into canonical 1- or 2-segment endpoint-mitered straight
    runs and push remaining mid-line parallel jogs to chain origins under exact Shapely DRC checks.
    """
    n_layers = len(eb.route_layers)
    cush = DEFAULT_MARGINS.straighten_cushion_mm
    clr_mm = eb.clearance_um / 1000.0 + cush + 0.004
    via_r_mm = eb.via_od_um / 2000.0
    hole_clr_mm = max(eb.hole_clr_um, eb.clearance_um) / 1000.0 + cush + 0.007
    slot_clr_mm = max(eb.slot_clr_mm, hole_clr_mm) + cush + 0.007 if eb.slot_clr_mm > (eb.hole_clr_um / 1000.0) else hole_clr_mm
    edge_clr_mm = eb.edge_clr_um / 1000.0 + cush + 0.007
    via_graze_tol = DEFAULT_MARGINS.via_grazing_tol_mm

    donor_protect = set(preseed_donor_nets)
    donor_leaves = {dn.rsplit("/", 1)[-1] for dn in donor_protect}

    def is_protected_net(nn: str) -> bool:
        if is_ground_net(nn) or nn in eb.plane_nets:
            return True
        if nn in donor_protect or nn.rsplit("/", 1)[-1] in donor_leaves:
            return True
        return False

    pads_by_lay: Dict[int, List[Tuple[str, float, sh.Geometry]]] = {li: [] for li in range(n_layers)}
    pad_centers_by_net: Dict[Tuple[str, int], Set[Tuple[int, int]]] = defaultdict(set)
    max_pad_clr_by_lay: Dict[int, float] = {li: clr_mm for li in range(n_layers)}
    for pad in eb.pads.values():
        pk_pt = _pt_key(pad.xy_mm)
        p_clr = max(clr_mm, pad.clearance_mm + cush + 0.004)
        for li, pg in pad.cu_polys.items():
            if li in pads_by_lay and pg is not None and not pg.is_empty:
                pads_by_lay[li].append((pad.net, p_clr, pg))
                pad_centers_by_net[(pad.net, li)].add(pk_pt)
                if p_clr > max_pad_clr_by_lay[li]:
                    max_pad_clr_by_lay[li] = p_clr

    pad_trees = {li: sh.STRtree([g for _, _, g in lst]) if lst else None for li, lst in pads_by_lay.items()}
    via_eff_r_mm = via_r_mm + max(0.0, effective_via_clearance_mm(eb, clr_mm=clr_mm, hole_clr_mm=hole_clr_mm) - clr_mm)
    via_geoms = [
        (nn, sh.Point(vx, vy).buffer(via_eff_r_mm, quad_segs=8), _pt_key((vx, vy)))
        for nn, vx, vy in vias
    ]
    for nn, vx, vy in extra_vias:
        via_geoms.append((nn, sh.Point(vx, vy).buffer(via_eff_r_mm, quad_segs=8), _pt_key((vx, vy))))
    for nn, vx, vy, v_od, v_drill, _v_lays in extra_via_specs:
        vr_i = max(via_r_mm, 0.5 * v_od)
        v_eff_clr_i = effective_via_clearance_mm(eb, 2.0 * vr_i, v_drill, clr_mm=clr_mm, hole_clr_mm=hole_clr_mm)
        veff_i = vr_i + max(0.0, v_eff_clr_i - clr_mm)
        via_geoms.append((nn, sh.Point(vx, vy).buffer(veff_i, quad_segs=8), _pt_key((vx, vy))))
    via_tree = sh.STRtree([g for _, g, _ in via_geoms]) if via_geoms else None
    via_pts_by_net: Dict[str, Set[Tuple[int, int]]] = defaultdict(set)
    for nn, _, vkey in via_geoms:
        via_pts_by_net[nn].add(vkey)

    hole_geoms = [h for h in eb.holes if h is not None and not h.is_empty]
    hole_tree = sh.STRtree(hole_geoms) if hole_geoms else None
    slot_geoms = [s for s in eb.slot_holes if s is not None and not s.is_empty]
    slot_tree = sh.STRtree(slot_geoms) if (slot_geoms and eb.slot_clr_mm > (eb.hole_clr_um / 1000.0)) else None

    rule_by_lay = _resolve_rule_geoms_by_layer(eb, rule_polys)
    rule_trees = {li: sh.STRtree(gs) if gs else None for li, gs in rule_by_lay.items()}

    def dir_bucket(u: Tuple[float, float], v: Tuple[float, float]) -> int:
        dx, dy = v[0] - u[0], v[1] - u[1]
        if math.hypot(dx, dy) < 1e-5:
            return -1
        ang = abs(math.degrees(math.atan2(dy, dx))) % 180.0
        if ang < 0.05 or ang > 179.95:
            return 0
        if abs(ang - 90.0) < 0.05:
            return 1
        if abs(ang - 45.0) < 0.05 or abs(ang - 135.0) < 0.05:
            return 2 if (dx * dy > 0) else 3
        return -1

    def canonical_miter(a: Tuple[float, float], b: Tuple[float, float]) -> List[List[Tuple[float, float]]]:
        dx, dy = b[0] - a[0], b[1] - a[1]
        if _is_octilinear(dx, dy):
            return [[a, b]]
        adx, ady = abs(dx), abs(dy)
        d = min(adx, ady)
        sx = math.copysign(d, dx)
        sy = math.copysign(d, dy)
        m1 = (round(a[0] + sx, 6), round(a[1] + sy, 6))
        m2 = (round(b[0] - sx, 6), round(b[1] - sy, 6))
        return [[a, m1, b], [a, m2, b]]

    stats = {"segs_before": len(tracks), "shortcuts": 0, "jog_pushes": 0, "segs_after": len(tracks)}
    cur_tracks: List[TrackSeg] = list(tracks)

    for _ in range(max_passes):
        by_nl: Dict[Tuple[str, int], List[int]] = defaultdict(list)
        for idx, (nn, li, _, _, _) in enumerate(cur_tracks):
            by_nl[(nn, li)].append(idx)

        chains: List[_Chain] = []
        untouched_indices: Set[int] = set()
        for (nn, li), idxs in by_nl.items():
            if is_protected_net(nn):
                untouched_indices.update(idxs)
                continue
            adj: Dict[Tuple[int, int], List[Tuple[Tuple[int, int], Tuple[float, float], Tuple[float, float], float, int]]] = defaultdict(list)
            for idx in idxs:
                _, _, w, u, v = cur_tracks[idx]
                ku, kv = _pt_key(u), _pt_key(v)
                adj[ku].append((kv, u, v, w, idx))
                adj[kv].append((ku, v, u, w, idx))

            pinned = set(pad_centers_by_net[(nn, li)]) | via_pts_by_net[nn]
            for kpt, nbrs in adj.items():
                if len(nbrs) != 2 or abs(nbrs[0][3] - nbrs[1][3]) > 1e-4:
                    pinned.add(kpt)

            used: Set[int] = set()
            start_keys = [kpt for kpt in adj if kpt in pinned] + [kpt for kpt in adj if kpt not in pinned]
            for sk in start_keys:
                for (nk, p0, p1, w, idx) in adj[sk]:
                    if idx in used:
                        continue
                    used.add(idx)
                    pts = [p0, p1]
                    cur_k = nk
                    while cur_k not in pinned and len(adj[cur_k]) == 2:
                        advanced = False
                        for (nxk, _q0, q1, w2, idx2) in adj[cur_k]:
                            if idx2 not in used and abs(w2 - w) <= 1e-4:
                                used.add(idx2)
                                pts.append(q1)
                                cur_k = nxk
                                advanced = True
                                break
                        if not advanced:
                            break
                    chains.append(_Chain(nn, li, w, pts))

        # Per-layer STRtrees for chains (rebuilt lazily when a chain on that layer mutates)
        chain_geoms: List[sh.Geometry] = [sh.LineString(ch.pts) for ch in chains]
        chains_by_lay: Dict[int, List[int]] = {li: [] for li in range(n_layers)}
        max_chain_hw_by_lay: Dict[int, float] = {li: 0.0 for li in range(n_layers)}
        for ci, ch in enumerate(chains):
            if ch.layer in chains_by_lay:
                chains_by_lay[ch.layer].append(ci)
                if 0.5 * ch.width > max_chain_hw_by_lay[ch.layer]:
                    max_chain_hw_by_lay[ch.layer] = 0.5 * ch.width
        chain_trees: Dict[int, Optional[sh.STRtree]] = {
            li: sh.STRtree([chain_geoms[ci] for ci in idxs]) if idxs else None
            for li, idxs in chains_by_lay.items()
        }
        chain_tree_dirty: Dict[int, bool] = {li: False for li in range(n_layers)}

        def refresh_chain_tree(li: int) -> Optional[sh.STRtree]:
            if chain_tree_dirty.get(li):
                idxs = chains_by_lay[li]
                chain_trees[li] = sh.STRtree([chain_geoms[ci] for ci in idxs]) if idxs else None
                chain_tree_dirty[li] = False
            return chain_trees.get(li)

        untouched_list = [cur_tracks[i] for i in sorted(untouched_indices)]
        untouched_by_lay: Dict[int, List[Tuple[str, float, sh.Geometry]]] = {li: [] for li in range(n_layers)}
        max_untouched_hw: Dict[int, float] = {li: 0.0 for li in range(n_layers)}
        for nn_u, li_u, w_u, u_u, v_u in untouched_list:
            if li_u in untouched_by_lay:
                untouched_by_lay[li_u].append((nn_u, w_u, sh.LineString([u_u, v_u])))
                if 0.5 * w_u > max_untouched_hw[li_u]:
                    max_untouched_hw[li_u] = 0.5 * w_u
        for nn_u, li_u, w_u, u_u, v_u in extra_tracks:
            if li_u in untouched_by_lay and math.hypot(v_u[0] - u_u[0], v_u[1] - u_u[1]) >= 1e-5:
                untouched_by_lay[li_u].append((nn_u, w_u, sh.LineString([u_u, v_u])))
                if 0.5 * w_u > max_untouched_hw[li_u]:
                    max_untouched_hw[li_u] = 0.5 * w_u
        for nn_u, li_u, geom_u in extra_cu_geoms:
            if li_u in untouched_by_lay and geom_u is not None and not geom_u.is_empty:
                untouched_by_lay[li_u].append((nn_u, 0.0, geom_u))
        untouched_trees: Dict[int, Optional[sh.STRtree]] = {
            li: sh.STRtree([x[2] for x in lst]) if lst else None
            for li, lst in untouched_by_lay.items()
        }

        board_insets: Dict[float, sh.Geometry] = {}

        def clearance_margin(ch_idx: int, nn: str, li: int, w: float, cand_pts: List[Tuple[float, float]]) -> float:
            line = sh.LineString(cand_pts)
            if line.is_empty or line.length < 1e-5:
                return -1.0
            hw = 0.5 * w
            key_w = round(w, 4)
            if key_w not in board_insets:
                board_insets[key_w] = eb.board_poly.buffer(-(edge_clr_mm + hw))
            if not board_insets[key_w].covers(line):
                return -1.0

            min_margin = 10.0
            rtree = rule_trees.get(li)
            if rtree is not None:
                rlist = rule_by_lay[li]
                for ri in rtree.query(line, predicate="dwithin", distance=hw + 0.02):
                    if line.distance(rlist[ri]) < hw + 0.015:
                        return -1.0
            if hole_tree is not None:
                req_h = hw + hole_clr_mm
                for hi in hole_tree.query(line, predicate="dwithin", distance=req_h + 0.02):
                    d = line.distance(hole_geoms[hi])
                    if d < req_h:
                        return -1.0
                    min_margin = min(min_margin, d - req_h)
            if slot_tree is not None and eb.route_layers[li].startswith("In"):
                req_s = hw + slot_clr_mm
                for si in slot_tree.query(line, predicate="dwithin", distance=req_s + 0.02):
                    d = line.distance(slot_geoms[si])
                    if d < req_s:
                        return -1.0
                    min_margin = min(min_margin, d - req_s)
            ptree = pad_trees.get(li)
            if ptree is not None:
                q_p = hw + max_pad_clr_by_lay[li] + 0.01
                for pi in ptree.query(line, predicate="dwithin", distance=q_p):
                    pnet, p_clr, pg = pads_by_lay[li][pi]
                    if pnet == nn:
                        continue
                    req_p = hw + p_clr
                    d = line.distance(pg)
                    if d < req_p:
                        return -1.0
                    min_margin = min(min_margin, d - req_p)
            if via_tree is not None:
                req_v = hw + max(clr_mm, hole_clr_mm + eb.via_drill_um / 2000.0 - eb.via_od_um / 2000.0)
                end_keys = {_pt_key(cand_pts[0]), _pt_key(cand_pts[-1])}
                for vi in via_tree.query(line, predicate="dwithin", distance=req_v + 0.08):
                    vnet, vg, vkey = via_geoms[vi]
                    if vnet == nn:
                        # Tight same-net grazing tolerance avoids KiCad track_not_centered_on_via warnings
                        if vkey not in end_keys and line.distance(vg) < via_graze_tol:
                            return -1.0
                        continue
                    d = line.distance(vg)
                    if d < req_v:
                        return -1.0
                    min_margin = min(min_margin, d - req_v)

            ctree = refresh_chain_tree(li)
            if ctree is not None:
                c_idxs = chains_by_lay[li]
                q_c = hw + max_chain_hw_by_lay[li] + clr_mm + 0.01
                for pos in ctree.query(line, predicate="dwithin", distance=q_c):
                    o_idx = c_idxs[pos]
                    if o_idx == ch_idx:
                        continue
                    o_ch = chains[o_idx]
                    if o_ch.net == nn:
                        continue
                    req_t = hw + 0.5 * o_ch.width + clr_mm
                    d = line.distance(chain_geoms[o_idx])
                    if d < req_t:
                        return -1.0
                    min_margin = min(min_margin, d - req_t)

            utree = untouched_trees.get(li)
            if utree is not None:
                ulist = untouched_by_lay[li]
                q_u = hw + max_untouched_hw[li] + clr_mm + 0.01
                for ui in utree.query(line, predicate="dwithin", distance=q_u):
                    nn_u, w_u, og = ulist[ui]
                    if nn_u == nn:
                        continue
                    req_t = hw + 0.5 * w_u + clr_mm
                    d = line.distance(og)
                    if d < req_t:
                        return -1.0
                    min_margin = min(min_margin, d - req_t)
            return min_margin

        def collapse_collinear(pts: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
            if len(pts) <= 2:
                return pts
            res = [pts[0]]
            for p in pts[1:]:
                if math.hypot(p[0] - res[-1][0], p[1] - res[-1][1]) < 1e-5:
                    continue
                if len(res) >= 2:
                    d1 = dir_bucket(res[-2], res[-1])
                    d2 = dir_bucket(res[-1], p)
                    if d1 >= 0 and d1 == d2:
                        res[-1] = p
                        continue
                res.append(p)
            return res

        pass_changes = 0
        for ch_idx, ch in enumerate(chains):
            nn, li, w = ch.net, ch.layer, ch.width
            pts = collapse_collinear(ch.pts)
            if len(pts) < 3:
                if pts != ch.pts:
                    ch.pts = pts
                    chain_geoms[ch_idx] = sh.LineString(pts)
                    chain_tree_dirty[li] = True
                continue

            # Phase A: Longest-span canonical 1- or 2-segment endpoint-miter replacement
            improved = True
            while improved and len(pts) >= 3:
                improved = False
                m = len(pts)
                for span in range(m - 1, 1, -1):
                    for i in range(0, m - span):
                        j = i + span
                        orig_sub = pts[i : j + 1]
                        orig_len = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(orig_sub, orig_sub[1:]))
                        best_cand = None
                        best_score = None
                        for cand in canonical_miter(pts[i], pts[j]):
                            n_new = len(cand) - 1
                            if n_new >= span:
                                continue
                            cand_len = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(cand, cand[1:]))
                            if cand_len > orig_len + 0.35:
                                continue
                            margin = clearance_margin(ch_idx, nn, li, w, cand)
                            if margin < 0:
                                continue
                            sc = (n_new, round(cand_len, 3), -round(min(margin, 0.5), 3))
                            if best_score is None or sc < best_score:
                                best_score = sc
                                best_cand = cand
                        if best_cand is not None:
                            pts = collapse_collinear(pts[:i] + best_cand + pts[j + 1 :])
                            ch.pts = pts
                            chain_geoms[ch_idx] = sh.LineString(pts)
                            chain_tree_dirty[li] = True
                            stats["shortcuts"] += 1
                            pass_changes += 1
                            improved = True
                            break
                    if improved:
                        break

            # Phase B: Push remaining mid-line parallel-offset jogs toward either end
            k_i = 1
            while k_i + 2 < len(pts):
                a, b, c, d = pts[k_i - 1], pts[k_i], pts[k_i + 1], pts[k_i + 2]
                da, dc = dir_bucket(a, b), dir_bucket(c, d)
                if da >= 0 and da == dc:
                    len_ab = math.hypot(b[0] - a[0], b[1] - a[1])
                    len_cd = math.hypot(d[0] - c[0], d[1] - c[1])
                    if len_ab > 0.35 and len_cd > 0.35:
                        ux, uy = (b[0] - a[0]) / len_ab, (b[1] - a[1]) / len_ab
                        if (d[0] - c[0]) * ux + (d[1] - c[1]) * uy > 0:
                            best_shift = None
                            best_longest = max(len_ab, len_cd)
                            for frac in (1.0, 0.85, 0.65, 0.45):
                                for s_val in (-len_ab * frac, +len_cd * frac):
                                    nb = (round(b[0] + ux * s_val, 6), round(b[1] + uy * s_val, 6))
                                    nc = (round(c[0] + ux * s_val, 6), round(c[1] + uy * s_val, 6))
                                    new_sub = collapse_collinear([a, nb, nc, d])
                                    longest = max(math.hypot(nb[0] - a[0], nb[1] - a[1]), math.hypot(d[0] - nc[0], d[1] - nc[1]))
                                    if longest <= best_longest + 0.15:
                                        continue
                                    if clearance_margin(ch_idx, nn, li, w, new_sub) >= 0:
                                        best_longest = longest
                                        best_shift = new_sub
                                if best_shift is not None:
                                    break
                            if best_shift is not None:
                                pts = collapse_collinear(pts[: k_i - 1] + best_shift + pts[k_i + 3 :])
                                ch.pts = pts
                                chain_geoms[ch_idx] = sh.LineString(pts)
                                chain_tree_dirty[li] = True
                                stats["jog_pushes"] += 1
                                pass_changes += 1
                                continue
                k_i += 1

        new_tracks: List[TrackSeg] = list(untouched_list)
        for ch in chains:
            for a, b in zip(ch.pts, ch.pts[1:]):
                if math.hypot(b[0] - a[0], b[1] - a[1]) >= 1e-5:
                    new_tracks.append((ch.net, ch.layer, ch.width, a, b))
        cur_tracks = new_tracks
        if pass_changes == 0:
            break

    stats["segs_after"] = len(cur_tracks)
    return cur_tracks, stats
