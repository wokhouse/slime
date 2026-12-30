"""Exact Shapely octilinear (0/45/90-degree) mitering and mid-line jog-pushing straightener."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Dict, List, Sequence, Set, Tuple

import shapely as sh

from slime.route.extract import ExtractedBoard


TrackSeg = Tuple[str, int, float, Tuple[float, float], Tuple[float, float]]
ViaPt = Tuple[str, float, float]


@dataclass
class _Chain:
    net: str
    layer: int
    width: float
    pts: List[Tuple[float, float]]
    track_ids: List[int]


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


def enforce_octilinear_tracks(
    eb: ExtractedBoard,
    tracks: Sequence[TrackSeg],
) -> Tuple[List[TrackSeg], int]:
    """Convert any off-grid segment (e.g. rotated or fractional pad escape stub) into two exact
    0/45/90-degree legs, picking whichever elbow maximizes clearance to foreign copper pads.
    """
    n_layers = len(eb.route_layers)
    pads_by_layer: Dict[int, List[Tuple[str, float, sh.Geometry]]] = {li: [] for li in range(n_layers)}
    for pad in eb.pads.values():
        for li, pg in pad.cu_polys.items():
            if li in pads_by_layer and not pg.is_empty:
                pads_by_layer[li].append((pad.net, pad.clearance_mm, pg))

    out: List[TrackSeg] = []
    converted = 0
    for nn, li, w, u, v in tracks:
        dx = v[0] - u[0]
        dy = v[1] - u[1]
        if math.hypot(dx, dy) < 1e-5:
            continue
        ang = math.degrees(math.atan2(dy, dx)) % 45.0
        if min(ang, 45.0 - ang) <= 1e-4:
            out.append((nn, li, w, u, v))
            continue
        adx, ady = abs(dx), abs(dy)

        d = min(adx, ady)
        sx = math.copysign(d, dx)
        sy = math.copysign(d, dy)
        mid_a = (round(u[0] + sx, 6), round(u[1] + sy, 6))
        mid_b = (round(v[0] - sx, 6), round(v[1] - sy, 6))

        x_lo, x_hi = min(u[0], v[0]) - 0.8, max(u[0], v[0]) + 0.8
        y_lo, y_hi = min(u[1], v[1]) - 0.8, max(u[1], v[1]) + 0.8
        near_foreign = [
            (pclr, pg) for pnet, pclr, pg in pads_by_layer.get(li, ())
            if pnet != nn and pg.bounds[2] >= x_lo and pg.bounds[0] <= x_hi and pg.bounds[3] >= y_lo and pg.bounds[1] <= y_hi
        ]
        if near_foreign:
            la = sh.LineString([u, mid_a, v])
            lb = sh.LineString([u, mid_b, v])
            da = min(la.distance(pg) - pclr for pclr, pg in near_foreign)
            db = min(lb.distance(pg) - pclr for pclr, pg in near_foreign)
            mid = mid_a if da >= db else mid_b
        else:
            mid = mid_a

        if math.hypot(mid[0] - u[0], mid[1] - u[1]) >= 1e-5:
            out.append((nn, li, w, u, mid))
        if math.hypot(v[0] - mid[0], v[1] - mid[1]) >= 1e-5:
            out.append((nn, li, w, mid, v))
        converted += 1
    return out, converted


def straighten_octilinear_chains(
    eb: ExtractedBoard,
    tracks: Sequence[TrackSeg],
    vias: Sequence[ViaPt],
    rule_polys: Sequence[sh.Geometry] = (),
    *,
    max_passes: int = 3,
    protected_nets: Sequence[str] = (),
) -> Tuple[List[TrackSeg], Dict[str, int]]:
    """Collapse multi-segment staircases into canonical 1- or 2-segment endpoint-mitered straight
    runs and push remaining mid-line parallel jogs to chain origins under exact Shapely DRC checks.
    """
    n_layers = len(eb.route_layers)
    clr_mm = eb.clearance_um / 1000.0 + 0.012
    via_r_mm = eb.via_od_um / 2000.0
    hole_clr_mm = max(eb.hole_clr_um, eb.clearance_um) / 1000.0 + 0.015
    edge_clr_mm = eb.edge_clr_um / 1000.0 + 0.015

    pads_by_lay: Dict[int, List[Tuple[str, float, sh.Geometry]]] = {li: [] for li in range(n_layers)}
    pad_centers_by_net: Dict[Tuple[str, int], Set[Tuple[int, int]]] = defaultdict(set)
    for pad in eb.pads.values():
        pk_pt = (round(pad.xy_mm[0] * 1000), round(pad.xy_mm[1] * 1000))
        p_clr = max(clr_mm, pad.clearance_mm + 0.012)
        for li, pg in pad.cu_polys.items():
            if li in pads_by_lay and not pg.is_empty:
                pads_by_lay[li].append((pad.net, p_clr, pg))
                pad_centers_by_net[(pad.net, li)].add(pk_pt)

    pad_trees = {li: sh.STRtree([g for _, _, g in lst]) if lst else None for li, lst in pads_by_lay.items()}
    via_geoms = [
        (nn, sh.Point(vx, vy).buffer(via_r_mm, quad_segs=8), (round(vx * 1000), round(vy * 1000)))
        for nn, vx, vy in vias
    ]
    via_tree = sh.STRtree([g for _, g, _ in via_geoms]) if via_geoms else None
    via_pts_by_net: Dict[str, Set[Tuple[int, int]]] = defaultdict(set)
    for nn, _, vkey in via_geoms:
        via_pts_by_net[nn].add(vkey)

    hole_geoms = [h for h in eb.holes if not h.is_empty]
    hole_tree = sh.STRtree(hole_geoms) if hole_geoms else None
    rule_geoms = [r for r in rule_polys if not r.is_empty]
    rule_tree = sh.STRtree(rule_geoms) if rule_geoms else None

    def pt_key(p: Tuple[float, float]) -> Tuple[int, int]:
        return (round(p[0] * 1000), round(p[1] * 1000))

    def dir_bucket(u: Tuple[float, float], v: Tuple[float, float]) -> int:
        dx, dy = v[0] - u[0], v[1] - u[1]
        if math.hypot(dx, dy) < 1e-5:
            return -1
        adx, ady = abs(dx), abs(dy)
        if ady < 1e-4:
            return 0
        if adx < 1e-4:
            return 1
        if abs(adx - ady) < 2e-4:
            return 2 if (dx * dy > 0) else 3
        return -1

    def canonical_miter(a: Tuple[float, float], b: Tuple[float, float]) -> List[List[Tuple[float, float]]]:
        dx, dy = b[0] - a[0], b[1] - a[1]
        if math.hypot(dx, dy) < 1e-5:
            return [[a, b]]
        adx, ady = abs(dx), abs(dy)
        if adx < 1e-4 or ady < 1e-4 or abs(adx - ady) < 1e-4:
            return [[a, b]]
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
        protected_set = {"GND"} | set(eb.plane_nets) | set(protected_nets)
        for (nn, li), idxs in by_nl.items():
            if nn in protected_set:
                untouched_indices.update(idxs)
                continue
            adj: Dict[Tuple[int, int], List[Tuple[Tuple[int, int], Tuple[float, float], Tuple[float, float], float, int]]] = defaultdict(list)
            for idx in idxs:
                _, _, w, u, v = cur_tracks[idx]
                ku, kv = pt_key(u), pt_key(v)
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
                    t_ids = [idx]
                    cur_k = nk
                    while cur_k not in pinned and len(adj[cur_k]) == 2:
                        advanced = False
                        for (nxk, q0, q1, w2, idx2) in adj[cur_k]:
                            if idx2 not in used and abs(w2 - w) <= 1e-4:
                                used.add(idx2)
                                pts.append(q1)
                                t_ids.append(idx2)
                                cur_k = nxk
                                advanced = True
                                break
                        if not advanced:
                            break
                    chains.append(_Chain(nn, li, w, pts, t_ids))

        chain_geoms: List[sh.Geometry] = [sh.LineString(ch.pts) for ch in chains]
        untouched_list = [cur_tracks[i] for i in sorted(untouched_indices)]
        untouched_by_lay: Dict[int, List[Tuple[str, float, sh.Geometry]]] = {li: [] for li in range(n_layers)}
        for nn_u, li_u, w_u, u_u, v_u in untouched_list:
            if li_u in untouched_by_lay:
                untouched_by_lay[li_u].append((nn_u, w_u, sh.LineString([u_u, v_u])))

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
            if rule_tree is not None:
                for ri in rule_tree.query(line, predicate="dwithin", distance=hw + 0.02):
                    if line.distance(rule_geoms[ri]) < hw + 0.015:
                        return -1.0
            if hole_tree is not None:
                req_h = hw + hole_clr_mm
                for hi in hole_tree.query(line, predicate="dwithin", distance=req_h + 0.02):
                    d = line.distance(hole_geoms[hi])
                    if d < req_h:
                        return -1.0
                    min_margin = min(min_margin, d - req_h)
            ptree = pad_trees.get(li)
            if ptree is not None:
                max_pclr = max((p[1] for p in pads_by_lay[li]), default=clr_mm)
                for pi in ptree.query(line, predicate="dwithin", distance=hw + max_pclr + 0.02):
                    pnet, p_clr, pg = pads_by_lay[li][pi]
                    if pnet == nn:
                        continue
                    req_p = hw + p_clr
                    d = line.distance(pg)
                    if d < req_p:
                        return -1.0
                    min_margin = min(min_margin, d - req_p)
            if via_tree is not None:
                req_v = hw + clr_mm
                end_keys = {pt_key(cand_pts[0]), pt_key(cand_pts[-1])}
                for vi in via_tree.query(line, predicate="dwithin", distance=req_v + 0.08):
                    vnet, vg, vkey = via_geoms[vi]
                    if vnet == nn:
                        if vkey not in end_keys and line.distance(vg) < 0.05:
                            return -1.0
                        continue
                    d = line.distance(vg)
                    if d < req_v:
                        return -1.0
                    min_margin = min(min_margin, d - req_v)
            lb = line.bounds
            max_tw = max((c.width for c in chains), default=w)
            max_uw = max((u[1] for u in untouched_by_lay.get(li, ())), default=w)
            pad_b = hw + 0.5 * max(max_tw, max_uw) + clr_mm + 0.02
            for o_idx, o_ch in enumerate(chains):
                if o_idx == ch_idx or o_ch.layer != li or o_ch.net == nn:
                    continue
                og = chain_geoms[o_idx]
                ob = og.bounds
                if ob[2] + pad_b < lb[0] or ob[0] - pad_b > lb[2] or ob[3] + pad_b < lb[1] or ob[1] - pad_b > lb[3]:
                    continue
                req_t = hw + 0.5 * o_ch.width + clr_mm
                d = line.distance(og)
                if d < req_t:
                    return -1.0
                min_margin = min(min_margin, d - req_t)
            for nn_u, w_u, og in untouched_by_lay.get(li, ()):
                if nn_u == nn:
                    continue
                ob = og.bounds
                if ob[2] + pad_b < lb[0] or ob[0] - pad_b > lb[2] or ob[3] + pad_b < lb[1] or ob[1] - pad_b > lb[3]:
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
                ch.pts = pts
                chain_geoms[ch_idx] = sh.LineString(pts)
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
