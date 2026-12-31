"""Track simplification and continuous Shapely-bounded track widening."""
from __future__ import annotations

from collections import Counter
import math
from typing import Dict, List, Optional, Sequence, Set, Tuple, TypeVar

import shapely as sh

from slime.config import DEFAULT_MARGINS
from slime.route.extract import ExtractedBoard, effective_via_clearance_mm

TrackSeg = Tuple[str, int, float, Tuple[float, float], Tuple[float, float]]
ViaPt = Tuple[str, float, float]

_T = TypeVar("_T")


def lookup_target_width(net_name: str, target_widths_mm: Dict[str, _T]) -> Optional[_T]:
    """Look up a per-net entry by full net name, falling back to its hierarchical leaf name."""
    if not net_name or not target_widths_mm:
        return None
    if net_name in target_widths_mm:
        return target_widths_mm[net_name]
    leaf = net_name.rsplit("/", 1)[-1]
    return target_widths_mm.get(leaf)


def simplify_collinear_tracks(
    tracks: List[TrackSeg],
    vias: List[ViaPt],
) -> List[TrackSeg]:
    """Merge consecutive collinear same-net/layer/width segments without crossing a via or junction."""
    stop = {(net, round(x, 6), round(y, 6)) for net, x, y in vias}
    deg: Counter = Counter()
    for net, lay, _, u, v in tracks:
        deg[(net, lay, round(u[0], 6), round(u[1], 6))] += 1
        deg[(net, lay, round(v[0], 6), round(v[1], 6))] += 1

    out: List[TrackSeg] = []
    for net, lay, w, u, v in tracks:
        if math.hypot(u[0] - v[0], u[1] - v[1]) < 1e-6:
            continue
        if out:
            bn, bl, bw, x, y = out[-1]
            uk = (round(u[0], 6), round(u[1], 6))
            yk = (round(y[0], 6), round(y[1], 6))
            if (net, lay, w) == (bn, bl, bw) and uk == yk and (net, *uk) not in stop and deg[(net, lay, *uk)] == 2:
                if abs(math.dist(x, u) + math.dist(u, v) - math.dist(x, v)) < 1e-6:
                    out[-1] = (bn, bl, bw, x, v)
                    continue
        out.append((net, lay, w, u, v))
    return out


def _compute_murray_branch_scales(
    eb: ExtractedBoard,
    tracks: Sequence[TrackSeg],
    vias: Sequence[ViaPt],
    net_names: Set[str],
    *,
    alpha: float = 2.8,
) -> Dict[int, float]:
    """Biomimetic Murray's-Law branch-current tapering (`r_parent^alpha = sum r_child^alpha`).

    Builds each power net's routed spanning tree from its primary source pad (connector / regulator /
    largest pad) and computes downstream load count `m_e` per track segment, returning scale factor
    `(m_e / m_max)^(1 / alpha)` in `(0.35, 1.0]` so trunks carry full width while leaf stems taper
    cleanly into fine-pitch QFN/sense taps.
    """
    from collections import defaultdict, deque

    scales: Dict[int, float] = {}
    if not net_names:
        return scales

    by_net: Dict[str, List[int]] = defaultdict(list)
    for idx, (nn, _li, _w, _u, _v) in enumerate(tracks):
        if nn in net_names:
            by_net[nn].append(idx)

    def _qpt(pt: Tuple[float, float]) -> Tuple[int, int]:
        return (int(round(pt[0] * 20.0)), int(round(pt[1] * 20.0)))  # 0.05 mm snap bucket

    for nn, seg_idxs in by_net.items():
        if len(seg_idxs) < 3:
            continue
        adj: Dict[Tuple[int, int], List[Tuple[Tuple[int, int], int]]] = defaultdict(list)
        for si in seg_idxs:
            _, _li, _w, u, v = tracks[si]
            qu, qv = _qpt(u), _qpt(v)
            if qu != qv:
                adj[qu].append((qv, si))
                adj[qv].append((qu, si))
        if not adj:
            continue

        # Identify pad nodes for this net & pick source root (prefer connector J* / regulator U* / L* / FB* / largest pad)
        pad_nodes: List[Tuple[Tuple[int, float], Tuple[int, int]]] = []
        for pk in eb.net_pads.get(nn, ()):
            pd = eb.pads.get(pk)
            if pd is None:
                continue
            qp = _qpt(pd.xy_mm)
            # Snap to nearest graph node within 0.35 mm if exact bucket differs
            if qp not in adj:
                best_k = min(adj.keys(), key=lambda k: (k[0] - qp[0]) ** 2 + (k[1] - qp[1]) ** 2)
                if (best_k[0] - qp[0]) ** 2 + (best_k[1] - qp[1]) ** 2 <= 49:
                    qp = best_k
                else:
                    continue
            pfx = "".join(ch for ch in pd.ref if ch.isalpha()).upper()
            src_prio = 3 if pfx in ("J", "P", "CN") else (2 if pfx in ("L", "FB", "F", "Q", "U") else 1)
            area = max((g.area for g in pd.cu_polys.values()), default=0.0)
            pad_nodes.append(((src_prio, area), qp))
        if len(pad_nodes) < 2:
            continue
        pad_nodes.sort(reverse=True)
        root = pad_nodes[0][1]
        load_weight: Dict[Tuple[int, int], int] = defaultdict(int)
        for _, qp in pad_nodes[1:]:
            load_weight[qp] += 1

        # BFS spanning tree from root + reverse post-order accumulation of downstream loads
        parent_edge: Dict[Tuple[int, int], Tuple[Tuple[int, int], int]] = {}
        order = [root]
        vis = {root}
        q = deque([root])
        while q:
            u = q.popleft()
            for v, si in adj[u]:
                if v not in vis:
                    vis.add(v)
                    parent_edge[v] = (u, si)
                    order.append(v)
                    q.append(v)

        sub_loads: Dict[Tuple[int, int], int] = {node: load_weight.get(node, 0) for node in order}
        seg_loads: Dict[int, int] = {}
        for node in reversed(order):
            if node in parent_edge:
                par, si = parent_edge[node]
                m_e = max(1, sub_loads[node])
                seg_loads[si] = m_e
                sub_loads[par] += sub_loads[node]
        if not seg_loads:
            continue
        m_max = max(seg_loads.values())
        if m_max <= 1:
            continue
        inv_a = 1.0 / max(1.5, alpha)
        for si, m_e in seg_loads.items():
            scales[si] = max(0.35, min(1.0, (m_e / float(m_max)) ** inv_a))
    return scales


def widen_tracks_continuous(
    eb: ExtractedBoard,
    tracks: List[TrackSeg],
    vias: List[ViaPt],
    target_widths_mm: Dict[str, float],
    *,
    protect_nets: Sequence[str] = (),
    extra_tracks: Sequence[TrackSeg] = (),
    extra_vias: Sequence[ViaPt] = (),
    extra_cu_geoms: Sequence[Tuple[str, int, sh.Geometry]] = (),
    extra_via_specs: Sequence[Tuple[str, float, float, float, float, Optional[Set[int]]]] = (),
) -> Tuple[List[TrackSeg], int]:
    """Continuously widen tracks on target nets up to exact Shapely clearance against pads, drills, keepouts, edge, and neighbors."""
    if not target_widths_mm:
        return tracks, 0
    tr: List[TrackSeg] = list(tracks)
    clr = eb.clearance_um / 1000.0
    hclr = eb.hole_clr_um / 1000.0
    eclr = eb.edge_clr_um / 1000.0
    vrad = (eb.via_od_um / 1000.0) / 2.0
    min_w_floor = eb.width_um[0] / 1000.0
    cush = DEFAULT_MARGINS.widen_cushion_mm
    changes = 0
    protected = set(protect_nets)
    protected_leaves = {pn.rsplit("/", 1)[-1] for pn in protected}
    target_nets_set = {
        nn for nn, _, _, _, _ in tr
        if nn and nn not in protected and nn.rsplit("/", 1)[-1] not in protected_leaves
        and lookup_target_width(nn, target_widths_mm) is not None
    }
    murray_scales = _compute_murray_branch_scales(eb, tr, vias, target_nets_set)

    for li in range(len(eb.route_layers)):
        items: List[Tuple[str, sh.Geometry, float, float, Optional[int]]] = []
        for idx, (net, lay, w, u, v) in enumerate(tr):
            if lay == li:
                items.append((net, sh.LineString([u, v]), w / 2.0, clr, idx))
        for net, lay, w, u, v in extra_tracks:
            if lay == li and math.hypot(u[0] - v[0], u[1] - v[1]) >= 1e-6:
                items.append((net, sh.LineString([u, v]), w / 2.0, clr, None))
        for net, g_li, geom in extra_cu_geoms:
            if g_li == li and geom is not None and not geom.is_empty:
                items.append((net, geom, 0.0, clr, None))
        v_clr_eff = effective_via_clearance_mm(eb, clr_mm=clr, hole_clr_mm=hclr)
        for net, vx, vy in vias:
            items.append((net, sh.Point(vx, vy), vrad, v_clr_eff, None))
        for net, vx, vy in extra_vias:
            items.append((net, sh.Point(vx, vy), vrad, v_clr_eff, None))
        for net, vx, vy, v_od, v_drill, v_lays in extra_via_specs:
            if v_lays is None or li in v_lays:
                vr_i = max(vrad, 0.5 * v_od)
                vclr_i = effective_via_clearance_mm(eb, 2.0 * vr_i, v_drill, clr_mm=clr, hole_clr_mm=hclr)
                items.append((net, sh.Point(vx, vy), vr_i, vclr_i, None))
        for pinfo in eb.pads.values():
            if li in pinfo.cu_polys:
                items.append((pinfo.net, pinfo.cu_polys[li], 0.0, max(clr, pinfo.clearance_mm), None))
        for kg in eb.keep_tracks.get(li, ()):
            items.append(("", kg, 0.0, cush, None))
        for hg in eb.holes:
            items.append(("", hg, 0.0, hclr + 0.006, None))
        if eb.route_layers[li].startswith("In") and eb.slot_holes and eb.slot_clr_mm > hclr:
            for sg in eb.slot_holes:
                items.append(("", sg, 0.0, eb.slot_clr_mm + cush, None))
        items.append(("", eb.board_poly.boundary, 0.0, eclr + 0.015, None))

        geoms = [it[1] for it in items]
        radii = [it[2] for it in items]
        max_neighbor_pad = max((it[3] + it[2] for it in items), default=clr)
        tree = sh.STRtree(geoms)

        for j, (net, geom, rad, _, tr_idx) in enumerate(items):
            if tr_idx is None:
                continue
            if net in protected or net.rsplit("/", 1)[-1] in protected_leaves:
                continue
            target = lookup_target_width(net, target_widths_mm)
            if target is None or target < min_w_floor - 1e-6 or rad * 2.0 >= target - 1e-4:
                continue
            # Apply Murray's-Law branch-current tapering (thick trunks, lean leaf stems)
            m_scale = murray_scales.get(tr_idx, 1.0)
            target_eff = max(min_w_floor, round(target * m_scale, 3))
            if rad * 2.0 >= target_eff - 1e-4:
                continue
            limit = target_eff
            q_dist = target_eff * 0.5 + max_neighbor_pad + 0.02
            for q in tree.query(geom, predicate="dwithin", distance=q_dist):
                bnet, hgeom, _, bclr, _ = items[q]
                if net and bnet == net:
                    continue
                d = geom.distance(hgeom)
                limit = min(limit, 2.0 * (d - bclr - radii[q] - cush - 0.001))
            steps = [
                w for w in (1.50, 1.20, 1.00, 0.85, 0.70, 0.55, 0.45, 0.38, 0.32, 0.28, 0.24, 0.20)
                if min_w_floor - 1e-6 <= w <= target_eff + 1e-4
            ]
            if target_eff >= min_w_floor - 1e-6 and target_eff not in steps:
                steps.insert(0, target_eff)
            for cand_w in sorted(steps, reverse=True):
                if cand_w <= limit and cand_w > radii[j] * 2.0 + 0.005:
                    radii[j] = cand_w / 2.0
                    old_t = tr[tr_idx]
                    tr[tr_idx] = (old_t[0], old_t[1], cand_w, old_t[3], old_t[4])
                    max_neighbor_pad = max(max_neighbor_pad, clr + radii[j])
                    changes += 1
                    break

    return tr, changes
