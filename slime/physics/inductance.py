"""PEEC-lite Rosa/Grover partial inductance & critical-loop surrogates."""
from __future__ import annotations

import math
from typing import Dict, List, Mapping, Sequence, Tuple

from slime.model import NM, BoardSpec, Pose, _mst_edges, part_pad_xy_at


def rosa_grover_self_nh(length_mm: float, width_mm: float = 0.25, thickness_mm: float = 0.035) -> float:
    """Partial self-inductance of a straight rectangular copper trace in nH (Rosa/Grover)."""
    l = max(1e-4, float(length_mm))
    wt = max(1e-4, float(width_mm) + float(thickness_mm))
    val = 0.2 * l * (math.log((2.0 * l) / wt) + 0.5 + 0.2235 * (wt / l))
    return max(0.0, val)


def grover_mutual_nh(length_mm: float, distance_mm: float) -> float:
    """Approximate partial mutual inductance in nH between two parallel equal-length traces."""
    l = max(1e-4, float(length_mm))
    d = max(1e-4, float(distance_mm))
    r = math.hypot(l, d)
    val = 0.2 * (l * math.asinh(l / d) - r + d)
    return max(0.0, val)


def via_inductance_nh(height_mm: float = 1.6, drill_mm: float = 0.25) -> float:
    """Goldfarb/Grover cylindrical via barrel self-inductance in nH."""
    h = max(0.05, float(height_mm))
    d = max(0.05, float(drill_mm))
    r = 0.5 * d
    return 0.2 * h * (math.log((2.0 * h) / r) + 1.0)


def _shoelace_area_mm2(pts: Sequence[Tuple[float, float]]) -> float:
    if len(pts) < 3:
        return 0.0
    s = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(0.5 * s)


def estimate_board_loop_inductance(
    spec: BoardSpec,
    poses: Mapping[str, Pose],
    *,
    plane_height_mm: float = 0.20,
    trace_width_mm: float = 0.25,
    copper_thickness_mm: float = 0.035,
) -> Dict[str, object]:
    """Estimate Tier-1 critical-loop partial inductance (nH) and projected loop area (mm^2).

    Includes plane-return mutual cancellation when `plane_height_mm` models a nearby solid reference plane.
    """
    pad_lookup = {
        (r, pd.num): pd
        for r, part in spec.parts.items()
        for pd in part.pads
    }
    total_nh = 0.0
    total_area_mm2 = 0.0
    per_net: Dict[str, float] = {}

    for net in spec.nets:
        if net.tier != 1:
            continue
        pts_nm: List[Tuple[int, int]] = []
        for r, pnum in net.pins:
            if r not in spec.parts or r not in poses:
                continue
            pd = pad_lookup.get((r, pnum))
            if pd is None:
                continue
            pts_nm.append(part_pad_xy_at(spec.parts[r], pd, poses[r]))
        if len(pts_nm) < 2:
            continue
        pts_mm = [(x / NM, y / NM) for x, y in pts_nm]
        net_nh = 0.0
        for a, b in _mst_edges(pts_nm):
            seg_len = math.hypot(a[0] - b[0], a[1] - b[1]) / NM
            l_self = rosa_grover_self_nh(seg_len, trace_width_mm, copper_thickness_mm)
            # Image-plane mutual cancellation at distance 2 * plane_height_mm
            m_img = grover_mutual_nh(seg_len, 2.0 * max(0.05, plane_height_mm))
            net_nh += max(0.05 * seg_len, l_self - m_img)
        per_net[net.name] = round(net_nh, 4)
        total_nh += net_nh
        total_area_mm2 += _shoelace_area_mm2(pts_mm)

    return {
        "loop_inductance_nh": round(total_nh, 4),
        "loop_area_mm2": round(total_area_mm2, 4),
        "per_net_nh": per_net,
    }
