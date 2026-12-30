"""Split-plane / return-path continuity cost bias and post-route audit."""
from __future__ import annotations

import math
from typing import Dict, List, Mapping, Sequence, Set, Tuple

import numpy as np
import shapely as sh


def build_return_path_cost_bias(
    nx: int,
    ny: int,
    n_layers: int,
    x0_mm: float,
    y0_mm: float,
    pitch_mm: float,
    ref_plane_polys_by_layer: Mapping[int, sh.Geometry],
    *,
    void_penalty: float = 1.65,
) -> np.ndarray:
    """Build per-layer multiplicative cost field penalizing regions without an adjacent solid reference plane."""
    bias = np.ones((n_layers, ny, nx), dtype=np.float32)
    if not ref_plane_polys_by_layer:
        return bias
    xs = x0_mm + (np.arange(nx, dtype=np.float64) + 0.5) * pitch_mm
    ys = y0_mm + (np.arange(ny, dtype=np.float64) + 0.5) * pitch_mm
    gx, gy = np.meshgrid(xs, ys)
    for li in range(n_layers):
        plane = ref_plane_polys_by_layer.get(li)
        if plane is None or plane.is_empty:
            continue
        covered = sh.intersects_xy(plane, gx, gy)
        bias[li, ~covered] = float(void_penalty)
    return bias


def audit_return_paths(
    tracks: Sequence[Tuple[str, int, float, Tuple[float, float], Tuple[float, float]]],
    vias: Sequence[Tuple[str, float, float]],
    ref_plane_polys_by_layer: Mapping[int, sh.Geometry],
    fast_nets: Set[str],
    *,
    return_via_coords: Sequence[Tuple[float, float]] = (),
    max_return_via_dist_mm: float = 1.0,
) -> Dict[str, object]:
    """Audit fast/diff/RF/clock nets for split-plane crossings and missing return vias at layer changes."""
    split_crossings: List[Dict[str, object]] = []
    missing_return_vias: List[Dict[str, object]] = []
    if not fast_nets:
        return {"split_crossings": split_crossings, "missing_return_vias": missing_return_vias, "ok": True}

    for nn, li, _w, u, v in tracks:
        if nn not in fast_nets:
            continue
        plane = ref_plane_polys_by_layer.get(li)
        if plane is None or plane.is_empty:
            continue
        seg = sh.LineString([u, v])
        if not plane.covers(seg):
            uncovered = seg.difference(plane)
            if not uncovered.is_empty and uncovered.length > 0.05:
                split_crossings.append({
                    "net": nn,
                    "layer": li,
                    "uncovered_mm": round(float(uncovered.length), 4),
                    "mid": [round(0.5 * (u[0] + v[0]), 3), round(0.5 * (u[1] + v[1]), 3)],
                })

    for nn, vx, vy in vias:
        if nn not in fast_nets:
            continue
        if not return_via_coords:
            missing_return_vias.append({"net": nn, "xy": [round(vx, 3), round(vy, 3)], "nearest_mm": None})
            continue
        dmin = min(math.hypot(vx - rx, vy - ry) for rx, ry in return_via_coords)
        if dmin > max_return_via_dist_mm:
            missing_return_vias.append({
                "net": nn,
                "xy": [round(vx, 3), round(vy, 3)],
                "nearest_mm": round(dmin, 3),
            })

    return {
        "split_crossings": split_crossings,
        "missing_return_vias": missing_return_vias,
        "ok": (not split_crossings and not missing_return_vias),
    }
