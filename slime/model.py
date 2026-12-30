"""Board-agnostic geometry, electrical, and architectural craft models (integer nm)."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import shapely as sh
from shapely.affinity import affine_transform, translate

from slime.config import DEFAULT_GRID_NM, NM
from slime.nets import is_ground_net


@dataclass(frozen=True)
class Pose:
    x_nm: int
    y_nm: int
    ang_deg: float

    def to_mm_list(self) -> List[float]:
        return [self.x_nm / NM, self.y_nm / NM, float(self.ang_deg % 360.0)]


@dataclass(frozen=True)
class PadSpec:
    num: str
    net: str
    x0_nm: int
    y0_nm: int
    poly0: sh.Geometry
    index: int = 0


@dataclass(frozen=True)
class PartSpec:
    ref: str
    face: str
    fixed: bool
    can_rotate: bool
    x0_nm: int
    y0_nm: int
    ang0_deg: float
    court0: sh.Geometry
    pads: List[PadSpec]
    is_two_pin: bool
    role: str
    fab0: Optional[sh.Geometry] = None
    allowed_angles: Tuple[float, ...] = (0.0, 90.0, 180.0, 270.0)


@dataclass(frozen=True)
class ObstacleSpec:
    id: str
    face: str
    poly: sh.Geometry
    gap_nm: int
    kind: str = "generic"  # generic, drill, service, ink, rule, art


@dataclass(frozen=True)
class MovingRuleSpec:
    """Board-owned rule polygon(s) that must translate rigidly with named owner refs."""
    id: str
    owners: Tuple[str, ...]
    poly0: sh.Geometry
    gap_nm: int
    layers: Tuple[str, ...] = ("F.Cu",)
    keep_angle_fixed: bool = True


@dataclass(frozen=True)
class NetSpec:
    name: str
    tier: int  # 1=local critical loop, 2=power/analog/high-speed bus, 3=ordinary signal
    weight: float
    pins: List[Tuple[str, str]]  # (ref, pad_num)
    width_mm: float = 0.18


@dataclass
class BoardSpec:
    name: str
    face: str  # 'F' or 'B'
    edge_poly: sh.Geometry
    allowed_poly: sh.Geometry
    parts: Dict[str, PartSpec]
    obstacles: List[ObstacleSpec]
    nets: List[NetSpec]
    gap_nm: int
    copper_gap_nm: int
    datum_x_nm: List[int] = field(default_factory=list)
    datum_y_nm: List[int] = field(default_factory=list)
    moving_rules: List[MovingRuleSpec] = field(default_factory=list)
    symmetry_x_nm: Optional[int] = None
    symmetry_y_nm: Optional[int] = None
    # Inherited fixed-fixed exceptions: frozenset({refA, refB}) -> allowed_gap_nm
    fixed_pair_exceptions: Dict[Tuple[str, str], int] = field(default_factory=dict)
    # Optional ink obstacles tested against moved pads (copper) & fab (body) separately
    ink_polys: List[Tuple[str, sh.Geometry]] = field(default_factory=list)
    ink_pad_gap_nm: int = 150_000
    ink_fab_gap_nm: int = 50_000


def norm_angle(deg: float) -> float:
    a = round(deg % 360.0, 6)
    return 0.0 if abs(a - 360.0) < 1e-6 or abs(a) < 1e-6 else a


def transformed_point(
    px: int, py: int, x0: int, y0: int, a0: float, x1: int, y1: int, a1: float
) -> Tuple[int, int]:
    """Exact KiCad 10 rotation in Y-down coordinates (verified 0.00 nm error on F & B)."""
    da = norm_angle(a0 - a1)
    dx = px - x0
    dy = py - y0
    if da == 0.0:
        rx, ry = dx, dy
    elif da == 90.0:
        rx, ry = -dy, dx
    elif da == 180.0:
        rx, ry = -dx, -dy
    elif da == 270.0:
        rx, ry = dy, -dx
    else:
        rad = math.radians(da)
        c, s = math.cos(rad), math.sin(rad)
        rx = round(c * dx - s * dy)
        ry = round(s * dx + c * dy)
    return int(x1 + rx), int(y1 + ry)


def transformed_bounds(
    bounds: Tuple[float, float, float, float],
    x0: int,
    y0: int,
    a0: float,
    x1: int,
    y1: int,
    a1: float,
) -> Optional[Tuple[float, float, float, float]]:
    """Exact O(1) AABB transform for cardinal rotations; returns None for arbitrary angles."""
    bx0, by0, bx1, by1 = bounds
    da = norm_angle(a0 - a1)
    if da == 0.0:
        dx = x1 - x0
        dy = y1 - y0
        return (bx0 + dx, by0 + dy, bx1 + dx, by1 + dy)
    if da == 90.0:
        return (x1 - (by1 - y0), y1 + (bx0 - x0), x1 - (by0 - y0), y1 + (bx1 - x0))
    if da == 180.0:
        return (x1 - (bx1 - x0), y1 - (by1 - y0), x1 - (bx0 - x0), y1 - (by0 - y0))
    if da == 270.0:
        return (x1 + (by0 - y0), y1 - (bx1 - x0), x1 + (by1 - y0), y1 - (bx0 - x0))
    return None


def transformed_poly(
    poly: sh.Geometry, x0: int, y0: int, a0: float, x1: int, y1: int, a1: float
) -> sh.Geometry:
    """Exact KiCad 10 polygon transform in integer nm (single-pass affine)."""
    da = norm_angle(a0 - a1)
    if da == 0.0:
        if x1 == x0 and y1 == y0:
            return poly
        return translate(poly, x1 - x0, y1 - y0)
    if da == 90.0:
        c, s = 0.0, 1.0
    elif da == 180.0:
        c, s = -1.0, 0.0
    elif da == 270.0:
        c, s = 0.0, -1.0
    else:
        rad = math.radians(da)
        c, s = math.cos(rad), math.sin(rad)
    xoff = x1 - c * x0 + s * y0
    yoff = y1 - s * x0 - c * y0
    return affine_transform(poly, (c, -s, s, c, xoff, yoff))


def part_court_at(part: PartSpec, pose: Pose) -> sh.Geometry:
    return transformed_poly(
        part.court0, part.x0_nm, part.y0_nm, part.ang0_deg, pose.x_nm, pose.y_nm, pose.ang_deg
    )


def part_fab_at(part: PartSpec, pose: Pose) -> Optional[sh.Geometry]:
    if part.fab0 is None or part.fab0.is_empty:
        return None
    return transformed_poly(
        part.fab0, part.x0_nm, part.y0_nm, part.ang0_deg, pose.x_nm, pose.y_nm, pose.ang_deg
    )


def part_pads_at(part: PartSpec, pose: Pose) -> List[Tuple[PadSpec, int, int, sh.Geometry]]:
    out = []
    for p in part.pads:
        nx, ny = transformed_point(
            p.x0_nm, p.y0_nm, part.x0_nm, part.y0_nm, part.ang0_deg, pose.x_nm, pose.y_nm, pose.ang_deg
        )
        pg = transformed_poly(
            p.poly0, part.x0_nm, part.y0_nm, part.ang0_deg, pose.x_nm, pose.y_nm, pose.ang_deg
        )
        out.append((p, nx, ny, pg))
    return out


def part_pad_xy_at(part: PartSpec, pad: PadSpec, pose: Pose) -> Tuple[int, int]:
    return transformed_point(
        pad.x0_nm, pad.y0_nm, part.x0_nm, part.y0_nm, part.ang0_deg, pose.x_nm, pose.y_nm, pose.ang_deg
    )


def _mst_edges(pts: List[Tuple[int, int]]) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """Prim MST over a small net's pin coordinates; returns exact segment list."""
    n = len(pts)
    if n < 2:
        return []
    if n == 2:
        return [(pts[0], pts[1])]
    in_tree = [False] * n
    in_tree[0] = True
    dist = [math.hypot(pts[i][0] - pts[0][0], pts[i][1] - pts[0][1]) for i in range(n)]
    parent = [0] * n
    edges = []
    for _ in range(n - 1):
        best = -1
        best_d = math.inf
        for i in range(n):
            if not in_tree[i] and dist[i] < best_d:
                best_d = dist[i]
                best = i
        if best < 0:
            break
        in_tree[best] = True
        edges.append((pts[parent[best]], pts[best]))
        bx, by = pts[best]
        for i in range(n):
            if not in_tree[i]:
                d = math.hypot(pts[i][0] - bx, pts[i][1] - by)
                if d < dist[i]:
                    dist[i] = d
                    parent[i] = best
    return edges


def count_ratsnest_crossings(
    spec: BoardSpec,
    poses: Dict[str, Pose],
    exclude_nets: Optional[Iterable[str]] = None,
    *,
    pad_lookup: Optional[Dict[Tuple[str, str], PadSpec]] = None,
) -> int:
    """Exact count of proper crossings among MST edges of signal/local nets.

    When `exclude_nets` is None, skips ground/return nets via `slime.nets.is_ground_net`.
    Uses int64 cross products (exact for boards well beyond KiCad's coordinate range)
    with a Python-int fallback if coordinates exceed safe int64 product bounds.
    """
    skip = set(exclude_nets) if exclude_nets is not None else None
    ax_l, ay_l, bx_l, by_l, nid_l = [], [], [], [], []
    if pad_lookup is None:
        pad_lookup = {}
        for r, p in spec.parts.items():
            for pd in p.pads:
                pad_lookup.setdefault((r, pd.num), pd)
    net_idx = 0
    for net in spec.nets:
        if len(net.pins) < 2 or len(net.pins) > 16:
            continue
        if skip is not None:
            if net.name in skip:
                continue
        elif is_ground_net(net.name):
            continue
        pts = []
        seen_xy = set()
        for r, pnum in net.pins:
            if r not in spec.parts or r not in poses:
                continue
            pd = pad_lookup.get((r, pnum))
            if pd is None:
                continue
            xy = part_pad_xy_at(spec.parts[r], pd, poses[r])
            if xy not in seen_xy:
                seen_xy.add(xy)
                pts.append(xy)
        net_idx += 1
        for u, v in _mst_edges(pts):
            ax_l.append(u[0]); ay_l.append(u[1])
            bx_l.append(v[0]); by_l.append(v[1])
            nid_l.append(net_idx)
    m = len(ax_l)
    if m < 2:
        return 0

    max_abs = max(
        max(abs(v) for v in ax_l),
        max(abs(v) for v in ay_l),
        max(abs(v) for v in bx_l),
        max(abs(v) for v in by_l),
    )
    # Safe int64 cross-product bound: (2*max_abs)^2 * 2 < 2^63 => max_abs <= 1_073_741_823 (~1073 mm)
    if max_abs > 1_000_000_000:
        count = 0
        for i in range(m):
            a1x, a1y, b1x, b1y, n1 = ax_l[i], ay_l[i], bx_l[i], by_l[i], nid_l[i]
            min1x, max1x = (a1x, b1x) if a1x <= b1x else (b1x, a1x)
            min1y, max1y = (a1y, b1y) if a1y <= b1y else (b1y, a1y)
            for j in range(i + 1, m):
                if n1 == nid_l[j]:
                    continue
                a2x, a2y, b2x, b2y = ax_l[j], ay_l[j], bx_l[j], by_l[j]
                if max1x <= (a2x if a2x <= b2x else b2x) or (a2x if a2x >= b2x else b2x) <= min1x:
                    continue
                if max1y <= (a2y if a2y <= b2y else b2y) or (a2y if a2y >= b2y else b2y) <= min1y:
                    continue
                if (
                    (a1x == a2x and a1y == a2y) or (a1x == b2x and a1y == b2y)
                    or (b1x == a2x and b1y == a2y) or (b1x == b2x and b1y == b2y)
                ):
                    continue
                d1 = (b1x - a1x) * (a2y - a1y) - (b1y - a1y) * (a2x - a1x)
                d2 = (b1x - a1x) * (b2y - a1y) - (b1y - a1y) * (b2x - a1x)
                d3 = (b2x - a2x) * (a1y - a2y) - (b2y - a2y) * (a1x - a2x)
                d4 = (b2x - a2x) * (b1y - a2y) - (b2y - a2y) * (b1x - a2x)
                if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
                    count += 1
        return count

    ax = np.asarray(ax_l, dtype=np.int64)
    ay = np.asarray(ay_l, dtype=np.int64)
    bx = np.asarray(bx_l, dtype=np.int64)
    by = np.asarray(by_l, dtype=np.int64)
    nid = np.asarray(nid_l, dtype=np.int32)

    minx = np.minimum(ax, bx)
    maxx = np.maximum(ax, bx)
    miny = np.minimum(ay, by)
    maxy = np.maximum(ay, by)

    # Upper-triangle bounding-box & different-net filter
    iu, ju = np.triu_indices(m, k=1)
    mask = (
        (nid[iu] != nid[ju])
        & (maxx[iu] > minx[ju]) & (maxx[ju] > minx[iu])
        & (maxy[iu] > miny[ju]) & (maxy[ju] > miny[iu])
    )
    if not mask.any():
        return 0
    i = iu[mask]
    j = ju[mask]
    a1x, a1y, b1x, b1y = ax[i], ay[i], bx[i], by[i]
    a2x, a2y, b2x, b2y = ax[j], ay[j], bx[j], by[j]
    # Exclude shared endpoints
    shared = (
        ((a1x == a2x) & (a1y == a2y)) | ((a1x == b2x) & (a1y == b2y))
        | ((b1x == a2x) & (b1y == a2y)) | ((b1x == b2x) & (b1y == b2y))
    )
    d1 = (b1x - a1x) * (a2y - a1y) - (b1y - a1y) * (a2x - a1x)
    d2 = (b1x - a1x) * (b2y - a1y) - (b1y - a1y) * (b2x - a1x)
    d3 = (b2x - a2x) * (a1y - a2y) - (b2y - a2y) * (a1x - a2x)
    d4 = (b2x - a2x) * (b1y - a2y) - (b2y - a2y) * (b1x - a2x)
    cross = (~shared) & (((d1 > 0) & (d2 < 0)) | ((d1 < 0) & (d2 > 0))) & (((d3 > 0) & (d4 < 0)) | ((d3 < 0) & (d4 > 0)))
    return int(cross.sum())


def _gap_violated(a: sh.Geometry, b: sh.Geometry, gap_nm: int) -> bool:
    """Return True when `a` and `b` violate `gap_nm` (interior overlap when `gap_nm == 0`)."""
    if gap_nm <= 0:
        return bool(a.intersects(b) and not a.touches(b))
    return bool(a.distance(b) < gap_nm - 1)


def verify_hard_geometry(spec: BoardSpec, poses: Dict[str, Pose]) -> List[str]:
    """Independent exact Shapely check: fixed anchors, outline, obstacles, courtyards, pads, ink, moving rules."""
    issues: List[str] = []
    if set(poses) != set(spec.parts):
        issues.append("reference set mismatch")
        return issues

    courts: Dict[str, sh.Geometry] = {}
    moved_refs = set()
    for r, part in spec.parts.items():
        pose = poses[r]
        if not math.isfinite(pose.ang_deg):
            issues.append(f"invalid_angle:{r}")
            courts[r] = sh.Polygon()
            continue
        if part.fixed:
            if pose.x_nm != part.x0_nm or pose.y_nm != part.y0_nm or norm_angle(pose.ang_deg) != norm_angle(part.ang0_deg):
                issues.append(f"fixed_moved:{r}")
        else:
            ang_norm = norm_angle(pose.ang_deg)
            if not part.can_rotate and ang_norm != norm_angle(part.ang0_deg):
                issues.append(f"forbidden_rotation:{r}")
            allowed_angs = {norm_angle(a) for a in part.allowed_angles}
            if part.allowed_angles and ang_norm not in allowed_angs:
                issues.append(f"forbidden_angle:{r}:{ang_norm}")
            if pose.x_nm != part.x0_nm or pose.y_nm != part.y0_nm or ang_norm != norm_angle(part.ang0_deg):
                moved_refs.add(r)
        courts[r] = part_court_at(part, pose)

    # Check movable parts against allowed_poly and obstacles
    for r, part in spec.parts.items():
        if part.fixed:
            continue
        c = courts[r]
        if c.is_empty:
            continue
        if not spec.allowed_poly.covers(c):
            issues.append(f"outside_allowed:{r}")
        for ob in spec.obstacles:
            if ob.poly.is_empty:
                continue
            d = c.distance(ob.poly)
            if d < ob.gap_nm - 1 or (ob.gap_nm == 0 and sh.relate_pattern(c, ob.poly, "T********")):
                issues.append(f"obstacle:{r}:{ob.id}:{d/NM:.4f}")

    # Check moving rules (e.g., CARTBOY L1 LX relief or unfixed PTH drills)
    for mr in spec.moving_rules:
        if not mr.owners:
            issues.append(f"moving_rule_missing_owner:{mr.id}")
            continue
        missing = [owner for owner in mr.owners if owner not in spec.parts or owner not in poses]
        if missing:
            issues.append(f"moving_rule_missing_owner:{mr.id}:{','.join(missing)}")
            continue
        deltas = []
        for owner in mr.owners:
            p = spec.parts[owner]
            q = poses[owner]
            deltas.append((q.x_nm - p.x0_nm, q.y_nm - p.y0_nm, norm_angle(q.ang_deg - p.ang0_deg)))
        if len(set(deltas)) != 1:
            issues.append(f"moving_rule_shear:{mr.id}")
            continue
        dx, dy, da = deltas[0]
        if mr.keep_angle_fixed and da != 0.0:
            issues.append(f"moving_rule_rotated:{mr.id}")
        p0 = spec.parts[mr.owners[0]]
        q0 = poses[mr.owners[0]]
        if mr.keep_angle_fixed or da == 0.0:
            poly = translate(mr.poly0, dx, dy)
        else:
            poly = transformed_poly(mr.poly0, p0.x0_nm, p0.y0_nm, p0.ang0_deg, q0.x_nm, q0.y_nm, q0.ang_deg)
        if not spec.edge_poly.covers(poly):
            issues.append(f"moving_rule_outside_edge:{mr.id}")
        for ob in spec.obstacles:
            if ob.kind in ("drill", "rule", "service") and not ob.poly.is_empty:
                if _gap_violated(poly, ob.poly, mr.gap_nm):
                    issues.append(f"moving_rule_obstacle:{mr.id}:{ob.id}")
        for r, c in courts.items():
            if r not in mr.owners and spec.parts[r].face == spec.face and not c.is_empty:
                if _gap_violated(poly, c, mr.gap_nm):
                    issues.append(f"moving_rule_court:{mr.id}:{r}")

    # Check all courtyard pairs
    refs = sorted(courts)
    geoms = [courts[r] for r in refs]
    tree = sh.STRtree(geoms)
    pairs = tree.query(geoms, predicate="dwithin", distance=spec.gap_nm + 1000)
    checked = set()
    for i, j in pairs.T:
        if i >= j:
            continue
        a, b = refs[i], refs[j]
        key = (a, b)
        if key in checked:
            continue
        checked.add(key)
        if spec.parts[a].fixed and spec.parts[b].fixed:
            continue
        if geoms[i].is_empty or geoms[j].is_empty:
            continue
        floor = spec.gap_nm
        if a not in moved_refs and b not in moved_refs and key in spec.fixed_pair_exceptions:
            floor = spec.fixed_pair_exceptions[key]
        d = geoms[i].distance(geoms[j])
        if d < floor - 1 or (floor == 0 and sh.relate_pattern(geoms[i], geoms[j], "T********")):
            issues.append(f"court_gap:{a}:{b}:{d/NM:.4f}")

    # Check foreign-net copper pad clearances for movable parts
    pad_items: List[Tuple[str, str, sh.Geometry]] = []
    for r, part in spec.parts.items():
        for pd, _, _, pg in part_pads_at(part, poses[r]):
            if not pg.is_empty:
                pad_items.append((r, pd.net, pg))
    if pad_items:
        pgeoms = [x[2] for x in pad_items]
        ptree = sh.STRtree(pgeoms)
        ppairs = ptree.query(pgeoms, predicate="dwithin", distance=spec.copper_gap_nm + 1000)
        for i, j in ppairs.T:
            if i >= j:
                continue
            ra, na, ga = pad_items[i]
            rb, nb, gb = pad_items[j]
            if ra == rb or (na and na == nb):
                continue
            if spec.parts[ra].fixed and spec.parts[rb].fixed:
                continue
            d = ga.distance(gb)
            if _gap_violated(ga, gb, spec.copper_gap_nm):
                issues.append(f"copper_gap:{ra}:{rb}:{d/NM:.4f}")

    # Check preserved permanent ink against moved parts (pads and fab)
    if spec.ink_polys and moved_refs:
        ink_geoms = [g for _, g in spec.ink_polys]
        itree = sh.STRtree(ink_geoms)
        for r in sorted(moved_refs):
            part = spec.parts[r]
            pose = poses[r]
            for pd, _, _, pg in part_pads_at(part, pose):
                if pg.is_empty:
                    continue
                for idx in itree.query(pg, predicate="dwithin", distance=spec.ink_pad_gap_nm + 1000):
                    d = pg.distance(ink_geoms[idx])
                    if d < spec.ink_pad_gap_nm - 1:
                        issues.append(f"ink_pad:{r}.{pd.num}:{spec.ink_polys[idx][0]}:{d/NM:.4f}")
            fb = part_fab_at(part, pose)
            if fb is not None and not fb.is_empty:
                for idx in itree.query(fb, predicate="dwithin", distance=spec.ink_fab_gap_nm + 1000):
                    d = fb.distance(ink_geoms[idx])
                    if d < spec.ink_fab_gap_nm - 1:
                        issues.append(f"ink_fab:{r}:{spec.ink_polys[idx][0]}:{d/NM:.4f}")

    return issues


def architectural_metrics(
    spec: BoardSpec,
    poses: Dict[str, Pose],
    module_map: Optional[Dict[str, str]] = None,
) -> Dict[str, float]:
    """Compute both electrical and quantitative architectural/visual craft metrics."""
    pad_lookup: Dict[Tuple[str, str], PadSpec] = {}
    for r, p in spec.parts.items():
        for pd in p.pads:
            pad_lookup.setdefault((r, pd.num), pd)

    # Extract internal Edge.Cuts slots (>=3 mm span) for geodesic detour auditing
    slot_boxes = []
    if hasattr(spec, "edge_poly") and spec.edge_poly is not None:
        polys = list(sh.get_parts(spec.edge_poly)) if hasattr(sh, "get_parts") else [spec.edge_poly]
        for ep in polys:
            if not hasattr(ep, "interiors"):
                continue
            for ring in ep.interiors:
                hx0, hy0, hx1, hy1 = sh.Polygon(ring).bounds
                w_mm, h_mm = (hx1 - hx0) / NM, (hy1 - hy0) / NM
                if max(w_mm, h_mm) >= 3.0:
                    slot_boxes.append((hx0 / NM, hy0 / NM, hx1 / NM, hy1 / NM, w_mm >= h_mm))

    def _slot_detour_edge_mm(a_nm, b_nm) -> float:
        if not slot_boxes:
            return 0.0
        x0, y0 = a_nm[0] / NM, a_nm[1] / NM
        x1, y1 = b_nm[0] / NM, b_nm[1] / NM
        straight = math.hypot(x1 - x0, y1 - y0)
        best = straight
        seg = sh.LineString([(x0, y0), (x1, y1)])
        for sx0, sy0, sx1, sy1, horiz in slot_boxes:
            if not seg.intersects(sh.box(sx0, sy0, sx1, sy1)):
                continue
            if horiz:
                yc = 0.5 * (sy0 + sy1)
                lx, rx = sx0 - 0.5, sx1 + 0.5
                d = min(math.hypot(x0 - lx, y0 - yc) + math.hypot(x1 - lx, y1 - yc),
                        math.hypot(x0 - rx, y0 - yc) + math.hypot(x1 - rx, y1 - yc))
            else:
                xc = 0.5 * (sx0 + sx1)
                ty, by = sy0 - 0.5, sy1 + 0.5
                d = min(math.hypot(x0 - xc, y0 - ty) + math.hypot(x1 - xc, y1 - ty),
                        math.hypot(x0 - xc, y0 - by) + math.hypot(x1 - xc, y1 - by))
            if d > best:
                best = d
        return max(0.0, best - straight)

    weighted_hpwl = 0.0
    local_loop_mm = 0.0
    bus_hpwl_mm = 0.0
    total_mst_mm = 0.0
    slot_detour_mm = 0.0
    slot_crossings = 0
    for net in spec.nets:
        pts = []
        for r, pnum in net.pins:
            if r not in spec.parts or r not in poses:
                continue
            pd = pad_lookup.get((r, pnum))
            if pd is None:
                continue
            pts.append(part_pad_xy_at(spec.parts[r], pd, poses[r]))
        if len(pts) < 2:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        hpwl = ((max(xs) - min(xs)) + (max(ys) - min(ys))) / NM
        mst_edges = _mst_edges(pts)
        mst = sum(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in mst_edges) / NM
        if slot_boxes and len(pts) <= 16:
            for a_pt, b_pt in mst_edges:
                det = _slot_detour_edge_mm(a_pt, b_pt)
                if det > 1.0:
                    slot_detour_mm += det
                    slot_crossings += 1
        weighted_hpwl += net.weight * hpwl
        if net.tier == 1:
            local_loop_mm += mst
        elif net.tier == 2:
            bus_hpwl_mm += hpwl
        if len(pts) <= 16:
            total_mst_mm += mst

    crossings = count_ratsnest_crossings(spec, poses, pad_lookup=pad_lookup)

    # Orientation coherence: within each role/module, fraction of 2-pin passives sharing dominant axis (H vs V)
    by_group: Dict[str, List[int]] = defaultdict(list)
    movable_two_pin = []
    for r, part in spec.parts.items():
        if part.fixed or not part.is_two_pin:
            continue
        ang = norm_angle(poses[r].ang_deg)
        # Axis 0 = horizontal (0 or 180), Axis 1 = vertical (90 or 270)
        axis = 0 if ang in (0.0, 180.0) else 1
        grp = module_map.get(r, part.role) if module_map else part.role
        by_group[grp].append(axis)
        movable_two_pin.append(r)

    if movable_two_pin:
        aligned_count = sum(max(axes.count(0), axes.count(1)) for axes in by_group.values())
        orientation_coherence = aligned_count / len(movable_two_pin)
    else:
        orientation_coherence = 1.0

    # Swiss-grid datum alignment: cluster movable X and Y centers (within 0.15 mm)
    mov_xs = sorted(poses[r].x_nm for r, p in spec.parts.items() if not p.fixed)
    mov_ys = sorted(poses[r].y_nm for r, p in spec.parts.items() if not p.fixed)

    def count_rails(vals: List[int], tol_nm: int = 150_000) -> int:
        if not vals:
            return 0
        rails = 1
        cur = vals[0]
        for v in vals[1:]:
            if v - cur > tol_nm:
                rails += 1
                cur = v
        return rails

    n_mov = len(mov_xs)
    x_rails = count_rails(mov_xs)
    y_rails = count_rails(mov_ys)
    # Alignment density: 1.0 means every part shares rails with many peers; lower distinct rails / n_mov is cleaner
    rail_economy = 1.0 - ((x_rails + y_rails) / max(1, 2 * n_mov))

    # Grid snap fraction (clean 0.25 mm grid)
    snapped_250 = sum(
        1 for r, p in spec.parts.items()
        if not p.fixed and (poses[r].x_nm % DEFAULT_GRID_NM == 0) and (poses[r].y_nm % DEFAULT_GRID_NM == 0)
    )
    grid_snap_fraction = snapped_250 / max(1, n_mov)

    # Inter-module breathing avenue (median gap between distinct movable module bounding boxes)
    avenue_mm = 0.0
    if module_map:
        mod_bounds: Dict[str, List[float]] = {}
        for r, p in spec.parts.items():
            if not p.fixed and r in module_map and not p.court0.is_empty:
                cb = part_court_at(p, poses[r]).bounds
                mid = module_map[r]
                cur_b = mod_bounds.get(mid)
                if cur_b is None:
                    mod_bounds[mid] = [cb[0], cb[1], cb[2], cb[3]]
                else:
                    if cb[0] < cur_b[0]:
                        cur_b[0] = cb[0]
                    if cb[1] < cur_b[1]:
                        cur_b[1] = cb[1]
                    if cb[2] > cur_b[2]:
                        cur_b[2] = cb[2]
                    if cb[3] > cur_b[3]:
                        cur_b[3] = cb[3]
        mboxes = [tuple(b) for b in mod_bounds.values()]
        if len(mboxes) >= 2:
            nearest = []
            for i, a in enumerate(mboxes):
                dmin = math.inf
                for j, b in enumerate(mboxes):
                    if j == i:
                        continue
                    dx = max(0.0, max(a[0] - b[2], b[0] - a[2]))
                    dy = max(0.0, max(a[1] - b[3], b[1] - a[3]))
                    d = math.hypot(dx, dy)
                    if d < dmin:
                        dmin = d
                nearest.append(dmin / NM)
            avenue_mm = float(np.median(nearest))

    from slime.physics.inductance import estimate_board_loop_inductance

    loop_phys = estimate_board_loop_inductance(spec, poses)
    return {
        "weighted_hpwl_mm": round(weighted_hpwl, 4),
        "local_loop_mm": round(local_loop_mm, 4),
        "loop_inductance_nh": loop_phys["loop_inductance_nh"],
        "loop_area_mm2": loop_phys["loop_area_mm2"],
        "bus_hpwl_mm": round(bus_hpwl_mm, 4),
        "signal_mst_mm": round(total_mst_mm, 4),
        "ratsnest_crossings": int(crossings),
        "slot_crossings": int(slot_crossings),
        "slot_detour_mm": round(slot_detour_mm, 4),
        "orientation_coherence": round(orientation_coherence, 4),
        "x_rails": int(x_rails),
        "y_rails": int(y_rails),
        "rail_economy": round(rail_economy, 4),
        "grid_snap_fraction": round(grid_snap_fraction, 4),
        "median_avenue_mm": round(avenue_mm, 4),
    }


@dataclass(frozen=True)
class BranchSpec:
    id: str
    net: str
    a: Tuple[str, str]  # (ref, pad_num)
    b: Tuple[str, str]  # (ref, pad_num)
    width_mm: float
    weight: float = 1.0
    front_only: bool = False


@dataclass(frozen=True)
class DetourResult:
    branch_id: str
    found: bool
    length_mm: float
    straight_mm: float
    straight_clear: bool
    detour_ratio: float
    path_mm: List[Tuple[float, float]]
