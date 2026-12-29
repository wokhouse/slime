"""Shared pure-geometry spatial legality, SAT occupancy, decoupling, and scoring helpers.

Pure NumPy + Shapely + slime.config/slime.model/slime.nets (zero pcbnew imports).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
import re
from typing import TYPE_CHECKING, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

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
    part_court_at,
    part_fab_at,
    part_pad_xy_at,
    part_pads_at,
    transformed_poly,
)
from slime.nets import classify_part_role, is_ground_net, is_power_net, signal_basename

if TYPE_CHECKING:
    from slime.synth import MacroTemplate

RULE_BLOCKING_KINDS = frozenset({"drill", "rule", "service"})
_REF_PREFIX_RE = re.compile(r"^([A-Za-z]+)")
_NON_IC_PARENT_PREFIXES = frozenset({"RN", "TP", "H", "MH", "FID", "MP", "NT", "R", "C", "L", "FB", "F", "RTH"})
_SUPPLY_RAIL_RE = re.compile(
    r"(?:^|[_-])(?:V\d+(?:V\d+)?|AVDD\w*|DVDD\w*|PVDD\w*|CVDD\w*|IOVDD\w*|VREF\w*|VMID\w*|VCP\w*|VPP\w*|VNN\w*|SYS|VSYS\w*|BAT\w*|VBAT\w*|LDO\w*|BUCK\w*|BOOST\w*|REG\w*|BIAS\w*|MBIAS\w*|CP_[PN]|V_[NSEW])(?:$|[_-])",
    re.IGNORECASE,
)


def _gap_violated(a: sh.Geometry, b: sh.Geometry, gap_nm: int) -> bool:
    """Return True when `a` and `b` violate `gap_nm` (interior overlap when `gap_nm == 0`)."""
    if gap_nm <= 0:
        return bool(a.intersects(b) and not a.touches(b))
    return bool(a.distance(b) < gap_nm - 1)


def _is_bypass_rail(net_name: str, net_tier: int, n_pins: int) -> bool:
    """Return True if `net_name` is a power/supply/reference/charge-pump rail suitable for bypass caps."""
    if not net_name or is_ground_net(net_name):
        return False
    if net_tier == 1 or n_pins > 20 or is_power_net(net_name):
        return True
    base = signal_basename(net_name)
    return bool(base and _SUPPLY_RAIL_RE.search(base))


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


def _extract_polygonal(geom: sh.Geometry) -> sh.Geometry:
    """Return only the polygonal components of a Shapely geometry (drops Point/LineString grazing)."""
    if geom is None or geom.is_empty:
        return sh.Polygon()
    if isinstance(geom, (sh.Polygon, sh.MultiPolygon)):
        return geom
    if isinstance(geom, sh.GeometryCollection):
        polys: List[sh.Polygon] = []
        for item in geom.geoms:
            sub = _extract_polygonal(item)
            if isinstance(sub, sh.Polygon) and not sub.is_empty:
                polys.append(sub)
            elif isinstance(sub, sh.MultiPolygon):
                polys.extend(p for p in sub.geoms if not p.is_empty)
        if not polys:
            return sh.Polygon()
        return polys[0] if len(polys) == 1 else sh.MultiPolygon(polys)
    return sh.Polygon()


def clip_keepout_to_board(poly: sh.Geometry, edge_poly: sh.Geometry) -> sh.Geometry:
    """Clip a keepout geometry to `edge_poly`, stripping stray 0D/1D boundary artifacts."""
    if poly is None or poly.is_empty or edge_poly is None or edge_poly.is_empty:
        return sh.Polygon()
    if edge_poly.covers(poly):
        return poly
    clipped = _extract_polygonal(poly.intersection(edge_poly))
    if not clipped.is_empty and not edge_poly.covers(clipped):
        # Guard against GEOS float64 intersection vertices sitting ~1e-9 nm outside curved edges.
        shrunk_edge = edge_poly.buffer(-10.0)
        if not shrunk_edge.is_empty:
            clipped = _extract_polygonal(clipped.intersection(shrunk_edge))
    return clipped


def detect_circle_center_nm(edge_poly: sh.Geometry) -> Optional[Tuple[int, int]]:
    """Detect the center (cx_nm, cy_nm) of a circular or notched-circular board outline.

    Uses the outer boundary's isoperimetric quotient (`>= 0.88`, cleanly separating circles
    and notched disks from squares `<= 0.785`) so internal cutouts/lanyard slots never fool it.
    """
    if edge_poly is None or edge_poly.is_empty:
        return None
    if isinstance(edge_poly, sh.Polygon):
        outer = sh.Polygon(edge_poly.exterior)
    elif isinstance(edge_poly, sh.MultiPolygon):
        largest = max(edge_poly.geoms, key=lambda p: p.area, default=None)
        if largest is None or largest.is_empty:
            return None
        outer = sh.Polygon(largest.exterior)
    else:
        return None
    x0, y0, x1, y1 = outer.bounds
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0:
        return None
    if max(w, h) / min(w, h) > 1.15:
        return None
    perim = outer.length
    if perim <= 0:
        return None
    circularity = (4.0 * math.pi * outer.area) / (perim * perim)
    if circularity < 0.88:
        return None
    return (round((x0 + x1) * 0.5), round((y0 + y1) * 0.5))


def part_min_pad_pitch_mm(part: PartSpec) -> float:
    """Return the minimum nonzero center-to-center pad pitch of `part` in mm."""
    pads = part.pads
    n = len(pads)
    if n < 2:
        return math.inf
    best = math.inf
    for i in range(n):
        xi, yi = pads[i].x0_nm, pads[i].y0_nm
        for j in range(i + 1, n):
            d = math.hypot(xi - pads[j].x0_nm, yi - pads[j].y0_nm)
            if d > 1000.0 and d < best:
                best = d
    return best / NM if math.isfinite(best) else math.inf


def fine_pitch_escape_standoff_nm(part: PartSpec, base_gap_nm: int) -> int:
    """Recommended soft pin-escape & silkscreen breathing standoff around multi-pin ICs."""
    if len(part.pads) < 8 or base_gap_nm < 150_000:
        return base_gap_nm
    pitch = part_min_pad_pitch_mm(part)
    if len(part.pads) >= 12 and pitch <= 0.55:
        return max(base_gap_nm, 420_000)
    if pitch <= 1.30:
        return max(base_gap_nm, 320_000)
    return base_gap_nm


def _ref_prefix(ref: str) -> str:
    clean = ref[4:] if ref.startswith("OPP_") else ref
    m = _REF_PREFIX_RE.match(clean)
    return m.group(1).upper() if m else ""


@dataclass(frozen=True)
class DecouplingAssignment:
    cap_ref: str
    rail: str
    cap_rail_pad: str
    cap_gnd_pad: str
    parent_ref: str
    parent_pad: str
    rail_pin_count: int


def find_decoupling_assignments(
    spec: BoardSpec,
    poses: Optional[Mapping[str, Pose]] = None,
    *,
    parent_overrides: Optional[Mapping[str, str]] = None,
    explicit_nuclei: Optional[Iterable[str]] = None,
) -> Dict[str, DecouplingAssignment]:
    """Identify movable 2-pin decoupling caps and match each to a specific parent IC supply pin.

    Handles wide power rails (`> 20` pins like `V33`), multi-pin rails (`4..20` pins like `V18`/`SYS`),
    and dedicated local bypass/bias nets (`2..3` pins like `VMID`/`MBIAS`/`CP_P`), spreading
    multiple caps cleanly across distinct supply pins of the same rail instead of piling them on one pin.
    """
    pad_lookup: Dict[Tuple[str, str], PadSpec] = {}
    for r, p in spec.parts.items():
        for pd in p.pads:
            pad_lookup.setdefault((r, pd.num), pd)

    net_by_name: Dict[str, NetSpec] = {n.name: n for n in spec.nets}
    rail_pins: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for net in spec.nets:
        if not net.name or is_ground_net(net.name):
            continue
        for pr, pn in net.pins:
            if pr in spec.parts and (pr, pn) in pad_lookup:
                rail_pins[net.name].append((pr, pn))

    nuclei_set: Set[str] = set(explicit_nuclei or ())

    def _is_ic_parent(ref: str) -> bool:
        part = spec.parts[ref]
        pref = _ref_prefix(ref)
        if pref in _NON_IC_PARENT_PREFIXES:
            return False
        role = classify_part_role(ref, len(part.pads))
        if role == "ic":
            return True
        return ref in nuclei_set or (len(part.pads) >= 5 and role not in ("mounting", "passive"))

    def _is_fallback_parent(ref: str) -> bool:
        part = spec.parts[ref]
        pref = _ref_prefix(ref)
        if pref in _NON_IC_PARENT_PREFIXES:
            return False
        role = classify_part_role(ref, len(part.pads))
        return role != "mounting" and (part.fixed or len(part.pads) >= 3)

    # Collect movable 2-pin decoupling caps grouped by non-GND rail
    caps_by_rail: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
    override_caps: Dict[str, Tuple[str, str, str, str]] = {}
    for r, part in sorted(spec.parts.items()):
        if part.fixed or not part.is_two_pin or len(part.pads) != 2:
            continue
        if parent_overrides and r in parent_overrides:
            par = parent_overrides[r]
            if par in spec.parts:
                gnd_pd = next((pd for pd in part.pads if is_ground_net(pd.net)), None)
                rail_pd = next((pd for pd in part.pads if pd.net and not is_ground_net(pd.net)), None)
                if rail_pd is not None:
                    override_caps[r] = (
                        rail_pd.net,
                        rail_pd.num,
                        gnd_pd.num if gnd_pd is not None else "",
                        par,
                    )
                continue
        if _ref_prefix(r) != "C":
            continue
        p0, p1 = part.pads[0], part.pads[1]
        g0, g1 = is_ground_net(p0.net), is_ground_net(p1.net)
        if g0 == g1:
            continue
        rail_pd, gnd_pd = (p1, p0) if g0 else (p0, p1)
        if not rail_pd.net:
            continue
        rnet = net_by_name.get(rail_pd.net)
        ntier = rnet.tier if rnet is not None else 3
        npins = len(rnet.pins) if rnet is not None else len(rail_pins.get(rail_pd.net, ()))
        if not _is_bypass_rail(rail_pd.net, ntier, npins):
            continue
        caps_by_rail[rail_pd.net].append((r, rail_pd.num, gnd_pd.num))

    def _pin_xy(ref: str, pnum: str, use_poses: bool) -> Tuple[float, float]:
        part = spec.parts[ref]
        pd = pad_lookup[(ref, pnum)]
        if use_poses and poses is not None and ref in poses:
            px, py = part_pad_xy_at(part, pd, poses[ref])
            return float(px), float(py)
        return float(pd.x0_nm), float(pd.y0_nm)

    out: Dict[str, DecouplingAssignment] = {}
    pin_load: Dict[Tuple[str, str], int] = defaultdict(int)
    ic_load: Dict[str, int] = defaultdict(int)

    # First honor explicit parent_overrides
    for cap_ref, (rail, cap_rpad, cap_gpad, par) in sorted(override_caps.items()):
        par_pins = [pn for pr, pn in rail_pins.get(rail, ()) if pr == par]
        if par_pins:
            cx, cy = _pin_xy(cap_ref, cap_rpad, use_poses=False)
            best_pn = min(
                par_pins,
                key=lambda pn: (
                    pin_load[(par, pn)],
                    math.hypot(cx - _pin_xy(par, pn, False)[0], cy - _pin_xy(par, pn, False)[1]),
                    pn,
                ),
            )
        else:
            best_pn = ""
        n_pins = len(net_by_name[rail].pins) if rail in net_by_name else 0
        out[cap_ref] = DecouplingAssignment(cap_ref, rail, cap_rpad, cap_gpad, par, best_pn, n_pins)
        if best_pn:
            pin_load[(par, best_pn)] += 1
        ic_load[par] += 1

    # Detect whether native cap positions are meaningfully spread (not all stacked at origin)
    all_cap_refs = [c[0] for cs in caps_by_rail.values() for c in cs]
    native_spread = 0.0
    if len(all_cap_refs) >= 2:
        nxs = [spec.parts[r].x0_nm for r in all_cap_refs]
        nys = [spec.parts[r].y0_nm for r in all_cap_refs]
        native_spread = max(max(nxs) - min(nxs), max(nys) - min(nys)) / NM
    use_native_hint = native_spread >= 1.0

    for rail, caps in sorted(caps_by_rail.items()):
        pins = rail_pins.get(rail, ())
        if not pins:
            continue
        ic_cands = [(pr, pn) for pr, pn in pins if _is_ic_parent(pr)]
        fb_cands = [(pr, pn) for pr, pn in pins if not _is_ic_parent(pr) and _is_fallback_parent(pr)]
        cands = ic_cands if ic_cands else fb_cands
        if not cands:
            continue
        # If there are more caps than IC pins (e.g. V33 with MK1/MK2 mics + ICs), allow fallback parents too
        if len(caps) > len(ic_cands) and fb_cands:
            cands = ic_cands + fb_cands

        n_pins = len(net_by_name[rail].pins) if rail in net_by_name else len(pins)
        use_poses_match = poses is not None or not use_native_hint

        # Sort caps by sharpest affinity to a single candidate pin so unmistakable
        # cap->pin pairs claim their parent first!
        def _cap_order(item: Tuple[str, str, str]) -> Tuple[float, str]:
            cref, crpad, _ = item
            cx0, cy0 = _pin_xy(cref, crpad, use_poses=use_poses_match)
            dists = sorted(
                math.hypot(cx0 - _pin_xy(pr, pn, use_poses_match)[0], cy0 - _pin_xy(pr, pn, use_poses_match)[1])
                for pr, pn in cands
            )
            return (dists[0], cref)

        for cref, crpad, cgpad in sorted(caps, key=_cap_order):
            cx_m, cy_m = _pin_xy(cref, crpad, use_poses=use_poses_match)

            def _cand_cost(item: Tuple[str, str]) -> Tuple[float, str, str]:
                pr, pn = item
                px_m, py_m = _pin_xy(pr, pn, use_poses=use_poses_match)
                base_d = math.hypot(cx_m - px_m, cy_m - py_m) / NM
                # Slight preference for real ICs over fallback connectors/mics, and spread across pins
                ic_pref = 0.0 if _is_ic_parent(pr) else 1.5
                crowd = (
                    (3.0 * pin_load[(pr, pn)] + 0.6 * ic_load[pr])
                    if poses is not None
                    else (4.5 * pin_load[(pr, pn)] + 1.2 * ic_load[pr])
                )
                # Small preference for real same-face parents over opposite-face virtual anchors
                opp_pen = 2.0 if pr.startswith("OPP_") else 0.0
                return (base_d + ic_pref + crowd + opp_pen, pr, pn)

            best_pr, best_pn = min(cands, key=_cand_cost)
            out[cref] = DecouplingAssignment(cref, rail, crpad, cgpad, best_pr, best_pn, n_pins)
            pin_load[(best_pr, best_pn)] += 1
            ic_load[best_pr] += 1

    return out


@dataclass(frozen=True)
class PartLocalGeom:
    """Pre-rotated geometry of a part anchored at origin (0, 0, ang_deg)."""

    ang_deg: float
    court: sh.Geometry
    court_bounds: Tuple[float, float, float, float]
    extents: Tuple[int, int, int, int]
    is_court_rect: bool
    pads: Tuple[Tuple[str, str, int, int, sh.Geometry, Tuple[float, float, float, float]], ...]
    pads_bounds: Optional[Tuple[float, float, float, float]]
    pad_axis_uv: Tuple[float, float]


def _geom_is_axis_rect(geom: sh.Geometry, bounds: Tuple[float, float, float, float]) -> bool:
    if not isinstance(geom, sh.Polygon) or geom.is_empty or geom.interiors:
        return False
    area = (bounds[2] - bounds[0]) * (bounds[3] - bounds[1])
    if area <= 0.0:
        return False
    return abs(geom.area - area) <= max(1.0, area * 1e-9)


class PartLocalCache:
    """Per-(part, angle) cache avoiding repeated Shapely rotations and `.bounds` recomputations."""

    def __init__(self, spec: BoardSpec):
        self.spec = spec
        self._cache: Dict[Tuple[str, float], PartLocalGeom] = {}
        self._fab_cache: Dict[Tuple[str, float], Optional[sh.Geometry]] = {}

    def get(self, ref: str, ang_deg: float) -> PartLocalGeom:
        ang = norm_angle(ang_deg)
        key = (ref, ang)
        entry = self._cache.get(key)
        if entry is not None:
            return entry
        part = self.spec.parts[ref]
        origin_pose = Pose(0, 0, ang)
        court = part_court_at(part, origin_pose)
        cb = court.bounds if not court.is_empty else (0.0, 0.0, 0.0, 0.0)
        ext = (math.floor(cb[0]), math.floor(cb[1]), math.ceil(cb[2]), math.ceil(cb[3]))
        is_rect = _geom_is_axis_rect(court, cb)
        pads_l: List[Tuple[str, str, int, int, sh.Geometry, Tuple[float, float, float, float]]] = []
        p_x0 = p_y0 = math.inf
        p_x1 = p_y1 = -math.inf
        for pd, px, py, pg in part_pads_at(part, origin_pose):
            if not pg.is_empty:
                pb = pg.bounds
                pads_l.append((pd.num, pd.net, px, py, pg, pb))
                if pb[0] < p_x0:
                    p_x0 = pb[0]
                if pb[1] < p_y0:
                    p_y0 = pb[1]
                if pb[2] > p_x1:
                    p_x1 = pb[2]
                if pb[3] > p_y1:
                    p_y1 = pb[3]
        pads_bounds = (p_x0, p_y0, p_x1, p_y1) if pads_l else None
        if len(pads_l) >= 2:
            ux = float(pads_l[1][2] - pads_l[0][2])
            uy = float(pads_l[1][3] - pads_l[0][3])
            mag = math.hypot(ux, uy)
            uv = (ux / mag, uy / mag) if mag > 1.0 else (1.0, 0.0)
        else:
            rad = math.radians(-ang)
            uv = (math.cos(rad), math.sin(rad))
        entry = PartLocalGeom(ang, court, cb, ext, is_rect, tuple(pads_l), pads_bounds, uv)
        self._cache[key] = entry
        return entry

    def fab(self, ref: str, ang_deg: float) -> Optional[sh.Geometry]:
        ang = norm_angle(ang_deg)
        key = (ref, ang)
        if key in self._fab_cache:
            return self._fab_cache[key]
        part = self.spec.parts[ref]
        fb = part_fab_at(part, Pose(0, 0, ang))
        self._fab_cache[key] = fb
        return fb


class FastStaticEnv:
    """Precomputed Shapely STRtrees + fixed-pad / obstacle masks for fast exact legality."""

    def __init__(self, spec: BoardSpec):
        self.spec = spec
        self.allowed = spec.allowed_poly
        sh.prepare(self.allowed)
        if spec.edge_poly is not None and not spec.edge_poly.is_empty:
            sh.prepare(spec.edge_poly)
        self.allowed_bounds = self.allowed.bounds

        # Static obstacle boxes + bounds
        self.static_obs: List[Tuple[sh.Geometry, int]] = []
        self.rule_obs_geoms: List[sh.Geometry] = []
        self.rule_obs_gaps: List[int] = []
        for ob in spec.obstacles:
            if ob.poly.is_empty:
                continue
            self.static_obs.append((ob.poly, ob.gap_nm))
            if ob.kind in RULE_BLOCKING_KINDS:
                self.rule_obs_geoms.append(ob.poly)
                self.rule_obs_gaps.append(ob.gap_nm)
        self.fixed_courts: List[Tuple[str, sh.Geometry]] = []
        for _r, p in spec.parts.items():
            if p.fixed and not p.court0.is_empty:
                self.static_obs.append((p.court0, spec.gap_nm))
                if p.face == spec.face:
                    self.fixed_courts.append((_r, p.court0))
        self.fixed_court_geoms = [g for _, g in self.fixed_courts]
        self.fixed_court_tree = sh.STRtree(self.fixed_court_geoms) if self.fixed_court_geoms else None
        self.obs_geoms = [g for g, _ in self.static_obs]
        self.obs_gaps = [gap for _, gap in self.static_obs]
        self.obs_bounds = [g.bounds for g in self.obs_geoms]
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
        self.fpad_bounds = [g.bounds for g in self.fpad_geoms]
        self.fpad_tree = sh.STRtree(self.fpad_geoms) if self.fpad_geoms else None

        # Preserved ink polys
        self.ink_geoms = [g for _, g in spec.ink_polys if not g.is_empty]
        self.ink_bounds = [g.bounds for g in self.ink_geoms]
        self.ink_tree = sh.STRtree(self.ink_geoms) if self.ink_geoms else None

        # Moving rule lookup by owner ref
        self.rules_by_ref: Dict[str, List] = defaultdict(list)
        for mr in spec.moving_rules:
            for owner in mr.owners:
                self.rules_by_ref[owner].append(mr)

        # Summed-area table (0.25 mm architectural grid!) for ultra-fast full-face Dual-SAT placement!
        self.sat_step = DEFAULT_GRID_NM
        xmin, ymin, xmax, ymax = self.allowed_bounds
        self.sat_x0 = math.floor(xmin / self.sat_step) * self.sat_step
        self.sat_y0 = math.floor(ymin / self.sat_step) * self.sat_step
        self.sat_nx = int(math.ceil((xmax - self.sat_x0) / self.sat_step)) + 2
        self.sat_ny = int(math.ceil((ymax - self.sat_y0) / self.sat_step)) + 2
        xs = self.sat_x0 + (np.arange(self.sat_nx, dtype=np.float64) + 0.5) * self.sat_step
        ys = self.sat_y0 + (np.arange(self.sat_ny, dtype=np.float64) + 0.5) * self.sat_step
        gx, gy = np.meshgrid(xs, ys, indexing="xy")
        shrunk = self.allowed.buffer(-10_000)
        board_poly = shrunk if not shrunk.is_empty else self.allowed
        ok_board = sh.contains_xy(board_poly, gx.ravel(), gy.ravel()).reshape(self.sat_ny, self.sat_nx)
        blocked = ~ok_board
        # Local-bbox slicing per obstacle avoids full-board raster scans on large boards.
        step = self.sat_step
        for og, ogap in self.static_obs:
            infl = og.buffer(ogap + 10_000)
            if infl.is_empty:
                continue
            ox0, oy0, ox1, oy1 = infl.bounds
            ix0 = max(0, (math.floor(ox0) - self.sat_x0) // step)
            iy0 = max(0, (math.floor(oy0) - self.sat_y0) // step)
            ix1 = min(self.sat_nx, (math.ceil(ox1) - self.sat_x0 + step - 1) // step + 1)
            iy1 = min(self.sat_ny, (math.ceil(oy1) - self.sat_y0 + step - 1) // step + 1)
            if ix0 < ix1 and iy0 < iy1:
                sub_gx = gx[iy0:iy1, ix0:ix1]
                sub_gy = gy[iy0:iy1, ix0:ix1]
                blocked[iy0:iy1, ix0:ix1] |= sh.contains_xy(infl, sub_gx.ravel(), sub_gy.ravel()).reshape(
                    iy1 - iy0, ix1 - ix0
                )
        self.static_grid = blocked
        self.sat_integral = build_integral_image(blocked)

    def build_dynamic_integral(
        self,
        placed_boxes: Sequence[Tuple[int, int, int, int]],
        gap_nm: int,
    ) -> np.ndarray:
        """Stamp `placed_boxes` onto static occupancy and return one reusable 2D integral image."""
        if not placed_boxes:
            return self.sat_integral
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
        return build_integral_image(dyn)

    def find_all_free_origins_from_integral(
        self,
        tpl: MacroTemplate,
        integral: np.ndarray,
    ) -> np.ndarray:
        """Query all free 0.25 mm origins for `tpl` against a prebuilt dynamic integral image."""
        step = self.sat_step
        nx, ny = self.sat_nx, self.sat_ny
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
            ok &= s == 0
            if not ok.any():
                return np.empty((0, 2), dtype=np.int64)
        ys_idx, xs_idx = np.nonzero(ok)
        if len(xs_idx) == 0:
            return np.empty((0, 2), dtype=np.int64)
        ox = self.sat_x0 + xs_idx.astype(np.int64) * step
        oy = self.sat_y0 + ys_idx.astype(np.int64) * step
        return np.column_stack((ox, oy))

    def find_all_free_origins_dual_sat(
        self,
        tpl: MacroTemplate,
        placed_boxes: List[Tuple[int, int, int, int]],
        gap_nm: int,
    ) -> np.ndarray:
        """In ~0.3 ms, find ALL 0.25 mm origins (ox, oy) clear of static + placed non-convex sub-boxes!"""
        integral = self.build_dynamic_integral(placed_boxes, gap_nm)
        return self.find_all_free_origins_from_integral(tpl, integral)

    def template_origin_legal(self, tpl: MacroTemplate, ox: int, oy: int) -> bool:
        """Exact static legality of placing template `tpl` with bbox min corner at (ox, oy)."""
        ax0, ay0, ax1, ay1 = self.allowed_bounds
        bx1, by1 = ox + tpl.width_nm, oy + tpl.height_nm
        box = sh.box(ox, oy, bx1, by1)
        rel_cbounds = getattr(tpl, "rel_court_bounds", None)
        # Fast bounding check against allowed_poly
        if ox < ax0 or oy < ay0 or bx1 > ax1 or by1 > ay1 or not self.allowed.covers(box):
            # Fall back to checking individual courtyards (for curved/notched board edges!)
            for r, c in tpl.rel_courts.items():
                if rel_cbounds is not None:
                    cx0, cy0, cx1, cy1 = rel_cbounds[r]
                    if cx0 + ox < ax0 or cy0 + oy < ay0 or cx1 + ox > ax1 or cy1 + oy > ay1:
                        return False
                if not self.allowed.covers(translate(c, ox, oy)):
                    return False

        # Check static obstacles against individual courtyards (bbox-filtered!)
        if self.obs_tree is not None:
            hits = self.obs_tree.query(box, predicate="dwithin", distance=self.max_obs_gap + 1000)
            if len(hits):
                shifted_courts: Dict[str, sh.Geometry] = {}
                for idx in hits:
                    og = self.obs_geoms[idx]
                    ogap = self.obs_gaps[idx]
                    ob0, ob1, ob2, ob3 = self.obs_bounds[idx]
                    for r, c in tpl.rel_courts.items():
                        if rel_cbounds is not None:
                            cx0, cy0, cx1, cy1 = rel_cbounds[r]
                            if (
                                cx1 + ox + ogap < ob0
                                or cx0 + ox - ogap > ob2
                                or cy1 + oy + ogap < ob1
                                or cy0 + oy - ogap > ob3
                            ):
                                continue
                        sc = shifted_courts.get(r)
                        if sc is None:
                            sc = translate(c, ox, oy)
                            shifted_courts[r] = sc
                        d = sc.distance(og)
                        if d < ogap - 1 or (ogap == 0 and sh.relate_pattern(sc, og, "T********")):
                            return False

        # Check fixed copper pads (bbox-filtered!)
        rel_pbounds = getattr(tpl, "rel_pad_bounds", None)
        if self.fpad_tree is not None:
            cg = self.spec.copper_gap_nm
            phits = self.fpad_tree.query(box, predicate="dwithin", distance=cg + 1000)
            if len(phits):
                for p_i, (_r, net, pg) in enumerate(tpl.rel_pads):
                    pb = rel_pbounds[p_i] if rel_pbounds is not None else pg.bounds
                    px0, py0, px1, py1 = pb[0] + ox, pb[1] + oy, pb[2] + ox, pb[3] + oy
                    spg = None
                    for idx in phits:
                        fnet = self.fixed_pads[idx][0]
                        if net and fnet == net:
                            continue
                        fb0, fb1, fb2, fb3 = self.fpad_bounds[idx]
                        if px1 + cg < fb0 or px0 - cg > fb2 or py1 + cg < fb1 or py0 - cg > fb3:
                            continue
                        if spg is None:
                            spg = translate(pg, ox, oy)
                        if spg.distance(self.fpad_geoms[idx]) < cg - 1:
                            return False

        # Check preserved permanent ink against moved pads and fab
        if self.ink_tree is not None:
            ink_pad_g = self.spec.ink_pad_gap_nm
            ink_fab_g = self.spec.ink_fab_gap_nm
            ink_q = max(ink_pad_g, ink_fab_g) + 1000
            ihits = self.ink_tree.query(box, predicate="dwithin", distance=ink_q)
            if len(ihits):
                for p_i, (_r, _, pg) in enumerate(tpl.rel_pads):
                    pb = rel_pbounds[p_i] if rel_pbounds is not None else pg.bounds
                    px0, py0, px1, py1 = pb[0] + ox, pb[1] + oy, pb[2] + ox, pb[3] + oy
                    spg = None
                    for idx in ihits:
                        ib0, ib1, ib2, ib3 = self.ink_bounds[idx]
                        if px1 + ink_pad_g < ib0 or px0 - ink_pad_g > ib2 or py1 + ink_pad_g < ib1 or py0 - ink_pad_g > ib3:
                            continue
                        if spg is None:
                            spg = translate(pg, ox, oy)
                        if spg.distance(self.ink_geoms[idx]) < ink_pad_g - 1:
                            return False
                for _r, fb in tpl.rel_fabs.items():
                    sfb = translate(fb, ox, oy)
                    for idx in ihits:
                        if sfb.distance(self.ink_geoms[idx]) < ink_fab_g - 1:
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
                    p0 = self.spec.parts.get(owner0)
                    if p0 is None or not p0.fixed:
                        continue
                    pr = self.spec.parts[r]
                    qr = tpl.rel_poses[r]
                    if (
                        ox + qr.x_nm - pr.x0_nm,
                        oy + qr.y_nm - pr.y0_nm,
                        norm_angle(qr.ang_deg - pr.ang0_deg),
                    ) != (0, 0, 0.0):
                        return False
                    mpoly = mr.poly0
                if not self.spec.edge_poly.covers(mpoly):
                    return False
                if self.rule_obs_tree is not None:
                    for idx in self.rule_obs_tree.query(mpoly, predicate="dwithin", distance=mr.gap_nm + 1000):
                        if _gap_violated(mpoly, self.rule_obs_geoms[idx], mr.gap_nm):
                            return False
                if self.fixed_court_tree is not None:
                    for idx in self.fixed_court_tree.query(mpoly, predicate="dwithin", distance=mr.gap_nm + 1000):
                        fref, fc = self.fixed_courts[idx]
                        if fref not in mr.owners and _gap_violated(mpoly, fc, mr.gap_nm):
                            return False
        return True


def part_legal_exact(
    spec: BoardSpec,
    env: FastStaticEnv,
    placed_courts: Mapping[str, sh.Geometry],
    placed_pads: Mapping[str, Sequence[Tuple[str, sh.Geometry]]],
    ref: str,
    pose: Pose,
    *,
    rigid_extra: Optional[List[Tuple[str, Pose]]] = None,
    placed_poses: Optional[Mapping[str, Pose]] = None,
    local_cache: Optional[PartLocalCache] = None,
    placed_court_bounds: Optional[Mapping[str, Tuple[float, float, float, float]]] = None,
    placed_pad_bounds: Optional[Mapping[str, Sequence[Tuple[str, float, float, float, float, sh.Geometry]]]] = None,
    placed_pad_envelopes: Optional[Mapping[str, Tuple[float, float, float, float]]] = None,
    ignore_refs: Optional[Set[str]] = None,
) -> bool:
    """Fast bbox-filtered exact Shapely legality check for placing `ref` (plus optional rigid partners)."""
    group = [(ref, pose)] + (rigid_extra or [])
    g_refs = {r for r, _ in group}
    if ignore_refs:
        g_refs |= ignore_refs
    gap_nm = spec.gap_nm
    cg = spec.copper_gap_nm
    ax0, ay0, ax1, ay1 = env.allowed_bounds
    cand_courts: Dict[str, sh.Geometry] = {}

    for r, q in group:
        part = spec.parts[r]
        if local_cache is not None:
            loc = local_cache.get(r, q.ang_deg)
            lcb = loc.court_bounds
            cb0, cb1, cb2, cb3 = lcb[0] + q.x_nm, lcb[1] + q.y_nm, lcb[2] + q.x_nm, lcb[3] + q.y_nm
            if cb0 < ax0 or cb1 < ay0 or cb2 > ax1 or cb3 > ay1:
                return False
            c = sh.box(cb0, cb1, cb2, cb3) if loc.is_court_rect else translate(loc.court, q.x_nm, q.y_nm)
        else:
            c = part_court_at(part, q)
            cb0, cb1, cb2, cb3 = c.bounds
            if cb0 < ax0 or cb1 < ay0 or cb2 > ax1 or cb3 > ay1:
                return False
        cand_courts[r] = c
        if not env.allowed.covers(c):
            return False

        # Against already-placed movable courtyards (cached numeric bounds reject 99% instantly)
        if placed_court_bounds is not None:
            for pr, pb in placed_court_bounds.items():
                if pr in g_refs:
                    continue
                if cb2 + gap_nm < pb[0] or cb0 - gap_nm > pb[2] or cb3 + gap_nm < pb[1] or cb1 - gap_nm > pb[3]:
                    continue
                if _gap_violated(c, placed_courts[pr], gap_nm):
                    return False
        else:
            for pr, pc in placed_courts.items():
                if pr in g_refs:
                    continue
                pb = pc.bounds
                if cb2 + gap_nm < pb[0] or cb0 - gap_nm > pb[2] or cb3 + gap_nm < pb[1] or cb1 - gap_nm > pb[3]:
                    continue
                if _gap_violated(c, pc, gap_nm):
                    return False

        # Against static obstacles + fixed part courtyards
        if env.obs_tree is not None:
            for idx in env.obs_tree.query(c, predicate="dwithin", distance=env.max_obs_gap + 1000):
                og = env.obs_geoms[idx]
                ogap = env.obs_gaps[idx]
                ob0, ob1, ob2, ob3 = env.obs_bounds[idx]
                if cb2 + ogap < ob0 or cb0 - ogap > ob2 or cb3 + ogap < ob1 or cb1 - ogap > ob3:
                    continue
                d = c.distance(og)
                if d < ogap - 1 or (ogap == 0 and sh.relate_pattern(c, og, "T********")):
                    return False

        # Against fixed pads, placed movable pads, and permanent ink
        if local_cache is not None:
            loc_p = local_cache.get(r, q.ang_deg)
            p_env = (
                (
                    loc_p.pads_bounds[0] + q.x_nm,
                    loc_p.pads_bounds[1] + q.y_nm,
                    loc_p.pads_bounds[2] + q.x_nm,
                    loc_p.pads_bounds[3] + q.y_nm,
                )
                if loc_p.pads_bounds is not None
                else None
            )
            pad_query_geom = sh.box(*p_env) if p_env is not None else None
        else:
            p_env = (cb0, cb1, cb2, cb3)
            pad_query_geom = c

        fpad_hits = (
            env.fpad_tree.query(pad_query_geom, predicate="dwithin", distance=cg + 1000)
            if (env.fpad_tree is not None and pad_query_geom is not None)
            else ()
        )
        ink_pad_hits = (
            env.ink_tree.query(pad_query_geom, predicate="dwithin", distance=spec.ink_pad_gap_nm + 1000)
            if (env.ink_tree is not None and pad_query_geom is not None)
            else ()
        )
        # Filter placed movable parts whose pad envelope comes within cg of our pad envelope
        near_pad_parts: List[str] = []
        if p_env is not None:
            pe0, pe1, pe2, pe3 = p_env
            if placed_pad_envelopes is not None:
                for pr, pb in placed_pad_envelopes.items():
                    if pr not in g_refs and not (
                        pe2 + cg < pb[0] or pe0 - cg > pb[2] or pe3 + cg < pb[1] or pe1 - cg > pb[3]
                    ):
                        near_pad_parts.append(pr)
            else:
                near_pad_parts = [pr for pr in placed_pads if pr not in g_refs]

        if len(fpad_hits) or len(ink_pad_hits) or near_pad_parts:
            if local_cache is not None:
                loc = local_cache.get(r, q.ang_deg)
                for _pnum, pnet, _px, _py, lpg, lpb in loc.pads:
                    pgb0, pgb1, pgb2, pgb3 = (
                        lpb[0] + q.x_nm,
                        lpb[1] + q.y_nm,
                        lpb[2] + q.x_nm,
                        lpb[3] + q.y_nm,
                    )
                    pg: Optional[sh.Geometry] = None
                    for idx in fpad_hits:
                        fnet = env.fixed_pads[idx][0]
                        if pnet and fnet == pnet:
                            continue
                        fb0, fb1, fb2, fb3 = env.fpad_bounds[idx]
                        if pgb2 + cg < fb0 or pgb0 - cg > fb2 or pgb3 + cg < fb1 or pgb1 - cg > fb3:
                            continue
                        if pg is None:
                            pg = translate(lpg, q.x_nm, q.y_nm)
                        if pg.distance(env.fpad_geoms[idx]) < cg - 1:
                            return False
                    if placed_pad_bounds is not None:
                        for pr in near_pad_parts:
                            for onet, ob0, ob1, ob2, ob3, opg in placed_pad_bounds.get(pr, ()):
                                if pnet and onet == pnet:
                                    continue
                                if pgb2 + cg < ob0 or pgb0 - cg > ob2 or pgb3 + cg < ob1 or pgb1 - cg > ob3:
                                    continue
                                if pg is None:
                                    pg = translate(lpg, q.x_nm, q.y_nm)
                                if pg.distance(opg) < cg - 1:
                                    return False
                    else:
                        for pr in near_pad_parts:
                            for onet, opg in placed_pads.get(pr, ()):
                                if pnet and onet == pnet:
                                    continue
                                ob0, ob1, ob2, ob3 = opg.bounds
                                if pgb2 + cg < ob0 or pgb0 - cg > ob2 or pgb3 + cg < ob1 or pgb1 - cg > ob3:
                                    continue
                                if pg is None:
                                    pg = translate(lpg, q.x_nm, q.y_nm)
                                if pg.distance(opg) < cg - 1:
                                    return False
                    if len(ink_pad_hits):
                        ipg = spec.ink_pad_gap_nm
                        for idx in ink_pad_hits:
                            ib0, ib1, ib2, ib3 = env.ink_bounds[idx]
                            if pgb2 + ipg < ib0 or pgb0 - ipg > ib2 or pgb3 + ipg < ib1 or pgb1 - ipg > ib3:
                                continue
                            if pg is None:
                                pg = translate(lpg, q.x_nm, q.y_nm)
                            if pg.distance(env.ink_geoms[idx]) < ipg - 1:
                                return False
            else:
                for pd, _, _, pg in part_pads_at(part, q):
                    if pg.is_empty:
                        continue
                    pgb0, pgb1, pgb2, pgb3 = pg.bounds
                    for idx in fpad_hits:
                        fnet = env.fixed_pads[idx][0]
                        if pd.net and fnet == pd.net:
                            continue
                        fb0, fb1, fb2, fb3 = env.fpad_bounds[idx]
                        if pgb2 + cg < fb0 or pgb0 - cg > fb2 or pgb3 + cg < fb1 or pgb1 - cg > fb3:
                            continue
                        if pg.distance(env.fpad_geoms[idx]) < cg - 1:
                            return False
                    for pr in near_pad_parts:
                        for onet, opg in placed_pads.get(pr, ()):
                            if pd.net and onet == pd.net:
                                continue
                            ob0, ob1, ob2, ob3 = opg.bounds
                            if pgb2 + cg < ob0 or pgb0 - cg > ob2 or pgb3 + cg < ob1 or pgb1 - cg > ob3:
                                continue
                            if pg.distance(opg) < cg - 1:
                                return False
                    if len(ink_pad_hits):
                        ipg = spec.ink_pad_gap_nm
                        for idx in ink_pad_hits:
                            if pg.distance(env.ink_geoms[idx]) < ipg - 1:
                                return False

        # Only transform fab geometry when permanent ink polygons actually exist!
        if env.ink_tree is not None:
            lfb = local_cache.fab(r, q.ang_deg) if local_cache is not None else part_fab_at(part, q)
            if lfb is not None and not lfb.is_empty:
                fb = translate(lfb, q.x_nm, q.y_nm) if local_cache is not None else lfb
                for idx in env.ink_tree.query(fb, predicate="dwithin", distance=spec.ink_fab_gap_nm + 1000):
                    if fb.distance(env.ink_geoms[idx]) < spec.ink_fab_gap_nm - 1:
                        return False

    # Moving rule zones owned by or interacting with `group`
    for mr in spec.moving_rules:
        if not mr.owners:
            continue
        if set(mr.owners) <= g_refs:
            o0 = mr.owners[0]
            if o0 not in spec.parts:
                return False
            p0 = spec.parts[o0]
            q0 = next(q for r, q in group if r == o0)
            da = norm_angle(q0.ang_deg - p0.ang0_deg)
            if mr.keep_angle_fixed and da != 0.0:
                return False
            if mr.keep_angle_fixed or da == 0.0:
                mp = translate(mr.poly0, q0.x_nm - p0.x0_nm, q0.y_nm - p0.y0_nm)
            else:
                mp = transformed_poly(mr.poly0, p0.x0_nm, p0.y0_nm, p0.ang0_deg, q0.x_nm, q0.y_nm, q0.ang_deg)
            if not spec.edge_poly.covers(mp):
                return False
            if env.rule_obs_tree is not None:
                for idx in env.rule_obs_tree.query(mp, predicate="dwithin", distance=mr.gap_nm + 1000):
                    if _gap_violated(mp, env.rule_obs_geoms[idx], mr.gap_nm):
                        return False
            if env.fixed_court_tree is not None:
                for idx in env.fixed_court_tree.query(mp, predicate="dwithin", distance=mr.gap_nm + 1000):
                    fref, fc = env.fixed_courts[idx]
                    if fref not in mr.owners and _gap_violated(mp, fc, mr.gap_nm):
                        return False
            mpb = mp.bounds
            for pr, pc in placed_courts.items():
                if pr not in mr.owners and spec.parts[pr].face == spec.face:
                    pb = placed_court_bounds[pr] if placed_court_bounds is not None else pc.bounds
                    if mpb[2] + mr.gap_nm < pb[0] or mpb[0] - mr.gap_nm > pb[2] or mpb[3] + mr.gap_nm < pb[1] or mpb[1] - mr.gap_nm > pb[3]:
                        continue
                    if _gap_violated(mp, pc, mr.gap_nm):
                        return False
        elif all(o in placed_courts and o in spec.parts for o in mr.owners):
            o0 = mr.owners[0]
            p0 = spec.parts[o0]
            q0 = placed_poses.get(o0) if placed_poses is not None else None
            if q0 is not None:
                da = norm_angle(q0.ang_deg - p0.ang0_deg)
                if mr.keep_angle_fixed or da == 0.0:
                    mp = translate(mr.poly0, q0.x_nm - p0.x0_nm, q0.y_nm - p0.y0_nm)
                else:
                    mp = transformed_poly(mr.poly0, p0.x0_nm, p0.y0_nm, p0.ang0_deg, q0.x_nm, q0.y_nm, q0.ang_deg)
            else:
                b0 = p0.court0.bounds
                b1 = placed_court_bounds[o0] if placed_court_bounds is not None else placed_courts[o0].bounds
                mp = translate(mr.poly0, round(b1[0] - b0[0]), round(b1[1] - b0[1]))
            mpb = mp.bounds
            for r, _q in group:
                if r not in mr.owners and spec.parts[r].face == spec.face:
                    rc = cand_courts[r]
                    rb = rc.bounds
                    if mpb[2] + mr.gap_nm < rb[0] or mpb[0] - mr.gap_nm > rb[2] or mpb[3] + mr.gap_nm < rb[1] or mpb[1] - mr.gap_nm > rb[3]:
                        continue
                    if _gap_violated(rc, mp, mr.gap_nm):
                        return False
    return True
