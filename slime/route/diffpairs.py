"""Biomimetic Ribbon-Physarum + Unified PathFinder differential-pair routing and phase tuning.

Architecture (zero `pcbnew` dependency — pure geometry + ExtractedBoard contracts):
1. 4-tier anti-brittle pair decision router (`discover_diff_pairs`):
   explicit config/netclass -> suffix-isolated grammar + deny-list -> PCB topology sanity
   checks (shared endpoints, series C/R/CMC chains, pin adjacency, short-leg exemption) ->
   high-speed vs low-speed priority.
2. Continuous integer-nm `±(w + g)/2` octilinear centerline splitter (`split_ribbon_to_pair`):
   pre-split corner conditioning -> exact Z_2 handedness detection (zero-extra-via flip across
   existing layer transitions, or staggered 45° crossover) -> parallel twin tracks + symmetric
   via pairs + verified bare-pad escape stubs -> strict DRC gate with graceful single-hop demotion.
3. Post-cleanup coupling-derated, skew-local phase tuning (`tune_diff_pair_skew`):
   sparse (>= 3W) 45°-trapezoidal bumps placed near the skew source away from the partner track,
   binary-searched against exact Shapely clearance.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import shapely as sh

from slime.nets import (
    find_diff_pairs,
    is_ground_net,
    is_high_speed_diff_stem,
    is_power_net,
    ref_prefix,
)
from slime.route.components import ExactViaChecker
from slime.route.extract import ExtractedBoard, PadInfo
from slime.sexpr_io import DruRulesSummary

TrackSeg = Tuple[str, int, float, Tuple[float, float], Tuple[float, float]]
ViaPt = Tuple[str, float, float]

_SERIES_PASSIVE_PREFIXES = frozenset({"R", "C", "L", "FB"})
_TAN_22_5 = math.tan(math.pi / 8.0)  # ~0.41421356
_SQRT2 = math.sqrt(2.0)


@dataclass(frozen=True)
class PairHop:
    """One coupled differential-pair trunk between paired launch endpoints A and B."""

    hop_id: str
    pair_id: str
    p_net: str
    n_net: str
    p_pad_a: str
    n_pad_a: str
    p_pad_b: str
    n_pad_b: str
    width_mm: float
    gap_mm: float
    via_gap_mm: float
    ribbon_w_um: int
    priority: str  # "high_speed" | "low_speed"
    source: str
    skew_max_mm: float = 0.12
    setback_mm: float = 0.45

    @property
    def offset_mm(self) -> float:
        return 0.5 * (self.width_mm + self.gap_mm)


@dataclass
class PairDiscoveryResult:
    hops: List[PairHop] = field(default_factory=list)
    pair_nets: Set[str] = field(default_factory=set)
    hs_nets: Set[str] = field(default_factory=set)
    extra_ribbon_widths_um: List[int] = field(default_factory=list)
    decisions: List[Dict[str, Any]] = field(default_factory=list)


def _pad_dist(a: PadInfo, b: PadInfo) -> float:
    return math.hypot(a.xy_mm[0] - b.xy_mm[0], a.xy_mm[1] - b.xy_mm[1])


def _find_paired_endpoints(
    eb: ExtractedBoard,
    p_net: str,
    n_net: str,
    *,
    max_same_ref_sep_mm: float = 4.2,
    max_series_passive_sep_mm: float = 5.0,
) -> Tuple[List[Tuple[str, str, Tuple[float, float], str]], Optional[str]]:
    """Locate paired `(p_pad_key, n_pad_key, midpoint_mm, kind)` endpoints for `(p_net, n_net)`.

    Returns `(endpoints, reject_reason)`. Checks for cross-pair capacitors (charge pumps) and
    matches either same-footprint adjacent pins or paired 2-pin series passives (`C*`/`R*`/`L*`/`FB*`).
    """
    p_keys = [pk for pk in eb.net_pads.get(p_net, ()) if pk in eb.pads]
    n_keys = [pk for pk in eb.net_pads.get(n_net, ()) if pk in eb.pads]
    if not p_keys or not n_keys:
        return [], "missing_pads"
    if len(p_keys) > 8 or len(n_keys) > 8:
        return [], "high_fanout"

    p_by_ref: Dict[str, List[PadInfo]] = defaultdict(list)
    n_by_ref: Dict[str, List[PadInfo]] = defaultdict(list)
    for pk in p_keys:
        p_by_ref[eb.pads[pk].ref].append(eb.pads[pk])
    for nk in n_keys:
        n_by_ref[eb.pads[nk].ref].append(eb.pads[nk])

    # Reject cross-pair shunt capacitors (e.g., charge pump C between P and N)
    shared_refs = set(p_by_ref) & set(n_by_ref)
    for ref in shared_refs:
        if ref_prefix(ref) == "C":
            ref_pad_cnt = sum(1 for pd in eb.pads.values() if pd.ref == ref)
            if ref_pad_cnt == 2:
                return [], f"cross_capacitor:{ref}"

    endpoints: List[Tuple[str, str, Tuple[float, float], str]] = []
    used_p: Set[str] = set()
    used_n: Set[str] = set()

    # 1. Same-component paired pins (ICs, connectors, 4-pin CMCs, ESD arrays)
    for ref in sorted(shared_refs):
        # Greedy closest pairing within same component
        cands = []
        for pp in p_by_ref[ref]:
            for np_ in n_by_ref[ref]:
                d = _pad_dist(pp, np_)
                if d <= max_same_ref_sep_mm:
                    cands.append((d, pp.key, np_.key, pp, np_))
        cands.sort(key=lambda x: x[0])
        for _d, pk, nk, pp, np_ in cands:
            if pk in used_p or nk in used_n:
                continue
            used_p.add(pk)
            used_n.add(nk)
            mid = (0.5 * (pp.xy_mm[0] + np_.xy_mm[0]), 0.5 * (pp.xy_mm[1] + np_.xy_mm[1]))
            endpoints.append((pk, nk, mid, f"same_ref:{ref}"))

    # 2. Paired 2-pin series passives (e.g. PCIe AC-coupling C102/C103 or USB 22R R1/R2)
    rem_p = [eb.pads[pk] for pk in p_keys if pk not in used_p and ref_prefix(eb.pads[pk].ref) in _SERIES_PASSIVE_PREFIXES]
    rem_n = [eb.pads[nk] for nk in n_keys if nk not in used_n and ref_prefix(eb.pads[nk].ref) in _SERIES_PASSIVE_PREFIXES]
    if rem_p and rem_n:
        pcands = []
        for pp in rem_p:
            pfx = ref_prefix(pp.ref)
            for np_ in rem_n:
                if ref_prefix(np_.ref) != pfx or pp.ref == np_.ref:
                    continue
                d = _pad_dist(pp, np_)
                if d <= max_series_passive_sep_mm:
                    pcands.append((d, pp.key, np_.key, pp, np_))
        pcands.sort(key=lambda x: x[0])
        for _d, pk, nk, pp, np_ in pcands:
            if pk in used_p or nk in used_n:
                continue
            used_p.add(pk)
            used_n.add(nk)
            mid = (0.5 * (pp.xy_mm[0] + np_.xy_mm[0]), 0.5 * (pp.xy_mm[1] + np_.xy_mm[1]))
            endpoints.append((pk, nk, mid, f"series_passive:{pp.ref}/{np_.ref}"))

    if len(endpoints) < 2:
        return [], "unrelated_endpoints"

    # If >2 endpoints exist (e.g. ESD diode or TP along the pair), select the two farthest endpoints
    # as the primary coupled trunk; side taps remain single-ended branches.
    if len(endpoints) > 2:
        best_pair = (0, 1)
        best_d = -1.0
        for i in range(len(endpoints)):
            for j in range(i + 1, len(endpoints)):
                d = math.hypot(endpoints[i][2][0] - endpoints[j][2][0], endpoints[i][2][1] - endpoints[j][2][1])
                if d > best_d:
                    best_d = d
                    best_pair = (i, j)
        endpoints = [endpoints[best_pair[0]], endpoints[best_pair[1]]]

    return endpoints, None


def _pick_pair_dimensions(
    eb: ExtractedBoard,
    p_net: str,
    n_net: str,
    p_pad_a: PadInfo,
    n_pad_a: PadInfo,
    p_pad_b: PadInfo,
    n_pad_b: PadInfo,
    pro_class_specs: Mapping[str, Mapping[str, float]],
    dru: Optional[DruRulesSummary],
) -> Tuple[float, float, float]:
    """Choose safe `(width_mm, gap_mm, via_gap_mm)` honoring explicit netclasses while guarding stale defaults."""
    min_w_mm = eb.width_um[0] / 1000.0
    clr_mm = eb.clearance_um / 1000.0
    w_mm = max(min_w_mm, 0.15 if eb.copper_count >= 4 else 0.18)
    gap_mm = max(clr_mm, 0.15 if eb.copper_count >= 4 else 0.18)
    via_gap_mm = max(clr_mm, eb.hole_to_hole_um / 1000.0)

    # Prefer explicit non-Default netclass diff_pair dimensions from .kicad_pro
    nc_map = getattr(eb, "net_classes", None) or {}
    cnames = (nc_map.get(p_net, set()) | nc_map.get(n_net, set())) - {"Default"}
    for cn in sorted(cnames):
        spec = pro_class_specs.get(cn)
        if not spec:
            continue
        if spec.get("diff_pair_width", 0.0) > 0:
            w_mm = max(min_w_mm, float(spec["diff_pair_width"]))
        if spec.get("diff_pair_gap", 0.0) > 0:
            gap_mm = max(clr_mm, float(spec["diff_pair_gap"]))
        if spec.get("diff_pair_via_gap", 0.0) > 0:
            via_gap_mm = max(clr_mm, float(spec["diff_pair_via_gap"]))

    if dru is not None:
        if dru.diff_pair_width_um > 0:
            w_mm = max(w_mm, dru.diff_pair_width_um / 1000.0)
        if dru.diff_pair_gap_um > 0:
            gap_mm = max(gap_mm, dru.diff_pair_gap_um / 1000.0)
        if dru.diff_pair_via_gap_um > 0:
            via_gap_mm = max(via_gap_mm, dru.diff_pair_via_gap_um / 1000.0)

    # Guard against stale oversized .kicad_pro presets (e.g. 0.75 mm on 0.50 mm pitch pins)
    sep_min = min(_pad_dist(p_pad_a, n_pad_a), _pad_dist(p_pad_b, n_pad_b))
    max_sane_w = max(min_w_mm, min(0.35, sep_min * 0.65))
    if w_mm > max_sane_w:
        w_mm = round(max(min_w_mm, min(w_mm, max_sane_w)), 3)
    if gap_mm > max(clr_mm, 0.35):
        gap_mm = round(max(clr_mm, min(gap_mm, 0.30)), 3)

    return round(w_mm, 4), round(gap_mm, 4), round(via_gap_mm, 4)


def discover_diff_pairs(
    eb: ExtractedBoard,
    *,
    eligible_nets: Optional[Set[str]] = None,
    pro_class_specs: Optional[Mapping[str, Mapping[str, float]]] = None,
    dru: Optional[DruRulesSummary] = None,
    explicit_pairs: Sequence[Tuple[str, str]] = (),
    short_leg_mm: float = 3.0,
) -> PairDiscoveryResult:
    """Run the 4-tier decision router to discover verified coupled differential-pair hops."""
    res = PairDiscoveryResult()
    specs = pro_class_specs or {}
    nets_pool = sorted(
        nn for nn in eb.net_ids
        if (eligible_nets is None or nn in eligible_nets)
        and not is_ground_net(nn)
        and not is_power_net(nn)
    )

    cand_pairs: List[Tuple[str, str, str]] = []
    seen_pairs: Set[Tuple[str, str]] = set()

    # Tier 1: explicit pairs
    for p_net, n_net in explicit_pairs:
        if p_net in eb.net_ids and n_net in eb.net_ids and (p_net, n_net) not in seen_pairs:
            seen_pairs.add((p_net, n_net))
            cand_pairs.append((p_net, n_net, "explicit"))

    # Tier 2: grammar-matched pairs (suffix-style isolated + stem deny-list)
    for p_net, n_net in find_diff_pairs(nets_pool):
        if (p_net, n_net) not in seen_pairs and (n_net, p_net) not in seen_pairs:
            seen_pairs.add((p_net, n_net))
            # Check if explicitly assigned to a non-Default diff netclass
            nc_map = getattr(eb, "net_classes", None) or {}
            cnames = (nc_map.get(p_net, set()) | nc_map.get(n_net, set())) - {"Default"}
            src = "netclass" if any("diff_pair_gap" in specs.get(c, {}) for c in cnames) else "grammar"
            cand_pairs.append((p_net, n_net, src))

    extra_widths: Set[int] = set()
    for idx, (p_net, n_net, src) in enumerate(cand_pairs):
        endpoints, rej = _find_paired_endpoints(eb, p_net, n_net)
        if rej is not None:
            res.decisions.append({"pair": [p_net, n_net], "status": "rejected", "reason": rej, "source": src})
            continue
        (pk_a, nk_a, mid_a, kind_a), (pk_b, nk_b, mid_b, kind_b) = endpoints[0], endpoints[1]
        pa, na = eb.pads[pk_a], eb.pads[nk_a]
        pb, nb = eb.pads[pk_b], eb.pads[nk_b]

        w_mm, gap_mm, via_gap_mm = _pick_pair_dimensions(eb, p_net, n_net, pa, na, pb, nb, specs, dru)
        setback_mm = max(0.35, 1.8 * (w_mm + gap_mm))
        span_mm = math.hypot(mid_a[0] - mid_b[0], mid_a[1] - mid_b[1])
        is_hs = is_high_speed_diff_stem(p_net) or is_high_speed_diff_stem(n_net) or src in ("explicit", "netclass")

        # Short-leg exemption: electrically short hops (< max(5*setback, 3.0 mm)) route cleanly single-ended
        if span_mm < max(3.5 * setback_mm, short_leg_mm) and src != "explicit":
            res.decisions.append({
                "pair": [p_net, n_net],
                "status": "short_leg",
                "span_mm": round(span_mm, 2),
                "source": src,
            })
            if is_hs:
                res.hs_nets.add(p_net)
                res.hs_nets.add(n_net)
            continue

        rib_w_um = int(math.ceil((2.0 * w_mm + gap_mm) * 1000.0 - 1e-6))
        skew_max = (dru.diff_pair_skew_um / 1000.0) if (dru and dru.diff_pair_skew_um > 0) else (0.12 if is_hs else 1.0)
        hop = PairHop(
            hop_id=f"dp_{idx:03d}",
            pair_id=f"{p_net}|{n_net}",
            p_net=p_net,
            n_net=n_net,
            p_pad_a=pk_a,
            n_pad_a=nk_a,
            p_pad_b=pk_b,
            n_pad_b=nk_b,
            width_mm=w_mm,
            gap_mm=gap_mm,
            via_gap_mm=via_gap_mm,
            ribbon_w_um=rib_w_um,
            priority="high_speed" if is_hs else "low_speed",
            source=src,
            skew_max_mm=skew_max,
            setback_mm=round(setback_mm, 3),
        )
        res.hops.append(hop)
        res.pair_nets.add(p_net)
        res.pair_nets.add(n_net)
        if is_hs:
            res.hs_nets.add(p_net)
            res.hs_nets.add(n_net)
        extra_widths.add(rib_w_um)
        res.decisions.append({
            "pair": [p_net, n_net],
            "status": "coupled",
            "priority": hop.priority,
            "source": src,
            "width_mm": w_mm,
            "gap_mm": gap_mm,
            "ribbon_w_um": rib_w_um,
            "ends": [kind_a, kind_b],
            "span_mm": round(span_mm, 2),
        })

    res.extra_ribbon_widths_um = sorted(extra_widths)
    return res


def _simplify_polyline(pts: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Remove duplicate and collinear interior vertices from a 2D polyline."""
    dedup: List[Tuple[float, float]] = []
    for p in pts:
        if not dedup or math.hypot(p[0] - dedup[-1][0], p[1] - dedup[-1][1]) > 1e-5:
            dedup.append((round(p[0], 6), round(p[1], 6)))
    if len(dedup) <= 2:
        return dedup
    out = [dedup[0]]
    for i in range(1, len(dedup) - 1):
        ax, ay = out[-1]
        bx, by = dedup[i]
        cx, cy = dedup[i + 1]
        v1x, v1y = bx - ax, by - ay
        v2x, v2y = cx - bx, cy - by
        l1 = math.hypot(v1x, v1y)
        l2 = math.hypot(v2x, v2y)
        if l1 < 1e-6 or l2 < 1e-6:
            continue
        cross = abs(v1x * v2y - v1y * v2x) / (l1 * l2)
        dot = (v1x * v2x + v1y * v2y) / (l1 * l2)
        if cross < 1e-4 and dot > 0.0:
            continue
        out.append((bx, by))
    out.append(dedup[-1])
    return out


def _smooth_centerline_octilinear(
    pts: Sequence[Tuple[float, float]],
    min_leg_mm: float = 0.28,
    max_dev_mm: float = 0.14,
) -> List[Tuple[float, float]]:
    """Collapse raw grid staircases on a centerline into clean long 0°/45°/90° runs with legs >= `min_leg_mm`.

    Uses greedy octilinear shortcutting bounded within `max_dev_mm` of the original PathFinder corridor
    so parallel `±(w + g)/2` offsetting never hits 1-cell inner-miter foldbacks.
    """
    pts = _simplify_polyline(pts)
    if len(pts) <= 2:
        return pts

    # 1. Greedy octilinear shortcutting staying close to the converged ribbon polyline
    out: List[Tuple[float, float]] = [pts[0]]
    i = 0
    n = len(pts)
    while i < n - 1:
        best_j = i + 1
        best_mid: Optional[Tuple[float, float]] = None
        for j in range(n - 1, i + 1, -1):
            a, b = pts[i], pts[j]
            sub_pts = pts[i : j + 1]
            found = False
            for cand in _octilinear_2seg(a, b):
                cand_line = sh.LineString(cand)
                if max(cand_line.distance(sh.Point(p)) for p in sub_pts) <= max_dev_mm:
                    best_j = j
                    best_mid = cand[1] if len(cand) == 3 else None
                    found = True
                    break
            if found:
                break
        if best_mid is not None:
            out.append(best_mid)
        out.append(pts[best_j])
        i = best_j

    out = _simplify_polyline(out)
    # 2. Collapse any remaining micro-leg < min_leg_mm by absorbing its interior vertex
    changed = True
    while changed and len(out) >= 4:
        changed = False
        for k in range(1, len(out) - 2):
            if math.hypot(out[k + 1][0] - out[k][0], out[k + 1][1] - out[k][1]) < min_leg_mm:
                cands = _octilinear_2seg(out[k - 1], out[k + 2])
                if cands:
                    cand = cands[0]
                    out = out[: k - 1] + cand + out[k + 3 :]
                    out = _simplify_polyline(out)
                    changed = True
                    break
    return out


def _offset_polyline_exact(
    pts: Sequence[Tuple[float, float]],
    offset_mm: float,
) -> Optional[List[Tuple[float, float]]]:
    """Compute exact continuous mitered parallel offset polyline at signed distance `offset_mm` (+left / -right).

    Rejects acute foldbacks or inverted inner segments (`dot(orig, off) <= 0`).
    """
    pts = _simplify_polyline(pts)
    if len(pts) < 2:
        return None
    dirs: List[Tuple[float, float]] = []
    norms: List[Tuple[float, float]] = []
    for i in range(len(pts) - 1):
        dx = pts[i + 1][0] - pts[i][0]
        dy = pts[i + 1][1] - pts[i][1]
        L = math.hypot(dx, dy)
        if L < 1e-6:
            return None
        tx, ty = dx / L, dy / L
        dirs.append((tx, ty))
        norms.append((-ty, tx))  # left normal

    out: List[Tuple[float, float]] = []
    # Start vertex
    out.append((round(pts[0][0] + offset_mm * norms[0][0], 6), round(pts[0][1] + offset_mm * norms[0][1], 6)))
    # Interior miter joins
    for i in range(1, len(pts) - 1):
        n0x, n0y = norms[i - 1]
        n1x, n1y = norms[i]
        mx, my = n0x + n1x, n0y + n1y
        ml = math.hypot(mx, my)
        if ml < 1e-4:
            return None  # 180-degree reversal
        bx, by = mx / ml, my / ml
        denom = bx * n0x + by * n0y
        if denom < 0.65:
            return None  # sharper than 90-degree turn (acute bend)
        scale = offset_mm / denom
        out.append((round(pts[i][0] + scale * bx, 6), round(pts[i][1] + scale * by, 6)))
    # End vertex
    out.append((round(pts[-1][0] + offset_mm * norms[-1][0], 6), round(pts[-1][1] + offset_mm * norms[-1][1], 6)))

    # Guard against inner-miter foldbacks on short segments
    for i in range(len(dirs)):
        odx = out[i + 1][0] - out[i][0]
        ody = out[i + 1][1] - out[i][1]
        if odx * dirs[i][0] + ody * dirs[i][1] <= 1e-4:
            return None
    return out


def _octilinear_2seg(a: Tuple[float, float], b: Tuple[float, float]) -> List[List[Tuple[float, float]]]:
    """Return canonical 0/45/90-degree 1- or 2-segment connectors from `a` to `b`."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    adx, ady = abs(dx), abs(dy)
    if adx < 1e-5 or ady < 1e-5 or abs(adx - ady) < 1e-5:
        return [[a, b]]
    d = min(adx, ady)
    sx = math.copysign(d, dx)
    sy = math.copysign(d, dy)
    m1 = (round(a[0] + sx, 6), round(a[1] + sy, 6))
    m2 = (round(b[0] - sx, 6), round(b[1] - sy, 6))
    return [[a, m1, b], [a, m2, b]]


def _endpoint_hand(
    p_xy: Tuple[float, float],
    n_xy: Tuple[float, float],
    tangent: Tuple[float, float],
) -> int:
    """Return +1 if `p_xy` sits on the left (+normal) side of `tangent` relative to `n_xy`, else -1."""
    nx, ny = -tangent[1], tangent[0]
    dot = (p_xy[0] - n_xy[0]) * nx + (p_xy[1] - n_xy[1]) * ny
    return 1 if dot >= 0.0 else -1


def _stub_clears(
    checker: Optional[ExactViaChecker],
    net_nm: str,
    lay_c: int,
    u: Tuple[float, float],
    v: Tuple[float, float],
    w_mm: float,
    pad_poly: Optional[sh.Geometry] = None,
) -> bool:
    """Check a breakout stub against `checker`, trimming the portion already inside the source pad."""
    if checker is None:
        return True
    if math.hypot(v[0] - u[0], v[1] - u[1]) < 1e-5:
        return True
    if pad_poly is not None and not pad_poly.is_empty:
        line = sh.LineString([u, v])
        ext = line.difference(pad_poly)
        if ext.is_empty:
            return True
        if ext.geom_type == "LineString" and len(ext.coords) >= 2:
            c0, c1 = ext.coords[0], ext.coords[-1]
            return checker.segment_ok(net_nm, lay_c, (float(c0[0]), float(c0[1])), (float(c1[0]), float(c1[1])), w_mm, tol_mm=0.008)
    return checker.segment_ok(net_nm, lay_c, u, v, w_mm, tol_mm=0.008)


def split_ribbon_to_pair(
    eb: ExtractedBoard,
    hop: PairHop,
    layer_runs: Sequence[Tuple[int, List[Tuple[float, float]]]],
    *,
    exact_checker: Optional[ExactViaChecker] = None,
) -> Optional[Tuple[List[TrackSeg], List[ViaPt]]]:
    """Split a multi-layer centerline ribbon `[(layer_idx, pts), ...]` into exact verified `(tracks, vias)`.

    Handles:
    - Continuous `±(w + g)/2` exact offset polylines on every layer run (0/45/90 preserved!).
    - Symmetric perpendicular via pairs at every layer transition (widened to `via_od + via_gap` when needed).
    - `Z_2` handedness parity: if start and end hands disagree and a layer transition exists, flips
      `(P, N)` cleanly across the first via transition with ZERO extra vias!
    - Exact octilinear escape stubs from bare pads to split ribbon ends.
    - Full `ExactViaChecker` + intra-pair clearance verification (returns `None` on any DRC failure so
      the caller cleanly demotes only this hop to single-ended).
    """
    if not layer_runs:
        return None
    off = hop.offset_mm
    min_leg = max(2.2 * off * _TAN_22_5 + 0.04, 0.22)
    runs: List[Tuple[int, List[Tuple[float, float]]]] = []
    for li, raw_pts in layer_runs:
        sp = _smooth_centerline_octilinear(raw_pts, min_leg_mm=min_leg, max_dev_mm=0.14)
        if len(sp) >= 2:
            runs.append((li, sp))
    # Drop tiny (< 0.9 mm) terminal transition stubs when a longer main run exists;
    # end_groups will place a clean spread via pair in open board space instead!
    while len(runs) >= 2:
        first_len = sum(math.hypot(runs[0][1][i + 1][0] - runs[0][1][i][0], runs[0][1][i + 1][1] - runs[0][1][i][1]) for i in range(len(runs[0][1]) - 1))
        if first_len < 0.90:
            runs.pop(0)
        else:
            break
    while len(runs) >= 2:
        last_len = sum(math.hypot(runs[-1][1][i + 1][0] - runs[-1][1][i][0], runs[-1][1][i + 1][1] - runs[-1][1][i][1]) for i in range(len(runs[-1][1]) - 1))
        if last_len < 0.90:
            runs.pop()
        else:
            break
    if not runs:
        return None

    pa = eb.pads[hop.p_pad_a]
    na = eb.pads[hop.n_pad_a]
    pb = eb.pads[hop.p_pad_b]
    nb = eb.pads[hop.n_pad_b]

    # Tangent at start and end of ribbon
    s0, s1 = runs[0][1][0], runs[0][1][1]
    sl = math.hypot(s1[0] - s0[0], s1[1] - s0[1])
    e0, e1 = runs[-1][1][-2], runs[-1][1][-1]
    el = math.hypot(e1[0] - e0[0], e1[1] - e0[1])
    if sl < 1e-5 or el < 1e-5:
        return None
    t_start = ((s1[0] - s0[0]) / sl, (s1[1] - s0[1]) / sl)
    t_end = ((e1[0] - e0[0]) / el, (e1[1] - e0[1]) / el)

    # Guarantee via-to-via AND via-to-partner-track clearance by construction!
    clr_mm_i = eb.clearance_um / 1000.0
    hclr_mm_i = max(eb.hole_clr_um, eb.clearance_um) / 1000.0
    via_to_cu_i = max(eb.via_od_um / 2000.0 + clr_mm_i, eb.via_drill_um / 2000.0 + hclr_mm_i)
    via_half_sep = max(
        off,
        0.5 * (eb.via_od_um / 1000.0 + hop.via_gap_mm) + 0.02,
        0.5 * (eb.via_drill_um / 1000.0 + eb.hole_to_hole_um / 1000.0) + 0.02,
        via_to_cu_i + 0.5 * hop.width_mm - off + 0.025,
    )

    hand_start = _endpoint_hand(pa.xy_mm, na.xy_mm, t_start)
    hand_end = _endpoint_hand(pb.xy_mm, nb.xy_mm, t_end)
    need_flip = hand_start != hand_end
    same_layer_xover: Optional[Tuple[int, int, Tuple[float, float], Tuple[float, float], float, float]] = None
    if need_flip and len(runs) == 1:
        # Same-layer Z_2 polarity mismatch: insert a compact 2-via underpass on an alternate layer
        # at the midpoint of the longest straight run (>= 2.8 mm) so BOTH ends stay on li0 with 0 extra end vias!
        if len(eb.route_layers) < 2:
            return None
        li0, pts0 = runs[0]
        alt_layers = [li for li in range(len(eb.route_layers)) if li != li0]
        # Candidate straight segments sorted longest-first
        seg_cands = sorted(
            [
                (math.hypot(pts0[si + 1][0] - pts0[si][0], pts0[si + 1][1] - pts0[si][1]), si)
                for si in range(len(pts0) - 1)
            ],
            reverse=True,
        )
        stag_x = max(via_half_sep * 1.85, 1.05)
        for seg_len, si in seg_cands:
            if seg_len < 2.0 * stag_x + 1.5:
                break
            ax, ay = pts0[si]
            bx, by = pts0[si + 1]
            tx_x, ty_x = (bx - ax) / seg_len, (by - ay) / seg_len
            nx_x, ny_x = -ty_x, tx_x
            # Probe center positions along the segment (0.5, 0.35, 0.65)
            for frac in (0.5, 0.35, 0.65):
                if frac * seg_len < stag_x + 0.75 or (1.0 - frac) * seg_len < stag_x + 0.75:
                    continue
                mx = ax + frac * (bx - ax)
                my = ay + frac * (by - ay)
                vp1 = (round(mx - stag_x * tx_x + hand_start * via_half_sep * nx_x, 6), round(my - stag_x * ty_x + hand_start * via_half_sep * ny_x, 6))
                vp2 = (round(mx + stag_x * tx_x - hand_start * via_half_sep * nx_x, 6), round(my + stag_x * ty_x - hand_start * via_half_sep * ny_x, 6))
                if exact_checker is not None and not (
                    exact_checker.ok(hop.p_net, sh.Point(*vp1))
                    and exact_checker.ok(hop.p_net, sh.Point(*vp2))
                ):
                    continue
                for alt_li in alt_layers:
                    if any(
                        all(
                            exact_checker is None or exact_checker.segment_ok(hop.p_net, alt_li, c[k], c[k + 1], hop.width_mm, tol_mm=0.008)
                            for k in range(len(c) - 1)
                        )
                        for c in _octilinear_2seg(vp1, vp2)
                    ):
                        same_layer_xover = (si, alt_li, vp1, vp2, frac, stag_x)
                        break
                if same_layer_xover is not None:
                    break
            if same_layer_xover is not None:
                break
        if same_layer_xover is None:
            return None

    out_tracks: List[TrackSeg] = []
    out_vias: List[ViaPt] = []
    cur_hand = hand_start
    flipped = False

    split_runs: List[Tuple[int, List[Tuple[float, float]], List[Tuple[float, float]]]] = []
    if same_layer_xover is not None:
        # Build the two halves on li0 before/after the 2-via P underpass on alt_li
        si_x, alt_li, vp1, vp2, frac_x, stag_x = same_layer_xover
        li0, pts0 = runs[0]
        ax, ay = pts0[si_x]
        bx, by = pts0[si_x + 1]
        seg_len = math.hypot(bx - ax, by - ay)
        tx_x, ty_x = (bx - ax) / seg_len, (by - ay) / seg_len
        mx, my = ax + frac_x * (bx - ax), ay + frac_x * (by - ay)
        cut_d = stag_x + 0.65
        p_before = (round(mx - cut_d * tx_x, 6), round(my - cut_d * ty_x, 6))
        p_after = (round(mx + cut_d * tx_x, 6), round(my + cut_d * ty_x, 6))
        half1 = list(pts0[: si_x + 1]) + [p_before]
        half2 = [p_after] + list(pts0[si_x + 1 :])
        p1_pts = _offset_polyline_exact(half1, hand_start * off)
        n1_pts = _offset_polyline_exact(half1, -hand_start * off)
        p2_pts = _offset_polyline_exact(half2, -hand_start * off)
        n2_pts = _offset_polyline_exact(half2, hand_start * off)
        if p1_pts is None or n1_pts is None or p2_pts is None or n2_pts is None:
            return None
        for i in range(len(p1_pts) - 1):
            out_tracks.append((hop.p_net, li0, hop.width_mm, p1_pts[i], p1_pts[i + 1]))
        for i in range(len(n1_pts) - 1):
            out_tracks.append((hop.n_net, li0, hop.width_mm, n1_pts[i], n1_pts[i + 1]))
        for i in range(len(p2_pts) - 1):
            out_tracks.append((hop.p_net, li0, hop.width_mm, p2_pts[i], p2_pts[i + 1]))
        for i in range(len(n2_pts) - 1):
            out_tracks.append((hop.n_net, li0, hop.width_mm, n2_pts[i], n2_pts[i + 1]))

        out_vias.append((hop.p_net, vp1[0], vp1[1]))
        out_vias.append((hop.p_net, vp2[0], vp2[1]))

        # Connect P on li0 -> vp1 -> (alt_li) -> vp2 -> P on li0, and N cleanly through midpoint (mx, my) on li0!
        vp1_pt, vp2_pt = sh.Point(*vp1), sh.Point(*vp2)
        req_vt_x = via_to_cu_i + 0.5 * hop.width_mm + 0.01
        xover_legs = [
            (hop.p_net, li0, p1_pts[-1], vp1, False),
            (hop.p_net, alt_li, vp1, vp2, False),
            (hop.p_net, li0, vp2, p2_pts[0], False),
            (hop.n_net, li0, n1_pts[-1], (round(mx, 6), round(my, 6)), True),
            (hop.n_net, li0, (round(mx, 6), round(my, 6)), n2_pts[0], True),
        ]
        for xnet, xli, xfrom, xto, avoid_p_vias in xover_legs:
            chosen_x = None
            cands_x = list(_octilinear_2seg(xfrom, xto))
            if avoid_p_vias:
                cands_x.sort(
                    key=lambda c: min(sh.LineString(c).distance(vp1_pt), sh.LineString(c).distance(vp2_pt)),
                    reverse=True,
                )
            for cand in cands_x:
                if avoid_p_vias and min(sh.LineString(cand).distance(vp1_pt), sh.LineString(cand).distance(vp2_pt)) < req_vt_x:
                    continue
                if all(
                    exact_checker is None or exact_checker.segment_ok(xnet, xli, cand[k], cand[k + 1], hop.width_mm, tol_mm=0.008)
                    for k in range(len(cand) - 1)
                ):
                    chosen_x = cand
                    break
            if chosen_x is None:
                return None
            for k in range(len(chosen_x) - 1):
                out_tracks.append((xnet, xli, hop.width_mm, chosen_x[k], chosen_x[k + 1]))
        split_runs = [(li0, p1_pts, n1_pts), (li0, p2_pts, n2_pts)]
        runs = [(li0, half1)]  # skip layer-transition loop below; end_groups reads split_runs[0] & split_runs[-1]!
    else:
        # Before offsetting multi-layer runs, slide any via-transition junction `v_center` away from dense
        # connector/BGA pads (along its incoming or outgoing segment) until BOTH transition vias clear!
        if exact_checker is not None and len(runs) >= 2:
            adj_runs = [(li, list(pts)) for li, pts in runs]
            for idx_r in range(len(adj_runs) - 1):
                li_a, pts_a = adj_runs[idx_r]
                li_b, pts_b = adj_runs[idx_r + 1]
                u0, u1 = pts_a[-2], pts_a[-1]
                ul = math.hypot(u1[0] - u0[0], u1[1] - u0[1])
                if ul < 1e-5:
                    continue
                tx_j, ty_j = (u1[0] - u0[0]) / ul, (u1[1] - u0[1]) / ul
                nx_j, ny_j = -ty_j, tx_j
                # Check if current v_center clears perpendicular vias; if not, slide backward along pts_a
                def _junc_ok(cx: float, cy: float) -> bool:
                    p1 = sh.Point(cx + via_half_sep * nx_j, cy + via_half_sep * ny_j)
                    p2 = sh.Point(cx - via_half_sep * nx_j, cy - via_half_sep * ny_j)
                    return exact_checker.ok(hop.p_net, p1) and exact_checker.ok(hop.n_net, p2)

                if not _junc_ok(u1[0], u1[1]):
                    # Try sliding backward along incoming segment pts_a (leaving >= 0.45 mm stub)
                    slid = False
                    for sd in (0.40, 0.80, 1.25, 1.75, 2.30, 3.00):
                        if sd >= ul - 0.45:
                            break
                        nx_c = round(u1[0] - sd * tx_j, 6)
                        ny_c = round(u1[1] - sd * ty_j, 6)
                        if _junc_ok(nx_c, ny_c):
                            pts_a[-1] = (nx_c, ny_c)
                            pts_b.insert(0, (nx_c, ny_c))
                            slid = True
                            break
                    if not slid and len(pts_b) >= 2:
                        w0, w1 = pts_b[0], pts_b[1]
                        wl = math.hypot(w1[0] - w0[0], w1[1] - w0[1])
                        if wl > 1e-5:
                            wx_j, wy_j = (w1[0] - w0[0]) / wl, (w1[1] - w0[1]) / wl
                            for sd in (0.40, 0.80, 1.25, 1.75, 2.30, 3.00):
                                if sd >= wl - 0.45:
                                    break
                                nx_c = round(w0[0] + sd * wx_j, 6)
                                ny_c = round(w0[1] + sd * wy_j, 6)
                                if _junc_ok(nx_c, ny_c):
                                    pts_b[0] = (nx_c, ny_c)
                                    pts_a.append((nx_c, ny_c))
                                    break
            runs = [(li, _simplify_polyline(pts)) for li, pts in adj_runs]

        for idx_r, (li, pts) in enumerate(runs):
            # Trim back cleanly at via transition ends so fan-out/fan-in stubs clear the wider via pair
            work_pts = list(pts)
            trim_d = max(via_half_sep + 0.18, 0.55)
            if idx_r > 0 and len(work_pts) >= 2:
                d_s = math.hypot(work_pts[1][0] - work_pts[0][0], work_pts[1][1] - work_pts[0][1])
                if d_s > trim_d + 0.15:
                    f = trim_d / d_s
                    work_pts[0] = (
                        round(work_pts[0][0] + f * (work_pts[1][0] - work_pts[0][0]), 6),
                        round(work_pts[0][1] + f * (work_pts[1][1] - work_pts[0][1]), 6),
                    )
            if idx_r + 1 < len(runs) and len(work_pts) >= 2:
                d_e = math.hypot(work_pts[-1][0] - work_pts[-2][0], work_pts[-1][1] - work_pts[-2][1])
                if d_e > trim_d + 0.15:
                    f = trim_d / d_e
                    work_pts[-1] = (
                        round(work_pts[-1][0] - f * (work_pts[-1][0] - work_pts[-2][0]), 6),
                        round(work_pts[-1][1] - f * (work_pts[-1][1] - work_pts[-2][1]), 6),
                    )

            p_pts = _offset_polyline_exact(work_pts, cur_hand * off)
            n_pts = _offset_polyline_exact(work_pts, -cur_hand * off)
            if p_pts is None or n_pts is None:
                return None
            split_runs.append((li, p_pts, n_pts))
            if need_flip and (not flipped) and idx_r + 1 < len(runs):
                cur_hand = -cur_hand
                flipped = True

        # Emit split run segments
        for li, p_pts, n_pts in split_runs:
            for i in range(len(p_pts) - 1):
                out_tracks.append((hop.p_net, li, hop.width_mm, p_pts[i], p_pts[i + 1]))
            for i in range(len(n_pts) - 1):
                out_tracks.append((hop.n_net, li, hop.width_mm, n_pts[i], n_pts[i + 1]))

    # Connect layer transitions with symmetric perpendicular via pairs (or staggered along-tangent flip for Z_2!)
    cur_hand = hand_start
    flipped = False
    for idx_r in range(len(runs) - 1):
        li_a, p_a, n_a = split_runs[idx_r]
        li_b, p_b, n_b = split_runs[idx_r + 1]
        v_center = runs[idx_r][1][-1]
        u0, u1 = runs[idx_r][1][-2], runs[idx_r][1][-1]
        ul = math.hypot(u1[0] - u0[0], u1[1] - u0[1])
        w0, w1 = runs[idx_r + 1][1][0], runs[idx_r + 1][1][1]
        wl = math.hypot(w1[0] - w0[0], w1[1] - w0[1])
        if ul < 1e-5 or wl < 1e-5:
            return None
        tx, ty = (u1[0] - u0[0]) / ul, (u1[1] - u0[1]) / ul
        nx, ny = -ty, tx
        do_flip_here = need_flip and not flipped
        if do_flip_here:
            # Staggered Z_2 polarity flip: place vp upstream on +hand*via_half_sep, vn downstream on -hand*via_half_sep
            # so vp clears N and vn clears P by construction on BOTH layers (zero crossings, zero extra vias!).
            stag = max(via_half_sep, 0.55)
            cand_vias = [
                (
                    (
                        round(v_center[0] - stag * tx + cur_hand * via_half_sep * nx, 6),
                        round(v_center[1] - stag * ty + cur_hand * via_half_sep * ny, 6),
                    ),
                    (
                        round(v_center[0] + stag * tx - cur_hand * via_half_sep * nx, 6),
                        round(v_center[1] + stag * ty - cur_hand * via_half_sep * ny, 6),
                    ),
                ),
            ]
        else:
            cand_vias = [
                (
                    (round(v_center[0] + cur_hand * via_half_sep * nx, 6), round(v_center[1] + cur_hand * via_half_sep * ny, 6)),
                    (round(v_center[0] - cur_hand * via_half_sep * nx, 6), round(v_center[1] - cur_hand * via_half_sep * ny, 6)),
                ),
                (
                    (round(v_center[0] + 0.5 * via_half_sep * tx + cur_hand * via_half_sep * nx, 6), round(v_center[1] + 0.5 * via_half_sep * ty + cur_hand * via_half_sep * ny, 6)),
                    (round(v_center[0] - 0.5 * via_half_sep * tx - cur_hand * via_half_sep * nx, 6), round(v_center[1] - 0.5 * via_half_sep * ty - cur_hand * via_half_sep * ny, 6)),
                ),
            ]

        vp = vn = None
        for cvp, cvn in cand_vias:
            if exact_checker is None or (
                exact_checker.ok(hop.p_net, sh.Point(cvp[0], cvp[1]))
                and exact_checker.ok(hop.n_net, sh.Point(cvn[0], cvn[1]))
            ):
                vp, vn = cvp, cvn
                break
        if vp is None or vn is None:
            return None
        out_vias.append((hop.p_net, vp[0], vp[1]))
        out_vias.append((hop.n_net, vn[0], vn[1]))

        if do_flip_here:
            # On layer A: p_a ends upstream (trim back to vp), n_a continues cleanly to vn.
            # On layer B: P leaves vp stepping onto -cur_hand side, N leaves vn stepping onto +cur_hand side.
            wx, wy = (w1[0] - w0[0]) / wl, (w1[1] - w0[1]) / wl
            # Trim start of layer B forward past vn so P's layer-B stub crosses cleanly behind vn!
            adv = max(stag + via_half_sep + 0.45, 1.45)
            if len(p_b) >= 2 and math.hypot(p_b[1][0] - p_b[0][0], p_b[1][1] - p_b[0][1]) > adv + 0.2:
                pb_new = (round(p_b[0][0] + adv * wx, 6), round(p_b[0][1] + adv * wy, 6))
                nb_new = (round(n_b[0][0] + adv * wx, 6), round(n_b[0][1] + adv * wy, 6))
                # Update already-emitted first segment of layer B for P and N
                for ti, (tn, tli, tw, tu, tv) in enumerate(out_tracks):
                    if tli == li_b and tn == hop.p_net and tu == p_b[0] and tv == p_b[1]:
                        out_tracks[ti] = (tn, tli, tw, pb_new, tv)
                    elif tli == li_b and tn == hop.n_net and tu == n_b[0] and tv == n_b[1]:
                        out_tracks[ti] = (tn, tli, tw, nb_new, tv)
                p_b[0] = pb_new
                n_b[0] = nb_new
            # Trim end of layer A for P back strictly along its own tangent so it stays 0/45/90 octilinear!
            if len(p_a) >= 2:
                d_pa = math.hypot(p_a[-1][0] - p_a[-2][0], p_a[-1][1] - p_a[-2][1])
                trim_pa = stag + 0.25
                if d_pa > trim_pa + 0.15:
                    pa_new = (
                        round(p_a[-1][0] - trim_pa * tx, 6),
                        round(p_a[-1][1] - trim_pa * ty, 6),
                    )
                    for ti, (tn, tli, tw, tu, tv) in enumerate(out_tracks):
                        if tli == li_a and tn == hop.p_net and tu == p_a[-2] and tv == p_a[-1]:
                            out_tracks[ti] = (tn, tli, tw, tu, pa_new)
                    p_a[-1] = pa_new
            stub_pairs = (
                (hop.p_net, li_a, p_a[-1], vp, False),
                (hop.n_net, li_a, n_a[-1], vn, False),
                (hop.p_net, li_b, vp, p_b[0], True),
                (hop.n_net, li_b, vn, n_b[0], False),
            )
        else:
            stub_pairs = (
                (hop.p_net, li_a, p_a[-1], vp, False),
                (hop.n_net, li_a, n_a[-1], vn, False),
                (hop.p_net, li_b, vp, p_b[0], False),
                (hop.n_net, li_b, vn, n_b[0], False),
            )

        # Connect outgoing/incoming split ends to via pair via clean octilinear stubs,
        # picking the elbow that stays clear of the PARTNER via!
        req_vt_stub = via_to_cu_i + 0.5 * hop.width_mm + 0.01
        for net_nm, lay_c, pt_from, pt_to, prefer_second in stub_pairs:
            if math.hypot(pt_to[0] - pt_from[0], pt_to[1] - pt_from[1]) < 1e-5:
                continue
            partner_via_pt = sh.Point(vn[0], vn[1]) if net_nm == hop.p_net else sh.Point(vp[0], vp[1])
            cands = list(_octilinear_2seg(pt_from, pt_to))
            if prefer_second and len(cands) == 2:
                cands = [cands[1], cands[0]]
            # Add a clean octilinear bypass bowed away from partner_via_pt when angled transitions crowd the via
            mx_c, my_c = 0.5 * (pt_from[0] + pt_to[0]), 0.5 * (pt_from[1] + pt_to[1])
            avx, avy = mx_c - partner_via_pt.x, my_c - partner_via_pt.y
            avl = math.hypot(avx, avy)
            if avl > 1e-4:
                bow_d = req_vt_stub + 0.12
                bx = round(partner_via_pt.x + bow_d * (avx / avl), 6)
                by = round(partner_via_pt.y + bow_d * (avy / avl), 6)
                for c1 in _octilinear_2seg(pt_from, (bx, by)):
                    for c2 in _octilinear_2seg((bx, by), pt_to):
                        cands.append(c1[:-1] + c2)
            chosen = None
            for cand in cands:
                ok_c = True
                for k_i in range(len(cand) - 1):
                    if sh.LineString([cand[k_i], cand[k_i + 1]]).distance(partner_via_pt) < req_vt_stub:
                        ok_c = False
                        break
                    if exact_checker is not None and not exact_checker.segment_ok(net_nm, lay_c, cand[k_i], cand[k_i + 1], hop.width_mm, tol_mm=0.008):
                        ok_c = False
                        break
                if ok_c:
                    chosen = cand
                    break
            if chosen is None:
                return None
            for k_i in range(len(chosen) - 1):
                out_tracks.append((net_nm, lay_c, hop.width_mm, chosen[k_i], chosen[k_i + 1]))

        if do_flip_here:
            cur_hand = -cur_hand
            flipped = True

    # Connect bare pads at both ends via clean octilinear breakout stubs.
    # If an end's pads sit on a different layer than the ribbon run, place a spread via pair at `via_half_sep`!
    end_groups = [
        (0, split_runs[0][0], pa, na, split_runs[0][1][0], split_runs[0][2][0], t_start, hand_start),
        (1, split_runs[-1][0], pb, nb, split_runs[-1][1][-1], split_runs[-1][2][-1], t_end, hand_end),
    ]
    for is_end, run_li, p_obj, n_obj, p_tip, n_tip, tang, h_end in end_groups:
        need_v_p = run_li not in p_obj.layers
        need_v_n = run_li not in n_obj.layers
        if need_v_p or need_v_n:
            if not p_obj.layers or not n_obj.layers:
                return None
            # Spread end via pair inward into open board space (away from dense connector pads!)
            tmx = 0.5 * (p_tip[0] + n_tip[0])
            tmy = 0.5 * (p_tip[1] + n_tip[1])
            enx, eny = -tang[1], tang[0]
            vp_e = vn_e = None
            for pull_m in (0.35, 0.70, 1.10, 1.55, 2.10, 0.0, -0.35):
                pull = pull_m if is_end == 0 else -pull_m
                for stag_f in (0.0, 0.55):
                    cvp = (
                        round(tmx + (pull + stag_f * via_half_sep) * tang[0] + h_end * via_half_sep * enx, 6),
                        round(tmy + (pull + stag_f * via_half_sep) * tang[1] + h_end * via_half_sep * eny, 6),
                    )
                    cvn = (
                        round(tmx + (pull - stag_f * via_half_sep) * tang[0] - h_end * via_half_sep * enx, 6),
                        round(tmy + (pull - stag_f * via_half_sep) * tang[1] - h_end * via_half_sep * eny, 6),
                    )
                    ok_vp = (not need_v_p) or exact_checker is None or exact_checker.ok(hop.p_net, sh.Point(*cvp))
                    ok_vn = (not need_v_n) or exact_checker is None or exact_checker.ok(hop.n_net, sh.Point(*cvn))
                    if ok_vp and ok_vn:
                        vp_e, vn_e = cvp, cvn
                        break
                if vp_e is not None:
                    break
            if vp_e is None or vn_e is None:
                return None
            if need_v_p:
                out_vias.append((hop.p_net, vp_e[0], vp_e[1]))
            if need_v_n:
                out_vias.append((hop.n_net, vn_e[0], vn_e[1]))
            # Connect tips on run_li -> vias -> pads on pad layers
            legs = []
            if need_v_p:
                legs.append((hop.p_net, run_li, p_tip, vp_e, None))
                legs.append((hop.p_net, p_obj.layers[0], vp_e, p_obj.xy_mm, p_obj))
            else:
                legs.append((hop.p_net, run_li, p_tip, p_obj.xy_mm, p_obj))
            if need_v_n:
                legs.append((hop.n_net, run_li, n_tip, vn_e, None))
                legs.append((hop.n_net, n_obj.layers[0], vn_e, n_obj.xy_mm, n_obj))
            else:
                legs.append((hop.n_net, run_li, n_tip, n_obj.xy_mm, n_obj))
        else:
            # Jointly pick the (cand_p, cand_n) breakout pair maximizing inter-leg clearance!
            p_from, p_to = (p_obj.xy_mm, p_tip) if is_end == 0 else (p_tip, p_obj.xy_mm)
            n_from, n_to = (n_obj.xy_mm, n_tip) if is_end == 0 else (n_tip, n_obj.xy_mm)
            pp_s = p_obj.cu_polys.get(run_li)
            np_s = n_obj.cu_polys.get(run_li)
            p_ok = [
                c for c in _octilinear_2seg(p_from, p_to)
                if all(
                    _stub_clears(exact_checker, hop.p_net, run_li, c[k], c[k + 1], hop.width_mm, pp_s if (k == 0 and p_from == p_obj.xy_mm) or (k == len(c) - 2 and p_to == p_obj.xy_mm) else None)
                    for k in range(len(c) - 1)
                )
            ]
            n_ok = [
                c for c in _octilinear_2seg(n_from, n_to)
                if all(
                    _stub_clears(exact_checker, hop.n_net, run_li, c[k], c[k + 1], hop.width_mm, np_s if (k == 0 and n_from == n_obj.xy_mm) or (k == len(c) - 2 and n_to == n_obj.xy_mm) else None)
                    for k in range(len(c) - 1)
                )
            ]
            best_pn = None
            best_sep = -1.0
            for cp in p_ok:
                lp = sh.LineString(cp)
                for cn in n_ok:
                    sep = lp.distance(sh.LineString(cn))
                    if sep > best_sep:
                        best_sep = sep
                        best_pn = (cp, cn)
            if best_pn is None:
                return None
            for k_i in range(len(best_pn[0]) - 1):
                out_tracks.append((hop.p_net, run_li, hop.width_mm, best_pn[0][k_i], best_pn[0][k_i + 1]))
            for k_i in range(len(best_pn[1]) - 1):
                out_tracks.append((hop.n_net, run_li, hop.width_mm, best_pn[1][k_i], best_pn[1][k_i + 1]))
            legs = []
        for net_nm, stub_li, pt_from, pt_to, pad_obj in legs:
            chosen = None
            pad_poly_s = pad_obj.cu_polys.get(stub_li) if pad_obj is not None else None
            for cand in _octilinear_2seg(pt_from, pt_to):
                ok_c = True
                for k_i in range(len(cand) - 1):
                    pp_k = pad_poly_s if (pad_obj is not None and ((k_i == 0 and pt_from == pad_obj.xy_mm) or (k_i == len(cand) - 2 and pt_to == pad_obj.xy_mm))) else None
                    if not _stub_clears(exact_checker, net_nm, stub_li, cand[k_i], cand[k_i + 1], hop.width_mm, pp_k):
                        ok_c = False
                        break
                if ok_c:
                    chosen = cand
                    break
            if chosen is None:
                return None
            for k_i in range(len(chosen) - 1):
                out_tracks.append((net_nm, stub_li, hop.width_mm, chosen[k_i], chosen[k_i + 1]))

    # Final strict DRC + intra-pair (track-track, via-via, AND via-partner-track!) verification
    clr_mm = eb.clearance_um / 1000.0
    hclr_mm = max(eb.hole_clr_um, eb.clearance_um) / 1000.0
    via_to_cu = max(eb.via_od_um / 2000.0 + clr_mm, eb.via_drill_um / 2000.0 + hclr_mm)
    via_to_via = max((eb.via_od_um + eb.clearance_um) / 1000.0, (eb.via_drill_um + eb.hole_to_hole_um) / 1000.0)
    p_segs_by_l: Dict[int, List[sh.LineString]] = defaultdict(list)
    n_segs_by_l: Dict[int, List[sh.LineString]] = defaultdict(list)
    end_pads_by_net = {
        hop.p_net: [pa, pb],
        hop.n_net: [na, nb],
    }
    for net_nm, lay_c, w_c, u, v in out_tracks:
        if math.hypot(u[0] - v[0], u[1] - v[1]) < 1e-5:
            continue
        touch_pad = None
        for ep in end_pads_by_net.get(net_nm, ()):
            if math.hypot(u[0] - ep.xy_mm[0], u[1] - ep.xy_mm[1]) < 1e-4 or math.hypot(v[0] - ep.xy_mm[0], v[1] - ep.xy_mm[1]) < 1e-4:
                touch_pad = ep.cu_polys.get(lay_c)
                break
        if not _stub_clears(exact_checker, net_nm, lay_c, u, v, w_c, touch_pad):
            return None
        ls = sh.LineString([u, v])
        if net_nm == hop.p_net:
            p_segs_by_l[lay_c].append(ls)
        else:
            n_segs_by_l[lay_c].append(ls)

    min_pn_center = hop.width_mm + clr_mm - 0.005
    for li_c, p_list in p_segs_by_l.items():
        n_list = n_segs_by_l.get(li_c, ())
        for ps in p_list:
            for ns in n_list:
                if ps.distance(ns) < min_pn_center:
                    return None

    # Enforce via-to-via and via-to-partner-track clearance (eliminates all intra-pair via/track DRC errors!)
    for i_v, (vn1, x1, y1) in enumerate(out_vias):
        pt1 = sh.Point(x1, y1)
        for _vn2, x2, y2 in out_vias[i_v + 1 :]:
            if math.hypot(x1 - x2, y1 - y2) < via_to_via + 0.005:
                return None
        partner_map = n_segs_by_l if vn1 == hop.p_net else p_segs_by_l
        req_vt = via_to_cu + 0.5 * hop.width_mm + 0.005
        for segs_l in partner_map.values():
            for seg in segs_l:
                if pt1.distance(seg) < req_vt:
                    return None

    return out_tracks, out_vias


def _trace_nodes_to_layer_runs(
    eb: ExtractedBoard,
    nodes: Sequence[int],
) -> List[Tuple[int, List[Tuple[float, float]]]]:
    """Split a flat grid node sequence `u = li * N + iy * W + ix` into contiguous same-layer polylines."""
    N = eb.W * eb.H
    step_mm = eb.step_um / 1000.0
    runs: List[Tuple[int, List[Tuple[float, float]]]] = []
    cur_li = -1
    cur_pts: List[Tuple[float, float]] = []
    for u in nodes:
        li = int(u) // N
        rem = int(u) % N
        iy, ix = rem // eb.W, rem % eb.W
        pt = (round(eb.x0_mm + ix * step_mm, 6), round(eb.y0_mm + iy * step_mm, 6))
        if li != cur_li:
            if cur_li >= 0 and cur_pts:
                runs.append((cur_li, cur_pts))
            cur_li = li
            cur_pts = [pt]
        else:
            if not cur_pts or math.hypot(pt[0] - cur_pts[-1][0], pt[1] - cur_pts[-1][1]) > 1e-6:
                cur_pts.append(pt)
    if cur_li >= 0 and cur_pts:
        runs.append((cur_li, cur_pts))
    return runs


def _find_ribbon_launch_node(
    eb: ExtractedBoard,
    static_rib: Any,
    rib_w_idx: int,
    pa: PadInfo,
    na: PadInfo,
    other_mid: Tuple[float, float],
    hop_nid: int,
    setback_mm: float,
) -> Optional[int]:
    """Find a clean grid launch node perpendicular to the `(pa, na)` pin axis, pushed toward `other_mid`."""
    mid_x = 0.5 * (pa.xy_mm[0] + na.xy_mm[0])
    mid_y = 0.5 * (pa.xy_mm[1] + na.xy_mm[1])
    dx_t, dy_t = other_mid[0] - mid_x, other_mid[1] - mid_y
    dl_t = math.hypot(dx_t, dy_t)
    ux_t, uy_t = (dx_t / dl_t, dy_t / dl_t) if dl_t > 1e-4 else (1.0, 0.0)

    # Prefer exiting perpendicular to the (pa, na) pin axis (straight out of FFC/QFN/BGA rows!)
    pdx, pdy = pa.xy_mm[0] - na.xy_mm[0], pa.xy_mm[1] - na.xy_mm[1]
    pdl = math.hypot(pdx, pdy)
    if pdl > 0.05:
        nx, ny = -pdy / pdl, pdx / pdl
        if nx * ux_t + ny * uy_t < 0.0:
            nx, ny = -nx, -ny
        ux, uy = nx, ny
    else:
        ux, uy = ux_t, uy_t

    step_mm = eb.step_um / 1000.0
    N = eb.W * eb.H

    # Prefer layers shared by both pads (else union of both pad layers)
    shared_lays = [li for li in pa.layers if li in na.layers]
    cand_lays = shared_lays or list(dict.fromkeys(list(pa.layers) + list(na.layers)))
    if not cand_lays:
        return None

    for sb in (max(setback_mm * 1.8, 0.95), max(setback_mm * 2.6, 1.40), max(setback_mm * 3.5, 2.00), setback_mm):
        tx = mid_x + sb * ux
        ty = mid_y + sb * uy
        gx = int(round((tx - eb.x0_mm) / step_mm))
        gy = int(round((ty - eb.y0_mm) / step_mm))
        for li in cand_lays:
            for rad in range(0, 7):
                for ry in range(-rad, rad + 1):
                    for rx in range(-rad, rad + 1):
                        if max(abs(rx), abs(ry)) != rad:
                            continue
                        ix, iy = gx + rx, gy + ry
                        if 2 <= ix < eb.W - 2 and 2 <= iy < eb.H - 2:
                            sv = int(static_rib[rib_w_idx, li, iy, ix])
                            if sv == 0 or sv == hop_nid:
                                return li * N + iy * eb.W + ix
    return None


def route_diff_pair_ribbons(
    eb: ExtractedBoard,
    hops: Sequence[PairHop],
    *,
    lcosts: Sequence[float],
    via_cost: float,
    phys_guide: Optional[Any] = None,
    fixed_copper_tracks: Sequence[TrackSeg] = (),
    fixed_copper_vias: Sequence[ViaPt] = (),
    fixed_copper_arcs: Sequence[Tuple[str, int, sh.Geometry]] = (),
    fixed_copper_via_specs: Sequence[Tuple[str, float, float, float, float, Optional[Set[int]]]] = (),
) -> Tuple[List[TrackSeg], List[ViaPt], Set[str], List[PairHop], List[Dict[str, Any]]]:
    """Route verified 2-pin `PairHop`s as negotiated ribbons in `kernel.c`, split to continuous `(P, N)` copper.

    Returns `(tracks, vias, coupled_nets, coupled_hops, logs)`. Any hop that cannot be routed or fails
    strict `ExactViaChecker` DRC verification after splitting is cleanly demoted to single-ended.
    """
    import numpy as np
    from slime.route.extract import effective_via_clearance_um
    from slime.route.kernel import KernelHandle

    if not hops:
        return [], [], set(), [], []

    # Only pre-route clean 2-pin trunks where preseeded_set won't strand a 3rd ESD/TP pad
    eligible_hops: List[PairHop] = []
    logs: List[Dict[str, Any]] = []
    for hop in hops:
        p_pins = [pk for pk in eb.net_pads.get(hop.p_net, ()) if pk in eb.pin_nodes]
        n_pins = [nk for nk in eb.net_pads.get(hop.n_net, ()) if nk in eb.pin_nodes]
        if len(p_pins) != 2 or len(n_pins) != 2:
            logs.append({"pair": [hop.p_net, hop.n_net], "status": "demoted", "reason": "multi_pad_tap"})
            continue
        eligible_hops.append(hop)

    if not eligible_hops:
        return [], [], set(), [], logs

    L = len(eb.route_layers)
    all_layers_mask = (1 << L) - 1
    static_rib = eb.static.copy()
    max_nid = max(eb.net_ids.values(), default=0)

    # Map each hop to a unique virtual net id and unify its P/N pad ownership in static_rib
    hop_jobs: List[Tuple[PairHop, int, int, int, int]] = []
    for idx_h, hop in enumerate(eligible_hops):
        hop_nid = max_nid + 1 + idx_h
        if hop_nid >= 32760:
            logs.append({"pair": [hop.p_net, hop.n_net], "status": "demoted", "reason": "net_id_cap"})
            continue
        p_id = eb.net_ids.get(hop.p_net, -1)
        n_id = eb.net_ids.get(hop.n_net, -1)
        if p_id > 0:
            static_rib[static_rib == p_id] = hop_nid
        if n_id > 0:
            static_rib[static_rib == n_id] = hop_nid

        # Choose smallest width class >= ribbon_w_um (exact fit with 380/450/520 um ladder)
        rib_w_idx = next((i for i, w in enumerate(eb.width_um) if w >= hop.ribbon_w_um), len(eb.width_um) - 1)
        pa, na = eb.pads[hop.p_pad_a], eb.pads[hop.n_pad_a]
        pb, nb = eb.pads[hop.p_pad_b], eb.pads[hop.n_pad_b]
        mid_a = (0.5 * (pa.xy_mm[0] + na.xy_mm[0]), 0.5 * (pa.xy_mm[1] + na.xy_mm[1]))
        mid_b = (0.5 * (pb.xy_mm[0] + nb.xy_mm[0]), 0.5 * (pb.xy_mm[1] + nb.xy_mm[1]))
        st_node = _find_ribbon_launch_node(eb, static_rib, rib_w_idx, pa, na, mid_b, hop_nid, hop.setback_mm)
        tg_node = _find_ribbon_launch_node(eb, static_rib, rib_w_idx, pb, nb, mid_a, hop_nid, hop.setback_mm)
        if st_node is None or tg_node is None or st_node == tg_node:
            logs.append({"pair": [hop.p_net, hop.n_net], "status": "demoted", "reason": "no_launch_node"})
            continue
        hop_jobs.append((hop, hop_nid, rib_w_idx, st_node, tg_node))

    if not hop_jobs:
        return [], [], set(), [], logs

    # Route all ribbon hops simultaneously with negotiated congestion in kernel.c!
    # Reserve conservative paired-via OD so pair transitions have real room on dense boards.
    via_od_rib = max(eb.via_od_um, min(int(eb.via_od_um * 1.8), eb.via_od_um + eb.clearance_um + 150))
    via_clr_um = effective_via_clearance_um(eb)
    routed_nodes: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    with KernelHandle(
        eb.W, eb.H, L, eb.step_um, eb.clearance_um, eb.width_um,
        via_od_rib, via_clr_um, static_rib,
        via_drill_um=eb.via_drill_um, hole_to_hole_um=eb.hole_to_hole_um,
    ) as kh:
        for it in range(18):
            present = 0.8 * (1.45 ** min(it, 10))
            any_conf = False
            for hop, hop_nid, rib_w_idx, st_node, tg_node in hop_jobs:
                prev = routed_nodes.get(hop.hop_id)
                if prev is not None and it > 0:
                    # Must unpaint before calling kh.conflicts() because kernel.c counts occ > 0!
                    kh.paint(prev[0], prev[1], -1)
                    c_now = kh.conflicts(prev[0], prev[1], add_hist=0.6)
                    if c_now == 0:
                        kh.paint(prev[0], prev[1], +1)
                        continue
                    any_conf = True

                phys_flat = phys_x = phys_y = None
                if phys_guide is not None and it < 12:
                    pkey = hop.pair_id if hop.pair_id in phys_guide.net_flow else (
                        hop.p_net if hop.p_net in phys_guide.net_flow else None
                    )
                    if pkey is not None:
                        if phys_guide.has_hv_bias:
                            phys_x, phys_y = phys_guide.build_net_cost_bias(eb, pkey, directional=True)
                        else:
                            phys_flat = phys_guide.build_net_cost_bias(eb, pkey)

                path_res = kh.route_branch(
                    hop_nid,
                    np.array([st_node], dtype=np.int32),
                    int(tg_node),
                    rib_w_idx,
                    rib_w_idx,  # base_w == wide_w -> never necks down!
                    all_layers_mask,
                    present,
                    list(lcosts),
                    1.15,
                    via_cost,
                    np.empty(0, dtype=np.int32),
                    phys_cost=phys_flat,
                    phys_cost_x=phys_x,
                    phys_cost_y=phys_y,
                )
                if path_res is not None and len(path_res[0]) >= 2:
                    path, ws = path_res
                    kh.paint(path, ws, +1)
                    routed_nodes[hop.hop_id] = (path, ws)
                else:
                    routed_nodes.pop(hop.hop_id, None)
            if it > 0 and not any_conf:
                break

        # Keep only zero-conflict converged ribbons (unpaint before checking conflicts!)
        clean_ribbons: List[Tuple[PairHop, List[int]]] = []
        for hop, _hop_nid, _rib_w_idx, _st, _tg in hop_jobs:
            prev = routed_nodes.get(hop.hop_id)
            if prev is None:
                logs.append({"pair": [hop.p_net, hop.n_net], "status": "demoted", "reason": "no_ribbon_path"})
                continue
            kh.paint(prev[0], prev[1], -1)
            c_fin = kh.conflicts(prev[0], prev[1], add_hist=0.0)
            kh.paint(prev[0], prev[1], +1)
            if c_fin > 0:
                logs.append({"pair": [hop.p_net, hop.n_net], "status": "demoted", "reason": "ribbon_conflict"})
                continue
            clean_ribbons.append((hop, [int(x) for x in prev[0]]))

    # Split each converged ribbon into exact continuous (P, N) tracks + via pairs with incremental DRC checking
    checker = ExactViaChecker.from_copper(
        eb,
        list(fixed_copper_tracks),
        list(fixed_copper_vias),
        extra_cu_geoms=fixed_copper_arcs,
        extra_via_specs=fixed_copper_via_specs,
    )
    out_tracks: List[TrackSeg] = []
    out_vias: List[ViaPt] = []
    coupled_nets: Set[str] = set()
    coupled_hops: List[PairHop] = []

    for hop, nodes in clean_ribbons:
        # route_branch returns nodes from target -> start; orient consistently so runs[0] is at end A!
        pa_o, na_o = eb.pads[hop.p_pad_a], eb.pads[hop.n_pad_a]
        pb_o, nb_o = eb.pads[hop.p_pad_b], eb.pads[hop.n_pad_b]
        mid_a = (0.5 * (pa_o.xy_mm[0] + na_o.xy_mm[0]), 0.5 * (pa_o.xy_mm[1] + na_o.xy_mm[1]))
        mid_b = (0.5 * (pb_o.xy_mm[0] + nb_o.xy_mm[0]), 0.5 * (pb_o.xy_mm[1] + nb_o.xy_mm[1]))
        layer_runs = _trace_nodes_to_layer_runs(eb, nodes)
        if layer_runs:
            pt0 = layer_runs[0][1][0]
            if math.hypot(pt0[0] - mid_b[0], pt0[1] - mid_b[1]) < math.hypot(pt0[0] - mid_a[0], pt0[1] - mid_a[1]):
                layer_runs = _trace_nodes_to_layer_runs(eb, list(reversed(nodes)))
        split = split_ribbon_to_pair(eb, hop, layer_runs, exact_checker=checker)
        if split is None:
            logs.append({"pair": [hop.p_net, hop.n_net], "status": "demoted", "reason": "split_drc_guard"})
            continue
        tr_h, vi_h = split
        for nn, li_c, w_c, u, v in tr_h:
            checker.add_segment(nn, u, v, w_c, li_c)
        for vn, vx, vy in vi_h:
            checker.add_via(vn, vx, vy)
        out_tracks.extend(tr_h)
        out_vias.extend(vi_h)
        coupled_nets.add(hop.p_net)
        coupled_nets.add(hop.n_net)
        coupled_hops.append(hop)
        logs.append({
            "pair": [hop.p_net, hop.n_net],
            "status": "coupled_ok",
            "segs": len(tr_h),
            "vias": len(vi_h),
            "width_mm": hop.width_mm,
            "gap_mm": hop.gap_mm,
        })

    return out_tracks, out_vias, coupled_nets, coupled_hops, logs


def tune_diff_pair_skew(
    eb: ExtractedBoard,
    hops: Sequence[PairHop],
    tracks: List[TrackSeg],
    vias: List[ViaPt],
    *,
    exact_checker: Optional[ExactViaChecker] = None,
    delay_efficiency: float = 0.85,
    max_bumps_per_hop: int = 6,
) -> Tuple[List[TrackSeg], Dict[str, Any]]:
    """Milestone 1C: Post-cleanup coupling-derated, skew-local 45°-trapezoidal phase tuning.

    Places sparse (>= 3*w pitch, <= max(2.5*gap, 0.85 mm) amplitude) bumps on the shorter leg
    away from its partner track, verified against exact Shapely clearance against all copper/holes/edges.
    """
    if not hops:
        return tracks, {"hops_tuned": 0, "bumps_added": 0}

    cur_tracks = list(tracks)
    clr_mm = eb.clearance_um / 1000.0
    hclr_mm = max(eb.hole_clr_um, eb.clearance_um) / 1000.0
    edge_clr_mm = eb.edge_clr_um / 1000.0
    vrad_mm = eb.via_od_um / 2000.0
    vdrl_mm = eb.via_drill_um / 2000.0
    via_to_cu = max(vrad_mm + clr_mm, vdrl_mm + hclr_mm)
    board_inset = eb.board_poly.buffer(-(edge_clr_mm + 0.02))

    hops_tuned = 0
    bumps_added = 0

    for hop in hops:
        if hop.priority != "high_speed":
            continue
        for _bump_it in range(max_bumps_per_hop):
            len_p = sum(
                math.hypot(v[0] - u[0], v[1] - u[1])
                for nn, _li, _w, u, v in cur_tracks if nn == hop.p_net
            )
            len_n = sum(
                math.hypot(v[0] - u[0], v[1] - u[1])
                for nn, _li, _w, u, v in cur_tracks if nn == hop.n_net
            )
            diff = abs(len_p - len_n)
            if diff <= hop.skew_max_mm * 0.5:
                break
            short_net = hop.p_net if len_p < len_n else hop.n_net
            partner_net = hop.n_net if short_net == hop.p_net else hop.p_net
            need_geom = min(diff / max(0.5, min(1.0, delay_efficiency)), diff * 1.25)

            # Candidate straight segments on short_net long enough for a sparse >= 3*w trapezoid
            min_seg_len = max(6.0 * hop.width_mm, 1.4)
            cands = []
            for idx, (nn, li, w_c, u, v) in enumerate(cur_tracks):
                if nn != short_net:
                    continue
                L = math.hypot(v[0] - u[0], v[1] - u[1])
                if L >= min_seg_len:
                    cands.append((L, idx, li, w_c, u, v))
            if not cands:
                break
            cands.sort(reverse=True)

            placed_bump = False
            for L, idx, li, w_c, u, v in cands:
                dx, dy = (v[0] - u[0]) / L, (v[1] - u[1]) / L
                nx, ny = -dy, dx  # left normal
                # Pick side AWAY from partner track on the same layer
                mid = (0.5 * (u[0] + v[0]), 0.5 * (u[1] + v[1]))
                p_same = [sh.LineString([pu, pv]) for pn, pli, _, pu, pv in cur_tracks if pn == partner_net and pli == li]
                sign_order = (1.0, -1.0)
                if p_same:
                    p_union = sh.union_all(p_same)
                    d_plus = sh.Point(mid[0] + 0.3 * nx, mid[1] + 0.3 * ny).distance(p_union)
                    d_minus = sh.Point(mid[0] - 0.3 * nx, mid[1] - 0.3 * ny).distance(p_union)
                    sign_order = (1.0, -1.0) if d_plus >= d_minus else (-1.0, 1.0)

                # For a 45° trapezoid of height A and flat top F >= 3*w: ΔL = 2*A*(sqrt(2) - 1)
                max_amp = min(max(2.5 * hop.gap_mm, 0.85), (L - max(3.5 * w_c, 0.45)) * 0.42)
                target_amp = min(max_amp, need_geom / (2.0 * (_SQRT2 - 1.0)))
                min_amp = max(w_c + clr_mm, 0.16)
                if target_amp < min_amp:
                    continue

                # Build layer foreign geometry once for fast clearance check
                other_tr = [
                    (on, ow, sh.LineString([ou, ov]))
                    for oi, (on, oli, ow, ou, ov) in enumerate(cur_tracks)
                    if oi != idx and oli == li
                ]
                for sgn in sign_order:
                    # Try decreasing amplitudes from target_amp down to min_amp
                    for frac in (1.0, 0.75, 0.55, 0.40):
                        amp = round(target_amp * frac, 4)
                        if amp < min_amp:
                            continue
                        flat = max(3.0 * w_c, 0.35)
                        foot = 2.0 * amp + flat
                        if foot > L - 0.25:
                            continue
                        s_start = 0.5 * (L - foot)
                        p1 = (round(u[0] + s_start * dx, 6), round(u[1] + s_start * dy, 6))
                        p2 = (round(p1[0] + amp * dx + sgn * amp * nx, 6), round(p1[1] + amp * dy + sgn * amp * ny, 6))
                        p3 = (round(p2[0] + flat * dx, 6), round(p2[1] + flat * dy, 6))
                        p4 = (round(p3[0] + amp * dx - sgn * amp * nx, 6), round(p3[1] + amp * dy - sgn * amp * ny, 6))
                        poly_pts = [u, p1, p2, p3, p4, v]
                        bump_geom = sh.LineString(poly_pts)

                        # Board edge & hole checks
                        if not board_inset.covers(bump_geom):
                            continue
                        if any(bump_geom.distance(hg) < hclr_mm + 0.5 * w_c + 0.01 for hg in eb.holes):
                            continue
                        if any(bump_geom.distance(kg) < 0.5 * w_c + 0.015 for kg in eb.keep_tracks.get(li, ())):
                            continue
                        # ExactViaChecker + foreign tracks + vias + pads
                        ok_b = True
                        if exact_checker is not None:
                            for k_i in range(5):
                                if not exact_checker.segment_ok(short_net, li, poly_pts[k_i], poly_pts[k_i + 1], w_c):
                                    ok_b = False
                                    break
                        if not ok_b:
                            continue
                        for vn, vx, vy in vias:
                            if vn != short_net and bump_geom.distance(sh.Point(vx, vy)) < via_to_cu + 0.5 * w_c + 0.01:
                                ok_b = False
                                break
                        if not ok_b:
                            continue
                        for on, ow, og in other_tr:
                            if on == short_net:
                                # Same-net non-adjacent clearance check on inner bump legs (p1-p2-p3-p4)
                                if og.distance(sh.LineString([p2, p3])) < w_c + clr_mm + 0.01:
                                    ok_b = False
                                    break
                            else:
                                if bump_geom.distance(og) < 0.5 * (w_c + ow) + clr_mm + 0.01:
                                    ok_b = False
                                    break
                        if not ok_b:
                            continue
                        for pinfo in eb.pads.values():
                            if pinfo.net != short_net and li in pinfo.cu_polys:
                                if bump_geom.distance(pinfo.cu_polys[li]) < max(clr_mm, pinfo.clearance_mm) + 0.5 * w_c + 0.01:
                                    ok_b = False
                                    break
                        if not ok_b:
                            continue

                        # Accept bump! Replace segment idx with 5 exact octilinear segments
                        new_segs = [(short_net, li, w_c, poly_pts[k], poly_pts[k + 1]) for k in range(5)]
                        cur_tracks[idx : idx + 1] = new_segs
                        bumps_added += 1
                        placed_bump = True
                        break
                    if placed_bump:
                        break
                if placed_bump:
                    break
            if not placed_bump:
                break
        if bumps_added > 0:
            hops_tuned += 1

    return cur_tracks, {"hops_tuned": hops_tuned, "bumps_added": bumps_added}
