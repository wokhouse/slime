"""Paradigm 4 Slice 1: Coupled-Pose C Differential-Pair Router, Hybrid Fallback & Phase Tuning.

Architecture (zero `pcbnew` dependency — pure geometry + C `rt_route_pair_pose` + ExtractedBoard):
1. 4-tier anti-brittle pair decision router (`discover_diff_pairs`):
   explicit config/netclass -> suffix-isolated grammar + deny-list -> PCB topology sanity
   checks (shared endpoints, series C/R/CMC chains, pin adjacency, short-leg exemption) ->
   high-speed vs low-speed priority.
2. Coupled-Pose C core (`route_diff_pair_poses` calling `KernelHandle.route_pair_pose`):
   - Routes 2-pin AND multi-pad (>2 pin ESD/TP) diff-pair trunks via windowed `(li, x, y, dir, hand)`
     A* in C with exact dual-track checks, miter-safe K-step turns, anisotropic twin vias, and native
     `kTwist` layer-change polarity flips.
   - Staggered herringbone launch poses across dense connector/BGA rows.
   - 3-rung graceful degradation ladder (no 0% cliffs!):
       Rung 1: full pad-to-pad coupled pose route + octilinear bare-pad stubs
       Rung 2: KRT-style hybrid coupled-middle + partner-attracted (`attract_path`) independent breakouts
       Rung 3: logged single-ended fallback
   - Enclosed-pin guard before commit so pairs never seal adjacent single-ended pads.
3. Post-cleanup coupling-derated, skew-local phase tuning (`tune_diff_pair_skew`).
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import shapely as sh

from slime.nets import (
    find_diff_pairs,
    is_ground_net,
    is_high_speed_diff_stem,
    is_power_net,
    ref_prefix,
)
from slime.route.components import ExactViaChecker, stamp_copper_into_static
from slime.route.extract import ExtractedBoard, PadInfo, effective_via_clearance_um, effective_via_to_via_mm
from slime.route.kernel import KernelHandle
from slime.sexpr_io import DruRulesSummary

TrackSeg = Tuple[str, int, float, Tuple[float, float], Tuple[float, float]]
ViaPt = Tuple[str, float, float]

_SERIES_PASSIVE_PREFIXES = frozenset({"R", "C", "L", "FB"})
_SQRT2 = math.sqrt(2.0)

# Exact 8-way direction & unit normal tables matching pair_kernel.c!
_DP_DX = (1, 1, 0, -1, -1, -1, 0, 1)
_DP_DY = (0, 1, 1, 1, 0, -1, -1, -1)
_DP_TX = (1.0, 0.70710678, 0.0, -0.70710678, -1.0, -0.70710678, 0.0, 0.70710678)
_DP_TY = (0.0, 0.70710678, 1.0, 0.70710678, 0.0, -0.70710678, -1.0, -0.70710678)
_DP_NX = (0.0, -0.70710678, -1.0, -0.70710678, 0.0, 0.70710678, 1.0, 0.70710678)
_DP_NY = (1.0, 0.70710678, 0.0, -0.70710678, -1.0, -0.70710678, 0.0, 0.70710678)

DP_MOVE_START = 0
DP_MOVE_STRAIGHT = 1
DP_MOVE_TURN_L = 2
DP_MOVE_TURN_R = 3
DP_MOVE_VIA = 4
DP_MOVE_TWIST = 5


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


@dataclass(frozen=True)
class Fascicle:
    """Biomimetic vascular fascicle: ordered co-directed multi-lane differential bus sharing endpoints."""

    fascicle_id: str
    hops: Tuple[PairHop, ...]
    protocol_family: str       # "mipi" | "lvds" | "ddr" | "serial" | "other"
    inter_match: bool          # True ONLY for forwarded-clock / source-synchronous buses
    target_spread_mm: float    # target inter-pair length spread when inter_match=True
    lane_pitch_mm: float       # center-to-center pitch between adjacent pairs in the sheath
    normal_xy: Tuple[float, float] = (0.0, 1.0)  # consistent cross-bus ordering unit normal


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
    """Locate paired `(p_pad_key, n_pad_key, midpoint_mm, kind)` endpoints for `(p_net, n_net)`."""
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

    shared_refs = set(p_by_ref) & set(n_by_ref)
    for ref in shared_refs:
        if ref_prefix(ref) == "C":
            ref_pad_cnt = sum(1 for pd in eb.pads.values() if pd.ref == ref)
            if ref_pad_cnt == 2:
                return [], f"cross_capacitor:{ref}"

    endpoints: List[Tuple[str, str, Tuple[float, float], str]] = []
    used_p: Set[str] = set()
    used_n: Set[str] = set()

    for ref in sorted(shared_refs):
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

    for p_net, n_net in explicit_pairs:
        if p_net in eb.net_ids and n_net in eb.net_ids and (p_net, n_net) not in seen_pairs:
            seen_pairs.add((p_net, n_net))
            cand_pairs.append((p_net, n_net, "explicit"))

    for p_net, n_net in find_diff_pairs(nets_pool):
        if (p_net, n_net) not in seen_pairs and (n_net, p_net) not in seen_pairs:
            seen_pairs.add((p_net, n_net))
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

        if span_mm < max(3.5 * setback_mm, short_leg_mm) and src != "explicit":
            res.decisions.append({"pair": [p_net, n_net], "status": "short_leg", "span_mm": round(span_mm, 2), "source": src})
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


_INTER_MIPI_RE = re.compile(r"(?:MIPI|CSI|DSI|DPHY|CAM\d*)", re.IGNORECASE)
_INTER_LVDS_RE = re.compile(r"(?:LVDS|OLDI|FPD)", re.IGNORECASE)
_INTER_DDR_RE = re.compile(r"(?:DDR|DQS|DQ\d|CK_)", re.IGNORECASE)
_INTRA_ONLY_RE = re.compile(r"(?:PCIE|PET\d|PER\d|USB|SATA|ETH|MDI|TRD\d|GMSL|SGMII|SERDES|RS485|CAN)", re.IGNORECASE)


def classify_bus_protocol(net_names: Sequence[str]) -> Tuple[str, bool, float]:
    """Protocol-aware match-group gate -> `(family, inter_match, target_spread_mm)` on signal basenames.

    Uses `signal_basename()` so hierarchical sheet names (e.g. `/DSI to LVDS/LVDS.D0_P`) never
    misclassify an LVDS bus as DSI/MIPI.
    """
    from slime.nets import signal_basename

    joined = " ".join(signal_basename(n) for n in net_names)
    if _INTRA_ONLY_RE.search(joined):
        return ("serial", False, 0.0)
    if _INTER_LVDS_RE.search(joined):
        return ("lvds", True, 0.25)
    if _INTER_MIPI_RE.search(joined):
        return ("mipi", True, 0.12)
    if _INTER_DDR_RE.search(joined):
        return ("ddr", True, 0.15)
    return ("other", False, 0.0)


def group_fascicles(eb: ExtractedBoard, hops: Sequence[PairHop]) -> List[Fascicle]:
    """Group co-directed `PairHop`s sharing endpoint components + protocol into ordered `Fascicle`s.

    When both endpoints are multi-pin ICs/connectors (>= 4 pads), keys by the unordered `(ref_a, ref_b)`
    pair so buses leaving opposite sides of a bridge IC (e.g. DSI vs LVDS on U3) stay distinct.
    When one endpoint is a 2-pin series passive (R*/C*), anchors on the parent IC/connector.
    """
    if not hops:
        return []
    pad_cnt_by_ref: Dict[str, int] = defaultdict(int)
    for pd in eb.pads.values():
        pad_cnt_by_ref[pd.ref] += 1

    buckets: Dict[Tuple[str, str], List[PairHop]] = defaultdict(list)
    for hop in hops:
        pa, pb = eb.pads[hop.p_pad_a], eb.pads[hop.p_pad_b]
        fam, _, _ = classify_bus_protocol((hop.p_net, hop.n_net))
        ca, cb = pad_cnt_by_ref[pa.ref], pad_cnt_by_ref[pb.ref]
        if ca >= 4 and cb >= 4:
            anchor = f"{min(pa.ref, pb.ref)}_{max(pa.ref, pb.ref)}"
        elif ca > cb:
            anchor = pa.ref
        elif cb > ca:
            anchor = pb.ref
        else:
            anchor = f"{min(pa.ref, pb.ref)}_{max(pa.ref, pb.ref)}"
        buckets[(anchor, fam)].append(hop)

    fascicles: List[Fascicle] = []
    for idx, ((anchor, _fam), group) in enumerate(sorted(buckets.items())):
        if not group:
            continue
        # Compute mean bus travel vector and cross-bus normal for deterministic planar lane ordering
        mids_a = [
            (0.5 * (eb.pads[h.p_pad_a].xy_mm[0] + eb.pads[h.n_pad_a].xy_mm[0]),
             0.5 * (eb.pads[h.p_pad_a].xy_mm[1] + eb.pads[h.n_pad_a].xy_mm[1]))
            for h in group
        ]
        mids_b = [
            (0.5 * (eb.pads[h.p_pad_b].xy_mm[0] + eb.pads[h.n_pad_b].xy_mm[0]),
             0.5 * (eb.pads[h.p_pad_b].xy_mm[1] + eb.pads[h.n_pad_b].xy_mm[1]))
            for h in group
        ]
        ax = sum(p[0] for p in mids_a) / len(mids_a)
        ay = sum(p[1] for p in mids_a) / len(mids_a)
        bx = sum(p[0] for p in mids_b) / len(mids_b)
        by = sum(p[1] for p in mids_b) / len(mids_b)
        dl = math.hypot(bx - ax, by - ay)
        tx, ty = ((bx - ax) / dl, (by - ay) / dl) if dl > 1e-4 else (1.0, 0.0)
        nx, ny = -ty, tx

        # Order lanes 0..M-1 monotonically along cross-bus normal (nx, ny)
        ordered = sorted(
            group,
            key=lambda h: (
                0.5 * (eb.pads[h.p_pad_a].xy_mm[0] + eb.pads[h.n_pad_a].xy_mm[0]) * nx
                + 0.5 * (eb.pads[h.p_pad_a].xy_mm[1] + eb.pads[h.n_pad_a].xy_mm[1]) * ny
            ),
        )
        all_nets = [n for h in ordered for n in (h.p_net, h.n_net)]
        fam_eff, inter_m, spread_mm = classify_bus_protocol(all_nets)
        if len(ordered) < 2:
            inter_m = False
        w_med = sorted(h.width_mm for h in ordered)[len(ordered) // 2]
        g_med = sorted(h.gap_mm for h in ordered)[len(ordered) // 2]
        clr_mm = eb.clearance_um / 1000.0
        # Comfortable EMI pitch: pair width (2w + g) + max(2.5*w, 2*clr)
        lane_pitch = round(2.0 * w_med + g_med + max(2.5 * w_med, 2.0 * clr_mm), 4)
        fascicles.append(Fascicle(
            fascicle_id=f"fasc_{idx:02d}_{fam_eff}_{anchor}",
            hops=tuple(ordered),
            protocol_family=fam_eff,
            inter_match=inter_m,
            target_spread_mm=spread_mm,
            lane_pitch_mm=lane_pitch,
            normal_xy=(round(nx, 6), round(ny, 6)),
        ))
    return fascicles


def _vec_to_dir8(dx: float, dy: float) -> int:
    ang = math.atan2(dy, dx)
    return int(round(ang / (math.pi / 4.0))) & 7


def _hand_for_dir(p_xy: Tuple[float, float], n_xy: Tuple[float, float], d: int) -> int:
    dot = (p_xy[0] - n_xy[0]) * _DP_NX[d] + (p_xy[1] - n_xy[1]) * _DP_NY[d]
    return 0 if dot >= 0.0 else 1


def _octilinear_2seg(a: Tuple[float, float], b: Tuple[float, float]) -> List[List[Tuple[float, float]]]:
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


def _simplify_polyline(pts: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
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
        l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
        if l1 < 1e-6 or l2 < 1e-6:
            continue
        cross = abs(v1x * v2y - v1y * v2x) / (l1 * l2)
        dot = (v1x * v2x + v1y * v2y) / (l1 * l2)
        if cross < 1e-4 and dot > 0.0:
            continue
        out.append((bx, by))
    out.append(dedup[-1])
    return out


def _offset_octilinear_run(
    pts: Sequence[Tuple[float, float]],
    signed_off_mm: float,
) -> Optional[List[Tuple[float, float]]]:
    """Exact mitered parallel offset of an already miter-safe 0/45/90 centerline polyline."""
    pts = _simplify_polyline(pts)
    if len(pts) < 2:
        return None
    dirs: List[Tuple[float, float]] = []
    norms: List[Tuple[float, float]] = []
    for i in range(len(pts) - 1):
        dx, dy = pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]
        L = math.hypot(dx, dy)
        if L < 1e-6:
            return None
        dirs.append((dx / L, dy / L))
        norms.append((-dy / L, dx / L))

    out: List[Tuple[float, float]] = [
        (round(pts[0][0] + signed_off_mm * norms[0][0], 6), round(pts[0][1] + signed_off_mm * norms[0][1], 6))
    ]
    for i in range(1, len(pts) - 1):
        n0x, n0y = norms[i - 1]
        n1x, n1y = norms[i]
        mx, my = n0x + n1x, n0y + n1y
        ml = math.hypot(mx, my)
        if ml < 1e-4:
            return None
        bx, by = mx / ml, my / ml
        denom = bx * n0x + by * n0y
        if denom < 0.65:
            return None
        sc = signed_off_mm / denom
        out.append((round(pts[i][0] + sc * bx, 6), round(pts[i][1] + sc * by, 6)))
    out.append((round(pts[-1][0] + signed_off_mm * norms[-1][0], 6), round(pts[-1][1] + signed_off_mm * norms[-1][1], 6)))

    for i in range(len(dirs)):
        odx, ody = out[i + 1][0] - out[i][0], out[i + 1][1] - out[i][1]
        if odx * dirs[i][0] + ody * dirs[i][1] <= 1e-4:
            return None
    return out


def _stub_clears(
    checker: Optional[ExactViaChecker],
    net_nm: str,
    lay_c: int,
    u: Tuple[float, float],
    v: Tuple[float, float],
    w_mm: float,
    pad_poly: Optional[sh.Geometry] = None,
) -> bool:
    if checker is None or math.hypot(v[0] - u[0], v[1] - u[1]) < 1e-5:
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


def _compute_via_half_sep_mm(eb: ExtractedBoard, hop: PairHop) -> float:
    clr_mm = eb.clearance_um / 1000.0
    hclr_mm = max(eb.hole_clr_um, eb.clearance_um) / 1000.0
    via_to_cu = max(eb.via_od_um / 2000.0 + clr_mm, eb.via_drill_um / 2000.0 + hclr_mm)
    return max(
        hop.offset_mm,
        0.5 * effective_via_to_via_mm(eb) + 0.02,
        0.5 * (eb.via_od_um / 1000.0 + hop.via_gap_mm) + 0.02,
        via_to_cu + 0.5 * hop.width_mm - hop.offset_mm + 0.025,
    )


def poses_to_pair_copper(
    eb: ExtractedBoard,
    hop: PairHop,
    poses: np.ndarray,
    via_half_sep_mm: float,
    *,
    exact_checker: Optional[ExactViaChecker] = None,
) -> Optional[Tuple[List[TrackSeg], List[ViaPt], Tuple[int, Tuple[float, float], Tuple[float, float]], Tuple[int, Tuple[float, float], Tuple[float, float]]]]:
    """Decode C `rt_route_pair_pose` `(M, 6)` array into exact continuous `(tracks, vias, start_tips, end_tips)`."""
    if poses is None or len(poses) < 2:
        return None
    step_mm = eb.step_um / 1000.0
    off = hop.offset_mm
    clr_mm = eb.clearance_um / 1000.0
    hclr_mm = max(eb.hole_clr_um, eb.clearance_um) / 1000.0
    via_to_cu = max(eb.via_od_um / 2000.0 + clr_mm, eb.via_drill_um / 2000.0 + hclr_mm)
    via_to_via = effective_via_to_via_mm(eb)
    # Ensure stag_cells matches pair_kernel.c exactly (same-side kTwist on both cardinal & 45-deg diagonals!)
    stag_cells = max(3, min(16, int(math.ceil((2.1 * via_half_sep_mm * 1000.0) / eb.step_um))))

    def _xy(gx: int, gy: int) -> Tuple[float, float]:
        return (round(eb.x0_mm + gx * step_mm, 6), round(eb.y0_mm + gy * step_mm, 6))

    runs: List[Tuple[int, int, List[Tuple[float, float]]]] = []
    trans: List[Tuple[int, Tuple[int, int, int, int, int], Tuple[int, int, int, int, int]]] = []

    p0 = poses[0]
    cur_li, cur_hand = int(p0[0]), int(p0[4])
    cur_pts: List[Tuple[float, float]] = [_xy(int(p0[1]), int(p0[2]))]

    for idx in range(1, len(poses)):
        pr = poses[idx - 1]
        nw = poses[idx]
        mv = int(nw[5])
        nli, nx, ny, ndir, nhand = int(nw[0]), int(nw[1]), int(nw[2]), int(nw[3]), int(nw[4])
        if mv in (DP_MOVE_VIA, DP_MOVE_TWIST):
            runs.append((cur_li, cur_hand, cur_pts))
            trans.append((mv, (int(pr[0]), int(pr[1]), int(pr[2]), int(pr[3]), int(pr[4])), (nli, nx, ny, ndir, nhand)))
            cur_li, cur_hand = nli, nhand
            cur_pts = [_xy(nx, ny)]
        else:
            cur_pts.append(_xy(nx, ny))
    runs.append((cur_li, cur_hand, cur_pts))

    out_tracks: List[TrackSeg] = []
    out_vias: List[ViaPt] = []

    run_tips: List[Tuple[int, List[Tuple[float, float]], List[Tuple[float, float]]]] = []
    for r_idx, (li, hand, pts) in enumerate(runs):
        sgn = 1.0 if hand == 0 else -1.0
        sp = _simplify_polyline(pts)
        if len(sp) >= 2:
            p_pts = _offset_octilinear_run(sp, sgn * off)
            n_pts = _offset_octilinear_run(sp, -sgn * off)
            if p_pts is None or n_pts is None:
                return None
            for i in range(len(p_pts) - 1):
                out_tracks.append((hop.p_net, li, hop.width_mm, p_pts[i], p_pts[i + 1]))
            for i in range(len(n_pts) - 1):
                out_tracks.append((hop.n_net, li, hop.width_mm, n_pts[i], n_pts[i + 1]))
            run_tips.append((li, p_pts, n_pts))
        else:
            d_ref = trans[r_idx][1][3] if r_idx < len(trans) else trans[r_idx - 1][2][3]
            cx, cy = sp[0]
            pp = (round(cx + sgn * off * _DP_NX[d_ref], 6), round(cy + sgn * off * _DP_NY[d_ref], 6))
            np_ = (round(cx - sgn * off * _DP_NX[d_ref], 6), round(cy - sgn * off * _DP_NY[d_ref], 6))
            run_tips.append((li, [pp], [np_]))

    req_vt = via_to_cu + 0.5 * hop.width_mm + 0.008
    min_pn_c = hop.width_mm + clr_mm - 0.0005

    def _leg_cands(net_nm: str, lay_c: int, pt_from: Tuple[float, float], pt_to: Tuple[float, float], partner_vpt: sh.Point, pref_second: bool) -> List[List[Tuple[float, float]]]:
        if math.hypot(pt_to[0] - pt_from[0], pt_to[1] - pt_from[1]) < 1e-5:
            return [[pt_from]]
        cands = list(_octilinear_2seg(pt_from, pt_to))
        if pref_second and len(cands) == 2:
            cands = [cands[1], cands[0]]
        mx_c, my_c = 0.5 * (pt_from[0] + pt_to[0]), 0.5 * (pt_from[1] + pt_to[1])
        avx, avy = mx_c - partner_vpt.x, my_c - partner_vpt.y
        avl = math.hypot(avx, avy)
        if avl > 1e-4:
            bx = round(partner_vpt.x + (req_vt + 0.10) * (avx / avl), 6)
            by = round(partner_vpt.y + (req_vt + 0.10) * (avy / avl), 6)
            for c1 in _octilinear_2seg(pt_from, (bx, by)):
                for c2 in _octilinear_2seg((bx, by), pt_to):
                    cands.append(c1[:-1] + c2)
        valid: List[List[Tuple[float, float]]] = []
        for cand in cands:
            ok_c = True
            for k_i in range(len(cand) - 1):
                if sh.LineString([cand[k_i], cand[k_i + 1]]).distance(partner_vpt) < req_vt:
                    ok_c = False
                    break
                if exact_checker is not None and not exact_checker.segment_ok(net_nm, lay_c, cand[k_i], cand[k_i + 1], hop.width_mm, tol_mm=0.008):
                    ok_c = False
                    break
            if ok_c:
                valid.append(cand)
        return valid

    for t_idx, (mv, pr, _nw) in enumerate(trans):
        li_a, p_a, n_a = run_tips[t_idx]
        li_b, p_b, n_b = run_tips[t_idx + 1]
        ax, ay = _xy(pr[1], pr[2])
        d_in = pr[3]
        hand_a = pr[4]
        sgn = 1.0 if hand_a == 0 else -1.0
        tx, ty = _DP_TX[d_in], _DP_TY[d_in]
        nx, ny = _DP_NX[d_in], _DP_NY[d_in]
        stag_dx = stag_cells * _DP_DX[d_in] * step_mm
        stag_dy = stag_cells * _DP_DY[d_in] * step_mm

        # Probe tiny along-tangent slide (<= 0.20 mm) to absorb grid quantization of continuous twin vias
        vp = vn = None
        for slide in (0.0, -0.10, 0.10, -0.20, 0.20):
            sax = ax + slide * tx
            say = ay + slide * ty
            if mv == DP_MOVE_VIA:
                cvp = (round(sax + sgn * via_half_sep_mm * nx, 6), round(say + sgn * via_half_sep_mm * ny, 6))
                cvn = (round(sax - sgn * via_half_sep_mm * nx, 6), round(say - sgn * via_half_sep_mm * ny, 6))
            else:
                cvp = (round(sax + sgn * via_half_sep_mm * nx, 6), round(say + sgn * via_half_sep_mm * ny, 6))
                cvn = (round(sax + stag_dx + sgn * via_half_sep_mm * nx, 6), round(say + stag_dy + sgn * via_half_sep_mm * ny, 6))
            if exact_checker is None or (exact_checker.ok(hop.p_net, sh.Point(*cvp)) and exact_checker.ok(hop.n_net, sh.Point(*cvn))):
                vp, vn = cvp, cvn
                break
        if vp is None or vn is None:
            return None
        out_vias.append((hop.p_net, vp[0], vp[1]))
        out_vias.append((hop.n_net, vn[0], vn[1]))

        vp_pt, vn_pt = sh.Point(*vp), sh.Point(*vn)
        # Jointly select non-colliding (P, N) transition elbows on li_a and li_b
        layer_pairs = (
            (li_a, p_a[-1], vp, False, n_a[-1], vn, mv == DP_MOVE_TWIST),
            (li_b, vp, p_b[0], False, vn, n_b[0], False),
        )
        for lay_c, p_from, p_to, p_pref2, n_from, n_to, n_pref2 in layer_pairs:
            p_cands = _leg_cands(hop.p_net, lay_c, p_from, p_to, vn_pt, p_pref2)
            n_cands = _leg_cands(hop.n_net, lay_c, n_from, n_to, vp_pt, n_pref2)
            if not p_cands or not n_cands:
                return None
            chosen_pair = None
            for cp in p_cands:
                gp = sh.LineString(cp) if len(cp) >= 2 else sh.Point(*cp[0])
                for cn in n_cands:
                    gn = sh.LineString(cn) if len(cn) >= 2 else sh.Point(*cn[0])
                    if gp.distance(gn) >= min_pn_c:
                        chosen_pair = (cp, cn)
                        break
                if chosen_pair is not None:
                    break
            if chosen_pair is None:
                return None
            for k_i in range(len(chosen_pair[0]) - 1):
                out_tracks.append((hop.p_net, lay_c, hop.width_mm, chosen_pair[0][k_i], chosen_pair[0][k_i + 1]))
            for k_i in range(len(chosen_pair[1]) - 1):
                out_tracks.append((hop.n_net, lay_c, hop.width_mm, chosen_pair[1][k_i], chosen_pair[1][k_i + 1]))

    p_segs: Dict[int, List[sh.LineString]] = defaultdict(list)
    n_segs: Dict[int, List[sh.LineString]] = defaultdict(list)
    for net_nm, lay_c, w_c, u, v in out_tracks:
        if math.hypot(v[0] - u[0], v[1] - u[1]) < 1e-5:
            continue
        if exact_checker is not None and not exact_checker.segment_ok(net_nm, lay_c, u, v, w_c, tol_mm=0.008):
            return None
        ls = sh.LineString([u, v])
        (p_segs if net_nm == hop.p_net else n_segs)[lay_c].append(ls)

    for li_c, plist in p_segs.items():
        nlist = n_segs.get(li_c, ())
        for ps in plist:
            for ns in nlist:
                if ps.distance(ns) < min_pn_c:
                    return None
    for i_v, (vn1, x1, y1) in enumerate(out_vias):
        pt1 = sh.Point(x1, y1)
        for _vn2, x2, y2 in out_vias[i_v + 1 :]:
            if math.hypot(x1 - x2, y1 - y2) < via_to_via + 0.004:
                return None
        pmap = n_segs if vn1 == hop.p_net else p_segs
        for segs_l in pmap.values():
            for seg in segs_l:
                if pt1.distance(seg) < req_vt - 0.004:
                    return None

    start_tips = (run_tips[0][0], run_tips[0][1][0], run_tips[0][2][0])
    end_tips = (run_tips[-1][0], run_tips[-1][1][-1], run_tips[-1][2][-1])
    return out_tracks, out_vias, start_tips, end_tips


def _build_launch_poses(
    eb: ExtractedBoard,
    pa: PadInfo,
    na: PadInfo,
    other_mid: Tuple[float, float],
    setback_list_mm: Sequence[float],
    *,
    is_target: bool = False,
    allow_all_layers: bool = False,
    fp_centroids: Optional[Mapping[str, Tuple[float, float]]] = None,
) -> List[Tuple[int, int, int, int, int]]:
    mx, my = 0.5 * (pa.xy_mm[0] + na.xy_mm[0]), 0.5 * (pa.xy_mm[1] + na.xy_mm[1])
    dx_t, dy_t = other_mid[0] - mx, other_mid[1] - my
    dl_t = math.hypot(dx_t, dy_t)
    ux_t, uy_t = (dx_t / dl_t, dy_t / dl_t) if dl_t > 1e-4 else (1.0, 0.0)

    pdx, pdy = pa.xy_mm[0] - na.xy_mm[0], pa.xy_mm[1] - na.xy_mm[1]
    pdl = math.hypot(pdx, pdy)
    if pdl > 0.05:
        nx, ny = -pdy / pdl, pdx / pdl
        # On multi-pin perimeter packages (QFN/TQFP/connectors), ALWAYS launch outward away from the body
        # (matching SlimePlan's organ-capsule perimeter physics rather than plunging into the thermal pad!)
        fc = fp_centroids.get(pa.ref) if fp_centroids else None
        out_orient = False
        if fc is not None:
            ox, oy = mx - fc[0], my - fc[1]
            if math.hypot(ox, oy) >= 1.2 and abs(nx * ox + ny * oy) >= 0.8:
                if nx * ox + ny * oy < 0.0:
                    nx, ny = -nx, -ny
                out_orient = True
        if not out_orient and (nx * ux_t + ny * uy_t < 0.0):
            nx, ny = -nx, -ny
        ux, uy = nx, ny
    else:
        ux, uy = ux_t, uy_t

    d_out = _vec_to_dir8(ux, uy)
    d_travel = (d_out + 4) & 7 if is_target else d_out
    cand_dirs = [d_travel, (d_travel + 1) & 7, (d_travel + 7) & 7]

    shared_lays = [li for li in pa.layers if li in na.layers]
    if allow_all_layers:
        cand_lays = list(dict.fromkeys(shared_lays + list(range(len(eb.route_layers)))))
    else:
        cand_lays = shared_lays or list(dict.fromkeys(list(pa.layers) + list(na.layers)))

    step_mm = eb.step_um / 1000.0
    poses: List[Tuple[int, int, int, int, int]] = []
    seen: Set[Tuple[int, int, int, int, int]] = set()
    for sb in setback_list_mm:
        tx = mx + sb * ux
        ty = my + sb * uy
        gx = int(round((tx - eb.x0_mm) / step_mm))
        gy = int(round((ty - eb.y0_mm) / step_mm))
        if not (3 <= gx < eb.W - 3 and 3 <= gy < eb.H - 3):
            continue
        for li in cand_lays:
            for d in cand_dirs:
                h = _hand_for_dir(pa.xy_mm, na.xy_mm, d)
                key = (li, gx, gy, d, h)
                if key not in seen:
                    seen.add(key)
                    poses.append(key)
    return poses


def _connect_direct_pad_stubs(
    eb: ExtractedBoard,
    hop: PairHop,
    p_pad: PadInfo,
    n_pad: PadInfo,
    run_li: int,
    p_tip: Tuple[float, float],
    n_tip: Tuple[float, float],
    is_end: int,
    exact_checker: Optional[ExactViaChecker],
) -> Optional[List[TrackSeg]]:
    if run_li not in p_pad.layers or run_li not in n_pad.layers:
        return None
    p_from, p_to = (p_pad.xy_mm, p_tip) if is_end == 0 else (p_tip, p_pad.xy_mm)
    n_from, n_to = (n_pad.xy_mm, n_tip) if is_end == 0 else (n_tip, n_pad.xy_mm)
    pp_s = p_pad.cu_polys.get(run_li)
    np_s = n_pad.cu_polys.get(run_li)
    p_ok = [
        c for c in _octilinear_2seg(p_from, p_to)
        if all(
            _stub_clears(exact_checker, hop.p_net, run_li, c[k], c[k + 1], hop.width_mm, pp_s if (k == 0 and p_from == p_pad.xy_mm) or (k == len(c) - 2 and p_to == p_pad.xy_mm) else None)
            for k in range(len(c) - 1)
        )
    ]
    n_ok = [
        c for c in _octilinear_2seg(n_from, n_to)
        if all(
            _stub_clears(exact_checker, hop.n_net, run_li, c[k], c[k + 1], hop.width_mm, np_s if (k == 0 and n_from == n_pad.xy_mm) or (k == len(c) - 2 and n_to == n_pad.xy_mm) else None)
            for k in range(len(c) - 1)
        )
    ]
    clr_mm = eb.clearance_um / 1000.0
    min_sep = hop.width_mm + clr_mm - 0.0005
    best_pair = None
    best_sep = -1.0
    for cp in p_ok:
        lp = sh.LineString(cp)
        for cn in n_ok:
            sep = lp.distance(sh.LineString(cn))
            if sep >= min_sep and sep > best_sep:
                best_sep = sep
                best_pair = (cp, cn)
    if best_pair is None:
        return None
    segs: List[TrackSeg] = []
    for k in range(len(best_pair[0]) - 1):
        segs.append((hop.p_net, run_li, hop.width_mm, best_pair[0][k], best_pair[0][k + 1]))
    for k in range(len(best_pair[1]) - 1):
        segs.append((hop.n_net, run_li, hop.width_mm, best_pair[1][k], best_pair[1][k + 1]))
    return segs


def _trim_seg_end(u: Tuple[float, float], v: Tuple[float, float], trim_mm: float, at_end: bool) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    dl = math.hypot(v[0] - u[0], v[1] - u[1])
    if dl <= trim_mm + 0.05:
        return None
    f = trim_mm / dl
    if at_end:
        return (u, (round(v[0] - f * (v[0] - u[0]), 6), round(v[1] - f * (v[1] - u[1]), 6)))
    return ((round(u[0] + f * (v[0] - u[0]), 6), round(u[1] + f * (v[1] - u[1]), 6)), v)


def _trim_mid_for_hybrid_stamp(
    mid_tracks: Sequence[TrackSeg],
    p_tip: Tuple[float, float],
    n_tip: Tuple[float, float],
    trim_mm: float = 0.45,
) -> List[TrackSeg]:
    """Shorten segments touching `(p_tip, n_tip)` before stamping into `static_mid` so hybrid leg arrival isn't blocked."""
    out: List[TrackSeg] = []
    tips = (p_tip, n_tip)
    for nn, li, w, u, v in mid_tracks:
        tu, tv = u, v
        for tp in tips:
            if math.hypot(tu[0] - tp[0], tu[1] - tp[1]) < 0.05:
                r = _trim_seg_end(tu, tv, trim_mm, at_end=False)
                if r is None:
                    tu = tv
                    break
                tu, tv = r
            if math.hypot(tv[0] - tp[0], tv[1] - tp[1]) < 0.05:
                r = _trim_seg_end(tu, tv, trim_mm, at_end=True)
                if r is None:
                    tu = tv
                    break
                tu, tv = r
        if math.hypot(tv[0] - tu[0], tv[1] - tu[1]) > 0.02:
            out.append((nn, li, w, tu, tv))
    return out


def _route_hybrid_breakout_pair(
    eb: ExtractedBoard,
    static_with_mid: np.ndarray,
    hop: PairHop,
    p_pad: PadInfo,
    n_pad: PadInfo,
    run_li: int,
    p_tip: Tuple[float, float],
    n_tip: Tuple[float, float],
    w_idx: int,
    lcosts: Sequence[float],
    via_cost: float,
    exact_checker: Optional[ExactViaChecker],
    mid_tracks: Sequence[TrackSeg] = (),
    mid_vias: Sequence[ViaPt] = (),
) -> Optional[Tuple[List[TrackSeg], List[ViaPt]]]:
    """KRT-style hybrid breakout: route short independent end legs with partner `attract_path` lane bias.

    Routes on `static_with_mid` (with the coupled middle already stamped so breakouts never cross `tr_mid`),
    tries both `(P, N)` and `(N, P)` orderings with 4-iter mini-negotiation, and validates every segment
    and via cleanly via `_verify_pair_copper_clean`!
    """
    if p_pad.key not in eb.pin_nodes or n_pad.key not in eb.pin_nodes:
        return None
    step_mm = eb.step_um / 1000.0
    N = eb.W * eb.H
    L = len(eb.route_layers)
    all_mask = (1 << L) - 1
    via_clr_um = effective_via_clearance_um(eb)

    def _pt_to_free_node(li: int, pt: Tuple[float, float], nid: int) -> int:
        gx0 = max(2, min(eb.W - 3, int(round((pt[0] - eb.x0_mm) / step_mm))))
        gy0 = max(2, min(eb.H - 3, int(round((pt[1] - eb.y0_mm) / step_mm))))
        s0 = static_with_mid[0, li]
        if s0[gy0, gx0] in (0, nid):
            return li * N + gy0 * eb.W + gx0
        for rad in (1, 2):
            for dy in range(-rad, rad + 1):
                for dx in range(-rad, rad + 1):
                    gx, gy = gx0 + dx, gy0 + dy
                    if 2 <= gx < eb.W - 2 and 2 <= gy < eb.H - 2 and s0[gy, gx] in (0, nid):
                        return li * N + gy * eb.W + gx
        return li * N + gy0 * eb.W + gx0

    p_nid = eb.net_ids[hop.p_net]
    n_nid = eb.net_ids[hop.n_net]
    p_start_node, p_esc = eb.pin_nodes[p_pad.key]
    n_start_node, n_esc = eb.pin_nodes[n_pad.key]
    p_tg = _pt_to_free_node(run_li, p_tip, p_nid)
    n_tg = _pt_to_free_node(run_li, n_tip, n_nid)
    if p_tg == n_tg:
        return None

    # Use single-track base width class 0 (or w_idx when equal) so tight 0.4-0.5 mm escapes clear neighbors
    leg_w_mm = min(hop.width_mm, eb.width_um[0] / 1000.0) if eb.width_um[0] / 1000.0 < hop.width_mm else hop.width_mm
    leg_w_idx = 0

    def _nodes_to_copper(
        net_nm: str,
        nodes_arr: np.ndarray,
        esc_pts: Sequence[Tuple[float, float]],
        tip_pt: Tuple[float, float],
        pad_obj: PadInfo,
    ) -> Tuple[List[TrackSeg], List[ViaPt]]:
        seq = list(reversed([int(u) for u in nodes_arr]))
        tr_l: List[TrackSeg] = []
        vi_l: List[ViaPt] = []
        if esc_pts and len(esc_pts) >= 2:
            li_e = seq[0] // N
            for k in range(len(esc_pts) - 1):
                tr_l.append((net_nm, li_e, leg_w_mm, esc_pts[k], esc_pts[k + 1]))
        # Group consecutive same-layer cells & simplify collinear grid steps
        cur_li = seq[0] // N
        cur_pts: List[Tuple[float, float]] = []
        for u in seq:
            lu = u // N
            ru = u % N
            pt = (round(eb.x0_mm + (ru % eb.W) * step_mm, 6), round(eb.y0_mm + (ru // eb.W) * step_mm, 6))
            if lu != cur_li:
                sp = _simplify_polyline(cur_pts)
                for k in range(len(sp) - 1):
                    tr_l.append((net_nm, cur_li, leg_w_mm, sp[k], sp[k + 1]))
                if cur_pts:
                    vi_l.append((net_nm, cur_pts[-1][0], cur_pts[-1][1]))
                cur_li = lu
                cur_pts = [pt]
            else:
                cur_pts.append(pt)
        sp = _simplify_polyline(cur_pts)
        for k in range(len(sp) - 1):
            tr_l.append((net_nm, cur_li, leg_w_mm, sp[k], sp[k + 1]))

        # Clean octilinear micro-snap checking BOTH elbows of _octilinear_2seg!
        if cur_pts and math.hypot(tip_pt[0] - cur_pts[-1][0], tip_pt[1] - cur_pts[-1][1]) > 1e-5:
            cands_t = _octilinear_2seg(cur_pts[-1], tip_pt)
            snap_c = cands_t[0]
            if exact_checker is not None:
                for cand in cands_t:
                    if all(exact_checker.segment_ok(net_nm, cur_li, cand[k], cand[k + 1], leg_w_mm, tol_mm=0.008) for k in range(len(cand) - 1)):
                        snap_c = cand
                        break
            for k in range(len(snap_c) - 1):
                tr_l.append((net_nm, cur_li, leg_w_mm, snap_c[k], snap_c[k + 1]))
        if not esc_pts:
            st_li = seq[0] // N
            rs = seq[0] % N
            ps = (round(eb.x0_mm + (rs % eb.W) * step_mm, 6), round(eb.y0_mm + (rs // eb.W) * step_mm, 6))
            if math.hypot(pad_obj.xy_mm[0] - ps[0], pad_obj.xy_mm[1] - ps[1]) > 1e-5:
                cands_p = _octilinear_2seg(pad_obj.xy_mm, ps)
                snap_p = cands_p[0]
                pp_s = pad_obj.cu_polys.get(st_li)
                if exact_checker is not None:
                    for cand in cands_p:
                        if all(_stub_clears(exact_checker, net_nm, st_li, cand[k], cand[k + 1], leg_w_mm, pp_s if k == 0 else None) for k in range(len(cand) - 1)):
                            snap_p = cand
                            break
                for k in range(len(snap_p) - 1):
                    tr_l.append((net_nm, st_li, leg_w_mm, snap_p[k], snap_p[k + 1]))
        return tr_l, vi_l

    leg_defs = [
        (hop.p_net, p_nid, p_start_node, p_tg, p_esc, p_tip, p_pad),
        (hop.n_net, n_nid, n_start_node, n_tg, n_esc, n_tip, n_pad),
    ]

    with KernelHandle(
        eb.W, eb.H, L, eb.step_um, eb.clearance_um, eb.width_um,
        eb.via_od_um, via_clr_um, static_with_mid,
        via_drill_um=eb.via_drill_um, hole_to_hole_um=eb.hole_to_hole_um,
    ) as kh_leg:
        for order in ((0, 1), (1, 0)):
            a_i, b_i = order
            a_nm, a_nid, a_st, a_tg, a_esc, a_tip, a_pad = leg_defs[a_i]
            b_nm, b_nid, b_st, b_tg, b_esc, b_tip, b_pad = leg_defs[b_i]

            a_res = kh_leg.route_branch(
                a_nid, np.array([a_st], dtype=np.int32), a_tg,
                leg_w_idx, leg_w_idx, all_mask, 2.0, list(lcosts), 1.15, via_cost, np.empty(0, dtype=np.int32),
            )
            if a_res is None or len(a_res[0]) < 1:
                continue
            a_nodes, a_ws = a_res
            # Paint ALL of leg A (incl. tip) + its transition vias (`kh_leg.K`) so leg B never violates via_to_cu!
            a_paint_n = a_nodes
            a_paint_w = a_ws
            a_via_nodes = [
                int(a_nodes[k]) % N
                for k in range(len(a_nodes) - 1)
                if (int(a_nodes[k]) // N) != (int(a_nodes[k + 1]) // N)
            ]
            if a_via_nodes:
                a_paint_n = np.concatenate([a_paint_n, np.array(a_via_nodes, dtype=np.int32)])
                a_paint_w = np.concatenate([a_paint_w, np.full(len(a_via_nodes), kh_leg.K, dtype=np.int32)])
            kh_leg.paint(a_paint_n, a_paint_w, +1)

            attract = np.ones(L * N, dtype=np.float32)
            r_cells = max(2, int(round(0.85 / step_mm)))
            for u in a_nodes:
                uli = int(u) // N
                rem = int(u) % N
                uy, ux = rem // eb.W, rem % eb.W
                y0, y1 = max(0, uy - r_cells), min(eb.H, uy + r_cells + 1)
                x0, x1 = max(0, ux - r_cells), min(eb.W, ux + r_cells + 1)
                attract[uli * N + y0 * eb.W : uli * N + y1 * eb.W].reshape(y1 - y0, eb.W)[:, x0:x1] = 0.65

            b_res = kh_leg.route_branch(
                b_nid, np.array([b_st], dtype=np.int32), b_tg,
                leg_w_idx, leg_w_idx, all_mask, 1e5, list(lcosts), 1.15, via_cost, np.empty(0, dtype=np.int32),
                phys_cost=attract,
            )
            kh_leg.paint(a_paint_n, a_paint_w, -1)
            if b_res is None or len(b_res[0]) < 1:
                continue
            b_nodes, _b_ws = b_res

            tr_a, vi_a = _nodes_to_copper(a_nm, a_nodes, a_esc, a_tip, a_pad)
            tr_b, vi_b = _nodes_to_copper(b_nm, b_nodes, b_esc, b_tip, b_pad)
            out_tr = tr_a + tr_b
            out_vi = vi_a + vi_b
            if _verify_pair_copper_clean(eb, hop, list(mid_tracks) + out_tr, list(mid_vias) + out_vi, exact_checker):
                return out_tr, out_vi
    return None


def _verify_pair_copper_clean(
    eb: ExtractedBoard,
    hop: PairHop,
    tracks: Sequence[TrackSeg],
    vias: Sequence[ViaPt],
    checker: Optional[ExactViaChecker],
) -> bool:
    """Strict DRC gate across BOTH foreign obstacles (via ExactViaChecker) AND intra-pair clearances."""
    pa, na = eb.pads[hop.p_pad_a], eb.pads[hop.n_pad_a]
    pb, nb = eb.pads[hop.p_pad_b], eb.pads[hop.n_pad_b]
    clr_mm = eb.clearance_um / 1000.0
    hclr_mm = max(eb.hole_clr_um, eb.clearance_um) / 1000.0
    via_to_cu = max(eb.via_od_um / 2000.0 + clr_mm, eb.via_drill_um / 2000.0 + hclr_mm)
    via_to_via = effective_via_to_via_mm(eb)
    end_pads = {hop.p_net: (pa, pb), hop.n_net: (na, nb)}

    p_segs: Dict[int, List[Tuple[float, sh.LineString]]] = defaultdict(list)
    n_segs: Dict[int, List[Tuple[float, sh.LineString]]] = defaultdict(list)
    for nn, li_c, w_c, u, v in tracks:
        if math.hypot(v[0] - u[0], v[1] - u[1]) < 1e-5:
            continue
        touch_pad = None
        for ep in end_pads.get(nn, ()):
            if math.hypot(u[0] - ep.xy_mm[0], u[1] - ep.xy_mm[1]) < 1e-4 or math.hypot(v[0] - ep.xy_mm[0], v[1] - ep.xy_mm[1]) < 1e-4:
                touch_pad = ep.cu_polys.get(li_c)
                break
        if not _stub_clears(checker, nn, li_c, u, v, w_c, touch_pad):
            return False
        (p_segs if nn == hop.p_net else n_segs)[li_c].append((w_c, sh.LineString([u, v])))

    for li_c, plist in p_segs.items():
        nlist = n_segs.get(li_c, ())
        for wp, ps in plist:
            for wn, ns in nlist:
                if ps.distance(ns) < 0.5 * (wp + wn) + clr_mm - 0.0005:
                    return False

    for i_v, (vn1, x1, y1) in enumerate(vias):
        pt1 = sh.Point(x1, y1)
        if checker is not None and not checker.ok(vn1, pt1):
            return False
        for _vn2, x2, y2 in vias[i_v + 1 :]:
            if math.hypot(x1 - x2, y1 - y2) < via_to_via + 0.006:
                return False
        pmap = n_segs if vn1 == hop.p_net else p_segs
        for segs_l in pmap.values():
            for w_s, seg in segs_l:
                if pt1.distance(seg) < via_to_cu + 0.5 * w_s + 0.006:
                    return False
    return True


def _check_enclosed_pins(
    eb: ExtractedBoard,
    static_after: np.ndarray,
    hop: PairHop,
    tr_h: Sequence[TrackSeg],
    vi_h: Sequence[ViaPt],
) -> bool:
    """Topological enclosed-pin guard: confirm neighboring foreign pads can reach a legal via or escape locally."""
    if not tr_h and not vi_h:
        return True
    pts = [u for _, _, _, u, _ in tr_h] + [v for _, _, _, _, v in tr_h] + [(x, y) for _, x, y in vi_h]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    bx0, bx1 = min(xs) - 1.8, max(xs) + 1.8
    by0, by1 = min(ys) - 1.8, max(ys) + 1.8
    N = eb.W * eb.H
    L = len(eb.route_layers)
    K = len(eb.width_um)
    s_via = static_after[K, 0] if (L >= 2 and static_after.shape[0] > K) else None
    esc_r = max(14, int(round(1.8 / (eb.step_um / 1000.0))))

    for pk, (node, _) in eb.pin_nodes.items():
        pad = eb.pads.get(pk)
        if pad is None or pad.net_id <= 0 or pad.net in (hop.p_net, hop.n_net) or is_ground_net(pad.net):
            continue
        px, py = pad.xy_mm
        if not (bx0 <= px <= bx1 and by0 <= py <= by1):
            continue
        li = node // N
        rem = node % N
        iy, ix = rem // eb.W, rem % eb.W
        nid = pad.net_id
        s0 = static_after[0, li]
        if s0[iy, ix] not in (0, nid):
            return False
        if s_via is not None and s_via[iy, ix] in (0, nid):
            continue
        vis = {(ix, iy)}
        q = deque([(ix, iy)])
        escaped = False
        while q and len(vis) < 240:
            cx, cy = q.popleft()
            if abs(cx - ix) >= esc_r or abs(cy - iy) >= esc_r:
                escaped = True
                break
            if s_via is not None and s_via[cy, cx] in (0, nid):
                escaped = True
                break
            for ddx, ddy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx_, ny_ = cx + ddx, cy + ddy
                if 1 <= nx_ < eb.W - 1 and 1 <= ny_ < eb.H - 1 and (nx_, ny_) not in vis:
                    if s0[ny_, nx_] in (0, nid):
                        vis.add((nx_, ny_))
                        q.append((nx_, ny_))
        if not escaped and len(vis) < 240:
            return False
    return True


def route_diff_pair_poses(
    eb: ExtractedBoard,
    hops: Sequence[PairHop],
    *,
    lcosts: Sequence[float],
    via_cost: float,
    phys_guide: Optional[Any] = None,
    slime_plan: Optional[Any] = None,
    fascicles: Sequence[Fascicle] = (),
    fixed_copper_tracks: Sequence[TrackSeg] = (),
    fixed_copper_vias: Sequence[ViaPt] = (),
    fixed_copper_arcs: Sequence[Tuple[str, int, sh.Geometry]] = (),
    fixed_copper_via_specs: Sequence[Tuple[str, float, float, float, float, Optional[Set[int]]]] = (),
) -> Tuple[List[TrackSeg], List[ViaPt], Set[str], Set[str], List[PairHop], List[Dict[str, Any]]]:
    """Route verified 2-pin AND multi-pad diff-pair trunks using coupled-pose C A* + hybrid fallback."""
    if not hops:
        return [], [], set(), set(), [], []

    L = len(eb.route_layers)
    all_layers_mask = (1 << L) - 1
    work_static = eb.static.copy()
    if fixed_copper_tracks or fixed_copper_vias or fixed_copper_arcs or fixed_copper_via_specs:
        stamp_copper_into_static(
            eb, work_static, fixed_copper_tracks, fixed_copper_vias,
            extra_cu_geoms=fixed_copper_arcs, extra_via_specs=fixed_copper_via_specs, cushion_mm=0.004,
        )

    ref_counts: Dict[str, int] = defaultdict(int)

    def _hop_sort_key(h: PairHop) -> Tuple[int, float, str, float]:
        pa, pb = eb.pads[h.p_pad_a], eb.pads[h.p_pad_b]
        prio = 0 if h.priority == "high_speed" else 1
        # Route shortest/innermost lanes FIRST so successive outer lanes nest concentrically around them
        # instead of an outer lane cutting across inner pins on the same package edge!
        return (prio, round(math.hypot(pb.xy_mm[0] - pa.xy_mm[0], pb.xy_mm[1] - pa.xy_mm[1]), 2), pa.ref, round(pa.xy_mm[0] + pa.xy_mm[1], 2))

    # Map each hop to its fascicle lane slot (if part of an M >= 2 fascicle) for ordered vascular routing
    hop_to_slot: Dict[str, Tuple[Fascicle, int]] = {}
    for fasc in fascicles:
        if len(fasc.hops) >= 2:
            for li_f, fh in enumerate(fasc.hops):
                hop_to_slot[fh.hop_id] = (fasc, li_f)

    ordered_hops = sorted(hops, key=_hop_sort_key)

    checker = ExactViaChecker.from_copper(
        eb,
        list(fixed_copper_tracks),
        list(fixed_copper_vias),
        extra_cu_geoms=fixed_copper_arcs,
        extra_via_specs=fixed_copper_via_specs,
    )

    out_tracks: List[TrackSeg] = []
    out_vias: List[ViaPt] = []
    complete_nets: Set[str] = set()
    partial_nets: Set[str] = set()
    coupled_hops: List[PairHop] = []
    logs: List[Dict[str, Any]] = []

    import time

    via_clr_um = effective_via_clearance_um(eb)
    step_mm = eb.step_um / 1000.0
    pad_r1 = max(35, min(65, int(round(5.5 / step_mm))))
    pad_r2 = max(45, min(80, int(round(8.0 / step_mm))))
    t_pair_start = time.perf_counter()
    pair_time_budget_s = 18.0
    # Precompute multi-pin footprint centroids once so perimeter launches always exit outward from package bodies
    _fp_xy_acc: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    for pd_c in eb.pads.values():
        _fp_xy_acc[pd_c.ref].append(pd_c.xy_mm)
    fp_centroids: Dict[str, Tuple[float, float]] = {
        ref_c: (sum(x for x, _ in pts_c) / len(pts_c), sum(y for _, y in pts_c) / len(pts_c))
        for ref_c, pts_c in _fp_xy_acc.items()
        if len(pts_c) >= 6
    }

    # Allocate ONE KernelHandle for all hops; stamp_copper_into_static mutates `work_static` in-place
    with KernelHandle(
        eb.W, eb.H, L, eb.step_um, eb.clearance_um, eb.width_um,
        eb.via_od_um, via_clr_um, work_static,
        via_drill_um=eb.via_drill_um, hole_to_hole_um=eb.hole_to_hole_um,
    ) as kh:
        for hop in ordered_hops:
            if (time.perf_counter() - t_pair_start) > pair_time_budget_s:
                logs.append({"pair": [hop.p_net, hop.n_net], "status": "demoted", "reason": "pair_time_budget"})
                continue
            p_nid = eb.net_ids.get(hop.p_net, -1)
            n_nid = eb.net_ids.get(hop.n_net, -1)
            if p_nid <= 0 or n_nid <= 0:
                logs.append({"pair": [hop.p_net, hop.n_net], "status": "demoted", "reason": "missing_net_id"})
                continue
            # Keep Slice 1 cleanly on 2-pin trunks (multi-pad Steiner tap stitching belongs in route_inmem)
            p_pins = [pk for pk in eb.net_pads.get(hop.p_net, ()) if pk in eb.pin_nodes]
            n_pins = [nk for nk in eb.net_pads.get(hop.n_net, ()) if nk in eb.pin_nodes]
            if len(p_pins) != 2 or len(n_pins) != 2:
                logs.append({"pair": [hop.p_net, hop.n_net], "status": "demoted", "reason": "multi_pad_tap"})
                continue

            pa, na = eb.pads[hop.p_pad_a], eb.pads[hop.n_pad_a]
            pb, nb = eb.pads[hop.p_pad_b], eb.pads[hop.n_pad_b]
            mid_a = (0.5 * (pa.xy_mm[0] + na.xy_mm[0]), 0.5 * (pa.xy_mm[1] + na.xy_mm[1]))
            mid_b = (0.5 * (pb.xy_mm[0] + nb.xy_mm[0]), 0.5 * (pb.xy_mm[1] + nb.xy_mm[1]))

            # Round UP to smallest width class >= hop.width_mm so C pose clearance never under-reserves!
            w_um_tgt = int(round(hop.width_mm * 1000.0))
            w_idx = next((i for i, w in enumerate(eb.width_um) if w >= w_um_tgt), len(eb.width_um) - 1)
            half_off_um = int(round(hop.offset_mm * 1000.0))
            via_half_sep_mm = _compute_via_half_sep_mm(eb, hop)
            via_half_sep_um = int(round(via_half_sep_mm * 1000.0))

            lane_idx = ref_counts[pa.ref]
            ref_counts[pa.ref] += 1
            stagger_step = max(via_half_sep_mm * 1.15, 0.55)
            sb_base = max(hop.setback_mm, 0.50) + (lane_idx % 3) * stagger_step

            # Query SlimePlan windowed corridor bias + disjoint fascicle layer mask (zero duplicate capsule raster!)
            guide_arr = None
            win_bbox: Optional[Tuple[int, int, int, int]] = None
            guide_is_win = False
            rung1_lmask = all_layers_mask
            own_pad_xys = (pa.xy_mm, na.xy_mm, pb.xy_mm, nb.xy_mm)
            slot_info = hop_to_slot.get(hop.hop_id)

            if slime_plan is not None:
                pkey = (
                    slot_info[0].fascicle_id
                    if (slot_info is not None and slot_info[0].fascicle_id in slime_plan.corridors)
                    else (hop.pair_id if hop.pair_id in slime_plan.corridors else hop.p_net)
                )
                corr = slime_plan.corridors.get(pkey)
                if corr is not None:
                    # Union corridor bbox with endpoint pads + generous margin so launch poses stay inside
                    pxs = [int(round((p[0] - eb.x0_mm) / step_mm)) for p in own_pad_xys]
                    pys = [int(round((p[1] - eb.y0_mm) / step_mm)) for p in own_pad_xys]
                    wbx0 = max(1, min(corr.tight_bbox_cells[0], min(pxs) - pad_r1))
                    wby0 = max(1, min(corr.tight_bbox_cells[1], min(pys) - pad_r1))
                    wbx1 = min(eb.W - 2, max(corr.tight_bbox_cells[2], max(pxs) + pad_r1))
                    wby1 = min(eb.H - 2, max(corr.tight_bbox_cells[3], max(pys) + pad_r1))
                    if (wbx1 - wbx0 + 1) * (wby1 - wby0 + 1) * L * 16 <= 22_000_000:
                        win_bbox = (wbx0, wby0, wbx1, wby1)
                        slot_off = 0.0
                        norm_xy = (0.0, 1.0)
                        if slot_info is not None:
                            fasc_o, lane_f = slot_info
                            slot_off = (float(lane_f) - 0.5 * float(len(fasc_o.hops) - 1)) * fasc_o.lane_pitch_mm
                            norm_xy = fasc_o.normal_xy
                            f_spine = slime_plan.fascicles.get(fasc_o.fascicle_id)
                            if f_spine is not None and f_spine.preferred_layer_mask:
                                rung1_lmask = f_spine.preferred_layer_mask & all_layers_mask
                        guide_arr = slime_plan.windowed_cost_bias(
                            eb, pkey, win_bbox,
                            own_gain=0.40, foreign_gain=0.65, lo=0.62, hi=2.8,
                            slot_offset_mm=slot_off, normal_xy=norm_xy,
                            own_pad_xys=own_pad_xys, capsule_weight=0.35,
                        )
                        guide_is_win = True
            elif phys_guide is not None:
                if (
                    slot_info is not None
                    and hasattr(phys_guide, "build_fascicle_slot_bias")
                    and slot_info[0].fascicle_id in phys_guide.net_flow
                ):
                    fasc_o, lane_f = slot_info
                    guide_arr = phys_guide.build_fascicle_slot_bias(
                        eb, fasc_o.fascicle_id, lane_f, len(fasc_o.hops), fasc_o.lane_pitch_mm, fasc_o.normal_xy,
                    )
                else:
                    pkey = hop.pair_id if hop.pair_id in phys_guide.net_flow else (
                        hop.p_net if hop.p_net in phys_guide.net_flow else None
                    )
                    if pkey is not None:
                        guide_arr = phys_guide.build_net_cost_bias(eb, pkey)

            committed = False
            fail_reason = "no_pose_path"

            # Rung 1: Direct coupled-pose inside fascicle's disjoint preferred layer mask & windowed corridor
            starts_r1 = _build_launch_poses(eb, pa, na, mid_b, (sb_base, max(0.45, hop.setback_mm), sb_base + 0.60), is_target=False, fp_centroids=fp_centroids)
            targets_r1 = _build_launch_poses(eb, pb, nb, mid_a, (sb_base, max(0.45, hop.setback_mm), sb_base + 0.60), is_target=True, fp_centroids=fp_centroids)
            poses_r1 = kh.route_pair_pose(
                p_nid, n_nid, w_idx, half_off_um, via_half_sep_um,
                starts_r1, targets_r1, rung1_lmask or all_layers_mask, 1.0, list(lcosts), via_cost,
                twist_cost=10.0, turn_cost=2.2, guide_cost=guide_arr,
                bbox=win_bbox, guide_is_windowed=guide_is_win,
                max_expansions=220000, pad_cells=pad_r1, goal_tol_cells=1,
            )
            # If clipped corridor or disjoint layer mask couldn't reach direct stubs, retry unclipped with all layers
            if poses_r1 is None:
                full_guide_r1 = (
                    slime_plan.windowed_cost_bias(
                        eb, pkey, (0, 0, eb.W - 1, eb.H - 1),
                        own_gain=0.36, foreign_gain=0.60, lo=0.64, hi=2.6,
                        own_pad_xys=own_pad_xys, capsule_weight=0.35,
                    )
                    if slime_plan is not None
                    else guide_arr
                )
                poses_r1 = kh.route_pair_pose(
                    p_nid, n_nid, w_idx, half_off_um, via_half_sep_um,
                    starts_r1, targets_r1, all_layers_mask, 1.0, list(lcosts), via_cost,
                    twist_cost=10.0, turn_cost=2.2, guide_cost=full_guide_r1,
                    max_expansions=240000, pad_cells=pad_r1, goal_tol_cells=1,
                )
            if poses_r1 is not None:
                dec = poses_to_pair_copper(eb, hop, poses_r1, via_half_sep_mm, exact_checker=checker)
                if dec is not None:
                    tr_mid, vi_mid, (s_li, ps_tip, ns_tip), (e_li, pe_tip, ne_tip) = dec
                    st_a = _connect_direct_pad_stubs(eb, hop, pa, na, s_li, ps_tip, ns_tip, 0, checker)
                    st_b = _connect_direct_pad_stubs(eb, hop, pb, nb, e_li, pe_tip, ne_tip, 1, checker)
                    if st_a is not None and st_b is not None:
                        cand_tr = tr_mid + st_a + st_b
                        cand_vi = vi_mid
                        if _verify_pair_copper_clean(eb, hop, cand_tr, cand_vi, checker):
                            tmp_static = work_static.copy()
                            stamp_copper_into_static(eb, tmp_static, cand_tr, cand_vi, cushion_mm=0.004)
                            if _check_enclosed_pins(eb, tmp_static, hop, cand_tr, cand_vi):
                                np.copyto(work_static, tmp_static)
                                for nn, li_c, w_c, u, v in cand_tr:
                                    checker.add_segment(nn, u, v, w_c, li_c)
                                for vn, vx, vy in cand_vi:
                                    checker.add_via(vn, vx, vy)
                                out_tracks.extend(cand_tr)
                                out_vias.extend(cand_vi)
                                committed = True
                                logs.append({"pair": [hop.p_net, hop.n_net], "status": "coupled_direct", "segs": len(cand_tr), "vias": len(cand_vi)})
                            else:
                                fail_reason = "enclosed_pin"
                        else:
                            fail_reason = "direct_drc_guard"
                    else:
                        fail_reason = "direct_stub_fail"
                else:
                    fail_reason = "pose_drc_guard"

            # Rung 2: KRT-style Hybrid Coupled-Middle + `attract_path` independent breakout legs (unclipped perimeter!)
            # Try endpoint-own-layer launches FIRST (prevents teleporting onto opposite face at 0.5 mm connectors),
            # falling back to all-layer BGA via-drop launches only when own-layer search finds no coupled path.
            if not committed and (time.perf_counter() - t_pair_start) <= pair_time_budget_s:
                sb_h = 1.05 + (lane_idx % 3) * 0.55
                inward_sbs = (sb_h, sb_h + 0.70, 0.90, 2.50)
                guide_arr_r2 = (
                    slime_plan.windowed_cost_bias(
                        eb, pkey, (0, 0, eb.W - 1, eb.H - 1),
                        own_gain=0.36, foreign_gain=0.60, lo=0.64, hi=2.5,
                        own_pad_xys=own_pad_xys, capsule_weight=0.30,
                    )
                    if slime_plan is not None
                    else guide_arr
                )
                poses_h = None
                for allow_all_h in (False, True):
                    starts_h = _build_launch_poses(eb, pa, na, mid_b, inward_sbs, is_target=False, allow_all_layers=allow_all_h, fp_centroids=fp_centroids)
                    targets_h = _build_launch_poses(eb, pb, nb, mid_a, inward_sbs, is_target=True, allow_all_layers=allow_all_h, fp_centroids=fp_centroids)
                    poses_h = kh.route_pair_pose(
                        p_nid, n_nid, w_idx, half_off_um, via_half_sep_um,
                        starts_h, targets_h, all_layers_mask, 1.0, list(lcosts), via_cost,
                        twist_cost=10.0, turn_cost=2.2, guide_cost=guide_arr_r2,
                        max_expansions=260000, pad_cells=pad_r2, goal_tol_cells=2,
                    )
                    if poses_h is not None:
                        break
                if poses_h is not None:
                    dec_h = poses_to_pair_copper(eb, hop, poses_h, via_half_sep_mm, exact_checker=checker)
                    if dec_h is not None:
                        tr_mid, vi_mid, (s_li, ps_tip, ns_tip), (e_li, pe_tip, ne_tip) = dec_h
                        mid_len_p = sum(
                            math.hypot(v[0] - u[0], v[1] - u[1])
                            for nn, _, _, u, v in tr_mid if nn == hop.p_net
                        )
                        span_ab = math.hypot(mid_b[0] - mid_a[0], mid_b[1] - mid_a[1])
                        if mid_len_p >= max(2.0, 0.45 * span_ab):
                            static_mid = work_static.copy()
                            # Stamp untrimmed tr_mid via-only so breakout vias respect via_to_cu against full trunk,
                            # while stamping tip-trimmed tr_mid_stamp on track class 0 so breakout tracks land cleanly!
                            tr_mid_stamp = _trim_mid_for_hybrid_stamp(tr_mid, ps_tip, ns_tip, trim_mm=0.65)
                            tr_mid_stamp = _trim_mid_for_hybrid_stamp(tr_mid_stamp, pe_tip, ne_tip, trim_mm=0.65)
                            stamp_copper_into_static(eb, static_mid, tr_mid, vi_mid, cushion_mm=0.008, widths_to_stamp=())
                            stamp_copper_into_static(eb, static_mid, tr_mid_stamp, vi_mid, cushion_mm=0.004, widths_to_stamp=(0,))
                            tr_a: Optional[List[TrackSeg]] = _connect_direct_pad_stubs(eb, hop, pa, na, s_li, ps_tip, ns_tip, 0, checker)
                            vi_a: List[ViaPt] = []
                            if tr_a is None:
                                ha = _route_hybrid_breakout_pair(
                                    eb, static_mid, hop, pa, na, s_li, ps_tip, ns_tip,
                                    w_idx, lcosts, via_cost, checker, tr_mid, vi_mid,
                                )
                                if ha is not None:
                                    tr_a, vi_a = ha
                            if tr_a is not None:
                                stamp_copper_into_static(eb, static_mid, tr_a, vi_a, cushion_mm=0.004)
                                tr_b: Optional[List[TrackSeg]] = _connect_direct_pad_stubs(eb, hop, pb, nb, e_li, pe_tip, ne_tip, 1, checker)
                                vi_b: List[ViaPt] = []
                                if tr_b is None:
                                    hb = _route_hybrid_breakout_pair(
                                        eb, static_mid, hop, pb, nb, e_li, pe_tip, ne_tip,
                                        w_idx, lcosts, via_cost, checker, tr_mid + tr_a, vi_mid + vi_a,
                                    )
                                    if hb is not None:
                                        tr_b, vi_b = hb
                            else:
                                tr_b = None
                                vi_b = []
                            if tr_a is not None and tr_b is not None:
                                cand_tr = tr_mid + tr_a + tr_b
                                cand_vi = vi_mid + vi_a + vi_b
                                if len(cand_vi) <= 2 and _verify_pair_copper_clean(eb, hop, cand_tr, cand_vi, checker):
                                    tmp_static = work_static.copy()
                                    stamp_copper_into_static(eb, tmp_static, cand_tr, cand_vi, cushion_mm=0.004)
                                    if _check_enclosed_pins(eb, tmp_static, hop, cand_tr, cand_vi):
                                        np.copyto(work_static, tmp_static)
                                        for nn, li_c, w_c, u, v in cand_tr:
                                            checker.add_segment(nn, u, v, w_c, li_c)
                                        for vn, vx, vy in cand_vi:
                                            checker.add_via(vn, vx, vy)
                                        out_tracks.extend(cand_tr)
                                        out_vias.extend(cand_vi)
                                        committed = True
                                        logs.append({"pair": [hop.p_net, hop.n_net], "status": "coupled_hybrid", "segs": len(cand_tr), "vias": len(cand_vi)})
                                    else:
                                        fail_reason = "hybrid_enclosed_pin"
                                else:
                                    fail_reason = "hybrid_drc_guard"
                            else:
                                fail_reason = "hybrid_leg_blocked"
                        else:
                            fail_reason = "hybrid_coupled_floor"

            if committed:
                p_pins = [pk for pk in eb.net_pads.get(hop.p_net, ()) if pk in eb.pin_nodes]
                n_pins = [nk for nk in eb.net_pads.get(hop.n_net, ()) if nk in eb.pin_nodes]
                if len(p_pins) == 2 and len(n_pins) == 2:
                    complete_nets.add(hop.p_net)
                    complete_nets.add(hop.n_net)
                else:
                    partial_nets.add(hop.p_net)
                    partial_nets.add(hop.n_net)
                coupled_hops.append(hop)
            else:
                logs.append({"pair": [hop.p_net, hop.n_net], "status": "demoted", "reason": fail_reason})

    return out_tracks, out_vias, complete_nets, partial_nets, coupled_hops, logs


def tune_diff_pair_skew(
    eb: ExtractedBoard,
    hops: Sequence[PairHop],
    tracks: List[TrackSeg],
    vias: List[ViaPt],
    *,
    arcs: Sequence[Any] = (),
    exact_checker: Optional[ExactViaChecker] = None,
    delay_efficiency: float = 0.85,
    max_bumps_per_hop: int = 6,
) -> Tuple[List[TrackSeg], Dict[str, Any]]:
    """Post-cleanup coupling-derated, skew-local 45°-trapezoidal phase tuning (arc-length aware!)."""
    if not hops:
        return tracks, {"hops_tuned": 0, "bumps_added": 0}

    from slime.route.elastic import arc_length_mm

    cur_tracks = list(tracks)
    clr_mm = eb.clearance_um / 1000.0
    hclr_mm = max(eb.hole_clr_um, eb.clearance_um) / 1000.0
    edge_clr_mm = eb.edge_clr_um / 1000.0
    vrad_mm = eb.via_od_um / 2000.0
    vdrl_mm = eb.via_drill_um / 2000.0
    via_to_cu = max(vrad_mm + clr_mm, vdrl_mm + hclr_mm)
    board_inset = eb.board_poly.buffer(-(edge_clr_mm + 0.02))

    arc_len_by_net: Dict[str, float] = defaultdict(float)
    for an, _ali, _aw, au, am, av in arcs:
        arc_len_by_net[an] += arc_length_mm(au, am, av)

    hops_tuned = 0
    bumps_added = 0

    for hop in hops:
        if hop.priority != "high_speed":
            continue
        hop_bumps = 0
        for _bump_it in range(max_bumps_per_hop):
            len_p = sum(math.hypot(v[0] - u[0], v[1] - u[1]) for nn, _li, _w, u, v in cur_tracks if nn == hop.p_net) + arc_len_by_net.get(hop.p_net, 0.0)
            len_n = sum(math.hypot(v[0] - u[0], v[1] - u[1]) for nn, _li, _w, u, v in cur_tracks if nn == hop.n_net) + arc_len_by_net.get(hop.n_net, 0.0)
            diff = abs(len_p - len_n)
            if diff <= hop.skew_max_mm * 0.5:
                break
            short_net = hop.p_net if len_p < len_n else hop.n_net
            partner_net = hop.n_net if short_net == hop.p_net else hop.p_net
            need_geom = min(diff / max(0.5, min(1.0, delay_efficiency)), diff * 1.25)

            min_seg_len = max(6.0 * hop.width_mm, 1.4)
            cands = [
                (math.hypot(v[0] - u[0], v[1] - u[1]), idx, li, w_c, u, v)
                for idx, (nn, li, w_c, u, v) in enumerate(cur_tracks)
                if nn == short_net and math.hypot(v[0] - u[0], v[1] - u[1]) >= min_seg_len
            ]
            if not cands:
                break
            cands.sort(reverse=True)

            placed_bump = False
            for L, idx, li, w_c, u, v in cands:
                dx, dy = (v[0] - u[0]) / L, (v[1] - u[1]) / L
                nx, ny = -dy, dx
                mid = (0.5 * (u[0] + v[0]), 0.5 * (u[1] + v[1]))
                p_same = [sh.LineString([pu, pv]) for pn, pli, _, pu, pv in cur_tracks if pn == partner_net and pli == li]
                sign_order = (1.0, -1.0)
                if p_same:
                    p_union = sh.union_all(p_same)
                    d_plus = sh.Point(mid[0] + 0.3 * nx, mid[1] + 0.3 * ny).distance(p_union)
                    d_minus = sh.Point(mid[0] - 0.3 * nx, mid[1] - 0.3 * ny).distance(p_union)
                    sign_order = (1.0, -1.0) if d_plus >= d_minus else (-1.0, 1.0)

                max_amp = min(max(2.5 * hop.gap_mm, 0.85), (L - max(3.5 * w_c, 0.45)) * 0.42)
                target_amp = min(max_amp, need_geom / (2.0 * (_SQRT2 - 1.0)))
                min_amp = max(w_c + clr_mm, 0.16)
                if target_amp < min_amp:
                    continue

                other_tr = [
                    (on, ow, sh.LineString([ou, ov]))
                    for oi, (on, oli, ow, ou, ov) in enumerate(cur_tracks)
                    if oi != idx and oli == li
                ]
                for sgn in sign_order:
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

                        if not board_inset.covers(bump_geom):
                            continue
                        if any(bump_geom.distance(hg) < hclr_mm + 0.5 * w_c + 0.01 for hg in eb.holes):
                            continue
                        if any(bump_geom.distance(kg) < 0.5 * w_c + 0.015 for kg in eb.keep_tracks.get(li, ())):
                            continue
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
                                if og.distance(sh.LineString([p2, p3])) < w_c + clr_mm + 0.01:
                                    ok_b = False
                                    break
                            elif bump_geom.distance(og) < 0.5 * (w_c + ow) + clr_mm + 0.01:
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

                        cur_tracks[idx : idx + 1] = [(short_net, li, w_c, poly_pts[k], poly_pts[k + 1]) for k in range(5)]
                        bumps_added += 1
                        hop_bumps += 1
                        placed_bump = True
                        break
                    if placed_bump:
                        break
                if placed_bump:
                    break
            if not placed_bump:
                break
        if hop_bumps > 0:
            hops_tuned += 1

    return cur_tracks, {"hops_tuned": hops_tuned, "bumps_added": bumps_added}
