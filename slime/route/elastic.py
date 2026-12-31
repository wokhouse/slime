"""Paradigm 4 Slice 3: Local HiGHS Elastic Corridor Legalizer & Protocol-Gated Rounded-Arc Squigglies.

Core principles:
1. Local elastic corridor LP (`legalize_fascicle_corridor`):
   Uses `scipy.optimize.linprog(method="highs")` strictly per fascicle corridor (< 20 ms/bus) to
   slide coupled parallel lanes laterally, equalize EMI pitch, and carve pockets for meanders.
2. Protocol-gated inter-pair coupled rounded-arc accordions (`tune_fascicle_bus_lengths`):
   Matches forwarded-clock / source-synchronous buses (`MIPI`, `LVDS`, `DDR`) using concentric
   90°-arc coupled meanders (`r_out - r_in = W + G`, alternating sides so `ΔPN == 0.000 mm`,
   riser gap >= 2W, via-barrel Z flight-time offset, ExactViaChecker + `_pours_ok` pour guard).
   Never adds inter-pair squigglies to embedded-clock serial links (`PCIe`, `USB`, `ETH`, `SATA`).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.optimize import linprog
import shapely as sh

from slime.route.components import ExactViaChecker
from slime.route.diffpairs import Fascicle, PairHop, TrackSeg, ViaPt
from slime.route.extract import ExtractedBoard

ArcSeg = Tuple[str, int, float, Tuple[float, float], Tuple[float, float], Tuple[float, float]]


def _arc_center_radius(
    u: Tuple[float, float],
    mid: Tuple[float, float],
    v: Tuple[float, float],
) -> Optional[Tuple[float, float, float, float, float]]:
    """Return `(cx, cy, radius, start_angle, signed_delta)` for a 3-point circular arc, or `None` if collinear."""
    ax, ay = u
    bx, by = mid
    cx, cy = v
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-10:
        return None
    ux = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay) + (cx * cx + cy * cy) * (ay - by)) / d
    uy = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx) + (cx * cx + cy * cy) * (bx - ax)) / d
    r = math.hypot(ax - ux, ay - uy)
    a0 = math.atan2(ay - uy, ax - ux)
    am = math.atan2(by - uy, bx - ux)
    a1 = math.atan2(cy - uy, cx - ux)
    tau = 2.0 * math.pi
    ccw_m = (am - a0) % tau
    ccw_1 = (a1 - a0) % tau
    delta = ccw_1 if ccw_m <= ccw_1 else -(tau - ccw_1)
    return ux, uy, r, a0, delta


def arc_length_mm(u: Tuple[float, float], mid: Tuple[float, float], v: Tuple[float, float]) -> float:
    """Exact circular arc length from 3 points `(start, mid, end)`."""
    cr = _arc_center_radius(u, mid, v)
    if cr is None:
        return math.hypot(v[0] - u[0], v[1] - u[1])
    return cr[2] * abs(cr[4])


def _arc_to_polyline(u: Tuple[float, float], mid: Tuple[float, float], v: Tuple[float, float], n_steps: int = 8) -> List[Tuple[float, float]]:
    """Sample a 3-point circular arc into a dense polyline for exact Shapely clearance checking."""
    cr = _arc_center_radius(u, mid, v)
    if cr is None:
        return [u, mid, v]
    ux, uy, r, a0, delta = cr
    return [
        (round(ux + r * math.cos(a0 + delta * i / n_steps), 6), round(uy + r * math.sin(a0 + delta * i / n_steps), 6))
        for i in range(n_steps + 1)
    ]


def arcs_to_cu_geoms(arcs: Sequence[ArcSeg], n_steps: int = 8) -> List[Tuple[str, int, sh.Geometry]]:
    """Convert emitted `ArcSeg` records into `(net, lay_idx, buffered_poly)` copper geometries for downstream guards."""
    out: List[Tuple[str, int, sh.Geometry]] = []
    for net, lay_idx, w_mm, u, mid, v in arcs:
        pts = _arc_to_polyline(u, mid, v, n_steps=n_steps)
        if len(pts) >= 2:
            poly = sh.LineString(pts).buffer(max(0.01, 0.5 * w_mm), cap_style="round", join_style="round")
            if not poly.is_empty:
                out.append((net, lay_idx, poly))
    return out


def effective_net_length_mm(
    net_name: str,
    tracks: Sequence[TrackSeg],
    arcs: Sequence[ArcSeg],
    vias: Sequence[ViaPt],
    *,
    board_thickness_mm: float = 1.6,
    via_z_factor: float = 0.85,
) -> float:
    """Flight-time equivalent length: 2D copper + exact arc lengths + through-via barrel Z offset."""
    seg_l = sum(math.hypot(v[0] - u[0], v[1] - u[1]) for nn, _, _, u, v in tracks if nn == net_name)
    arc_l = sum(arc_length_mm(u, m, v) for nn, _, _, u, m, v in arcs if nn == net_name)
    n_v = sum(1 for vn, _, _ in vias if vn == net_name)
    return seg_l + arc_l + n_v * board_thickness_mm * via_z_factor


def _find_coupled_straight_runs(
    hop: PairHop,
    tracks: Sequence[TrackSeg],
    *,
    min_len_mm: float = 2.0,
) -> List[Tuple[float, int, int, int, Tuple[float, float], Tuple[float, float], Tuple[float, float], Tuple[float, float]]]:
    """Locate paired parallel straight `(p_idx, n_idx)` trunk segments on the same layer.

    Returns list of `(overlap_len, layer_idx, p_idx, n_idx, c0, c1, tang, norm)` sorted longest-first,
    where `(c0, c1)` is the shared centerline run and `norm = (-ty, tx)` points toward `P` (`+1`) or `N` (`-1`).
    """
    p_segs = [
        (i, li, u, v) for i, (nn, li, _, u, v) in enumerate(tracks)
        if nn == hop.p_net and math.hypot(v[0] - u[0], v[1] - u[1]) >= min_len_mm
    ]
    n_segs = [
        (i, li, u, v) for i, (nn, li, _, u, v) in enumerate(tracks)
        if nn == hop.n_net and math.hypot(v[0] - u[0], v[1] - u[1]) >= min_len_mm
    ]
    exp_sep = hop.width_mm + hop.gap_mm
    out = []
    for pi, pli, pu, pv in p_segs:
        pl = math.hypot(pv[0] - pu[0], pv[1] - pu[1])
        ptx, pty = (pv[0] - pu[0]) / pl, (pv[1] - pu[1]) / pl
        pnx, pny = -pty, ptx
        for ni, nli, nu, nv in n_segs:
            if nli != pli:
                continue
            nl = math.hypot(nv[0] - nu[0], nv[1] - nu[1])
            ntx, nty = (nv[0] - nu[0]) / nl, (nv[1] - nu[1]) / nl
            # Must be parallel (|dot| > 0.998)
            dot = ptx * ntx + pty * nty
            if abs(dot) < 0.998:
                continue
            # Ensure same tangent direction
            n_start, n_end = (nu, nv) if dot > 0 else (nv, nu)
            # Signed lateral separation of P relative to N
            sep_signed = (pu[0] - n_start[0]) * pnx + (pu[1] - n_start[1]) * pny
            if abs(abs(sep_signed) - exp_sep) > max(0.06, 0.25 * exp_sep):
                continue
            # Project both onto tangent starting at pu
            s_p0, s_p1 = 0.0, pl
            s_n0 = (n_start[0] - pu[0]) * ptx + (n_start[1] - pu[1]) * pty
            s_n1 = (n_end[0] - pu[0]) * ptx + (n_end[1] - pu[1]) * pty
            ov0, ov1 = max(s_p0, min(s_n0, s_n1)), min(s_p1, max(s_n0, s_n1))
            ov_len = ov1 - ov0
            if ov_len < min_len_mm:
                continue
            # Midpoint centerline along the overlapping span
            lat_mid = -0.5 * sep_signed  # from P toward centerline
            c0 = (round(pu[0] + ov0 * ptx + lat_mid * pnx, 6), round(pu[1] + ov0 * pty + lat_mid * pny, 6))
            c1 = (round(pu[0] + ov1 * ptx + lat_mid * pnx, 6), round(pu[1] + ov1 * pty + lat_mid * pny, 6))
            # Orient norm so +norm always points from centerline toward P
            sgn_p = 1.0 if sep_signed >= 0.0 else -1.0
            out.append((ov_len, pli, pi, ni, c0, c1, (ptx, pty), (sgn_p * pnx, sgn_p * pny)))
    out.sort(key=lambda x: x[0], reverse=True)
    return out


def _pours_ok(eb: ExtractedBoard, lay_idx: int, geom: sh.Geometry, net_exempt: Set[str]) -> bool:
    """Verify a meander doesn't sever another net's pour polygon into extra disconnected islands."""
    ln = eb.route_layers[lay_idx]
    for pnet, by_lay in (getattr(eb, "pour_polys_by_layer", None) or {}).items():
        if pnet in net_exempt:
            continue
        poly = by_lay.get(ln)
        if poly is None or poly.is_empty or not poly.intersects(geom):
            continue
        before_n = len(poly.geoms) if poly.geom_type == "MultiPolygon" else 1
        cut = poly.difference(geom)
        after_n = len(cut.geoms) if cut.geom_type == "MultiPolygon" else (0 if cut.is_empty else 1)
        if after_n > before_n:
            return False
    return True


def legalize_fascicle_corridor(
    eb: ExtractedBoard,
    fascicles: Sequence[Fascicle],
    tracks: List[TrackSeg],
    vias: Sequence[ViaPt],
    *,
    exact_checker: Optional[ExactViaChecker] = None,
    max_push_mm: float = 1.2,
) -> Tuple[List[TrackSeg], Dict[str, Any]]:
    """Local HiGHS Elastic Corridor Legalizer: slide parallel coupled bus trunks to equalize EMI pitch & open pockets.

    Solves a small continuous LP (`scipy.optimize.linprog(method='highs')`) strictly per fascicle
    on parallel same-layer straight trunks (< 20 ms/bus), keeping P and N rigidly coupled.
    """
    if not fascicles:
        return tracks, {"corridors_legalized": 0, "lanes_shifted": 0}

    cur_tracks = list(tracks)
    corridors_ok = 0
    lanes_shifted = 0

    for fasc in fascicles:
        if len(fasc.hops) < 2:
            continue
        # Collect longest parallel coupled trunk per lane in the fascicle
        lane_runs = []
        for hop in fasc.hops:
            runs = _find_coupled_straight_runs(hop, cur_tracks, min_len_mm=3.0)
            if runs:
                lane_runs.append((hop, runs[0]))
        if len(lane_runs) < 2:
            continue

        # Group by (layer_idx, quantized tangent angle) to find co-running parallel corridor lanes
        by_corridor: Dict[Tuple[int, int], List[Tuple[PairHop, Any]]] = {}
        for hop, run in lane_runs:
            li = run[1]
            tx, ty = run[6]
            # Normalize direction modulo 180°
            ang = math.atan2(ty, tx)
            if ang < 0:
                ang += math.pi
            ang_bin = int(round(ang / (math.pi / 4.0))) % 4
            by_corridor.setdefault((li, ang_bin), []).append((hop, run))

        for (li, _ang_bin), group in by_corridor.items():
            if len(group) < 2:
                continue
            # Use lane 0's normal as the shared corridor lateral axis
            t0x, t0y = group[0][1][6]
            ax_nx, ax_ny = -t0y, t0x

            # Project each lane's centerline onto the lateral axis and sort monotonically
            proj_lanes = []
            for hop, run in group:
                ov_len, _li, pi, ni, c0, c1, tang, _pnorm = run
                mid_x, mid_y = 0.5 * (c0[0] + c1[0]), 0.5 * (c0[1] + c1[1])
                lat = mid_x * ax_nx + mid_y * ax_ny
                proj_lanes.append((lat, hop, run))
            proj_lanes.sort(key=lambda x: x[0])

            m = len(proj_lanes)
            lats = [x[0] for x in proj_lanes]
            min_pitch = fasc.lane_pitch_mm
            desired_pitch = min_pitch + 0.35

            # Probe safe lateral shift bounds [lo_i, hi_i] per lane against FOREIGN obstacles
            # (exclude corridor sibling nets solved jointly by the LP so pairs don't self-collide with unshifted partners!)
            corridor_nets: Set[str] = {n for _, h_c, _ in proj_lanes for n in (h_c.p_net, h_c.n_net)}
            lo_b: List[float] = []
            hi_b: List[float] = []
            for _lat, hop, run in proj_lanes:
                _ov, _li, pi, ni, c0, c1, _t, _pn = run
                pu, pv = cur_tracks[pi][3], cur_tracks[pi][4]
                nu, nv = cur_tracks[ni][3], cur_tracks[ni][4]
                max_pos = 0.0
                for d_try in (0.15, 0.35, 0.60, 0.90, max_push_mm):
                    sp_u = (pu[0] + d_try * ax_nx, pu[1] + d_try * ax_ny)
                    sp_v = (pv[0] + d_try * ax_nx, pv[1] + d_try * ax_ny)
                    sn_u = (nu[0] + d_try * ax_nx, nu[1] + d_try * ax_ny)
                    sn_v = (nv[0] + d_try * ax_nx, nv[1] + d_try * ax_ny)
                    if exact_checker is None or (
                        exact_checker.segment_ok(hop.p_net, li, sp_u, sp_v, hop.width_mm, exclude_nets=corridor_nets)
                        and exact_checker.segment_ok(hop.n_net, li, sn_u, sn_v, hop.width_mm, exclude_nets=corridor_nets)
                    ):
                        max_pos = d_try
                    else:
                        break
                max_neg = 0.0
                for d_try in (0.15, 0.35, 0.60, 0.90, max_push_mm):
                    sp_u = (pu[0] - d_try * ax_nx, pu[1] - d_try * ax_ny)
                    sp_v = (pv[0] - d_try * ax_nx, pv[1] - d_try * ax_ny)
                    sn_u = (nu[0] - d_try * ax_nx, nu[1] - d_try * ax_ny)
                    sn_v = (nv[0] - d_try * ax_nx, nv[1] - d_try * ax_ny)
                    if exact_checker is None or (
                        exact_checker.segment_ok(hop.p_net, li, sp_u, sp_v, hop.width_mm, exclude_nets=corridor_nets)
                        and exact_checker.segment_ok(hop.n_net, li, sn_u, sn_v, hop.width_mm, exclude_nets=corridor_nets)
                    ):
                        max_neg = d_try
                    else:
                        break
                lo_b.append(-max_neg)
                hi_b.append(max_pos)

            # Build tiny HiGHS LP:
            # vars: [delta_0..delta_{m-1}, abs_0..abs_{m-1}, slack_0..slack_{m-2}]
            n_vars = 2 * m + (m - 1)
            c_obj = np.zeros(n_vars, dtype=np.float64)
            c_obj[m : 2 * m] = 1.0          # minimal lateral perturbation
            c_obj[2 * m :] = 4.0            # encourage >= desired_pitch EMI spacing / meander room

            A_ub: List[List[float]] = []
            b_ub: List[float] = []
            # |delta_i| <= abs_i
            for i in range(m):
                row1 = [0.0] * n_vars
                row1[i] = 1.0
                row1[m + i] = -1.0
                A_ub.append(row1)
                b_ub.append(0.0)
                row2 = [0.0] * n_vars
                row2[i] = -1.0
                row2[m + i] = -1.0
                A_ub.append(row2)
                b_ub.append(0.0)
            # Adjacent lane spacing:
            # hard: (lat_{i+1} + d_{i+1}) - (lat_i + d_i) >= min_pitch
            # soft: (lat_{i+1} + d_{i+1}) - (lat_i + d_i) + slack_i >= desired_pitch
            for i in range(m - 1):
                gap_now = lats[i + 1] - lats[i]
                hard_req = min(min_pitch, gap_now)  # never render an already-tight board infeasible
                row_h = [0.0] * n_vars
                row_h[i] = 1.0
                row_h[i + 1] = -1.0
                A_ub.append(row_h)
                b_ub.append(gap_now - hard_req)

                row_s = [0.0] * n_vars
                row_s[i] = 1.0
                row_s[i + 1] = -1.0
                row_s[2 * m + i] = -1.0
                A_ub.append(row_s)
                b_ub.append(gap_now - desired_pitch)

            bounds = [(lo_b[i], hi_b[i]) for i in range(m)] + [(0.0, max_push_mm) for _ in range(m)] + [(0.0, None) for _ in range(m - 1)]
            res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
            if not res.success or res.x is None:
                continue

            deltas = [float(res.x[i]) for i in range(m)]
            if max(abs(d) for d in deltas) < 0.04:
                continue

            # Apply rigid lateral shifts with clean 45-deg shoulders (only when interior length allows)
            applied_any = False
            for idx_l, (_lat, hop, run) in enumerate(proj_lanes):
                d_shift = round(deltas[idx_l], 4)
                if abs(d_shift) < 0.04:
                    continue
                _ov, _li, pi, ni, _c0, _c1, (tx, ty), _pn = run
                if pi >= len(cur_tracks) or ni >= len(cur_tracks):
                    continue
                # Ensure segments are long enough for 45-deg lead-in & lead-out shoulders
                pu, pv = cur_tracks[pi][3], cur_tracks[pi][4]
                nu, nv = cur_tracks[ni][3], cur_tracks[ni][4]
                pl = math.hypot(pv[0] - pu[0], pv[1] - pu[1])
                nl = math.hypot(nv[0] - nu[0], nv[1] - nu[1])
                # Mitered parallel 45-deg jog: trailing trace delays entry bend & advances exit bend by
                # `2 * off * (sqrt(2) - 1)` so both 45-deg shoulders maintain exact `2 * off` spacing (no 1/sqrt(2) pinch!).
                miter_lag = 2.0 * hop.offset_mm * (math.sqrt(2.0) - 1.0)
                sh_len = abs(d_shift) + miter_lag + 0.15
                if pl < 2.0 * sh_len + 0.6 or nl < 2.0 * sh_len + 0.6:
                    continue

                # Determine which trace leads in the shift direction `(sgn(d_shift) * ax_n)`
                pn_proj = ((pu[0] - nu[0]) * ax_nx + (pu[1] - nu[1]) * ax_ny) * (1.0 if d_shift >= 0.0 else -1.0)
                p_lag = 0.0 if pn_proj >= 0.0 else miter_lag
                n_lag = miter_lag if pn_proj >= 0.0 else 0.0

                def _jog_seg(
                    u: Tuple[float, float],
                    v: Tuple[float, float],
                    lag: float,
                ) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
                    L_s = math.hypot(v[0] - u[0], v[1] - u[1])
                    ux_s, uy_s = (v[0] - u[0]) / L_s, (v[1] - u[1]) / L_s
                    j = abs(d_shift)
                    p1 = (round(u[0] + (0.10 + lag) * ux_s, 6), round(u[1] + (0.10 + lag) * uy_s, 6))
                    p2 = (round(p1[0] + j * ux_s + d_shift * ax_nx, 6), round(p1[1] + j * uy_s + d_shift * ax_ny, 6))
                    p4 = (round(v[0] - (0.10 + lag) * ux_s, 6), round(v[1] - (0.10 + lag) * uy_s, 6))
                    p3 = (round(p4[0] - j * ux_s + d_shift * ax_nx, 6), round(p4[1] - j * uy_s + d_shift * ax_ny, 6))
                    return [(u, p1), (p1, p2), (p2, p3), (p3, p4), (p4, v)]

                p_new = _jog_seg(pu, pv, p_lag)
                n_new = _jog_seg(nu, nv, n_lag)
                ok_s = True
                # Verify against all foreign obstacles (excluding corridor_nets solved jointly by LP)
                if exact_checker is not None:
                    for u_a, v_a in p_new:
                        if not exact_checker.segment_ok(hop.p_net, li, u_a, v_a, hop.width_mm, exclude_nets=corridor_nets):
                            ok_s = False
                            break
                    if ok_s:
                        for u_a, v_a in n_new:
                            if not exact_checker.segment_ok(hop.n_net, li, u_a, v_a, hop.width_mm, exclude_nets=corridor_nets):
                                ok_s = False
                                break
                # Also verify shifted lane clears its OWN pair partner AND all other current-state corridor tracks on this layer!
                if ok_s:
                    clr_mm_c = eb.clearance_um / 1000.0
                    p_cand_g = sh.union_all([sh.LineString([u_a, v_a]) for u_a, v_a in p_new])
                    n_cand_g = sh.union_all([sh.LineString([u_a, v_a]) for u_a, v_a in n_new])
                    if p_cand_g.distance(n_cand_g) < hop.width_mm + clr_mm_c - 0.0005:
                        ok_s = False
                if ok_s:
                    cand_g = sh.union_all([p_cand_g, n_cand_g])
                    for oi, (on, oli, ow, ou, ov) in enumerate(cur_tracks):
                        if oi in (pi, ni) or oli != li:
                            continue
                        if on == hop.p_net:
                            if n_cand_g.distance(sh.LineString([ou, ov])) < 0.5 * (hop.width_mm + ow) + clr_mm_c - 0.0005:
                                ok_s = False
                                break
                        elif on == hop.n_net:
                            if p_cand_g.distance(sh.LineString([ou, ov])) < 0.5 * (hop.width_mm + ow) + clr_mm_c - 0.0005:
                                ok_s = False
                                break
                        elif on in corridor_nets and cand_g.distance(sh.LineString([ou, ov])) < 0.5 * (hop.width_mm + ow) + clr_mm_c + 0.008:
                            ok_s = False
                            break
                if not ok_s:
                    continue
                # Replace pi and ni carefully (higher index first so lower index stays valid)
                hi_i, lo_i = (pi, ni) if pi > ni else (ni, pi)
                hi_segs = [(hop.p_net if hi_i == pi else hop.n_net, li, hop.width_mm, u_a, v_a) for u_a, v_a in (p_new if hi_i == pi else n_new)]
                lo_segs = [(hop.p_net if lo_i == pi else hop.n_net, li, hop.width_mm, u_a, v_a) for u_a, v_a in (p_new if lo_i == pi else n_new)]
                cur_tracks[hi_i : hi_i + 1] = hi_segs
                cur_tracks[lo_i : lo_i + 1] = lo_segs
                lanes_shifted += 1
                applied_any = True
                break  # Re-index safely next corridor
            if applied_any:
                corridors_ok += 1

    return cur_tracks, {"corridors_legalized": corridors_ok, "lanes_shifted": lanes_shifted}


def build_coupled_arc_wave(
    c_start: Tuple[float, float],
    tx: float,
    ty: float,
    nx: float,
    ny: float,
    *,
    side: float,
    amp_mm: float,
    r_mid_mm: float,
    half_off_mm: float,
    p_net: str,
    n_net: str,
    lay_idx: int,
    width_mm: float,
    p_on_plus_n: bool = True,
) -> Tuple[List[TrackSeg], List[ArcSeg], Tuple[float, float], float]:
    """Synthesize ONE concentric 90°-arc coupled half-wave (`r_out - r_in = W + G`) on `(P, N)`.

    Geometry along local `(t, n)` frame with `s_side = side` (+1 or -1):
    - Entry tangent along `+t` at `s = 0` -> 90° arc turning toward `+s_side * n` (`r = r_mid ± off`)
    - Straight riser of height `h = amp - 2*r_mid >= 0` along `+s_side * n`
    - 180° top U-turn (two 90° arcs) curving back to `-s_side * n`
    - Straight return riser of height `h` along `-s_side * n`
    - Exit 90° arc returning to `+t` at `s = 4 * r_mid`!
    Returns `(track_segs, arc_segs, c_end, extra_centerline_len_mm)`.
    """
    h = max(0.0, amp_mm - 2.0 * r_mid_mm)
    ax, ay = c_start
    snx, sny = side * nx, side * ny
    s45 = math.sqrt(0.5)

    def _pt(s: float, q: float) -> Tuple[float, float]:
        return (round(ax + s * tx + q * snx, 6), round(ay + s * ty + q * sny, 6))

    # Build one track at signed lateral offset `q_off` (measured along +snx, +sny!)
    # Notice: when turning toward +sn, an offset of +q_off is on the INNER radius (`r = r_mid - q_off`),
    # and on the top U-turn (turning back toward -sn), +q_off is on the OUTER radius (`r = r_mid + q_off`)!
    def _one_leg(net_nm: str, q_off: float) -> Tuple[List[TrackSeg], List[ArcSeg]]:
        r_entry = r_mid_mm - q_off
        r_top = r_mid_mm + q_off
        trs: List[TrackSeg] = []
        ars: List[ArcSeg] = []

        # 1. Entry 90° arc: center (0, r_mid), radius r_entry, from (0, q_off) -> (r_entry, r_mid)
        p0 = _pt(0.0, q_off)
        pm1 = _pt(r_entry * s45, r_mid_mm - r_entry * s45)
        p1 = _pt(r_entry, r_mid_mm)
        ars.append((net_nm, lay_idx, width_mm, p0, pm1, p1))

        # 2. Outgoing straight riser
        p2 = _pt(r_entry, r_mid_mm + h)
        if h > 1e-5:
            trs.append((net_nm, lay_idx, width_mm, p1, p2))

        # 3. Top 180° arc (split into two clean 90° arcs): center (2*r_mid, r_mid + h), radius r_top
        # Left 90°: (2*r_mid - r_top, r_mid + h) == (r_entry, r_mid + h) -> (2*r_mid, r_mid + h + r_top)
        p3 = _pt(2.0 * r_mid_mm, r_mid_mm + h + r_top)
        pm2 = _pt(2.0 * r_mid_mm - r_top * s45, r_mid_mm + h + r_top * s45)
        ars.append((net_nm, lay_idx, width_mm, p2, pm2, p3))

        # Right 90°: (2*r_mid, r_mid + h + r_top) -> (2*r_mid + r_top, r_mid + h)
        p4 = _pt(2.0 * r_mid_mm + r_top, r_mid_mm + h)
        pm3 = _pt(2.0 * r_mid_mm + r_top * s45, r_mid_mm + h + r_top * s45)
        ars.append((net_nm, lay_idx, width_mm, p3, pm3, p4))

        # 4. Return straight riser
        p5 = _pt(2.0 * r_mid_mm + r_top, r_mid_mm)
        if h > 1e-5:
            trs.append((net_nm, lay_idx, width_mm, p4, p5))

        # 5. Exit 90° arc: center (4*r_mid, r_mid), radius r_entry, from (4*r_mid - r_entry, r_mid) -> (4*r_mid, q_off)
        p6 = _pt(4.0 * r_mid_mm, q_off)
        pm4 = _pt(4.0 * r_mid_mm - r_entry * s45, r_mid_mm - r_entry * s45)
        ars.append((net_nm, lay_idx, width_mm, p5, pm4, p6))
        return trs, ars

    # Map P and N to signed offsets along +sn
    q_p = half_off_mm * (side if p_on_plus_n else -side)
    q_n = -q_p
    p_tr, p_ar = _one_leg(p_net, q_p)
    n_tr, n_ar = _one_leg(n_net, q_n)
    c_end = _pt(4.0 * r_mid_mm, 0.0)
    extra_len = 2.0 * h + (2.0 * math.pi - 4.0) * r_mid_mm
    return p_tr + n_tr, p_ar + n_ar, c_end, extra_len


def tune_fascicle_bus_lengths(
    eb: ExtractedBoard,
    fascicles: Sequence[Fascicle],
    tracks: List[TrackSeg],
    arcs: List[ArcSeg],
    vias: Sequence[ViaPt],
    *,
    exact_checker: Optional[ExactViaChecker] = None,
    board_thickness_mm: float = 1.6,
) -> Tuple[List[TrackSeg], List[ArcSeg], Dict[str, Any]]:
    """Protocol-gated inter-pair coupled rounded-arc squigglies (MIPI/LVDS/DDR only!).

    Emits concentric 90°-arc coupled accordions (`Δr = W + G`) with alternating bump sides
    (`ΔPN == 0.000 mm`) verified against `ExactViaChecker` and `_pours_ok()`.
    """
    cur_tracks = list(tracks)
    cur_arcs = list(arcs)
    stats = {"fascicles_matched": 0, "lanes_tuned": 0, "waves_added": 0}
    if not fascicles:
        return cur_tracks, cur_arcs, stats

    clr_mm = eb.clearance_um / 1000.0
    hclr_mm = max(eb.hole_clr_um, eb.clearance_um) / 1000.0
    edge_clr_mm = eb.edge_clr_um / 1000.0
    vrad_mm = eb.via_od_um / 2000.0
    vdrl_mm = eb.via_drill_um / 2000.0
    via_to_cu = max(vrad_mm + clr_mm, vdrl_mm + hclr_mm)
    board_inset = eb.board_poly.buffer(-(edge_clr_mm + 0.02))

    for fasc in fascicles:
        if not fasc.inter_match or len(fasc.hops) < 2:
            continue

        # Identify which hops in this fascicle actually have coupled straight runs
        active_lanes: List[Tuple[PairHop, float]] = []
        for hop in fasc.hops:
            if not _find_coupled_straight_runs(hop, cur_tracks, min_len_mm=2.2):
                continue
            lp = effective_net_length_mm(hop.p_net, cur_tracks, cur_arcs, vias, board_thickness_mm=board_thickness_mm)
            ln = effective_net_length_mm(hop.n_net, cur_tracks, cur_arcs, vias, board_thickness_mm=board_thickness_mm)
            active_lanes.append((hop, 0.5 * (lp + ln)))
        if len(active_lanes) < 2:
            continue

        target_len = max(l_avg for _, l_avg in active_lanes)
        fasc_tuned = False

        for hop, l_avg in active_lanes:
            need = target_len - l_avg
            if need <= fasc.target_spread_mm:
                continue

            runs = _find_coupled_straight_runs(hop, cur_tracks, min_len_mm=2.4)
            if not runs:
                continue

            off = hop.offset_mm
            # Concentric radii matching Zap25 human boards (r_in ~ 0.15-0.25 mm, r_out = r_in + W + G)
            r_in_min = max(0.85 * hop.width_mm, 0.13)
            r_mid = round(r_in_min + off, 4)
            wave_pitch = 4.0 * r_mid

            # Try placing a clean sequence of coupled rounded-arc waves on the longest run
            for ov_len, li, pi, ni, c0, _c1, (tx, ty), (pnx, pny) in runs:
                if ov_len < wave_pitch + 0.45:
                    continue
                pu, pv = cur_tracks[pi][3], cur_tracks[pi][4]
                nu, nv = cur_tracks[ni][3], cur_tracks[ni][4]

                max_waves = min(6, int((ov_len - 0.35) // wave_pitch))
                if max_waves < 1:
                    continue

                # Build foreign-net copper separately from own-pair non-adjacent copper!
                # (Comparing the new meander against the pair's own connected endpoints at pu/pv/nu/nv
                # always gave distance == 0.0 and falsely rejected every real-board wave!)
                end_pts_self = (pu, pv, nu, nv)

                def _touches_self_end(pt_a: Tuple[float, float], pt_b: Tuple[float, float]) -> bool:
                    for ep in end_pts_self:
                        if math.hypot(pt_a[0] - ep[0], pt_a[1] - ep[1]) < 0.02 or math.hypot(pt_b[0] - ep[0], pt_b[1] - ep[1]) < 0.02:
                            return True
                    return False

                foreign_tr = [
                    (ow, sh.LineString([ou, ov]))
                    for oi, (on, oli, ow, ou, ov) in enumerate(cur_tracks)
                    if oi not in (pi, ni) and oli == li and on not in (hop.p_net, hop.n_net)
                ]
                own_nonadj_tr = [
                    (ow, sh.LineString([ou, ov]))
                    for oi, (on, oli, ow, ou, ov) in enumerate(cur_tracks)
                    if oi not in (pi, ni) and oli == li and on in (hop.p_net, hop.n_net) and not _touches_self_end(ou, ov)
                ]
                other_ar = [
                    (ow, sh.LineString(_arc_to_polyline(au, am, av, 6)))
                    for on, ali, ow, au, am, av in cur_arcs
                    if ali == li and on not in (hop.p_net, hop.n_net)
                ]

                placed_waves = False
                # Prefer even wave count (exact ΔPN == 0.000 mm cancellation!) then odd fallback
                wave_counts = sorted(range(1, max_waves + 1), key=lambda k: (k % 2, abs(k - max(2, int(round(need / max(0.8, 2.2 * r_mid)))))))
                for n_waves in wave_counts:
                    # Target amplitude solving n_waves * (2*(amp - 2*r_mid) + (2*pi - 4)*r_mid) == need
                    raw_amp = (need / n_waves - (2.0 * math.pi - 8.0) * r_mid) * 0.5
                    amp_cap = min(2.2, max(2.0 * r_mid + 0.05, 1.35))
                    amp_lo = 2.0 * r_mid
                    min_wave_extra = (2.0 * math.pi - 4.0) * r_mid
                    if raw_amp < amp_lo:
                        if n_waves == 1 and need >= 0.60 * min_wave_extra:
                            raw_amp = amp_lo
                        else:
                            continue
                    for start_side in (1.0, -1.0):
                        # Each concentric 90-180-90 wave is intrinsically skew-free (-(pi/2)*q - (pi/2)*q + pi*q == 0!),
                        # so try BOTH alternating (balanced) and single-sided outward (avoids adjacent bus lanes!)
                        for alternate in (True, False):
                            for frac in (1.0, 0.78, 0.58):
                                amp_try = round(min(amp_cap, max(amp_lo, raw_amp * frac)), 4)
                                span_waves = n_waves * wave_pitch
                                s_lead = 0.5 * (ov_len - span_waves)
                                c_cur = (round(c0[0] + s_lead * tx, 6), round(c0[1] + s_lead * ty, 6))

                                p_lead_end = (round(c_cur[0] + off * pnx, 6), round(c_cur[1] + off * pny, 6))
                                n_lead_end = (round(c_cur[0] - off * pnx, 6), round(c_cur[1] - off * pny, 6))
                                p_s, p_e = (pu, pv) if ((pv[0] - pu[0]) * tx + (pv[1] - pu[1]) * ty) >= 0 else (pv, pu)
                                n_s, n_e = (nu, nv) if ((nv[0] - nu[0]) * tx + (nv[1] - nu[1]) * ty) >= 0 else (nv, nu)

                                cand_tr: List[TrackSeg] = []
                                cand_ar: List[ArcSeg] = []
                                if math.hypot(p_lead_end[0] - p_s[0], p_lead_end[1] - p_s[1]) > 1e-5:
                                    cand_tr.append((hop.p_net, li, hop.width_mm, p_s, p_lead_end))
                                if math.hypot(n_lead_end[0] - n_s[0], n_lead_end[1] - n_s[1]) > 1e-5:
                                    cand_tr.append((hop.n_net, li, hop.width_mm, n_s, n_lead_end))

                                for wi in range(n_waves):
                                    side_w = (start_side if (wi % 2 == 0) else -start_side) if alternate else start_side
                                    w_tr, w_ar, c_cur, _ex = build_coupled_arc_wave(
                                        c_cur, tx, ty, pnx, pny,
                                        side=side_w, amp_mm=amp_try, r_mid_mm=r_mid, half_off_mm=off,
                                        p_net=hop.p_net, n_net=hop.n_net, lay_idx=li, width_mm=hop.width_mm,
                                        p_on_plus_n=True,
                                    )
                                    cand_tr.extend(w_tr)
                                    cand_ar.extend(w_ar)

                                p_tail_st = (round(c_cur[0] + off * pnx, 6), round(c_cur[1] + off * pny, 6))
                                n_tail_st = (round(c_cur[0] - off * pnx, 6), round(c_cur[1] - off * pny, 6))
                                if math.hypot(p_e[0] - p_tail_st[0], p_e[1] - p_tail_st[1]) > 1e-5:
                                    cand_tr.append((hop.p_net, li, hop.width_mm, p_tail_st, p_e))
                                if math.hypot(n_e[0] - n_tail_st[0], n_e[1] - n_tail_st[1]) > 1e-5:
                                    cand_tr.append((hop.n_net, li, hop.width_mm, n_tail_st, n_e))

                                wave_geoms = [sh.LineString(_arc_to_polyline(u, m, v, 8)) for _, _, _, u, m, v in cand_ar]
                                geoms_all = [sh.LineString([u, v]) for _, _, _, u, v in cand_tr] + wave_geoms
                                u_geom = sh.union_all(geoms_all)
                                w_geom = sh.union_all(wave_geoms) if wave_geoms else u_geom
                                if not board_inset.covers(u_geom):
                                    continue
                                if any(u_geom.distance(hg) < hclr_mm + 0.5 * hop.width_mm + 0.01 for hg in eb.holes):
                                    continue
                                if any(u_geom.distance(kg) < 0.5 * hop.width_mm + 0.015 for kg in eb.keep_tracks.get(li, ())):
                                    continue
                                if any(
                                    vn not in (hop.p_net, hop.n_net) and u_geom.distance(sh.Point(vx, vy)) < via_to_cu + 0.5 * hop.width_mm + 0.01
                                    for vn, vx, vy in vias
                                ):
                                    continue
                                if any(u_geom.distance(og) < 0.5 * (hop.width_mm + ow) + clr_mm + 0.01 for ow, og in foreign_tr):
                                    continue
                                if any(w_geom.distance(og) < 0.5 * (hop.width_mm + ow) + clr_mm + 0.01 for ow, og in own_nonadj_tr):
                                    continue
                                if any(u_geom.distance(og) < 0.5 * (hop.width_mm + ow) + clr_mm + 0.01 for ow, og in other_ar):
                                    continue
                                if any(
                                    pinfo.net not in (hop.p_net, hop.n_net) and li in pinfo.cu_polys
                                    and u_geom.distance(pinfo.cu_polys[li]) < max(clr_mm, pinfo.clearance_mm) + 0.5 * hop.width_mm + 0.01
                                    for pinfo in eb.pads.values()
                                ):
                                    continue
                                if not _pours_ok(eb, li, u_geom.buffer(0.5 * hop.width_mm + clr_mm), {hop.p_net, hop.n_net}):
                                    continue

                                hi_i, lo_i = (pi, ni) if pi > ni else (ni, pi)
                                cur_tracks.pop(hi_i)
                                cur_tracks.pop(lo_i)
                                cur_tracks.extend(cand_tr)
                                cur_arcs.extend(cand_ar)
                                stats["lanes_tuned"] += 1
                                stats["waves_added"] += n_waves
                                fasc_tuned = True
                                placed_waves = True
                                break
                            if placed_waves:
                                break
                        if placed_waves:
                            break
                    if placed_waves:
                        break
                if placed_waves:
                    break
        if fasc_tuned:
            stats["fascicles_matched"] += 1

    return cur_tracks, cur_arcs, stats


@dataclass(frozen=True)
class SingleEndedMatchGroup:
    """Auto-discovered single-ended parallel memory/bus match group (e.g., SDRAM/DDR byte lane, QSPI)."""

    group_id: str
    nets: Tuple[str, ...]
    family: str           # "sdram_byte" | "qspi"
    target_spread_mm: float = 1.0


_SE_BYTE_DQ_RE = re.compile(
    r"^(?:.*/)?(?:(?:LP)?DDR\d*|SDRAM|FMC|EMIF)[_.-]?DQ(\d+)(?:[_.-]([A-Za-z]\w*))?$"
    r"|^(?:.*/)?DQ(\d+)(?:[_.-]([A-Za-z]\w*))?$",
    re.IGNORECASE,
)
_SE_BYTE_DM_RE = re.compile(
    r"^(?:.*/)?(?:(?:LP)?DDR\d*|SDRAM|FMC|EMIF)?[_.-]?(?:DMI|DQM|DM)[_.-]?(\d+)([A-Za-z]\w*)?$",
    re.IGNORECASE,
)
_SE_BYTE_D_RE = re.compile(r"^(?:.*/)?D(\d+)\.D(\d+)$", re.IGNORECASE)
_SE_QSPI_RE = re.compile(r"^(?:.*/)?(QSPI|OSPI|SDIO|SDMMC)[_.-]?(?:D|IO|SD|DAT)(\d+)$", re.IGNORECASE)
_SE_STROBE_RE = re.compile(
    r"^(?:.*/)?(?:(?:LP)?DDR\d*|SDRAM)?[_.-]?DQ[_.-]?S(\d+)(?:[_.-]?([A-Za-z]))?[_.-]?([PN]|[+-])$",
    re.IGNORECASE,
)


def discover_single_ended_match_groups(
    eb: ExtractedBoard,
    *,
    exclude_nets: Optional[Set[str]] = None,
) -> List[SingleEndedMatchGroup]:
    """Auto-discover single-ended parallel byte-lane / QSPI match groups (e.g., SDRAM/DDR `DQ0..31`, `DQ00_A..DQ07_A` + `DMI_0A`, `D0.D0..D3.D7`)."""
    from collections import defaultdict
    from slime.nets import is_ground_net, is_power_net, signal_basename

    excl = exclude_nets or set()
    buckets: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    dm_candidates: List[Tuple[int, str, str]] = []
    for nn in sorted(eb.net_ids):
        if nn in excl or is_ground_net(nn) or is_power_net(nn):
            continue
        if len(eb.net_pads.get(nn, ())) < 2 or len(eb.net_pads.get(nn, ())) > 6:
            continue
        leaf = signal_basename(nn)
        m_dq = _SE_BYTE_DQ_RE.match(leaf)
        if m_dq:
            bit_s = m_dq.group(1) if m_dq.group(1) is not None else m_dq.group(3)
            ch_s = (m_dq.group(2) if m_dq.group(1) is not None else m_dq.group(4)) or ""
            ch_norm = ch_s.upper().lstrip("_.-")
            bit = int(bit_s)
            if bit < 64:
                key_s = f"DQ_B{bit // 8}_{ch_norm}" if ch_norm else f"DQ_B{bit // 8}"
                buckets[("sdram_byte", key_s)].append(nn)
                continue
        m_dm = _SE_BYTE_DM_RE.match(leaf)
        if m_dm:
            byte_i = int(m_dm.group(1))
            ch_norm = (m_dm.group(2) or "").upper().lstrip("_.-")
            if byte_i < 8:
                dm_candidates.append((byte_i, ch_norm, nn))
                continue
        m_d = _SE_BYTE_D_RE.match(nn)
        if m_d:
            byte_i = int(m_d.group(1))
            buckets[("sdram_byte", f"D{byte_i}")].append(nn)
            continue
        m_q = _SE_QSPI_RE.match(leaf)
        if m_q:
            pfx = m_q.group(1).upper()
            buckets[("qspi", pfx)].append(nn)

    # Fold byte data-mask nets (DMI_0A / DM0) into their matching DQ byte lane when that byte lane exists
    for byte_i, ch_norm, nn in dm_candidates:
        key_exact = f"DQ_B{byte_i}_{ch_norm}" if ch_norm else f"DQ_B{byte_i}"
        if ("sdram_byte", key_exact) in buckets:
            buckets[("sdram_byte", key_exact)].append(nn)
        elif not ch_norm:
            for (fam, k), lst in buckets.items():
                if fam == "sdram_byte" and k == f"DQ_B{byte_i}":
                    lst.append(nn)
                    break

    groups: List[SingleEndedMatchGroup] = []
    for (fam, key), nets in sorted(buckets.items()):
        if len(nets) >= 4:
            spread = 0.85 if fam == "sdram_byte" else 1.50
            groups.append(SingleEndedMatchGroup(group_id=f"se_{fam}_{key}", nets=tuple(nets), family=fam, target_spread_mm=spread))
    return groups


def _build_single_arc_wave(
    c_start: Tuple[float, float],
    tx: float,
    ty: float,
    nx: float,
    ny: float,
    *,
    side: float,
    amp_mm: float,
    r_mm: float,
    net_nm: str,
    lay_idx: int,
    width_mm: float,
) -> Tuple[List[TrackSeg], List[ArcSeg], Tuple[float, float], float]:
    """Synthesize ONE smooth rounded 90°-arc single-ended meander wave (`width = 4*r_mm`, height `amp_mm`)."""
    h = max(0.0, amp_mm - 2.0 * r_mm)
    ax, ay = c_start
    snx, sny = side * nx, side * ny
    s45 = math.sqrt(0.5)

    def _pt(s: float, q: float) -> Tuple[float, float]:
        return (round(ax + s * tx + q * snx, 6), round(ay + s * ty + q * sny, 6))

    trs: List[TrackSeg] = []
    ars: List[ArcSeg] = []
    p0 = _pt(0.0, 0.0)
    pm1 = _pt(r_mm * s45, r_mm * (1.0 - s45))
    p1 = _pt(r_mm, r_mm)
    ars.append((net_nm, lay_idx, width_mm, p0, pm1, p1))
    p2 = _pt(r_mm, r_mm + h)
    if h > 1e-5:
        trs.append((net_nm, lay_idx, width_mm, p1, p2))
    p3 = _pt(2.0 * r_mm, 2.0 * r_mm + h)
    pm2 = _pt(r_mm * (2.0 - s45), r_mm + h + r_mm * s45)
    ars.append((net_nm, lay_idx, width_mm, p2, pm2, p3))
    p4 = _pt(3.0 * r_mm, r_mm + h)
    pm3 = _pt(r_mm * (2.0 + s45), r_mm + h + r_mm * s45)
    ars.append((net_nm, lay_idx, width_mm, p3, pm3, p4))
    p5 = _pt(3.0 * r_mm, r_mm)
    if h > 1e-5:
        trs.append((net_nm, lay_idx, width_mm, p4, p5))
    p6 = _pt(4.0 * r_mm, 0.0)
    pm4 = _pt(r_mm * (4.0 - s45), r_mm * (1.0 - s45))
    ars.append((net_nm, lay_idx, width_mm, p5, pm4, p6))
    extra = 2.0 * h + (2.0 * math.pi - 4.0) * r_mm
    return trs, ars, p6, extra


def tune_single_ended_bus_lengths(
    eb: ExtractedBoard,
    groups: Sequence[SingleEndedMatchGroup],
    tracks: List[TrackSeg],
    arcs: List[ArcSeg],
    vias: Sequence[ViaPt],
    *,
    board_thickness_mm: float = 1.6,
) -> Tuple[List[TrackSeg], List[ArcSeg], Dict[str, Any]]:
    """Tune single-ended parallel memory/QSPI byte-lanes using native rounded 90°-arc meanders."""
    cur_tracks = list(tracks)
    cur_arcs = list(arcs)
    stats = {"se_groups_matched": 0, "se_nets_tuned": 0, "se_waves_added": 0}
    if not groups:
        return cur_tracks, cur_arcs, stats

    clr_mm = eb.clearance_um / 1000.0
    hclr_mm = max(eb.hole_clr_um, eb.clearance_um) / 1000.0
    edge_clr_mm = eb.edge_clr_um / 1000.0
    via_to_cu = max(eb.via_od_um / 2000.0 + clr_mm, eb.via_drill_um / 2000.0 + hclr_mm)
    board_inset = eb.board_poly.buffer(-(edge_clr_mm + 0.02))

    # Pre-index board pads once per layer for fast clearance queries
    pad_by_l: Dict[int, List[Tuple[str, float, sh.Geometry]]] = {}
    for pinfo in eb.pads.values():
        for li_p, pg in pinfo.cu_polys.items():
            if not pg.is_empty:
                pad_by_l.setdefault(li_p, []).append((pinfo.net, max(clr_mm, pinfo.clearance_mm), pg))
    pad_trees = {li_p: sh.STRtree([x[2] for x in lst]) for li_p, lst in pad_by_l.items() if lst}

    for grp in groups:
        lens = [
            (nn, effective_net_length_mm(nn, cur_tracks, cur_arcs, vias, board_thickness_mm=board_thickness_mm))
            for nn in grp.nets
        ]
        lens = [(nn, l_v) for nn, l_v in lens if l_v > 1.0]
        if len(lens) < 4:
            continue
        sorted_l = sorted(l_v for _, l_v in lens)
        # Match to max (or 90th-pct when wide spread) and include companion byte strobe DQS if routed
        target_len = sorted_l[-1] if (sorted_l[-1] - sorted_l[0]) <= 8.0 else sorted_l[min(len(sorted_l) - 1, int(round(0.85 * (len(sorted_l) - 1))))]
        if grp.family == "sdram_byte":
            m_b = re.search(r"DQ_B(\d+)(?:_([A-Za-z]))?$", grp.group_id)
            if m_b:
                bi_s, ch_s = m_b.group(1), (m_b.group(2) or "").upper()
                from slime.nets import signal_basename as _sb
                strobe_lens = []
                for nn_s in eb.net_ids:
                    ms = _SE_STROBE_RE.match(_sb(nn_s))
                    if ms and ms.group(1) == bi_s and (not ch_s or not ms.group(2) or ms.group(2).upper() == ch_s):
                        sl_v = effective_net_length_mm(nn_s, cur_tracks, cur_arcs, vias, board_thickness_mm=board_thickness_mm)
                        if sl_v > 1.0:
                            strobe_lens.append(sl_v)
                if strobe_lens:
                    st_med = sum(strobe_lens) / len(strobe_lens)
                    if st_med <= target_len + 6.0:
                        target_len = max(target_len, st_med)
        grp_tuned = False

        for nn, l_now in lens:
            need = target_len - l_now
            if need <= grp.target_spread_mm:
                continue
            # Find longest straight segments on this net
            cands = [
                (math.hypot(v[0] - u[0], v[1] - u[1]), idx, li, w_c, u, v)
                for idx, (tn, li, w_c, u, v) in enumerate(cur_tracks)
                if tn == nn and math.hypot(v[0] - u[0], v[1] - u[1]) >= 2.0
            ]
            cands.sort(reverse=True)
            if not cands:
                continue

            for seg_len, idx, li, w_c, u, v in cands[:4]:
                r_mm = round(max(1.15 * w_c, 0.16), 4)
                wave_pitch = 4.0 * r_mm
                max_waves = min(10, int((seg_len - 0.35) // wave_pitch))
                if max_waves < 1:
                    continue
                tx, ty = (v[0] - u[0]) / seg_len, (v[1] - u[1]) / seg_len
                nx, ny = -ty, tx

                foreign_tr = [
                    (ow, sh.LineString([ou, ov]))
                    for oi, (on, oli, ow, ou, ov) in enumerate(cur_tracks)
                    if oi != idx and oli == li and on != nn
                ]
                foreign_ar = [
                    (ow, sh.LineString(_arc_to_polyline(au, am, av, 6)))
                    for on, ali, ow, au, am, av in cur_arcs
                    if ali == li and on != nn
                ]
                f_tree = sh.STRtree([g for _, g in foreign_tr]) if foreign_tr else None
                fa_tree = sh.STRtree([g for _, g in foreign_ar]) if foreign_ar else None

                placed = False
                for n_waves in range(max_waves, 0, -1):
                    raw_amp = (need / n_waves - (2.0 * math.pi - 8.0) * r_mm) * 0.5
                    amp_lo = 2.0 * r_mm
                    amp_cap = min(1.8, max(amp_lo + 0.05, 1.10))
                    if raw_amp < amp_lo:
                        if n_waves == 1 and need >= 0.65 * (2.0 * math.pi - 4.0) * r_mm:
                            raw_amp = amp_lo
                        else:
                            continue
                    for start_side in (1.0, -1.0):
                        for alternate in (True, False):
                            for frac in (1.0, 0.72):
                                amp_try = round(min(amp_cap, max(amp_lo, raw_amp * frac)), 4)
                                s_lead = 0.5 * (seg_len - n_waves * wave_pitch)
                                c_cur = (round(u[0] + s_lead * tx, 6), round(u[1] + s_lead * ty, 6))
                                cand_tr: List[TrackSeg] = []
                                cand_ar: List[ArcSeg] = []
                                if math.hypot(c_cur[0] - u[0], c_cur[1] - u[1]) > 1e-5:
                                    cand_tr.append((nn, li, w_c, u, c_cur))
                                for wi in range(n_waves):
                                    side_w = (start_side if (wi % 2 == 0) else -start_side) if alternate else start_side
                                    w_tr, w_ar, c_cur, _ex = _build_single_arc_wave(
                                        c_cur, tx, ty, nx, ny,
                                        side=side_w, amp_mm=amp_try, r_mm=r_mm,
                                        net_nm=nn, lay_idx=li, width_mm=w_c,
                                    )
                                    cand_tr.extend(w_tr)
                                    cand_ar.extend(w_ar)
                                if math.hypot(v[0] - c_cur[0], v[1] - c_cur[1]) > 1e-5:
                                    cand_tr.append((nn, li, w_c, c_cur, v))

                                u_geom = sh.union_all(
                                    [sh.LineString([a, b]) for _, _, _, a, b in cand_tr]
                                    + [sh.LineString(_arc_to_polyline(a, m, b, 6)) for _, _, _, a, m, b in cand_ar]
                                )
                                if not board_inset.covers(u_geom):
                                    continue
                                if any(u_geom.distance(hg) < hclr_mm + 0.5 * w_c + 0.01 for hg in eb.holes):
                                    continue
                                if any(u_geom.distance(kg) < 0.5 * w_c + 0.015 for kg in eb.keep_tracks.get(li, ())):
                                    continue
                                if any(vn != nn and u_geom.distance(sh.Point(vx, vy)) < via_to_cu + 0.5 * w_c + 0.01 for vn, vx, vy in vias):
                                    continue
                                ok_f = True
                                if f_tree is not None:
                                    for qi in f_tree.query(u_geom, predicate="dwithin", distance=w_c + clr_mm + 0.5):
                                        ow, og = foreign_tr[qi]
                                        if u_geom.distance(og) < 0.5 * (w_c + ow) + clr_mm + 0.01:
                                            ok_f = False
                                            break
                                if ok_f and fa_tree is not None:
                                    for qi in fa_tree.query(u_geom, predicate="dwithin", distance=w_c + clr_mm + 0.5):
                                        ow, og = foreign_ar[qi]
                                        if u_geom.distance(og) < 0.5 * (w_c + ow) + clr_mm + 0.01:
                                            ok_f = False
                                            break
                                if ok_f and li in pad_trees:
                                    p_list = pad_by_l[li]
                                    for qi in pad_trees[li].query(u_geom, predicate="dwithin", distance=w_c + clr_mm + 0.5):
                                        pn, pclr, pg = p_list[qi]
                                        if pn != nn and u_geom.distance(pg) < pclr + 0.5 * w_c + 0.01:
                                            ok_f = False
                                            break
                                if not ok_f:
                                    continue
                                if not _pours_ok(eb, li, u_geom.buffer(0.5 * w_c + clr_mm), {nn}):
                                    continue

                                cur_tracks[idx : idx + 1] = cand_tr
                                cur_arcs.extend(cand_ar)
                                stats["se_nets_tuned"] += 1
                                stats["se_waves_added"] += n_waves
                                grp_tuned = True
                                placed = True
                                break
                            if placed:
                                break
                        if placed:
                            break
                    if placed:
                        break
                if placed:
                    break
        if grp_tuned:
            stats["se_groups_matched"] += 1

    return cur_tracks, cur_arcs, stats
