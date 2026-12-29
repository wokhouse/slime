"""High-level negotiated PCB router orchestrator (`route_inmem`, `route_board`)."""
from __future__ import annotations

from collections import OrderedDict, defaultdict
import json
import math
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import shapely as sh
from shapely.ops import nearest_points

from slime._kicad import pcbnew
from slime.config import DEFAULT_MARGINS, NM
from slime.io_utils import atomic_write_json, copy_kicad_sidecars
from slime.nets import is_ground_net
from slime.route.components import (
    ExactViaChecker,
    bridge_net_components,
    build_copper_components,
    default_layer_costs,
    find_blocking_candidates_for_island,
    node_to_layer_xy,
    octilinear_dogleg,
    rebuild_kh_with_copper,
    stamp_copper_into_static,
)
from slime.route.config import (
    InMemRouteResult,
    RouteConfig,
    UnroutedNetFailure,
)
from slime.route.emit import (
    PAD_DESC_RE,
    ZONE_DESC_RE,
    emit_and_refill_kicad,
    extract_existing_copper,
    heal_starved_thermals,
    match_known_net,
    place_gnd_stitching_vias,
    prune_dangling_vias,
    snap_tracks_to_via_centers,
)
from slime.route.extract import ExtractedBoard, extract_board, restore_donor_copper_zones
from slime.route.kernel import KernelHandle, ensure_kernel_built
from slime.route.physarum import PhysarumGuide, solve_physarum_2layer
from slime.route.straighten import (
    audit_octilinear_angles,
    enforce_octilinear_tracks,
    straighten_octilinear_chains,
)
from slime.route.widen import (
    TrackSeg,
    ViaPt,
    lookup_target_width,
    simplify_collinear_tracks,
    widen_tracks_continuous,
)

__all__ = [
    "RouteConfig",
    "InMemRouteResult",
    "UnroutedNetFailure",
    "KernelHandle",
    "ensure_kernel_built",
    "simplify_collinear_tracks",
    "widen_tracks_continuous",
    "emit_and_refill_kicad",
    "route_inmem",
    "route_board",
    "TrackSeg",
    "ViaPt",
]


def _net_in_filter(net_name: str, patterns: Sequence[str]) -> bool:
    if not patterns:
        return False
    pset = set(patterns)
    if net_name in pset:
        return True
    return net_name.rsplit("/", 1)[-1] in pset


def _is_cancelled(cancel_event: Any) -> bool:
    if cancel_event is None:
        return False
    checker = getattr(cancel_event, "is_set", None)
    return bool(checker()) if callable(checker) else bool(cancel_event)


def _emit_progress(on_progress: Optional[Callable[[Dict[str, Any]], None]], event: Dict[str, Any]) -> None:
    if on_progress is not None:
        on_progress(event)


def _select_width_classes(
    eb: ExtractedBoard,
    net_name: str,
    target_widths_mm: Dict[str, float],
    min_widths_mm: Optional[Dict[str, float]] = None,
) -> Tuple[int, int]:
    """Return (base_w_idx, wide_w_idx), honoring optional min_widths_mm floor for critical power nets."""
    ws = eb.width_um
    tgt = lookup_target_width(net_name, target_widths_mm)
    mn = lookup_target_width(net_name, min_widths_mm or {})
    wide_idx = max((i for i, w in enumerate(ws) if w <= round(tgt * 1000) + 15), default=0) if tgt is not None else 0
    base_idx = 0
    if mn is not None:
        mn_um = round(mn * 1000)
        base_idx = min(wide_idx, max((i for i, w in enumerate(ws) if w <= mn_um + 15), default=0))
    return base_idx, wide_idx


def _order_terminals_mst(eb: ExtractedBoard, pad_keys: List[str]) -> List[str]:
    """Order terminals of a multi-pin net via Prim MST from first IC/connector pad."""
    if len(pad_keys) <= 2:
        return list(pad_keys)
    left = list(pad_keys)
    start = min(left, key=lambda pk: (not pk.startswith(("U", "J")), pk))
    seq = [start]
    left.remove(start)
    while left:
        best_p = min(
            left,
            key=lambda p: min(math.dist(eb.pads[p].xy_mm, eb.pads[s].xy_mm) for s in seq),
        )
        seq.append(best_p)
        left.remove(best_p)
    return seq


def _collect_track_keepouts(eb: ExtractedBoard) -> Dict[int, List[sh.Geometry]]:
    if eb.rule_keepouts:
        out: Dict[int, List[sh.Geometry]] = {i: [] for i in range(len(eb.route_layers))}
        for r_idxs, no_tr, _, poly in eb.rule_keepouts:
            if no_tr and not poly.is_empty:
                for li in r_idxs:
                    if li in out:
                        out[li].append(poly)
        return out
    return {li: list(gs) for li, gs in eb.keep_tracks.items()}


def _collect_all_keepouts(eb: ExtractedBoard) -> List[sh.Geometry]:
    if eb.rule_keepouts:
        return [poly for _, no_tr, no_via, poly in eb.rule_keepouts if (no_tr or no_via) and not poly.is_empty]
    out: List[sh.Geometry] = []
    for gs in eb.keep_tracks.values():
        out.extend(gs)
    out.extend(eb.keep_vias)
    return out


def _extract_donor_preseed(
    donor_pcb: Path,
    pcb_path: Path,
    eb: ExtractedBoard,
    cfg: RouteConfig,
) -> Tuple[List[TrackSeg], List[ViaPt], Set[str]]:
    k = pcbnew()
    bd_pre = k.LoadBoard(str(donor_pcb.resolve()))
    bt_pre = k.LoadBoard(str(pcb_path))
    d_fps = {fp.GetReference(): fp for fp in bd_pre.GetFootprints()}
    t_fps = {fp.GetReference(): fp for fp in bt_pre.GetFootprints()}
    lid_to_r = {klid: idx for idx, klid in enumerate(eb.route_layer_ids)}

    pre_tracks: List[TrackSeg] = []
    pre_vias: List[ViaPt] = []
    pre_nets: Set[str] = set()
    for tr_d in bd_pre.GetTracks():
        full_nn = tr_d.GetNetname()
        parent_ref = lookup_target_width(full_nn, cfg.preseed_donor_nets)
        if not parent_ref or parent_ref not in d_fps or parent_ref not in t_fps:
            continue
        dfp, tfp = d_fps[parent_ref], t_fps[parent_ref]
        if dfp.IsFlipped() != tfp.IsFlipped():
            continue
        if abs((tfp.GetOrientationDegrees() - dfp.GetOrientationDegrees()) % 360.0) > 0.1:
            continue
        dx_mm = (tfp.GetPosition().x - dfp.GetPosition().x) / NM
        dy_mm = (tfp.GetPosition().y - dfp.GetPosition().y) / NM
        if tr_d.Type() == k.PCB_TRACE_T:
            t_obj = k.Cast_to_PCB_TRACK(tr_d)
            klid = t_obj.GetLayer()
            if klid not in lid_to_r:
                continue
            rli = lid_to_r[klid]
            u_pt = (round(t_obj.GetStart().x / NM + dx_mm, 6), round(t_obj.GetStart().y / NM + dy_mm, 6))
            v_pt = (round(t_obj.GetEnd().x / NM + dx_mm, 6), round(t_obj.GetEnd().y / NM + dy_mm, 6))
            w_mm = round(t_obj.GetWidth() / NM, 4)
            pre_tracks.append((full_nn, rli, w_mm, u_pt, v_pt))
            pre_nets.add(full_nn)
        elif tr_d.Type() == k.PCB_VIA_T:
            v_obj = k.Cast_to_PCB_VIA(tr_d)
            vp = v_obj.GetPosition()
            pre_vias.append((full_nn, round(vp.x / NM + dx_mm, 6), round(vp.y / NM + dy_mm, 6)))
            pre_nets.add(full_nn)
    return pre_tracks, pre_vias, pre_nets


def _emit_path_to_copper(
    eb: ExtractedBoard,
    net_nm: str,
    pl: List[int],
    wl: List[int],
    vs: List[int],
    tracks: List[TrackSeg],
    vias: List[ViaPt],
    dynamic_via_nodes: Dict[Tuple[str, float, float], int],
    stubs: Sequence[Tuple[int, List[Tuple[float, float]]]] = (),
) -> None:
    N = eb.W * eb.H
    for node, stub in stubs:
        if stub and math.dist(stub[0], stub[1]) > 1e-4:
            tracks.append((net_nm, node // N, eb.width_um[0] / 1000.0, stub[0], stub[1]))
    for (a, wa), (b_, wb) in zip(zip(pl, wl), zip(pl[1:], wl[1:])):
        la, ax, ay = node_to_layer_xy(eb, a)
        lb, bx, by = node_to_layer_xy(eb, b_)
        if la == lb:
            tracks.append((net_nm, la, eb.width_um[min(wa, wb)] / 1000.0, (ax, ay), (bx, by)))
    for vu in vs:
        _, vx, vy = node_to_layer_xy(eb, vu)
        vias.append((net_nm, vx, vy))
        dynamic_via_nodes[(net_nm, round(vx, 3), round(vy, 3))] = vu


def _repair_non_pour_opens(
    dr_now: Dict,
    eb: ExtractedBoard,
    kh: KernelHandle,
    known_nets: Set[str],
    tracks: List[TrackSeg],
    vias: List[ViaPt],
    dynamic_via_nodes: Dict[Tuple[str, float, float], int],
    lcosts: Sequence[float],
    via_cost: float,
    exact_via_checker: Optional[ExactViaChecker] = None,
) -> bool:
    """Repair non-pour pad/track/via opens using `kh.available` (never `eb.static`) and `own_vias`."""
    L = len(eb.route_layers)
    N = eb.W * eb.H
    step_mm = eb.step_um / 1000.0
    base_w_mm = eb.width_um[0] / 1000.0
    all_layers_mask = (1 << L) - 1
    layer_name_to_ridx = {lname: idx for idx, lname in enumerate(eb.route_layers)}
    changed = False

    for item in dr_now.get("unconnected_items", []):
        its = item.get("items", [])
        if len(its) < 2:
            continue
        d0, d1_s = its[0].get("description", ""), its[1].get("description", "")
        m_p0, m_p1 = PAD_DESC_RE.search(d0), PAD_DESC_RE.search(d1_s)
        if ZONE_DESC_RE.search(d0) or ZONE_DESC_RE.search(d1_s):
            continue
        net_nm = match_known_net(d0, known_nets) or match_known_net(d1_s, known_nets)
        if not net_nm or net_nm not in eb.net_ids:
            continue
        nid = eb.net_ids[net_nm]
        own_vs = [
            max(0, min(eb.H - 1, int(round((vy - eb.y0_mm) / step_mm)))) * eb.W
            + max(0, min(eb.W - 1, int(round((vx - eb.x0_mm) / step_mm))))
            for vn, vx, vy in vias if vn == net_nm
        ]
        avail_t_now = kh.available(nid, 0)

        mp = m_p0 or m_p1
        if net_nm in eb.plane_nets and mp is not None:
            pad_k = f"{mp.group(3)}.{mp.group(1)}"
            if pad_k in eb.pin_nodes:
                st_n, st_stub = eb.pin_nodes[pad_k]
                if avail_t_now[st_n]:
                    p, w, via_u = kh.route_plane_drop(
                        nid, st_n, 0, 1e5, list(lcosts), 16.0, np.asarray(own_vs, np.int32), target_mask=None,
                    )
                    if len(p) > 0 and via_u >= 0:
                        pl, wl = p.tolist(), w.tolist()
                        kh.paint(np.asarray(pl + [via_u], np.int32), np.asarray(wl + [kh.K], np.int32), +1)
                        _emit_path_to_copper(eb, net_nm, pl, wl, [via_u], tracks, vias, dynamic_via_nodes, [(st_n, st_stub)])
                        changed = True
                        continue

        def item_node(it_obj: Dict, m_pad) -> Optional[Tuple[int, List[Tuple[float, float]]]]:
            if m_pad:
                pk = f"{m_pad.group(3)}.{m_pad.group(1)}"
                if pk in eb.pin_nodes and avail_t_now[eb.pin_nodes[pk][0]]:
                    nd, st = eb.pin_nodes[pk]
                    if (not st) or exact_via_checker is None or exact_via_checker.segment_ok(
                        net_nm, nd // N, st[0], st[1], base_w_mm
                    ):
                        return (nd, st)
            desc = it_obj.get("description", "")
            cand_layers = [idx for lname, idx in layer_name_to_ridx.items() if lname in desc] or list(range(L))
            pos = it_obj.get("pos", {})
            if "x" in pos and "y" in pos:
                gx = max(1, min(eb.W - 2, int(round((pos["x"] - eb.x0_mm) / step_mm))))
                gy = max(1, min(eb.H - 2, int(round((pos["y"] - eb.y0_mm) / step_mm))))
                for rad in range(0, 4):
                    for dy in range(-rad, rad + 1):
                        for dx in range(-rad, rad + 1):
                            ix, iy = gx + dx, gy + dy
                            if not (1 <= ix < eb.W - 1 and 1 <= iy < eb.H - 1):
                                continue
                            for li in cand_layers:
                                nd = li * N + iy * eb.W + ix
                                if avail_t_now[nd]:
                                    stub = (
                                        [(pos["x"], pos["y"]), (eb.x0_mm + ix * step_mm, eb.y0_mm + iy * step_mm)]
                                        if rad > 0
                                        else []
                                    )
                                    if stub and exact_via_checker is not None:
                                        if not exact_via_checker.segment_ok(net_nm, li, stub[0], stub[1], base_w_mm):
                                            continue
                                    return (nd, stub)
            return None

        n_a = item_node(its[0], m_p0)
        n_b = item_node(its[1], m_p1)
        if n_a is None or n_b is None:
            continue
        p, w = kh.route_branch(
            nid, np.array([n_a[0]], np.int32), n_b[0],
            0, 0, all_layers_mask, 1e5, list(lcosts), 1.15, via_cost,
            np.asarray(own_vs, np.int32),
        )
        if len(p) == 0:
            continue
        pl, wl = p.tolist(), w.tolist()
        vs = [a % N for a, b_ in zip(pl, pl[1:]) if (a // N) != (b_ // N)]
        kh.paint(np.asarray(pl + vs, np.int32), np.asarray(wl + [kh.K] * len(vs), np.int32), +1)
        _emit_path_to_copper(eb, net_nm, pl, wl, vs, tracks, vias, dynamic_via_nodes, (n_a, n_b))
        changed = True
    return changed


def _ripup_and_heal_trapped_islands(
    b_ref: Any,
    eb: ExtractedBoard,
    open_pour_nets: Sequence[str],
    tracks: List[TrackSeg],
    vias: List[ViaPt],
    *,
    cfg: RouteConfig,
    lcosts: Sequence[float],
    track_keepouts: Dict[int, List[sh.Geometry]],
    protected_nets: Set[str],
    max_islands: int = 16,
    stats: Optional[Dict[str, int]] = None,
) -> bool:
    """Stage 3: targeted rip-up & atomic re-route of 1-3 blocking signal nets per trapped pour island."""
    L = len(eb.route_layers)
    N = eb.W * eb.H
    all_layers_mask = (1 << L) - 1
    lid_to_ridx = {klid: idx for idx, klid in enumerate(eb.route_layer_ids)}
    base_w_mm = eb.width_um[0] / 1000.0
    healed_any = False
    attempts = 0

    def _pick_tie_stub(
        checker: ExactViaChecker,
        net_nm: str,
        sub_geom: sh.Geometry,
        sub_layers: Sequence[int],
        vx: float,
        vy: float,
    ) -> Optional[List[TrackSeg]]:
        if sh.contains_xy(sub_geom, vx, vy):
            return []
        p_on = nearest_points(sub_geom, sh.Point(vx, vy))[0]
        u_pt = (round(p_on.x, 6), round(p_on.y, 6))
        v_pt = (round(vx, 6), round(vy, 6))
        for rli in sub_layers:
            for pts in octilinear_dogleg(u_pt, v_pt):
                legs = list(zip(pts, pts[1:]))
                if all(checker.segment_ok(net_nm, rli, a, b_, base_w_mm) for a, b_ in legs):
                    return [
                        (net_nm, rli, base_w_mm, a, b_)
                        for a, b_ in legs
                        if math.hypot(b_[0] - a[0], b_[1] - a[1]) >= 1e-6
                    ]
        return None

    for net_nm in open_pour_nets:
        if attempts >= max_islands:
            break
        if net_nm not in eb.net_ids:
            continue
        cu_items, comp_list = build_copper_components(b_ref, eb, net_nm, vias=vias)
        if len(comp_list) < 2:
            continue

        def _comp_by_layer(c_ids: Sequence[int]) -> Dict[int, sh.Geometry]:
            grouped: Dict[int, List[sh.Geometry]] = defaultdict(list)
            for ci in c_ids:
                klid, g = cu_items[ci]
                if klid in lid_to_ridx and not g.is_empty:
                    grouped[lid_to_ridx[klid]].append(g)
            return {rli: sh.unary_union(gs) for rli, gs in grouped.items()}

        main_by_layer = _comp_by_layer(comp_list[0])
        for sub_comp in comp_list[1:]:
            if attempts >= max_islands:
                break
            sub_geom = sh.unary_union([cu_items[i][1] for i in sub_comp])
            sub_by_layer = _comp_by_layer(sub_comp)
            sub_layers = list(sub_by_layer.keys())
            if sub_geom.is_empty or not sub_layers:
                continue
            attempts += 1

            candidates = find_blocking_candidates_for_island(
                net_nm,
                sub_geom,
                sub_layers,
                main_by_layer,
                eb,
                tracks,
                vias,
                protected_nets=sorted(protected_nets),
                board=b_ref,
                max_search_dist_mm=1.4,
                max_results=5,
            )
            for vx, vy, blockers in candidates:
                ripped_set = set(blockers)

                # Snapshot before atomic transaction
                rem_tracks = [t for t in tracks if t[0] not in ripped_set] if ripped_set else list(tracks)
                rem_vias = [v for v in vias if v[0] not in ripped_set] if ripped_set else list(vias)
                txn_checker = ExactViaChecker.from_copper(eb, rem_tracks, rem_vias)
                if not txn_checker.ok(net_nm, sh.Point(vx, vy)):
                    continue
                tie_stub = _pick_tie_stub(txn_checker, net_nm, sub_geom, sub_layers, vx, vy)
                if tie_stub is None:
                    continue

                pour_via: ViaPt = (net_nm, vx, vy)
                rem_vias.append(pour_via)
                txn_checker.add_via(net_nm, vx, vy)
                for seg in tie_stub:
                    rem_tracks.append(seg)
                    txn_checker.add_segment(net_nm, seg[3], seg[4], seg[2], layer_ridx=seg[1])

                if not blockers:
                    tracks[:] = rem_tracks
                    vias[:] = rem_vias
                    for rli_m, sg_m in sub_by_layer.items():
                        main_by_layer[rli_m] = sh.unary_union([main_by_layer[rli_m], sg_m]) if rli_m in main_by_layer else sg_m
                    if stats is not None:
                        stats["stage3_healed"] = stats.get("stage3_healed", 0) + 1
                    print(
                        f"  [self-heal:S3] bridged {net_nm} island via ({vx:.3f},{vy:.3f}) (0 nets ripped, stub={len(tie_stub)})",
                        file=sys.stderr,
                        flush=True,
                    )
                    healed_any = True
                    break

                # Ensure all blocking nets have routable pin nodes
                if any(
                    rn not in eb.net_ids
                    or len(eb.net_pads.get(rn, ())) < 2
                    or any(pk not in eb.pin_nodes for pk in eb.net_pads.get(rn, ()))
                    for rn in blockers
                ):
                    continue

                rip_order = sorted(
                    blockers,
                    key=lambda nn: (-(lookup_target_width(nn, cfg.target_widths_mm) or 0.0), -len(eb.net_pads[nn]), nn),
                )
                rip_seqs = {rn: _order_terminals_mst(eb, eb.net_pads[rn]) for rn in rip_order}
                rip_routed: Dict[str, Tuple[np.ndarray, np.ndarray, List[Tuple[List[int], List[int]]], List[int]]] = {}
                rip_solved = False

                with rebuild_kh_with_copper(eb, rem_tracks, rem_vias, cushion_mm=0.011) as kh_rip:
                    def _solve_rip_net(rn: str, present: float, hf: float, vcost_now: float):
                        nid_r = eb.net_ids[rn]
                        seq_r = rip_seqs[rn]
                        bw_r, ww_r = _select_width_classes(eb, rn, cfg.target_widths_mm, cfg.min_widths_mm)
                        lock_ln = lookup_target_width(rn, cfg.layer_locked_nets)
                        lmask_r = (
                            (1 << eb.route_layers.index(lock_ln))
                            if (lock_ln is not None and lock_ln in eb.route_layers)
                            else all_layers_mask
                        )
                        sources = [eb.pin_nodes[seq_r[0]][0]]
                        own_vs: List[int] = []
                        paths_r: List[Tuple[List[int], List[int]]] = []
                        all_pts: List[int] = []
                        all_ws: List[int] = []
                        for pk in seq_r[1:]:
                            goal = eb.pin_nodes[pk][0]
                            if goal in sources:
                                continue
                            p, w = kh_rip.route_branch(
                                nid_r, np.asarray(sources, np.int32), goal, bw_r, ww_r, lmask_r,
                                present, list(lcosts), hf, vcost_now, np.asarray(own_vs, np.int32),
                                turn_cost=cfg.turn_cost,
                            )
                            if len(p) == 0 and bw_r > 0:
                                p, w = kh_rip.route_branch(
                                    nid_r, np.asarray(sources, np.int32), goal, 0, ww_r, lmask_r,
                                    present, list(lcosts), hf, vcost_now, np.asarray(own_vs, np.int32),
                                    turn_cost=cfg.turn_cost,
                                )
                            if len(p) == 0 and lmask_r != all_layers_mask:
                                p, w = kh_rip.route_branch(
                                    nid_r, np.asarray(sources, np.int32), goal, 0, ww_r, all_layers_mask,
                                    present, list(lcosts), hf, vcost_now, np.asarray(own_vs, np.int32),
                                    turn_cost=cfg.turn_cost,
                                )
                            if len(p) == 0:
                                return None
                            pl, wl = p.tolist(), w.tolist()
                            sources.extend(pl)
                            if len(pl) > 1:
                                paths_r.append((pl, wl))
                                all_pts.extend(pl)
                                all_ws.extend(wl)
                                for a, b_ in zip(pl, pl[1:]):
                                    if (a // N) != (b_ // N):
                                        own_vs.append(a % N)
                        return (
                            np.asarray(all_pts + own_vs, dtype=np.int32),
                            np.asarray(all_ws + [kh_rip.K] * len(own_vs), dtype=np.int32),
                            paths_r,
                            own_vs,
                        )

                    max_rip_iters = 1 if len(rip_order) == 1 else 15
                    for rit in range(max_rip_iters):
                        present_r = 1e5 if (len(rip_order) == 1 or rit >= 4) else (6.0 + 12.0 * rit)
                        hf_r = 1.25 if rit < 4 else 1.15
                        vcost_r = cfg.via_cost if rit < 8 else max(10.0, cfg.via_cost * 0.7)
                        for rn in rip_order:
                            if rn in rip_routed:
                                kh_rip.paint(rip_routed[rn][0], rip_routed[rn][1], -1)
                            res_r = _solve_rip_net(rn, present_r, hf_r, vcost_r)
                            if res_r is None and present_r >= 1e5:
                                res_r = _solve_rip_net(rn, 120.0, 1.35, vcost_r)
                            if res_r is not None:
                                rip_routed[rn] = res_r
                            if rn in rip_routed:
                                kh_rip.paint(rip_routed[rn][0], rip_routed[rn][1], +1)
                        if len(rip_routed) < len(rip_order):
                            continue
                        kh_rip.decay(0.95)
                        tot_c = 0
                        for rn in rip_order:
                            kh_rip.paint(rip_routed[rn][0], rip_routed[rn][1], -1)
                            tot_c += kh_rip.conflicts(rip_routed[rn][0], rip_routed[rn][1], 1.2)
                            kh_rip.paint(rip_routed[rn][0], rip_routed[rn][1], +1)
                        if tot_c == 0:
                            rip_solved = True
                            break

                if not rip_solved:
                    print(
                        f"  [self-heal:S3] rollback {net_nm} ({vx:.3f},{vy:.3f}): could not cleanly reroute {rip_order}",
                        file=sys.stderr,
                        flush=True,
                    )
                    continue

                # Materialize newly routed nets' copper
                new_tracks: List[TrackSeg] = []
                new_vias: List[ViaPt] = []
                for rn in rip_order:
                    _, _, paths_r, own_vs = rip_routed[rn]
                    bw_r, _ = _select_width_classes(eb, rn, cfg.target_widths_mm, cfg.min_widths_mm)
                    stub_w = eb.width_um[bw_r] / 1000.0
                    for pk in rip_seqs[rn]:
                        node, stub = eb.pin_nodes[pk]
                        if stub and math.dist(stub[0], stub[1]) > 1e-4:
                            new_tracks.append((rn, node // N, stub_w, stub[0], stub[1]))
                    for pl, wl in paths_r:
                        for (a, wa), (b_, wb) in zip(zip(pl, wl), zip(pl[1:], wl[1:])):
                            la, ax, ay = node_to_layer_xy(eb, a)
                            lb, bx, by = node_to_layer_xy(eb, b_)
                            if la == lb:
                                new_tracks.append((rn, la, eb.width_um[min(wa, wb)] / 1000.0, (ax, ay), (bx, by)))
                    for vu in own_vs:
                        _, vxn, vyn = node_to_layer_xy(eb, vu)
                        new_vias.append((rn, vxn, vyn))

                new_tracks = simplify_collinear_tracks(new_tracks, new_vias)
                if cfg.enforce_octilinear:
                    oct_all, _ = enforce_octilinear_tracks(
                        eb, rem_tracks + new_tracks, vias=rem_vias + new_vias, rule_polys=track_keepouts,
                    )
                    new_tracks = [s for s in oct_all if s[0] in ripped_set]
                rip_target_widths = {
                    rn: tw for rn in rip_order
                    for tw in [lookup_target_width(rn, cfg.target_widths_mm)]
                    if tw is not None
                }
                if rip_target_widths:
                    all_w, _ = widen_tracks_continuous(
                        eb, rem_tracks + new_tracks, rem_vias + new_vias, rip_target_widths,
                        protect_nets=[nm for nm in eb.net_ids if nm not in ripped_set],
                    )
                    new_tracks = [s for s in all_w if s[0] in ripped_set]
                    new_tracks = simplify_collinear_tracks(new_tracks, new_vias)
                    if cfg.enforce_octilinear:
                        oct_all, _ = enforce_octilinear_tracks(
                            eb, rem_tracks + new_tracks, vias=rem_vias + new_vias, rule_polys=track_keepouts,
                        )
                        new_tracks = [s for s in oct_all if s[0] in ripped_set]

                non_oct_new, _ = audit_octilinear_angles(new_tracks)
                clean = (non_oct_new == 0)
                if clean:
                    for v_net, v_x, v_y in new_vias:
                        if not txn_checker.ok(v_net, sh.Point(v_x, v_y), tol_mm=0.005):
                            clean = False
                            break
                        txn_checker.add_via(v_net, v_x, v_y)
                if clean:
                    for s_net, s_li, s_w, s_u, s_v in new_tracks:
                        if not txn_checker.segment_ok(s_net, s_li, s_u, s_v, s_w, tol_mm=0.005):
                            clean = False
                            break
                        txn_checker.add_segment(s_net, s_u, s_v, s_w, layer_ridx=s_li)

                if not clean:
                    print(
                        f"  [self-heal:S3] rollback {net_nm} ({vx:.3f},{vy:.3f}): ExactViaChecker rejected rerouted {rip_order}",
                        file=sys.stderr,
                        flush=True,
                    )
                    continue

                # Atomic commit!
                tracks[:] = rem_tracks + new_tracks
                vias[:] = rem_vias + new_vias
                for rli_m, sg_m in sub_by_layer.items():
                    main_by_layer[rli_m] = sh.unary_union([main_by_layer[rli_m], sg_m]) if rli_m in main_by_layer else sg_m
                if stats is not None:
                    stats["stage3_healed"] = stats.get("stage3_healed", 0) + 1
                    stats["stage3_nets_rerouted"] = stats.get("stage3_nets_rerouted", 0) + len(rip_order)
                print(
                    f"  [self-heal:S3] healed {net_nm} island via ({vx:.3f},{vy:.3f}); rerouted {rip_order} (stub={len(tie_stub)})",
                    file=sys.stderr,
                    flush=True,
                )
                healed_any = True
                break

    return healed_any


def route_inmem(
    eb: ExtractedBoard,
    cfg: Optional[RouteConfig] = None,
    *,
    preseeded_tracks: Sequence[TrackSeg] = (),
    preseeded_vias: Sequence[ViaPt] = (),
    preseeded_net_names: Optional[Set[str]] = None,
    on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
    cancel_event: Optional[Any] = None,
) -> InMemRouteResult:
    """Pure KiCad-independent in-memory routing pipeline returning `InMemRouteResult`.

    Honors `cfg.ignore_nets`, `cfg.include_nets`, cooperative `cancel_event`, `on_progress`,
    and emits structured `UnroutedNetFailure` entries.
    """
    cfg = (cfg or RouteConfig()).validate()
    L = len(eb.route_layers)
    N = eb.W * eb.H
    all_layers_mask = (1 << L) - 1
    lcosts = default_layer_costs(L, cfg)
    preseeded_set: Set[str] = set(preseeded_net_names or ())
    failures: List[UnroutedNetFailure] = []

    for fb_pad in eb.pin_node_fallbacks:
        pinfo = eb.pads.get(fb_pad)
        failures.append(UnroutedNetFailure(
            net_name=pinfo.net if pinfo else "",
            failure_type="pin_escape_fallback",
            category="RULES",
            retryable=False,
            permanent_blocker=False,
            description=f"Pad {fb_pad} fell back to an unverified escape cell",
        ))

    phys_guide: Optional[PhysarumGuide] = None
    phys_cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
    _PHYS_CACHE_MAX = 8

    def get_phys_cost(net_name: str) -> Optional[np.ndarray]:
        if phys_guide is None or net_name not in phys_guide.net_flow:
            return None
        cached = phys_cache.get(net_name)
        if cached is not None:
            phys_cache.move_to_end(net_name)
            return cached
        arr = phys_guide.build_net_cost_bias(eb, net_name)
        phys_cache[net_name] = arr
        while len(phys_cache) > _PHYS_CACHE_MAX:
            phys_cache.popitem(last=False)
        return arr

    if cfg.use_physarum:
        _emit_progress(on_progress, {"stage": "physarum"})
        phys_guide = solve_physarum_2layer(
            eb,
            rule_keepouts=_collect_all_keepouts(eb),
            fp_bodies=eb.fp_bodies,
            pitch_mm=cfg.physarum_pitch_mm,
            n_iters=cfg.physarum_iters,
            gamma=cfg.physarum_gamma,
            remote_url=cfg.physarum_remote,
        )

    def net_allowed(nn: str) -> bool:
        if cfg.ignore_nets and _net_in_filter(nn, cfg.ignore_nets):
            return False
        if cfg.include_nets is not None and not _net_in_filter(nn, cfg.include_nets):
            return False
        return True

    direct_jobs: List[Tuple[str, str, int, int, int, int, str, str]] = []
    for d_idx, (dname, ka, kb, w_mm) in enumerate(cfg.direct_returns):
        if ka in eb.pin_nodes and kb in eb.pin_nodes:
            nid_net = eb.pads[ka].net
            if not net_allowed(nid_net):
                continue
            wi = max((i for i, w in enumerate(eb.width_um) if w <= round(w_mm * 1000) + 15), default=0)
            li_a = eb.pin_nodes[ka][0] // N
            li_b = eb.pin_nodes[kb][0] // N
            lmask_d = (1 << li_a) if li_a == li_b else all_layers_mask
            direct_jobs.append((f"ret:{d_idx}:{dname}", nid_net, eb.pin_nodes[ka][0], eb.pin_nodes[kb][0], wi, lmask_d, ka, kb))

    dedicated_plane_nets = sorted(
        nn for nn, ls in eb.plane_nets.items()
        if ls and not any(ln in eb.route_layers for ln in ls) and net_allowed(nn)
    )
    plane_jobs: Dict[str, Tuple[str, List[str]]] = {}
    for pnet in dedicated_plane_nets:
        if pnet not in eb.net_ids or pnet in preseeded_set:
            continue
        smd_pads = [pk for pk in eb.net_pads.get(pnet, ()) if not eb.pads[pk].is_pth and pk in eb.pin_nodes]
        used_p: Set[str] = set()
        cid = 0
        for pk in smd_pads:
            if pk in used_p:
                continue
            li0 = eb.pin_nodes[pk][0] // N
            cluster = [pk]
            used_p.add(pk)
            for opk in smd_pads:
                if opk in used_p or len(cluster) >= 3:
                    continue
                if eb.pin_nodes[opk][0] // N == li0 and math.dist(eb.pads[pk].xy_mm, eb.pads[opk].xy_mm) <= 1.8:
                    cluster.append(opk)
                    used_p.add(opk)
            plane_jobs[f"drop:{pnet}#{cid}"] = (pnet, cluster)
            cid += 1

    skip_tree_nets = set(dedicated_plane_nets) | preseeded_set
    for pn in eb.pour_nets:
        if is_ground_net(pn):
            skip_tree_nets.add(pn)

    tree_nets = [
        nn for nn, pks in eb.net_pads.items()
        if nn not in skip_tree_nets and len(pks) >= 2 and net_allowed(nn)
    ]
    tree_nets.sort(key=lambda nn: (
        0 if lookup_target_width(nn, cfg.target_widths_mm) is not None else 1,
        -(lookup_target_width(nn, cfg.target_widths_mm) or 0.0),
        -len(eb.net_pads[nn]),
        nn,
    ))
    tree_seqs = {nn: _order_terminals_mst(eb, eb.net_pads[nn]) for nn in tree_nets}

    locked_nets = [nn for nn in tree_nets if lookup_target_width(nn, cfg.layer_locked_nets) is not None]
    other_tree = [nn for nn in tree_nets if lookup_target_width(nn, cfg.layer_locked_nets) is None]
    job_order = locked_nets + [j[0] for j in direct_jobs] + list(plane_jobs.keys()) + other_tree
    direct_map = {j[0]: j for j in direct_jobs}
    job_net: Dict[str, str] = {}
    for jk in job_order:
        if jk in plane_jobs:
            job_net[jk] = plane_jobs[jk][0]
        elif jk in direct_map:
            job_net[jk] = direct_map[jk][1]
        else:
            job_net[jk] = jk
    net_to_jobs: Dict[str, List[str]] = defaultdict(list)
    for jk, nn in job_net.items():
        net_to_jobs[nn].append(jk)

    t_neg = time.perf_counter()
    rng = random.Random(cfg.seed)
    routed: Dict[str, Tuple[np.ndarray, np.ndarray, List[Tuple[List[int], List[int]]], List[int]]] = {}
    best_routed: Optional[Dict[str, Tuple[np.ndarray, np.ndarray, List[Tuple[List[int], List[int]]], List[int]]]] = None
    best_conflicts = 10**9 if job_order else 0
    solved_clean = (len(job_order) == 0)
    cancelled = False
    iters_run = 0
    plane_drop_misses: List[str] = []
    gnd_stitch: List[ViaPt] = []
    tracks: List[TrackSeg] = list(preseeded_tracks)
    vias: List[ViaPt] = list(preseeded_vias)
    widen_s = 0.0
    widened_cnt = 0
    straighten_s = 0.0
    straighten_stats: Dict[str, Any] = {"segs_before": len(tracks), "shortcuts": 0, "jog_pushes": 0, "segs_after": len(tracks)}

    with KernelHandle(
        eb.W, eb.H, L, eb.step_um, eb.clearance_um, eb.width_um,
        eb.via_od_um, eb.clearance_um, eb.static,
        via_drill_um=eb.via_drill_um, hole_to_hole_um=eb.hole_to_hole_um,
    ) as kh:
        seen_mask_buf = np.zeros(kh.M, dtype=np.uint8)

        def solve_one(jkey: str, present: float, hf: float, via_cost_now: float, use_phys: bool = True):
            if jkey in plane_jobs:
                pnet, smd_pads = plane_jobs[jkey]
                nid = eb.net_ids[pnet]
                peer_vias: List[int] = [
                    v for pjk in net_to_jobs[pnet] if pjk != jkey and pjk in routed for v in routed[pjk][3]
                ]
                own_v: List[int] = []
                seen_mask_buf.fill(0)
                paths, all_pts, all_ws = [], [], []
                for pk in smd_pads:
                    st_node, _ = eb.pin_nodes[pk]
                    if seen_mask_buf[st_node]:
                        continue
                    p, w, via_u = kh.route_plane_drop(
                        nid, st_node, 0, present, lcosts, min(16.0, via_cost_now),
                        np.asarray(peer_vias + own_v, np.int32), target_mask=seen_mask_buf,
                    )
                    if len(p) == 0:
                        return None
                    pl, wl = p.tolist(), w.tolist()
                    if len(pl) > 1:
                        paths.append((pl, wl))
                        all_pts.extend(pl)
                        all_ws.extend(wl)
                    for node in pl:
                        seen_mask_buf[node] = 1
                    if via_u >= 0:
                        own_v.append(via_u)
                        for li in range(L):
                            seen_mask_buf[li * N + via_u] = 1
                return (
                    np.asarray(all_pts + own_v, dtype=np.int32),
                    np.asarray(all_ws + [kh.K] * len(own_v), dtype=np.int32),
                    paths,
                    own_v,
                )

            if jkey in direct_map:
                _, nn, na, nb, bw, lmask, _, _ = direct_map[jkey]
                p, w = kh.route_branch(
                    eb.net_ids[nn], np.array([na], np.int32), nb, 0, bw, lmask,
                    present, lcosts, hf, via_cost_now, np.empty(0, np.int32),
                )
                return None if len(p) == 0 else (p, w, [(p.tolist(), w.tolist())], [])

            nid = eb.net_ids[jkey]
            seq = tree_seqs[jkey]
            bw, ww = _select_width_classes(eb, jkey, cfg.target_widths_mm, cfg.min_widths_mm)
            lock_ln = lookup_target_width(jkey, cfg.layer_locked_nets)
            lmask_net = (1 << eb.route_layers.index(lock_ln)) if (lock_ln is not None and lock_ln in eb.route_layers) else all_layers_mask
            sources = [eb.pin_nodes[seq[0]][0]]
            own_vias: List[int] = []
            paths, all_pts, all_ws = [], [], []
            pcost = get_phys_cost(jkey) if (cfg.use_physarum and use_phys) else None
            for pk in seq[1:]:
                goal = eb.pin_nodes[pk][0]
                if goal in sources:
                    continue
                p, w = kh.route_branch(
                    nid, np.asarray(sources, np.int32), goal, bw, ww, lmask_net,
                    present, lcosts, hf, via_cost_now, np.asarray(own_vias, np.int32),
                    turn_cost=cfg.turn_cost, phys_cost=pcost,
                )
                if len(p) == 0 and bw > 0:
                    p, w = kh.route_branch(
                        nid, np.asarray(sources, np.int32), goal, 0, ww, lmask_net,
                        present, lcosts, hf, via_cost_now, np.asarray(own_vias, np.int32),
                        turn_cost=cfg.turn_cost, phys_cost=pcost,
                    )
                if len(p) == 0 and lmask_net != all_layers_mask:
                    p, w = kh.route_branch(
                        nid, np.asarray(sources, np.int32), goal, 0, ww, all_layers_mask,
                        present, lcosts, hf, via_cost_now, np.asarray(own_vias, np.int32),
                        turn_cost=cfg.turn_cost, phys_cost=pcost,
                    )
                if len(p) == 0:
                    return None
                pl, wl = p.tolist(), w.tolist()
                sources.extend(pl)
                if len(pl) > 1:
                    paths.append((pl, wl))
                    all_pts.extend(pl)
                    all_ws.extend(wl)
                    for a, b_ in zip(pl, pl[1:]):
                        if (a // N) != (b_ // N):
                            own_vias.append(a % N)
            return (
                np.asarray(all_pts + own_vias, dtype=np.int32),
                np.asarray(all_ws + [kh.K] * len(own_vias), dtype=np.int32),
                paths,
                own_vias,
            )

        def unpaint_net_peers(jk: str) -> None:
            for pjk in net_to_jobs[job_net[jk]]:
                if pjk in routed:
                    kh.paint(routed[pjk][0], routed[pjk][1], -1)

        def paint_net_peers(jk: str) -> None:
            for pjk in net_to_jobs[job_net[jk]]:
                if pjk in routed:
                    kh.paint(routed[pjk][0], routed[pjk][1], +1)

        active = list(job_order)
        final_issues: Dict[str, int] = {}

        if job_order:
            for it in range(cfg.max_iters):
                if _is_cancelled(cancel_event):
                    cancelled = True
                    _emit_progress(on_progress, {"stage": "cancelled", "iter": it, "conflicts": best_conflicts})
                    break
                iters_run = it + 1
                force_reshuffle = (it >= 10 and len(active) == len(job_order) and best_conflicts <= 25)
                if it > 0:
                    rng.shuffle(active)
                present = min(220.0, 4.0 + 4.5 * it)
                hf_now = 1.62 if it < 4 else (1.42 if it < 16 else 1.22)
                via_cost_now = max(10.0, cfg.via_cost * 0.65) if (len(active) <= 4 and it >= 25) else cfg.via_cost
                for jk in active:
                    if _is_cancelled(cancel_event):
                        cancelled = True
                        break
                    if jk in plane_jobs:
                        if jk in routed:
                            kh.paint(routed[jk][0], routed[jk][1], -1)
                    else:
                        unpaint_net_peers(jk)
                    if (not force_reshuffle) and jk in routed and kh.conflicts(routed[jk][0], routed[jk][1], 0.0) == 0:
                        if jk in plane_jobs:
                            kh.paint(routed[jk][0], routed[jk][1], +1)
                        else:
                            paint_net_peers(jk)
                        continue
                    res = None
                    use_phys_now = (it < 28)
                    if it >= cfg.hard_iter:
                        res = solve_one(jk, 1e5, 1.22, via_cost_now, use_phys=use_phys_now)
                    if res is None:
                        res = solve_one(jk, present, hf_now, via_cost_now, use_phys=use_phys_now)
                    if res is None and jk in direct_map:
                        _, nn, na, nb, bw, _, _, _ = direct_map[jk]
                        p, w = kh.route_branch(
                            eb.net_ids[nn], np.array([na], np.int32), nb, 0, bw,
                            all_layers_mask, present, lcosts, 1.25, via_cost_now, np.empty(0, np.int32),
                        )
                        if len(p) > 0:
                            pl = p.tolist()
                            vs = [a % N for a, b_ in zip(pl, pl[1:]) if (a // N) != (b_ // N)]
                            res = (np.asarray(pl + vs, np.int32), np.asarray(w.tolist() + [kh.K] * len(vs), np.int32), [(pl, w.tolist())], vs)
                    if res is None:
                        if jk in plane_jobs:
                            if jk in routed:
                                kh.paint(routed[jk][0], routed[jk][1], +1)
                        else:
                            paint_net_peers(jk)
                        continue
                    routed[jk] = res
                    if jk in plane_jobs:
                        kh.paint(routed[jk][0], routed[jk][1], +1)
                    else:
                        paint_net_peers(jk)
                if cancelled:
                    break

                kh.decay(0.95)
                issues: Dict[str, int] = {}
                hist_inc = 0.85 + 0.08 * min(it, 15)
                for _nn, pjks in net_to_jobs.items():
                    for pjk in pjks:
                        if pjk in routed:
                            kh.paint(routed[pjk][0], routed[pjk][1], -1)
                    for pjk in pjks:
                        if pjk not in routed:
                            issues[pjk] = 100
                        else:
                            c = kh.conflicts(routed[pjk][0], routed[pjk][1], hist_inc)
                            if c > 0:
                                issues[pjk] = c
                    for pjk in pjks:
                        if pjk in routed:
                            kh.paint(routed[pjk][0], routed[pjk][1], +1)
                tot_c = sum(issues.values())
                final_issues = issues
                if tot_c < best_conflicts:
                    best_conflicts = tot_c
                    best_routed = dict(routed)
                _emit_progress(on_progress, {
                    "stage": "negotiate",
                    "iter": it,
                    "conflicts": tot_c,
                    "active_nets": len(issues),
                    "elapsed_s": round(time.perf_counter() - t_neg, 3),
                })
                if it < 5 or it % 5 == 0 or not issues:
                    print(
                        f"  [negotiate] iter={it:2d} t={time.perf_counter()-t_neg:5.2f}s conflicts={tot_c:4d} nets={len(issues):2d}",
                        file=sys.stderr,
                        flush=True,
                    )
                active = list(issues.keys())
                if not issues:
                    solved_clean = True
                    break
                if len(active) <= 12 and it >= 8 and (it % 5 == 0):
                    active = list(job_order)

            if solved_clean and not cancelled:
                kh.clear_history()
                for jk in job_order:
                    if _is_cancelled(cancel_event):
                        cancelled = True
                        break
                    old = routed[jk]
                    unpaint_net_peers(jk)
                    cand = solve_one(jk, 1e5, 1.08, cfg.via_cost)
                    if cand is not None and len(cand[3]) <= len(old[3]) and len(cand[0]) <= len(old[0]):
                        routed[jk] = cand
                    paint_net_peers(jk)
                best_routed = dict(routed)

        chosen_routed = best_routed if (not solved_clean and best_routed is not None) else routed

        for jk in job_order:
            if jk in plane_jobs and jk not in chosen_routed:
                plane_drop_misses.append(jk)
                failures.append(UnroutedNetFailure(
                    net_name=plane_jobs[jk][0],
                    failure_type="plane_drop_failed",
                    category="INTERRUPTED" if cancelled else "CONGESTION",
                    retryable=True,
                    permanent_blocker=False,
                    description=f"Plane-drop cluster {jk} could not find a legal via/path",
                ))
            elif jk not in chosen_routed or jk in final_issues:
                if not solved_clean:
                    nn = job_net[jk]
                    failures.append(UnroutedNetFailure(
                        net_name=nn,
                        failure_type="cancelled" if cancelled else "unresolved_conflict",
                        category="INTERRUPTED" if cancelled else "CONGESTION",
                        retryable=True,
                        permanent_blocker=False,
                        description=(
                            f"Routing cancelled before {jk} completed"
                            if cancelled
                            else f"Job {jk} finished with {final_issues.get(jk, 100)} conflict(s)"
                        ),
                    ))

        emitted_stubs: Set[str] = set()
        for jk, (_, _, paths, own_v) in chosen_routed.items():
            if jk in plane_jobs:
                nn, smd_pads = plane_jobs[jk]
                stub_w_mm = eb.width_um[0] / 1000.0
                stub_pks: Sequence[str] = smd_pads
            elif jk in direct_map:
                _, nn, _, _, bw, _, ka, kb = direct_map[jk]
                stub_w_mm = eb.width_um[bw] / 1000.0
                stub_pks = (ka, kb)
            else:
                nn = jk
                bw_st, _ = _select_width_classes(eb, nn, cfg.target_widths_mm, cfg.min_widths_mm)
                stub_w_mm = eb.width_um[bw_st] / 1000.0
                stub_pks = tree_seqs[jk]
            for pk in stub_pks:
                if pk not in emitted_stubs:
                    emitted_stubs.add(pk)
                    node, stub = eb.pin_nodes[pk]
                    if stub:
                        tracks.append((nn, node // N, stub_w_mm, stub[0], stub[1]))
            for pl, wl in paths:
                for (a, wa), (b_, wb) in zip(zip(pl, wl), zip(pl[1:], wl[1:])):
                    la, ax, ay = node_to_layer_xy(eb, a)
                    lb, bx, by = node_to_layer_xy(eb, b_)
                    if la == lb:
                        tracks.append((nn, la, eb.width_um[min(wa, wb)] / 1000.0, (ax, ay), (bx, by)))
            for vu in own_v:
                _, vx, vy = node_to_layer_xy(eb, vu)
                vias.append((nn, vx, vy))

    neg_s = time.perf_counter() - t_neg
    tracks = simplify_collinear_tracks(tracks, vias)

    if not cancelled:
        t_w = time.perf_counter()
        tracks, widened_cnt = widen_tracks_continuous(
            eb, tracks, vias, cfg.target_widths_mm, protect_nets=tuple(preseeded_set),
        )
        tracks = simplify_collinear_tracks(tracks, vias)
        widen_s = time.perf_counter() - t_w

        t_st = time.perf_counter()
        track_keepouts = _collect_track_keepouts(eb)
        if cfg.enforce_octilinear:
            tracks, _ = enforce_octilinear_tracks(eb, tracks, vias=vias, rule_polys=track_keepouts)
        if cfg.straighten_octilinear:
            tracks, straighten_stats = straighten_octilinear_chains(
                eb, tracks, vias, track_keepouts, max_passes=3, preseed_donor_nets=tuple(preseeded_set),
            )
            tracks = simplify_collinear_tracks(tracks, vias)
            if cfg.enforce_octilinear:
                tracks, _ = enforce_octilinear_tracks(eb, tracks, vias=vias, rule_polys=track_keepouts)
        straighten_s = time.perf_counter() - t_st

        # Place GND stitching vias against FINAL widened + straightened copper (never stale negotiate kh!)
        gnd_net_id = next((nid for nm, nid in eb.net_ids.items() if is_ground_net(nm)), 0)
        if gnd_net_id > 0 and any(is_ground_net(pn) for pn in eb.pour_nets):
            with rebuild_kh_with_copper(eb, tracks, vias) as kh_stitch:
                gnd_stitch = place_gnd_stitching_vias(
                    eb, kh_stitch, gnd_net_id, vias, existing_tracks=tracks, pitch_mm=2.8 if L == 2 else 3.2,
                )
            vias.extend(gnd_stitch)

    non_oct_segs, max_ang_err_deg = audit_octilinear_angles(tracks)
    return InMemRouteResult(
        tracks=tracks,
        vias=vias,
        route_layers=list(eb.route_layers),
        via_od_mm=eb.via_od_um / 1000.0,
        via_drill_mm=eb.via_drill_um / 1000.0,
        converged=(solved_clean and not cancelled),
        cancelled=cancelled,
        iterations=iters_run,
        remaining_conflicts=0 if solved_clean else int(best_conflicts),
        unrouted_net_failures=failures,
        physarum_backend=phys_guide.backend if phys_guide is not None else "off",
        physarum_fallback_reason=phys_guide.fallback_reason if phys_guide is not None else None,
        timing_seconds={
            "physarum": round((phys_guide.runtime_ms / 1000.0) if phys_guide is not None else 0.0, 3),
            "negotiate": round(neg_s, 3),
            "widen": round(widen_s, 3),
            "straighten": round(straighten_s, 3),
        },
        octilinear_stats={
            **straighten_stats,
            "non_oct_segments": non_oct_segs,
            "max_angle_error_deg": round(max_ang_err_deg, 4),
            "gnd_stitch_vias": len(gnd_stitch),
            "widened_segments": widened_cnt,
        },
        plane_drop_misses=plane_drop_misses,
    )


def route_board(
    in_project_or_pcb: Path,
    out_dir: Path,
    donor_pcb: Optional[Path] = None,
    cfg: Optional[RouteConfig] = None,
    *,
    on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
    cancel_event: Optional[Any] = None,
) -> Dict:
    """Full end-to-end C-accelerated negotiated routing pipeline on a disposable copy."""
    cfg = (cfg or RouteConfig()).validate()
    t0 = time.perf_counter()
    in_path = Path(in_project_or_pcb).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    proj_dir = out_dir / "project"
    if proj_dir.is_symlink():
        raise ValueError(f"Refusing to remove symlink directory: {proj_dir}")
    if proj_dir.exists():
        shutil.rmtree(proj_dir)

    if in_path.is_dir():
        shutil.copytree(in_path, proj_dir)
        pcbs = sorted(proj_dir.glob("*.kicad_pcb"))
        if len(pcbs) != 1:
            raise ValueError(f"Expected 1 .kicad_pcb in {proj_dir}, got {pcbs}")
        pcb_path = pcbs[0]
    else:
        pcb_path = copy_kicad_sidecars(
            in_path,
            proj_dir,
            copy_pcb=True,
            include_schematic=True,
            include_fab=True,
            include_shapes=True,
        )
    if (proj_dir / "SHA256SUMS").exists():
        (proj_dir / "SHA256SUMS").unlink()

    restored_zones = 0
    if donor_pcb is not None:
        restored_zones = restore_donor_copper_zones(pcb_path, Path(donor_pcb).resolve())

    t_ext = time.perf_counter()
    eb = extract_board(
        pcb_path,
        step_um=cfg.step_um,
        via_od_override_um=cfg.via_od_override_um,
        via_drill_override_um=cfg.via_drill_override_um,
        dedicated_plane_layers=cfg.dedicated_plane_layers,
    )
    ext_s = time.perf_counter() - t_ext
    L = len(eb.route_layers)
    lcosts = default_layer_costs(L, cfg)
    known_nets = set(eb.net_ids.keys())

    print(
        f"[route] extracted {pcb_path.name} ({eb.copper_count}L, route={eb.route_layers}, "
        f"grid={eb.W}x{eb.H}@{eb.step_um}um, planes={eb.plane_nets}, pours={sorted(eb.pour_nets)}) in {ext_s:.2f}s",
        file=sys.stderr,
        flush=True,
    )

    preseeded_tracks: List[TrackSeg] = []
    preseeded_vias: List[ViaPt] = []
    preseeded_net_names: Set[str] = set()

    if cfg.lock_existing_copper:
        ex_tr, ex_v, ex_nets = extract_existing_copper(pcb_path, eb)
        if ex_tr or ex_v:
            preseeded_tracks.extend(ex_tr)
            preseeded_vias.extend(ex_v)
            preseeded_net_names.update(ex_nets)
            stamp_copper_into_static(eb, eb.static, ex_tr, ex_v, cushion_mm=DEFAULT_MARGINS.raster_cushion_mm)
            print(f"[route] locked {len(ex_tr)} existing track(s) and {len(ex_v)} via(s)", file=sys.stderr, flush=True)

    if donor_pcb is not None and cfg.preseed_donor_nets:
        d_tr, d_v, d_nets = _extract_donor_preseed(Path(donor_pcb), pcb_path, eb, cfg)
        if d_tr or d_v:
            preseeded_tracks.extend(d_tr)
            preseeded_vias.extend(d_v)
            preseeded_net_names.update(d_nets)
            stamp_copper_into_static(eb, eb.static, d_tr, d_v, cushion_mm=0.004)
            print(
                f"[route] preseeded {len(d_tr)} donor segment(s) and {len(d_v)} via(s) across {sorted(d_nets)}",
                file=sys.stderr,
                flush=True,
            )

    inmem_res = route_inmem(
        eb,
        cfg,
        preseeded_tracks=preseeded_tracks,
        preseeded_vias=preseeded_vias,
        preseeded_net_names=preseeded_net_names,
        on_progress=on_progress,
        cancel_event=cancel_event,
    )
    tracks = list(inmem_res.tracks)
    vias = list(inmem_res.vias)

    if inmem_res.physarum_backend != "off":
        print(
            f"[slime] physarum ({inmem_res.physarum_backend}): "
            f"{inmem_res.timing_seconds['physarum'] * 1000.0:.1f} ms"
            + (f" (fallback: {inmem_res.physarum_fallback_reason})" if inmem_res.physarum_fallback_reason else ""),
            file=sys.stderr,
            flush=True,
        )

    t_emit = time.perf_counter()
    do_drc = bool(cfg.run_drc and not inmem_res.cancelled)
    drc_receipt = emit_and_refill_kicad(eb, tracks, vias, out_dir, double_refill=False, run_drc=do_drc)
    self_heal_stats: Dict[str, int] = {
        "stage1a": 0,
        "stage1b": 0,
        "stage2_astar": 0,
        "stage2_local_bfs": 0,
        "stage3_healed": 0,
        "stage3_nets_rerouted": 0,
        "starved_thermals_healed": 0,
    }

    if do_drc:
        k = pcbnew()
        track_keepouts = _collect_track_keepouts(eb)
        dynamic_via_nodes: Dict[Tuple[str, float, float], int] = {}
        protected_ripup_nets: Set[str] = set(eb.pour_nets) | set(eb.plane_nets.keys()) | set(preseeded_net_names)
        for _dname, ka, _kb, _w in cfg.direct_returns:
            if ka in eb.pads and eb.pads[ka].net:
                protected_ripup_nets.add(eb.pads[ka].net)
        for nn in known_nets:
            if (cfg.ignore_nets and _net_in_filter(nn, cfg.ignore_nets)) or (
                cfg.include_nets is not None and not _net_in_filter(nn, cfg.include_nets)
            ):
                protected_ripup_nets.add(nn)

        kh = rebuild_kh_with_copper(eb, tracks, vias)
        try:
            kh_stale = False
            for _clean_it in range(10):
                if drc_receipt["violations"] == 0 and drc_receipt["unconnected"] == 0:
                    break
                if kh_stale:
                    kh.close()
                    kh = rebuild_kh_with_copper(eb, tracks, vias)
                    dynamic_via_nodes.clear()
                    kh_stale = False

                dr_json = out_dir / "drc-readonly.json"
                dr_now = json.loads(dr_json.read_bytes()) if dr_json.is_file() else {}
                changed = False
                tracks_modified = False

                vias, n_pruned = prune_dangling_vias(
                    dr_now, vias, known_nets, eb=eb, kh=kh, dynamic_via_nodes=dynamic_via_nodes,
                )
                if n_pruned:
                    print(f"  [prune] removed {n_pruned} dangling stitch via(s)", file=sys.stderr, flush=True)
                    changed = True

                tracks, snapped = snap_tracks_to_via_centers(dr_now, tracks, vias, eb, known_nets)
                if snapped:
                    changed = True
                    tracks_modified = True

                open_pour_nets = sorted({
                    nm for item in dr_now.get("unconnected_items", [])
                    for it_o in item.get("items", [])
                    for nm in [match_known_net(it_o.get("description", ""), known_nets)]
                    if nm and nm in eb.pour_nets and nm in eb.net_ids
                })
                b_ref: Any = None
                exact_checker: Optional[ExactViaChecker] = None
                pour_bridged = False
                bridge_round_stats: Dict[str, int] = {}
                if open_pour_nets:
                    b_ref = k.LoadBoard(str(eb.pcb_path))
                    exact_checker = ExactViaChecker(b_ref, eb)
                    for net_nm in open_pour_nets:
                        n_before = len(tracks)
                        bridged = bridge_net_components(
                            b_ref,
                            eb,
                            kh,
                            net_nm,
                            lcosts=lcosts,
                            via_cost=cfg.via_cost,
                            emit_seg=lambda la, u_pt, v_pt, w_mm, _nn=net_nm: tracks.append((_nn, la, w_mm, u_pt, v_pt)),
                            emit_via=lambda vx, vy, _nn=net_nm: vias.append((_nn, vx, vy)),
                            vias=vias,
                            dynamic_via_nodes=dynamic_via_nodes,
                            exact_via_checker=exact_checker,
                            probe_step_mm=0.05,
                            hf=1.18,
                            max_main_pts=400,
                            max_sub_pts=40,
                            max_targets=12,
                            use_local_bfs=cfg.self_heal,
                            stats=bridge_round_stats,
                        )
                        if bridged:
                            pour_bridged = True
                            changed = True
                            if len(tracks) != n_before:
                                tracks_modified = True
                    for sk in ("stage1a", "stage1b", "stage2_astar", "stage2_local_bfs"):
                        self_heal_stats[sk] += bridge_round_stats.get(sk, 0)
                    if pour_bridged:
                        print(
                            f"  [self-heal:S1/S2] bridged pour island(s): "
                            f"S1a={bridge_round_stats.get('stage1a', 0)} "
                            f"S1b={bridge_round_stats.get('stage1b', 0)} "
                            f"S2_astar={bridge_round_stats.get('stage2_astar', 0)} "
                            f"S2_local={bridge_round_stats.get('stage2_local_bfs', 0)} "
                            f"left={bridge_round_stats.get('unhealed', 0)}",
                            file=sys.stderr,
                            flush=True,
                        )

                # Stage 3: Targeted Rip-Up & Heal when Stages 1+2 leave trapped pour islands
                if cfg.self_heal and open_pour_nets and not pour_bridged:
                    if b_ref is None:
                        b_ref = k.LoadBoard(str(eb.pcb_path))
                    s3_stats: Dict[str, int] = {}
                    if _ripup_and_heal_trapped_islands(
                        b_ref,
                        eb,
                        open_pour_nets,
                        tracks,
                        vias,
                        cfg=cfg,
                        lcosts=lcosts,
                        track_keepouts=track_keepouts,
                        protected_nets=protected_ripup_nets,
                        max_islands=16,
                        stats=s3_stats,
                    ):
                        self_heal_stats["stage3_healed"] += s3_stats.get("stage3_healed", 0)
                        self_heal_stats["stage3_nets_rerouted"] += s3_stats.get("stage3_nets_rerouted", 0)
                        changed = True
                        tracks_modified = True
                        kh_stale = True

                if dr_now.get("unconnected_items") and not kh_stale:
                    if exact_checker is None:
                        b_ref = k.LoadBoard(str(eb.pcb_path))
                        exact_checker = ExactViaChecker(b_ref, eb)
                    if _repair_non_pour_opens(
                        dr_now, eb, kh, known_nets, tracks, vias, dynamic_via_nodes, lcosts, cfg.via_cost,
                        exact_via_checker=exact_checker,
                    ):
                        changed = True
                        tracks_modified = True

                # Stage 4: Heal starved_thermal SMD pads on pour nets before refill
                if cfg.heal_starved_thermals and drc_receipt["violation_types"].get("starved_thermal", 0) > 0:
                    n_therm = heal_starved_thermals(eb.pcb_path, dr_now, eb.pour_nets)
                    if n_therm > 0:
                        self_heal_stats["starved_thermals_healed"] += n_therm
                        print(
                            f"  [self-heal:S4] converted {n_therm} starved_thermal SMD pad(s) to full zone connect",
                            file=sys.stderr,
                            flush=True,
                        )
                        changed = True

                if not changed:
                    break
                if tracks_modified and cfg.enforce_octilinear:
                    tracks, _ = enforce_octilinear_tracks(eb, tracks, vias=vias, rule_polys=track_keepouts)
                tracks = simplify_collinear_tracks(tracks, vias)
                drc_receipt = emit_and_refill_kicad(eb, tracks, vias, out_dir, double_refill=False, run_drc=True)

            if not cfg.fast_mode:
                drc_receipt = emit_and_refill_kicad(eb, tracks, vias, out_dir, double_refill=True, run_drc=True)
            for _post_it in range(3):
                if (
                    drc_receipt["violation_types"].get("via_dangling", 0) == 0
                    and drc_receipt["violation_types"].get("track_not_centered_on_via", 0) == 0
                    and (not cfg.heal_starved_thermals or drc_receipt["violation_types"].get("starved_thermal", 0) == 0)
                ):
                    break
                dr_post = json.loads((out_dir / "drc-readonly.json").read_bytes())
                vias, n_pruned = prune_dangling_vias(
                    dr_post, vias, known_nets, eb=eb, kh=kh, dynamic_via_nodes=dynamic_via_nodes,
                )
                tracks, snapped = snap_tracks_to_via_centers(dr_post, tracks, vias, eb, known_nets)
                n_therm = 0
                if cfg.heal_starved_thermals and drc_receipt["violation_types"].get("starved_thermal", 0) > 0:
                    n_therm = heal_starved_thermals(eb.pcb_path, dr_post, eb.pour_nets)
                    if n_therm > 0:
                        self_heal_stats["starved_thermals_healed"] += n_therm
                        print(
                            f"  [self-heal:S4] converted {n_therm} starved_thermal SMD pad(s) to full zone connect",
                            file=sys.stderr,
                            flush=True,
                        )
                if not (n_pruned or snapped or n_therm):
                    break
                if snapped and cfg.enforce_octilinear:
                    tracks, _ = enforce_octilinear_tracks(eb, tracks, vias=vias, rule_polys=track_keepouts)
                tracks = simplify_collinear_tracks(tracks, vias)
                drc_receipt = emit_and_refill_kicad(eb, tracks, vias, out_dir, double_refill=not cfg.fast_mode, run_drc=True)
        finally:
            kh.close()

    emit_s = time.perf_counter() - t_emit
    non_oct_segs, max_ang_err_deg = audit_octilinear_angles(tracks)

    len_by_layer: Dict[str, float] = defaultdict(float)
    len_by_net: Dict[str, float] = defaultdict(float)
    for nn, li, _, u, v in tracks:
        d = math.dist(u, v)
        len_by_layer[eb.route_layers[li]] += d
        len_by_net[nn] += d

    total_s = time.perf_counter() - t0
    neg_s = inmem_res.timing_seconds.get("negotiate", 0.0)
    widen_s = inmem_res.timing_seconds.get("widen", 0.0)
    summary = {
        "board": pcb_path.name,
        "routed_pcb": str(pcb_path),
        "copper_layers": eb.copper_count,
        "route_layers": eb.route_layers,
        "restored_donor_zones": restored_zones,
        "physarum_backend": None if inmem_res.physarum_backend == "off" else inmem_res.physarum_backend,
        "physarum_fallback_reason": inmem_res.physarum_fallback_reason,
        "physarum_ms": round(inmem_res.timing_seconds.get("physarum", 0.0) * 1000.0, 2),
        "grid_solved_clean": inmem_res.converged,
        "cancelled": inmem_res.cancelled,
        "grid_final_conflicts": inmem_res.remaining_conflicts,
        "negotiate_iters": inmem_res.iterations,
        "plane_drop_misses": inmem_res.plane_drop_misses,
        "unrouted_net_failures": [f.to_dict() for f in inmem_res.unrouted_net_failures],
        "gnd_stitch_vias": int(inmem_res.octilinear_stats.get("gnd_stitch_vias", 0)),
        "widened_segments": int(inmem_res.octilinear_stats.get("widened_segments", 0)),
        "straighten_stats": inmem_res.octilinear_stats,
        "self_heal_stats": self_heal_stats,
        "non_oct_segments": non_oct_segs,
        "max_angle_error_deg": round(max_ang_err_deg, 4),
        "total_track_length_mm": round(sum(len_by_layer.values()), 3),
        "length_by_layer_mm": {k_: round(v_, 3) for k_, v_ in sorted(len_by_layer.items())},
        "target_net_lengths_mm": {nn: round(len_by_net.get(nn, 0.0), 3) for nn in sorted(cfg.target_widths_mm)},
        "timing_seconds": {
            "extract": round(ext_s, 2),
            "physarum": round(inmem_res.timing_seconds.get("physarum", 0.0), 2),
            "negotiate": round(neg_s, 2),
            "widen": round(widen_s, 2),
            "straighten": round(inmem_res.timing_seconds.get("straighten", 0.0), 2),
            "negotiate_and_widen": round(neg_s + widen_s, 2),
            "emit_and_drc": round(emit_s, 2),
            "total": round(total_s, 2),
        },
        "drc": drc_receipt,
    }
    atomic_write_json(out_dir / "route-summary.json", summary, indent=2, sort_keys=True)
    print(
        f"[route] DONE in {total_s:.1f}s | tracks={drc_receipt['emitted_tracks']} vias={drc_receipt['emitted_vias']} "
        f"len={summary['total_track_length_mm']}mm | DRC viol={drc_receipt['violations']} "
        f"opens={drc_receipt['unconnected']} parity={drc_receipt['schematic_parity']}"
        + (" [DRC skipped]" if drc_receipt.get("drc_skipped") else "")
        + (" [CANCELLED]" if inmem_res.cancelled else ""),
        file=sys.stderr,
        flush=True,
    )
    return summary
