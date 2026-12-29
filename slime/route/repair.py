"""Post-widen connected-component pour bridger & DRC finisher (`python -B -m slime.route.repair <pcb> <out_dir>`).

Reads an already-routed KiCad 10 board (0 violations, small count of post-widen pour/plane opens),
reconstructs exact obstacle occupancy from the ACTUAL widened tracks + vias on disk, finds exact
disconnected multi-layer copper components via Union-Find, drops legal stitching vias or routes
strict conflict-free C A* bridges between disconnected components, prunes any dangling stitch vias,
and runs canonical `--refill-zones --save-board` + read-only DRC to confirm 0/0/0/0!
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Dict, List, Set, Tuple

import numpy as np
import pcbnew as k
import shapely as sh

from slime.route.extract import NM, extract_board
from slime.route.solver import KernelHandle, _node_to_layer_xy, simplify_collinear_tracks


def _run_drc(pcb_path: Path, out_json: Path, refill: bool) -> Dict:
    cmd = [
        "kicad-cli", "pcb", "drc", "--all-track-errors", "--severity-all",
        "--schematic-parity", "--format", "json", "-o", str(out_json),
    ]
    if refill:
        cmd.extend(["--refill-zones", "--save-board"])
    cmd.append(str(pcb_path))
    subprocess.run(cmd, cwd=pcb_path.parent, check=True, capture_output=True, text=True, timeout=120)
    return json.loads(out_json.read_bytes())


def repair_board_opens(pcb_path: Path, out_dir: Path, step_um: int = 70, max_rounds: int = 4) -> Dict:
    """Close remaining post-widen pour/plane opens on `pcb_path` strictly conflict-free."""
    k.SwigPyIterator.next = k.SwigPyIterator.__next__
    pcb_path = pcb_path.resolve()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    dr = _run_drc(pcb_path, out_dir / "drc-readonly.json", refill=False)
    if len(dr.get("violations", [])) == 0 and len(dr.get("unconnected_items", [])) == 0:
        return dr

    b0 = k.LoadBoard(str(pcb_path))
    via_od_um = 400 if b0.GetCopperLayerCount() <= 2 else 450
    via_drill_um = 200 if b0.GetCopperLayerCount() <= 2 else 150
    eb = extract_board(pcb_path, step_um=step_um, via_od_override_um=via_od_um, via_drill_override_um=via_drill_um)
    L = len(eb.route_layers)
    N = eb.W * eb.H
    step_mm = eb.step_um / 1000.0
    all_mask = (1 << L) - 1
    lcosts = [0.0, 0.25] if L == 2 else [0.0, 0.08, 0.50, 0.05]
    lid_to_ridx = {klid: idx for idx, klid in enumerate(eb.route_layer_ids)}

    # Stamp ALL existing tracks (at their ACTUAL widened widths!) and existing vias into static as net-owned obstacles!
    from slime.route.extract import _rasterize_geom
    clr_mm = eb.clearance_um / 1000.0
    via_od_mm = eb.via_od_um / 1000.0
    via_drill_mm = eb.via_drill_um / 1000.0
    h2h_mm = eb.hole_to_hole_um / 1000.0
    pad_q = 0.012

    existing_vias: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    for tr in b0.GetTracks():
        nn = tr.GetNetname()
        nid = eb.net_ids.get(nn, -1)
        if tr.Type() == k.PCB_TRACE_T:
            t = k.Cast_to_PCB_TRACK(tr)
            klid = t.GetLayer()
            if klid not in lid_to_ridx:
                continue
            rli = lid_to_ridx[klid]
            seg = sh.LineString([(t.GetStart().x / NM, t.GetStart().y / NM), (t.GetEnd().x / NM, t.GetEnd().y / NM)])
            tw = t.GetWidth() / NM
            for wi, w_um in enumerate(eb.width_um):
                m = _rasterize_geom(seg.buffer(tw / 2.0 + clr_mm + w_um / 2000.0 + pad_q, quad_segs=8), eb.x0_mm, eb.y0_mm, step_mm, eb.W, eb.H)
                cur = eb.static[wi, rli, m]
                eb.static[wi, rli, m] = np.where((cur == 0) | (cur == nid), nid, -1) if nid > 0 else -1
            vm = _rasterize_geom(seg.buffer(tw / 2.0 + clr_mm + via_od_mm / 2.0 + pad_q, quad_segs=8), eb.x0_mm, eb.y0_mm, step_mm, eb.W, eb.H)
            cur_v = eb.static[len(eb.width_um), 0, vm]
            eb.static[len(eb.width_um), 0, vm] = np.where((cur_v == 0) | (cur_v == nid), nid, -1) if nid > 0 else -1
        elif tr.Type() == k.PCB_VIA_T:
            v = k.Cast_to_PCB_VIA(tr)
            vx, vy = v.GetPosition().x / NM, v.GetPosition().y / NM
            existing_vias[nn].append((vx, vy))
            pt = sh.Point(vx, vy)
            for wi, w_um in enumerate(eb.width_um):
                m = _rasterize_geom(pt.buffer(via_od_mm / 2.0 + clr_mm + w_um / 2000.0 + pad_q, quad_segs=10), eb.x0_mm, eb.y0_mm, step_mm, eb.W, eb.H)
                for rli in range(L):
                    cur = eb.static[wi, rli, m]
                    eb.static[wi, rli, m] = np.where((cur == 0) | (cur == nid), nid, -1) if nid > 0 else -1
            vrad = max(via_od_mm + clr_mm, via_drill_mm + h2h_mm) + pad_q
            vm = _rasterize_geom(pt.buffer(vrad, quad_segs=10), eb.x0_mm, eb.y0_mm, step_mm, eb.W, eb.H)
            eb.static[len(eb.width_um), 0, vm] = -1

    kh = KernelHandle(
        eb.W, eb.H, L, eb.step_um, eb.clearance_um, eb.width_um,
        eb.via_od_um, eb.clearance_um, eb.static,
        via_drill_um=eb.via_drill_um, hole_to_hole_um=eb.hole_to_hole_um,
    )

    try:
        for rnd in range(max_rounds):
            opens = dr.get("unconnected_items", [])
            viols = dr.get("violations", [])
            if not opens and not viols:
                break

            b = k.LoadBoard(str(pcb_path))
            net_by_name = {b.FindNet(i).GetNetname(): b.FindNet(i) for i in range(b.GetNetCount()) if b.FindNet(i)}
            added_any = False

            # Prune any dangling vias first
            bad_v = set()
            for v in viols:
                if v.get("type") == "via_dangling":
                    for it_o in v.get("items", []):
                        pos = it_o.get("pos", {})
                        if "x" in pos:
                            bad_v.add((round(pos["x"], 3), round(pos["y"], 3)))
            if bad_v:
                for tr in list(b.GetTracks()):
                    if tr.Type() == k.PCB_VIA_T:
                        p_ = tr.GetPosition()
                        if (round(p_.x / NM, 3), round(p_.y / NM, 3)) in bad_v:
                            b.Delete(tr)
                            added_any = True

            # Identify all nets with unconnected items
            open_nets = set()
            for item in opens:
                for it_o in item.get("items", []):
                    m = re.search(r"\[([^\]]+)\]", it_o.get("description", ""))
                    if m and m.group(1) in eb.net_ids:
                        open_nets.add(m.group(1))

            for net_nm in sorted(open_nets):
                nid = eb.net_ids[net_nm]
                # Build exact multi-layer connected components of `net_nm` from live `b`!
                cu_items: List[Tuple[int, sh.Geometry]] = []
                for z in b.Zones():
                    if z.GetIsRuleArea() or z.GetNetname() != net_nm:
                        continue
                    for klid in z.GetLayerSet().Seq():
                        ps = z.GetFilledPolysList(klid)
                        for oi in range(ps.OutlineCount()):
                            lp = ps.Outline(oi)
                            pts = [(lp.CPoint(j).x / NM, lp.CPoint(j).y / NM) for j in range(lp.PointCount())]
                            if len(pts) < 3:
                                continue
                            hp = []
                            for hi in range(ps.HoleCount(oi)):
                                hl = ps.Hole(oi, hi)
                                hpts = [(hl.CPoint(j).x / NM, hl.CPoint(j).y / NM) for j in range(hl.PointCount())]
                                if len(hpts) >= 3:
                                    hp.append(hpts)
                            poly = sh.Polygon(pts, hp).buffer(0)
                            if not poly.is_empty:
                                cu_items.append((klid, poly))
                for tr_k in b.GetTracks():
                    if tr_k.GetNetname() != net_nm or tr_k.Type() != k.PCB_TRACE_T:
                        continue
                    s_t = k.Cast_to_PCB_TRACK(tr_k)
                    g = sh.LineString([(s_t.GetStart().x / NM, s_t.GetStart().y / NM), (s_t.GetEnd().x / NM, s_t.GetEnd().y / NM)]).buffer(s_t.GetWidth() / (2.0 * NM))
                    cu_items.append((s_t.GetLayer(), g))
                for pinfo in eb.pads.values():
                    if pinfo.net != net_nm:
                        continue
                    for rli, pg in pinfo.cu_polys.items():
                        cu_items.append((eb.route_layer_ids[rli], pg))

                barrels: List[sh.Geometry] = []
                for tr_k in b.GetTracks():
                    if tr_k.GetNetname() == net_nm and tr_k.Type() == k.PCB_VIA_T:
                        p_ = tr_k.GetPosition()
                        barrels.append(sh.Point(p_.x / NM, p_.y / NM).buffer(via_od_mm / 2.0))
                for pinfo in eb.pads.values():
                    if pinfo.net == net_nm and pinfo.is_pth:
                        barrels.append(sh.Point(pinfo.xy_mm).buffer(0.25))

                ncu = len(cu_items)
                if ncu < 2:
                    continue
                par = list(range(ncu))
                def uf_f(a: int) -> int:
                    while par[a] != a:
                        par[a] = par[par[a]]
                        a = par[a]
                    return a
                def uf_u(a: int, c: int):
                    ra, rc = uf_f(a), uf_f(c)
                    if ra != rc:
                        par[ra] = rc
                by_l = defaultdict(list)
                for idx_c, (klid, _) in enumerate(cu_items):
                    by_l[klid].append(idx_c)
                for klid, idxs in by_l.items():
                    gl = [cu_items[i][1] for i in idxs]
                    trl = sh.STRtree(gl)
                    for ai, bi in trl.query(gl, predicate="intersects").T:
                        if ai < bi:
                            uf_u(idxs[ai], idxs[bi])
                tr_all = sh.STRtree([x[1] for x in cu_items])
                for bg in barrels:
                    hs = tr_all.query(bg, predicate="intersects")
                    if len(hs) >= 2:
                        h0 = int(hs[0])
                        for hk in hs[1:]:
                            uf_u(h0, int(hk))
                comps = defaultdict(list)
                for idx_c in range(ncu):
                    comps[uf_f(idx_c)].append(idx_c)
                comp_list = sorted(comps.values(), key=lambda c_ids: -sum(cu_items[i][1].area for i in c_ids))
                if len(comp_list) < 2:
                    continue

                print(f"  [post-repair r{rnd}] net={net_nm}: {len(comp_list)} copper components -> bridging...", flush=True)
                avail_v = kh.available(nid, kh.K).reshape(eb.H, eb.W)
                avail_t = kh.available(nid, 0)
                main_comp = comp_list[0]
                main_geom = sh.unary_union([cu_items[i][1] for i in main_comp])

                def sample_nodes(c_ids: List[int], limit: int = 320) -> List[Tuple[int, List[Tuple[float, float]]]]:
                    res_n = []
                    c_u = sh.unary_union([cu_items[i][1] for i in c_ids])
                    # Put diverse interior points across ALL layers of c_ids FIRST (so a boxed-in F.Cu pad never hides an open B.Cu pour!),
                    # and also append real pad pin_nodes with stubs!
                    for ci in c_ids:
                        klid, g = cu_items[ci]
                        if klid not in lid_to_ridx:
                            continue
                        rli = lid_to_ridx[klid]
                        bx0, by0, bx1, by1 = g.bounds
                        ix0 = max(1, int(math.floor((bx0 - eb.x0_mm) / step_mm)))
                        iy0 = max(1, int(math.floor((by0 - eb.y0_mm) / step_mm)))
                        ix1 = min(eb.W - 1, int(math.ceil((bx1 - eb.x0_mm) / step_mm)) + 1)
                        iy1 = min(eb.H - 1, int(math.ceil((by1 - eb.y0_mm) / step_mm)) + 1)
                        if ix0 >= ix1 or iy0 >= iy1:
                            continue
                        ys_t, xs_t = np.nonzero(avail_t[rli * N : (rli + 1) * N].reshape(eb.H, eb.W)[iy0:iy1, ix0:ix1])
                        if not len(xs_t):
                            continue
                        stride = max(1, len(xs_t) // 24)
                        xs_s, ys_s = xs_t[::stride], ys_t[::stride]
                        cx_t = eb.x0_mm + (ix0 + xs_s) * step_mm
                        cy_t = eb.y0_mm + (iy0 + ys_s) * step_mm
                        for h in np.flatnonzero(sh.contains_xy(g, cx_t, cy_t)):
                            res_n.append((rli * N + int(iy0 + ys_s[h]) * eb.W + int(ix0 + xs_s[h]), []))
                            if len(res_n) >= limit:
                                return res_n
                    for pk in eb.net_pads.get(net_nm, ()):
                        if pk in eb.pin_nodes and any(c_u.intersects(pg) for pg in eb.pads[pk].cu_polys.values()):
                            nd, st = eb.pin_nodes[pk]
                            if avail_t[nd]:
                                res_n.append((nd, st))
                    return res_n

                main_pairs = sample_nodes(main_comp, limit=480)
                main_nodes = [nd for nd, _ in main_pairs]

                def add_seg(rli: int, u_pt: Tuple[float, float], v_pt: Tuple[float, float]):
                    if math.dist(u_pt, v_pt) < 1e-5:
                        return
                    seg = k.PCB_TRACK(b)
                    seg.SetStart(k.VECTOR2I(round(u_pt[0] * NM), round(u_pt[1] * NM)))
                    seg.SetEnd(k.VECTOR2I(round(v_pt[0] * NM), round(v_pt[1] * NM)))
                    seg.SetWidth(eb.width_um[0] * 1000)
                    seg.SetLayer(eb.route_layer_ids[rli])
                    seg.SetNet(net_by_name[net_nm])
                    b.Add(seg)

                def add_via(vx: float, vy: float):
                    v = k.PCB_VIA(b)
                    v.SetPosition(k.VECTOR2I(round(vx * NM), round(vy * NM)))
                    v.SetWidth(k.F_Cu, eb.via_od_um * 1000)
                    v.SetDrill(eb.via_drill_um * 1000)
                    v.SetViaType(k.VIATYPE_THROUGH)
                    v.SetLayerPair(k.F_Cu, k.B_Cu)
                    v.SetNet(net_by_name[net_nm])
                    b.Add(v)

                for sub_comp in comp_list[1:]:
                    sub_geom = sh.unary_union([cu_items[i][1] for i in sub_comp])
                    # 1. Try single vertical stitching via in XY overlap with main_geom (both grid & fine 0.05mm exact continuous check!)
                    ov = sub_geom.intersection(main_geom)
                    done_sub = False
                    if not ov.is_empty:
                        bx0, by0, bx1, by1 = ov.bounds
                        ix0 = max(1, int(math.floor((bx0 - eb.x0_mm) / step_mm)))
                        iy0 = max(1, int(math.floor((by0 - eb.y0_mm) / step_mm)))
                        ix1 = min(eb.W - 1, int(math.ceil((bx1 - eb.x0_mm) / step_mm)) + 1)
                        iy1 = min(eb.H - 1, int(math.ceil((by1 - eb.y0_mm) / step_mm)) + 1)
                        if ix0 < ix1 and iy0 < iy1:
                            ys_i, xs_i = np.nonzero(avail_v[iy0:iy1, ix0:ix1])
                            if len(xs_i):
                                cx_v = eb.x0_mm + (ix0 + xs_i) * step_mm
                                cy_v = eb.y0_mm + (iy0 + ys_i) * step_mm
                                ht = np.flatnonzero(sh.contains_xy(ov, cx_v, cy_v))
                                if len(ht):
                                    cen = ov.representative_point()
                                    bh = min(ht, key=lambda h: (cx_v[h] - cen.x) ** 2 + (cy_v[h] - cen.y) ** 2)
                                    vx, vy = round(float(cx_v[bh]), 6), round(float(cy_v[bh]), 6)
                                    add_via(vx, vy)
                                    u = int(iy0 + ys_i[bh]) * eb.W + int(ix0 + xs_i[bh])
                                    kh.paint(np.array([u], dtype=np.int32), np.array([kh.K], dtype=np.int32), +1)
                                    avail_v = kh.available(nid, kh.K).reshape(eb.H, eb.W)
                                    added_any = True
                                    done_sub = True
                    # 1b. Exact continuous 0.05 mm probe inside ov (zero raster quantization loss for tight 0.8mm islands!)
                    if (not done_sub) and (not ov.is_empty):
                        # Build exact foreign copper/hole/edge clearance check lazily once per round
                        if "_exact_vobs" not in locals():
                            _v_fcu = []
                            for tr_x in b.GetTracks():
                                xnn = tr_x.GetNetname()
                                if tr_x.Type() == k.PCB_TRACE_T and xnn != net_nm:
                                    tx = k.Cast_to_PCB_TRACK(tr_x)
                                    _v_fcu.append((sh.LineString([(tx.GetStart().x / NM, tx.GetStart().y / NM), (tx.GetEnd().x / NM, tx.GetEnd().y / NM)]), tx.GetWidth() / (2.0 * NM) + clr_mm + via_od_mm / 2.0 + 0.008))
                                elif tr_x.Type() == k.PCB_VIA_T:
                                    vx_ = k.Cast_to_PCB_VIA(tr_x).GetPosition()
                                    _v_fcu.append((sh.Point(vx_.x / NM, vx_.y / NM), max(via_od_mm + clr_mm, via_drill_mm + h2h_mm) + 0.008))
                            for p_x in eb.pads.values():
                                if p_x.net != net_nm:
                                    for pg_x in p_x.cu_polys.values():
                                        _v_fcu.append((pg_x, max(clr_mm, p_x.clearance_mm) + via_od_mm / 2.0 + 0.008))
                            for hg_x in eb.holes:
                                _v_fcu.append((hg_x, max(eb.hole_clr_um / 1000.0 + via_od_mm / 2.0, h2h_mm + via_drill_mm / 2.0) + 0.010))
                            for kv_x in eb.keep_vias:
                                _v_fcu.append((kv_x, via_od_mm / 2.0 + 0.010))
                            for pe_x in eb.via_exclude_extra:
                                _v_fcu.append((pe_x, via_drill_mm / 2.0 + 0.025))
                            _exact_vobs = (_v_fcu, sh.STRtree([x[0] for x in _v_fcu]), eb.board_poly.buffer(-(eb.edge_clr_um / 1000.0 + via_od_mm / 2.0 + 0.010)))
                        _vlist, _vtree, _vedge = _exact_vobs
                        bx0, by0, bx1, by1 = ov.bounds
                        xs_c = np.arange(bx0, bx1 + 0.01, 0.06)
                        ys_c = np.arange(by0, by1 + 0.01, 0.06)
                        if len(xs_c) and len(ys_c):
                            gx_c, gy_c = np.meshgrid(xs_c, ys_c, indexing="xy")
                            m_in = sh.contains_xy(ov, gx_c, gy_c)
                            pts_ok = list(zip(gx_c[m_in].tolist(), gy_c[m_in].tolist()))
                            cen = ov.representative_point()
                            pts_ok.sort(key=lambda xy_: (xy_[0] - cen.x) ** 2 + (xy_[1] - cen.y) ** 2)
                            for vx, vy in pts_ok[:120]:
                                pt_v = sh.Point(vx, vy)
                                if not _vedge.covers(pt_v):
                                    continue
                                ok_v = True
                                for q in _vtree.query(pt_v, predicate="dwithin", distance=1.2):
                                    og_, lim_ = _vlist[q]
                                    if pt_v.distance(og_) < lim_:
                                        ok_v = False
                                        break
                                if ok_v:
                                    add_via(round(vx, 4), round(vy, 4))
                                    _vlist.append((pt_v, max(via_od_mm + clr_mm, via_drill_mm + h2h_mm) + 0.008))
                                    _exact_vobs = (_vlist, sh.STRtree([x[0] for x in _vlist]), _vedge)
                                    added_any = True
                                    done_sub = True
                                    break
                    if done_sub:
                        continue

                    # 2. Route strict conflict-free bridge FROM main_nodes TO sub_comp!
                    sub_pairs = sample_nodes(sub_comp, limit=80)
                    # Also try nearest exact point of sub_geom if sub_comp is a tiny track stub!
                    if not sub_pairs:
                        cen = sub_geom.representative_point()
                        gx = max(1, min(eb.W - 2, int(round((cen.x - eb.x0_mm) / step_mm))))
                        gy = max(1, min(eb.H - 2, int(round((cen.y - eb.y0_mm) / step_mm))))
                        sub_layers = [lid_to_ridx[cu_items[ci][0]] for ci in sub_comp if cu_items[ci][0] in lid_to_ridx]
                        for rli in dict.fromkeys(sub_layers):
                            for rad in range(0, 8):
                                for dy in range(-rad, rad + 1):
                                    for dx in range(-rad, rad + 1):
                                        ix, iy = gx + dx, gy + dy
                                        if 1 <= ix < eb.W - 1 and 1 <= iy < eb.H - 1 and avail_t[rli * N + iy * eb.W + ix]:
                                            nx_, ny_ = eb.x0_mm + ix * step_mm, eb.y0_mm + iy * step_mm
                                            # Check continuous stub to nearest point on sub_geom
                                            p_on_sub = sh.ops.nearest_points(sub_geom, sh.Point(nx_, ny_))[0]
                                            sub_pairs.append((rli * N + iy * eb.W + ix, [(p_on_sub.x, p_on_sub.y), (nx_, ny_)]))
                                            break
                                    if sub_pairs:
                                        break
                                if sub_pairs:
                                    break

                    if sub_pairs and main_nodes:
                        # Pick diverse targets across layers + closest to main_geom
                        sub_pairs.sort(key=lambda sp: main_geom.distance(sh.Point(_node_to_layer_xy(eb, sp[0])[1:])))
                        for target_s, t_stub in sub_pairs[:24]:
                            p, w = kh.route_branch(nid, np.asarray(main_nodes, np.int32), target_s, 0, 0, all_mask, 1e5, lcosts, 1.15, 22.0, np.empty(0, np.int32))
                            if len(p) == 0:
                                continue
                            pl, wl = p.tolist(), w.tolist()
                            vs = [a % N for a, b_ in zip(pl, pl[1:]) if (a // N) != (b_ // N)]
                            kh.paint(np.asarray(pl + vs, np.int32), np.asarray(wl + [kh.K] * len(vs), np.int32), +1)
                            avail_v = kh.available(nid, kh.K).reshape(eb.H, eb.W)
                            avail_t = kh.available(nid, 0)
                            if t_stub:
                                add_seg(target_s // N, t_stub[0], t_stub[1])
                            for a, b_ in zip(pl, pl[1:]):
                                la, ax, ay = _node_to_layer_xy(eb, a)
                                lb, bx, by = _node_to_layer_xy(eb, b_)
                                if la == lb:
                                    add_seg(la, (ax, ay), (bx, by))
                            for vu in vs:
                                _, vx, vy = _node_to_layer_xy(eb, vu)
                                add_via(vx, vy)
                            main_nodes.extend(pl)
                            added_any = True
                            break

            if not added_any:
                break
            assert k.SaveBoard(str(pcb_path), b, True)
            _run_drc(pcb_path, out_dir / f"drc-repair-{rnd}.json", refill=True)
            dr = _run_drc(pcb_path, out_dir / "drc-readonly.json", refill=False)
            print(f"  [post-repair r{rnd}] DRC viol={len(dr['violations'])} opens={len(dr['unconnected_items'])} parity={len(dr['schematic_parity'])}", flush=True)
    finally:
        kh.close()

    return dr


if __name__ == "__main__":
    p = Path(sys.argv[1])
    o = Path(sys.argv[2])
    st = int(sys.argv[3]) if len(sys.argv) > 3 else 70
    res = repair_board_opens(p, o, step_um=st)
    print(f"FINAL: viol={len(res['violations'])} opens={len(res['unconnected_items'])} parity={len(res['schematic_parity'])} ignored={len(res['ignored_checks'])}")
    raise SystemExit(0 if (not res["violations"] and not res["unconnected_items"] and not res["schematic_parity"]) else 2)
