"""KiCad 10 track/via emission, DRC receipt extraction, GND stitching, and net-aware via hygiene."""
from __future__ import annotations

from collections import Counter
import hashlib
import math
from pathlib import Path
import re
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from slime._kicad import pcbnew, run_kicad_drc
from slime.config import NM
from slime.nets import is_ground_net
from slime.route.extract import ExtractedBoard
from slime.route.kernel import KernelHandle
from slime.route.widen import TrackSeg, ViaPt

PAD_DESC_RE = re.compile(r"Pad\s+([^\s]+)\s+\[([^\]]+)\]\s+of\s+([^\s]+)")
VIA_DESC_RE = re.compile(r"Via\s+\[([^\]]+)\]")
ZONE_DESC_RE = re.compile(r"Zone\b[^\[]*\[([^\]]+)\]")
TRK_DESC_RE = re.compile(r"Track\s+\[([^\]]+)\](?:\s+on\s+([^\s,]+))?")
_BRACKET_RE = re.compile(r"\[([^\]]+)\]")


def match_known_net(desc: str, known_nets: Set[str]) -> Optional[str]:
    """Extract a known net name from a bracketed KiCad DRC item description."""
    for m in _BRACKET_RE.finditer(desc):
        if m.group(1) in known_nets:
            return m.group(1)
    if "[" in desc and "]" in desc:
        lo, hi = desc.find("["), desc.rfind("]")
        if 0 <= lo < hi and desc[lo + 1 : hi] in known_nets:
            return desc[lo + 1 : hi]
    return None


def extract_dangling_via_keys(dr_now: Dict, known_nets: Set[str]) -> Set[Tuple[str, float, float]]:
    """Return `(net_name, round(x, 3), round(y, 3))` keys for every `via_dangling` DRC violation."""
    bad_vias: Set[Tuple[str, float, float]] = set()
    for v in dr_now.get("violations", []):
        if v.get("type") == "via_dangling":
            for it_o in v.get("items", []):
                pos = it_o.get("pos", {})
                if "x" in pos and "y" in pos:
                    vnn = match_known_net(it_o.get("description", ""), known_nets)
                    if vnn is not None:
                        bad_vias.add((vnn, round(pos["x"], 3), round(pos["y"], 3)))
    return bad_vias


def build_drc_receipt(
    pcb_path: Path,
    dr: Dict,
    *,
    emitted_tracks: int,
    emitted_vias: int,
    byte_stable_refill: Optional[bool],
) -> Dict:
    """Summarize a KiCad DRC JSON report into a compact receipt dictionary."""
    return {
        "pcb_sha256": hashlib.sha256(pcb_path.read_bytes()).hexdigest(),
        "byte_stable_refill": byte_stable_refill,
        "emitted_tracks": emitted_tracks,
        "emitted_vias": emitted_vias,
        "violations": len(dr.get("violations", [])),
        "violation_types": dict(Counter(v.get("type") for v in dr.get("violations", []))),
        "unconnected": len(dr.get("unconnected_items", [])),
        "schematic_parity": len(dr.get("schematic_parity", [])),
        "ignored": len(dr.get("ignored_checks", [])),
        "drc_skipped": False,
    }


def emit_and_refill_kicad(
    eb: ExtractedBoard,
    tracks: List[TrackSeg],
    vias: List[ViaPt],
    out_dir: Path,
    double_refill: bool = True,
    *,
    run_drc: bool = True,
) -> Dict:
    """Emit all tracks and vias natively into KiCad 10 and optionally run canonical zone-refill DRC."""
    k = pcbnew()
    pcb_path = Path(eb.pcb_path)
    if not pcb_path.is_file():
        raise FileNotFoundError(f"Board file not found: {pcb_path}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    b = k.LoadBoard(str(pcb_path))

    for tr in list(b.GetTracks()):
        b.Delete(tr)

    net_by_name = {b.FindNet(i).GetNetname(): b.FindNet(i) for i in range(b.GetNetCount()) if b.FindNet(i)}

    emitted_tracks = 0
    for net, lay_idx, w_mm, u, v in tracks:
        if math.hypot(u[0] - v[0], u[1] - v[1]) < 1e-5:
            continue
        seg = k.PCB_TRACK(b)
        seg.SetStart(k.VECTOR2I(round(u[0] * NM), round(u[1] * NM)))
        seg.SetEnd(k.VECTOR2I(round(v[0] * NM), round(v[1] * NM)))
        seg.SetWidth(round(w_mm * NM))
        seg.SetLayer(eb.route_layer_ids[lay_idx])
        if net in net_by_name:
            seg.SetNet(net_by_name[net])
        b.Add(seg)
        emitted_tracks += 1

    # Net-aware via deduplication (never drop a conflicting via of a different net!)
    seen_vias: Set[Tuple[str, int, int]] = set()
    via_count = 0
    for net, vx, vy in vias:
        vk = (net, round(vx * NM), round(vy * NM))
        if vk in seen_vias:
            continue
        seen_vias.add(vk)
        v = k.PCB_VIA(b)
        v.SetPosition(k.VECTOR2I(vk[1], vk[2]))
        v.SetWidth(k.F_Cu, eb.via_od_um * 1000)
        v.SetDrill(eb.via_drill_um * 1000)
        v.SetViaType(k.VIATYPE_THROUGH)
        v.SetLayerPair(k.F_Cu, k.B_Cu)
        if net in net_by_name:
            v.SetNet(net_by_name[net])
        b.Add(v)
        via_count += 1

    if not k.SaveBoard(str(pcb_path), b, True):
        raise RuntimeError(f"KiCad SaveBoard failed for {pcb_path}")

    if not run_drc:
        return {
            "pcb_sha256": hashlib.sha256(pcb_path.read_bytes()).hexdigest(),
            "byte_stable_refill": None,
            "emitted_tracks": emitted_tracks,
            "emitted_vias": via_count,
            "violations": 0,
            "violation_types": {},
            "unconnected": 0,
            "schematic_parity": 0,
            "ignored": 0,
            "drc_skipped": True,
        }

    run_kicad_drc(pcb_path, out_dir / "drc-refill1.json", refill_zones=True, save_board=True)
    h1 = hashlib.sha256(pcb_path.read_bytes()).hexdigest()
    byte_stable = None
    if double_refill:
        run_kicad_drc(pcb_path, out_dir / "drc-refill2.json", refill_zones=True, save_board=True)
        h2 = hashlib.sha256(pcb_path.read_bytes()).hexdigest()
        byte_stable = (h1 == h2)
    dr = run_kicad_drc(pcb_path, out_dir / "drc-readonly.json", refill_zones=False, save_board=False)

    return build_drc_receipt(
        pcb_path,
        dr,
        emitted_tracks=emitted_tracks,
        emitted_vias=via_count,
        byte_stable_refill=byte_stable,
    )


def place_gnd_stitching_vias(
    eb: ExtractedBoard,
    kh: KernelHandle,
    gnd_net_id: int,
    existing_vias: List[ViaPt],
    existing_tracks: Optional[List[TrackSeg]] = None,
    pitch_mm: float = 3.5,
) -> List[ViaPt]:
    """Place clean GND pour stitching vias on open grid sites away from tracks, pads, drills, keepouts, artwork, and GND endpoints."""
    if gnd_net_id <= 0 or not any(is_ground_net(pn) for pn in eb.pour_nets):
        return []
    gnd_name = eb.id_to_net.get(gnd_net_id, "GND")
    avail = kh.available(gnd_net_id, kh.K).reshape(eb.H, eb.W)
    step_mm = eb.step_um / 1000.0
    pitch_cells = max(4, int(round(pitch_mm / step_mm)))
    min_d_mm = max(1.6, pitch_mm * 0.55)
    placed_xy = [(x, y) for _, x, y in existing_vias]
    gnd_tr_pts: List[Tuple[float, float]] = []
    if existing_tracks:
        for nn, _, _, u, v in existing_tracks:
            if is_ground_net(nn):
                gnd_tr_pts.append(u)
                gnd_tr_pts.append(v)
    added: List[ViaPt] = []

    for iy in range(pitch_cells // 2, eb.H - 2, pitch_cells):
        for ix in range(pitch_cells // 2, eb.W - 2, pitch_cells):
            if not avail[iy, ix]:
                continue
            vx = round(eb.x0_mm + ix * step_mm, 6)
            vy = round(eb.y0_mm + iy * step_mm, 6)
            if any(math.hypot(vx - ox, vy - oy) < min_d_mm for ox, oy in placed_xy):
                continue
            if any(math.hypot(vx - tx, vy - ty) < 0.50 for tx, ty in gnd_tr_pts):
                continue
            added.append((gnd_name, vx, vy))
            placed_xy.append((vx, vy))
            u = iy * eb.W + ix
            kh.paint(np.array([u], dtype=np.int32), np.array([kh.K], dtype=np.int32), +1)
    return added


def prune_dangling_vias(
    dr_now: Dict,
    vias: List[ViaPt],
    known_nets: Set[str],
    eb: Optional[ExtractedBoard] = None,
    kh: Optional[KernelHandle] = None,
    dynamic_via_nodes: Optional[Dict[Tuple[str, float, float], int]] = None,
) -> Tuple[List[ViaPt], int]:
    """Remove net-matched `via_dangling` vias and unpaint dynamically added ones from `kh`."""
    bad_vias = extract_dangling_via_keys(dr_now, known_nets)
    if not bad_vias:
        return vias, 0
    kept: List[ViaPt] = []
    removed: List[Tuple[str, float, float]] = []
    for vt in vias:
        vk = (vt[0], round(vt[1], 3), round(vt[2], 3))
        if vk in bad_vias:
            removed.append(vk)
        else:
            kept.append(vt)
    if removed and eb is not None and kh is not None and dynamic_via_nodes:
        for vk in removed:
            u = dynamic_via_nodes.pop(vk, None)
            if u is not None:
                kh.paint(np.array([u], dtype=np.int32), np.array([kh.K], dtype=np.int32), -1)
    return kept, len(removed)


def snap_tracks_to_via_centers(
    dr_now: Dict,
    tracks: List[TrackSeg],
    vias: List[ViaPt],
    eb: ExtractedBoard,
    known_nets: Set[str],
) -> Tuple[List[TrackSeg], bool]:
    """Net- and layer-span-aware snap for `track_not_centered_on_via` violations."""
    off_vias: Set[Tuple[str, float, float]] = set()
    for v in dr_now.get("violations", []):
        if v.get("type") == "track_not_centered_on_via":
            for it_o in v.get("items", []):
                desc = it_o.get("description", "")
                if "Via" in desc:
                    pos = it_o.get("pos", {})
                    if "x" in pos and "y" in pos:
                        vnn = match_known_net(desc, known_nets)
                        if vnn is not None:
                            off_vias.add((vnn, pos["x"], pos["y"]))
    if not off_vias:
        return tracks, False

    all_layers = set(range(len(eb.route_layers)))
    vias_by_net: Dict[str, List[Tuple[float, float]]] = {}
    for vn, vx, vy in vias:
        vias_by_net.setdefault(vn, []).append((vx, vy))
    snap_r = min(0.22, eb.via_od_um / 2000.0 + 0.05)
    changed = False
    new_tracks: List[TrackSeg] = []
    for nn, li, w, u, v_pt in tracks:
        nu, nv = u, v_pt
        if li in all_layers:
            net_vs = vias_by_net.get(nn, ())
            for vnn, vx, vy in off_vias:
                if vnn != nn:
                    continue
                if 1e-4 < math.hypot(nu[0] - vx, nu[1] - vy) < snap_r:
                    # Never drag an endpoint off a different via it is already centered on
                    if not any(
                        math.hypot(nu[0] - ox, nu[1] - oy) <= 0.02 and math.hypot(ox - vx, oy - vy) > 0.02
                        for ox, oy in net_vs
                    ):
                        nu = (vx, vy)
                        changed = True
                if 1e-4 < math.hypot(nv[0] - vx, nv[1] - vy) < snap_r:
                    if not any(
                        math.hypot(nv[0] - ox, nv[1] - oy) <= 0.02 and math.hypot(ox - vx, oy - vy) > 0.02
                        for ox, oy in net_vs
                    ):
                        nv = (vx, vy)
                        changed = True
        new_tracks.append((nn, li, w, nu, nv))
    return new_tracks, changed


def heal_starved_thermals(
    pcb_path: Path,
    dr_now: Dict,
    pour_nets: Set[str],
) -> int:
    """Convert `starved_thermal` SMD pads on pour nets to `ZONE_CONNECTION_FULL` (idempotent).

    PTH pads are intentionally left untouched so hand-soldering thermal relief stays intact.
    Returns the number of pads updated; writes `pcb_path` only when at least one pad changes.
    """
    if not pour_nets:
        return 0
    targets: Set[Tuple[str, str, str]] = set()
    for v in dr_now.get("violations", []):
        if v.get("type") != "starved_thermal":
            continue
        for it_o in v.get("items", []):
            m = PAD_DESC_RE.search(it_o.get("description", ""))
            if not m:
                continue
            pad_num, net_nm, ref = m.group(1), m.group(2), m.group(3)
            if net_nm in pour_nets:
                targets.add((ref, pad_num, net_nm))
    if not targets:
        return 0

    k = pcbnew()
    pcb_path = Path(pcb_path)
    b = k.LoadBoard(str(pcb_path))
    healed = 0
    for fp in b.GetFootprints():
        ref = fp.GetReference()
        for pd in fp.Pads():
            key = (ref, pd.GetNumber(), pd.GetNetname())
            if key not in targets:
                continue
            if pd.GetAttribute() != k.PAD_ATTRIB_SMD:
                continue
            if pd.GetLocalZoneConnection() == k.ZONE_CONNECTION_FULL:
                continue
            pd.SetLocalZoneConnection(k.ZONE_CONNECTION_FULL)
            healed += 1
    if healed > 0:
        if not k.SaveBoard(str(pcb_path), b, True):
            raise RuntimeError(f"KiCad SaveBoard failed for {pcb_path}")
    return healed


def extract_existing_copper(
    pcb_path: Path,
    eb: ExtractedBoard,
) -> Tuple[List[TrackSeg], List[ViaPt], Set[str]]:
    """Read existing track segments and through vias on `eb.route_layer_ids` from a KiCad board."""
    k = pcbnew()
    b = k.LoadBoard(str(pcb_path))
    lid_to_r = {klid: idx for idx, klid in enumerate(eb.route_layer_ids)}
    ex_tracks: List[TrackSeg] = []
    ex_vias: List[ViaPt] = []
    ex_nets: Set[str] = set()
    for tr in b.GetTracks():
        nn = tr.GetNetname()
        if tr.Type() == k.PCB_TRACE_T:
            t = k.Cast_to_PCB_TRACK(tr)
            klid = t.GetLayer()
            if klid not in lid_to_r:
                continue
            u_pt = (round(t.GetStart().x / NM, 6), round(t.GetStart().y / NM, 6))
            v_pt = (round(t.GetEnd().x / NM, 6), round(t.GetEnd().y / NM, 6))
            w_mm = round(t.GetWidth() / NM, 6)
            ex_tracks.append((nn, lid_to_r[klid], w_mm, u_pt, v_pt))
            if nn:
                ex_nets.add(nn)
        elif tr.Type() == k.PCB_VIA_T:
            v = k.Cast_to_PCB_VIA(tr)
            pos = v.GetPosition()
            ex_vias.append((nn, round(pos.x / NM, 6), round(pos.y / NM, 6)))
            if nn:
                ex_nets.add(nn)
    return ex_tracks, ex_vias, ex_nets
