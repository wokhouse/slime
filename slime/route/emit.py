"""KiCad 10 track/via emission, DRC receipt extraction, GND stitching, and net-aware via hygiene."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import shapely as sh

from slime._kicad import pcbnew, run_kicad_drc, shape_poly_set_to_shapely
from slime.config import NM
from slime.nets import classify_part_role
from slime.route.extract import ExtractedBoard
from slime.route.kernel import KernelHandle
from slime.route.widen import TrackSeg, ViaPt, lookup_target_width


@dataclass
class PreservedCopper:
    """Immutable snapshot of pre-existing KiCad copper (tracks, arcs, vias) preserved by UUID."""

    uuids: Set[str] = field(default_factory=set)
    tracks: List[TrackSeg] = field(default_factory=list)
    vias: List[ViaPt] = field(default_factory=list)
    arc_polys: List[Tuple[str, int, sh.Geometry]] = field(default_factory=list)
    via_specs: List[Tuple[str, float, float, float, float, Optional[Set[int]]]] = field(default_factory=list)
    nets: Set[str] = field(default_factory=set)
    arc_count: int = 0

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
    viols = dr.get("violations", [])
    err_viols = [v for v in viols if v.get("severity", "error") == "error"]
    return {
        "pcb_sha256": hashlib.sha256(pcb_path.read_bytes()).hexdigest(),
        "byte_stable_refill": byte_stable_refill,
        "emitted_tracks": emitted_tracks,
        "emitted_vias": emitted_vias,
        "violations": len(viols),
        "violation_types": dict(Counter(v.get("type") for v in viols)),
        "error_violations": len(err_viols),
        "error_violation_types": dict(Counter(v.get("type") for v in err_viols)),
        "unconnected": len(dr.get("unconnected_items", [])),
        "schematic_parity": len(dr.get("schematic_parity", [])),
        "ignored": len(dr.get("ignored_checks", [])),
        "drc_skipped": False,
    }


def _nets_by_name(board: Any) -> Dict[str, Any]:
    """Resolve KiCad 10 `NETINFO_ITEM` map via `GetNetInfo().NetsByName()` with `FindNet` fallback."""
    net_info = board.GetNetInfo() if hasattr(board, "GetNetInfo") else None
    if net_info is not None and hasattr(net_info, "NetsByName"):
        return {str(name): net_obj for name, net_obj in net_info.NetsByName().items() if net_obj is not None}
    return {
        board.FindNet(i).GetNetname(): board.FindNet(i)
        for i in range(board.GetNetCount())
        if board.FindNet(i)
    }


def resolve_via_emit_records(
    eb: ExtractedBoard,
    vias: Sequence[ViaPt],
    via_spans: Optional[Sequence[Tuple[str, float, float, int, int, int]]] = None,
) -> List[Tuple[str, int, int, int, int, int]]:
    """Deduplicate via emissions keyed strictly by `(net, x_nm, y_nm, l_lo_id, l_hi_id)`.

    Returns list of `(net, x_nm, y_nm, top_layer_id, bot_layer_id, via_kind)` where
    `via_kind` is 0=THROUGH, 1=BLIND, 2=BURIED, 3=MICROVIA.
    """
    n_rl = len(eb.route_layer_ids)
    top_default = eb.route_layer_ids[0] if n_rl > 0 else 0
    bot_default = eb.route_layer_ids[-1] if n_rl > 0 else 2
    seen: Set[Tuple[str, int, int, int, int]] = set()
    span_xy_seen: Set[Tuple[str, int, int]] = set()
    records: List[Tuple[str, int, int, int, int, int]] = []

    if via_spans:
        for row in via_spans:
            net, vx, vy, l_lo, l_hi, vkind = row[0], float(row[1]), float(row[2]), int(row[3]), int(row[4]), int(row[5])
            x_nm = round(vx * NM)
            y_nm = round(vy * NM)
            lo_c = max(0, min(n_rl - 1, l_lo)) if n_rl > 0 else 0
            hi_c = max(0, min(n_rl - 1, l_hi)) if n_rl > 0 else 0
            if lo_c > hi_c:
                lo_c, hi_c = hi_c, lo_c
            top_id = eb.route_layer_ids[lo_c] if n_rl > 0 else top_default
            bot_id = eb.route_layer_ids[hi_c] if n_rl > 0 else bot_default
            if vkind == 0:
                top_id, bot_id = top_default, bot_default
            vk = (net, x_nm, y_nm, top_id, bot_id)
            if vk in seen:
                continue
            seen.add(vk)
            span_xy_seen.add((net, x_nm, y_nm))
            records.append((net, x_nm, y_nm, top_id, bot_id, vkind))

    for row in vias:
        net = row[0]
        x_nm = round(float(row[1]) * NM)
        y_nm = round(float(row[2]) * NM)
        if len(row) >= 5:
            l_lo, l_hi = int(row[3]), int(row[4])
            vkind = int(row[5]) if len(row) >= 6 else (0 if (l_lo == 0 and l_hi == n_rl - 1) else 1)
            lo_c = max(0, min(n_rl - 1, l_lo)) if n_rl > 0 else 0
            hi_c = max(0, min(n_rl - 1, l_hi)) if n_rl > 0 else 0
            if lo_c > hi_c:
                lo_c, hi_c = hi_c, lo_c
            top_id = eb.route_layer_ids[lo_c] if n_rl > 0 else top_default
            bot_id = eb.route_layer_ids[hi_c] if n_rl > 0 else bot_default
            if vkind == 0:
                top_id, bot_id = top_default, bot_default
        else:
            if via_spans and (net, x_nm, y_nm) in span_xy_seen:
                continue
            top_id, bot_id, vkind = top_default, bot_default, 0
        vk = (net, x_nm, y_nm, top_id, bot_id)
        if vk in seen:
            continue
        seen.add(vk)
        records.append((net, x_nm, y_nm, top_id, bot_id, vkind))
    return records


def emit_and_refill_kicad(
    eb: ExtractedBoard,
    tracks: List[TrackSeg],
    vias: List[ViaPt],
    out_dir: Path,
    double_refill: bool = True,
    *,
    run_drc: bool = True,
    verify_readonly: bool = True,
    preserve_uuids: Optional[Set[str]] = None,
    via_spans: Optional[Sequence[Tuple[str, float, float, int, int, int]]] = None,
    arcs: Sequence[Tuple[str, int, float, Tuple[float, float], Tuple[float, float], Tuple[float, float]]] = (),
) -> Dict:
    """Emit all tracks and vias natively into KiCad 10 and optionally run canonical zone-refill DRC.

    Set `verify_readonly=False` with `double_refill=False` on intermediate self-heal rounds to parse
    `drc-refill1.json` directly and skip the redundant `drc-readonly` invocation until the final pass.
    Pass `preserve_uuids` to leave existing KiCad tracks/arcs/vias untouched in place by UUID.
    Pass `via_spans` to emit span-aware `VIATYPE_BLIND_BURIED` / `VIATYPE_MICROVIA` vias keyed by
    `(net, x, y, l_lo, l_hi)`.
    """
    k = pcbnew()
    pcb_path = Path(eb.pcb_path)
    if not pcb_path.is_file():
        raise FileNotFoundError(f"Board file not found: {pcb_path}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    b = k.LoadBoard(str(pcb_path))

    for tr in list(b.GetTracks()):
        if preserve_uuids:
            uid_obj = getattr(tr, "m_Uuid", None)
            uid = uid_obj.AsString() if uid_obj is not None and hasattr(uid_obj, "AsString") else ""
            if uid and uid in preserve_uuids:
                continue
        b.Delete(tr)

    net_by_name = _nets_by_name(b)

    # Apply layer-scoped .kicad_dru netclass track_width bounds (clamping min & max without shrinking wider power nets)
    scoped_layer_bounds: Dict[Tuple[str, bool], Tuple[int, int]] = {}
    dru_path = eb.pcb_path.with_suffix(".kicad_dru") if getattr(eb, "pcb_path", None) else None
    if dru_path is not None and dru_path.is_file():
        from slime.sexpr_io import parse_kicad_dru, resolve_scoped_layer_width_bounds

        scoped_layer_bounds = resolve_scoped_layer_width_bounds(
            parse_kicad_dru(dru_path),
            getattr(eb, "net_classes", None) or {},
        )

    emitted_tracks = 0
    for net, lay_idx, w_mm, u, v in tracks:
        if math.hypot(u[0] - v[0], u[1] - v[1]) < 1e-5:
            continue
        if net and net not in net_by_name:
            raise ValueError(f"Cannot emit track on unknown board net {net!r}")
        if scoped_layer_bounds:
            is_in = eb.route_layers[lay_idx].startswith("In")
            bounds_um = scoped_layer_bounds.get((net, is_in))
            if bounds_um is not None:
                lo_um, hi_um = bounds_um
                if lo_um > 0:
                    w_mm = max(w_mm, lo_um / 1000.0)
                if hi_um > 0:
                    w_mm = min(w_mm, hi_um / 1000.0)
        seg = k.PCB_TRACK(b)
        seg.SetStart(k.VECTOR2I(round(u[0] * NM), round(u[1] * NM)))
        seg.SetEnd(k.VECTOR2I(round(v[0] * NM), round(v[1] * NM)))
        seg.SetWidth(round(w_mm * NM))
        seg.SetLayer(eb.route_layer_ids[lay_idx])
        b.Add(seg)
        net_obj = net_by_name.get(net)
        if net_obj is not None:
            seg.SetNet(net_obj)
            seg.SetNetCode(net_obj.GetNetCode())
        emitted_tracks += 1

    # Emit native KiCad circular arcs (e.g. concentric rounded 90-deg coupled meanders)
    emitted_arcs = 0
    for net, lay_idx, w_mm, u, mid, v in arcs:
        if math.hypot(u[0] - v[0], u[1] - v[1]) < 1e-5:
            continue
        if net and net not in net_by_name:
            raise ValueError(f"Cannot emit arc on unknown board net {net!r}")
        if scoped_layer_bounds:
            is_in = eb.route_layers[lay_idx].startswith("In")
            bounds_um = scoped_layer_bounds.get((net, is_in))
            if bounds_um is not None:
                lo_um, hi_um = bounds_um
                if lo_um > 0:
                    w_mm = max(w_mm, lo_um / 1000.0)
                if hi_um > 0:
                    w_mm = min(w_mm, hi_um / 1000.0)
        arc = k.PCB_ARC(b)
        arc.SetStart(k.VECTOR2I(round(u[0] * NM), round(u[1] * NM)))
        arc.SetMid(k.VECTOR2I(round(mid[0] * NM), round(mid[1] * NM)))
        arc.SetEnd(k.VECTOR2I(round(v[0] * NM), round(v[1] * NM)))
        arc.SetWidth(round(w_mm * NM))
        arc.SetLayer(eb.route_layer_ids[lay_idx])
        b.Add(arc)
        net_obj = net_by_name.get(net)
        if net_obj is not None:
            arc.SetNet(net_obj)
            arc.SetNetCode(net_obj.GetNetCode())
        emitted_arcs += 1

    # Net- and span-aware via deduplication keyed by (net, x, y, l_lo, l_hi)
    via_records = resolve_via_emit_records(eb, vias, via_spans=via_spans)
    via_count = 0
    viatype_through = k.VIATYPE_THROUGH
    viatype_blind_buried = getattr(k, "VIATYPE_BLIND_BURIED", viatype_through)
    viatype_microvia = getattr(k, "VIATYPE_MICROVIA", viatype_blind_buried)
    for net, x_nm, y_nm, top_id, bot_id, vkind in via_records:
        if net and net not in net_by_name:
            raise ValueError(f"Cannot emit via on unknown board net {net!r}")
        v = k.PCB_VIA(b)
        v.SetPosition(k.VECTOR2I(x_nm, y_nm))
        if vkind == 3:
            v.SetViaType(viatype_microvia)
            v.SetLayerPair(top_id, bot_id)
            v.SetWidth(top_id, max(200, int(round(eb.via_od_um * 0.55))) * 1000)
            v.SetDrill(max(100, int(round(eb.via_drill_um * 0.50))) * 1000)
        elif vkind in (1, 2) or (top_id != k.F_Cu or bot_id != k.B_Cu):
            v.SetViaType(viatype_blind_buried)
            v.SetLayerPair(top_id, bot_id)
            v.SetWidth(top_id, max(250, int(round(eb.via_od_um * 0.75))) * 1000)
            v.SetDrill(max(100, int(round(eb.via_drill_um * 0.75))) * 1000)
        else:
            v.SetViaType(viatype_through)
            v.SetLayerPair(k.F_Cu, k.B_Cu)
            v.SetWidth(k.F_Cu, eb.via_od_um * 1000)
            v.SetDrill(eb.via_drill_um * 1000)
        b.Add(v)
        net_obj = net_by_name.get(net)
        if net_obj is not None:
            v.SetNet(net_obj)
            v.SetNetCode(net_obj.GetNetCode())
        via_count += 1

    if not k.SaveBoard(str(pcb_path), b, True):
        raise RuntimeError(f"KiCad SaveBoard failed for {pcb_path}")

    if not run_drc:
        return {
            "pcb_sha256": hashlib.sha256(pcb_path.read_bytes()).hexdigest(),
            "byte_stable_refill": None,
            "emitted_tracks": emitted_tracks,
            "emitted_arcs": emitted_arcs,
            "emitted_vias": via_count,
            "violations": None,
            "violation_types": {},
            "unconnected": None,
            "schematic_parity": None,
            "ignored": None,
            "drc_skipped": True,
        }

    dr = run_kicad_drc(pcb_path, out_dir / "drc-refill1.json", refill_zones=True, save_board=True)
    h1 = hashlib.sha256(pcb_path.read_bytes()).hexdigest()
    byte_stable = None
    if double_refill:
        dr = run_kicad_drc(pcb_path, out_dir / "drc-refill2.json", refill_zones=True, save_board=True)
        h2 = hashlib.sha256(pcb_path.read_bytes()).hexdigest()
        byte_stable = (h1 == h2)
    if verify_readonly:
        dr = run_kicad_drc(pcb_path, out_dir / "drc-readonly.json", refill_zones=False, save_board=False)

    receipt = build_drc_receipt(
        pcb_path,
        dr,
        emitted_tracks=emitted_tracks,
        emitted_vias=via_count,
        byte_stable_refill=byte_stable,
    )
    receipt["emitted_arcs"] = emitted_arcs
    return receipt


def verify_final_drc(
    pcb_path: Path,
    out_dir: Path,
    *,
    emitted_tracks: int,
    emitted_vias: int,
    double_refill: bool = True,
    prev_refill_sha256: Optional[str] = None,
) -> Dict:
    """Run final canonical byte-stability (`refill2`) + read-only DRC without re-emitting the board."""
    pcb_path = Path(pcb_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cur_sha = hashlib.sha256(pcb_path.read_bytes()).hexdigest()
    if prev_refill_sha256 is not None and cur_sha == prev_refill_sha256:
        h1 = cur_sha
    else:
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
        emitted_vias=emitted_vias,
        byte_stable_refill=byte_stable,
    )


def place_local_gnd_return_vias(
    eb: ExtractedBoard,
    kh: KernelHandle,
    gnd_net_id: int,
    existing_vias: List[ViaPt],
    existing_tracks: Optional[List[TrackSeg]] = None,
    *,
    max_dist_mm: float = 2.0,
    skip_if_within_mm: float = 1.85,
    layer_locked_nets: Optional[Mapping[str, str]] = None,
) -> List[ViaPt]:
    """Place low-inductance local return vias (<= 2.0 mm) near IC and bypass-cap SMD pads of `gnd_net_id`."""
    if gnd_net_id <= 0:
        return []
    gnd_name = eb.id_to_net.get(gnd_net_id, "")
    if not gnd_name or (gnd_name not in eb.pour_nets and gnd_name not in eb.plane_nets):
        return []
    if layer_locked_nets and lookup_target_width(gnd_name, dict(layer_locked_nets)) is not None:
        return []
    if gnd_name not in eb.plane_nets:
        pour_lays = eb.pour_layers.get(gnd_name)
        if pour_lays is not None and len(pour_lays) < 2:
            return []
    pour_poly = eb.pour_polys.get(gnd_name) if gnd_name not in eb.plane_nets else None
    if pour_poly is not None and pour_poly.is_empty:
        pour_poly = None
    avail = kh.available(gnd_net_id, kh.K).reshape(eb.H, eb.W)
    step_mm = eb.step_um / 1000.0
    rad_cells = max(2, int(math.ceil(max_dist_mm / step_mm)))
    min_via_sep_mm = max(
        (eb.via_od_um + eb.clearance_um) / 1000.0 + 0.04,
        (eb.via_drill_um + eb.hole_to_hole_um) / 1000.0 + 0.04,
        0.65,
    )

    # Count pads per footprint to identify multi-pin ICs and bypass caps cleanly
    fp_pad_counts: Dict[str, int] = {}
    for pinfo in eb.pads.values():
        fp_pad_counts[pinfo.ref] = fp_pad_counts.get(pinfo.ref, 0) + 1

    # Seed existing return points strictly for this exact net: existing vias + PTH pads
    gnd_returns_xy: List[Tuple[float, float]] = [
        (vx, vy) for vn, vx, vy in existing_vias if vn == gnd_name
    ]
    all_vias_xy: List[Tuple[float, float]] = [(vx, vy) for _, vx, vy in existing_vias]
    for pinfo in eb.pads.values():
        if pinfo.is_pth and pinfo.net == gnd_name:
            gnd_returns_xy.append(pinfo.xy_mm)

    gnd_tr_pts: List[Tuple[float, float]] = []
    if existing_tracks:
        for nn, _, _, u, v in existing_tracks:
            if nn == gnd_name:
                gnd_tr_pts.append(u)
                gnd_tr_pts.append(v)

    # Prioritize IC pads first, then capacitor (C*) bypass-cap pads on this exact net
    target_pads: List[Tuple[int, str, Tuple[float, float]]] = []
    for key, pinfo in sorted(eb.pads.items()):
        if pinfo.net_id != gnd_net_id or pinfo.is_pth:
            continue
        role = classify_part_role(pinfo.ref, pad_count=fp_pad_counts.get(pinfo.ref, 0))
        if role == "ic":
            target_pads.append((0, key, pinfo.xy_mm))
        elif pinfo.ref.upper().startswith("C") and len(pinfo.ref) >= 2 and pinfo.ref[1].isdigit():
            target_pads.append((1, key, pinfo.xy_mm))
    target_pads.sort()

    added: List[ViaPt] = []
    for _prio, _key, (px, py) in target_pads:
        if any(math.hypot(px - rx, py - ry) <= skip_if_within_mm for rx, ry in gnd_returns_xy):
            continue
        gx = int(round((px - eb.x0_mm) / step_mm))
        gy = int(round((py - eb.y0_mm) / step_mm))
        ix0 = max(1, gx - rad_cells)
        iy0 = max(1, gy - rad_cells)
        ix1 = min(eb.W - 1, gx + rad_cells + 1)
        iy1 = min(eb.H - 1, gy + rad_cells + 1)
        if ix0 >= ix1 or iy0 >= iy1:
            continue
        ys_i, xs_i = np.nonzero(avail[iy0:iy1, ix0:ix1])
        if not len(xs_i):
            continue
        cxs = eb.x0_mm + (ix0 + xs_i) * step_mm
        cys = eb.y0_mm + (iy0 + ys_i) * step_mm
        dists = np.hypot(cxs - px, cys - py)
        in_r = np.flatnonzero(dists <= max_dist_mm)
        if not len(in_r):
            continue
        order = in_r[np.argsort(dists[in_r])]
        for hi in order.tolist():
            vx = round(float(cxs[hi]), 6)
            vy = round(float(cys[hi]), 6)
            if pour_poly is not None and not sh.contains_xy(pour_poly, vx, vy):
                continue
            if any(math.hypot(vx - ox, vy - oy) < min_via_sep_mm for ox, oy in all_vias_xy):
                continue
            if any(math.hypot(vx - tx, vy - ty) < 0.45 for tx, ty in gnd_tr_pts):
                continue
            u = int(iy0 + ys_i[hi]) * eb.W + int(ix0 + xs_i[hi])
            added.append((gnd_name, vx, vy))
            gnd_returns_xy.append((vx, vy))
            all_vias_xy.append((vx, vy))
            kh.paint(np.array([u], dtype=np.int32), np.array([kh.K], dtype=np.int32), +1)
            break
    return added


def place_hs_return_vias(
    eb: ExtractedBoard,
    kh: KernelHandle,
    gnd_net_id: int,
    hs_nets: Set[str],
    existing_vias: List[ViaPt],
    existing_tracks: Optional[List[TrackSeg]] = None,
    *,
    max_dist_mm: float = 1.45,
    layer_locked_nets: Optional[Mapping[str, str]] = None,
) -> List[ViaPt]:
    """Place nearby GND return-path stitching vias beside high-speed / diff-pair layer-change vias.

    Targets <= 1.45 mm center-to-center (matching IEEE ISEMC / autorouter-bench 1.5 mm threshold),
    preferring symmetric companion offsets and skipping gracefully if all candidate sites are busy.
    """
    if gnd_net_id <= 0 or not hs_nets:
        return []
    gnd_name = eb.id_to_net.get(gnd_net_id, "")
    if not gnd_name or (gnd_name not in eb.pour_nets and gnd_name not in eb.plane_nets):
        return []
    if layer_locked_nets and lookup_target_width(gnd_name, dict(layer_locked_nets)) is not None:
        return []
    pour_poly = eb.pour_polys.get(gnd_name)
    if pour_poly is not None and pour_poly.is_empty:
        pour_poly = None

    hs_vias = [(vx, vy) for vn, vx, vy in existing_vias if vn in hs_nets]
    if not hs_vias:
        return []

    from slime.route.extract import effective_via_to_via_mm

    avail = kh.available(gnd_net_id, kh.K).reshape(eb.H, eb.W)
    step_mm = eb.step_um / 1000.0
    gnd_vias_xy = [(vx, vy) for vn, vx, vy in existing_vias if vn == gnd_name]
    all_vias_xy = [(vx, vy) for _, vx, vy in existing_vias]
    min_via_sep = effective_via_to_via_mm(eb) + 0.03
    min_r_mm = max(min_via_sep + 0.03, 0.55)
    probe_radii = [r for r in (min_r_mm, min_r_mm + 0.16, min_r_mm + 0.32, 1.15, 1.32, 1.43) if r <= max_dist_mm]
    if not probe_radii:
        probe_radii = [max_dist_mm]
    angles = [k_a * (math.pi / 8.0) for k_a in range(16)]
    # Full-board dedicated plane covers the whole board even when outer pour_polys are local islands!
    has_full_plane = gnd_name in eb.plane_nets

    added: List[ViaPt] = []
    for hx, hy in hs_vias:
        if any(math.hypot(hx - gx, hy - gy) <= max_dist_mm for gx, gy in gnd_vias_xy):
            continue
        placed = False
        for rad in probe_radii:
            for ang in angles:
                vx = round(hx + rad * math.cos(ang), 6)
                vy = round(hy + rad * math.sin(ang), 6)
                ix = int(round((vx - eb.x0_mm) / step_mm))
                iy = int(round((vy - eb.y0_mm) / step_mm))
                if not (2 <= ix < eb.W - 2 and 2 <= iy < eb.H - 2):
                    continue
                if not avail[iy, ix]:
                    continue
                cx = round(eb.x0_mm + ix * step_mm, 6)
                cy = round(eb.y0_mm + iy * step_mm, 6)
                if math.hypot(cx - hx, cy - hy) > max_dist_mm:
                    continue
                if (not has_full_plane) and pour_poly is not None and not sh.contains_xy(pour_poly, cx, cy):
                    continue
                if any(math.hypot(cx - ox, cy - oy) < min_via_sep for ox, oy in all_vias_xy):
                    continue
                u_node = iy * eb.W + ix
                kh.paint(np.array([u_node], dtype=np.int32), np.array([kh.K], dtype=np.int32), +1)
                avail[iy, ix] = False
                added.append((gnd_name, cx, cy))
                gnd_vias_xy.append((cx, cy))
                all_vias_xy.append((cx, cy))
                placed = True
                break
            if placed:
                break
    return added


_DEFAULT_MAX_STITCH_2L = 160
_DEFAULT_MAX_STITCH_MULTI = 180


def place_gnd_stitching_vias(
    eb: ExtractedBoard,
    kh: KernelHandle,
    gnd_net_id: int,
    existing_vias: List[ViaPt],
    existing_tracks: Optional[List[TrackSeg]] = None,
    pitch_mm: float = 3.5,
    *,
    layer_locked_nets: Optional[Mapping[str, str]] = None,
) -> List[ViaPt]:
    """Place clean pour stitching vias strictly for `gnd_net_id` inside its actual pour region."""
    if gnd_net_id <= 0:
        return []
    gnd_name = eb.id_to_net.get(gnd_net_id, "")
    if not gnd_name or gnd_name not in eb.pour_nets:
        return []
    if layer_locked_nets and lookup_target_width(gnd_name, dict(layer_locked_nets)) is not None:
        return []
    if gnd_name not in eb.plane_nets:
        pour_lays = eb.pour_layers.get(gnd_name)
        if pour_lays is not None and len(pour_lays) < 2:
            return []
    pour_poly = eb.pour_polys.get(gnd_name)
    if pour_poly is not None and pour_poly.is_empty:
        pour_poly = None
    avail = kh.available(gnd_net_id, kh.K).reshape(eb.H, eb.W)
    step_mm = eb.step_um / 1000.0
    max_stitch = _DEFAULT_MAX_STITCH_2L if len(eb.route_layers) <= 2 else _DEFAULT_MAX_STITCH_MULTI
    pour_area_mm2 = float(pour_poly.area) if pour_poly is not None else float(eb.board_poly.area)
    if pour_area_mm2 > 0 and (pour_area_mm2 / max(0.25, pitch_mm * pitch_mm)) > max_stitch:
        pitch_mm = max(pitch_mm, math.sqrt(pour_area_mm2 / max_stitch))
    pitch_cells = max(4, int(round(pitch_mm / step_mm)))
    min_d_mm = max(1.6, pitch_mm * 0.55)
    placed_xy = [(x, y) for _, x, y in existing_vias]
    gnd_tr_pts: List[Tuple[float, float]] = []
    if existing_tracks:
        for nn, _, _, u, v in existing_tracks:
            if nn == gnd_name:
                gnd_tr_pts.append(u)
                gnd_tr_pts.append(v)
    added: List[ViaPt] = []

    for iy in range(pitch_cells // 2, eb.H - 2, pitch_cells):
        for ix in range(pitch_cells // 2, eb.W - 2, pitch_cells):
            if not avail[iy, ix]:
                continue
            vx = round(eb.x0_mm + ix * step_mm, 6)
            vy = round(eb.y0_mm + iy * step_mm, 6)
            if pour_poly is not None and not sh.contains_xy(pour_poly, vx, vy):
                continue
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


_TRK_LEN_RE = re.compile(r"length\s+([0-9.]+)\s*mm", re.IGNORECASE)


def prune_dangling_tracks(
    dr_now: Dict,
    tracks: List[TrackSeg],
    vias: List[ViaPt],
    eb: ExtractedBoard,
    known_nets: Set[str],
    *,
    extra_tracks: Sequence[TrackSeg] = (),
    extra_cu_geoms: Sequence[Tuple[str, int, sh.Geometry]] = (),
    preserve_uuids: Optional[Set[str]] = None,
) -> Tuple[List[TrackSeg], int]:
    """Remove dead-end track segments flagged as `track_dangling` by KiCad DRC.

    Matches strictly by `(net, layer)` plus exact endpoint/segment proximity and optional DRC
    length, and only removes segments that actually have a floating degree-1 tip (not touching
    any same-net pad, via, or preserved copper) so connectivity is never broken.
    """
    layer_name_to_ridx = {lname: idx for idx, lname in enumerate(eb.route_layers)}
    targets: List[Tuple[str, Optional[int], float, float, Optional[float]]] = []
    for v in dr_now.get("violations", []):
        if v.get("type") != "track_dangling":
            continue
        for it_o in v.get("items", []):
            if preserve_uuids and it_o.get("uuid") in preserve_uuids:
                continue
            desc = it_o.get("description", "")
            if desc.startswith("Track (arc)"):
                continue
            pos = it_o.get("pos", {})
            if "x" not in pos or "y" not in pos:
                continue
            tnn = match_known_net(desc, known_nets)
            if tnn is None:
                continue
            rli_m: Optional[int] = None
            for lname, idx in layer_name_to_ridx.items():
                if f"on {lname}" in desc:
                    rli_m = idx
                    break
            mlen = _TRK_LEN_RE.search(desc)
            tlen = float(mlen.group(1)) if mlen else None
            targets.append((tnn, rli_m, float(pos["x"]), float(pos["y"]), tlen))
    if not targets:
        return tracks, 0

    deg: Counter = Counter()
    for nn, li, _, u, v_pt in tracks:
        deg[(nn, li, round(u[0], 3), round(u[1], 3))] += 1
        deg[(nn, li, round(v_pt[0], 3), round(v_pt[1], 3))] += 1
    for nn, li, _, u, v_pt in extra_tracks:
        deg[(nn, li, round(u[0], 3), round(u[1], 3))] += 1
        deg[(nn, li, round(v_pt[0], 3), round(v_pt[1], 3))] += 1
    extra_geoms_by_nl: Dict[Tuple[str, int], List[sh.Geometry]] = {}
    for nn, li, w_e, u_e, v_e in extra_tracks:
        if math.hypot(v_e[0] - u_e[0], v_e[1] - u_e[1]) >= 1e-6:
            extra_geoms_by_nl.setdefault((nn, li), []).append(sh.LineString([u_e, v_e]).buffer(max(0.5 * w_e, 0.02)))
    for nn, li, ag in extra_cu_geoms:
        if ag is not None and not ag.is_empty:
            extra_geoms_by_nl.setdefault((nn, li), []).append(ag.buffer(0.02))
    via_pts = {(vn, round(vx, 3), round(vy, 3)) for vn, vx, vy in vias}
    pad_pts_by_net: Dict[Tuple[str, int], List[Tuple[float, float]]] = {}
    for pinfo in eb.pads.values():
        if pinfo.net:
            for pli in pinfo.layers:
                pad_pts_by_net.setdefault((pinfo.net, pli), []).append(pinfo.xy_mm)

    def _tip_is_pinned(nn: str, li: int, pt: Tuple[float, float]) -> bool:
        rk = (round(pt[0], 3), round(pt[1], 3))
        if deg[(nn, li, rk[0], rk[1])] > 1:
            return True
        if (nn, rk[0], rk[1]) in via_pts:
            return True
        if any(math.hypot(pt[0] - px, pt[1] - py) <= 0.15 for px, py in pad_pts_by_net.get((nn, li), ())):
            return True
        eg_list = extra_geoms_by_nl.get((nn, li))
        if eg_list:
            pt_g = sh.Point(pt)
            if any(eg.intersects(pt_g) for eg in eg_list):
                return True
        return False

    def _pt_seg_dist(px: float, py: float, u: Tuple[float, float], v_pt: Tuple[float, float]) -> float:
        dx, dy = v_pt[0] - u[0], v_pt[1] - u[1]
        l2 = dx * dx + dy * dy
        if l2 < 1e-12:
            return math.hypot(px - u[0], py - u[1])
        t = max(0.0, min(1.0, ((px - u[0]) * dx + (py - u[1]) * dy) / l2))
        return math.hypot(px - (u[0] + t * dx), py - (u[1] + t * dy))

    drop_idxs: Set[int] = set()
    for tnn, rli_m, px, py, tlen in targets:
        best_idx: Optional[int] = None
        best_d = 0.03
        for idx, (nn, li, _w, u, v_pt) in enumerate(tracks):
            if idx in drop_idxs or nn != tnn:
                continue
            if rli_m is not None and li != rli_m:
                continue
            seg_len = math.hypot(v_pt[0] - u[0], v_pt[1] - u[1])
            if tlen is not None and abs(seg_len - tlen) > 0.025:
                continue
            d = _pt_seg_dist(px, py, u, v_pt)
            if d >= best_d:
                continue
            # Require at least one genuinely unpinned leaf endpoint (or pour net dangling stub)
            if (not _tip_is_pinned(nn, li, u)) or (not _tip_is_pinned(nn, li, v_pt)) or (nn in eb.pour_nets):
                best_d = d
                best_idx = idx
        if best_idx is not None:
            drop_idxs.add(best_idx)

    if not drop_idxs:
        return tracks, 0
    kept = [t for i, t in enumerate(tracks) if i not in drop_idxs]
    return kept, len(drop_idxs)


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
                # Only heal PTH starved_thermal when violation is specifically on an inner pour layer
                # (keeps outer-layer hand-soldering thermal relief intact).
                if not any(
                    v.get("type") == "starved_thermal"
                    and "layer In" in str(v.get("description", ""))
                    and any(
                        (m := PAD_DESC_RE.search(it.get("description", "")))
                        and (m.group(3), m.group(1), m.group(2)) == key
                        for it in v.get("items", [])
                    )
                    for v in dr_now.get("violations", [])
                ):
                    continue
            if pd.GetLocalZoneConnection() == k.ZONE_CONNECTION_FULL:
                continue
            pd.SetLocalZoneConnection(k.ZONE_CONNECTION_FULL)
            healed += 1
    if healed > 0:
        if not k.SaveBoard(str(pcb_path), b, True):
            raise RuntimeError(f"KiCad SaveBoard failed for {pcb_path}")
    return healed


def extract_preserved_copper_from_board(
    board: Any,
    eb: ExtractedBoard,
) -> PreservedCopper:
    """Inspect all existing tracks, arcs, and vias on a loaded KiCad board without mutating them."""
    k = pcbnew()
    lid_to_r = {klid: idx for idx, klid in enumerate(eb.route_layer_ids)}
    arc_t = getattr(k, "PCB_ARC_T", None)
    through_t = getattr(k, "VIATYPE_THROUGH", None)
    res = PreservedCopper()
    for tr in board.GetTracks():
        uid_obj = getattr(tr, "m_Uuid", None)
        uid = uid_obj.AsString() if uid_obj is not None and hasattr(uid_obj, "AsString") else ""
        if uid:
            res.uuids.add(uid)
        nn = tr.GetNetname()
        if tr.Type() == k.PCB_TRACE_T:
            t = k.Cast_to_PCB_TRACK(tr)
            klid = t.GetLayer()
            if nn:
                res.nets.add(nn)
            if klid not in lid_to_r:
                continue
            u_pt = (round(t.GetStart().x / NM, 6), round(t.GetStart().y / NM, 6))
            v_pt = (round(t.GetEnd().x / NM, 6), round(t.GetEnd().y / NM, 6))
            w_mm = round(t.GetWidth() / NM, 6)
            res.tracks.append((nn, lid_to_r[klid], w_mm, u_pt, v_pt))
        elif arc_t is not None and tr.Type() == arc_t:
            a = k.Cast_to_PCB_ARC(tr) if hasattr(k, "Cast_to_PCB_ARC") else tr
            klid = a.GetLayer()
            res.arc_count += 1
            if nn:
                res.nets.add(nn)
            if klid not in lid_to_r:
                continue
            ps = k.SHAPE_POLY_SET()
            a.TransformShapeToPolygon(ps, klid, 0, 10_000, k.ERROR_OUTSIDE)
            ag = shape_poly_set_to_shapely(ps, unit="mm", fix_invalid=True, allow_empty=True)
            if not ag.is_empty:
                res.arc_polys.append((nn, lid_to_r[klid], ag))
        elif tr.Type() == k.PCB_VIA_T:
            v = k.Cast_to_PCB_VIA(tr)
            pos = v.GetPosition()
            vx, vy = round(pos.x / NM, 6), round(pos.y / NM, 6)
            od_nm = v.GetWidth(v.TopLayer()) if hasattr(v, "TopLayer") else v.GetWidth(k.F_Cu)
            drill_nm = v.GetDrill() if hasattr(v, "GetDrill") else eb.via_drill_um * 1000
            v_lays: Optional[Set[int]] = None
            if through_t is not None and hasattr(v, "GetViaType") and v.GetViaType() != through_t:
                v_lays = {rli for rli, klid in enumerate(eb.route_layer_ids) if v.IsOnLayer(klid)}
            res.vias.append((nn, vx, vy))
            res.via_specs.append((nn, vx, vy, od_nm / NM, drill_nm / NM, v_lays))
            if nn:
                res.nets.add(nn)
    return res


def extract_preserved_copper(
    pcb_path: Path,
    eb: ExtractedBoard,
) -> PreservedCopper:
    """Read all existing KiCad tracks, arcs, and vias with UUIDs and exact dimensions."""
    k = pcbnew()
    b = k.LoadBoard(str(pcb_path))
    return extract_preserved_copper_from_board(b, eb)


def extract_existing_copper(
    pcb_path: Path,
    eb: ExtractedBoard,
) -> Tuple[List[TrackSeg], List[ViaPt], Set[str]]:
    """Read existing track segments and through vias on `eb.route_layer_ids` from a KiCad board."""
    pc = extract_preserved_copper(pcb_path, eb)
    return pc.tracks, pc.vias, pc.nets
