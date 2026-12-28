"""Universal KiCad 10 native board extractor and fast PIL-rasterized static obstacle builder."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
from pathlib import Path
import shutil
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image, ImageDraw
import pcbnew as k
import shapely as sh

NM = 1_000_000


@dataclass
class PadInfo:
    key: str          # "REF.PAD" or "REF.PAD#idx"
    ref: str
    num: str
    net: str
    net_id: int
    xy_mm: Tuple[float, float]
    layers: List[int]  # routing layer indices (0..L-1)
    cu_polys: Dict[int, sh.Geometry]
    drill_poly: Optional[sh.Geometry]
    is_pth: bool
    clearance_mm: float


@dataclass
class ExtractedBoard:
    pcb_path: Path
    copper_count: int
    route_layers: List[str]          # e.g. ['F.Cu','B.Cu'] or ['F.Cu','In2.Cu','In3.Cu','B.Cu']
    route_layer_ids: List[int]       # KiCad pcbnew layer IDs
    plane_nets: Dict[str, List[str]] # net_name -> dedicated plane layer names (e.g. {'GND': ['In1.Cu','In4.Cu']})
    pour_nets: Set[str]              # nets that have non-rule copper pour zones on the board
    board_poly: sh.Geometry
    step_um: int
    x0_mm: float
    y0_mm: float
    W: int
    H: int
    width_um: List[int]
    clearance_um: int
    via_od_um: int
    via_drill_um: int
    hole_clr_um: int
    hole_to_hole_um: int
    edge_clr_um: int
    net_ids: Dict[str, int]          # net_name -> 1..N_nets
    id_to_net: Dict[int, str]
    pads: Dict[str, PadInfo]
    net_pads: Dict[str, List[str]]   # net_name -> list of PadInfo keys
    static: np.ndarray               # int16[(K+1), L, H, W]
    holes: List[sh.Geometry]
    keep_tracks: Dict[int, List[sh.Geometry]]
    keep_vias: List[sh.Geometry]
    via_exclude_extra: List[sh.Geometry]  # paste / artwork / mask exclusions for vias
    pin_nodes: Dict[str, Tuple[int, List[Tuple[float, float]]]]  # pad_key -> (grid_node, escape_stub_pts_mm)
    slot_holes: List[sh.Geometry] = field(default_factory=list)
    slot_clr_mm: float = 0.0


def _poly_set_to_shapely(ps: k.SHAPE_POLY_SET) -> sh.Geometry:
    polys = []
    for i in range(ps.OutlineCount()):
        loop = ps.Outline(i)
        ext = [(loop.CPoint(j).x / NM, loop.CPoint(j).y / NM) for j in range(loop.PointCount())]
        if len(ext) < 3:
            continue
        holes = []
        for hi in range(ps.HoleCount(i)):
            hloop = ps.Hole(i, hi)
            hpts = [(hloop.CPoint(j).x / NM, hloop.CPoint(j).y / NM) for j in range(hloop.PointCount())]
            if len(hpts) >= 3:
                holes.append(hpts)
        p = sh.Polygon(ext, holes)
        if not p.is_valid:
            p = p.buffer(0)
        if not p.is_empty:
            polys.append(p)
    return sh.unary_union(polys) if polys else sh.Polygon()


def restore_donor_copper_zones(target_pcb: Path, donor_pcb: Path) -> int:
    """Copy non-rule copper pour zone definitions from donor_pcb into target_pcb if target lacks pours.

    Preserves ALL target footprints, poses, and rule areas (including translated L1 LX relief!).
    """
    k.SwigPyIterator.next = k.SwigPyIterator.__next__
    bt = k.LoadBoard(str(target_pcb))
    existing_pours = [z for z in bt.Zones() if not z.GetIsRuleArea()]
    if existing_pours:
        return len(existing_pours)

    bd = k.LoadBoard(str(donor_pcb))
    donor_pours = [z for z in bd.Zones() if not z.GetIsRuleArea()]
    if not donor_pours:
        return 0

    # Clone donor pour zones cleanly via pcbnew Duplicate / Add (or s-expression if simpler)
    # Using s-expression copy of `(zone ...)` blocks that do NOT contain `(keepout ...)` guarantees
    # 100% exact KiCad 10 zone settings (thermal relief, hatch, priority, clearance, min thickness)!
    t_text = target_pcb.read_text()
    d_text = donor_pcb.read_text()

    def extract_top_level_zones(src: str) -> List[str]:
        zones = []
        idx = 0
        n = len(src)
        while True:
            pos = src.find("\n\t(zone\n", idx)
            if pos == -1:
                pos = src.find("\n  (zone", idx)
            if pos == -1:
                break
            start = pos + 1
            depth = 0
            in_str = False
            esc = False
            i = start
            while i < n:
                ch = src[i]
                if esc:
                    esc = False
                elif ch == "\\" and in_str:
                    esc = True
                elif ch == '"':
                    in_str = not in_str
                elif not in_str:
                    if ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                        if depth == 0:
                            zones.append(src[start : i + 1])
                            idx = i + 1
                            break
                i += 1
            else:
                break
        return zones

    # Keep only non-rule copper zones, stripping stale (filled_polygon ...) blocks so refill generates fresh copper
    def strip_filled_polygons(zblock: str) -> str:
        out = []
        i = 0
        n = len(zblock)
        while i < n:
            pos = zblock.find("(filled_polygon", i)
            if pos == -1:
                out.append(zblock[i:])
                break
            out.append(zblock[i:pos])
            depth = 0
            in_str = False
            esc = False
            j = pos
            while j < n:
                ch = zblock[j]
                if esc:
                    esc = False
                elif ch == "\\" and in_str:
                    esc = True
                elif ch == '"':
                    in_str = not in_str
                elif not in_str:
                    if ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                        if depth == 0:
                            i = j + 1
                            break
                j += 1
            else:
                break
        return "".join(out)

    added = []
    for zb in extract_top_level_zones(d_text):
        if "(keepout" in zb:
            continue
        # Remap net index in target board by net name via pcbnew reload after insertion!
        added.append(strip_filled_polygons(zb))
    if not added:
        return 0

    # Insert right before final closing ')' of (kicad_pcb ...)
    last_paren = t_text.rfind(")")
    assert last_paren > 0
    merged = t_text[:last_paren] + "\n" + "\n".join(added) + "\n)\n"
    target_pcb.write_text(merged)

    # Re-open with pcbnew to normalize net IDs of the restored zones by net name & save cleanly!
    b2 = k.LoadBoard(str(target_pcb))
    by_name = {b2.FindNet(i).GetNetname(): b2.FindNet(i) for i in range(b2.GetNetCount()) if b2.FindNet(i)}
    cnt = 0
    for z in b2.Zones():
        if not z.GetIsRuleArea():
            nn = z.GetNetname()
            if nn in by_name:
                z.SetNet(by_name[nn])
            cnt += 1
    assert k.SaveBoard(str(target_pcb), b2, True)
    return cnt


def _rasterize_geom(geom: sh.Geometry, x0_mm: float, y0_mm: float, step_mm: float, W: int, H: int) -> np.ndarray:
    """Exact pixel-center rasterization via Shapely intersects_xy over the geometry's local bbox!

    Zero 0.5-pixel PIL rounding error: allows tight 0.007 mm safety cushion instead of 40 um bloat,
    keeping fine-pitch diagonal escapes (like MEMS mic corners) wide open while guaranteeing 0 DRC misses.
    """
    out = np.zeros((H, W), dtype=bool)
    if geom is None or geom.is_empty:
        return out
    bx0, by0, bx1, by1 = geom.bounds
    ix0 = max(0, int(math.floor((bx0 - x0_mm) / step_mm)))
    iy0 = max(0, int(math.floor((by0 - y0_mm) / step_mm)))
    ix1 = min(W, int(math.ceil((bx1 - x0_mm) / step_mm)) + 1)
    iy1 = min(H, int(math.ceil((by1 - y0_mm) / step_mm)) + 1)
    if ix0 >= ix1 or iy0 >= iy1:
        return out
    xs = x0_mm + np.arange(ix0, ix1, dtype=np.float64) * step_mm
    ys = y0_mm + np.arange(iy0, iy1, dtype=np.float64) * step_mm
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    hit = sh.intersects_xy(geom, gx, gy)
    out[iy0:iy1, ix0:ix1] = hit
    return out


def extract_board(
    pcb_path: Path,
    step_um: int = 80,
    width_um: Optional[List[int]] = None,
    via_od_override_um: Optional[int] = None,
    via_drill_override_um: Optional[int] = None,
    dedicated_plane_layers: Optional[Sequence[str]] = None,
) -> ExtractedBoard:
    """Extract all geometry, rules, nets, and pre-rasterized multi-width obstacle maps from a KiCad 10 board."""
    k.SwigPyIterator.next = k.SwigPyIterator.__next__
    b = k.LoadBoard(str(pcb_path))
    ds = b.GetDesignSettings()

    copper_count = int(b.GetCopperLayerCount())
    # Sort copper layers in physical stackup order: F.Cu -> In1.Cu -> In2.Cu -> ... -> B.Cu!
    raw_cu = [(lid, b.GetLayerName(lid)) for lid in range(64) if b.IsLayerEnabled(lid) and k.IsCopperLayer(lid)]
    def stack_order(item):
        _, ln = item
        if ln == "F.Cu":
            return (0, 0)
        if ln == "B.Cu":
            return (2, 0)
        if ln.startswith("In") and ln.endswith(".Cu"):
            return (1, int(ln[2:-3]))
        return (1, 99)
    all_cu = sorted(raw_cu, key=stack_order)

    # Identify copper pour nets and dedicated unbroken reference planes (e.g. In1.Cu/In4.Cu GND on 6L)
    pour_nets: Set[str] = set()
    plane_nets: Dict[str, List[str]] = defaultdict(list)
    zones_by_layer: Dict[str, List[str]] = defaultdict(list)
    for z in b.Zones():
        if not z.GetIsRuleArea():
            nn = z.GetNetname()
            if nn:
                pour_nets.add(nn)
                for lid in z.GetLayerSet().Seq():
                    zones_by_layer[b.GetLayerName(lid)].append(nn)

    if dedicated_plane_layers is not None:
        ded_set = set(dedicated_plane_layers)
    elif copper_count >= 6:
        # Standard 6L rule: In1.Cu and In4.Cu are unbroken GND reference planes!
        ded_set = {"In1.Cu", "In4.Cu"}
    elif copper_count == 4:
        ded_set = {"In1.Cu"}
    else:
        ded_set = set()

    for ln in sorted(ded_set):
        for nn in zones_by_layer.get(ln, ()):
            plane_nets[nn].append(ln)
    # On 6L, In3.Cu SYS_3V3 is also a plane net (while still routable if needed with higher layer cost!)
    if copper_count >= 6:
        for nn in zones_by_layer.get("In3.Cu", ()):
            if nn not in ("GND", ""):
                plane_nets[nn].append("In3.Cu")

    route_layers = [ln for _, ln in all_cu if ln not in ded_set]
    route_layer_ids = [lid for lid, ln in all_cu if ln not in ded_set]
    lid_to_idx = {lid: i for i, lid in enumerate(route_layer_ids)}
    L = len(route_layers)

    # Design rules from KiCad board settings (converted to microns)
    min_track_um = max(100, round(ds.m_TrackMinWidth / 1000))
    clearance_um = max(100, round(ds.GetSmallestClearanceValue() / 1000))
    via_od_um = via_od_override_um or max(350, round(ds.m_ViasMinSize / 1000))
    via_drill_um = via_drill_override_um or max(150, round(ds.m_MinThroughDrill / 1000))
    hole_clr_um = max(180, round(ds.m_HoleClearance / 1000))
    hole_to_hole_um = max(220, round(ds.m_HoleToHoleMin / 1000))
    edge_clr_um = max(250, round(ds.m_CopperEdgeClearance / 1000))
    # Parse optional .kicad_dru custom hole/edge/pad clearance floors conservatively!
    dru_path = pcb_path.with_suffix(".kicad_dru")
    dru_hole_um = hole_clr_um
    dru_slot_hole_um = hole_clr_um
    if dru_path.is_file():
        import re
        dru_txt = dru_path.read_text()
        for m in re.finditer(r"hole_clearance\s*\(\s*min\s+([0-9.]+)\s*mm", dru_txt):
            val_um = round(float(m.group(1)) * 1000)
            if val_um <= 280:
                dru_hole_um = max(dru_hole_um, val_um)
            else:
                dru_slot_hole_um = max(dru_slot_hole_um, val_um)
    hole_clr_um = max(hole_clr_um, dru_hole_um)

    if width_um is None:
        if copper_count <= 2:
            width_um = [max(min_track_um, 160), 180, 210, 280, 450]
        else:
            width_um = [max(min_track_um, 120), 210, 300, 450, 700]
    K = len(width_um)

    # Board outline polygon (with interior slots!)
    outlines = k.SHAPE_POLY_SET()
    b.GetBoardPolygonOutlines(outlines, False)
    board_poly = _poly_set_to_shapely(outlines)
    assert not board_poly.is_empty
    bx0, by0, bx1, by1 = board_poly.bounds
    step_mm = step_um / 1000.0
    margin_cells = 14
    x0_mm = math.floor(bx0 / step_mm) * step_mm - margin_cells * step_mm
    y0_mm = math.floor(by0 / step_mm) * step_mm - margin_cells * step_mm
    W = int(math.ceil((bx1 - x0_mm) / step_mm)) + margin_cells
    H = int(math.ceil((by1 - y0_mm) / step_mm)) + margin_cells

    # Net dictionary
    net_ids: Dict[str, int] = {}
    id_to_net: Dict[int, str] = {}
    next_id = 1

    # Count net pad multiplicity first so multi-pad 'unconnected-*' mechanical nets (e.g. J3-MT-PadMP) are preserved!
    raw_net_counts: Dict[str, int] = defaultdict(int)
    for fp in b.GetFootprints():
        for pd in fp.Pads():
            nn = pd.GetNetname()
            if nn:
                raw_net_counts[nn] += 1

    def get_net_id(nn: str) -> int:
        nonlocal next_id
        if not nn:
            return 0
        if nn.startswith("unconnected-") and raw_net_counts.get(nn, 0) < 2:
            return 0
        if nn not in net_ids:
            net_ids[nn] = next_id
            id_to_net[next_id] = nn
            next_id += 1
        return net_ids[nn]

    # Extract all pads, holes, rule areas, and silk/paste exclusions
    pads: Dict[str, PadInfo] = {}
    net_pads: Dict[str, List[str]] = defaultdict(list)
    holes: List[sh.Geometry] = []
    slot_holes: List[sh.Geometry] = []
    via_exclude_paste: List[sh.Geometry] = []
    via_exclude_silk: List[sh.Geometry] = []
    seen_pad_keys: Dict[str, int] = defaultdict(int)

    for fp in sorted(b.GetFootprints(), key=lambda f: f.GetReference()):
        ref = fp.GetReference()
        for idx, pd in enumerate(fp.Pads()):
            nn = pd.GetNetname()
            if nn.startswith("unconnected-") and raw_net_counts.get(nn, 0) < 2:
                nn = ""
            nid = get_net_id(nn)
            num = str(pd.GetNumber())
            base_k = f"{ref}.{num}"
            cnt = seen_pad_keys[base_k]
            seen_pad_keys[base_k] += 1
            key = base_k if cnt == 0 else f"{base_k}#{cnt}"

            pos = pd.GetPosition()
            xy = (pos.x / NM, pos.y / NM)
            lset = set(pd.GetLayerSet().Seq())
            cu_polys: Dict[int, sh.Geometry] = {}
            pad_layers: List[int] = []
            for li, klid in enumerate(route_layer_ids):
                if klid in lset:
                    ps = k.SHAPE_POLY_SET()
                    pd.TransformShapeToPolygon(ps, klid, 0, 10_000, k.ERROR_OUTSIDE)
                    pg = _poly_set_to_shapely(ps)
                    if not pg.is_empty:
                        cu_polys[li] = pg
                        pad_layers.append(li)

            # Drill / slot geometry
            drill_poly = None
            dsz = pd.GetDrillSize()
            is_pth = (pd.GetAttribute() == k.PAD_ATTRIB_PTH)
            if dsz.x > 0 and dsz.y > 0:
                dx_mm, dy_mm = dsz.x / NM, dsz.y / NM
                if abs(dx_mm - dy_mm) < 1e-4:
                    drill_poly = sh.Point(xy).buffer(dx_mm / 2.0, quad_segs=16)
                else:
                    # Oval slot rotated by pad orientation
                    ang = pd.GetOrientationDegrees()
                    if dx_mm >= dy_mm:
                        half = (dx_mm - dy_mm) / 2.0
                        seg = sh.LineString([(xy[0] - half, xy[1]), (xy[0] + half, xy[1])])
                        r = dy_mm / 2.0
                    else:
                        half = (dy_mm - dx_mm) / 2.0
                        seg = sh.LineString([(xy[0], xy[1] - half), (xy[0], xy[1] + half)])
                        r = dx_mm / 2.0
                    from shapely.affinity import rotate
                    drill_poly = rotate(seg, -ang, origin=xy).buffer(r, quad_segs=16)
                    if is_pth:
                        slot_holes.append(drill_poly)
                holes.append(drill_poly)

            # Exclude vias from solder paste openings (prevents via-in-pad paste wicking!)
            for p_lid in (k.F_Paste, k.B_Paste):
                if p_lid in lset:
                    ps = k.SHAPE_POLY_SET()
                    pd.TransformShapeToPolygon(ps, p_lid, 0, 15_000, k.ERROR_OUTSIDE)
                    pg = _poly_set_to_shapely(ps)
                    if not pg.is_empty:
                        via_exclude_paste.append(pg)

            fp_clr = (fp.GetLocalClearance() or 0) if hasattr(fp, "GetLocalClearance") else 0
            pd_clr = pd.GetLocalClearance() or 0
            local_clr = max(clearance_um / 1000.0, fp_clr / NM, pd_clr / NM)
            pinfo = PadInfo(
                key=key, ref=ref, num=num, net=nn, net_id=nid, xy_mm=xy,
                layers=pad_layers, cu_polys=cu_polys, drill_poly=drill_poly,
                is_pth=is_pth, clearance_mm=local_clr,
            )
            pads[key] = pinfo
            if nn and pad_layers:
                net_pads[nn].append(key)

    # Rule areas (keepout zones for tracks and vias)
    keep_tracks: Dict[int, List[sh.Geometry]] = {i: [] for i in range(L)}
    keep_vias: List[sh.Geometry] = []
    for z in b.Zones():
        if not z.GetIsRuleArea():
            continue
        zp = _poly_set_to_shapely(z.Outline())
        if zp.is_empty:
            continue
        zlids = set(z.GetLayerSet().Seq())
        if z.GetDoNotAllowTracks():
            for li, klid in enumerate(route_layer_ids):
                if klid in zlids:
                    keep_tracks[li].append(zp)
        if z.GetDoNotAllowVias():
            keep_vias.append(zp)

    # Protect permanent board-level silkscreen drawings from vias, AND protect board-level F.Mask/B.Mask
    # bare solder-mask openings (fiducials / test openings) from tracks so no mask-bridge DRC occurs!
    mask_to_rli = {}
    for li, ln in enumerate(route_layers):
        if ln == "F.Cu":
            mask_to_rli["F.Mask"] = li
        elif ln == "B.Cu":
            mask_to_rli["B.Mask"] = li
    for d in b.GetDrawings():
        ln = b.GetLayerName(d.GetLayer())
        if ln not in ("F.Silkscreen", "B.Silkscreen", "F.Mask", "B.Mask"):
            continue
        ps = k.SHAPE_POLY_SET()
        if hasattr(d, "TransformTextToPolySet"):
            d.TransformTextToPolySet(ps, 0, 25_000, k.ERROR_OUTSIDE)
        else:
            d.TransformShapeToPolygon(ps, d.GetLayer(), 0, 25_000, k.ERROR_OUTSIDE)
        g = _poly_set_to_shapely(ps)
        if not g.is_empty:
            if ln in mask_to_rli:
                via_exclude_paste.append(g)
                keep_tracks[mask_to_rli[ln]].append(g.buffer(0.05))
            else:
                via_exclude_silk.append(g)

    # Build static obstacle grid: int16[(K+1), L, H, W]
    # 0 = free, -1 = hard wall, >0 = owned by net_id (passable only by that net)
    static = np.zeros((K + 1, L, H, W), dtype=np.int16)
    clr_mm = clearance_um / 1000.0
    hole_clr_mm = hole_clr_um / 1000.0
    edge_clr_mm = edge_clr_um / 1000.0
    via_od_mm = via_od_um / 1000.0
    via_drill_mm = via_drill_um / 1000.0
    h2h_mm = hole_to_hole_um / 1000.0
    # Exact Shapely intersects_xy rasterization needs only a tiny 7 um cushion (no 0.5-pixel PIL bloat!)
    grid_pad_mm = 0.007

    # 1. Board boundary + holes + rule areas per track width class
    holes_u = sh.unary_union(holes) if holes else sh.Polygon()
    slot_u = sh.unary_union(slot_holes) if slot_holes else sh.Polygon()
    slot_clr_mm = dru_slot_hole_um / 1000.0
    for wi, w_um in enumerate(width_um):
        hw = (w_um / 1000.0) / 2.0
        allowed_w = board_poly.buffer(-(edge_clr_mm + hw + grid_pad_mm))
        inside = _rasterize_geom(allowed_w, x0_mm, y0_mm, step_mm, W, H)
        wall = ~inside
        if not holes_u.is_empty:
            wall |= _rasterize_geom(holes_u.buffer(hole_clr_mm + hw + grid_pad_mm, quad_segs=12), x0_mm, y0_mm, step_mm, W, H)
        slot_wall = _rasterize_geom(slot_u.buffer(slot_clr_mm + hw + grid_pad_mm, quad_segs=12), x0_mm, y0_mm, step_mm, W, H) if (not slot_u.is_empty and slot_clr_mm > hole_clr_mm) else None
        for li in range(L):
            lw = wall.copy()
            if slot_wall is not None and route_layers[li].startswith("In"):
                lw |= slot_wall
            if keep_tracks[li]:
                ku = sh.unary_union(keep_tracks[li]).buffer(hw + 0.015, quad_segs=8)
                lw |= _rasterize_geom(ku, x0_mm, y0_mm, step_mm, W, H)
            static[wi, li, lw] = -1

    # 2. Via layer (class K, stored in static[K, 0]): edge, holes, keep_vias, paste/artwork!
    via_edge = board_poly.buffer(-(edge_clr_mm + via_od_mm / 2.0 + grid_pad_mm))
    vwall = ~_rasterize_geom(via_edge, x0_mm, y0_mm, step_mm, W, H)
    if not holes_u.is_empty:
        v_hole_buf = max(hole_clr_mm + via_od_mm / 2.0, h2h_mm + via_drill_mm / 2.0) + grid_pad_mm
        vwall |= _rasterize_geom(holes_u.buffer(v_hole_buf, quad_segs=12), x0_mm, y0_mm, step_mm, W, H)
    if not slot_u.is_empty and slot_clr_mm > hole_clr_mm:
        vwall |= _rasterize_geom(slot_u.buffer(slot_clr_mm + via_od_mm / 2.0 + grid_pad_mm, quad_segs=12), x0_mm, y0_mm, step_mm, W, H)
    if keep_vias:
        vwall |= _rasterize_geom(sh.unary_union(keep_vias).buffer(via_od_mm / 2.0 + 0.01, quad_segs=8), x0_mm, y0_mm, step_mm, W, H)
    if via_exclude_paste:
        # Strict paste/mask-window exclusion (zero via-in-paste wicking or mask bridge!)
        vwall |= _rasterize_geom(sh.unary_union(via_exclude_paste).buffer(via_drill_mm / 2.0 + 0.08, quad_segs=8), x0_mm, y0_mm, step_mm, W, H)
    if via_exclude_silk:
        # Exact bore exclusion for permanent artwork silkscreen without walling off tight SMD ground islands!
        vwall |= _rasterize_geom(sh.unary_union(via_exclude_silk).buffer(via_drill_mm / 2.0 + 0.015, quad_segs=8), x0_mm, y0_mm, step_mm, W, H)
    via_exclude_extra = via_exclude_paste + via_exclude_silk
    static[K, 0, vwall] = -1

    # 3. Stamp every copper pad into static[wi, li] and static[K, 0] with net ownership!
    # Unconnected/NC pads (nid == 0) become hard -1 walls for everyone!
    for pinfo in pads.values():
        owner = pinfo.net_id if pinfo.net_id > 0 else -1
        pclr = max(clr_mm, pinfo.clearance_mm)
        for li, pg in pinfo.cu_polys.items():
            for wi, w_um in enumerate(width_um):
                hw = (w_um / 1000.0) / 2.0
                buf = pg.buffer(pclr + hw + grid_pad_mm, quad_segs=10)
                m = _rasterize_geom(buf, x0_mm, y0_mm, step_mm, W, H)
                cur = static[wi, li, m]
                if owner < 0:
                    static[wi, li, m] = -1
                else:
                    static[wi, li, m] = np.where((cur == 0) | (cur == owner), owner, -1)
            # Also block foreign through-vias near this pad!
            vbuf = pg.buffer(pclr + via_od_mm / 2.0 + grid_pad_mm, quad_segs=10)
            vm = _rasterize_geom(vbuf, x0_mm, y0_mm, step_mm, W, H)
            cur_v = static[K, 0, vm]
            if owner < 0:
                static[K, 0, vm] = -1
            else:
                static[K, 0, vm] = np.where((cur_v == 0) | (cur_v == owner), owner, -1)

    # 4. Enforce 1-cell border guard & map every connected pad to a BFS-verified reachable grid node!
    static[:, :, 0, :] = -1
    static[:, :, H - 1, :] = -1
    static[:, :, :, 0] = -1
    static[:, :, :, W - 1] = -1

    from collections import deque as _deque

    def is_open_component(li: int, ix: int, iy: int, nid: int, min_cells: int = 24) -> bool:
        """Verify (ix, iy) on layer li belongs to a real routable open region (>= min_cells), not a trapped 2-cell pocket!"""
        s0 = static[0, li]
        if not (s0[iy, ix] == 0 or s0[iy, ix] == nid):
            return False
        vis = {(ix, iy)}
        q = _deque([(ix, iy)])
        while q and len(vis) < min_cells:
            cx, cy = q.popleft()
            # 8-connected BFS so valid 45-deg diagonal escapes (e.g. MEMS mic corners!) count as open!
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                nx_, ny_ = cx + dx, cy + dy
                if 1 <= nx_ < W - 1 and 1 <= ny_ < H - 1 and (nx_, ny_) not in vis:
                    v = s0[ny_, nx_]
                    if v == 0 or v == nid:
                        vis.add((nx_, ny_))
                        q.append((nx_, ny_))
        return len(vis) >= min_cells

    # Build per-layer pad/hole/keepout STRtrees for checking continuous radial escape stubs
    pad_trees = {}
    for li in range(L):
        items_li = [(p.net_id, p.cu_polys[li], max(clr_mm, p.clearance_mm)) for p in pads.values() if li in p.cu_polys]
        for hg in holes:
            items_li.append((-1, hg, hole_clr_mm))
        for kg in keep_tracks[li]:
            items_li.append((-1, kg, 0.010))
        pad_trees[li] = (items_li, sh.STRtree([x[1] for x in items_li]) if items_li else None)

    def stub_is_clean(li: int, nid: int, p0: Tuple[float, float], p1: Tuple[float, float], p_clr_mm: float = 0.0, pad_poly: Optional[sh.Geometry] = None) -> bool:
        if math.hypot(p0[0] - p1[0], p0[1] - p1[1]) < 1e-4:
            return True
        seg = sh.LineString([p0, p1])
        # Only test the portion of the escape stub that extends OUTSIDE the pad's own copper polygon!
        # (Prevents false rejection on MEMS mics/connectors whose pad sits 0.21 mm from its own acoustic/locator hole.)
        ext_seg = seg.difference(pad_poly) if (pad_poly is not None and not pad_poly.is_empty) else seg
        if ext_seg.is_empty:
            return True
        hw = (width_um[0] / 1000.0) / 2.0
        if not board_poly.buffer(-(edge_clr_mm + hw + 0.004)).covers(ext_seg):
            return False
        items_li, tree_li = pad_trees[li]
        if tree_li is not None:
            for q in tree_li.query(ext_seg, predicate="dwithin", distance=max(clr_mm, hole_clr_mm, p_clr_mm) + hw + 0.15):
                onid, og, oclr = items_li[q]
                if onid == nid and nid > 0:
                    continue
                if ext_seg.distance(og) < max(oclr, p_clr_mm) + hw + 0.003:
                    return False
        return True

    # Footprint centers to guide radial outward fan-out on fine-pitch QFNs / TSSOPs / LGAs!
    fp_centers = {fp.GetReference(): (fp.GetPosition().x / NM, fp.GetPosition().y / NM) for fp in b.GetFootprints()}

    pin_nodes: Dict[str, Tuple[int, List[Tuple[float, float]]]] = {}
    N = W * H
    for key, pinfo in pads.items():
        if pinfo.net_id <= 0 or not pinfo.layers:
            continue
        px, py = pinfo.xy_mm
        gx = int(round((px - x0_mm) / step_mm))
        gy = int(round((py - y0_mm) / step_mm))
        nid = pinfo.net_id
        best = None
        for li in pinfo.layers:
            found_pt = None
            # 1. Try local concentric ring up to 10 cells first (short direct entry!)
            for rad in range(0, 11):
                cands = []
                for dy in range(-rad, rad + 1):
                    for dx in range(-rad, rad + 1):
                        if max(abs(dx), abs(dy)) != rad:
                            continue
                        ix, iy = gx + dx, gy + dy
                        if 1 <= ix < W - 1 and 1 <= iy < H - 1:
                            sv = static[0, li, iy, ix]
                            if sv == 0 or sv == nid:
                                nx_mm = x0_mm + ix * step_mm
                                ny_mm = y0_mm + iy * step_mm
                                cands.append((math.hypot(nx_mm - px, ny_mm - py), ix, iy, nx_mm, ny_mm))
                cands.sort()
                for _, ix, iy, nx_mm, ny_mm in cands:
                    if not is_open_component(li, ix, iy, nid):
                        continue
                    if not stub_is_clean(li, nid, (px, py), (nx_mm, ny_mm), pinfo.clearance_mm, pinfo.cu_polys.get(li)):
                        continue
                    found_pt = (li * N + iy * W + ix, [(px, py), (nx_mm, ny_mm)] if math.hypot(nx_mm - px, ny_mm - py) > 1e-4 else [])
                    break
                if found_pt is not None:
                    break

            # 2. Automatic fine-pitch radial fan-out escape (handles 0.4-0.5 mm QFNs/TSSOPs/LGAs & MEMS mics like MK1/MK2/U4/U5!)
            if found_pt is None:
                fcx, fcy = fp_centers.get(pinfo.ref, (px, py))
                base_ang = math.atan2(py - fcy, px - fcx) if math.hypot(px - fcx, py - fcy) > 0.05 else 0.0
                angles = [base_ang + k_a * (math.pi / 8.0) for k_a in (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8)]
                for dist_mm in (0.28, 0.40, 0.55, 0.70, 0.85, 1.05, 1.30, 1.60, 2.00):
                    for ang in angles:
                        tx_mm = px + dist_mm * math.cos(ang)
                        ty_mm = py + dist_mm * math.sin(ang)
                        ix = int(round((tx_mm - x0_mm) / step_mm))
                        iy = int(round((ty_mm - y0_mm) / step_mm))
                        if not (1 <= ix < W - 1 and 1 <= iy < H - 1):
                            continue
                        if not is_open_component(li, ix, iy, nid):
                            continue
                        nx_mm = x0_mm + ix * step_mm
                        ny_mm = y0_mm + iy * step_mm
                        if not stub_is_clean(li, nid, (px, py), (nx_mm, ny_mm), pinfo.clearance_mm, pinfo.cu_polys.get(li)):
                            continue
                        # Reserve this fan-out stub in static so no foreign net crosses it!
                        stub_seg = sh.LineString([(px, py), (nx_mm, ny_mm)])
                        for wi, w_um in enumerate(width_um):
                            hw_w = (w_um / 1000.0) / 2.0
                            sm = _rasterize_geom(stub_seg.buffer(max(clr_mm, pinfo.clearance_mm) + hw_w + grid_pad_mm, quad_segs=8), x0_mm, y0_mm, step_mm, W, H)
                            cur_s = static[wi, li, sm]
                            static[wi, li, sm] = np.where((cur_s == 0) | (cur_s == nid), nid, -1)
                        static[0, li, iy, ix] = nid
                        found_pt = (li * N + iy * W + ix, [(px, py), (nx_mm, ny_mm)])
                        break
                    if found_pt is not None:
                        break

            if found_pt is not None:
                best = found_pt
                break
        if best is None:
            li = pinfo.layers[0]
            ix = max(1, min(W - 2, gx))
            iy = max(1, min(H - 2, gy))
            static[0, li, iy, ix] = nid
            best = (li * N + iy * W + ix, [(px, py), (x0_mm + ix * step_mm, y0_mm + iy * step_mm)])
        pin_nodes[key] = best

    return ExtractedBoard(
        pcb_path=pcb_path,
        copper_count=copper_count,
        route_layers=route_layers,
        route_layer_ids=route_layer_ids,
        plane_nets=dict(plane_nets),
        pour_nets=pour_nets,
        board_poly=board_poly,
        step_um=step_um,
        x0_mm=x0_mm,
        y0_mm=y0_mm,
        W=W,
        H=H,
        width_um=width_um,
        clearance_um=clearance_um,
        via_od_um=via_od_um,
        via_drill_um=via_drill_um,
        hole_clr_um=hole_clr_um,
        hole_to_hole_um=hole_to_hole_um,
        edge_clr_um=edge_clr_um,
        net_ids=net_ids,
        id_to_net=id_to_net,
        pads=pads,
        net_pads=dict(net_pads),
        static=static,
        holes=holes,
        keep_tracks=keep_tracks,
        keep_vias=keep_vias,
        via_exclude_extra=via_exclude_extra,
        pin_nodes=pin_nodes,
        slot_holes=slot_holes,
        slot_clr_mm=slot_clr_mm,
    )
