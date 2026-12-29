"""Universal KiCad 10 native board extractor and exact Shapely pixel-center obstacle builder."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
import logging
import math
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import shapely as sh
from shapely.affinity import rotate

from slime._kicad import (
    append_kicad_zones_sexpr,
    extract_kicad_zones_sexpr,
    pcbnew,
    shape_poly_set_to_shapely,
)
from slime.config import DEFAULT_MARGINS, NM
from slime.io_utils import atomic_write_text

log = logging.getLogger(__name__)

_INT16_MAX = 32767
_DRU_COMMENT_RE = re.compile(r"#[^\n]*")
_DRU_HOLE_CLR_RE = re.compile(r"hole_clearance\s*\(\s*min\s+([0-9.]+)\s*(mm|um)\b", re.IGNORECASE)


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
    # Optional metadata cached from the single LoadBoard pass (defaults empty for backward compat)
    rule_keepouts: List[Tuple[Set[int], bool, bool, sh.Geometry]] = field(default_factory=list)
    fp_bodies: List[sh.Geometry] = field(default_factory=list)
    pin_node_fallbacks: List[str] = field(default_factory=list)


def _poly_set_to_shapely(ps) -> sh.Geometry:
    """Convert a KiCad SHAPE_POLY_SET to a Shapely geometry in mm, preserving interior holes."""
    g = shape_poly_set_to_shapely(ps, unit="mm", fix_invalid=True, allow_empty=True)
    if g.is_empty:
        return sh.Polygon()
    return g


def restore_donor_copper_zones(target_pcb: Path, donor_pcb: Path) -> int:
    """Copy non-rule copper pour zone definitions from donor_pcb into target_pcb if target lacks pours.

    Preserves ALL target footprints, poses, and rule areas (including translated L1 LX relief!).
    """
    k = pcbnew()
    bt = k.LoadBoard(str(target_pcb))
    existing_pours = [z for z in bt.Zones() if not z.GetIsRuleArea()]
    if existing_pours:
        return len(existing_pours)

    bd = k.LoadBoard(str(donor_pcb))
    donor_pours = [z for z in bd.Zones() if not z.GetIsRuleArea()]
    if not donor_pours:
        return 0

    t_text = target_pcb.read_text(encoding="utf-8")
    d_text = donor_pcb.read_text(encoding="utf-8")
    added = extract_kicad_zones_sexpr(d_text, include_keepouts=False, strip_filled=True)
    if not added:
        return 0

    merged = append_kicad_zones_sexpr(t_text, added)
    atomic_write_text(target_pcb, merged)

    # Re-open with pcbnew to normalize net IDs of the restored zones by net name & save cleanly
    b2 = k.LoadBoard(str(target_pcb))
    by_name = {b2.FindNet(i).GetNetname(): b2.FindNet(i) for i in range(b2.GetNetCount()) if b2.FindNet(i)}
    cnt = 0
    for z in b2.Zones():
        if not z.GetIsRuleArea():
            nn = z.GetNetname()
            if nn in by_name:
                z.SetNet(by_name[nn])
            elif nn:
                log.warning("Restored donor zone references net %r which is missing from %s", nn, target_pcb.name)
            cnt += 1
    if not k.SaveBoard(str(target_pcb), b2, True):
        raise RuntimeError(f"KiCad SaveBoard failed for {target_pcb}")
    return cnt


def _rasterize_geom(geom: sh.Geometry, x0_mm: float, y0_mm: float, step_mm: float, W: int, H: int) -> np.ndarray:
    """Exact pixel-center rasterization via Shapely intersects_xy over the geometry's local bbox.

    Zero 0.5-pixel rounding error: allows a tight safety cushion instead of 40 um bloat,
    keeping fine-pitch diagonal escapes wide open while guaranteeing 0 DRC misses.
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
    pcb_path = Path(pcb_path)
    if not pcb_path.is_file():
        raise FileNotFoundError(f"Board file not found: {pcb_path}")
    if step_um <= 0:
        raise ValueError(f"step_um must be positive, got {step_um!r}")

    k = pcbnew()
    b = k.LoadBoard(str(pcb_path))
    ds = b.GetDesignSettings()

    copper_count = int(b.GetCopperLayerCount())
    max_layer_id = int(getattr(k, "PCB_LAYER_ID_COUNT", 64))
    # Sort copper layers in physical stackup order: F.Cu -> In1.Cu -> In2.Cu -> ... -> B.Cu
    raw_cu = [
        (lid, b.GetLayerName(lid))
        for lid in range(max_layer_id)
        if b.IsLayerEnabled(lid) and k.IsCopperLayer(lid)
    ]

    def stack_order(item):
        _, ln = item
        if ln == "F.Cu":
            return (0, 0)
        if ln == "B.Cu":
            return (2, 0)
        if ln.startswith("In") and ln.endswith(".Cu"):
            try:
                return (1, int(ln[2:-3]))
            except ValueError:
                return (1, 99)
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
        # Standard 6L rule: In1.Cu and In4.Cu are unbroken GND reference planes
        ded_set = {"In1.Cu", "In4.Cu"}
    elif copper_count == 4:
        ded_set = {"In1.Cu"}
    else:
        ded_set = set()

    for ln in sorted(ded_set):
        for nn in zones_by_layer.get(ln, ()):
            plane_nets[nn].append(ln)
    # On 6L, In3.Cu non-GND plane is still routable if needed with higher layer cost
    if copper_count >= 6 and dedicated_plane_layers is None:
        for nn in zones_by_layer.get("In3.Cu", ()):
            if nn not in ("GND", ""):
                plane_nets[nn].append("In3.Cu")

    route_layers = [ln for _, ln in all_cu if ln not in ded_set]
    route_layer_ids = [lid for lid, ln in all_cu if ln not in ded_set]
    if not route_layers:
        raise ValueError(f"No routable copper layers remain after excluding {sorted(ded_set)}")
    L = len(route_layers)

    # Design rules from KiCad board settings (converted to microns)
    min_track_um = max(100, round(ds.m_TrackMinWidth / 1000))
    clearance_um = max(100, round(ds.GetSmallestClearanceValue() / 1000))
    via_od_um = via_od_override_um or max(350, round(ds.m_ViasMinSize / 1000))
    via_drill_um = via_drill_override_um or max(150, round(ds.m_MinThroughDrill / 1000))
    hole_clr_um = max(180, round(ds.m_HoleClearance / 1000))
    hole_to_hole_um = max(220, round(ds.m_HoleToHoleMin / 1000))
    edge_clr_um = max(250, round(ds.m_CopperEdgeClearance / 1000))

    # Parse optional .kicad_dru custom hole clearance floors conservatively (stripping # comments)
    dru_path = pcb_path.with_suffix(".kicad_dru")
    dru_hole_um = hole_clr_um
    dru_slot_hole_um = hole_clr_um
    if dru_path.is_file():
        dru_txt = _DRU_COMMENT_RE.sub("", dru_path.read_text(encoding="utf-8", errors="replace"))
        for m in _DRU_HOLE_CLR_RE.finditer(dru_txt):
            raw_val = float(m.group(1))
            unit = m.group(2).lower()
            val_um = round(raw_val * 1000.0) if unit == "mm" else round(raw_val)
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
    else:
        width_um = [int(w) for w in width_um]
    if not width_um or any(w <= 0 for w in width_um):
        raise ValueError(f"width_um must contain positive ints, got {width_um!r}")
    K = len(width_um)

    # Board outline polygon (with interior slots)
    outlines = k.SHAPE_POLY_SET()
    b.GetBoardPolygonOutlines(outlines, False)
    board_poly = _poly_set_to_shapely(outlines)
    if board_poly.is_empty:
        raise ValueError(f"Board outline polygon is empty for {pcb_path}")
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

    # Count net pad multiplicity first so multi-pad 'unconnected-*' mechanical nets are preserved
    raw_net_counts: Dict[str, int] = defaultdict(int)
    footprints = sorted(b.GetFootprints(), key=lambda f: f.GetReference())
    for fp in footprints:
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
            if next_id > _INT16_MAX:
                raise ValueError(f"Board exceeds int16_t net-id limit ({_INT16_MAX})")
            net_ids[nn] = next_id
            id_to_net[next_id] = nn
            next_id += 1
        return net_ids[nn]

    # Extract all pads, holes, rule areas, footprint bodies, and silk/paste exclusions
    pads: Dict[str, PadInfo] = {}
    net_pads: Dict[str, List[str]] = defaultdict(list)
    holes: List[sh.Geometry] = []
    slot_holes: List[sh.Geometry] = []
    via_exclude_paste: List[sh.Geometry] = []
    via_exclude_silk: List[sh.Geometry] = []
    fp_bodies: List[sh.Geometry] = []
    fp_centers: Dict[str, Tuple[float, float]] = {}
    seen_pad_keys: Dict[str, int] = defaultdict(int)

    for fp in footprints:
        ref = fp.GetReference()
        fp_pos = fp.GetPosition()
        fp_centers[ref] = (fp_pos.x / NM, fp_pos.y / NM)
        fp_pads = list(fp.Pads())
        if len(fp_pads) >= 6 and not ref.startswith("J"):
            bb = fp.GetBoundingBox(False, False)
            fp_bodies.append(sh.box(bb.GetLeft() / NM, bb.GetTop() / NM, bb.GetRight() / NM, bb.GetBottom() / NM))

        fp_clr = (fp.GetLocalClearance() or 0) if hasattr(fp, "GetLocalClearance") else 0
        for pd in fp_pads:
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
                    ang = pd.GetOrientationDegrees()
                    if dx_mm >= dy_mm:
                        half = (dx_mm - dy_mm) / 2.0
                        seg = sh.LineString([(xy[0] - half, xy[1]), (xy[0] + half, xy[1])])
                        r = dy_mm / 2.0
                    else:
                        half = (dy_mm - dx_mm) / 2.0
                        seg = sh.LineString([(xy[0], xy[1] - half), (xy[0], xy[1] + half)])
                        r = dx_mm / 2.0
                    drill_poly = rotate(seg, -ang, origin=xy).buffer(r, quad_segs=16)
                    if is_pth:
                        slot_holes.append(drill_poly)
                holes.append(drill_poly)

            # Exclude vias from solder paste openings (prevents via-in-pad paste wicking)
            for p_lid in (k.F_Paste, k.B_Paste):
                if p_lid in lset:
                    ps = k.SHAPE_POLY_SET()
                    pd.TransformShapeToPolygon(ps, p_lid, 0, 15_000, k.ERROR_OUTSIDE)
                    pg = _poly_set_to_shapely(ps)
                    if not pg.is_empty:
                        via_exclude_paste.append(pg)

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

    # Rule areas (layer-scoped keepout zones for tracks and vias, preserving holes)
    keep_tracks: Dict[int, List[sh.Geometry]] = {i: [] for i in range(L)}
    keep_vias: List[sh.Geometry] = []
    rule_keepouts: List[Tuple[Set[int], bool, bool, sh.Geometry]] = []
    for z in b.Zones():
        if not z.GetIsRuleArea():
            continue
        zp = _poly_set_to_shapely(z.Outline())
        if zp.is_empty:
            continue
        zlids = set(z.GetLayerSet().Seq())
        no_tr = bool(z.GetDoNotAllowTracks())
        no_via = bool(z.GetDoNotAllowVias())
        r_idxs = {li for li, klid in enumerate(route_layer_ids) if klid in zlids}
        if no_tr or no_via:
            rule_keepouts.append((r_idxs, no_tr, no_via, zp))
        if no_tr:
            for li in r_idxs:
                keep_tracks[li].append(zp)
        if no_via:
            keep_vias.append(zp)

    # Protect board-level silkscreen drawings from vias and mask openings from tracks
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
    grid_pad_mm = DEFAULT_MARGINS.raster_cushion_mm

    # 1. Board boundary + holes + rule areas per track width class
    holes_u = sh.unary_union(holes) if holes else sh.Polygon()
    slot_u = sh.unary_union(slot_holes) if slot_holes else sh.Polygon()
    slot_clr_mm = dru_slot_hole_um / 1000.0
    keep_u_by_lay = {li: sh.unary_union(keep_tracks[li]) for li in range(L) if keep_tracks[li]}
    for wi, w_um in enumerate(width_um):
        hw = (w_um / 1000.0) / 2.0
        allowed_w = board_poly.buffer(-(edge_clr_mm + hw + grid_pad_mm))
        inside = _rasterize_geom(allowed_w, x0_mm, y0_mm, step_mm, W, H)
        wall = ~inside
        if not holes_u.is_empty:
            wall |= _rasterize_geom(
                holes_u.buffer(hole_clr_mm + hw + grid_pad_mm, quad_segs=12),
                x0_mm, y0_mm, step_mm, W, H,
            )
        slot_wall = (
            _rasterize_geom(
                slot_u.buffer(slot_clr_mm + hw + grid_pad_mm, quad_segs=12),
                x0_mm, y0_mm, step_mm, W, H,
            )
            if (not slot_u.is_empty and slot_clr_mm > hole_clr_mm)
            else None
        )
        for li in range(L):
            lw = wall.copy()
            if slot_wall is not None and route_layers[li].startswith("In"):
                lw |= slot_wall
            if li in keep_u_by_lay:
                ku = keep_u_by_lay[li].buffer(hw + 0.015, quad_segs=8)
                lw |= _rasterize_geom(ku, x0_mm, y0_mm, step_mm, W, H)
            static[wi, li, lw] = -1

    # 2. Via layer (class K, stored in static[K, 0]): edge, holes, keep_vias, paste/artwork
    via_edge = board_poly.buffer(-(edge_clr_mm + via_od_mm / 2.0 + grid_pad_mm))
    vwall = ~_rasterize_geom(via_edge, x0_mm, y0_mm, step_mm, W, H)
    if not holes_u.is_empty:
        v_hole_buf = max(hole_clr_mm + via_od_mm / 2.0, h2h_mm + via_drill_mm / 2.0) + grid_pad_mm
        vwall |= _rasterize_geom(holes_u.buffer(v_hole_buf, quad_segs=12), x0_mm, y0_mm, step_mm, W, H)
    if not slot_u.is_empty and slot_clr_mm > hole_clr_mm:
        vwall |= _rasterize_geom(
            slot_u.buffer(slot_clr_mm + via_od_mm / 2.0 + grid_pad_mm, quad_segs=12),
            x0_mm, y0_mm, step_mm, W, H,
        )
    if keep_vias:
        vwall |= _rasterize_geom(
            sh.unary_union(keep_vias).buffer(via_od_mm / 2.0 + 0.01, quad_segs=8),
            x0_mm, y0_mm, step_mm, W, H,
        )
    if via_exclude_paste:
        vwall |= _rasterize_geom(
            sh.unary_union(via_exclude_paste).buffer(via_drill_mm / 2.0 + 0.08, quad_segs=8),
            x0_mm, y0_mm, step_mm, W, H,
        )
    if via_exclude_silk:
        vwall |= _rasterize_geom(
            sh.unary_union(via_exclude_silk).buffer(via_drill_mm / 2.0 + 0.015, quad_segs=8),
            x0_mm, y0_mm, step_mm, W, H,
        )
    via_exclude_extra = via_exclude_paste + via_exclude_silk
    static[K, 0, vwall] = -1

    # 3. Stamp every copper pad into static[wi, li] and static[K, 0] with net ownership
    # Unconnected/NC pads (nid == 0) become hard -1 walls for everyone
    for pinfo in pads.values():
        owner = pinfo.net_id if pinfo.net_id > 0 else -1
        pclr = max(clr_mm, pinfo.clearance_mm)
        for li, pg in pinfo.cu_polys.items():
            for wi, w_um in enumerate(width_um):
                hw = (w_um / 1000.0) / 2.0
                buf = pg.buffer(pclr + hw + grid_pad_mm, quad_segs=10)
                m = _rasterize_geom(buf, x0_mm, y0_mm, step_mm, W, H)
                if owner < 0:
                    static[wi, li, m] = -1
                else:
                    cur = static[wi, li, m]
                    static[wi, li, m] = np.where((cur == 0) | (cur == owner), owner, -1)
            vbuf = pg.buffer(pclr + via_od_mm / 2.0 + grid_pad_mm, quad_segs=10)
            vm = _rasterize_geom(vbuf, x0_mm, y0_mm, step_mm, W, H)
            if owner < 0:
                static[K, 0, vm] = -1
            else:
                cur_v = static[K, 0, vm]
                static[K, 0, vm] = np.where((cur_v == 0) | (cur_v == owner), owner, -1)

    # 4. Enforce 1-cell border guard & map every connected pad to a BFS-verified reachable grid node
    static[:, :, 0, :] = -1
    static[:, :, H - 1, :] = -1
    static[:, :, :, 0] = -1
    static[:, :, :, W - 1] = -1

    def is_open_component(li: int, ix: int, iy: int, nid: int, min_cells: int = 24) -> bool:
        s0 = static[0, li]
        if not (s0[iy, ix] == 0 or s0[iy, ix] == nid):
            return False
        vis = {(ix, iy)}
        q = deque([(ix, iy)])
        while q and len(vis) < min_cells:
            cx, cy = q.popleft()
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                nx_, ny_ = cx + dx, cy + dy
                if 1 <= nx_ < W - 1 and 1 <= ny_ < H - 1 and (nx_, ny_) not in vis:
                    v = s0[ny_, nx_]
                    if v == 0 or v == nid:
                        vis.add((nx_, ny_))
                        q.append((nx_, ny_))
        return len(vis) >= min_cells

    # Build per-layer pad/hole/keepout STRtrees with max foreign clearance for exact dwithin bound
    pad_trees: Dict[int, Tuple[List[Tuple[int, sh.Geometry, float]], Optional[sh.STRtree], float]] = {}
    for li in range(L):
        items_li: List[Tuple[int, sh.Geometry, float]] = [
            (p.net_id, p.cu_polys[li], max(clr_mm, p.clearance_mm))
            for p in pads.values() if li in p.cu_polys
        ]
        for hg in holes:
            items_li.append((-1, hg, hole_clr_mm))
        if route_layers[li].startswith("In") and slot_holes and slot_clr_mm > hole_clr_mm:
            for sg in slot_holes:
                items_li.append((-1, sg, slot_clr_mm))
        for kg in keep_tracks[li]:
            items_li.append((-1, kg, DEFAULT_MARGINS.stub_probe_cushion_mm))
        max_oclr = max((x[2] for x in items_li), default=clr_mm)
        pad_trees[li] = (items_li, sh.STRtree([x[1] for x in items_li]) if items_li else None, max_oclr)

    def stub_is_clean(
        li: int,
        nid: int,
        p0: Tuple[float, float],
        p1: Tuple[float, float],
        p_clr_mm: float = 0.0,
        pad_poly: Optional[sh.Geometry] = None,
    ) -> bool:
        if math.hypot(p0[0] - p1[0], p0[1] - p1[1]) < 1e-4:
            return True
        seg = sh.LineString([p0, p1])
        ext_seg = seg.difference(pad_poly) if (pad_poly is not None and not pad_poly.is_empty) else seg
        if ext_seg.is_empty:
            return True
        hw = (width_um[0] / 1000.0) / 2.0
        if not board_poly.buffer(-(edge_clr_mm + hw + 0.004)).covers(ext_seg):
            return False
        items_li, tree_li, max_oclr = pad_trees[li]
        if tree_li is not None:
            q_dist = max(max_oclr, p_clr_mm) + hw + DEFAULT_MARGINS.stub_probe_cushion_mm + 0.01
            for q in tree_li.query(ext_seg, predicate="dwithin", distance=q_dist):
                onid, og, oclr = items_li[q]
                if onid == nid and nid > 0:
                    continue
                if ext_seg.distance(og) < max(oclr, p_clr_mm) + hw + 0.003:
                    return False
        return True

    pin_nodes: Dict[str, Tuple[int, List[Tuple[float, float]]]] = {}
    pin_node_fallbacks: List[str] = []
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
            # 1. Local concentric ring up to 10 cells first (short direct entry)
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
                    found_pt = (
                        li * N + iy * W + ix,
                        [(px, py), (nx_mm, ny_mm)] if math.hypot(nx_mm - px, ny_mm - py) > 1e-4 else [],
                    )
                    break
                if found_pt is not None:
                    break

            # 2. Radial fan-out escape for fine-pitch QFNs/TSSOPs/LGAs & MEMS mics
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
                        stub_seg = sh.LineString([(px, py), (nx_mm, ny_mm)])
                        for wi, w_um in enumerate(width_um):
                            hw_w = (w_um / 1000.0) / 2.0
                            sm = _rasterize_geom(
                                stub_seg.buffer(max(clr_mm, pinfo.clearance_mm) + hw_w + grid_pad_mm, quad_segs=8),
                                x0_mm, y0_mm, step_mm, W, H,
                            )
                            cur_s = static[wi, li, sm]
                            static[wi, li, sm] = np.where((cur_s == 0) | (cur_s == nid), nid, -1)
                        if static[0, li, iy, ix] == 0:
                            static[0, li, iy, ix] = nid
                        found_pt = (li * N + iy * W + ix, [(px, py), (nx_mm, ny_mm)])
                        break
                    if found_pt is not None:
                        break

            if found_pt is not None:
                best = found_pt
                break

        if best is None:
            # Never silently clobber a -1 hard wall or foreign net cell!
            pin_node_fallbacks.append(key)
            li_fb = pinfo.layers[0]
            ix_fb = max(1, min(W - 2, gx))
            iy_fb = max(1, min(H - 2, gy))
            found_safe = None
            for li in pinfo.layers:
                for rad in range(0, 6):
                    for dy in range(-rad, rad + 1):
                        for dx in range(-rad, rad + 1):
                            ix, iy = gx + dx, gy + dy
                            if 1 <= ix < W - 1 and 1 <= iy < H - 1:
                                sv = static[0, li, iy, ix]
                                if sv == 0 or sv == nid:
                                    found_safe = (li, ix, iy)
                                    break
                        if found_safe is not None:
                            break
                    if found_safe is not None:
                        break
                if found_safe is not None:
                    break
            if found_safe is not None:
                li_fb, ix_fb, iy_fb = found_safe
                if static[0, li_fb, iy_fb, ix_fb] == 0:
                    static[0, li_fb, iy_fb, ix_fb] = nid
                log.warning(
                    "Pad %s (net %s) fell back to unverified passable cell (%d,%d) on layer %s",
                    key, pinfo.net, ix_fb, iy_fb, route_layers[li_fb],
                )
            else:
                log.warning(
                    "Pad %s (net %s) has no passable escape cell; leaving static grid walls intact",
                    key, pinfo.net,
                )
            best = (
                li_fb * N + iy_fb * W + ix_fb,
                [(px, py), (x0_mm + ix_fb * step_mm, y0_mm + iy_fb * step_mm)],
            )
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
        rule_keepouts=rule_keepouts,
        fp_bodies=fp_bodies,
        pin_node_fallbacks=pin_node_fallbacks,
    )
