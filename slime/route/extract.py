"""Universal KiCad 10 native board extractor and exact Shapely pixel-center obstacle builder."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
import fnmatch
import logging
import math
from pathlib import Path
import sys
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
from slime.route.config import DEFAULT_MAX_GRID_CELLS

log = logging.getLogger(__name__)

_INT16_MAX = 32767
_MAX_NETCLASS_CLR_BUMP_UM = 60


def effective_via_clearance_um(
    eb: ExtractedBoard,
    via_od_um: Optional[int] = None,
    via_drill_um: Optional[int] = None,
) -> int:
    """Single source of truth for via-to-copper clearance accounting for KiCad hole_clearance."""
    od = eb.via_od_um if via_od_um is None else via_od_um
    drl = eb.via_drill_um if via_drill_um is None else via_drill_um
    return max(eb.clearance_um, eb.hole_clr_um - (od - drl) // 2)


def effective_via_clearance_mm(
    eb: ExtractedBoard,
    via_od_mm: Optional[float] = None,
    via_drill_mm: Optional[float] = None,
    *,
    clr_mm: Optional[float] = None,
    hole_clr_mm: Optional[float] = None,
) -> float:
    """Float-mm counterpart of `effective_via_clearance_um` for Shapely geometry checks."""
    clr = (eb.clearance_um / 1000.0) if clr_mm is None else clr_mm
    hclr = (eb.hole_clr_um / 1000.0) if hole_clr_mm is None else hole_clr_mm
    vrad = (eb.via_od_um / 2000.0) if via_od_mm is None else (0.5 * via_od_mm)
    drad = (eb.via_drill_um / 2000.0) if via_drill_mm is None else (0.5 * via_drill_mm)
    return max(clr, hclr + drad - vrad)
def effective_via_to_via_mm(eb: "ExtractedBoard") -> float:
    """Minimum legal center-to-center distance between two distinct-net through-vias (KiCad 10 DRC exact).

    Satisfies simultaneously:
    - copper-to-copper: `via_od + clearance`
    - hole-to-hole: `via_drill + hole_to_hole`
    - hole-to-copper (`hole_clearance` against foreign via barrel/annular ring): `0.5*(via_od + via_drill) + hole_clr`
    """
    clr = eb.clearance_um / 1000.0
    hclr = max(eb.hole_clr_um, eb.clearance_um) / 1000.0
    od = eb.via_od_um / 1000.0
    drill = eb.via_drill_um / 1000.0
    h2h = eb.hole_to_hole_um / 1000.0
    return max(od + clr, drill + h2h, 0.5 * (od + drill) + hclr)


def _drawing_to_shapely(k, item, layer_id: int) -> sh.Geometry:
    """Convert a KiCad board/footprint graphic or text item on `layer_id` into Shapely geometry."""
    if hasattr(item, "Cast"):
        item = item.Cast()
    ps = k.SHAPE_POLY_SET()
    if hasattr(item, "TransformTextToPolySet"):
        item.TransformTextToPolySet(ps, 0, 25_000, k.ERROR_OUTSIDE)
    elif hasattr(item, "TransformShapeToPolygon"):
        item.TransformShapeToPolygon(ps, layer_id, 0, 25_000, k.ERROR_OUTSIDE)
    else:
        return sh.Polygon()
    if ps.OutlineCount() == 0:
        return sh.Polygon()
    try:
        return _poly_set_to_shapely(ps)
    except ValueError:
        return sh.Polygon()


def _parse_kicad_netclass_tokens(raw_name: str) -> Set[str]:
    """Normalize KiCad 10 composite netclass string (e.g. `'Power,Default'` -> `{'Power'}`)."""
    parts = [tok.strip() for tok in str(raw_name or "").split(",") if tok.strip()]
    if not parts:
        return {"Default"}
    non_default = [p for p in parts if p != "Default"]
    return set(non_default) if non_default else {"Default"}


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
    fp_bodies_back: List[sh.Geometry] = field(default_factory=list)
    # Tight pad-hull organ capsules: (ref, is_back, hull_poly) for >=6-pad non-connector ICs/BGAs/QFNs
    fp_capsules: List[Tuple[str, bool, sh.Geometry]] = field(default_factory=list)
    pin_node_fallbacks: List[str] = field(default_factory=list)
    pour_layers: Dict[str, Set[str]] = field(default_factory=dict)
    pour_polys: Dict[str, sh.Geometry] = field(default_factory=dict)
    pour_polys_by_layer: Dict[str, Dict[str, sh.Geometry]] = field(default_factory=dict)
    net_classes: Dict[str, Set[str]] = field(default_factory=dict)
    all_copper_layers: List[str] = field(default_factory=list)
    all_copper_layer_ids: List[int] = field(default_factory=list)
    dedicated_plane_layers: Set[str] = field(default_factory=set)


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
    sh.prepare(geom)
    xs = x0_mm + np.arange(ix0, ix1, dtype=np.float64) * step_mm
    ys = y0_mm + np.arange(iy0, iy1, dtype=np.float64) * step_mm
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    hit = sh.intersects_xy(geom, gx, gy)
    out[iy0:iy1, ix0:ix1] = hit
    return out


def _stamp_geom_hard_bbox(
    plane_2d: np.ndarray,
    geom: sh.Geometry,
    x0_mm: float,
    y0_mm: float,
    step_mm: float,
    W: int,
    H: int,
    *,
    radius_mm: float = 0.0,
) -> None:
    """Stamp `-1` into `plane_2d` in-place over `geom`'s local bbox using exact distance or intersects_xy."""
    if geom is None or geom.is_empty:
        return
    bx0, by0, bx1, by1 = geom.bounds
    pad_r = max(0.0, radius_mm)
    ix0 = max(0, int(math.floor((bx0 - pad_r - x0_mm) / step_mm)))
    iy0 = max(0, int(math.floor((by0 - pad_r - y0_mm) / step_mm)))
    ix1 = min(W, int(math.ceil((bx1 + pad_r - x0_mm) / step_mm)) + 1)
    iy1 = min(H, int(math.ceil((by1 + pad_r - y0_mm) / step_mm)) + 1)
    if ix0 >= ix1 or iy0 >= iy1:
        return
    xs = x0_mm + np.arange(ix0, ix1, dtype=np.float64) * step_mm
    ys = y0_mm + np.arange(iy0, iy1, dtype=np.float64) * step_mm
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    if radius_mm > 0.0:
        hit = sh.distance(geom, sh.points(gx, gy)) <= radius_mm
    else:
        sh.prepare(geom)
        hit = sh.intersects_xy(geom, gx, gy)
    if hit.any():
        plane_2d[iy0:iy1, ix0:ix1][hit] = -1


def _stamp_geom_multiradius_hard(
    static: np.ndarray,
    layer_indices: Sequence[int],
    geom: sh.Geometry,
    radii_by_wi: Sequence[float],
    via_r: Optional[float],
    x0_mm: float,
    y0_mm: float,
    step_mm: float,
    W: int,
    H: int,
) -> None:
    """Compute exact Euclidean distance to `geom` ONCE over max bbox and stamp `-1` into all widths + via."""
    if geom is None or geom.is_empty:
        return
    K = len(radii_by_wi)
    r_max = max(radii_by_wi, default=0.0)
    if via_r is not None and via_r > r_max:
        r_max = via_r
    bx0, by0, bx1, by1 = geom.bounds
    ix0 = max(0, int(math.floor((bx0 - r_max - x0_mm) / step_mm)))
    iy0 = max(0, int(math.floor((by0 - r_max - y0_mm) / step_mm)))
    ix1 = min(W, int(math.ceil((bx1 + r_max - x0_mm) / step_mm)) + 1)
    iy1 = min(H, int(math.ceil((by1 + r_max - y0_mm) / step_mm)) + 1)
    if ix0 >= ix1 or iy0 >= iy1:
        return
    xs = x0_mm + np.arange(ix0, ix1, dtype=np.float64) * step_mm
    ys = y0_mm + np.arange(iy0, iy1, dtype=np.float64) * step_mm
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    d = sh.distance(geom, sh.points(gx, gy))
    for wi, r in enumerate(radii_by_wi):
        hit = d <= r
        if hit.any():
            for li in layer_indices:
                static[wi, li, iy0:iy1, ix0:ix1][hit] = -1
    if via_r is not None:
        vhit = d <= via_r
        if vhit.any():
            static[K, 0, iy0:iy1, ix0:ix1][vhit] = -1


def _stamp_geom_multiradius_owner(
    static: np.ndarray,
    li: int,
    geom: sh.Geometry,
    owner: int,
    radii_by_wi: Sequence[float],
    via_r: Optional[float],
    x0_mm: float,
    y0_mm: float,
    step_mm: float,
    W: int,
    H: int,
) -> None:
    """Compute exact Euclidean distance to `geom` ONCE over max bbox and stamp net ownership across widths + via."""
    if geom is None or geom.is_empty:
        return
    K = len(radii_by_wi)
    r_max = max(radii_by_wi, default=0.0)
    if via_r is not None and via_r > r_max:
        r_max = via_r
    bx0, by0, bx1, by1 = geom.bounds
    ix0 = max(0, int(math.floor((bx0 - r_max - x0_mm) / step_mm)))
    iy0 = max(0, int(math.floor((by0 - r_max - y0_mm) / step_mm)))
    ix1 = min(W, int(math.ceil((bx1 + r_max - x0_mm) / step_mm)) + 1)
    iy1 = min(H, int(math.ceil((by1 + r_max - y0_mm) / step_mm)) + 1)
    if ix0 >= ix1 or iy0 >= iy1:
        return
    xs = x0_mm + np.arange(ix0, ix1, dtype=np.float64) * step_mm
    ys = y0_mm + np.arange(iy0, iy1, dtype=np.float64) * step_mm
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    d = sh.distance(geom, sh.points(gx, gy))
    for wi, r in enumerate(radii_by_wi):
        hit = d <= r
        if not hit.any():
            continue
        sub = static[wi, li, iy0:iy1, ix0:ix1]
        if owner < 0:
            sub[hit] = -1
        else:
            cur = sub[hit]
            sub[hit] = np.where((cur == 0) | (cur == owner), owner, -1)
    if via_r is not None:
        vhit = d <= via_r
        if vhit.any():
            sub_v = static[K, 0, iy0:iy1, ix0:ix1]
            if owner < 0:
                sub_v[vhit] = -1
            else:
                cur_v = sub_v[vhit]
                sub_v[vhit] = np.where((cur_v == 0) | (cur_v == owner), owner, -1)


def pick_step_um_for_pitch(min_pitch_um: int, default_step_um: int = 80) -> int:
    """Pick a routing grid pitch in [50, 125] um that divides `min_pitch_um` cleanly.

    Examples: 400 um (0.40 mm QFN) -> 80 um, 500 um -> 100 um, 650 um -> 65 um, 800 um -> 100 um.
    """
    if min_pitch_um <= 0 or min_pitch_um >= 1200:
        fallback = default_step_um if default_step_um > 0 else 100
        return max(50, min(125, int(fallback)))
    hi_cap = 100 if min_pitch_um <= 800 else 125
    exact = [
        d for d in range(50, hi_cap + 1)
        if (min_pitch_um % d == 0) and (min_pitch_um // d >= 5)
    ]
    if exact:
        return max(exact)
    exact_wide = [
        d for d in range(50, 126)
        if (min_pitch_um % d == 0) and (min_pitch_um // d >= 4)
    ]
    if exact_wide:
        return max(exact_wide)
    # Near-exact fallback (e.g. imperial 0.635 mm / 0.508 mm pitches): minimize fractional snap error
    best_d = max(50, min(125, default_step_um if default_step_um > 0 else 80))
    best_key: Optional[Tuple[float, int, int]] = None
    for d in range(50, 126):
        cells = round(min_pitch_um / d)
        if cells < 4:
            continue
        rem = abs(min_pitch_um - cells * d)
        key = (rem / float(d), 0 if cells >= 5 else 1, abs(d - 80))
        if best_key is None or key < best_key:
            best_key = key
            best_d = d
    return best_d


def _infer_step_and_pitch_from_board(k, b, default_step_um: int = 80) -> Tuple[int, int]:
    """Compute `(auto_step_um, min_ic_pitch_um)` from an already-loaded pcbnew `BOARD`."""
    pitches_um: List[int] = []
    for fp in b.GetFootprints():
        smd_pads = [
            pd for pd in fp.Pads()
            if pd.GetAttribute() == k.PAD_ATTRIB_SMD
            and (pd.GetSize().x > 0 and pd.GetSize().y > 0)
        ]
        if len(smd_pads) < 4:
            continue
        areas = sorted((pd.GetSize().x / NM) * (pd.GetSize().y / NM) for pd in smd_pads)
        med_area = areas[len(areas) // 2]
        # Exclude exposed thermal pads when measuring pin-row pitch
        row_pts = [
            (pd.GetPosition().x / NM, pd.GetPosition().y / NM)
            for pd in smd_pads
            if (pd.GetSize().x / NM) * (pd.GetSize().y / NM) <= max(med_area * 2.5, 0.5)
        ]
        if len(row_pts) < 4:
            continue
        fp_nn_um: List[int] = []
        for i, (xi, yi) in enumerate(row_pts):
            best_d = 999.0
            for j, (xj, yj) in enumerate(row_pts):
                if i == j:
                    continue
                dx = abs(xi - xj)
                dy = abs(yi - yj)
                # Prefer row-aligned neighbors so adjacent pins define pitch rather than diagonal corner pins
                if dx < 0.03 or dy < 0.03:
                    d = max(dx, dy)
                    if 0.20 <= d <= 1.50 and d < best_d:
                        best_d = d
            if best_d < 999.0:
                fp_nn_um.append(int(round(best_d * 1000.0)))
        if len(fp_nn_um) >= 2:
            fp_nn_um.sort()
            # Take tightest pitch supported by at least 2 pad pairs (within 10 um tolerance)
            for idx_p, val in enumerate(fp_nn_um):
                if idx_p + 1 < len(fp_nn_um) and abs(fp_nn_um[idx_p + 1] - val) <= 10:
                    pitches_um.append(val)
                    break
    if not pitches_um:
        fallback = default_step_um if default_step_um > 0 else 100
        auto_step = max(50, min(125, int(fallback)))
        # For large pure-TH/coarse boards with no fine-pitch SMD IC rows, scale up
        # so the routing grid stays compact and fast (e.g. pic-programmer 162x101 mm -> 200 um).
        try:
            ob = b.GetBoardEdgesBoundingBox()
            bw_mm = max(0.0, ob.GetWidth() / NM)
            bh_mm = max(0.0, ob.GetHeight() / NM)
            area_mm2 = bw_mm * bh_mm
            if area_mm2 > 0:
                cells_at_auto = area_mm2 / ((auto_step / 1000.0) ** 2)
                if cells_at_auto > 800_000:
                    for cand in (100, 125, 160, 200, 250):
                        if cand < auto_step:
                            continue
                        if area_mm2 / ((cand / 1000.0) ** 2) <= 550_000:
                            auto_step = cand
                            break
                    else:
                        auto_step = 250
        except Exception:
            pass
        return auto_step, 0
    min_pitch_um = min(pitches_um)
    return pick_step_um_for_pitch(min_pitch_um, default_step_um=default_step_um), min_pitch_um


def infer_step_and_pitch_from_pcb(pcb_path: Path, default_step_um: int = 80) -> Tuple[int, int]:
    """Scan multi-pad IC footprints in `pcb_path` and return `(auto_step_um, min_ic_pitch_um)`."""
    pcb_path = Path(pcb_path)
    if not pcb_path.is_file():
        return max(50, min(125, default_step_um if default_step_um > 0 else 80)), 0
    k = pcbnew()
    b = k.LoadBoard(str(pcb_path))
    return _infer_step_and_pitch_from_board(k, b, default_step_um=default_step_um)


def infer_step_um_from_pcb(pcb_path: Path, default_step_um: int = 80) -> int:
    """Return an automatically chosen routing `step_um` dividing the board's tightest IC pad pitch."""
    step_um, _ = infer_step_and_pitch_from_pcb(pcb_path, default_step_um=default_step_um)
    return step_um


def extract_board(
    pcb_path: Path,
    step_um: int = 80,
    width_um: Optional[List[int]] = None,
    via_od_override_um: Optional[int] = None,
    via_drill_override_um: Optional[int] = None,
    dedicated_plane_layers: Optional[Sequence[str]] = None,
    *,
    max_grid_cells: int = DEFAULT_MAX_GRID_CELLS,
    extra_widths_um: Sequence[int] = (),
    allow_auto_coarsen: bool = False,
) -> ExtractedBoard:
    """Extract all geometry, rules, nets, and pre-rasterized multi-width obstacle maps from a KiCad 10 board."""
    pcb_path = Path(pcb_path)
    if not pcb_path.is_file():
        raise FileNotFoundError(f"Board file not found: {pcb_path}")
    if step_um < 0:
        raise ValueError(f"step_um must be positive (or 0 for auto), got {step_um!r}")

    k = pcbnew()
    b = k.LoadBoard(str(pcb_path))
    if step_um == 0:
        step_um, _ = _infer_step_and_pitch_from_board(k, b)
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
    pour_layers: Dict[str, Set[str]] = defaultdict(set)
    pour_geom_lists: Dict[str, List[sh.Geometry]] = defaultdict(list)
    pour_layer_geom_lists: Dict[str, Dict[str, List[sh.Geometry]]] = defaultdict(lambda: defaultdict(list))
    plane_nets: Dict[str, List[str]] = defaultdict(list)
    zones_by_layer: Dict[str, List[str]] = defaultdict(list)
    for z in b.Zones():
        if not z.GetIsRuleArea():
            nn = z.GetNetname()
            if nn:
                pour_nets.add(nn)
                zp_pour = _poly_set_to_shapely(z.Outline())
                if not zp_pour.is_empty:
                    pour_geom_lists[nn].append(zp_pour)
                for lid in z.GetLayerSet().Seq():
                    ln_z = b.GetLayerName(lid)
                    zones_by_layer[ln_z].append(nn)
                    pour_layers[nn].add(ln_z)
                    if not zp_pour.is_empty:
                        pour_layer_geom_lists[nn][ln_z].append(zp_pour)
    pour_polys: Dict[str, sh.Geometry] = {
        nn: sh.unary_union(gs) for nn, gs in pour_geom_lists.items() if gs
    }
    pour_polys_by_layer: Dict[str, Dict[str, sh.Geometry]] = {
        nn: {ln_z: sh.unary_union(gs) for ln_z, gs in by_l.items() if gs}
        for nn, by_l in pour_layer_geom_lists.items()
    }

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

    # Design rules from KiCad board settings (converted to microns, rounding minima UP)
    min_track_um = max(100, math.ceil(ds.m_TrackMinWidth / 1000.0 - 1e-9))
    min_clr_board = int(getattr(ds, "m_MinClearance", 0) or 0)
    clearance_um = max(
        100,
        math.ceil(ds.GetSmallestClearanceValue() / 1000.0 - 1e-9),
        math.ceil(min_clr_board / 1000.0 - 1e-9),
    )
    min_annular_um = max(0, math.ceil(int(getattr(ds, "m_ViasMinAnnularWidth", 0) or 0) / 1000.0 - 1e-9))
    via_drill_um = via_drill_override_um or max(150, math.ceil(ds.m_MinThroughDrill / 1000.0 - 1e-9))
    via_od_um = via_od_override_um or max(
        350,
        math.ceil(ds.m_ViasMinSize / 1000.0 - 1e-9),
        via_drill_um + 2 * min_annular_um,
    )
    hole_clr_um = max(180, math.ceil(ds.m_HoleClearance / 1000.0 - 1e-9))
    hole_to_hole_um = max(220, math.ceil(ds.m_HoleToHoleMin / 1000.0 - 1e-9))
    edge_clr_um = max(250, math.ceil(ds.m_CopperEdgeClearance / 1000.0 - 1e-9))

    # Honor slightly stricter active netclass clearances (e.g. POWER 0.28 mm vs Default 0.25 mm)
    # when the class actually carries nets on this board, without letting HV mains classes blow up the grid.
    from slime.sexpr_io import load_kicad_pro_netclasses, parse_kicad_dru

    pro_class_specs, pro_nc_assign, pro_nc_pats = load_kicad_pro_netclasses(pcb_path.with_suffix(".kicad_pro"))
    if pro_class_specs:
        _used_cls: Set[str] = set()
        _ni_early = b.GetNetInfo() if hasattr(b, "GetNetInfo") else None
        if _ni_early is not None and hasattr(_ni_early, "NetsByName"):
            for _rn, _no in _ni_early.NetsByName().items():
                if str(_rn) and _no is not None and hasattr(_no, "GetNetClassName"):
                    _used_cls.update(_parse_kicad_netclass_tokens(_no.GetNetClassName()))
        for _cls_vals in pro_nc_assign.values():
            _used_cls.update(_cls_vals)
        for _ps, _cn in pro_nc_pats:
            _used_cls.add(_cn)
        _base_clr = clearance_um
        for _cn in _used_cls:
            _clr_mm = pro_class_specs.get(_cn, {}).get("clearance")
            if _clr_mm is not None:
                _cv = math.ceil(_clr_mm * 1000.0 - 1e-9)
                if _cv > clearance_um and (_cv - _base_clr) <= _MAX_NETCLASS_CLR_BUMP_UM:
                    clearance_um = _cv

    # Parse optional .kicad_dru custom rule floors with full S-expr parser
    dru = parse_kicad_dru(pcb_path.with_suffix(".kicad_dru"))
    dru_slot_hole_um = max(hole_clr_um, dru.slot_hole_clearance_um)
    hole_clr_um = max(hole_clr_um, dru.hole_clearance_um)
    clearance_um = max(clearance_um, dru.clearance_um)
    min_track_um = max(min_track_um, dru.track_width_um)
    hole_to_hole_um = max(hole_to_hole_um, dru.hole_to_hole_um)
    edge_clr_um = max(edge_clr_um, dru.edge_clearance_um)

    if width_um is None:
        base_ladder = [160, 180, 210, 280, 450] if copper_count <= 2 else [120, 150, 180, 210, 300, 380, 450, 520, 700]
        raw_widths = list(base_ladder) + [int(w) for w in extra_widths_um if int(w) > 0]
        width_um = sorted({max(min_track_um, w) for w in raw_widths})
    else:
        raw_widths = [int(w) for w in width_um]
        if not raw_widths or any(w <= 0 for w in raw_widths):
            raise ValueError(f"width_um must contain positive ints, got {raw_widths!r}")
        width_um = sorted({max(min_track_um, w) for w in raw_widths})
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

    # Align grid phase (phase_x, phase_y) to the tightest fine-pitch IC pins (pitch <= max(550, 6*step_um))
    # so exact-divisor grids (e.g. 80 um for 0.40 mm QFNs) land dead-center on fine-pitch IC rows instead of
    # being outvoted by coarse 0.80/1.27 mm modules or straddling half-cells where pitch collapses!
    phase_x_counts: Dict[int, int] = defaultdict(int)
    phase_y_counts: Dict[int, int] = defaultdict(int)
    fine_pitch_lim_mm = max(0.55, (6.0 * step_um) / 1000.0)
    for fp in b.GetFootprints():
        smd_pds = [
            pd for pd in fp.Pads()
            if pd.GetAttribute() == k.PAD_ATTRIB_SMD
            and pd.GetSize().x > 0 and pd.GetSize().y > 0
        ]
        if len(smd_pds) < 6:
            continue
        areas_p = sorted((pd.GetSize().x / NM) * (pd.GetSize().y / NM) for pd in smd_pds)
        med_a = areas_p[len(areas_p) // 2]
        row_pds = [
            pd for pd in smd_pds
            if (pd.GetSize().x / NM) * (pd.GetSize().y / NM) <= max(med_a * 2.5, 0.5)
        ]
        if len(row_pds) < 4:
            continue
        pts_p = [(pd.GetPosition().x / NM, pd.GetPosition().y / NM) for pd in row_pds]
        min_d_fp = 999.0
        for i_p, (xi, yi) in enumerate(pts_p):
            for j_p in range(i_p + 1, len(pts_p)):
                dx_p = abs(xi - pts_p[j_p][0])
                dy_p = abs(yi - pts_p[j_p][1])
                if dx_p < 0.03 or dy_p < 0.03:
                    d_p = max(dx_p, dy_p)
                    if 0.20 <= d_p < min_d_fp:
                        min_d_fp = d_p
        if min_d_fp > fine_pitch_lim_mm:
            continue
        for pd in row_pds:
            ppos = pd.GetPosition()
            px_um = round(ppos.x / 1000.0)
            py_um = round(ppos.y / 1000.0)
            phase_x_counts[px_um % step_um] += 1
            phase_y_counts[py_um % step_um] += 1
    phase_x_mm = (max(phase_x_counts.items(), key=lambda kv: (kv[1], -kv[0]))[0] / 1000.0) if phase_x_counts else 0.0
    phase_y_mm = (max(phase_y_counts.items(), key=lambda kv: (kv[1], -kv[0]))[0] / 1000.0) if phase_y_counts else 0.0

    x0_mm = math.floor((bx0 - phase_x_mm) / step_mm) * step_mm + phase_x_mm - margin_cells * step_mm
    y0_mm = math.floor((by0 - phase_y_mm) / step_mm) * step_mm + phase_y_mm - margin_cells * step_mm
    W = int(math.ceil((bx1 - x0_mm) / step_mm)) + margin_cells
    H = int(math.ceil((by1 - y0_mm) / step_mm)) + margin_cells

    # Enforce safe grid-cell and static-byte budgets BEFORE allocating the static obstacle grid.
    # If a sparse subcircuit sits inside a large parent outline, crop the fine routing grid to
    # the active footprint/copper bounding box + generous apron (clamped to Edge.Cuts) while
    # preserving `board_poly` intact for edge-clearance masking.
    if isinstance(max_grid_cells, bool) or not isinstance(max_grid_cells, int) or max_grid_cells < 1:
        raise ValueError(f"max_grid_cells must be a positive int, got {max_grid_cells!r}")
    n_cells = W * H
    total_layer_cells = L * n_cells
    static_bytes = (K + 1) * total_layer_cells * 2  # int16
    max_static_bytes = max(256 * 1024 * 1024, max_grid_cells * 64)
    if (
        n_cells > max_grid_cells
        or static_bytes > max_static_bytes
        or total_layer_cells > (2**31 - 1 - 4096) // 2
    ):
        ax0, ay0, ax1, ay1 = float("inf"), float("inf"), float("-inf"), float("-inf")
        for fp in b.GetFootprints():
            fb = fp.GetBoundingBox(False, False)
            ax0 = min(ax0, fb.GetLeft() / NM)
            ay0 = min(ay0, fb.GetTop() / NM)
            ax1 = max(ax1, fb.GetRight() / NM)
            ay1 = max(ay1, fb.GetBottom() / NM)
        for tr in b.GetTracks():
            tb = tr.GetBoundingBox()
            ax0 = min(ax0, tb.GetLeft() / NM)
            ay0 = min(ay0, tb.GetTop() / NM)
            ax1 = max(ax1, tb.GetRight() / NM)
            ay1 = max(ay1, tb.GetBottom() / NM)
        if math.isfinite(ax0) and ax1 > ax0 and ay1 > ay0:
            apron_mm = max(12.0, 0.25 * max(ax1 - ax0, ay1 - ay0))
            cx0 = max(bx0, ax0 - apron_mm)
            cy0 = max(by0, ay0 - apron_mm)
            cx1 = min(bx1, ax1 + apron_mm)
            cy1 = min(by1, ay1 + apron_mm)
            cx0_mm = math.floor((cx0 - phase_x_mm) / step_mm) * step_mm + phase_x_mm - margin_cells * step_mm
            cy0_mm = math.floor((cy0 - phase_y_mm) / step_mm) * step_mm + phase_y_mm - margin_cells * step_mm
            cW = int(math.ceil((cx1 - cx0_mm) / step_mm)) + margin_cells
            cH = int(math.ceil((cy1 - cy0_mm) / step_mm)) + margin_cells
            c_cells = cW * cH
            c_bytes = (K + 1) * L * c_cells * 2
            if cW > 0 and cH > 0 and c_cells < n_cells:
                print(
                    f"[route] active-bbox grid crop: {W}x{H} -> {cW}x{cH}x{L} "
                    f"({c_cells:,} cells/layer, {c_bytes / (1024 * 1024):.1f} MiB) at step_um={step_um}",
                    file=sys.stderr,
                    flush=True,
                )
                x0_mm, y0_mm, W, H = cx0_mm, cy0_mm, cW, cH
                n_cells = c_cells
                total_layer_cells = L * n_cells
                static_bytes = c_bytes
    if (
        allow_auto_coarsen
        and (
            n_cells > max_grid_cells
            or static_bytes > max_static_bytes
            or total_layer_cells > (2**31 - 1 - 4096) // 2
        )
    ):
        # Auto-mode step_um safeguard: bump step_um minimally so fine-pitch large outlines
        # fit cleanly within max_grid_cells / static_bytes instead of aborting.
        ratio = max(
            n_cells / max(1.0, 0.90 * max_grid_cells),
            static_bytes / max(1.0, 0.90 * max_static_bytes),
            total_layer_cells / max(1.0, 0.90 * ((2**31 - 1 - 4096) // 2)),
        )
        new_step_um = max(step_um + 1, int(math.ceil(step_um * math.sqrt(ratio))))
        new_step_mm = new_step_um / 1000.0
        gx0 = x0_mm + margin_cells * step_mm
        gy0 = y0_mm + margin_cells * step_mm
        gx1 = x0_mm + (W - margin_cells) * step_mm
        gy1 = y0_mm + (H - margin_cells) * step_mm
        n_x0 = math.floor(gx0 / new_step_mm) * new_step_mm - margin_cells * new_step_mm
        n_y0 = math.floor(gy0 / new_step_mm) * new_step_mm - margin_cells * new_step_mm
        nW = int(math.ceil((gx1 - n_x0) / new_step_mm)) + margin_cells
        nH = int(math.ceil((gy1 - n_y0) / new_step_mm)) + margin_cells
        print(
            f"[route] auto-coarsen grid: step_um {step_um} -> {new_step_um} "
            f"({W}x{H} -> {nW}x{nH}x{L}, {nW * nH:,} cells/layer)",
            file=sys.stderr,
            flush=True,
        )
        step_um = new_step_um
        step_mm = new_step_mm
        x0_mm, y0_mm, W, H = n_x0, n_y0, nW, nH
        n_cells = W * H
        total_layer_cells = L * n_cells
        static_bytes = (K + 1) * total_layer_cells * 2
    if W <= 0 or H <= 0:
        raise ValueError(f"Invalid routing grid dimensions W={W}, H={H} at step_um={step_um}")
    if (
        n_cells > max_grid_cells
        or static_bytes > max_static_bytes
        or total_layer_cells > (2**31 - 1 - 4096) // 2
    ):
        raise ValueError(
            f"Routing grid {W}x{H}x{L} ({n_cells:,} cells/layer, "
            f"{static_bytes / (1024 * 1024):.1f} MiB static mask) at step_um={step_um} "
            f"exceeds max_grid_cells={max_grid_cells:,}; increase step_um (e.g. --step-um 80)"
        )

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
    holes_tagged: List[Tuple[int, sh.Geometry]] = []
    holes: List[sh.Geometry] = []
    slot_holes: List[sh.Geometry] = []
    via_exclude_paste: List[sh.Geometry] = []
    via_exclude_silk: List[sh.Geometry] = []
    fp_bodies: List[sh.Geometry] = []
    fp_bodies_back: List[sh.Geometry] = []
    fp_capsules: List[Tuple[str, bool, sh.Geometry]] = []
    fp_centers: Dict[str, Tuple[float, float]] = {}
    seen_pad_keys: Dict[str, int] = defaultdict(int)

    for fp in footprints:
        ref = fp.GetReference()
        fp_pos = fp.GetPosition()
        fp_centers[ref] = (fp_pos.x / NM, fp_pos.y / NM)
        fp_pads = list(fp.Pads())
        if len(fp_pads) >= 6 and not ref.startswith("J"):
            bb = fp.GetBoundingBox(False, False)
            body_box = sh.box(bb.GetLeft() / NM, bb.GetTop() / NM, bb.GetRight() / NM, bb.GetBottom() / NM)
            is_back_fp = bool(fp.IsFlipped())
            if is_back_fp:
                fp_bodies_back.append(body_box)
            else:
                fp_bodies.append(body_box)
            # Tight convex hull of actual pad centers (zero silkscreen/courtyard bloat on rotated QFNs/BGAs!)
            pad_pts = [(p.GetPosition().x / NM, p.GetPosition().y / NM) for p in fp_pads]
            if len(pad_pts) >= 4:
                hull = sh.MultiPoint(pad_pts).convex_hull
                if hull.geom_type == "Polygon" and hull.area >= 2.0:
                    fp_capsules.append((ref, is_back_fp, hull))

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
                holes_tagged.append((nid if (is_pth and nid > 0) else -1, drill_poly))

            # Exclude vias from solder paste openings (prevents via-in-pad paste wicking),
            # EXCEPT large exposed thermal pads (area >= 2.0 mm^2 on GND/plane nets).
            is_exposed_thermal = (
                (nn == "GND" or nn in plane_nets)
                and any(pg.area >= 2.0 for pg in cu_polys.values())
            )
            if not is_exposed_thermal:
                for p_lid in (k.F_Paste, k.B_Paste):
                    if p_lid in lset:
                        ps = k.SHAPE_POLY_SET()
                        pd.TransformShapeToPolygon(ps, p_lid, 0, 15_000, k.ERROR_OUTSIDE)
                        pg = _poly_set_to_shapely(ps)
                        if not pg.is_empty:
                            via_exclude_paste.append(pg)

            pd_clr = pd.GetLocalClearance() or 0
            local_clr = max(clearance_um / 1000.0, fp_clr / NM, pd_clr / NM)
            if is_exposed_thermal:
                # Guard non-GND signal vias from solder_mask_bridge against exposed thermal pad aperture
                local_clr = max(local_clr, clearance_um / 1000.0 + 0.065)
            pinfo = PadInfo(
                key=key, ref=ref, num=num, net=nn, net_id=nid, xy_mm=xy,
                layers=pad_layers, cu_polys=cu_polys, drill_poly=drill_poly,
                is_pth=is_pth, clearance_mm=local_clr,
            )
            pads[key] = pinfo
            if nn and pad_layers:
                net_pads[nn].append(key)

    # Rule areas (layer-scoped keepout zones from BOTH board and ALL footprints, preserving holes)
    keep_tracks: Dict[int, List[sh.Geometry]] = {i: [] for i in range(L)}
    keep_vias: List[sh.Geometry] = []
    rule_keepouts: List[Tuple[Set[int], bool, bool, sh.Geometry]] = []
    all_rule_zones = list(b.Zones())
    for fp in footprints:
        if hasattr(fp, "Zones"):
            all_rule_zones.extend(fp.Zones())
    for z in all_rule_zones:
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

    # Resolve native KiCad netclass assignments via board GetNetInfo() + optional .kicad_pro
    net_classes: Dict[str, Set[str]] = {}
    net_info = b.GetNetInfo() if hasattr(b, "GetNetInfo") else None
    if net_info is not None and hasattr(net_info, "NetsByName"):
        for raw_nm, nobj in net_info.NetsByName().items():
            nm_s = str(raw_nm)
            if nm_s in net_ids and nobj is not None and hasattr(nobj, "GetNetClassName"):
                net_classes[nm_s] = _parse_kicad_netclass_tokens(nobj.GetNetClassName())
    for fp in footprints:
        for pd in fp.Pads():
            nn = pd.GetNetname()
            if nn in net_ids and nn not in net_classes and hasattr(pd, "GetNetClassName"):
                net_classes[nn] = _parse_kicad_netclass_tokens(pd.GetNetClassName())
    for nn, cls_vals in pro_nc_assign.items():
        if nn in net_ids:
            cur = net_classes.get(nn, set())
            merged_c = (cur - {"Default"}) | set(cls_vals)
            net_classes[nn] = merged_c or {"Default"}
    for pat_str, cls_nm in pro_nc_pats:
        for nn in net_ids:
            if fnmatch.fnmatchcase(nn, pat_str):
                cur = net_classes.get(nn, set())
                merged_c = (cur - {"Default"}) | {cls_nm}
                net_classes[nn] = merged_c or {"Default"}
    for nn in net_ids:
        net_classes.setdefault(nn, {"Default"})

    # Protect board-level silkscreen/mask drawings AND copper artwork/text/net-tie polygons
    rli_by_name = {ln: li for li, ln in enumerate(route_layers)}
    mask_to_rli = {}
    for li, ln in enumerate(route_layers):
        if ln == "F.Cu":
            mask_to_rli["F.Mask"] = li
        elif ln == "B.Cu":
            mask_to_rli["B.Mask"] = li
    cu_clr_mm = clearance_um / 1000.0
    cu_via_clr_mm = max(cu_clr_mm, hole_clr_um / 1000.0 - (via_od_um - via_drill_um) / 2000.0)

    def _add_copper_graphic(g_cu: sh.Geometry, rli: int, own_pads_union: Optional[sh.Geometry] = None) -> None:
        if g_cu is None or g_cu.is_empty:
            return
        tr_obs = g_cu.buffer(cu_clr_mm)
        via_obs = g_cu.buffer(cu_via_clr_mm)
        if own_pads_union is not None and not own_pads_union.is_empty:
            tr_obs = tr_obs.difference(own_pads_union)
            via_obs = via_obs.difference(own_pads_union)
        if not tr_obs.is_empty:
            keep_tracks[rli].append(tr_obs)
        if not via_obs.is_empty:
            keep_vias.append(via_obs)

    for d in b.GetDrawings():
        d_lid = d.GetLayer()
        ln = b.GetLayerName(d_lid)
        if ln in rli_by_name:
            _add_copper_graphic(_drawing_to_shapely(k, d, d_lid), rli_by_name[ln])
            continue
        if ln not in ("F.Silkscreen", "B.Silkscreen", "F.Mask", "B.Mask"):
            continue
        g = _drawing_to_shapely(k, d, d_lid)
        if not g.is_empty:
            if ln in mask_to_rli:
                via_exclude_paste.append(g)
                keep_tracks[mask_to_rli[ln]].append(g.buffer(0.05))
            else:
                via_exclude_silk.append(g)

    # Protect footprint copper graphics (e.g. net-tie copper bridges, logos, fiducial artwork)
    # Subtracting the footprint's own pad copper keeps net-tie pads open to their own nets while
    # enforcing full track clearance and via hole_clearance for all foreign copper.
    for fp in footprints:
        fp_ref = fp.GetReference()
        fp_cu_by_rli: Dict[int, List[sh.Geometry]] = defaultdict(list)
        for item in fp.GraphicalItems():
            it_lid = item.GetLayer()
            ln = b.GetLayerName(it_lid)
            if ln not in rli_by_name:
                continue
            g_fp = _drawing_to_shapely(k, item, it_lid)
            if not g_fp.is_empty:
                fp_cu_by_rli[rli_by_name[ln]].append(g_fp)
        if not fp_cu_by_rli:
            continue
        for rli, gs in fp_cu_by_rli.items():
            own_pad_geoms = [
                pinfo.cu_polys[rli]
                for pinfo in pads.values()
                if pinfo.ref == fp_ref and rli in pinfo.cu_polys and not pinfo.cu_polys[rli].is_empty
            ]
            own_u = sh.union_all(own_pad_geoms).buffer(0.02) if own_pad_geoms else None
            _add_copper_graphic(sh.union_all(gs), rli, own_pads_union=own_u)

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

    # 1. Board boundary + holes + rule areas per track width class (bbox-sliced, zero full-board masks)
    slot_clr_mm = dru_slot_hole_um / 1000.0
    all_layer_idxs = list(range(L))
    inner_layer_idxs = [li for li in range(L) if route_layers[li].startswith("In")]
    for wi, w_um in enumerate(width_um):
        hw = (w_um / 1000.0) / 2.0
        allowed_w = board_poly.buffer(-(edge_clr_mm + hw + grid_pad_mm))
        wall = ~_rasterize_geom(allowed_w, x0_mm, y0_mm, step_mm, W, H)
        for li in range(L):
            static[wi, li, wall] = -1

    # 2. Via layer (class K, stored in static[K, 0]): edge, holes, keep_vias, paste/artwork
    via_edge = board_poly.buffer(-(edge_clr_mm + via_od_mm / 2.0 + grid_pad_mm))
    vwall = ~_rasterize_geom(via_edge, x0_mm, y0_mm, step_mm, W, H)
    static[K, 0, vwall] = -1

    if holes:
        hole_radii_w = [hole_clr_mm + (w_um / 2000.0) + grid_pad_mm for w_um in width_um]
        v_hole_buf = max(hole_clr_mm + via_od_mm / 2.0, h2h_mm + via_drill_mm / 2.0) + grid_pad_mm
        for hg in holes:
            _stamp_geom_multiradius_hard(
                static, all_layer_idxs, hg, hole_radii_w, v_hole_buf,
                x0_mm, y0_mm, step_mm, W, H,
            )
    if slot_holes and slot_clr_mm > hole_clr_mm:
        slot_radii_w = [slot_clr_mm + (w_um / 2000.0) + grid_pad_mm for w_um in width_um]
        v_slot_buf = slot_clr_mm + via_od_mm / 2.0 + grid_pad_mm
        for sg in slot_holes:
            _stamp_geom_multiradius_hard(
                static, inner_layer_idxs, sg, slot_radii_w, v_slot_buf,
                x0_mm, y0_mm, step_mm, W, H,
            )
    for li in range(L):
        if keep_tracks[li]:
            keep_radii_w = [(w_um / 2000.0) + 0.015 for w_um in width_um]
            for kg in keep_tracks[li]:
                _stamp_geom_multiradius_hard(
                    static, [li], kg, keep_radii_w, None,
                    x0_mm, y0_mm, step_mm, W, H,
                )
    for kv in keep_vias:
        _stamp_geom_hard_bbox(
            static[K, 0], kv, x0_mm, y0_mm, step_mm, W, H,
            radius_mm=via_od_mm / 2.0 + 0.01,
        )
    paste_r = via_drill_mm / 2.0 + 0.08
    for pg_p in via_exclude_paste:
        _stamp_geom_hard_bbox(static[K, 0], pg_p, x0_mm, y0_mm, step_mm, W, H, radius_mm=paste_r)
    silk_r = via_drill_mm / 2.0 + 0.015
    for sg_s in via_exclude_silk:
        _stamp_geom_hard_bbox(static[K, 0], sg_s, x0_mm, y0_mm, step_mm, W, H, radius_mm=silk_r)
    via_exclude_extra = via_exclude_paste + via_exclude_silk

    # 3. Stamp every copper pad into static[wi, li] and static[K, 0] with net ownership (single distance per pad)
    # Unconnected/NC pads (nid == 0) become hard -1 walls for everyone
    half_widths_mm = [w_um / 2000.0 for w_um in width_um]
    via_half_mm = via_od_mm / 2.0
    for pinfo in pads.values():
        owner = pinfo.net_id if pinfo.net_id > 0 else -1
        pclr = max(clr_mm, pinfo.clearance_mm)
        pad_radii_w = [pclr + hw + grid_pad_mm for hw in half_widths_mm]
        pad_via_r = max(pclr + via_half_mm, hole_clr_mm + via_drill_mm / 2.0) + grid_pad_mm
        for li, pg in pinfo.cu_polys.items():
            _stamp_geom_multiradius_owner(
                static, li, pg, owner, pad_radii_w, pad_via_r,
                x0_mm, y0_mm, step_mm, W, H,
            )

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
        for h_nid, hg in holes_tagged:
            items_li.append((h_nid, hg, hole_clr_mm))
        if route_layers[li].startswith("In") and slot_holes and slot_clr_mm > hole_clr_mm:
            for sg in slot_holes:
                items_li.append((-1, sg, slot_clr_mm))
        for kg in keep_tracks[li]:
            items_li.append((-1, kg, DEFAULT_MARGINS.stub_probe_cushion_mm))
        max_oclr = max((x[2] for x in items_li), default=clr_mm)
        pad_trees[li] = (items_li, sh.STRtree([x[1] for x in items_li]) if items_li else None, max_oclr)

    stub_hw = (width_um[0] / 1000.0) / 2.0
    stub_board_inset = board_poly.buffer(-(edge_clr_mm + stub_hw + 0.004))
    board_boundary = board_poly.boundary
    sh.prepare(stub_board_inset)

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
        if not stub_board_inset.covers(ext_seg):
            # Allow edge-mounted pads/shields whose own rim sits inside edge_clr_mm to escape
            # monotonically inward into stub_board_inset without dipping closer to the edge.
            pt1 = sh.Point(p1)
            if not (stub_board_inset.covers(pt1) and board_poly.covers(ext_seg)):
                return False
            d0 = float(sh.Point(p0).distance(board_boundary))
            d1 = float(pt1.distance(board_boundary))
            d_min = float(ext_seg.distance(board_boundary))
            if d1 < d0 + 0.02 or d_min < max(0.05, d0 - 0.02):
                return False
        items_li, tree_li, max_oclr = pad_trees[li]
        if tree_li is not None:
            q_dist = max(max_oclr, p_clr_mm) + stub_hw + DEFAULT_MARGINS.stub_probe_cushion_mm + 0.01
            for q in tree_li.query(ext_seg, predicate="dwithin", distance=q_dist):
                onid, og, oclr = items_li[q]
                if onid == nid and nid > 0:
                    continue
                if ext_seg.distance(og) < max(oclr, p_clr_mm) + stub_hw + 0.003:
                    return False
        return True

    pin_nodes: Dict[str, Tuple[int, List[Tuple[float, float]]]] = {}
    pin_node_fallbacks: List[str] = []
    # Track assigned foreign-net pin nodes per layer so two adjacent fine-pitch pads on different nets
    # never snap toward each other within the C kernel's base-track clearance footprint!
    min_pin_sep_um = clearance_um + width_um[0] + 16
    min_pin_sep2_cells = (min_pin_sep_um * min_pin_sep_um) / float(step_um * step_um)
    assigned_pin_xy: Dict[int, List[Tuple[int, int, int]]] = {li: [] for li in range(L)}

    def _clashes_assigned_pin(li: int, ix: int, iy: int, nid: int) -> bool:
        for ax, ay, anid in assigned_pin_xy[li]:
            if anid == nid:
                continue
            dx = ix - ax
            dy = iy - ay
            if dx * dx + dy * dy < min_pin_sep2_cells:
                return True
        return False

    N = W * H
    for key, pinfo in pads.items():
        if pinfo.net_id <= 0 or not pinfo.layers:
            continue
        px, py = pinfo.xy_mm
        # Consistent half-up rounding (never Python banker's alternating round-half-to-even!)
        gx = int(math.floor((px - x0_mm) / step_mm + 0.5))
        gy = int(math.floor((py - y0_mm) / step_mm + 0.5))
        nid = pinfo.net_id
        best = None
        for li in pinfo.layers:
            found_pt = None
            found_xy = None
            fallback_clash_pt = None
            fallback_clash_xy = None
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
                                d_mm = math.hypot(nx_mm - px, ny_mm - py)
                                cands.append((round(d_mm, 4), iy, ix, nx_mm, ny_mm))
                cands.sort()
                for _, iy, ix, nx_mm, ny_mm in cands:
                    if not is_open_component(li, ix, iy, nid):
                        continue
                    if not stub_is_clean(li, nid, (px, py), (nx_mm, ny_mm), pinfo.clearance_mm, pinfo.cu_polys.get(li)):
                        continue
                    cand_pt = (
                        li * N + iy * W + ix,
                        [(px, py), (nx_mm, ny_mm)] if math.hypot(nx_mm - px, ny_mm - py) > 1e-4 else [],
                    )
                    if _clashes_assigned_pin(li, ix, iy, nid):
                        if fallback_clash_pt is None:
                            fallback_clash_pt = cand_pt
                            fallback_clash_xy = (ix, iy)
                        continue
                    found_pt = cand_pt
                    found_xy = (ix, iy)
                    break
                if found_pt is not None:
                    break
            if found_pt is None and fallback_clash_pt is not None:
                found_pt = fallback_clash_pt
                found_xy = fallback_clash_xy

            # 2. Radial fan-out escape for fine-pitch QFNs/TSSOPs/LGAs & MEMS mics
            if found_pt is None:
                fcx, fcy = fp_centers.get(pinfo.ref, (px, py))
                base_ang = math.atan2(py - fcy, px - fcx) if math.hypot(px - fcx, py - fcy) > 0.05 else 0.0
                angles = [base_ang + k_a * (math.pi / 8.0) for k_a in (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8)]
                for dist_mm in (0.28, 0.40, 0.55, 0.70, 0.85, 1.05, 1.30, 1.60, 2.00, 2.60, 3.20, 4.00):
                    for ang in angles:
                        tx_mm = px + dist_mm * math.cos(ang)
                        ty_mm = py + dist_mm * math.sin(ang)
                        ix = int(math.floor((tx_mm - x0_mm) / step_mm + 0.5))
                        iy = int(math.floor((ty_mm - y0_mm) / step_mm + 0.5))
                        if not (1 <= ix < W - 1 and 1 <= iy < H - 1):
                            continue
                        if _clashes_assigned_pin(li, ix, iy, nid):
                            continue
                        if not is_open_component(li, ix, iy, nid):
                            continue
                        nx_mm = x0_mm + ix * step_mm
                        ny_mm = y0_mm + iy * step_mm
                        if not stub_is_clean(li, nid, (px, py), (nx_mm, ny_mm), pinfo.clearance_mm, pinfo.cu_polys.get(li)):
                            continue
                        stub_seg = sh.LineString([(px, py), (nx_mm, ny_mm)])
                        stub_clr = max(clr_mm, pinfo.clearance_mm)
                        stub_radii_w = [stub_clr + hw + grid_pad_mm for hw in half_widths_mm]
                        _stamp_geom_multiradius_owner(
                            static, li, stub_seg, nid, stub_radii_w, None,
                            x0_mm, y0_mm, step_mm, W, H,
                        )
                        if static[0, li, iy, ix] == 0:
                            static[0, li, iy, ix] = nid
                        found_pt = (li * N + iy * W + ix, [(px, py), (nx_mm, ny_mm)])
                        found_xy = (ix, iy)
                        break
                    if found_pt is not None:
                        break

            # 2b. 2-leg 45-degree dog-bone fan-out for dense BGA/QFN/edge-connector rows
            # where every straight ray from (px, py) clips an adjacent pad or mounting hole.
            if found_pt is None:
                fcx, fcy = fp_centers.get(pinfo.ref, (px, py))
                base_ang = math.atan2(py - fcy, px - fcx) if math.hypot(px - fcx, py - fcy) > 0.05 else 0.0
                leg1_angles = [base_ang + k_a * (math.pi / 4.0) for k_a in (0, 1, -1, 2, -2, 3, -3, 4)]
                for d1_mm in (0.35, 0.55, 0.85, 1.25):
                    for a1 in leg1_angles:
                        mx_mm = px + d1_mm * math.cos(a1)
                        my_mm = py + d1_mm * math.sin(a1)
                        if not stub_is_clean(li, nid, (px, py), (mx_mm, my_mm), pinfo.clearance_mm, pinfo.cu_polys.get(li)):
                            continue
                        for d2_mm in (0.45, 0.80, 1.30, 2.00):
                            for da in (math.pi / 4.0, -math.pi / 4.0, math.pi / 2.0, -math.pi / 2.0):
                                a2 = a1 + da
                                tx_mm = mx_mm + d2_mm * math.cos(a2)
                                ty_mm = my_mm + d2_mm * math.sin(a2)
                                ix = int(math.floor((tx_mm - x0_mm) / step_mm + 0.5))
                                iy = int(math.floor((ty_mm - y0_mm) / step_mm + 0.5))
                                if not (1 <= ix < W - 1 and 1 <= iy < H - 1):
                                    continue
                                if _clashes_assigned_pin(li, ix, iy, nid):
                                    continue
                                if not is_open_component(li, ix, iy, nid):
                                    continue
                                nx_mm = x0_mm + ix * step_mm
                                ny_mm = y0_mm + iy * step_mm
                                if not stub_is_clean(li, nid, (mx_mm, my_mm), (nx_mm, ny_mm), pinfo.clearance_mm, None):
                                    continue
                                stub_line = sh.LineString([(px, py), (mx_mm, my_mm), (nx_mm, ny_mm)])
                                stub_clr = max(clr_mm, pinfo.clearance_mm)
                                stub_radii_w = [stub_clr + hw + grid_pad_mm for hw in half_widths_mm]
                                _stamp_geom_multiradius_owner(
                                    static, li, stub_line, nid, stub_radii_w, None,
                                    x0_mm, y0_mm, step_mm, W, H,
                                )
                                if static[0, li, iy, ix] == 0:
                                    static[0, li, iy, ix] = nid
                                found_pt = (li * N + iy * W + ix, [(px, py), (mx_mm, my_mm), (nx_mm, ny_mm)])
                                found_xy = (ix, iy)
                                break
                            if found_pt is not None:
                                break
                        if found_pt is not None:
                            break
                    if found_pt is not None:
                        break

            if found_pt is not None:
                best = found_pt
                if found_xy is not None:
                    assigned_pin_xy[li].append((found_xy[0], found_xy[1], nid))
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
        fp_bodies_back=fp_bodies_back,
        fp_capsules=fp_capsules,
        pin_node_fallbacks=pin_node_fallbacks,
        pour_layers=dict(pour_layers),
        pour_polys=pour_polys,
        pour_polys_by_layer=pour_polys_by_layer,
        net_classes=net_classes,
        all_copper_layers=[ln for _, ln in all_cu],
        all_copper_layer_ids=[lid for lid, _ in all_cu],
        dedicated_plane_layers=set(ded_set),
    )
