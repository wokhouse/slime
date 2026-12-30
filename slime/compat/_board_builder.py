"""Neutral Shapely + NumPy board rasterizer producing `ExtractedBoard` with zero `pcbnew` import."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, TYPE_CHECKING

import numpy as np
import shapely as sh

from slime.config import DEFAULT_MARGINS, DEFAULT_STEP_UM, VERSION
from slime.nets import is_ground_net
from slime.route.config import InMemRouteResult, RouteConfig

MAX_ROUTE_LAYERS = 31
MAX_GRID_CELLS = 4_000_000
MAX_STATIC_ELEMENTS = 32_000_000

if TYPE_CHECKING:
    from slime.route.extract import ExtractedBoard


@dataclass
class _FallbackPadInfo:
    """Exact field-compatible mirror of `slime.route.extract.PadInfo` when `pcbnew` is absent."""

    key: str
    ref: str
    num: str
    net: str
    net_id: int
    xy_mm: Tuple[float, float]
    layers: List[int]
    cu_polys: Dict[int, sh.Geometry]
    drill_poly: Optional[sh.Geometry]
    is_pth: bool
    clearance_mm: float


@dataclass
class _FallbackExtractedBoard:
    """Exact field-compatible mirror of `slime.route.extract.ExtractedBoard` when `pcbnew` is absent."""

    pcb_path: Path
    copper_count: int
    route_layers: List[str]
    route_layer_ids: List[int]
    plane_nets: Dict[str, List[str]]
    pour_nets: Set[str]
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
    net_ids: Dict[str, int]
    id_to_net: Dict[int, str]
    pads: Dict[str, Any]
    net_pads: Dict[str, List[str]]
    static: np.ndarray
    holes: List[sh.Geometry]
    keep_tracks: Dict[int, List[sh.Geometry]]
    keep_vias: List[sh.Geometry]
    via_exclude_extra: List[sh.Geometry]
    pin_nodes: Dict[str, Tuple[int, List[Tuple[float, float]]]]
    slot_holes: List[sh.Geometry] = field(default_factory=list)
    slot_clr_mm: float = 0.0
    rule_keepouts: List[Tuple[Set[int], bool, bool, sh.Geometry]] = field(default_factory=list)
    fp_bodies: List[sh.Geometry] = field(default_factory=list)
    fp_bodies_back: List[sh.Geometry] = field(default_factory=list)
    pin_node_fallbacks: List[str] = field(default_factory=list)
    _locked_obstacles_by_layer: Dict[int, List[Tuple[str, sh.Geometry, float, bool]]] = field(default_factory=dict)
    _pour_geoms_by_net: Dict[str, List[Tuple[int, sh.Geometry]]] = field(default_factory=dict)


def _get_extract_types() -> Tuple[type, type]:
    """Lazily load `(ExtractedBoard, PadInfo)` from `slime.route.extract`, falling back only if `pcbnew` is missing."""
    try:
        from slime.route.extract import ExtractedBoard, PadInfo

        return ExtractedBoard, PadInfo
    except ImportError as exc:
        if exc.name == "pcbnew":
            return _FallbackExtractedBoard, _FallbackPadInfo
        raise


def layer_stack_sort_key(layer_name: str) -> Tuple[int, int]:
    """Physical stackup sort key: `F.Cu -> In1.Cu -> ... -> B.Cu`."""
    if layer_name == "F.Cu":
        return (0, 0)
    if layer_name == "B.Cu":
        return (2, 0)
    if layer_name.startswith("In") and layer_name.endswith(".Cu"):
        try:
            return (1, int(layer_name[2:-3]))
        except ValueError:
            pass
    return (1, 99)


def default_kicad_layer_id(layer_name: str) -> int:
    """Stable KiCad copper layer ID mapping without importing `pcbnew`."""
    if layer_name == "F.Cu":
        return 0
    if layer_name == "B.Cu":
        return 31
    if layer_name.startswith("In") and layer_name.endswith(".Cu"):
        try:
            return int(layer_name[2:-3])
        except ValueError:
            pass
    return 0


@dataclass
class NeutralPadSpec:
    """KiCad-independent pad geometry specification (all units mm)."""

    key: str
    ref: str
    num: str
    net: str
    xy_mm: Tuple[float, float]
    layer_names: List[str]
    cu_polys_by_layer: Dict[str, sh.Geometry]
    drill_poly: Optional[sh.Geometry] = None
    is_pth: bool = False
    clearance_mm: float = 0.0
    component_center_mm: Optional[Tuple[float, float]] = None


@dataclass
class NeutralKeepoutSpec:
    """Keepout / rule area specification (all units mm)."""

    poly: sh.Geometry
    layer_names: Optional[List[str]] = None  # None = all layers
    block_tracks: bool = True
    block_vias: bool = True


@dataclass
class NeutralObstacleSpec:
    """Pre-existing locked copper track/via/pour obstacle (all units mm)."""

    geom: sh.Geometry
    layer_names: List[str]
    net: str = ""  # empty = hard wall for all nets
    blocks_vias: bool = True
    clearance_mm: Optional[float] = None


@dataclass
class NeutralBoardSpec:
    """Neutral PCB IR consumed by `_board_builder.build_extracted_board()`."""

    source_path: Path
    board_poly: sh.Geometry
    layer_names: List[str]
    pads: List[NeutralPadSpec]
    holes: List[sh.Geometry] = field(default_factory=list)
    slot_holes: List[sh.Geometry] = field(default_factory=list)
    keepouts: List[NeutralKeepoutSpec] = field(default_factory=list)
    locked_obstacles: List[NeutralObstacleSpec] = field(default_factory=list)
    via_exclude_extra: List[sh.Geometry] = field(default_factory=list)
    plane_nets: Dict[str, List[str]] = field(default_factory=dict)
    pour_nets: Set[str] = field(default_factory=set)
    pour_geoms: Dict[str, List[Tuple[str, sh.Geometry]]] = field(default_factory=dict)
    net_classes: Dict[str, List[str]] = field(default_factory=dict)  # class_name -> [net_names]
    dedicated_plane_layers: Optional[List[str]] = None
    min_track_um: int = 150
    clearance_um: int = 150
    via_od_um: int = 500
    via_drill_um: int = 250
    hole_clr_um: int = 200
    hole_to_hole_um: int = 250
    edge_clr_um: int = 300
    slot_clr_um: int = 0
    width_um: Optional[List[int]] = None
    margin_cells: int = 14


def _geom_bbox_hit(
    geom: Optional[sh.Geometry],
    x0_mm: float,
    y0_mm: float,
    step_mm: float,
    W: int,
    H: int,
    *,
    xs_all: Optional[np.ndarray] = None,
    ys_all: Optional[np.ndarray] = None,
) -> Optional[Tuple[int, int, int, int, np.ndarray]]:
    """Compute local bbox slice `(iy0, iy1, ix0, ix1, hit_bool)` via `shapely.intersects_xy`."""
    if geom is None or geom.is_empty:
        return None
    bx0, by0, bx1, by1 = geom.bounds
    ix0 = max(0, int(math.floor((bx0 - x0_mm) / step_mm)))
    iy0 = max(0, int(math.floor((by0 - y0_mm) / step_mm)))
    ix1 = min(W, int(math.ceil((bx1 - x0_mm) / step_mm)) + 1)
    iy1 = min(H, int(math.ceil((by1 - y0_mm) / step_mm)) + 1)
    if ix0 >= ix1 or iy0 >= iy1:
        return None
    xs = xs_all[ix0:ix1] if xs_all is not None else (x0_mm + np.arange(ix0, ix1, dtype=np.float64) * step_mm)
    ys = ys_all[iy0:iy1] if ys_all is not None else (y0_mm + np.arange(iy0, iy1, dtype=np.float64) * step_mm)
    if (ix1 - ix0) * (iy1 - iy0) >= 256:
        sh.prepare(geom)
    hit = sh.intersects_xy(geom, xs[None, :], ys[:, None])
    return iy0, iy1, ix0, ix1, hit


def rasterize_geom(
    geom: Optional[sh.Geometry],
    x0_mm: float,
    y0_mm: float,
    step_mm: float,
    W: int,
    H: int,
    *,
    xs_all: Optional[np.ndarray] = None,
    ys_all: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Exact pixel-center rasterization via `shapely.intersects_xy` over the geometry bbox."""
    out = np.zeros((H, W), dtype=bool)
    bbox_hit = _geom_bbox_hit(geom, x0_mm, y0_mm, step_mm, W, H, xs_all=xs_all, ys_all=ys_all)
    if bbox_hit is not None:
        iy0, iy1, ix0, ix1, hit = bbox_hit
        out[iy0:iy1, ix0:ix1] = hit
    return out


def _or_mask_bbox(
    mask_2d: np.ndarray,
    geom: Optional[sh.Geometry],
    x0_mm: float,
    y0_mm: float,
    step_mm: float,
    W: int,
    H: int,
    *,
    xs_all: Optional[np.ndarray] = None,
    ys_all: Optional[np.ndarray] = None,
) -> None:
    """OR a geometry's local bbox rasterization directly into `mask_2d` in place."""
    bbox_hit = _geom_bbox_hit(geom, x0_mm, y0_mm, step_mm, W, H, xs_all=xs_all, ys_all=ys_all)
    if bbox_hit is not None:
        iy0, iy1, ix0, ix1, hit = bbox_hit
        mask_2d[iy0:iy1, ix0:ix1] |= hit


def _stamp_wall_bbox(
    grid_2d: np.ndarray,
    geom: Optional[sh.Geometry],
    x0_mm: float,
    y0_mm: float,
    step_mm: float,
    W: int,
    H: int,
    *,
    xs_all: Optional[np.ndarray] = None,
    ys_all: Optional[np.ndarray] = None,
) -> None:
    """Stamp hard wall (`-1`) into `grid_2d` strictly within `geom`'s local bbox."""
    bbox_hit = _geom_bbox_hit(geom, x0_mm, y0_mm, step_mm, W, H, xs_all=xs_all, ys_all=ys_all)
    if bbox_hit is not None:
        iy0, iy1, ix0, ix1, hit = bbox_hit
        sub = grid_2d[iy0:iy1, ix0:ix1]
        sub[hit] = -1


def _stamp_owner_bbox(
    grid_2d: np.ndarray,
    geom: Optional[sh.Geometry],
    owner: int,
    x0_mm: float,
    y0_mm: float,
    step_mm: float,
    W: int,
    H: int,
    *,
    xs_all: Optional[np.ndarray] = None,
    ys_all: Optional[np.ndarray] = None,
) -> None:
    """Stamp net ownership (`owner > 0`) or hard wall (`owner < 0`) in place over `geom`'s local bbox."""
    bbox_hit = _geom_bbox_hit(geom, x0_mm, y0_mm, step_mm, W, H, xs_all=xs_all, ys_all=ys_all)
    if bbox_hit is None:
        return
    iy0, iy1, ix0, ix1, hit = bbox_hit
    sub = grid_2d[iy0:iy1, ix0:ix1]
    if owner < 0:
        sub[hit] = -1
    else:
        cur = sub[hit]
        sub[hit] = np.where((cur == 0) | (cur == owner), owner, -1)


def _fix_poly(geom: sh.Geometry) -> sh.Geometry:
    if geom is None or geom.is_empty:
        return sh.Polygon()
    if not geom.is_valid:
        geom = geom.buffer(0)
    return geom


def _ignored_net_set(spec: NeutralBoardSpec, cfg: RouteConfig) -> Set[str]:
    ignored: Set[str] = set(cfg.ignore_nets or ())
    if cfg.ignore_net_classes:
        lower_map = {k.lower(): v for k, v in spec.net_classes.items()}
        for cls_name in cfg.ignore_net_classes:
            if cls_name in spec.net_classes:
                ignored.update(spec.net_classes[cls_name])
            elif cls_name.lower() in lower_map:
                ignored.update(lower_map[cls_name.lower()])
    return ignored


def _is_net_routable(net: str, ignored: Set[str], include: Optional[Set[str]]) -> bool:
    if not net:
        return False
    if include is not None and net not in include:
        return False
    if net in ignored:
        return False
    return True


def _pick_step_um_for_pitch(min_pitch_um: int, default_step_um: int = DEFAULT_STEP_UM) -> int:
    """Pick a routing grid pitch in [50, 125] um cleanly dividing `min_pitch_um`."""
    fallback = max(50, min(125, int(default_step_um if default_step_um > 0 else 80)))
    if min_pitch_um <= 0 or min_pitch_um >= 1200:
        return fallback
    hi_cap = 100 if min_pitch_um <= 800 else 125
    exact = [d for d in range(50, hi_cap + 1) if (min_pitch_um % d == 0) and (min_pitch_um // d >= 5)]
    if exact:
        return max(exact)
    exact_wide = [d for d in range(50, 126) if (min_pitch_um % d == 0) and (min_pitch_um // d >= 4)]
    if exact_wide:
        return max(exact_wide)
    best_d = fallback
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


def infer_step_um_from_neutral_pads(
    pads: Sequence[NeutralPadSpec],
    default_step_um: int = DEFAULT_STEP_UM,
) -> int:
    """Infer an automatic routing `step_um` from neutral multi-pad SMD components (never returns 0)."""
    by_ref: Dict[str, List[NeutralPadSpec]] = defaultdict(list)
    for p in pads:
        if not p.is_pth and p.ref:
            by_ref[p.ref].append(p)

    pitches_um: List[int] = []
    for fp_pads in by_ref.values():
        if len(fp_pads) < 4:
            continue
        areas = []
        for pd in fp_pads:
            area = max((g.area for g in pd.cu_polys_by_layer.values() if g is not None and not g.is_empty), default=0.0)
            areas.append((area, pd.xy_mm))
        sorted_areas = sorted(a for a, _ in areas)
        med_area = sorted_areas[len(sorted_areas) // 2]
        row_pts = [xy for a, xy in areas if a <= max(med_area * 2.5, 0.5)]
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
                if dx < 0.03 or dy < 0.03:
                    d = max(dx, dy)
                    if 0.20 <= d <= 1.50 and d < best_d:
                        best_d = d
            if best_d < 999.0:
                fp_nn_um.append(int(round(best_d * 1000.0)))
        if len(fp_nn_um) >= 2:
            fp_nn_um.sort()
            for idx_p, val in enumerate(fp_nn_um):
                if idx_p + 1 < len(fp_nn_um) and abs(fp_nn_um[idx_p + 1] - val) <= 10:
                    pitches_um.append(val)
                    break

    if not pitches_um:
        return _pick_step_um_for_pitch(0, default_step_um=default_step_um)
    return _pick_step_um_for_pitch(min(pitches_um), default_step_um=default_step_um)


def build_extracted_board(
    spec: NeutralBoardSpec,
    cfg: Optional[RouteConfig] = None,
) -> "ExtractedBoard":
    """Build a valid `ExtractedBoard` from a `NeutralBoardSpec` without importing `pcbnew`."""
    rc = (cfg or RouteConfig()).validate()
    ExtractedBoardCls, PadInfoCls = _get_extract_types()

    all_layers = sorted(dict.fromkeys(spec.layer_names), key=layer_stack_sort_key)
    if not all_layers:
        raise ValueError("Board must define at least one copper layer")
    copper_count = len(all_layers)
    if copper_count > MAX_ROUTE_LAYERS:
        raise ValueError(f"Board copper layer count {copper_count} exceeds maximum {MAX_ROUTE_LAYERS}")

    if rc.dedicated_plane_layers is not None:
        ded_set = set(rc.dedicated_plane_layers)
    elif spec.dedicated_plane_layers is not None:
        ded_set = set(spec.dedicated_plane_layers)
    else:
        ded_set = set()

    route_layers = [ln for ln in all_layers if ln not in ded_set]
    if not route_layers:
        route_layers = list(all_layers)
    route_layer_ids = [default_kicad_layer_id(ln) for ln in route_layers]
    lname_to_idx = {ln: i for i, ln in enumerate(route_layers)}
    L = len(route_layers)
    if L <= 0 or L > MAX_ROUTE_LAYERS:
        raise ValueError(f"Routing layer count {L} must be in 1..{MAX_ROUTE_LAYERS}")

    min_track_um = max(50, int(spec.min_track_um))
    clearance_um = max(50, int(spec.clearance_um))
    via_od_um = int(rc.via_od_override_um) if rc.via_od_override_um else max(150, int(spec.via_od_um))
    via_drill_um = int(rc.via_drill_override_um) if rc.via_drill_override_um else max(75, int(spec.via_drill_um))
    if via_od_um <= via_drill_um:
        raise ValueError(f"Via outer diameter ({via_od_um} um) must exceed drill diameter ({via_drill_um} um)")
    hole_clr_um = max(100, int(spec.hole_clr_um))
    hole_to_hole_um = max(120, int(spec.hole_to_hole_um))
    edge_clr_um = max(100, int(spec.edge_clr_um))
    slot_clr_um = max(hole_clr_um, int(spec.slot_clr_um))

    if spec.width_um:
        width_set = {max(min_track_um, int(w)) for w in spec.width_um}
    elif copper_count <= 2:
        width_set = {
            max(min_track_um, 160),
            max(min_track_um, 180),
            max(min_track_um, 210),
            max(min_track_um, 280),
            max(min_track_um, 450),
        }
    else:
        width_set = {
            max(min_track_um, 120),
            max(min_track_um, 210),
            max(min_track_um, 300),
            max(min_track_um, 450),
            max(min_track_um, 700),
        }
    width_set.add(min_track_um)
    # Include ALL requested target/min net widths (e.g. wide Power class tracks) in width_um.
    for target_w in list(rc.target_widths_mm.values()) + list(rc.min_widths_mm.values()):
        tw = float(target_w)
        if not math.isfinite(tw) or tw <= 0:
            raise ValueError(f"Invalid target/min track width: {target_w!r}")
        w_um = max(min_track_um, int(math.ceil(tw * 1000.0 - 1e-9)))
        width_set.add(w_um)
    width_um = sorted(width_set)
    K = len(width_um)
    if K > 1024:
        raise ValueError(f"Distinct track width count {K} exceeds kernel limit 1024")

    board_poly = _fix_poly(spec.board_poly)
    if board_poly.is_empty:
        raise ValueError("Board outline polygon is empty")

    bx0, by0, bx1, by1 = board_poly.bounds
    if not all(math.isfinite(v) for v in (bx0, by0, bx1, by1)) or bx1 <= bx0 or by1 <= by0:
        raise ValueError(f"Invalid board outline bounds: {board_poly.bounds!r}")

    step_um = int(rc.step_um)
    if step_um == 0:
        step_um = infer_step_um_from_neutral_pads(spec.pads, default_step_um=DEFAULT_STEP_UM)
    if step_um <= 0:
        raise ValueError(f"step_um must be positive (or 0 for auto), got {rc.step_um!r}")
    step_mm = step_um / 1000.0
    margin_cells = max(4, int(spec.margin_cells))
    x0_mm = math.floor(bx0 / step_mm) * step_mm - margin_cells * step_mm
    y0_mm = math.floor(by0 / step_mm) * step_mm - margin_cells * step_mm
    W = int(math.ceil((bx1 - x0_mm) / step_mm)) + margin_cells
    H = int(math.ceil((by1 - y0_mm) / step_mm)) + margin_cells
    if W <= 2 or H <= 2:
        raise ValueError(f"Routing grid dimensions too small: W={W}, H={H}")
    grid_cells = W * H * L
    if grid_cells > MAX_GRID_CELLS:
        raise ValueError(
            f"Routing grid {W}x{H}x{L} ({grid_cells:,} cells) exceeds safety limit {MAX_GRID_CELLS:,}; "
            f"increase step_um (currently {step_um} um) or reduce board bounds"
        )
    static_elems = (K + 1) * grid_cells
    if static_elems > MAX_STATIC_ELEMENTS:
        raise ValueError(
            f"Static raster tensor ({K + 1}x{L}x{H}x{W} = {static_elems:,} elements) exceeds limit {MAX_STATIC_ELEMENTS:,}"
        )

    ignored_nets = _ignored_net_set(spec, rc)
    include_nets = set(rc.include_nets) if rc.include_nets is not None else None

    net_ids: Dict[str, int] = {}
    id_to_net: Dict[int, str] = {}
    next_id = 1

    def get_net_id(nn: str) -> int:
        nonlocal next_id
        if not nn:
            return 0
        if nn not in net_ids:
            net_ids[nn] = next_id
            id_to_net[next_id] = nn
            next_id += 1
        return net_ids[nn]

    # Build pads & track holes
    pads: Dict[str, Any] = {}
    net_pads: Dict[str, List[str]] = defaultdict(list)
    holes: List[sh.Geometry] = [_fix_poly(h) for h in spec.holes if h is not None and not h.is_empty]
    slot_holes: List[sh.Geometry] = [_fix_poly(h) for h in spec.slot_holes if h is not None and not h.is_empty]
    fp_centers: Dict[str, Tuple[float, float]] = {}

    seen_keys: Dict[str, int] = defaultdict(int)
    for p in spec.pads:
        base_k = p.key or f"{p.ref}.{p.num}"
        cnt = seen_keys[base_k]
        seen_keys[base_k] += 1
        key = base_k if cnt == 0 else f"{base_k}#{cnt}"

        if p.component_center_mm is not None and p.ref not in fp_centers:
            fp_centers[p.ref] = p.component_center_mm

        routable_net = p.net if _is_net_routable(p.net, ignored_nets, include_nets) else ""
        nid = get_net_id(p.net) if p.net else 0

        cu_polys: Dict[int, sh.Geometry] = {}
        pad_layers: List[int] = []
        for ln in p.layer_names:
            li = lname_to_idx.get(ln)
            if li is None:
                continue
            pg = p.cu_polys_by_layer.get(ln)
            if pg is None:
                continue
            pg = _fix_poly(pg)
            if not pg.is_empty:
                cu_polys[li] = pg
                pad_layers.append(li)
        pad_layers.sort()

        drill_poly = _fix_poly(p.drill_poly) if p.drill_poly is not None else None
        if drill_poly is not None and not drill_poly.is_empty:
            holes.append(drill_poly)

        local_clr = max(clearance_um / 1000.0, float(p.clearance_mm))
        pinfo = PadInfoCls(
            key=key,
            ref=p.ref,
            num=p.num,
            net=p.net,
            net_id=nid,
            xy_mm=(float(p.xy_mm[0]), float(p.xy_mm[1])),
            layers=pad_layers,
            cu_polys=cu_polys,
            drill_poly=drill_poly,
            is_pth=bool(p.is_pth),
            clearance_mm=local_clr,
        )
        pads[key] = pinfo
        if routable_net and pad_layers:
            net_pads[routable_net].append(key)

    # Keepouts per layer
    keep_tracks: Dict[int, List[sh.Geometry]] = {i: [] for i in range(L)}
    keep_vias: List[sh.Geometry] = []
    rule_keepouts: List[Tuple[Set[int], bool, bool, sh.Geometry]] = []
    for ko in spec.keepouts:
        kp = _fix_poly(ko.poly)
        if kp.is_empty:
            continue
        target_layers = (
            list(range(L))
            if ko.layer_names is None
            else [lname_to_idx[ln] for ln in ko.layer_names if ln in lname_to_idx]
        )
        if ko.block_tracks or ko.block_vias:
            rule_keepouts.append((set(target_layers), bool(ko.block_tracks), bool(ko.block_vias), kp))
        if ko.block_tracks:
            for li in target_layers:
                keep_tracks[li].append(kp)
        if ko.block_vias:
            keep_vias.append(kp)

    # Rasterize static obstacle tensor: int16[(K+1), L, H, W] via local bbox slicing
    static = np.zeros((K + 1, L, H, W), dtype=np.int16)
    xs_all = x0_mm + np.arange(W, dtype=np.float64) * step_mm
    ys_all = y0_mm + np.arange(H, dtype=np.float64) * step_mm
    clr_mm = clearance_um / 1000.0
    hole_clr_mm = hole_clr_um / 1000.0
    edge_clr_mm = edge_clr_um / 1000.0
    via_od_mm = via_od_um / 1000.0
    via_drill_mm = via_drill_um / 1000.0
    h2h_mm = hole_to_hole_um / 1000.0
    slot_clr_mm = slot_clr_um / 1000.0
    grid_pad_mm = DEFAULT_MARGINS.raster_cushion_mm

    # Precompute board-outline walls for all K track widths + via layer using exact monotone
    # inward-erosion bracketing (2 full-grid evaluations instead of K+1; bit-identical output).
    shrink_radii: List[float] = [edge_clr_mm + (w_um / 1000.0) / 2.0 + grid_pad_mm for w_um in width_um]
    via_shrink = edge_clr_mm + via_od_mm / 2.0 + grid_pad_mm
    all_shrinks = shrink_radii + [via_shrink]
    r_min = min(all_shrinks)
    r_max = max(all_shrinks)
    allowed_min = board_poly.buffer(-r_min)
    allowed_max = board_poly.buffer(-r_max) if r_max > r_min + 1e-9 else allowed_min

    use_bracket = (not allowed_min.is_empty) and (not allowed_max.is_empty)
    in_min_mask: Optional[np.ndarray] = None
    in_max_mask: Optional[np.ndarray] = None
    ring_ys_idx: Optional[np.ndarray] = None
    ring_xs_idx: Optional[np.ndarray] = None
    ring_xs_mm: Optional[np.ndarray] = None
    ring_ys_mm: Optional[np.ndarray] = None
    if use_bracket:
        in_min_mask = rasterize_geom(allowed_min, x0_mm, y0_mm, step_mm, W, H, xs_all=xs_all, ys_all=ys_all)
        if r_max > r_min + 1e-9:
            in_max_mask = rasterize_geom(allowed_max, x0_mm, y0_mm, step_mm, W, H, xs_all=xs_all, ys_all=ys_all)
            ring = in_min_mask & (~in_max_mask)
            ring_ys_idx, ring_xs_idx = np.nonzero(ring)
            ring_xs_mm = xs_all[ring_xs_idx]
            ring_ys_mm = ys_all[ring_ys_idx]
        else:
            in_max_mask = in_min_mask

    def _board_wall_for_shrink(shrink_mm: float, fallback_shrink_mm: float) -> np.ndarray:
        if use_bracket and in_min_mask is not None and in_max_mask is not None:
            if abs(shrink_mm - r_min) <= 1e-9:
                return ~in_min_mask
            if abs(shrink_mm - r_max) <= 1e-9:
                return ~in_max_mask
            if r_min < shrink_mm < r_max and ring_ys_idx is not None and ring_xs_idx is not None:
                allowed_g = board_poly.buffer(-shrink_mm)
                if not allowed_g.is_empty:
                    inside = in_max_mask.copy()
                    if ring_xs_mm is not None and ring_ys_mm is not None and ring_xs_mm.size > 0:
                        sh.prepare(allowed_g)
                        inside[ring_ys_idx, ring_xs_idx] = sh.intersects_xy(allowed_g, ring_xs_mm, ring_ys_mm)
                    return ~inside
        allowed_g = board_poly.buffer(-shrink_mm)
        if allowed_g.is_empty:
            allowed_g = board_poly.buffer(-fallback_shrink_mm)
        return ~rasterize_geom(allowed_g, x0_mm, y0_mm, step_mm, W, H, xs_all=xs_all, ys_all=ys_all)

    for wi, w_um in enumerate(width_um):
        hw = (w_um / 1000.0) / 2.0
        wall = _board_wall_for_shrink(shrink_radii[wi], min(hw + grid_pad_mm, edge_clr_mm))
        if holes:
            h_buf = hole_clr_mm + hw + grid_pad_mm
            for hg in holes:
                _or_mask_bbox(
                    wall,
                    hg.buffer(h_buf, quad_segs=12),
                    x0_mm, y0_mm, step_mm, W, H,
                    xs_all=xs_all, ys_all=ys_all,
                )
        for li in range(L):
            static[wi, li, wall] = -1
            if slot_holes and slot_clr_mm > hole_clr_mm and route_layers[li].startswith("In"):
                s_buf = slot_clr_mm + hw + grid_pad_mm
                for sg in slot_holes:
                    _stamp_wall_bbox(
                        static[wi, li],
                        sg.buffer(s_buf, quad_segs=12),
                        x0_mm, y0_mm, step_mm, W, H,
                        xs_all=xs_all, ys_all=ys_all,
                    )
            if keep_tracks[li]:
                k_buf = hw + 0.015
                for kg in keep_tracks[li]:
                    _stamp_wall_bbox(
                        static[wi, li],
                        kg.buffer(k_buf, quad_segs=8),
                        x0_mm, y0_mm, step_mm, W, H,
                        xs_all=xs_all, ys_all=ys_all,
                    )

    # Via layer static[K, 0]
    vwall = _board_wall_for_shrink(via_shrink, via_od_mm / 2.0)
    static[K, 0, vwall] = -1
    if holes:
        v_hole_buf = max(hole_clr_mm + via_od_mm / 2.0, h2h_mm + via_drill_mm / 2.0) + grid_pad_mm
        for hg in holes:
            _stamp_wall_bbox(
                static[K, 0],
                hg.buffer(v_hole_buf, quad_segs=12),
                x0_mm, y0_mm, step_mm, W, H,
                xs_all=xs_all, ys_all=ys_all,
            )
    if slot_holes and slot_clr_mm > hole_clr_mm:
        v_slot_buf = max(slot_clr_mm + via_od_mm / 2.0, h2h_mm + via_drill_mm / 2.0) + grid_pad_mm
        for sg in slot_holes:
            _stamp_wall_bbox(
                static[K, 0],
                sg.buffer(v_slot_buf, quad_segs=12),
                x0_mm, y0_mm, step_mm, W, H,
                xs_all=xs_all, ys_all=ys_all,
            )
    if keep_vias:
        kv_buf = via_od_mm / 2.0 + 0.01
        for kg in keep_vias:
            _stamp_wall_bbox(
                static[K, 0],
                kg.buffer(kv_buf, quad_segs=8),
                x0_mm, y0_mm, step_mm, W, H,
                xs_all=xs_all, ys_all=ys_all,
            )
    via_exclude_extra = [_fix_poly(g) for g in spec.via_exclude_extra if g is not None and not g.is_empty]
    if via_exclude_extra:
        ve_buf = via_drill_mm / 2.0 + 0.015
        for eg in via_exclude_extra:
            _stamp_wall_bbox(
                static[K, 0],
                eg.buffer(ve_buf, quad_segs=8),
                x0_mm, y0_mm, step_mm, W, H,
                xs_all=xs_all, ys_all=ys_all,
            )

    # Stamp locked existing obstacles (tracks, vias, pours, foreign copper) in place over local bbox
    locked_for_stubs: Dict[int, List[Tuple[int, sh.Geometry, float]]] = {i: [] for i in range(L)}
    locked_obs_by_layer: Dict[int, List[Tuple[str, sh.Geometry, float, bool]]] = {i: [] for i in range(L)}
    for obs in spec.locked_obstacles:
        og = _fix_poly(obs.geom)
        if og.is_empty:
            continue
        obs_nid = get_net_id(obs.net) if obs.net else -1
        # If the obstacle belongs to an ignored/unscoped net, treat it as a hard wall for all routed nets
        if obs.net and not _is_net_routable(obs.net, ignored_nets, include_nets):
            obs_nid = -1
        oclr = max(clr_mm, float(obs.clearance_mm)) if obs.clearance_mm is not None else clr_mm
        target_lis = [lname_to_idx[ln] for ln in obs.layer_names if ln in lname_to_idx]
        drc_owner_net = obs.net if obs_nid > 0 else ""
        obs_blocks_vias = bool(obs.blocks_vias or obs_nid < 0)
        for li in target_lis:
            locked_for_stubs[li].append((obs_nid, og, oclr))
            locked_obs_by_layer[li].append((drc_owner_net, og, oclr, obs_blocks_vias))
        for wi, w_um in enumerate(width_um):
            hw = (w_um / 1000.0) / 2.0
            bbox_hit = _geom_bbox_hit(
                og.buffer(oclr + hw + grid_pad_mm, quad_segs=8),
                x0_mm, y0_mm, step_mm, W, H,
                xs_all=xs_all, ys_all=ys_all,
            )
            if bbox_hit is None:
                continue
            iy0, iy1, ix0, ix1, hit = bbox_hit
            for li in target_lis:
                sub = static[wi, li, iy0:iy1, ix0:ix1]
                if obs_nid < 0:
                    sub[hit] = -1
                else:
                    cur = sub[hit]
                    sub[hit] = np.where((cur == 0) | (cur == obs_nid), obs_nid, -1)
        # Unowned / non-routable obstacles ALWAYS block vias regardless of blocks_vias / allowViaInPad.
        if obs.blocks_vias or obs_nid < 0:
            _stamp_owner_bbox(
                static[K, 0],
                og.buffer(oclr + via_od_mm / 2.0 + grid_pad_mm, quad_segs=8),
                obs_nid,
                x0_mm, y0_mm, step_mm, W, H,
                xs_all=xs_all, ys_all=ys_all,
            )

    # Stamp pads with net ownership in place over each pad's local bbox; ignored/unscoped/NC pads become -1 walls
    for pinfo in pads.values():
        is_routable = _is_net_routable(pinfo.net, ignored_nets, include_nets)
        owner = pinfo.net_id if (pinfo.net_id > 0 and is_routable) else -1
        pclr = max(clr_mm, pinfo.clearance_mm)
        for li, pg in pinfo.cu_polys.items():
            for wi, w_um in enumerate(width_um):
                hw = (w_um / 1000.0) / 2.0
                _stamp_owner_bbox(
                    static[wi, li],
                    pg.buffer(pclr + hw + grid_pad_mm, quad_segs=10),
                    owner,
                    x0_mm, y0_mm, step_mm, W, H,
                    xs_all=xs_all, ys_all=ys_all,
                )
            _stamp_owner_bbox(
                static[K, 0],
                pg.buffer(pclr + via_od_mm / 2.0 + grid_pad_mm, quad_segs=10),
                owner,
                x0_mm, y0_mm, step_mm, W, H,
                xs_all=xs_all, ys_all=ys_all,
            )

    # 1-cell border guard
    static[:, :, 0, :] = -1
    static[:, :, H - 1, :] = -1
    static[:, :, :, 0] = -1
    static[:, :, :, W - 1] = -1

    # BFS reachability helper & escape stubs for pin_nodes
    def is_open_component(li: int, ix: int, iy: int, nid: int, min_cells: int = 16) -> bool:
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

    pad_trees: Dict[int, Tuple[List[Tuple[int, sh.Geometry, float]], Any, float]] = {}
    for li in range(L):
        items_li = [
            (p.net_id, p.cu_polys[li], max(clr_mm, p.clearance_mm))
            for p in pads.values()
            if li in p.cu_polys
        ]
        items_li.extend(locked_for_stubs[li])
        for hg in holes:
            items_li.append((-1, hg, hole_clr_mm))
        if route_layers[li].startswith("In") and slot_holes and slot_clr_mm > hole_clr_mm:
            for sg in slot_holes:
                items_li.append((-1, sg, slot_clr_mm))
        for kg in keep_tracks[li]:
            items_li.append((-1, kg, DEFAULT_MARGINS.stub_probe_cushion_mm))
        max_oclr = max((x[2] for x in items_li), default=clr_mm)
        tree_li = sh.STRtree([x[1] for x in items_li]) if items_li else None
        pad_trees[li] = (items_li, tree_li, max_oclr)

    stub_hw = (width_um[0] / 1000.0) / 2.0
    allowed_stub_edge = board_poly.buffer(-(edge_clr_mm + stub_hw + 0.004))
    if not allowed_stub_edge.is_empty:
        sh.prepare(allowed_stub_edge)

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
        if not allowed_stub_edge.is_empty and not allowed_stub_edge.covers(ext_seg):
            return False
        items_li, tree_li, max_oclr = pad_trees[li]
        if tree_li is not None:
            q_dist = max(max_oclr, p_clr_mm) + stub_hw + DEFAULT_MARGINS.stub_probe_cushion_mm + 0.01
            for q_idx in tree_li.query(
                ext_seg,
                predicate="dwithin",
                distance=q_dist,
            ):
                onid, og, oclr = items_li[q_idx]
                if onid == nid and nid > 0:
                    continue
                if ext_seg.distance(og) < max(oclr, p_clr_mm) + stub_hw + 0.003:
                    return False
        return True

    pin_nodes: Dict[str, Tuple[int, List[Tuple[float, float]]]] = {}
    pin_node_fallbacks: List[str] = []
    N = W * H
    for key, pinfo in pads.items():
        if not _is_net_routable(pinfo.net, ignored_nets, include_nets):
            continue
        if pinfo.net_id <= 0 or not pinfo.layers:
            continue
        px, py = pinfo.xy_mm
        gx = int(round((px - x0_mm) / step_mm))
        gy = int(round((py - y0_mm) / step_mm))
        nid = pinfo.net_id
        best: Optional[Tuple[int, List[Tuple[float, float]]]] = None
        for li in pinfo.layers:
            found_pt: Optional[Tuple[int, List[Tuple[float, float]]]] = None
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
                    stub = [(px, py), (nx_mm, ny_mm)] if math.hypot(nx_mm - px, ny_mm - py) > 1e-4 else []
                    found_pt = (li * N + iy * W + ix, stub)
                    break
                if found_pt is not None:
                    break

            if found_pt is None:
                fcx, fcy = fp_centers.get(pinfo.ref, (px, py))
                base_ang = math.atan2(py - fcy, px - fcx) if math.hypot(px - fcx, py - fcy) > 0.05 else 0.0
                angles = [
                    base_ang + k_a * (math.pi / 8.0)
                    for k_a in (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8)
                ]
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
                            _stamp_owner_bbox(
                                static[wi, li],
                                stub_seg.buffer(max(clr_mm, pinfo.clearance_mm) + hw_w + grid_pad_mm, quad_segs=8),
                                nid,
                                x0_mm, y0_mm, step_mm, W, H,
                                xs_all=xs_all, ys_all=ys_all,
                            )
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
            found_safe: Optional[Tuple[int, int, int]] = None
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
            best = (li_fb * N + iy_fb * W + ix_fb, [(px, py), (x0_mm + ix_fb * step_mm, y0_mm + iy_fb * step_mm)])
        pin_nodes[key] = best

    eb = ExtractedBoardCls(
        pcb_path=spec.source_path,
        copper_count=copper_count,
        route_layers=route_layers,
        route_layer_ids=route_layer_ids,
        plane_nets={k: list(v) for k, v in spec.plane_nets.items()},
        pour_nets=set(spec.pour_nets),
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
        pin_node_fallbacks=pin_node_fallbacks,
    )
    pour_geoms_by_net: Dict[str, List[Tuple[int, sh.Geometry]]] = {}
    for net_name, lp_list in (spec.pour_geoms or {}).items():
        entries: List[Tuple[int, sh.Geometry]] = []
        for ln, pg in lp_list:
            li = lname_to_idx.get(ln)
            fixed_pg = _fix_poly(pg)
            if li is None or fixed_pg.is_empty:
                continue
            entries.append((li, fixed_pg))
        if entries:
            pour_geoms_by_net[net_name] = entries
    eb._locked_obstacles_by_layer = locked_obs_by_layer
    eb._pour_geoms_by_net = pour_geoms_by_net
    return eb


def make_internal_drc_report(
    eb: Any,
    result: InMemRouteResult,
    *,
    source_name: str = "board",
) -> Dict[str, Any]:
    """Build a KiCad DRC v1 JSON report offline using exact Shapely geometry checks."""
    clr_mm = eb.clearance_um / 1000.0
    edge_clr_mm = eb.edge_clr_um / 1000.0
    hole_clr_mm = max(eb.hole_clr_um, eb.clearance_um) / 1000.0
    h2h_mm = eb.hole_to_hole_um / 1000.0
    min_track_mm = (eb.width_um[0] / 1000.0) if getattr(eb, "width_um", None) else 0.0
    violations: List[Dict[str, Any]] = []
    unconnected_items: List[Dict[str, Any]] = []

    by_layer: Dict[int, List[Tuple[str, float, sh.Geometry, Tuple[float, float]]]] = defaultdict(list)
    for net, li, w_mm, p0, p1 in result.tracks:
        if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 1e-6:
            continue
        seg = sh.LineString([p0, p1])
        by_layer[li].append((net, float(w_mm), seg, ((p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0)))

    pads_by_layer: Dict[int, List[Tuple[str, str, sh.Geometry, float]]] = defaultdict(list)
    for p in eb.pads.values():
        p_clr = max(clr_mm, float(p.clearance_mm))
        for li, pg in p.cu_polys.items():
            if pg is not None and not pg.is_empty:
                pads_by_layer[li].append((p.net, p.key, pg, p_clr))

    # Collect per-layer track keepouts and board-wide via keepouts from keep_tracks/keep_vias/rule_keepouts.
    keepouts_by_layer: Dict[int, List[sh.Geometry]] = defaultdict(list)
    keepout_wkb_by_layer: Dict[int, Set[bytes]] = defaultdict(set)
    for li, kgs in (getattr(eb, "keep_tracks", {}) or {}).items():
        for kg in kgs:
            if kg is not None and not kg.is_empty:
                wb = kg.wkb
                if wb not in keepout_wkb_by_layer[li]:
                    keepout_wkb_by_layer[li].add(wb)
                    keepouts_by_layer[li].append(kg)

    via_keepouts: List[sh.Geometry] = []
    via_keepout_wkbs: Set[bytes] = set()
    for kg in getattr(eb, "keep_vias", ()) or ():
        if kg is not None and not kg.is_empty:
            wb = kg.wkb
            if wb not in via_keepout_wkbs:
                via_keepout_wkbs.add(wb)
                via_keepouts.append(kg)

    for r_layers, block_tr, block_vi, rpoly in getattr(eb, "rule_keepouts", ()) or ():
        if rpoly is None or rpoly.is_empty:
            continue
        wb = rpoly.wkb
        if block_tr:
            for li in r_layers:
                if wb not in keepout_wkb_by_layer[li]:
                    keepout_wkb_by_layer[li].add(wb)
                    keepouts_by_layer[li].append(rpoly)
        if block_vi and wb not in via_keepout_wkbs:
            via_keepout_wkbs.add(wb)
            via_keepouts.append(rpoly)

    locked_obs_by_layer: Dict[int, List[Tuple[str, sh.Geometry, float, bool]]] = (
        getattr(eb, "_locked_obstacles_by_layer", None) or {}
    )

    hole_geoms = [hg for hg in getattr(eb, "holes", ()) if hg is not None and not hg.is_empty]
    hole_tree = sh.STRtree(hole_geoms) if hole_geoms else None

    allowed_edge = eb.board_poly.buffer(-edge_clr_mm) if not eb.board_poly.is_empty else None
    if allowed_edge is not None and not allowed_edge.is_empty:
        sh.prepare(allowed_edge)

    for li, items in by_layer.items():
        lname = eb.route_layers[li] if li < len(eb.route_layers) else f"L{li}"
        if not items:
            continue
        max_w = max(it[1] for it in items)
        tree = sh.STRtree([it[2] for it in items])
        lpads = pads_by_layer.get(li, [])
        ptree = sh.STRtree([it[2] for it in lpads]) if lpads else None
        max_pclr = max((it[3] for it in lpads), default=clr_mm)
        lkeep = keepouts_by_layer.get(li, [])
        ktree = sh.STRtree(lkeep) if lkeep else None
        lobs = locked_obs_by_layer.get(li, [])
        otree = sh.STRtree([it[1] for it in lobs]) if lobs else None
        max_oclr = max((it[2] for it in lobs), default=clr_mm)

        for idx, (net, w_mm, seg, mid) in enumerate(items):
            hw = w_mm / 2.0
            if min_track_mm > 0.0 and (not math.isfinite(w_mm) or w_mm < min_track_mm - 1e-6):
                violations.append(
                    {
                        "type": "track_width",
                        "severity": "error",
                        "description": (
                            f"Track on {net} ({lname}) width {w_mm:.4f} mm < minimum {min_track_mm:.4f} mm"
                        ),
                        "items": [{"description": f"Track [{net}] on {lname}", "pos": {"x": mid[0], "y": mid[1]}}],
                    }
                )
            if allowed_edge is not None and not allowed_edge.is_empty and not allowed_edge.covers(seg.buffer(hw)):
                violations.append(
                    {
                        "type": "copper_edge_clearance",
                        "severity": "error",
                        "description": f"Track on {net} ({lname}) violates board edge clearance",
                        "items": [{"description": f"Track [{net}] on {lname}", "pos": {"x": mid[0], "y": mid[1]}}],
                    }
                )
            if ktree is not None:
                for ki in ktree.query(seg, predicate="dwithin", distance=hw + 0.02):
                    kg = lkeep[ki]
                    if seg.distance(kg) < hw - 1e-6:
                        violations.append(
                            {
                                "type": "copper_keepout",
                                "severity": "error",
                                "description": f"Track on {net} ({lname}) enters keepout area",
                                "items": [{"description": f"Track [{net}] on {lname}", "pos": {"x": mid[0], "y": mid[1]}}],
                            }
                        )
            if otree is not None:
                for oi in otree.query(seg, predicate="dwithin", distance=max_oclr + hw + 0.05):
                    onet, ogeom, oclr, _ = lobs[oi]
                    if onet and onet == net:
                        continue
                    gap = seg.distance(ogeom) - hw
                    if gap < oclr - 1e-3:
                        violations.append(
                            {
                                "type": "clearance" if gap >= 0 else "shorting_items",
                                "severity": "error",
                                "description": (
                                    f"Clearance {gap:.4f} mm < {oclr:.4f} mm between {net} and obstacle on {lname}"
                                ),
                                "items": [{"description": f"Track [{net}] on {lname}", "pos": {"x": mid[0], "y": mid[1]}}],
                            }
                        )
            for j in tree.query(seg, predicate="dwithin", distance=clr_mm + hw + max_w / 2.0 + 0.05):
                if j <= idx:
                    continue
                onet, ow_mm, oseg, _ = items[j]
                if onet == net:
                    continue
                gap = seg.distance(oseg) - hw - ow_mm / 2.0
                if gap < clr_mm - 1e-3:
                    violations.append(
                        {
                            "type": "clearance" if gap >= 0 else "shorting_items",
                            "severity": "error",
                            "description": (
                                f"Clearance {gap:.4f} mm < {clr_mm:.4f} mm between {net} and {onet} on {lname}"
                            ),
                            "items": [
                                {"description": f"Track [{net}] on {lname}", "pos": {"x": mid[0], "y": mid[1]}},
                                {"description": f"Track [{onet}] on {lname}", "pos": {"x": mid[0], "y": mid[1]}},
                            ],
                        }
                    )
            if ptree is not None:
                for pi in ptree.query(seg, predicate="dwithin", distance=max_pclr + hw + 0.05):
                    pnet, pkey, pgeom, p_clr = lpads[pi]
                    if pnet and pnet == net:
                        continue
                    gap = seg.distance(pgeom) - hw
                    if gap < p_clr - 1e-3:
                        violations.append(
                            {
                                "type": "clearance" if gap >= 0 else "shorting_items",
                                "severity": "error",
                                "description": (
                                    f"Clearance {gap:.4f} mm < {p_clr:.4f} mm between {net} and pad {pkey} on {lname}"
                                ),
                                "items": [
                                    {"description": f"Track [{net}] on {lname}", "pos": {"x": mid[0], "y": mid[1]}},
                                    {"description": f"Pad {pkey} [{pnet}] on {lname}", "pos": {"x": mid[0], "y": mid[1]}},
                                ],
                            }
                        )
            if hole_tree is not None:
                for hi in hole_tree.query(seg, predicate="dwithin", distance=hole_clr_mm + hw + 0.05):
                    gap = seg.distance(hole_geoms[hi]) - hw
                    if gap < hole_clr_mm - 1e-3:
                        violations.append(
                            {
                                "type": "hole_clearance",
                                "severity": "error",
                                "description": f"Track on {net} ({lname}) hole clearance {gap:.4f} mm < {hole_clr_mm:.4f} mm",
                                "items": [{"description": f"Track [{net}] on {lname}", "pos": {"x": mid[0], "y": mid[1]}}],
                            }
                        )

    # Check vias against board edge, each other, foreign tracks, foreign pads, and holes
    if result.vias:
        raw_via_dims = getattr(result, "_via_dims_mm", None)
        via_dims: List[Tuple[float, float]] = [
            (
                float(raw_via_dims[i][0]) if (raw_via_dims and i < len(raw_via_dims)) else float(result.via_od_mm),
                float(raw_via_dims[i][1]) if (raw_via_dims and i < len(raw_via_dims)) else float(result.via_drill_mm),
            )
            for i in range(len(result.vias))
        ]
        max_via_od = max((d[0] for d in via_dims), default=result.via_od_mm)
        max_via_drill = max((d[1] for d in via_dims), default=result.via_drill_mm)
        vpts = [sh.Point(x, y) for _, x, y in result.vias]
        vtree = sh.STRtree(vpts)
        via_pair_req = max(max_via_od + clr_mm, max_via_drill + h2h_mm)
        track_trees_by_layer = {
            li: (items, sh.STRtree([it[2] for it in items]), max(it[1] for it in items))
            for li, items in by_layer.items()
            if items
        }
        pad_trees_by_layer = {
            li: (lpads, sh.STRtree([it[2] for it in lpads]), max(it[3] for it in lpads))
            for li, lpads in pads_by_layer.items()
            if lpads
        }
        for i, (net, vx, vy) in enumerate(result.vias):
            vpt = vpts[i]
            od_i, dr_i = via_dims[i]
            vr_i = od_i / 2.0
            vdr_i = dr_i / 2.0
            if not eb.board_poly.is_empty:
                edge_i = eb.board_poly.buffer(-(edge_clr_mm + vr_i))
                if edge_i.is_empty or not edge_i.covers(vpt):
                    violations.append(
                        {
                            "type": "copper_edge_clearance",
                            "severity": "error",
                            "description": f"Via on {net} violates board edge clearance",
                            "items": [{"description": f"Via [{net}]", "pos": {"x": vx, "y": vy}}],
                        }
                    )
            for j in vtree.query(vpt, predicate="dwithin", distance=via_pair_req + 0.05):
                if j <= i:
                    continue
                onet, ox, oy = result.vias[j]
                od_j, dr_j = via_dims[j]
                dist = math.hypot(vx - ox, vy - oy)
                # Hole-to-hole drill spacing applies to ALL via pairs regardless of net.
                h2h_gap = dist - (dr_i + dr_j) / 2.0
                if h2h_gap < h2h_mm - 1e-3:
                    violations.append(
                        {
                            "type": "hole_to_hole",
                            "severity": "error",
                            "description": (
                                f"Via hole-to-hole clearance {h2h_gap:.4f} mm < {h2h_mm:.4f} mm "
                                f"between [{net}] and [{onet}]"
                            ),
                            "items": [
                                {"description": f"Via [{net}]", "pos": {"x": vx, "y": vy}},
                                {"description": f"Via [{onet}]", "pos": {"x": ox, "y": oy}},
                            ],
                        }
                    )
                if onet == net:
                    continue
                gap = dist - (od_i + od_j) / 2.0
                if gap < clr_mm - 1e-3:
                    violations.append(
                        {
                            "type": "clearance" if gap >= 0 else "shorting_items",
                            "severity": "error",
                            "description": f"Via clearance {gap:.4f} mm < {clr_mm:.4f} mm between {net} and {onet}",
                            "items": [
                                {"description": f"Via [{net}]", "pos": {"x": vx, "y": vy}},
                                {"description": f"Via [{onet}]", "pos": {"x": ox, "y": oy}},
                            ],
                        }
                    )
            for li, (items, ttree, max_w) in track_trees_by_layer.items():
                lname = eb.route_layers[li] if li < len(eb.route_layers) else f"L{li}"
                for ti in ttree.query(vpt, predicate="dwithin", distance=vr_i + max_w / 2.0 + clr_mm + 0.05):
                    onet, ow_mm, oseg, _ = items[ti]
                    if onet == net:
                        continue
                    gap = vpt.distance(oseg) - vr_i - ow_mm / 2.0
                    if gap < clr_mm - 1e-3:
                        violations.append(
                            {
                                "type": "clearance" if gap >= 0 else "shorting_items",
                                "severity": "error",
                                "description": (
                                    f"Via [{net}] to Track [{onet}] clearance {gap:.4f} mm < {clr_mm:.4f} mm on {lname}"
                                ),
                                "items": [
                                    {"description": f"Via [{net}]", "pos": {"x": vx, "y": vy}},
                                    {"description": f"Track [{onet}] on {lname}", "pos": {"x": vx, "y": vy}},
                                ],
                            }
                        )
            for li, (lpads, ptree, max_pclr) in pad_trees_by_layer.items():
                lname = eb.route_layers[li] if li < len(eb.route_layers) else f"L{li}"
                for pi in ptree.query(vpt, predicate="dwithin", distance=vr_i + max_pclr + 0.05):
                    pnet, pkey, pgeom, p_clr = lpads[pi]
                    if pnet and pnet == net:
                        continue
                    gap = vpt.distance(pgeom) - vr_i
                    if gap < p_clr - 1e-3:
                        violations.append(
                            {
                                "type": "clearance" if gap >= 0 else "shorting_items",
                                "severity": "error",
                                "description": (
                                    f"Via [{net}] to Pad {pkey} clearance {gap:.4f} mm < {p_clr:.4f} mm on {lname}"
                                ),
                                "items": [
                                    {"description": f"Via [{net}]", "pos": {"x": vx, "y": vy}},
                                    {"description": f"Pad {pkey} [{pnet}] on {lname}", "pos": {"x": vx, "y": vy}},
                                ],
                            }
                        )
            if hole_tree is not None:
                v_hole_req = max(hole_clr_mm + vr_i, h2h_mm + vdr_i)
                for hi in hole_tree.query(vpt, predicate="dwithin", distance=v_hole_req + 0.05):
                    if vpt.distance(hole_geoms[hi]) < v_hole_req - 1e-3:
                        violations.append(
                            {
                                "type": "hole_clearance",
                                "severity": "error",
                                "description": f"Via [{net}] violates hole clearance",
                                "items": [{"description": f"Via [{net}]", "pos": {"x": vx, "y": vy}}],
                            }
                        )
            for kg in via_keepouts:
                if vpt.distance(kg) < vr_i - 1e-6:
                    violations.append(
                        {
                            "type": "via_keepout",
                            "severity": "error",
                            "description": f"Via [{net}] enters via keepout area",
                            "items": [{"description": f"Via [{net}]", "pos": {"x": vx, "y": vy}}],
                        }
                    )
            for li, lobs in locked_obs_by_layer.items():
                lname = eb.route_layers[li] if li < len(eb.route_layers) else f"L{li}"
                for onet, ogeom, oclr, blocks_vias in lobs:
                    if not blocks_vias:
                        continue
                    if onet and onet == net:
                        continue
                    gap = vpt.distance(ogeom) - vr_i
                    if gap < oclr - 1e-3:
                        violations.append(
                            {
                                "type": "clearance" if gap >= 0 else "shorting_items",
                                "severity": "error",
                                "description": (
                                    f"Via [{net}] clearance {gap:.4f} mm < {oclr:.4f} mm to obstacle on {lname}"
                                ),
                                "items": [{"description": f"Via [{net}]", "pos": {"x": vx, "y": vy}}],
                            }
                        )

    reported_unrouted_nets: Set[str] = set()
    for fail in result.unrouted_net_failures:
        reported_unrouted_nets.add(fail.net_name)
        unconnected_items.append(
            {
                "type": "unconnected_items",
                "severity": "error",
                "description": fail.description or f"Unrouted net {fail.net_name}",
                "items": [{"description": f"Net [{fail.net_name}]", "pos": {"x": 0.0, "y": 0.0}}],
            }
        )

    # Verify actual pad-to-pad electrical connectivity across routed tracks & vias for every multi-pin net.
    tracks_by_net: Dict[str, List[Tuple[int, float, sh.Geometry]]] = defaultdict(list)
    for net, li, w_mm, p0, p1 in result.tracks:
        seg = sh.LineString([p0, p1]) if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) >= 1e-6 else sh.Point(p0)
        tracks_by_net[net].append((int(li), float(w_mm), seg))
    raw_via_dims_conn = getattr(result, "_via_dims_mm", None)
    vias_by_net: Dict[str, List[Tuple[float, float, float, sh.Geometry]]] = defaultdict(list)
    for idx_v, (net, vx, vy) in enumerate(result.vias):
        od_v = (
            float(raw_via_dims_conn[idx_v][0])
            if (raw_via_dims_conn and idx_v < len(raw_via_dims_conn))
            else float(result.via_od_mm)
        )
        vias_by_net[net].append((float(vx), float(vy), od_v / 2.0, sh.Point(vx, vy)))

    pour_nets = set(getattr(eb, "pour_nets", ()) or ())
    pour_geoms_by_net: Dict[str, List[Tuple[int, sh.Geometry]]] = getattr(eb, "_pour_geoms_by_net", None) or {}
    route_layer_set = set(getattr(eb, "route_layers", ()) or ())
    dedicated_plane_nets = {
        nn
        for nn, ls in (getattr(eb, "plane_nets", {}) or {}).items()
        if ls and not any(ln in route_layer_set for ln in ls)
    }
    conn_eps = 0.001

    for net_name, pad_keys in sorted((getattr(eb, "net_pads", {}) or {}).items()):
        if len(pad_keys) < 2 or net_name in reported_unrouted_nets:
            continue
        net_pours = list(pour_geoms_by_net.get(net_name, ()))
        if net_name in dedicated_plane_nets or (net_name in pour_nets and not net_pours):
            continue
        net_pads_list = [eb.pads[pk] for pk in pad_keys if pk in eb.pads]
        if len(net_pads_list) < 2:
            continue

        n_pads = len(net_pads_list)
        net_tracks = tracks_by_net.get(net_name, [])
        net_vias = vias_by_net.get(net_name, [])
        n_tracks = len(net_tracks)
        n_vias = len(net_vias)
        n_pours = len(net_pours)
        total_nodes = n_pads + n_tracks + n_vias + n_pours

        parent = list(range(total_nodes))

        def _uf_find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def _uf_union(a: int, b: int) -> None:
            ra, rb = _uf_find(a), _uf_find(b)
            if ra != rb:
                parent[rb] = ra

        # Direct pad-to-pad contact on shared layer
        for i in range(n_pads):
            pi = net_pads_list[i]
            for j in range(i + 1, n_pads):
                pj = net_pads_list[j]
                for li in pi.layers:
                    if li in pj.cu_polys and li in pi.cu_polys:
                        if pi.cu_polys[li].distance(pj.cu_polys[li]) <= conn_eps:
                            _uf_union(i, j)
                            break

        # Index tracks per layer for fast O(N log N) connectivity edges
        net_tracks_by_layer: Dict[int, List[Tuple[int, float, sh.Geometry]]] = defaultdict(list)
        for ti, (li, w_mm, seg) in enumerate(net_tracks):
            net_tracks_by_layer[li].append((n_pads + ti, w_mm, seg))

        for li, tlist in net_tracks_by_layer.items():
            if not tlist:
                continue
            max_tw = max(w for _, w, _ in tlist)
            ttree = sh.STRtree([g for _, _, g in tlist])
            # Track-to-track contact on same layer
            for idx_a, (node_a, wa, ga) in enumerate(tlist):
                for idx_b in ttree.query(ga, predicate="dwithin", distance=(wa + max_tw) / 2.0 + conn_eps + 0.01):
                    if idx_b <= idx_a:
                        continue
                    node_b, wb, gb = tlist[idx_b]
                    if ga.distance(gb) <= (wa + wb) / 2.0 + conn_eps:
                        _uf_union(node_a, node_b)
            # Pad-to-track contact on layer li
            for i, p in enumerate(net_pads_list):
                pg = p.cu_polys.get(li)
                if pg is None or pg.is_empty:
                    continue
                for idx_t in ttree.query(pg, predicate="dwithin", distance=max_tw / 2.0 + conn_eps + 0.01):
                    node_t, wt, gt = tlist[idx_t]
                    if gt.distance(pg) <= wt / 2.0 + conn_eps:
                        _uf_union(i, node_t)
            # Via-to-track contact (through-vias bridge all routing layers)
            for vi_idx, (_vx, _vy, vr_i, vpt) in enumerate(net_vias):
                node_v = n_pads + n_tracks + vi_idx
                for idx_t in ttree.query(vpt, predicate="dwithin", distance=vr_i + max_tw / 2.0 + conn_eps + 0.01):
                    node_t, wt, gt = tlist[idx_t]
                    if vpt.distance(gt) <= vr_i + wt / 2.0 + conn_eps:
                        _uf_union(node_v, node_t)

        # Via-to-pad and via-to-via contact
        if net_vias:
            for vi_idx, (vx, vy, vr_i, vpt) in enumerate(net_vias):
                node_v = n_pads + n_tracks + vi_idx
                for i, p in enumerate(net_pads_list):
                    for pg in p.cu_polys.values():
                        if pg is not None and not pg.is_empty and vpt.distance(pg) <= vr_i + conn_eps:
                            _uf_union(node_v, i)
                            break
                for vj_idx in range(vi_idx + 1, n_vias):
                    ox, oy, vr_j, _ = net_vias[vj_idx]
                    if math.hypot(vx - ox, vy - oy) <= vr_i + vr_j + conn_eps:
                        _uf_union(node_v, n_pads + n_tracks + vj_idx)

        # Layer-scoped copper pour nodes: join ONLY on same layer or through real vertical copper (vias/PTH pads).
        if net_pours:
            pour_base = n_pads + n_tracks + n_vias
            for pi_idx, (pli, pgeom) in enumerate(net_pours):
                node_p = pour_base + pi_idx
                for i, p in enumerate(net_pads_list):
                    pad_g = p.cu_polys.get(pli)
                    if pad_g is not None and not pad_g.is_empty and pad_g.distance(pgeom) <= conn_eps:
                        _uf_union(i, node_p)
                for node_t, wt, gt in net_tracks_by_layer.get(pli, ()):
                    if gt.distance(pgeom) <= wt / 2.0 + conn_eps:
                        _uf_union(node_t, node_p)
                for vi_idx, (_vx, _vy, vr_i, vpt) in enumerate(net_vias):
                    if vpt.distance(pgeom) <= vr_i + conn_eps:
                        _uf_union(n_pads + n_tracks + vi_idx, node_p)
            for p1 in range(n_pours):
                li1, g1 = net_pours[p1]
                for p2 in range(p1 + 1, n_pours):
                    li2, g2 = net_pours[p2]
                    if li1 == li2 and g1.distance(g2) <= conn_eps:
                        _uf_union(pour_base + p1, pour_base + p2)

        comp_to_pad: Dict[int, Any] = {}
        for i, p in enumerate(net_pads_list):
            r = _uf_find(i)
            if r not in comp_to_pad:
                comp_to_pad[r] = p
        if len(comp_to_pad) > 1:
            reps = list(comp_to_pad.values())
            unconnected_items.append(
                {
                    "type": "unconnected_items",
                    "severity": "error",
                    "description": f"Unconnected net {net_name} ({len(comp_to_pad)} disconnected pad groups)",
                    "items": [
                        {"description": f"Pad {reps[0].key} [{net_name}]", "pos": {"x": reps[0].xy_mm[0], "y": reps[0].xy_mm[1]}},
                        {"description": f"Pad {reps[1].key} [{net_name}]", "pos": {"x": reps[1].xy_mm[0], "y": reps[1].xy_mm[1]}},
                    ],
                }
            )

    return {
        "$schema": "https://schemas.kicad.org/drc.v1.json",
        "coordinate_units": "mm",
        "date": "",
        "kicad_version": "",
        "slime_version": VERSION,
        "source": source_name,
        "violations": violations,
        "unconnected_items": unconnected_items,
        "schematic_parity": [],
    }


def summarize_drc_report(drc: Mapping[str, Any]) -> Dict[str, Any]:
    """Summarize a KiCad DRC v1 report into compact counts & hotspot hints."""
    violations = list(drc.get("violations") or ())
    unconnected = list(drc.get("unconnected_items") or ())
    by_type: Dict[str, int] = defaultdict(int)
    for v in violations:
        by_type[str(v.get("type", "unknown"))] += 1
    checked_copper = drc.get("checked_copper", True) is not False
    status = drc.get("status")
    is_clean = (
        len(violations) == 0
        and len(unconnected) == 0
        and checked_copper
        and status not in ("unsupported", "incomplete", "unrouted")
    )
    out: Dict[str, Any] = {
        "violation_count": len(violations),
        "unconnected_count": len(unconnected),
        "schematic_parity_count": len(list(drc.get("schematic_parity") or ())),
        "by_type": dict(by_type),
        "clean": is_clean,
    }
    if not checked_copper:
        out["checked_copper"] = False
    if status is not None:
        out["status"] = status
    return out


def stitch_gnd_vias(
    eb: Any,
    result: InMemRouteResult,
    *,
    gnd_net: Optional[str] = None,
    pitch_mm: Optional[float] = None,
    local_return_mm: float = 2.0,
    local_min_sep_mm: float = 1.6,
    margin_mm: float = 0.05,
) -> List[Tuple[str, float, float]]:
    """Place DRC-safe GND return & pour stitching through-vias using `kh.available` + Shapely checks.

    Returns newly placed `(net_name, x_mm, y_mm)` tuples without mutating `result.vias`.
    """
    if gnd_net is not None:
        gnd_name = gnd_net if (gnd_net in eb.net_ids or any(p.net == gnd_net for p in eb.pads.values())) else ""
    elif "GND" in eb.net_ids:
        gnd_name = "GND"
    elif "/GND" in eb.net_ids:
        gnd_name = "/GND"
    else:
        gnd_name = next((nm for nm in sorted(eb.net_ids) if is_ground_net(nm)), "")
    if not gnd_name:
        return []

    gnd_nid = int(eb.net_ids.get(gnd_name, 0))
    clr_mm = eb.clearance_um / 1000.0
    edge_clr_mm = eb.edge_clr_um / 1000.0
    hole_clr_mm = max(eb.hole_clr_um, eb.clearance_um) / 1000.0
    h2h_mm = eb.hole_to_hole_um / 1000.0
    slot_clr_mm = float(getattr(eb, "slot_clr_mm", 0.0) or 0.0)
    via_od_mm = float(result.via_od_mm)
    via_drill_mm = float(result.via_drill_mm)
    via_r = via_od_mm / 2.0
    drill_r = via_drill_mm / 2.0
    step_mm = eb.step_um / 1000.0
    if pitch_mm is None:
        pitch_mm = 3.2 if len(eb.route_layers) <= 2 else 3.6

    allowed_edge = eb.board_poly.buffer(-(edge_clr_mm + via_r + margin_mm))
    if allowed_edge.is_empty:
        return []
    sh.prepare(allowed_edge)

    # Build exact Shapely obstacle STRtree with per-item required center-to-geometry distance.
    obs: List[Tuple[sh.Geometry, float]] = []
    for net, _li, w_mm, p0, p1 in result.tracks:
        if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 1e-6:
            continue
        hw = float(w_mm) / 2.0
        if net == gnd_name:
            lim = via_r + hw + 0.05
        else:
            lim = max(clr_mm + via_r, hole_clr_mm + drill_r) + hw + margin_mm
        obs.append((sh.LineString([p0, p1]), lim))

    for p in eb.pads.values():
        p_clr = max(clr_mm, float(p.clearance_mm))
        lim = max(p_clr + via_r, hole_clr_mm + drill_r) + margin_mm
        for pg in p.cu_polys.values():
            if pg is not None and not pg.is_empty:
                obs.append((pg, lim))

    hole_lim = max(hole_clr_mm + via_r, h2h_mm + drill_r) + margin_mm
    for hg in eb.holes:
        if hg is not None and not hg.is_empty:
            obs.append((hg, hole_lim))

    if slot_clr_mm > hole_clr_mm:
        slot_lim = max(slot_clr_mm + via_r, h2h_mm + drill_r) + margin_mm
        for sg in getattr(eb, "slot_holes", ()):
            if sg is not None and not sg.is_empty:
                obs.append((sg, slot_lim))

    ko_lim = via_r + margin_mm + 0.02
    for kg in eb.keep_vias:
        if kg is not None and not kg.is_empty:
            obs.append((kg, ko_lim))
    for klist in eb.keep_tracks.values():
        for kg in klist:
            if kg is not None and not kg.is_empty:
                obs.append((kg, ko_lim))
    for pe in eb.via_exclude_extra:
        if pe is not None and not pe.is_empty:
            obs.append((pe, ko_lim))

    existing_via_lim = max(via_od_mm + clr_mm, via_drill_mm + h2h_mm) + margin_mm
    for _net, vx, vy in result.vias:
        obs.append((sh.Point(vx, vy), existing_via_lim))

    max_lim = max((lim for _, lim in obs), default=0.0)
    tree = sh.STRtree([g for g, _ in obs]) if obs else None

    # Pre-filter with KernelHandle.available(gnd_nid, kh.K) when libslime_route.so is loadable,
    # stamping final tracks & vias in place over their local bboxes (zero full-board mask allocs).
    kh: Any = None
    avail: Optional[np.ndarray] = None
    try:
        from slime.route.kernel import KernelHandle

        K = len(eb.width_um)
        static_now = eb.static.copy()
        xs_all = eb.x0_mm + np.arange(eb.W, dtype=np.float64) * step_mm
        ys_all = eb.y0_mm + np.arange(eb.H, dtype=np.float64) * step_mm
        for _net, _li, w_mm, p0, p1 in result.tracks:
            if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 1e-6:
                continue
            hw = float(w_mm) / 2.0
            seg = sh.LineString([p0, p1])
            vbuf = max(clr_mm + via_r, hole_clr_mm + drill_r) + hw + margin_mm
            _stamp_wall_bbox(
                static_now[K, 0],
                seg.buffer(vbuf, quad_segs=6),
                eb.x0_mm, eb.y0_mm, step_mm, eb.W, eb.H,
                xs_all=xs_all, ys_all=ys_all,
            )
        for _net, vx, vy in result.vias:
            _stamp_wall_bbox(
                static_now[K, 0],
                sh.Point(vx, vy).buffer(existing_via_lim, quad_segs=8),
                eb.x0_mm, eb.y0_mm, step_mm, eb.W, eb.H,
                xs_all=xs_all, ys_all=ys_all,
            )
        kh = KernelHandle(
            eb.W, eb.H, len(eb.route_layers), eb.step_um, eb.clearance_um, eb.width_um,
            max(150, round(via_od_mm * 1000.0)), eb.clearance_um, static_now,
            via_drill_um=max(75, round(via_drill_mm * 1000.0)), hole_to_hole_um=eb.hole_to_hole_um,
        )
        avail = kh.available(gnd_nid, kh.K).reshape(eb.H, eb.W)
    except Exception:
        if kh is not None:
            try:
                kh.close()
            except Exception:
                pass
        kh = None
        avail = None

    same_via_floor = max(via_drill_mm + h2h_mm + margin_mm, via_od_mm + clr_mm + margin_mm)
    gnd_refs: List[Tuple[float, float]] = [
        (float(vx), float(vy)) for vn, vx, vy in result.vias if vn == gnd_name
    ]
    for p in eb.pads.values():
        if p.net == gnd_name and p.is_pth:
            gnd_refs.append((float(p.xy_mm[0]), float(p.xy_mm[1])))

    def _is_clear(vx: float, vy: float, min_ref_sep: float) -> bool:
        min_sep_sq = min_ref_sep * min_ref_sep
        for ox, oy in gnd_refs:
            dx = vx - ox
            dy = vy - oy
            if dx * dx + dy * dy < min_sep_sq:
                return False
        pt = sh.Point(vx, vy)
        if not allowed_edge.covers(pt):
            return False
        if tree is not None:
            for q_idx in tree.query(pt, predicate="dwithin", distance=max_lim + 0.01):
                og, req = obs[q_idx]
                if pt.distance(og) < req:
                    return False
        return True

    added: List[Tuple[str, float, float]] = []
    try:
        # Phase A: local return vias near GND SMD pads.
        local_sep = max(local_min_sep_mm, same_via_floor)
        radii = [r for r in (0.7, 0.9, 1.1, 1.35, 1.65, 2.0) if r <= local_return_mm + 1e-6]
        angles = [k_a * (math.pi / 8.0) for k_a in range(16)]
        smd_gnd_pads = sorted(
            (p for p in eb.pads.values() if p.net == gnd_name and not p.is_pth and p.layers),
            key=lambda p: p.key,
        )
        for p in smd_gnd_pads:
            px, py = float(p.xy_mm[0]), float(p.xy_mm[1])
            if any(math.hypot(px - ox, py - oy) < local_sep for ox, oy in gnd_refs):
                continue
            placed_here = False
            for r_mm in radii:
                for ang in angles:
                    cx = px + r_mm * math.cos(ang)
                    cy = py + r_mm * math.sin(ang)
                    ix = int(round((cx - eb.x0_mm) / step_mm))
                    iy = int(round((cy - eb.y0_mm) / step_mm))
                    if not (1 <= ix < eb.W - 1 and 1 <= iy < eb.H - 1):
                        continue
                    if avail is not None and not avail[iy, ix]:
                        continue
                    vx = round(eb.x0_mm + ix * step_mm, 6)
                    vy = round(eb.y0_mm + iy * step_mm, 6)
                    if not _is_clear(vx, vy, local_sep):
                        continue
                    added.append((gnd_name, vx, vy))
                    gnd_refs.append((vx, vy))
                    if kh is not None and avail is not None:
                        u = iy * eb.W + ix
                        kh.paint(np.array([u], dtype=np.int32), np.array([kh.K], dtype=np.int32), +1)
                        avail[iy, ix] = 0
                    placed_here = True
                    break
                if placed_here:
                    break

        # Phase B: open-board grid stitching vias.
        pitch_cells = max(4, int(round(pitch_mm / step_mm)))
        grid_sep = max(1.8, pitch_mm * 0.55, same_via_floor)
        for iy in range(pitch_cells // 2, eb.H - 2, pitch_cells):
            for ix in range(pitch_cells // 2, eb.W - 2, pitch_cells):
                if avail is not None and not avail[iy, ix]:
                    continue
                vx = round(eb.x0_mm + ix * step_mm, 6)
                vy = round(eb.y0_mm + iy * step_mm, 6)
                if not _is_clear(vx, vy, grid_sep):
                    continue
                added.append((gnd_name, vx, vy))
                gnd_refs.append((vx, vy))
                if kh is not None and avail is not None:
                    u = iy * eb.W + ix
                    kh.paint(np.array([u], dtype=np.int32), np.array([kh.K], dtype=np.int32), +1)
                    avail[iy, ix] = 0
    finally:
        if kh is not None:
            try:
                kh.close()
            except Exception:
                pass

    return added


def call_route_inmem(
    eb: Any,
    cfg: Optional[RouteConfig] = None,
    *,
    on_progress=None,
    cancel_event=None,
) -> InMemRouteResult:
    """Lazily invoke `slime.route.solver.route_inmem` so compat modules import cleanly with no `pcbnew`."""
    from slime.route.solver import route_inmem

    return route_inmem(eb, cfg, on_progress=on_progress, cancel_event=cancel_event)
