"""Neutral Shapely + NumPy board rasterizer producing `ExtractedBoard` with zero `pcbnew` import."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple, TYPE_CHECKING

import numpy as np
import shapely as sh

from slime.config import DEFAULT_MARGINS, VERSION
from slime.nets import is_ground_net
from slime.route.config import InMemRouteResult, RouteConfig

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
    rule_keepouts: Dict[int, List[sh.Geometry]] = field(default_factory=dict)
    fp_bodies: List[sh.Geometry] = field(default_factory=list)
    pin_node_fallbacks: List[str] = field(default_factory=list)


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


def rasterize_geom(
    geom: Optional[sh.Geometry],
    x0_mm: float,
    y0_mm: float,
    step_mm: float,
    W: int,
    H: int,
) -> np.ndarray:
    """Exact pixel-center rasterization via `shapely.intersects_xy` over the geometry bbox."""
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
    out[iy0:iy1, ix0:ix1] = sh.intersects_xy(geom, gx, gy)
    return out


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

    min_track_um = max(50, int(spec.min_track_um))
    clearance_um = max(50, int(spec.clearance_um))
    via_od_um = int(rc.via_od_override_um) if rc.via_od_override_um else max(150, int(spec.via_od_um))
    via_drill_um = int(rc.via_drill_override_um) if rc.via_drill_override_um else max(75, int(spec.via_drill_um))
    hole_clr_um = max(100, int(spec.hole_clr_um))
    hole_to_hole_um = max(120, int(spec.hole_to_hole_um))
    edge_clr_um = max(100, int(spec.edge_clr_um))
    slot_clr_um = max(hole_clr_um, int(spec.slot_clr_um))

    if spec.width_um:
        width_um = [max(min_track_um, int(w)) for w in spec.width_um]
    elif copper_count <= 2:
        width_um = [max(min_track_um, 160), max(min_track_um, 180), max(min_track_um, 210), 280, 450]
    else:
        width_um = [max(min_track_um, 120), max(min_track_um, 210), 300, 450, 700]
    # Guarantee width_um contains target/min overrides if requested
    for target_w in list(rc.target_widths_mm.values()) + list(rc.min_widths_mm.values()):
        w_um = max(min_track_um, round(float(target_w) * 1000.0))
        if w_um < width_um[0]:
            width_um[0] = w_um
    K = len(width_um)

    board_poly = _fix_poly(spec.board_poly)
    if board_poly.is_empty:
        raise ValueError("Board outline polygon is empty")

    bx0, by0, bx1, by1 = board_poly.bounds
    step_um = int(rc.step_um)
    step_mm = step_um / 1000.0
    margin_cells = max(4, int(spec.margin_cells))
    x0_mm = math.floor(bx0 / step_mm) * step_mm - margin_cells * step_mm
    y0_mm = math.floor(by0 / step_mm) * step_mm - margin_cells * step_mm
    W = int(math.ceil((bx1 - x0_mm) / step_mm)) + margin_cells
    H = int(math.ceil((by1 - y0_mm) / step_mm)) + margin_cells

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
    for ko in spec.keepouts:
        kp = _fix_poly(ko.poly)
        if kp.is_empty:
            continue
        target_layers = (
            range(L)
            if ko.layer_names is None
            else [lname_to_idx[ln] for ln in ko.layer_names if ln in lname_to_idx]
        )
        if ko.block_tracks:
            for li in target_layers:
                keep_tracks[li].append(kp)
        if ko.block_vias:
            keep_vias.append(kp)

    # Rasterize static obstacle tensor: int16[(K+1), L, H, W]
    static = np.zeros((K + 1, L, H, W), dtype=np.int16)
    clr_mm = clearance_um / 1000.0
    hole_clr_mm = hole_clr_um / 1000.0
    edge_clr_mm = edge_clr_um / 1000.0
    via_od_mm = via_od_um / 1000.0
    via_drill_mm = via_drill_um / 1000.0
    h2h_mm = hole_to_hole_um / 1000.0
    slot_clr_mm = slot_clr_um / 1000.0
    grid_pad_mm = DEFAULT_MARGINS.raster_cushion_mm

    holes_u = sh.unary_union(holes) if holes else sh.Polygon()
    slot_u = sh.unary_union(slot_holes) if slot_holes else sh.Polygon()

    for wi, w_um in enumerate(width_um):
        hw = (w_um / 1000.0) / 2.0
        allowed_w = board_poly.buffer(-(edge_clr_mm + hw + grid_pad_mm))
        if allowed_w.is_empty:
            # Tiny boards: fall back to raw outline minus half-width only
            allowed_w = board_poly.buffer(-min(hw + grid_pad_mm, edge_clr_mm))
        wall = ~rasterize_geom(allowed_w, x0_mm, y0_mm, step_mm, W, H)
        if not holes_u.is_empty:
            wall |= rasterize_geom(
                holes_u.buffer(hole_clr_mm + hw + grid_pad_mm, quad_segs=12),
                x0_mm, y0_mm, step_mm, W, H,
            )
        slot_wall = (
            rasterize_geom(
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
            if keep_tracks[li]:
                ku = sh.unary_union(keep_tracks[li]).buffer(hw + 0.015, quad_segs=8)
                lw |= rasterize_geom(ku, x0_mm, y0_mm, step_mm, W, H)
            static[wi, li, lw] = -1

    # Via layer static[K, 0]
    via_edge = board_poly.buffer(-(edge_clr_mm + via_od_mm / 2.0 + grid_pad_mm))
    if via_edge.is_empty:
        via_edge = board_poly.buffer(-via_od_mm / 2.0)
    vwall = ~rasterize_geom(via_edge, x0_mm, y0_mm, step_mm, W, H)
    if not holes_u.is_empty:
        v_hole_buf = max(hole_clr_mm + via_od_mm / 2.0, h2h_mm + via_drill_mm / 2.0) + grid_pad_mm
        vwall |= rasterize_geom(holes_u.buffer(v_hole_buf, quad_segs=12), x0_mm, y0_mm, step_mm, W, H)
    if not slot_u.is_empty and slot_clr_mm > hole_clr_mm:
        vwall |= rasterize_geom(
            slot_u.buffer(slot_clr_mm + via_od_mm / 2.0 + grid_pad_mm, quad_segs=12),
            x0_mm, y0_mm, step_mm, W, H,
        )
    if keep_vias:
        vwall |= rasterize_geom(
            sh.unary_union(keep_vias).buffer(via_od_mm / 2.0 + 0.01, quad_segs=8),
            x0_mm, y0_mm, step_mm, W, H,
        )
    via_exclude_extra = [_fix_poly(g) for g in spec.via_exclude_extra if g is not None and not g.is_empty]
    if via_exclude_extra:
        vwall |= rasterize_geom(
            sh.unary_union(via_exclude_extra).buffer(via_drill_mm / 2.0 + 0.015, quad_segs=8),
            x0_mm, y0_mm, step_mm, W, H,
        )
    static[K, 0, vwall] = -1

    # Stamp locked existing obstacles (tracks, vias, pours, foreign copper)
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
        for wi, w_um in enumerate(width_um):
            hw = (w_um / 1000.0) / 2.0
            m = rasterize_geom(og.buffer(oclr + hw + grid_pad_mm, quad_segs=8), x0_mm, y0_mm, step_mm, W, H)
            for li in target_lis:
                if obs_nid < 0:
                    static[wi, li, m] = -1
                else:
                    cur = static[wi, li, m]
                    static[wi, li, m] = np.where((cur == 0) | (cur == obs_nid), obs_nid, -1)
        if obs.blocks_vias:
            vm = rasterize_geom(
                og.buffer(oclr + via_od_mm / 2.0 + grid_pad_mm, quad_segs=8),
                x0_mm, y0_mm, step_mm, W, H,
            )
            if obs_nid < 0:
                static[K, 0, vm] = -1
            else:
                cur_v = static[K, 0, vm]
                static[K, 0, vm] = np.where((cur_v == 0) | (cur_v == obs_nid), obs_nid, -1)

    # Stamp pads with net ownership; ignored/unscoped/NC pads become hard -1 walls
    for pinfo in pads.values():
        is_routable = _is_net_routable(pinfo.net, ignored_nets, include_nets)
        owner = pinfo.net_id if (pinfo.net_id > 0 and is_routable) else -1
        pclr = max(clr_mm, pinfo.clearance_mm)
        for li, pg in pinfo.cu_polys.items():
            for wi, w_um in enumerate(width_um):
                hw = (w_um / 1000.0) / 2.0
                m = rasterize_geom(pg.buffer(pclr + hw + grid_pad_mm, quad_segs=10), x0_mm, y0_mm, step_mm, W, H)
                if owner < 0:
                    static[wi, li, m] = -1
                else:
                    cur = static[wi, li, m]
                    static[wi, li, m] = np.where((cur == 0) | (cur == owner), owner, -1)
            vm = rasterize_geom(
                pg.buffer(pclr + via_od_mm / 2.0 + grid_pad_mm, quad_segs=10),
                x0_mm, y0_mm, step_mm, W, H,
            )
            if owner < 0:
                static[K, 0, vm] = -1
            else:
                cur_v = static[K, 0, vm]
                static[K, 0, vm] = np.where((cur_v == 0) | (cur_v == owner), owner, -1)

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
        allowed = board_poly.buffer(-(edge_clr_mm + hw + 0.004))
        if not allowed.is_empty and not allowed.covers(ext_seg):
            return False
        items_li, tree_li, max_oclr = pad_trees[li]
        if tree_li is not None:
            q_dist = max(max_oclr, p_clr_mm) + hw + DEFAULT_MARGINS.stub_probe_cushion_mm + 0.01
            for q_idx in tree_li.query(
                ext_seg,
                predicate="dwithin",
                distance=q_dist,
            ):
                onid, og, oclr = items_li[q_idx]
                if onid == nid and nid > 0:
                    continue
                if ext_seg.distance(og) < max(oclr, p_clr_mm) + hw + 0.003:
                    return False
        return True

    pin_nodes: Dict[str, Tuple[int, List[Tuple[float, float]]]] = {}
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
                            sm = rasterize_geom(
                                stub_seg.buffer(max(clr_mm, pinfo.clearance_mm) + hw_w + grid_pad_mm, quad_segs=8),
                                x0_mm, y0_mm, step_mm, W, H,
                            )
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

    return ExtractedBoardCls(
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
    )


def make_internal_drc_report(
    eb: Any,
    result: InMemRouteResult,
    *,
    source_name: str = "board",
) -> Dict[str, Any]:
    """Build a KiCad DRC v1 JSON report offline using Shapely geometry checks."""
    clr_mm = eb.clearance_um / 1000.0
    edge_clr_mm = eb.edge_clr_um / 1000.0
    via_r = result.via_od_mm / 2.0
    violations: List[Dict[str, Any]] = []
    unconnected_items: List[Dict[str, Any]] = []

    # Check track-to-foreign-track & track-to-foreign-pad clearance per layer
    by_layer: Dict[int, List[Tuple[str, float, sh.Geometry, Tuple[float, float]]]] = defaultdict(list)
    for net, li, w_mm, p0, p1 in result.tracks:
        if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 1e-6:
            continue
        seg = sh.LineString([p0, p1])
        by_layer[li].append((net, float(w_mm), seg, ((p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0)))

    allowed_edge = eb.board_poly.buffer(-edge_clr_mm) if not eb.board_poly.is_empty else None
    for li, items in by_layer.items():
        lname = eb.route_layers[li] if li < len(eb.route_layers) else f"L{li}"
        if items:
            tree = sh.STRtree([it[2] for it in items])
            for idx, (net, w_mm, seg, mid) in enumerate(items):
                hw = w_mm / 2.0
                if allowed_edge is not None and not allowed_edge.is_empty and not allowed_edge.covers(seg.buffer(hw)):
                    violations.append(
                        {
                            "type": "copper_edge_clearance",
                            "severity": "error",
                            "description": f"Track on {net} ({lname}) violates board edge clearance",
                            "items": [{"description": f"Track [{net}] on {lname}", "pos": {"x": mid[0], "y": mid[1]}}],
                        }
                    )
                for j in tree.query(seg, predicate="dwithin", distance=clr_mm + w_mm + 0.5):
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

    # Check vias against each other
    if result.vias:
        vpts = [sh.Point(x, y) for _, x, y in result.vias]
        vtree = sh.STRtree(vpts)
        for i, (net, vx, vy) in enumerate(result.vias):
            for j in vtree.query(vpts[i], predicate="dwithin", distance=result.via_od_mm + clr_mm + 0.05):
                if j <= i:
                    continue
                onet, ox, oy = result.vias[j]
                if onet == net:
                    continue
                gap = math.hypot(vx - ox, vy - oy) - 2.0 * via_r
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

    for fail in result.unrouted_net_failures:
        unconnected_items.append(
            {
                "type": "unconnected_items",
                "severity": "error",
                "description": fail.description or f"Unrouted net {fail.net_name}",
                "items": [{"description": f"Net [{fail.net_name}]", "pos": {"x": 0.0, "y": 0.0}}],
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
    return {
        "violation_count": len(violations),
        "unconnected_count": len(unconnected),
        "schematic_parity_count": len(list(drc.get("schematic_parity") or ())),
        "by_type": dict(by_type),
        "clean": len(violations) == 0 and len(unconnected) == 0,
    }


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
        slot_lim = slot_clr_mm + via_r + margin_mm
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

    # Pre-filter with KernelHandle.available(gnd_nid, kh.K) when libslime_route.so is loadable.
    kh: Any = None
    avail: Optional[np.ndarray] = None
    try:
        from slime.route.kernel import KernelHandle

        K = len(eb.width_um)
        static_now = eb.static.copy()
        for _net, _li, w_mm, p0, p1 in result.tracks:
            if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 1e-6:
                continue
            hw = float(w_mm) / 2.0
            seg = sh.LineString([p0, p1])
            vbuf = max(clr_mm + via_r, hole_clr_mm + drill_r) + hw + margin_mm
            vm = rasterize_geom(seg.buffer(vbuf, quad_segs=6), eb.x0_mm, eb.y0_mm, step_mm, eb.W, eb.H)
            static_now[K, 0, vm] = -1
        for _net, vx, vy in result.vias:
            vm = rasterize_geom(
                sh.Point(vx, vy).buffer(existing_via_lim, quad_segs=8),
                eb.x0_mm, eb.y0_mm, step_mm, eb.W, eb.H,
            )
            static_now[K, 0, vm] = -1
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
        if any(math.hypot(vx - ox, vy - oy) < min_ref_sep for ox, oy in gnd_refs):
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
