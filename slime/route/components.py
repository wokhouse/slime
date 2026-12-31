"""Canonical copper connected-component Union-Find, exact net-tagged via probing, and C A* bridging."""
from __future__ import annotations

from collections import defaultdict, deque
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import shapely as sh
from shapely.ops import nearest_points

from slime._kicad import pcbnew, shape_poly_set_to_shapely
from slime.config import DEFAULT_MARGINS, NM
from slime.route.config import RouteConfig
from slime.route.extract import ExtractedBoard, effective_via_clearance_um, effective_via_to_via_mm
from slime.route.kernel import KernelHandle
from slime.route.widen import TrackSeg, ViaPt


def node_to_layer_xy(eb: ExtractedBoard, node: int) -> Tuple[int, float, float]:
    """Convert a flat routing grid node index into `(layer_idx, x_mm, y_mm)`."""
    N = eb.W * eb.H
    lay = node // N
    u = node % N
    x = eb.x0_mm + (u % eb.W) * (eb.step_um / 1000.0)
    y = eb.y0_mm + (u // eb.W) * (eb.step_um / 1000.0)
    return lay, round(x, 6), round(y, 6)


def default_layer_costs(L: int, cfg: Optional[RouteConfig] = None) -> List[float]:
    """Return per-layer routing cost penalties, validating `cfg.layer_costs` if set."""
    if cfg is not None and cfg.layer_costs is not None:
        if len(cfg.layer_costs) != L:
            raise ValueError(f"layer_costs length ({len(cfg.layer_costs)}) != routing layers ({L})")
        return list(cfg.layer_costs)
    if L == 2:
        return [0.0, 0.25]
    if L == 4:
        return [0.0, 0.08, 0.50, 0.05]
    return [0.05 * i for i in range(L)]


def _stamp_geom_bbox(
    plane_2d: np.ndarray,
    geom: sh.Geometry,
    nid: int,
    x0_mm: float,
    y0_mm: float,
    step_mm: float,
    W: int,
    H: int,
    *,
    hard_block: bool = False,
) -> None:
    """In-place bbox-sliced raster stamp (avoids full-board bool masks & copies)."""
    if geom is None or geom.is_empty:
        return
    bx0, by0, bx1, by1 = geom.bounds
    ix0 = max(0, int(math.floor((bx0 - x0_mm) / step_mm)))
    iy0 = max(0, int(math.floor((by0 - y0_mm) / step_mm)))
    ix1 = min(W, int(math.ceil((bx1 - x0_mm) / step_mm)) + 1)
    iy1 = min(H, int(math.ceil((by1 - y0_mm) / step_mm)) + 1)
    if ix0 >= ix1 or iy0 >= iy1:
        return
    xs = x0_mm + np.arange(ix0, ix1, dtype=np.float64) * step_mm
    ys = y0_mm + np.arange(iy0, iy1, dtype=np.float64) * step_mm
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    hit = sh.intersects_xy(geom, gx, gy)
    if not hit.any():
        return
    sub = plane_2d[iy0:iy1, ix0:ix1]
    if hard_block or nid <= 0:
        sub[hit] = -1
    else:
        cur = sub[hit]
        sub[hit] = np.where((cur == 0) | (cur == nid), nid, -1)


def _stamp_capsule_multiradius(
    planes_and_radii: Sequence[Tuple[np.ndarray, float, bool]],
    u_pt: Tuple[float, float],
    v_pt: Tuple[float, float],
    nid: int,
    x0_mm: float,
    y0_mm: float,
    step_mm: float,
    W: int,
    H: int,
) -> None:
    """Exact vectorized NumPy capsule-to-grid stamping (zero Shapely allocations per segment)."""
    if not planes_and_radii:
        return
    ax, ay = u_pt
    bx, by = v_pt
    r_max = max(r for _, r, _ in planes_and_radii)
    ix0 = max(0, int(math.floor((min(ax, bx) - r_max - x0_mm) / step_mm)))
    iy0 = max(0, int(math.floor((min(ay, by) - r_max - y0_mm) / step_mm)))
    ix1 = min(W, int(math.ceil((max(ax, bx) + r_max - x0_mm) / step_mm)) + 1)
    iy1 = min(H, int(math.ceil((max(ay, by) + r_max - y0_mm) / step_mm)) + 1)
    if ix0 >= ix1 or iy0 >= iy1:
        return
    xs = x0_mm + np.arange(ix0, ix1, dtype=np.float64) * step_mm
    ys = y0_mm + np.arange(iy0, iy1, dtype=np.float64) * step_mm
    dx = bx - ax
    dy = by - ay
    l2 = dx * dx + dy * dy
    rx = xs[None, :] - ax
    ry = ys[:, None] - ay
    if l2 > 1e-18:
        t = np.clip((rx * dx + ry * dy) / l2, 0.0, 1.0)
        px = rx - t * dx
        py = ry - t * dy
        d2 = px * px + py * py
    else:
        d2 = rx * rx + ry * ry
    for plane_2d, r_mm, hard_block in planes_and_radii:
        hit = d2 <= (r_mm * r_mm)
        if not hit.any():
            continue
        sub = plane_2d[iy0:iy1, ix0:ix1]
        if hard_block or nid <= 0:
            sub[hit] = -1
        else:
            cur = sub[hit]
            sub[hit] = np.where((cur == 0) | (cur == nid), nid, -1)


def _stamp_disk_multiradius(
    planes_and_radii: Sequence[Tuple[np.ndarray, float, bool]],
    vx: float,
    vy: float,
    nid: int,
    x0_mm: float,
    y0_mm: float,
    step_mm: float,
    W: int,
    H: int,
) -> None:
    """Exact vectorized NumPy disk-to-grid stamping (zero Shapely allocations per via)."""
    if not planes_and_radii:
        return
    r_max = max(r for _, r, _ in planes_and_radii)
    ix0 = max(0, int(math.floor((vx - r_max - x0_mm) / step_mm)))
    iy0 = max(0, int(math.floor((vy - r_max - y0_mm) / step_mm)))
    ix1 = min(W, int(math.ceil((vx + r_max - x0_mm) / step_mm)) + 1)
    iy1 = min(H, int(math.ceil((vy + r_max - y0_mm) / step_mm)) + 1)
    if ix0 >= ix1 or iy0 >= iy1:
        return
    xs = x0_mm + np.arange(ix0, ix1, dtype=np.float64) * step_mm
    ys = y0_mm + np.arange(iy0, iy1, dtype=np.float64) * step_mm
    rx = xs[None, :] - vx
    ry = ys[:, None] - vy
    d2 = rx * rx + ry * ry
    for plane_2d, r_mm, hard_block in planes_and_radii:
        hit = d2 <= (r_mm * r_mm)
        if not hit.any():
            continue
        sub = plane_2d[iy0:iy1, ix0:ix1]
        if hard_block or nid <= 0:
            sub[hit] = -1
        else:
            cur = sub[hit]
            sub[hit] = np.where((cur == 0) | (cur == nid), nid, -1)


def _stamp_geom_targets(
    planes_and_radii: Sequence[Tuple[np.ndarray, float, bool]],
    geom: sh.Geometry,
    nid: int,
    x0_mm: float,
    y0_mm: float,
    step_mm: float,
    W: int,
    H: int,
) -> None:
    """Compute exact Euclidean distance to `geom` once over max bbox and stamp target planes."""
    if not planes_and_radii or geom is None or geom.is_empty:
        return
    r_max = max(r for _, r, _ in planes_and_radii)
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
    for plane_2d, r_mm, hard_block in planes_and_radii:
        hit = d <= r_mm
        if not hit.any():
            continue
        sub = plane_2d[iy0:iy1, ix0:ix1]
        if hard_block or nid <= 0:
            sub[hit] = -1
        else:
            cur = sub[hit]
            sub[hit] = np.where((cur == 0) | (cur == nid), nid, -1)


def stamp_copper_into_static(
    eb: ExtractedBoard,
    static_arr: np.ndarray,
    tracks: Sequence[TrackSeg],
    vias: Sequence[ViaPt],
    *,
    cushion_mm: float = 0.004,
    max_width_idx: Optional[int] = None,
    widths_to_stamp: Optional[Sequence[int]] = None,
    extra_cu_geoms: Sequence[Tuple[str, int, sh.Geometry]] = (),
    extra_via_specs: Sequence[Tuple[str, float, float, float, float, Optional[Set[int]]]] = (),
) -> None:
    """Stamp tracks (at exact widths), arcs, and vias into `static_arr` as net-owned obstacles.

    Pass `max_width_idx` (e.g. `0` for Stage 1/2/repair) or `widths_to_stamp=()` (via-only
    GND stitching) to skip stamping unused track width classes.
    """
    L = len(eb.route_layers)
    K = len(eb.width_um)
    if widths_to_stamp is not None:
        w_indices = [wi for wi in widths_to_stamp if 0 <= wi < K]
    elif max_width_idx is not None:
        w_indices = list(range(min(K, max(0, int(max_width_idx) + 1))))
    else:
        w_indices = list(range(K))

    step_mm = eb.step_um / 1000.0
    clr_mm = eb.clearance_um / 1000.0
    via_od_mm = eb.via_od_um / 1000.0
    via_drill_mm = eb.via_drill_um / 1000.0
    h2h_mm = eb.hole_to_hole_um / 1000.0
    hole_clr_mm = max(eb.hole_clr_um, eb.clearance_um) / 1000.0
    via_to_cu = max(via_od_mm / 2.0 + clr_mm, via_drill_mm / 2.0 + hole_clr_mm)
    half_widths = [eb.width_um[wi] / 2000.0 for wi in w_indices]
    via_plane = static_arr[K, 0]

    for full_nn, rli, w_mm, u_pt, v_pt in tracks:
        if rli < 0 or rli >= L or math.hypot(u_pt[0] - v_pt[0], u_pt[1] - v_pt[1]) < 1e-6:
            continue
        nid = eb.net_ids.get(full_nn, -1)
        hw = w_mm / 2.0
        targets: List[Tuple[np.ndarray, float, bool]] = [
            (static_arr[wi, rli], hw + clr_mm + w_hw + cushion_mm, False)
            for wi, w_hw in zip(w_indices, half_widths)
        ]
        targets.append((via_plane, hw + via_to_cu + cushion_mm, False))
        _stamp_capsule_multiradius(
            targets, u_pt, v_pt, nid, eb.x0_mm, eb.y0_mm, step_mm, eb.W, eb.H,
        )

    for full_nn, rli, geom in extra_cu_geoms:
        if rli < 0 or rli >= L or geom is None or geom.is_empty:
            continue
        nid = eb.net_ids.get(full_nn, -1)
        g_targets: List[Tuple[np.ndarray, float, bool]] = [
            (static_arr[wi, rli], clr_mm + w_hw + cushion_mm, False)
            for wi, w_hw in zip(w_indices, half_widths)
        ]
        g_targets.append((via_plane, via_to_cu + cushion_mm, False))
        _stamp_geom_targets(
            g_targets, geom, nid, eb.x0_mm, eb.y0_mm, step_mm, eb.W, eb.H,
        )

    vrad = effective_via_to_via_mm(eb) + cushion_mm
    via_track_targets: List[Tuple[int, float]] = [
        (wi, via_to_cu + w_hw + cushion_mm) for wi, w_hw in zip(w_indices, half_widths)
    ]
    for full_nn, vx, vy in vias:
        nid = eb.net_ids.get(full_nn, -1)
        v_targets: List[Tuple[np.ndarray, float, bool]] = []
        for wi, r_tw in via_track_targets:
            for rli in range(L):
                v_targets.append((static_arr[wi, rli], r_tw, False))
        v_targets.append((via_plane, vrad, True))
        _stamp_disk_multiradius(
            v_targets, vx, vy, nid, eb.x0_mm, eb.y0_mm, step_mm, eb.W, eb.H,
        )

    for full_nn, vx, vy, v_od_i, v_drill_i, v_lays in extra_via_specs:
        nid = eb.net_ids.get(full_nn, -1)
        eff_od = max(via_od_mm, v_od_i)
        eff_drill = max(via_drill_mm, v_drill_i)
        v_to_cu_i = max(eff_od / 2.0 + clr_mm, eff_drill / 2.0 + hole_clr_mm)
        vrad_i = max(
            (eff_od + via_od_mm) / 2.0 + clr_mm,
            (eff_drill + via_drill_mm) / 2.0 + h2h_mm,
            0.5 * (eff_od + via_drill_mm) + hole_clr_mm,
            0.5 * (via_od_mm + eff_drill) + hole_clr_mm,
        ) + cushion_mm
        lays_i = range(L) if v_lays is None else [li for li in v_lays if 0 <= li < L]
        v_targets = []
        for wi, w_hw in zip(w_indices, half_widths):
            r_tw = v_to_cu_i + w_hw + cushion_mm
            for rli in lays_i:
                v_targets.append((static_arr[wi, rli], r_tw, False))
        v_targets.append((via_plane, vrad_i, True))
        _stamp_disk_multiradius(
            v_targets, vx, vy, nid, eb.x0_mm, eb.y0_mm, step_mm, eb.W, eb.H,
        )


def rebuild_kh_with_copper(
    eb: ExtractedBoard,
    tracks: Sequence[TrackSeg],
    vias: Sequence[ViaPt],
    *,
    cushion_mm: Optional[float] = None,
    max_width_idx: Optional[int] = None,
    widths_to_stamp: Optional[Sequence[int]] = None,
    extra_cu_geoms: Sequence[Tuple[str, int, sh.Geometry]] = (),
    extra_via_specs: Sequence[Tuple[str, float, float, float, float, Optional[Set[int]]]] = (),
) -> KernelHandle:
    """Create a fresh KernelHandle reflecting actual widened tracks, arcs, and vias in static occupancy."""
    L = len(eb.route_layers)
    static_now = eb.static.copy()
    pad_q = DEFAULT_MARGINS.repair_cushion_mm if cushion_mm is None else cushion_mm
    stamp_copper_into_static(
        eb,
        static_now,
        tracks,
        vias,
        cushion_mm=pad_q,
        max_width_idx=max_width_idx,
        widths_to_stamp=widths_to_stamp,
        extra_cu_geoms=extra_cu_geoms,
        extra_via_specs=extra_via_specs,
    )
    return KernelHandle(
        eb.W, eb.H, L, eb.step_um, eb.clearance_um, eb.width_um,
        eb.via_od_um, effective_via_clearance_um(eb), static_now,
        via_drill_um=eb.via_drill_um, hole_to_hole_um=eb.hole_to_hole_um,
    )


class ExactViaChecker:
    """Net-tagged exact Shapely via-clearance checker (rebuilt once per round, zero cross-net poisoning).

    Each obstacle entry is `(owner_net_or_None_for_hard, is_via, geom, req_dist_mm)`.
    Same-net non-via copper (tracks/pads) is ignored for a candidate via; same-net vias
    still enforce hole-to-hole spacing. Newly added bridge copper is checked incrementally
    via `recent_vobs` without rebuilding the STRtree per via.
    """

    def __init__(self, board: Any, eb: ExtractedBoard) -> None:
        k = pcbnew()
        lid_to_ridx = {klid: idx for idx, klid in enumerate(eb.route_layer_ids)}
        raw_tracks: List[TrackSeg] = []
        raw_vias: List[ViaPt] = []
        extra_cu_geoms: List[Tuple[str, int, sh.Geometry]] = []
        extra_via_specs: List[Tuple[str, float, float, float, float, Optional[Set[int]]]] = []
        arc_t = getattr(k, "PCB_ARC_T", None)
        through_t = getattr(k, "VIATYPE_THROUGH", None)
        for tr_x in board.GetTracks():
            xnn = tr_x.GetNetname()
            if tr_x.Type() == k.PCB_TRACE_T:
                tx = k.Cast_to_PCB_TRACK(tr_x)
                rli_x = lid_to_ridx.get(tx.GetLayer())
                if rli_x is None:
                    continue
                raw_tracks.append((
                    xnn,
                    rli_x,
                    tx.GetWidth() / NM,
                    (tx.GetStart().x / NM, tx.GetStart().y / NM),
                    (tx.GetEnd().x / NM, tx.GetEnd().y / NM),
                ))
            elif arc_t is not None and tr_x.Type() == arc_t:
                ax = k.Cast_to_PCB_ARC(tr_x) if hasattr(k, "Cast_to_PCB_ARC") else tr_x
                klid_a = ax.GetLayer()
                rli_a = lid_to_ridx.get(klid_a)
                if rli_a is None:
                    continue
                ps = k.SHAPE_POLY_SET()
                ax.TransformShapeToPolygon(ps, klid_a, 0, 10_000, k.ERROR_OUTSIDE)
                ag = shape_poly_set_to_shapely(ps, unit="mm", fix_invalid=True, allow_empty=True)
                if not ag.is_empty:
                    extra_cu_geoms.append((xnn, rli_a, ag))
            elif tr_x.Type() == k.PCB_VIA_T:
                vx_obj = k.Cast_to_PCB_VIA(tr_x)
                vx_ = vx_obj.GetPosition()
                od_nm = vx_obj.GetWidth(vx_obj.TopLayer()) if hasattr(vx_obj, "TopLayer") else vx_obj.GetWidth(k.F_Cu)
                drill_nm = vx_obj.GetDrill() if hasattr(vx_obj, "GetDrill") else eb.via_drill_um * 1000
                v_lays: Optional[Set[int]] = None
                if through_t is not None and hasattr(vx_obj, "GetViaType") and vx_obj.GetViaType() != through_t:
                    v_lays = {rli for rli, klid in enumerate(eb.route_layer_ids) if vx_obj.IsOnLayer(klid)}
                if od_nm > eb.via_od_um * 1000 or drill_nm > eb.via_drill_um * 1000 or v_lays is not None:
                    extra_via_specs.append((xnn, vx_.x / NM, vx_.y / NM, od_nm / NM, drill_nm / NM, v_lays))
                else:
                    raw_vias.append((xnn, vx_.x / NM, vx_.y / NM))
        self._init_from_copper(
            eb,
            raw_tracks,
            raw_vias,
            extra_cu_geoms=extra_cu_geoms,
            extra_via_specs=extra_via_specs,
        )

    @classmethod
    def from_copper(
        cls,
        eb: ExtractedBoard,
        tracks: Sequence[TrackSeg],
        vias: Sequence[ViaPt],
        *,
        extra_cu_geoms: Sequence[Tuple[str, int, sh.Geometry]] = (),
        extra_via_specs: Sequence[Tuple[str, float, float, float, float, Optional[Set[int]]]] = (),
    ) -> "ExactViaChecker":
        """Build an `ExactViaChecker` directly from live in-memory track/via lists (zero KiCad call)."""
        inst = cls.__new__(cls)
        inst._init_from_copper(
            eb,
            tracks,
            vias,
            extra_cu_geoms=extra_cu_geoms,
            extra_via_specs=extra_via_specs,
        )
        return inst

    def _init_from_copper(
        self,
        eb: ExtractedBoard,
        tracks: Sequence[TrackSeg],
        vias: Sequence[ViaPt],
        *,
        extra_cu_geoms: Sequence[Tuple[str, int, sh.Geometry]] = (),
        extra_via_specs: Sequence[Tuple[str, float, float, float, float, Optional[Set[int]]]] = (),
    ) -> None:
        self.clr_mm = eb.clearance_um / 1000.0
        self.hole_clr_mm = max(eb.hole_clr_um, eb.clearance_um) / 1000.0
        self.via_od_mm = eb.via_od_um / 1000.0
        self.via_drill_mm = eb.via_drill_um / 1000.0
        self.h2h_mm = eb.hole_to_hole_um / 1000.0
        self._via_to_cu_mm = max(
            self.via_od_mm / 2.0 + self.clr_mm,
            self.via_drill_mm / 2.0 + self.hole_clr_mm,
        )
        self._eb = eb

        # Each entry: (owner_net, is_via, geom, via_lim_mm, layer_ridx_or_None, seg_base_lim_mm)
        vobs: List[Tuple[Optional[str], bool, sh.Geometry, float, Optional[int], float]] = []
        for xnn, rli_x, w_x, u_x, v_x in tracks:
            if math.hypot(u_x[0] - v_x[0], u_x[1] - v_x[1]) < 1e-7:
                continue
            g_x = sh.LineString([u_x, v_x])
            hw_x = 0.5 * w_x
            lim_x = hw_x + self._via_to_cu_mm + 0.008
            seg_lim_x = hw_x + self.clr_mm + 0.010
            vobs.append((xnn or None, False, g_x, lim_x, rli_x, seg_lim_x))
        for xnn, rli_g, g_x in extra_cu_geoms:
            if g_x is None or g_x.is_empty:
                continue
            vobs.append((xnn or None, False, g_x, self._via_to_cu_mm + 0.008, rli_g, self.clr_mm + 0.010))
        lim_v = max(self.via_od_mm + self.clr_mm, self.via_drill_mm + self.h2h_mm) + 0.008
        seg_lim_v = self._via_to_cu_mm + 0.010
        for xnn, vx_, vy_ in vias:
            vobs.append((xnn or None, True, sh.Point(vx_, vy_), lim_v, None, seg_lim_v))
        for xnn, vx_, vy_, v_od_i, v_drill_i, v_lays in extra_via_specs:
            eff_od = max(self.via_od_mm, v_od_i)
            eff_drill = max(self.via_drill_mm, v_drill_i)
            lim_vi = max((eff_od + self.via_od_mm) / 2.0 + self.clr_mm, (eff_drill + self.via_drill_mm) / 2.0 + self.h2h_mm) + 0.008
            seg_lim_vi = max(eff_od / 2.0 + self.clr_mm, eff_drill / 2.0 + self.hole_clr_mm) + 0.010
            pt_v = sh.Point(vx_, vy_)
            if v_lays is None:
                vobs.append((xnn or None, True, pt_v, lim_vi, None, seg_lim_vi))
            else:
                vobs.append((xnn or None, True, pt_v, lim_vi, None, -1.0))
                for rli_v in v_lays:
                    vobs.append((xnn or None, True, pt_v, -1.0, rli_v, seg_lim_vi))
        for p_x in eb.pads.values():
            for rli_p, pg_x in p_x.cu_polys.items():
                if not pg_x.is_empty:
                    p_clr = max(self.clr_mm, p_x.clearance_mm)
                    lim_p = max(
                        p_clr + self.via_od_mm / 2.0,
                        self.hole_clr_mm + self.via_drill_mm / 2.0,
                    ) + 0.008
                    seg_lim_p = p_clr + 0.010
                    vobs.append((p_x.net or None, False, pg_x, lim_p, rli_p, seg_lim_p))
        for hg_x in eb.holes:
            if not hg_x.is_empty:
                lim_h = max(eb.hole_clr_um / 1000.0 + self.via_od_mm / 2.0, self.h2h_mm + self.via_drill_mm / 2.0) + 0.010
                seg_lim_h = self.hole_clr_mm + 0.010
                vobs.append((None, False, hg_x, lim_h, None, seg_lim_h))
        if eb.slot_holes and eb.slot_clr_mm > self.hole_clr_mm:
            lim_sh = eb.slot_clr_mm + self.via_od_mm / 2.0 + 0.010
            seg_lim_sh = eb.slot_clr_mm + 0.010
            for sg_x in eb.slot_holes:
                if not sg_x.is_empty:
                    vobs.append((None, False, sg_x, lim_sh, None, -1.0))
                    for rli_s, ln_s in enumerate(eb.route_layers):
                        if ln_s.startswith("In"):
                            vobs.append((None, False, sg_x, -1.0, rli_s, seg_lim_sh))
        for kv_x in eb.keep_vias:
            if not kv_x.is_empty:
                vobs.append((None, False, kv_x, self.via_od_mm / 2.0 + 0.010, None, -1.0))
        for pe_x in eb.via_exclude_extra:
            if not pe_x.is_empty:
                vobs.append((None, False, pe_x, self.via_drill_mm / 2.0 + 0.025, None, -1.0))

        self._vobs = vobs
        self._vtree = sh.STRtree([x[2] for x in vobs]) if vobs else None
        self._max_vlim = max((x[3] for x in vobs), default=self.via_od_mm + self.clr_mm)
        self._max_slim = max((x[5] for x in vobs), default=self.clr_mm + 0.5)
        self._vedge = eb.board_poly.buffer(-(eb.edge_clr_um / 1000.0 + self.via_od_mm / 2.0 + 0.010))
        self._sedge = eb.board_poly.buffer(-(eb.edge_clr_um / 1000.0 + 0.010))
        self._recent_vobs: List[Tuple[Optional[str], bool, sh.Geometry, float, Optional[int], float]] = []

    def min_via_margin_array(
        self,
        owner_net: str,
        xs: np.ndarray,
        ys: np.ndarray,
        query_geom: sh.Geometry,
    ) -> np.ndarray:
        """Vectorized signed clearance margin (mm) to foreign/via obstacles for arrays `(xs, ys)`."""
        n = len(xs)
        if n == 0:
            return np.empty(0, dtype=np.float64)
        margins = np.full(n, np.inf, dtype=np.float64)
        pts = sh.points(xs, ys)
        if self._vtree is not None:
            for q in self._vtree.query(query_geom, predicate="dwithin", distance=self._max_vlim + 0.05):
                onet, is_via, og_, lim_, _rli, _slim = self._vobs[q]
                if lim_ < 0.0:
                    continue
                if (not is_via) and onet is not None and onet == owner_net:
                    continue
                d = sh.distance(pts, og_) - lim_
                np.minimum(margins, d, out=margins)
        for onet, is_via, og_, lim_, _rli, _slim in self._recent_vobs:
            if lim_ < 0.0:
                continue
            if (not is_via) and onet is not None and onet == owner_net:
                continue
            d = sh.distance(pts, og_) - lim_
            np.minimum(margins, d, out=margins)
        return margins

    def add_segment(
        self,
        net_nm: str,
        u_pt: Tuple[float, float],
        v_pt: Tuple[float, float],
        width_mm: float,
        layer_ridx: Optional[int] = None,
    ) -> None:
        seg_g = sh.LineString([u_pt, v_pt])
        lim_s = width_mm / 2.0 + self._via_to_cu_mm + 0.008
        seg_lim_s = width_mm / 2.0 + self.clr_mm + 0.010
        self._recent_vobs.append((net_nm or None, False, seg_g, lim_s, layer_ridx, seg_lim_s))

    def add_via(self, net_nm: str, vx: float, vy: float) -> None:
        lim_v = max(self.via_od_mm + self.clr_mm, self.via_drill_mm + self.h2h_mm) + 0.008
        seg_lim_v = self._via_to_cu_mm + 0.010
        self._recent_vobs.append((net_nm or None, True, sh.Point(vx, vy), lim_v, None, seg_lim_v))

    def ok(self, owner_net: str, pt_v: sh.Point, *, tol_mm: float = 0.0) -> bool:
        if not self._vedge.covers(pt_v):
            return False
        if self._vtree is not None:
            for q in self._vtree.query(pt_v, predicate="dwithin", distance=self._max_vlim + 0.02):
                onet, is_via, og_, lim_, _rli, _slim = self._vobs[q]
                if lim_ < 0.0:
                    continue
                if (not is_via) and onet is not None and onet == owner_net:
                    continue
                if pt_v.distance(og_) < lim_ - tol_mm:
                    return False
        for onet, is_via, og_, lim_, _rli, _slim in self._recent_vobs:
            if lim_ < 0.0:
                continue
            if (not is_via) and onet is not None and onet == owner_net:
                continue
            if pt_v.distance(og_) < lim_ - tol_mm:
                return False
        return True

    def segment_ok(
        self,
        owner_net: str,
        layer_ridx: int,
        u_pt: Tuple[float, float],
        v_pt: Tuple[float, float],
        width_mm: float,
        *,
        tol_mm: float = 0.0,
        exclude_nets: Optional[Set[str]] = None,
    ) -> bool:
        """Verify a candidate bridge/escape segment on `layer_ridx` clears all foreign copper, holes, and keepouts."""
        if math.hypot(u_pt[0] - v_pt[0], u_pt[1] - v_pt[1]) < 1e-6:
            return True
        hw = 0.5 * width_mm
        line = sh.LineString([u_pt, v_pt])
        if not self._sedge.buffer(-hw + tol_mm).covers(line):
            return False
        for kg in self._eb.keep_tracks.get(layer_ridx, ()):
            if line.distance(kg) < hw + 0.010 - tol_mm:
                return False
        if self._vtree is not None:
            for q in self._vtree.query(line, predicate="dwithin", distance=self._max_slim + hw + 0.02):
                onet, _is_via, og_, _vlim, rli_o, slim = self._vobs[q]
                if slim < 0.0:
                    continue
                if rli_o is not None and rli_o != layer_ridx:
                    continue
                if onet is not None and (onet == owner_net or (exclude_nets is not None and onet in exclude_nets)):
                    continue
                if line.distance(og_) < hw + slim - tol_mm:
                    return False
        for onet, _is_via, og_, _vlim, rli_o, slim in self._recent_vobs:
            if slim < 0.0:
                continue
            if rli_o is not None and rli_o != layer_ridx:
                continue
            if onet is not None and (onet == owner_net or (exclude_nets is not None and onet in exclude_nets)):
                continue
            if line.distance(og_) < hw + slim - tol_mm:
                return False
        return True


def build_copper_components(
    b_ref: Any,
    eb: ExtractedBoard,
    net_nm: str,
    vias: Optional[Sequence[ViaPt]] = None,
) -> Tuple[List[Tuple[int, sh.Geometry]], List[List[int]]]:
    """Cluster filled pours, tracks, and pads of `net_nm` across layers using Union-Find.

    When `vias` is `None`, through-via barrels are read directly from `b_ref`; otherwise from `vias`.
    PTH pad barrels always use actual `pinfo.drill_poly` when present and non-empty.
    Returns `(cu_items, comp_list)` with components sorted largest total area first.
    """
    k = pcbnew()
    via_rad_mm = eb.via_od_um / 2000.0
    cu_items: List[Tuple[int, sh.Geometry]] = []
    def _iter_polygons(geom: sh.Geometry):
        if geom.is_empty:
            return
        if isinstance(geom, sh.Polygon):
            yield geom
        elif hasattr(geom, "geoms"):
            for sub in geom.geoms:
                yield from _iter_polygons(sub)

    for z in b_ref.Zones():
        if z.GetIsRuleArea() or z.GetNetname() != net_nm:
            continue
        for klid in z.GetLayerSet().Seq():
            poly = shape_poly_set_to_shapely(
                z.GetFilledPolysList(klid),
                unit="mm",
                fix_invalid=True,
                allow_empty=True,
            )
            # Unpack MultiPolygon so each disconnected pour island is its own Union-Find node!
            for island in _iter_polygons(poly):
                if not island.is_empty and island.area > 0.0:
                    cu_items.append((klid, island))
    arc_t = getattr(k, "PCB_ARC_T", None)
    for tr_k in b_ref.GetTracks():
        if tr_k.GetNetname() != net_nm:
            continue
        if tr_k.Type() == k.PCB_TRACE_T:
            s_t = k.Cast_to_PCB_TRACK(tr_k)
            g = sh.LineString([
                (s_t.GetStart().x / NM, s_t.GetStart().y / NM),
                (s_t.GetEnd().x / NM, s_t.GetEnd().y / NM),
            ]).buffer(s_t.GetWidth() / (2.0 * NM))
            cu_items.append((s_t.GetLayer(), g))
        elif arc_t is not None and tr_k.Type() == arc_t:
            a_t = k.Cast_to_PCB_ARC(tr_k) if hasattr(k, "Cast_to_PCB_ARC") else tr_k
            klid_a = a_t.GetLayer()
            ps = k.SHAPE_POLY_SET()
            a_t.TransformShapeToPolygon(ps, klid_a, 0, 10_000, k.ERROR_OUTSIDE)
            ag = shape_poly_set_to_shapely(ps, unit="mm", fix_invalid=True, allow_empty=True)
            if not ag.is_empty:
                cu_items.append((klid_a, ag))
    for pinfo in eb.pads.values():
        if pinfo.net != net_nm:
            continue
        for rli, pg in pinfo.cu_polys.items():
            cu_items.append((eb.route_layer_ids[rli], pg))

    barrels: List[sh.Geometry] = []
    if vias is None:
        for tr_k in b_ref.GetTracks():
            if tr_k.GetNetname() == net_nm and tr_k.Type() == k.PCB_VIA_T:
                p_ = tr_k.GetPosition()
                barrels.append(sh.Point(p_.x / NM, p_.y / NM).buffer(via_rad_mm))
    else:
        for vn, vx, vy in vias:
            if vn == net_nm:
                barrels.append(sh.Point(vx, vy).buffer(via_rad_mm))
    for pinfo in eb.pads.values():
        if pinfo.net == net_nm and pinfo.is_pth:
            if pinfo.drill_poly is not None and not pinfo.drill_poly.is_empty:
                barrels.append(pinfo.drill_poly)
            elif pinfo.cu_polys:
                barrels.append(sh.unary_union(list(pinfo.cu_polys.values())))

    ncu = len(cu_items)
    if ncu < 2:
        return cu_items, [list(range(ncu))] if ncu else []

    parent_uf = list(range(ncu))

    def uf_find(a: int) -> int:
        while parent_uf[a] != a:
            parent_uf[a] = parent_uf[parent_uf[a]]
            a = parent_uf[a]
        return a

    def uf_union(a: int, b_: int) -> None:
        ra, rb = uf_find(a), uf_find(b_)
        if ra != rb:
            parent_uf[ra] = rb

    by_klid: Dict[int, List[int]] = defaultdict(list)
    for idx_c, (klid, _) in enumerate(cu_items):
        by_klid[klid].append(idx_c)
    for _klid, idxs in by_klid.items():
        geoms_l = [cu_items[i][1] for i in idxs]
        tr_l = sh.STRtree(geoms_l)
        for a_i, b_i in tr_l.query(geoms_l, predicate="intersects").T:
            if a_i < b_i:
                uf_union(idxs[a_i], idxs[b_i])
    tr_all = sh.STRtree([x[1] for x in cu_items])
    for bg in barrels:
        hits = tr_all.query(bg, predicate="intersects")
        if len(hits) >= 2:
            h0 = int(hits[0])
            for hk in hits[1:]:
                uf_union(h0, int(hk))

    comps: Dict[int, List[int]] = defaultdict(list)
    for idx_c in range(ncu):
        comps[uf_find(idx_c)].append(idx_c)
    comp_list = sorted(comps.values(), key=lambda c_ids: -sum(cu_items[i][1].area for i in c_ids))
    return cu_items, comp_list


def _sample_component_nodes(
    eb: ExtractedBoard,
    net_nm: str,
    cu_items: Sequence[Tuple[int, sh.Geometry]],
    c_ids: Sequence[int],
    avail_t: np.ndarray,
    lid_to_ridx: Dict[int, int],
    *,
    limit: int,
    stride_div: int = 24,
    prioritize_pads: bool = False,
    clip_bbox: Optional[Tuple[float, float, float, float]] = None,
) -> List[Tuple[int, List[Tuple[float, float]]]]:
    N = eb.W * eb.H
    step_mm = eb.step_um / 1000.0
    res_n: List[Tuple[int, List[Tuple[float, float]]]] = []
    # Keep component copper grouped STRICTLY by routing layer so F.Cu pads over B.Cu pours
    # are never misattributed to a B.Cu-only component!
    c_by_rli: Dict[int, List[sh.Geometry]] = defaultdict(list)
    for ci in c_ids:
        klid, g = cu_items[ci]
        if klid in lid_to_ridx and not g.is_empty:
            c_by_rli[lid_to_ridx[klid]].append(g)
    c_union_by_rli: Dict[int, sh.Geometry] = {
        rli: sh.unary_union(gs) for rli, gs in c_by_rli.items()
    }
    eff_div = max(stride_div, limit)
    for ci in c_ids:
        klid, g = cu_items[ci]
        if klid not in lid_to_ridx:
            continue
        rli = lid_to_ridx[klid]
        bx0, by0, bx1, by1 = g.bounds
        if clip_bbox is not None:
            bx0 = max(bx0, clip_bbox[0])
            by0 = max(by0, clip_bbox[1])
            bx1 = min(bx1, clip_bbox[2])
            by1 = min(by1, clip_bbox[3])
            if bx0 >= bx1 or by0 >= by1:
                continue
        ix0 = max(1, int(math.floor((bx0 - eb.x0_mm) / step_mm)))
        iy0 = max(1, int(math.floor((by0 - eb.y0_mm) / step_mm)))
        ix1 = min(eb.W - 1, int(math.ceil((bx1 - eb.x0_mm) / step_mm)) + 1)
        iy1 = min(eb.H - 1, int(math.ceil((by1 - eb.y0_mm) / step_mm)) + 1)
        if ix0 >= ix1 or iy0 >= iy1:
            continue
        sub = avail_t[rli * N : (rli + 1) * N].reshape(eb.H, eb.W)[iy0:iy1, ix0:ix1]
        ys_t, xs_t = np.nonzero(sub)
        if not len(xs_t):
            continue
        stride = max(1, len(xs_t) // eff_div)
        xs_s, ys_s = xs_t[::stride], ys_t[::stride]
        cx_t = eb.x0_mm + (ix0 + xs_s) * step_mm
        cy_t = eb.y0_mm + (iy0 + ys_s) * step_mm
        for h in np.flatnonzero(sh.contains_xy(g, cx_t, cy_t)):
            res_n.append((rli * N + int(iy0 + ys_s[h]) * eb.W + int(ix0 + xs_s[h]), []))
            if len(res_n) >= limit:
                break
        if len(res_n) >= limit:
            break
    if clip_bbox is None:
        for pk in eb.net_pads.get(net_nm, ()):
            if pk not in eb.pin_nodes:
                continue
            nd, st = eb.pin_nodes[pk]
            if not avail_t[nd]:
                continue
            nd_rli = nd // N
            pad_cu = eb.pads[pk].cu_polys.get(nd_rli)
            comp_cu = c_union_by_rli.get(nd_rli)
            if pad_cu is not None and comp_cu is not None and comp_cu.intersects(pad_cu):
                if prioritize_pads:
                    res_n.insert(0, (nd, st))
                else:
                    res_n.append((nd, st))
    return res_n


def octilinear_dogleg(
    u_pt: Tuple[float, float],
    v_pt: Tuple[float, float],
    *,
    tol_deg: float = 0.05,
) -> List[List[Tuple[float, float]]]:
    """Return 1- or 2-leg exact 0/45/90-degree candidate polylines connecting `u_pt` to `v_pt`."""
    dx = v_pt[0] - u_pt[0]
    dy = v_pt[1] - u_pt[1]
    if math.hypot(dx, dy) < 1e-6:
        return []
    ang = abs(math.degrees(math.atan2(dy, dx))) % 45.0
    if min(ang, 45.0 - ang) <= tol_deg:
        return [[u_pt, v_pt]]
    d = min(abs(dx), abs(dy))
    sx = math.copysign(d, dx)
    sy = math.copysign(d, dy)
    mid_a = (round(u_pt[0] + sx, 6), round(u_pt[1] + sy, 6))
    mid_b = (round(v_pt[0] - sx, 6), round(v_pt[1] - sy, 6))
    cands: List[List[Tuple[float, float]]] = []
    for mid in (mid_a, mid_b):
        pts = [u_pt]
        if math.hypot(mid[0] - u_pt[0], mid[1] - u_pt[1]) >= 1e-6:
            pts.append(mid)
        if math.hypot(v_pt[0] - pts[-1][0], v_pt[1] - pts[-1][1]) >= 1e-6:
            pts.append(v_pt)
        if len(pts) >= 2 and pts not in cands:
            cands.append(pts)
    return cands


def _pick_clean_dogleg(
    exact_via_checker: ExactViaChecker,
    net_nm: str,
    rli: int,
    u_pt: Tuple[float, float],
    v_pt: Tuple[float, float],
    width_mm: float,
) -> Optional[List[Tuple[Tuple[float, float], Tuple[float, float]]]]:
    """Return the first clean 0/45/90 leg sequence from `u_pt` to `v_pt`, or None if blocked."""
    for pts in octilinear_dogleg(u_pt, v_pt):
        legs = list(zip(pts, pts[1:]))
        if all(exact_via_checker.segment_ok(net_nm, rli, a, b_, width_mm) for a, b_ in legs):
            return legs
    return None


def local_fine_bridge(
    eb: ExtractedBoard,
    net_nm: str,
    sub_geom: sh.Geometry,
    sub_layers: Sequence[int],
    main_by_layer: Mapping[int, sh.Geometry],
    exact_via_checker: ExactViaChecker,
    emit_seg: Callable[[int, Tuple[float, float], Tuple[float, float], float], None],
    emit_via: Callable[[float, float], None],
    *,
    sub_by_layer: Optional[Mapping[int, sh.Geometry]] = None,
    half_w: float = 8.0,
    step: float = 0.06,
    width_mm: Optional[float] = None,
    own_via_nodes: Optional[List[int]] = None,
    layer_mask: Optional[int] = None,
    allow_vias: Optional[bool] = None,
) -> bool:
    """Fast local 8x8mm 60um multi-layer 8-neighbor octilinear BFS using `exact_via_checker`'s STRtree.

    Avoids whole-board `unary_union` by bbox-slicing `sh.contains_xy` per nearby obstacle.
    Seeds from all legal cells inside `sub_geom` (per-layer when `sub_by_layer` is provided)
    plus legal pad-escape cells for pads touching `sub_geom`. Disallows diagonal corner-cutting,
    allows legal through-via hops (`bv == 0`), simplifies collinear runs, and verifies every
    emitted segment/via against `exact_via_checker` before emitting and registering incrementally.
    """
    if sub_geom.is_empty or not sub_layers or not main_by_layer:
        return False
    n_layers = len(eb.route_layers)
    all_mask = (1 << n_layers) - 1
    eff_mask = all_mask if layer_mask is None else (int(layer_mask) & all_mask)
    if eff_mask == 0:
        return False
    allowed_layers = {rli for rli in range(n_layers) if (eff_mask >> rli) & 1}
    vias_allowed = (len(allowed_layers) > 1) if allow_vias is None else (bool(allow_vias) and len(allowed_layers) > 1)
    w_mm = (eb.width_um[0] / 1000.0) if width_mm is None else width_mm
    hw = 0.5 * w_mm

    cen = sub_geom.representative_point()
    sx, sy = cen.x, cen.y
    main_union_all = sh.unary_union([
        mg for rli, mg in main_by_layer.items()
        if rli in allowed_layers and mg is not None and not mg.is_empty
    ])
    if main_union_all.is_empty:
        return False
    d_to_main = sub_geom.distance(main_union_all)
    if d_to_main > half_w:
        return False
    half_w_eff = min(half_w, max(2.8, d_to_main + 2.4))
    bx0, by0, bx1, by1 = eb.board_poly.bounds
    x_lo = max(bx0 - step, sx - half_w_eff)
    x_hi = min(bx1 + step, sx + half_w_eff)
    y_lo = max(by0 - step, sy - half_w_eff)
    y_hi = min(by1 + step, sy + half_w_eff)
    win = sh.box(x_lo, y_lo, x_hi, y_hi)

    # Quick reject: no MAIN copper inside the local window on allowed layers
    active_main = {
        rli: mg for rli, mg in main_by_layer.items()
        if 0 <= rli < n_layers and rli in allowed_layers and mg is not None and not mg.is_empty and mg.intersects(win)
    }
    if not active_main:
        return False

    W = max(2, int(round((x_hi - x_lo) / step)) + 1)
    H = max(2, int(round((y_hi - y_lo) / step)) + 1)
    xs = x_lo + np.arange(W, dtype=np.float64) * step
    ys = y_lo + np.arange(H, dtype=np.float64) * step
    gx, gy = np.meshgrid(xs, ys, indexing="xy")

    def _mark_geom(mask: np.ndarray, geom: sh.Geometry) -> None:
        if geom.is_empty:
            return
        gbx0, gby0, gbx1, gby1 = geom.bounds
        ix0 = max(0, int(math.floor((gbx0 - x_lo) / step)))
        iy0 = max(0, int(math.floor((gby0 - y_lo) / step)))
        ix1 = min(W, int(math.ceil((gbx1 - x_lo) / step)) + 1)
        iy1 = min(H, int(math.ceil((gby1 - y_lo) / step)) + 1)
        if ix0 >= ix1 or iy0 >= iy1:
            return
        mask[iy0:iy1, ix0:ix1] |= sh.contains_xy(geom, gx[iy0:iy1, ix0:ix1], gy[iy0:iy1, ix0:ix1])

    s_edge = exact_via_checker._sedge.buffer(-hw)
    in_b = sh.contains_xy(s_edge, gx, gy) if not s_edge.is_empty else np.zeros((H, W), dtype=bool)
    blks = np.repeat((~in_b)[None, :, :], n_layers, axis=0)
    in_ve = sh.contains_xy(exact_via_checker._vedge, gx, gy) if not exact_via_checker._vedge.is_empty else np.zeros((H, W), dtype=bool)
    bv = ~in_ve

    buf_pad = 0.002
    obs_entries: List[Tuple[Optional[str], bool, sh.Geometry, float, Optional[int], float]] = []
    if exact_via_checker._vtree is not None:
        q_dist = max(exact_via_checker._max_vlim, exact_via_checker._max_slim + hw) + 0.02
        for qi in exact_via_checker._vtree.query(win, predicate="dwithin", distance=q_dist):
            obs_entries.append(exact_via_checker._vobs[qi])
    for entry in exact_via_checker._recent_vobs:
        if entry[2].intersects(win.buffer(max(entry[3], max(0.0, entry[5]) + hw) + 0.02)):
            obs_entries.append(entry)

    for onet, is_via, og_, vlim, rli_o, slim in obs_entries:
        same_net = (onet is not None and onet == net_nm)
        if vlim >= 0.0 and (is_via or (not same_net)):
            _mark_geom(bv, og_.buffer(vlim + buf_pad, quad_segs=6))
        if (not same_net) and slim >= 0.0:
            tbuf = og_.buffer(hw + slim + buf_pad, quad_segs=6)
            if rli_o is None:
                for rli in range(n_layers):
                    _mark_geom(blks[rli], tbuf)
            elif 0 <= rli_o < n_layers:
                _mark_geom(blks[rli_o], tbuf)

    for rli in range(n_layers):
        if rli not in allowed_layers:
            blks[rli, :, :] = True
            continue
        for kg in eb.keep_tracks.get(rli, ()):
            if not kg.is_empty and kg.intersects(win.buffer(hw + 0.02)):
                _mark_geom(blks[rli], kg.buffer(hw + 0.010 + buf_pad, quad_segs=6))

    # Build target masks on active MAIN layers
    t_main = np.zeros((n_layers, H, W), dtype=bool)
    any_target = False
    for rli, mg in active_main.items():
        _mark_geom(t_main[rli], mg)
        t_main[rli] &= ~blks[rli]
        if t_main[rli].any():
            any_target = True
    if not any_target:
        return False

    # Seed BFS from ALL legal cells inside sub_geom (per-layer if given) + touching pad escapes
    HW = H * W
    parent = np.full(n_layers * HW, -2, dtype=np.int32)
    q: deque[int] = deque()
    seed_stubs: Dict[int, Tuple[int, List[Tuple[Tuple[float, float], Tuple[float, float]]]]] = {}

    def _add_seed(rli: int, ix: int, iy: int, stub_legs: Optional[List[Tuple[Tuple[float, float], Tuple[float, float]]]] = None) -> None:
        if not (0 <= rli < n_layers and 0 <= ix < W and 0 <= iy < H):
            return
        if blks[rli, iy, ix]:
            return
        # Never seed directly inside same-layer MAIN copper without an explicit stub bridging from sub_comp
        if t_main[rli, iy, ix] and not stub_legs:
            return
        fidx = rli * HW + iy * W + ix
        if parent[fidx] != -2:
            return
        parent[fidx] = -1
        q.append(fidx)
        if stub_legs:
            seed_stubs[fidx] = (rli, stub_legs)

    for rli in sub_layers:
        if not (0 <= rli < n_layers):
            continue
        sg_l = sub_by_layer.get(rli) if sub_by_layer is not None else sub_geom
        if sg_l is None or sg_l.is_empty:
            continue
        sm = np.zeros((H, W), dtype=bool)
        _mark_geom(sm, sg_l)
        sm &= ~blks[rli]
        ys_s, xs_s = np.nonzero(sm)
        for iy_s, ix_s in zip(ys_s.tolist(), xs_s.tolist()):
            _add_seed(rli, ix_s, iy_s)

    for pk in eb.net_pads.get(net_nm, ()):
        pinfo = eb.pads[pk]
        for rli, pg in pinfo.cu_polys.items():
            if not (0 <= rli < n_layers) or pg.is_empty:
                continue
            sg_l = sub_by_layer.get(rli) if sub_by_layer is not None else (sub_geom if rli in sub_layers else None)
            if sg_l is None or sg_l.is_empty or not sg_l.intersects(pg):
                continue
            pm = np.zeros((H, W), dtype=bool)
            _mark_geom(pm, pg)
            pm &= ~blks[rli]
            ys_p, xs_p = np.nonzero(pm)
            for iy_p, ix_p in zip(ys_p.tolist(), xs_p.tolist()):
                _add_seed(rli, ix_p, iy_p)
            px, py = pinfo.xy_mm
            ix_c = int(round((px - x_lo) / step))
            iy_c = int(round((py - y_lo) / step))
            for dy in range(-3, 4):
                for dx in range(-3, 4):
                    ix_e, iy_e = ix_c + dx, iy_c + dy
                    if not (0 <= ix_e < W and 0 <= iy_e < H) or blks[rli, iy_e, ix_e]:
                        continue
                    fidx = rli * HW + iy_e * W + ix_e
                    if parent[fidx] != -2:
                        continue
                    tx, ty = round(float(xs[ix_e]), 6), round(float(ys[iy_e]), 6)
                    legs = _pick_clean_dogleg(exact_via_checker, net_nm, rli, (px, py), (tx, ty), w_mm)
                    if legs is not None:
                        _add_seed(rli, ix_e, iy_e, stub_legs=legs)

    # Fallback: if no direct cell inside sub_geom was unblocked, allow short verified stub near rep_pt
    if not q:
        for rli in sub_layers:
            if not (0 <= rli < n_layers):
                continue
            sg_l = sub_by_layer.get(rli) if sub_by_layer is not None else sub_geom
            if sg_l is None or sg_l.is_empty:
                continue
            rp = sg_l.representative_point()
            ix_c = int(round((rp.x - x_lo) / step))
            iy_c = int(round((rp.y - y_lo) / step))
            for dy in range(-4, 5):
                for dx in range(-4, 5):
                    ix_e, iy_e = ix_c + dx, iy_c + dy
                    if not (0 <= ix_e < W and 0 <= iy_e < H) or blks[rli, iy_e, ix_e]:
                        continue
                    tx, ty = round(float(xs[ix_e]), 6), round(float(ys[iy_e]), 6)
                    p_on = nearest_points(sg_l, sh.Point(tx, ty))[0]
                    legs = _pick_clean_dogleg(exact_via_checker, net_nm, rli, (p_on.x, p_on.y), (tx, ty), w_mm)
                    if legs is not None:
                        _add_seed(rli, ix_e, iy_e, stub_legs=legs)

    if not q:
        return False

    dirs = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    hit = -1
    while q:
        cur = q.popleft()
        cl = cur // HW
        rem = cur - cl * HW
        cy = rem // W
        cx = rem - cy * W
        if t_main[cl, cy, cx]:
            # Ignore trivial 0-length overlap hit unless it came through a verified stub
            if parent[cur] != -1 or cur in seed_stubs:
                hit = cur
                break
        for dx, dy in dirs:
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < W and 0 <= ny < H):
                continue
            if blks[cl, ny, nx]:
                continue
            # Disallow diagonal corner-cutting
            if dx != 0 and dy != 0 and (blks[cl, cy, nx] or blks[cl, ny, cx]):
                continue
            nf = cl * HW + ny * W + nx
            if parent[nf] == -2:
                parent[nf] = cur
                q.append(nf)
        if (not vias_allowed) or (not bv[cy, cx]):
            continue
        for nl in range(n_layers):
            if nl == cl or nl not in allowed_layers or blks[nl, cy, cx]:
                continue
            nf = nl * HW + cy * W + cx
            if parent[nf] == -2:
                parent[nf] = cur
                q.append(nf)

    if hit < 0:
        return False

    raw_path: List[Tuple[int, int, int]] = []
    cur = hit
    root_idx = hit
    while cur >= 0:
        cl = cur // HW
        rem = cur - cl * HW
        cy = rem // W
        cx = rem - cy * W
        raw_path.append((cl, cx, cy))
        root_idx = cur
        cur = int(parent[cur])
    raw_path.reverse()

    stub_info = seed_stubs.get(root_idx)
    stub_legs: List[Tuple[Tuple[float, float], Tuple[float, float]]] = stub_info[1] if stub_info else []
    stub_layer = stub_info[0] if stub_info else -1

    def _simplify_run(pts: Sequence[Tuple[int, int, int]]) -> List[Tuple[int, int, int]]:
        simp = [pts[0]]
        for pt in pts[1:]:
            if len(simp) >= 2 and simp[-2][0] == simp[-1][0] == pt[0]:
                a, c = simp[-2], simp[-1]
                if (c[1] - a[1]) * (pt[2] - c[2]) == (c[2] - a[2]) * (pt[1] - c[1]):
                    simp[-1] = pt
                    continue
            simp.append(pt)
        return simp

    def _verify_path(pts: Sequence[Tuple[int, int, int]]) -> Optional[Tuple[List[Tuple[int, Tuple[float, float], Tuple[float, float]]], List[Tuple[float, float]]]]:
        segs: List[Tuple[int, Tuple[float, float], Tuple[float, float]]] = []
        vs: List[Tuple[float, float]] = []
        if stub_legs:
            if stub_layer not in allowed_layers:
                return None
            for a_pt, b_pt in stub_legs:
                ra = (round(a_pt[0], 6), round(a_pt[1], 6))
                rb = (round(b_pt[0], 6), round(b_pt[1], 6))
                if math.hypot(rb[0] - ra[0], rb[1] - ra[1]) < 1e-6:
                    continue
                if not exact_via_checker.segment_ok(net_nm, stub_layer, ra, rb, w_mm):
                    return None
                segs.append((stub_layer, ra, rb))
        for a, c in zip(pts, pts[1:]):
            ax, ay = round(float(xs[a[1]]), 6), round(float(ys[a[2]]), 6)
            if a[0] != c[0]:
                if not vias_allowed:
                    return None
                if not exact_via_checker.ok(net_nm, sh.Point(ax, ay)):
                    return None
                vs.append((ax, ay))
            else:
                if a[0] not in allowed_layers:
                    return None
                cx_, cy_ = round(float(xs[c[1]]), 6), round(float(ys[c[2]]), 6)
                if math.hypot(cx_ - ax, cy_ - ay) < 1e-6:
                    continue
                if not exact_via_checker.segment_ok(net_nm, a[0], (ax, ay), (cx_, cy_), w_mm):
                    return None
                segs.append((a[0], (ax, ay), (cx_, cy_)))
        return segs, vs

    verified = _verify_path(_simplify_run(raw_path))
    if verified is None:
        verified = _verify_path(raw_path)
    if verified is None:
        return False
    emit_segs, emit_vs = verified
    if not emit_segs and not emit_vs:
        return False

    for la, u_pt, v_pt in emit_segs:
        emit_seg(la, u_pt, v_pt, w_mm)
        exact_via_checker.add_segment(net_nm, u_pt, v_pt, w_mm, layer_ridx=la)
    eb_step_mm = eb.step_um / 1000.0
    for vx, vy in emit_vs:
        emit_via(vx, vy)
        exact_via_checker.add_via(net_nm, vx, vy)
        if own_via_nodes is not None:
            ix_v = max(0, min(eb.W - 1, int(round((vx - eb.x0_mm) / eb_step_mm))))
            iy_v = max(0, min(eb.H - 1, int(round((vy - eb.y0_mm) / eb_step_mm))))
            own_via_nodes.append(iy_v * eb.W + ix_v)
    return True


def find_blocking_candidates_for_island(
    net_nm: str,
    sub_geom: sh.Geometry,
    sub_layers: Sequence[int],
    main_by_layer: Mapping[int, sh.Geometry],
    eb: ExtractedBoard,
    tracks: Sequence[TrackSeg],
    vias: Sequence[ViaPt],
    protected_nets: Sequence[str] = (),
    *,
    board: Any = None,
    probe_step_mm: float = 0.08,
    max_search_dist_mm: float = 1.4,
    max_blocking_nets: int = 3,
    max_candidates: int = 1200,
    max_results: int = 5,
    min_width_mm: Optional[float] = None,
) -> List[Tuple[float, float, List[str]]]:
    """Return up to `max_results` ranked `(vx, vy, blocking_nets)` sites with diverse blocker sets."""
    del board  # live `tracks` and `vias` are always authoritative
    if sub_geom.is_empty or not main_by_layer:
        return []
    n_layers = len(eb.route_layers)
    sub_layer_set = {rli for rli in sub_layers if 0 <= rli < n_layers}
    opp_layers = [
        rli for rli, mg in main_by_layer.items()
        if 0 <= rli < n_layers and rli not in sub_layer_set and mg is not None and not mg.is_empty
    ]
    if not opp_layers:
        opp_layers = [
            rli for rli, mg in main_by_layer.items()
            if 0 <= rli < n_layers and mg is not None and not mg.is_empty
        ]
    if not opp_layers:
        return []
    main_opp = sh.unary_union([main_by_layer[rli] for rli in opp_layers])
    if main_opp.is_empty:
        return []

    clr_mm = eb.clearance_um / 1000.0
    hole_clr_mm = max(eb.hole_clr_um, eb.clearance_um) / 1000.0
    via_od_mm = eb.via_od_um / 1000.0
    via_drill_mm = eb.via_drill_um / 1000.0
    h2h_mm = eb.hole_to_hole_um / 1000.0
    via_to_cu_mm = max(via_od_mm / 2.0 + clr_mm, via_drill_mm / 2.0 + hole_clr_mm)
    base_w_mm = max(eb.width_um[0] / 1000.0, float(min_width_mm) if min_width_mm is not None else 0.0)
    base_hw = 0.5 * base_w_mm

    vedge = eb.board_poly.buffer(-(eb.edge_clr_um / 1000.0 + via_od_mm / 2.0 + 0.010))
    sedge = eb.board_poly.buffer(-(eb.edge_clr_um / 1000.0 + base_hw + 0.010))
    if vedge.is_empty:
        return []

    protected_set: Set[str] = set(protected_nets) | set(eb.pour_nets) | {net_nm}

    def _is_movable(tnn: str) -> bool:
        if not tnn or tnn in protected_set:
            return False
        if tnn not in eb.net_ids:
            return False
        return len(eb.net_pads.get(tnn, ())) >= 2

    # Immovable obstacles: (geom, via_lim_mm, layer_ridx_or_None, seg_lim_mm)
    immov: List[Tuple[sh.Geometry, float, Optional[int], float]] = []
    # Movable tracks: (net_nm, geom, via_lim_mm, layer_ridx, seg_lim_mm)
    mov: List[Tuple[str, sh.Geometry, float, int, float]] = []

    for p_x in eb.pads.values():
        if p_x.net == net_nm:
            continue
        p_clr = max(clr_mm, p_x.clearance_mm)
        lim_p = max(p_clr + via_od_mm / 2.0, hole_clr_mm + via_drill_mm / 2.0) + 0.008
        slim_p = p_clr + 0.010
        for rli_p, pg_x in p_x.cu_polys.items():
            if not pg_x.is_empty:
                immov.append((pg_x, lim_p, rli_p, slim_p))
    for hg_x in eb.holes:
        if not hg_x.is_empty:
            lim_h = max(eb.hole_clr_um / 1000.0 + via_od_mm / 2.0, h2h_mm + via_drill_mm / 2.0) + 0.010
            immov.append((hg_x, lim_h, None, hole_clr_mm + 0.010))
    for kv_x in eb.keep_vias:
        if not kv_x.is_empty:
            immov.append((kv_x, via_od_mm / 2.0 + 0.010, None, -1.0))
    for pe_x in eb.via_exclude_extra:
        if not pe_x.is_empty:
            immov.append((pe_x, via_drill_mm / 2.0 + 0.025, None, -1.0))
    for rli_k, kgs in eb.keep_tracks.items():
        for kg_x in kgs:
            if not kg_x.is_empty:
                immov.append((kg_x, -1.0, rli_k, 0.010))
    lim_v = max(via_od_mm + clr_mm, via_drill_mm + h2h_mm) + 0.008
    slim_v = via_to_cu_mm + 0.010
    for _vnn, vx_, vy_ in vias:
        immov.append((sh.Point(vx_, vy_), lim_v, None, slim_v))
    for tnn, rli_t, w_t, u_t, v_t in tracks:
        if math.hypot(u_t[0] - v_t[0], u_t[1] - v_t[1]) < 1e-7:
            continue
        if tnn == net_nm:
            continue
        tg = sh.LineString([u_t, v_t])
        hw_t = 0.5 * w_t
        vlim_t = hw_t + via_to_cu_mm + 0.008
        slim_t = hw_t + clr_mm + 0.010
        if _is_movable(tnn):
            mov.append((tnn, tg, vlim_t, rli_t, slim_t))
        else:
            immov.append((tg, vlim_t, rli_t, slim_t))

    if not mov:
        return []

    immov_tree = sh.STRtree([x[0] for x in immov]) if immov else None
    max_ivlim = max((x[1] for x in immov), default=0.0)
    max_islim = max((x[3] for x in immov), default=0.0)
    mov_tree = sh.STRtree([x[1] for x in mov])
    max_mvlim = max((x[2] for x in mov), default=0.0)
    max_mslim = max((x[4] for x in mov), default=0.0)

    def _stub_blockers(u_pt: Tuple[float, float], v_pt: Tuple[float, float]) -> Optional[Set[str]]:
        if not sub_layer_set:
            return None
        for rli in sorted(sub_layer_set):
            for pts in octilinear_dogleg(u_pt, v_pt):
                legs = list(zip(pts, pts[1:]))
                immov_ok = True
                found_b: Set[str] = set()
                for a_pt, b_pt in legs:
                    line = sh.LineString([a_pt, b_pt])
                    if sedge.is_empty or not sedge.covers(line):
                        immov_ok = False
                        break
                    if immov_tree is not None:
                        for qi in immov_tree.query(line, predicate="dwithin", distance=max_islim + base_hw + 0.02):
                            og_, _vlim, rli_o, slim_o = immov[qi]
                            if slim_o < 0.0 or (rli_o is not None and rli_o != rli):
                                continue
                            if line.distance(og_) < base_hw + slim_o:
                                immov_ok = False
                                break
                    if not immov_ok:
                        break
                    for qi in mov_tree.query(line, predicate="dwithin", distance=max_mslim + base_hw + 0.02):
                        tnn, tg_, _vlim, rli_t, slim_t = mov[qi]
                        if rli_t != rli:
                            continue
                        if line.distance(tg_) < base_hw + slim_t:
                            found_b.add(tnn)
                if immov_ok:
                    return found_b
        return None

    def _collect_zone_points(zone: sh.Geometry, cap: int) -> List[Tuple[float, float]]:
        if zone.is_empty:
            return []
        zx0, zy0, zx1, zy1 = zone.bounds
        area_bb = max(1e-6, (zx1 - zx0) * (zy1 - zy0))
        step_eff = max(probe_step_mm, math.sqrt(area_bb / 40_000.0))
        xs_z = np.arange(zx0, zx1 + 0.5 * step_eff, step_eff)
        ys_z = np.arange(zy0, zy1 + 0.5 * step_eff, step_eff)
        if not len(xs_z) or not len(ys_z):
            return []
        gx_z, gy_z = np.meshgrid(xs_z, ys_z, indexing="xy")
        m_in = sh.contains_xy(zone, gx_z, gy_z) & sh.contains_xy(vedge, gx_z, gy_z)
        xs_in = gx_z[m_in]
        ys_in = gy_z[m_in]
        if len(xs_in) == 0:
            return []
        if len(xs_in) > cap:
            sel = np.linspace(0, len(xs_in) - 1, cap, dtype=int)
            xs_in = xs_in[sel]
            ys_in = ys_in[sel]
        return list(zip(xs_in.tolist(), ys_in.tolist()))

    ov_zone = sub_geom.intersection(main_opp)
    near_zone = sub_geom.buffer(max_search_dist_mm).intersection(main_opp) if max_search_dist_mm > 0.0 else ov_zone

    # Pre-filter candidate points that clear ALL immovable obstacles; keep best site per distinct blocker set
    ov_pts = _collect_zone_points(ov_zone, max_candidates)
    best_by_key: Dict[Tuple[str, ...], Tuple[Tuple[int, int, int, float, float], float, float, List[str]]] = {}

    def _eval_candidates(pts: Sequence[Tuple[float, float]], *, needs_stub: bool) -> None:
        if not pts:
            return
        xs_a = np.fromiter((p[0] for p in pts), dtype=np.float64, count=len(pts))
        ys_a = np.fromiter((p[1] for p in pts), dtype=np.float64, count=len(pts))
        immov_margins = np.full(len(pts), np.inf, dtype=np.float64)
        if immov_tree is not None:
            pts_geom = sh.points(xs_a, ys_a)
            bbox_g = sh.box(float(xs_a.min()), float(ys_a.min()), float(xs_a.max()), float(ys_a.max()))
            for qi in immov_tree.query(bbox_g, predicate="dwithin", distance=max_ivlim + 0.02):
                og_, vlim_o, _rli_o, _slim_o = immov[qi]
                if vlim_o < 0.0:
                    continue
                d_arr = sh.distance(pts_geom, og_) - vlim_o
                np.minimum(immov_margins, d_arr, out=immov_margins)
        pass_idx = np.flatnonzero(immov_margins >= 0.0)
        if not len(pass_idx):
            return
        for pi in pass_idx.tolist():
            vx, vy = float(xs_a[pi]), float(ys_a[pi])
            immov_margin = float(immov_margins[pi])
            pt = sh.Point(vx, vy)
            blockers: Set[str] = set()
            for qi in mov_tree.query(pt, predicate="dwithin", distance=max_mvlim + 0.02):
                tnn, tg_, vlim_t, _rli_t, _slim_t = mov[qi]
                if pt.distance(tg_) < vlim_t:
                    blockers.add(tnn)
                    if len(blockers) > max_blocking_nets:
                        break
            if len(blockers) > max_blocking_nets:
                continue
            stub_len = 0.0
            if needs_stub:
                p_on = nearest_points(sub_geom, pt)[0]
                stub_b = _stub_blockers((p_on.x, p_on.y), (vx, vy))
                if stub_b is None:
                    continue
                blockers |= stub_b
                if len(blockers) > max_blocking_nets:
                    continue
                stub_len = math.hypot(vx - p_on.x, vy - p_on.y)
            b_sorted = sorted(blockers)
            b_key = tuple(b_sorted)
            # Prefer ripping low-fanout signal nets over huge board-wide power trees (e.g. 34-pin V33)
            fanout_cost = sum(len(eb.net_pads.get(bn, ())) for bn in b_sorted)
            score = (len(b_sorted), 1 if needs_stub else 0, fanout_cost // 8, round(stub_len, 4), -min(immov_margin, 10.0))
            prev = best_by_key.get(b_key)
            if prev is None or score < prev[0]:
                best_by_key[b_key] = (score, round(vx, 4), round(vy, 4), b_sorted)

    if ov_pts:
        _eval_candidates(ov_pts, needs_stub=False)
    # Also scan stubbed neighborhood whenever we lack enough distinct low-blocker options
    has_direct_single = sum(1 for item in best_by_key.values() if item[0][0] <= 1) >= max_results
    if (not has_direct_single) and not near_zone.is_empty:
        near_pts = _collect_zone_points(near_zone, max_candidates)
        if near_pts:
            in_sub = sh.contains_xy(
                sub_geom,
                np.array([p[0] for p in near_pts], dtype=np.float64),
                np.array([p[1] for p in near_pts], dtype=np.float64),
            )
            stub_pts = [p for p, inside in zip(near_pts, in_sub.tolist()) if not inside]
            _eval_candidates(stub_pts, needs_stub=True)

    ranked = sorted(best_by_key.values(), key=lambda x: x[0])
    return [(item[1], item[2], item[3]) for item in ranked[:max(1, max_results)]]


def find_blocking_nets_for_island(
    net_nm: str,
    sub_geom: sh.Geometry,
    sub_layers: Sequence[int],
    main_by_layer: Mapping[int, sh.Geometry],
    eb: ExtractedBoard,
    tracks: Sequence[TrackSeg],
    vias: Sequence[ViaPt],
    protected_nets: Sequence[str] = (),
    *,
    board: Any = None,
    probe_step_mm: float = 0.08,
    max_search_dist_mm: float = 1.4,
    max_blocking_nets: int = 3,
    max_candidates: int = 1200,
) -> Optional[Tuple[float, float, List[str]]]:
    """Find the top-ranked via site `(vx, vy, blocking_nets)` clearing all immovable obstacles."""
    cands = find_blocking_candidates_for_island(
        net_nm,
        sub_geom,
        sub_layers,
        main_by_layer,
        eb,
        tracks,
        vias,
        protected_nets=protected_nets,
        board=board,
        probe_step_mm=probe_step_mm,
        max_search_dist_mm=max_search_dist_mm,
        max_blocking_nets=max_blocking_nets,
        max_candidates=max_candidates,
        max_results=1,
    )
    return cands[0] if cands else None


def find_same_layer_seam_candidates(
    net_nm: str,
    sub_by_layer: Mapping[int, sh.Geometry],
    main_by_layer: Mapping[int, sh.Geometry],
    eb: ExtractedBoard,
    tracks: Sequence[TrackSeg],
    vias: Sequence[ViaPt],
    protected_nets: Sequence[str] = (),
    *,
    max_seam_dist_mm: float = 3.5,
    max_blocking_nets: int = 3,
    max_results: int = 6,
    min_width_mm: Optional[float] = None,
    layer_mask: Optional[int] = None,
) -> List[Tuple[int, List[Tuple[Tuple[float, float], Tuple[float, float]]], List[str]]]:
    """Find short same-layer octilinear seam bridges `(layer_ridx, legs, blocking_nets)` across split pours.

    Targets pours on `B.Cu` or `F.Cu` (or any routing layer) split by 1-3 movable signal tracks where
    an opposite-layer through-via cannot fit (e.g. under a QFN or over a keepout).
    """
    if not sub_by_layer or not main_by_layer:
        return []
    n_layers = len(eb.route_layers)
    all_mask = (1 << n_layers) - 1
    eff_mask = all_mask if layer_mask is None else (int(layer_mask) & all_mask)
    if eff_mask == 0:
        return []
    common_layers = [
        rli for rli in sorted(sub_by_layer.keys())
        if 0 <= rli < n_layers
        and ((eff_mask >> rli) & 1)
        and rli in main_by_layer
        and sub_by_layer[rli] is not None
        and not sub_by_layer[rli].is_empty
        and main_by_layer[rli] is not None
        and not main_by_layer[rli].is_empty
    ]
    if not common_layers:
        return []

    clr_mm = eb.clearance_um / 1000.0
    hole_clr_mm = max(eb.hole_clr_um, eb.clearance_um) / 1000.0
    via_od_mm = eb.via_od_um / 1000.0
    via_drill_mm = eb.via_drill_um / 1000.0
    via_to_cu_mm = max(via_od_mm / 2.0 + clr_mm, via_drill_mm / 2.0 + hole_clr_mm)
    base_w_mm = max(eb.width_um[0] / 1000.0, float(min_width_mm) if min_width_mm is not None else 0.0)
    base_hw = 0.5 * base_w_mm
    sedge = eb.board_poly.buffer(-(eb.edge_clr_um / 1000.0 + base_hw + 0.010))
    if sedge.is_empty:
        return []

    protected_set: Set[str] = set(protected_nets) | set(eb.pour_nets) | {net_nm}

    def _is_movable(tnn: str) -> bool:
        if not tnn or tnn in protected_set or tnn not in eb.net_ids:
            return False
        return len(eb.net_pads.get(tnn, ())) >= 2

    immov_by_lay: Dict[int, List[Tuple[sh.Geometry, float]]] = {rli: [] for rli in common_layers}
    mov_by_lay: Dict[int, List[Tuple[str, sh.Geometry, float]]] = {rli: [] for rli in common_layers}

    for p_x in eb.pads.values():
        if p_x.net == net_nm:
            continue
        slim_p = max(clr_mm, p_x.clearance_mm) + 0.010
        for rli_p, pg_x in p_x.cu_polys.items():
            if rli_p in immov_by_lay and not pg_x.is_empty:
                immov_by_lay[rli_p].append((pg_x, slim_p))
    for hg_x in eb.holes:
        if not hg_x.is_empty:
            for rli in common_layers:
                immov_by_lay[rli].append((hg_x, hole_clr_mm + 0.010))
    if eb.slot_holes and eb.slot_clr_mm > hole_clr_mm:
        for sg_x in eb.slot_holes:
            if not sg_x.is_empty:
                for rli in common_layers:
                    if eb.route_layers[rli].startswith("In"):
                        immov_by_lay[rli].append((sg_x, eb.slot_clr_mm + 0.010))
    for rli in common_layers:
        for kg_x in eb.keep_tracks.get(rli, ()):
            if not kg_x.is_empty:
                immov_by_lay[rli].append((kg_x, 0.010))
    slim_v = via_to_cu_mm + 0.010
    for vnn, vx_, vy_ in vias:
        if vnn == net_nm:
            continue
        vp = sh.Point(vx_, vy_)
        for rli in common_layers:
            immov_by_lay[rli].append((vp, slim_v))
    for tnn, rli_t, w_t, u_t, v_t in tracks:
        if rli_t not in mov_by_lay or tnn == net_nm:
            continue
        if math.hypot(u_t[0] - v_t[0], u_t[1] - v_t[1]) < 1e-7:
            continue
        tg = sh.LineString([u_t, v_t])
        slim_t = 0.5 * w_t + clr_mm + 0.010
        if _is_movable(tnn):
            mov_by_lay[rli_t].append((tnn, tg, slim_t))
        else:
            immov_by_lay[rli_t].append((tg, slim_t))

    best_by_key: Dict[
        Tuple[int, Tuple[str, ...]],
        Tuple[Tuple[int, float, int], int, List[Tuple[Tuple[float, float], Tuple[float, float]]], List[str]],
    ] = {}

    for rli in common_layers:
        sub_g = sub_by_layer[rli]
        main_g = main_by_layer[rli]
        d_min = sub_g.distance(main_g)
        if d_min > max_seam_dist_mm:
            continue
        immov = immov_by_lay[rli]
        mov = mov_by_lay[rli]
        immov_tree = sh.STRtree([x[0] for x in immov]) if immov else None
        max_islim = max((x[1] for x in immov), default=0.0)
        mov_tree = sh.STRtree([x[1] for x in mov]) if mov else None
        max_mslim = max((x[2] for x in mov), default=0.0)

        # Build candidate seam endpoint pairs: closest points + sampled boundary anchors facing MAIN
        pairs: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
        p_s0, p_m0 = nearest_points(sub_g, main_g)
        pairs.append(((round(p_s0.x, 4), round(p_s0.y, 4)), (round(p_m0.x, 4), round(p_m0.y, 4))))
        near_sub = sub_g.boundary.intersection(main_g.buffer(max_seam_dist_mm))
        if not near_sub.is_empty and near_sub.length > 0.1:
            n_samp = min(18, max(4, int(round(near_sub.length / 0.35))))
            for frac in np.linspace(0.0, 1.0, n_samp):
                pt_s = near_sub.interpolate(float(frac), normalized=True)
                if pt_s.is_empty:
                    continue
                pt_m = nearest_points(main_g, pt_s)[0]
                if pt_s.distance(pt_m) <= max_seam_dist_mm:
                    pairs.append(((round(pt_s.x, 4), round(pt_s.y, 4)), (round(pt_m.x, 4), round(pt_m.y, 4))))

        seen_pairs: Set[Tuple[Tuple[float, float], Tuple[float, float]]] = set()
        for u_pt, v_pt in pairs:
            if (u_pt, v_pt) in seen_pairs or math.dist(u_pt, v_pt) < 1e-4:
                continue
            seen_pairs.add((u_pt, v_pt))
            for pts in octilinear_dogleg(u_pt, v_pt):
                legs = [
                    (a, b_) for a, b_ in zip(pts, pts[1:])
                    if math.hypot(b_[0] - a[0], b_[1] - a[1]) >= 1e-5
                ]
                if not legs:
                    continue
                immov_ok = True
                blockers: Set[str] = set()
                tot_len = 0.0
                for a_pt, b_pt in legs:
                    tot_len += math.hypot(b_pt[0] - a_pt[0], b_pt[1] - a_pt[1])
                    line = sh.LineString([a_pt, b_pt])
                    if not sedge.covers(line):
                        immov_ok = False
                        break
                    if immov_tree is not None:
                        for qi in immov_tree.query(line, predicate="dwithin", distance=max_islim + base_hw + 0.02):
                            og_, slim_o = immov[qi]
                            if line.distance(og_) < base_hw + slim_o:
                                immov_ok = False
                                break
                    if not immov_ok:
                        break
                    if mov_tree is not None:
                        for qi in mov_tree.query(line, predicate="dwithin", distance=max_mslim + base_hw + 0.02):
                            tnn, tg_, slim_t = mov[qi]
                            if line.distance(tg_) < base_hw + slim_t:
                                blockers.add(tnn)
                                if len(blockers) > max_blocking_nets:
                                    break
                    if len(blockers) > max_blocking_nets:
                        break
                if (not immov_ok) or len(blockers) > max_blocking_nets or tot_len > max_seam_dist_mm * 1.45:
                    continue
                b_sorted = sorted(blockers)
                key = (rli, tuple(b_sorted))
                score = (len(b_sorted), round(tot_len, 4), len(legs))
                prev = best_by_key.get(key)
                if prev is None or score < prev[0]:
                    best_by_key[key] = (score, rli, legs, b_sorted)

    ranked = sorted(best_by_key.values(), key=lambda x: x[0])
    return [(item[1], item[2], item[3]) for item in ranked[: max(1, max_results)]]


def find_local_blocking_nets_for_island(
    net_nm: str,
    sub_geom: sh.Geometry,
    main_geom: sh.Geometry,
    eb: ExtractedBoard,
    tracks: Sequence[TrackSeg],
    vias: Sequence[ViaPt],
    protected_nets: Sequence[str] = (),
    *,
    search_radius_mm: float = 2.5,
    max_nets: int = 4,
) -> List[str]:
    """Return up to `max_nets` movable signal nets nearest to the gap between `sub_geom` and `main_geom`."""
    if sub_geom.is_empty or main_geom.is_empty:
        return []
    protected_set: Set[str] = set(protected_nets) | set(eb.pour_nets) | {net_nm}

    def _is_movable(tnn: str) -> bool:
        if not tnn or tnn in protected_set or tnn not in eb.net_ids:
            return False
        pks = eb.net_pads.get(tnn, ())
        return len(pks) >= 2 and all(pk in eb.pin_nodes for pk in pks)

    p_s, p_m = nearest_points(sub_geom, main_geom)
    gap_seg = sh.LineString([p_s, p_m]) if p_s.distance(p_m) > 1e-4 else p_s
    sub_near = sub_geom.buffer(search_radius_mm)

    net_best_d: Dict[str, Tuple[float, float]] = {}
    for tnn, _rli, _w, u_t, v_t in tracks:
        if not _is_movable(tnn):
            continue
        tg = sh.LineString([u_t, v_t])
        if not tg.intersects(sub_near):
            continue
        d_gap = tg.distance(gap_seg)
        d_sub = tg.distance(sub_geom)
        prev = net_best_d.get(tnn)
        sc = (d_gap, d_sub)
        if prev is None or sc < prev:
            net_best_d[tnn] = sc
    for vnn, vx, vy in vias:
        if not _is_movable(vnn):
            continue
        vp = sh.Point(vx, vy)
        if not vp.intersects(sub_near):
            continue
        sc = (vp.distance(gap_seg), vp.distance(sub_geom))
        prev = net_best_d.get(vnn)
        if prev is None or sc < prev:
            net_best_d[vnn] = sc

    ranked = sorted(
        net_best_d.items(),
        key=lambda kv: (
            1 if len(eb.net_pads.get(kv[0], ())) > 12 else 0,
            round(kv[1][0], 2),
            round(kv[1][1], 2),
            len(eb.net_pads.get(kv[0], ())),
            kv[0],
        ),
    )
    return [nn for nn, _ in ranked[: max(1, max_nets)]]


def bridge_net_components(
    b_ref: Any,
    eb: ExtractedBoard,
    kh: KernelHandle,
    net_nm: str,
    *,
    lcosts: Sequence[float],
    via_cost: float,
    emit_seg: Callable[[int, Tuple[float, float], Tuple[float, float], float], None],
    emit_via: Callable[[float, float], None],
    vias: Optional[Sequence[ViaPt]] = None,
    own_via_nodes: Optional[List[int]] = None,
    dynamic_via_nodes: Optional[Dict[Tuple[str, float, float], int]] = None,
    exact_via_checker: Optional[ExactViaChecker] = None,
    probe_step_mm: float = 0.05,
    hf: float = 1.15,
    max_main_pts: int = 480,
    max_sub_pts: int = 80,
    max_targets: int = 24,
    on_components: Optional[Callable[[int], None]] = None,
    use_local_bfs: bool = True,
    stats: Optional[Dict[str, int]] = None,
    layer_mask: Optional[int] = None,
    min_width_mm: Optional[float] = None,
    allow_vias: Optional[bool] = None,
) -> bool:
    """Bridge disconnected copper components of `net_nm` to the largest component.

    Tries (1a) a grid-legal stitching via in the layer overlap, (1b) a full exact continuous
    `probe_step_mm` (default 0.05 mm, up to 2500 candidates) via probe via `exact_via_checker`,
    (2a) a strict conflict-free C A* bridge via `kh.route_branch`, and (2b) a fast local 8x8mm
    60um 2-layer octilinear BFS (`local_fine_bridge`). Only vias painted into `kh` (steps 1a
    and 2a) are recorded in `dynamic_via_nodes`. Honors `layer_mask`, `min_width_mm`, and
    `allow_vias` across all stages.
    """
    nid = eb.net_ids.get(net_nm)
    if nid is None:
        return False
    cu_items, comp_list = build_copper_components(b_ref, eb, net_nm, vias=vias)
    if len(comp_list) < 2:
        return False
    if on_components is not None:
        on_components(len(comp_list))

    L = len(eb.route_layers)
    N = eb.W * eb.H
    step_mm = eb.step_um / 1000.0
    all_mask = (1 << L) - 1
    eff_mask = all_mask if layer_mask is None else (int(layer_mask) & all_mask)
    if eff_mask == 0:
        return False
    allowed_layers = {rli for rli in range(L) if (eff_mask >> rli) & 1}
    vias_allowed = (len(allowed_layers) > 1) if allow_vias is None else (bool(allow_vias) and len(allowed_layers) > 1)
    lid_to_ridx = {klid: idx for idx, klid in enumerate(eb.route_layer_ids)}
    if min_width_mm is not None:
        mn_um = math.ceil(float(min_width_mm) * 1000.0 - 1e-6)
        base_w_idx = next((i for i, w in enumerate(eb.width_um) if w >= mn_um), -1)
        if base_w_idx < 0:
            return False
    else:
        base_w_idx = 0
    base_w_mm = max(
        eb.width_um[base_w_idx] / 1000.0,
        float(min_width_mm) if min_width_mm is not None else 0.0,
    )

    avail_v = kh.available(nid, kh.K).reshape(eb.H, eb.W)
    avail_t = kh.available(nid, base_w_idx)
    if own_via_nodes is not None:
        own_v_ids = own_via_nodes
    elif vias is not None:
        own_v_ids = [
            max(0, min(eb.H - 1, int(round((vy - eb.y0_mm) / step_mm)))) * eb.W
            + max(0, min(eb.W - 1, int(round((vx - eb.x0_mm) / step_mm))))
            for vn, vx, vy in vias if vn == net_nm
        ]
    else:
        own_v_ids = []

    def _comp_by_layer(c_ids: Sequence[int]) -> Dict[int, sh.Geometry]:
        grouped: Dict[int, List[sh.Geometry]] = defaultdict(list)
        for ci in c_ids:
            klid, g = cu_items[ci]
            if klid in lid_to_ridx and not g.is_empty:
                grouped[lid_to_ridx[klid]].append(g)
        return {rli: sh.unary_union(gs) for rli, gs in grouped.items()}

    main_comp = comp_list[0]
    main_geom = sh.unary_union([cu_items[i][1] for i in main_comp])
    main_by_layer = _comp_by_layer(main_comp)
    main_pairs = _sample_component_nodes(
        eb, net_nm, cu_items, main_comp, avail_t, lid_to_ridx, limit=max_main_pts,
    )
    main_nodes = [nd for nd, _ in main_pairs if (nd // N) in allowed_layers]
    changed = False

    def _grid_u(vx: float, vy: float) -> int:
        ix_v = max(0, min(eb.W - 1, int(round((vx - eb.x0_mm) / step_mm))))
        iy_v = max(0, min(eb.H - 1, int(round((vy - eb.y0_mm) / step_mm))))
        return iy_v * eb.W + ix_v

    def _bump(key: str) -> None:
        if stats is not None:
            stats[key] = stats.get(key, 0) + 1

    def _merge_sub_into_main(
        sub_geom_: sh.Geometry,
        sub_by_layer_: Dict[int, sh.Geometry],
        sub_comp_: Sequence[int],
    ) -> None:
        nonlocal main_geom
        main_geom = sh.unary_union([main_geom, sub_geom_])
        for rli_m, sg_m in sub_by_layer_.items():
            if rli_m in main_by_layer:
                main_by_layer[rli_m] = sh.unary_union([main_by_layer[rli_m], sg_m])
            else:
                main_by_layer[rli_m] = sg_m
        merged_pairs = _sample_component_nodes(
            eb, net_nm, cu_items, sub_comp_, avail_t, lid_to_ridx, limit=32,
        )
        if merged_pairs:
            main_nodes.extend(nd for nd, _ in merged_pairs if (nd // N) in allowed_layers)

    for sub_comp in comp_list[1:]:
        sub_geom = sh.unary_union([cu_items[i][1] for i in sub_comp])
        sub_by_layer = _comp_by_layer(sub_comp)
        sub_layers = list(sub_by_layer.keys())
        ov = sub_geom.intersection(main_geom)
        done_sub = False

        # 1a. Grid-legal stitching via inside overlap (only when vias are permitted)
        if vias_allowed and not ov.is_empty:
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
                        u = int(iy0 + ys_i[bh]) * eb.W + int(ix0 + xs_i[bh])
                        emit_via(vx, vy)
                        if exact_via_checker is not None:
                            exact_via_checker.add_via(net_nm, vx, vy)
                        kh.paint(np.array([u], dtype=np.int32), np.array([kh.K], dtype=np.int32), +1)
                        if dynamic_via_nodes is not None:
                            dynamic_via_nodes[(net_nm, round(vx, 3), round(vy, 3))] = u
                        own_v_ids.append(u)
                        avail_v = kh.available(nid, kh.K).reshape(eb.H, eb.W)
                        _merge_sub_into_main(sub_geom, sub_by_layer, sub_comp)
                        _bump("stage1a")
                        changed = True
                        done_sub = True

        # 1b. Full exact continuous 0.05 mm probe inside overlap (up to 2500 candidates, no 120 cap)
        if vias_allowed and (not done_sub) and (not ov.is_empty) and exact_via_checker is not None:
            bx0, by0, bx1, by1 = ov.bounds
            bb_area = max(1e-6, (bx1 - bx0) * (by1 - by0))
            step_eff = max(probe_step_mm, math.sqrt(bb_area / 80_000.0))
            xs_c = np.arange(bx0, bx1 + 0.5 * step_eff, step_eff)
            ys_c = np.arange(by0, by1 + 0.5 * step_eff, step_eff)
            if len(xs_c) and len(ys_c):
                gx_c, gy_c = np.meshgrid(xs_c, ys_c, indexing="xy")
                m_in = sh.contains_xy(ov, gx_c, gy_c)
                if not exact_via_checker._vedge.is_empty:
                    m_in &= sh.contains_xy(exact_via_checker._vedge, gx_c, gy_c)
                xs_in = gx_c[m_in]
                ys_in = gy_c[m_in]
                if len(xs_in):
                    max_probe = 2500
                    if len(xs_in) > max_probe:
                        sel = np.linspace(0, len(xs_in) - 1, max_probe, dtype=int)
                        xs_in = xs_in[sel]
                        ys_in = ys_in[sel]
                    margins = exact_via_checker.min_via_margin_array(net_nm, xs_in, ys_in, ov)
                    ok_idx = np.flatnonzero(margins >= 0.0)
                    if len(ok_idx):
                        order = ok_idx[np.argsort(-margins[ok_idx])]
                        for hi in order.tolist():
                            vx, vy = float(xs_in[hi]), float(ys_in[hi])
                            if exact_via_checker.ok(net_nm, sh.Point(vx, vy)):
                                rx, ry = round(vx, 4), round(vy, 4)
                                emit_via(rx, ry)
                                exact_via_checker.add_via(net_nm, rx, ry)
                                own_v_ids.append(_grid_u(rx, ry))
                                _merge_sub_into_main(sub_geom, sub_by_layer, sub_comp)
                                _bump("stage1b")
                                changed = True
                                done_sub = True
                                break

        if done_sub:
            continue

        # 2a. Strict conflict-free C A* bridge from main_nodes (global + local around sub_comp) to sub_comp
        sub_pairs = [
            (nd, st)
            for nd, st in _sample_component_nodes(
                eb, net_nm, cu_items, sub_comp, avail_t, lid_to_ridx,
                limit=max_sub_pts, prioritize_pads=True,
            )
            if (nd // N) in allowed_layers
        ]
        if not sub_pairs:
            cen = sub_geom.representative_point()
            gx = max(1, min(eb.W - 2, int(round((cen.x - eb.x0_mm) / step_mm))))
            gy = max(1, min(eb.H - 2, int(round((cen.y - eb.y0_mm) / step_mm))))
            for rli in sub_layers:
                if rli not in allowed_layers:
                    continue
                for rad in range(0, 4):
                    for dy in range(-rad, rad + 1):
                        for dx in range(-rad, rad + 1):
                            ix, iy = gx + dx, gy + dy
                            if 1 <= ix < eb.W - 1 and 1 <= iy < eb.H - 1 and avail_t[rli * N + iy * eb.W + ix]:
                                nx_, ny_ = eb.x0_mm + ix * step_mm, eb.y0_mm + iy * step_mm
                                p_on_sub = nearest_points(sub_geom, sh.Point(nx_, ny_))[0]
                                u_s = (p_on_sub.x, p_on_sub.y)
                                v_s = (nx_, ny_)
                                # Reject any fallback stub that crosses or violates foreign copper clearance!
                                if exact_via_checker is not None:
                                    legs = _pick_clean_dogleg(exact_via_checker, net_nm, rli, u_s, v_s, base_w_mm)
                                    if legs is None:
                                        continue
                                sub_pairs.append((rli * N + iy * eb.W + ix, [u_s, v_s]))
                                break
                        if sub_pairs:
                            break
                    if sub_pairs:
                        break

        if sub_pairs and main_nodes:
            sbx0, sby0, sbx1, sby1 = sub_geom.bounds
            local_main_pairs = _sample_component_nodes(
                eb,
                net_nm,
                cu_items,
                main_comp,
                avail_t,
                lid_to_ridx,
                limit=64,
                clip_bbox=(sbx0 - 5.0, sby0 - 5.0, sbx1 + 5.0, sby1 + 5.0),
            )
            cand_main_nodes = list(dict.fromkeys(
                [nd for nd, _ in local_main_pairs if (nd // N) in allowed_layers] + main_nodes
            ))
            sub_pairs.sort(key=lambda sp: main_geom.distance(sh.Point(node_to_layer_xy(eb, sp[0])[1:])))

            # Pre-validate sub_comp seed nodes and stubs, then run REVERSE A* from sub_comp -> MAIN!
            # Starting from the small sub_comp pocket makes unreachable islands fail in ~0.05 ms
            # instead of flooding all ~350k cells of MAIN (~3s per trapped island)!
            valid_sub_nodes: List[int] = []
            sub_stub_map: Dict[int, List[Tuple[Tuple[float, float], Tuple[float, float]]]] = {}
            for s_nd, s_stub in sub_pairs[:max_targets]:
                if s_nd in sub_stub_map or (s_nd // N) not in allowed_layers:
                    continue
                if s_stub:
                    if exact_via_checker is not None:
                        legs_ok = _pick_clean_dogleg(
                            exact_via_checker, net_nm, s_nd // N, s_stub[0], s_stub[1], base_w_mm,
                        )
                        if legs_ok is None:
                            continue
                    else:
                        legs_ok = [(s_stub[0], s_stub[1])]
                    sub_stub_map[s_nd] = legs_ok
                else:
                    sub_stub_map[s_nd] = []
                valid_sub_nodes.append(s_nd)

            if valid_sub_nodes:
                sub_set = set(valid_sub_nodes)
                # Pick up to 6 diverse closest MAIN targets (both same-layer and opposite-layer)
                main_ranked = sorted(
                    (nd for nd in cand_main_nodes if nd not in sub_set),
                    key=lambda nd: sub_geom.distance(sh.Point(node_to_layer_xy(eb, nd)[1:])),
                )
                probe_targets: List[int] = []
                seen_lay_cnt: Dict[int, int] = defaultdict(int)
                for mnd in main_ranked:
                    ml = mnd // N
                    if ml not in allowed_layers:
                        continue
                    if seen_lay_cnt[ml] < 3:
                        probe_targets.append(mnd)
                        seen_lay_cnt[ml] += 1
                    if len(probe_targets) >= 6:
                        break
                sub_starts_arr = np.asarray(valid_sub_nodes, np.int32)
                for main_tgt in probe_targets:
                    p, w = kh.route_branch(
                        nid,
                        sub_starts_arr,
                        main_tgt,
                        base_w_idx, base_w_idx,
                        eff_mask,
                        1e5,
                        list(lcosts),
                        hf,
                        via_cost,
                        np.asarray(own_v_ids, np.int32),
                    )
                    if len(p) < 2:
                        continue
                    pl, wl = p.tolist(), w.tolist()
                    chosen_sub_nd = pl[-1]
                    if (chosen_sub_nd // N) not in allowed_layers:
                        continue
                    stub_legs_ok = sub_stub_map.get(chosen_sub_nd, [])
                    vs = [a % N for a, b_ in zip(pl, pl[1:]) if (a // N) != (b_ // N)]
                    if vs and not vias_allowed:
                        continue
                    if any((nd // N) not in allowed_layers for nd in pl):
                        continue
                    # Verify every emitted bridge segment AND via clears actual widened foreign copper
                    if exact_via_checker is not None:
                        seg_clean = True
                        for vu in vs:
                            _, vx, vy = node_to_layer_xy(eb, vu)
                            if not exact_via_checker.ok(net_nm, sh.Point(vx, vy)):
                                seg_clean = False
                                break
                        if seg_clean:
                            for (a, wa), (b_, wb) in zip(zip(pl, wl), zip(pl[1:], wl[1:])):
                                la, ax, ay = node_to_layer_xy(eb, a)
                                lb, bx, by = node_to_layer_xy(eb, b_)
                                if la == lb:
                                    w_mm = max(eb.width_um[min(wa, wb)] / 1000.0, base_w_mm)
                                    if not exact_via_checker.segment_ok(net_nm, la, (ax, ay), (bx, by), w_mm):
                                        seg_clean = False
                                        break
                        if not seg_clean:
                            continue
                    kh.paint(np.asarray(pl + vs, np.int32), np.asarray(wl + [kh.K] * len(vs), np.int32), +1)
                    own_v_ids.extend(vs)
                    avail_v = kh.available(nid, kh.K).reshape(eb.H, eb.W)
                    avail_t = kh.available(nid, base_w_idx)
                    if stub_legs_ok:
                        for a_pt, b_pt in stub_legs_ok:
                            emit_seg(chosen_sub_nd // N, a_pt, b_pt, base_w_mm)
                            if exact_via_checker is not None:
                                exact_via_checker.add_segment(net_nm, a_pt, b_pt, base_w_mm, layer_ridx=chosen_sub_nd // N)
                    for (a, wa), (b_, wb) in zip(zip(pl, wl), zip(pl[1:], wl[1:])):
                        la, ax, ay = node_to_layer_xy(eb, a)
                        lb, bx, by = node_to_layer_xy(eb, b_)
                        if la == lb:
                            w_mm = max(eb.width_um[min(wa, wb)] / 1000.0, base_w_mm)
                            emit_seg(la, (ax, ay), (bx, by), w_mm)
                            if exact_via_checker is not None:
                                exact_via_checker.add_segment(net_nm, (ax, ay), (bx, by), w_mm, layer_ridx=la)
                    for vu in vs:
                        _, vx, vy = node_to_layer_xy(eb, vu)
                        emit_via(vx, vy)
                        if exact_via_checker is not None:
                            exact_via_checker.add_via(net_nm, vx, vy)
                        if dynamic_via_nodes is not None:
                            dynamic_via_nodes[(net_nm, round(vx, 3), round(vy, 3))] = vu
                    main_nodes.extend(nd for nd in pl if (nd // N) in allowed_layers)
                    _merge_sub_into_main(sub_geom, sub_by_layer, sub_comp)
                    _bump("stage2_astar")
                    changed = True
                    done_sub = True
                    break

        if done_sub:
            continue

        # 2b. Local 8x8mm 60um 2-layer octilinear BFS (zero whole-board unary_union)
        if use_local_bfs and exact_via_checker is not None:
            if local_fine_bridge(
                eb,
                net_nm,
                sub_geom,
                sub_layers,
                main_by_layer,
                exact_via_checker,
                emit_seg=emit_seg,
                emit_via=emit_via,
                sub_by_layer=sub_by_layer,
                half_w=8.0,
                step=0.06,
                width_mm=base_w_mm,
                own_via_nodes=own_v_ids,
                layer_mask=eff_mask,
                allow_vias=vias_allowed,
            ):
                _merge_sub_into_main(sub_geom, sub_by_layer, sub_comp)
                _bump("stage2_local_bfs")
                changed = True
                done_sub = True

        if not done_sub:
            _bump("unhealed")

    return changed
