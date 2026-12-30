"""`tscircuit` `SimpleRouteJson` (`srj-types.ts`) adapter for `slime.route.solver.route_inmem()`."""
from __future__ import annotations

from collections import defaultdict
import copy
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import shapely as sh
from shapely.affinity import rotate

from slime.compat._board_builder import (
    MAX_ROUTE_LAYERS,
    NeutralBoardSpec,
    NeutralKeepoutSpec,
    NeutralObstacleSpec,
    NeutralPadSpec,
    build_extracted_board,
    call_route_inmem,
    layer_stack_sort_key,
)
from slime.route.config import InMemRouteResult, RouteConfig


def srj_layer_to_kicad(name: str) -> str:
    """Map `tscircuit` SRJ layer name (`top`, `bottom`, `inner1`) to KiCad layer name."""
    low = (name or "").strip().lower()
    if low in ("top", "f.cu"):
        return "F.Cu"
    if low in ("bottom", "b.cu"):
        return "B.Cu"
    if low.startswith("inner") and low[5:].isdigit():
        return f"In{int(low[5:])}.Cu"
    if low.startswith("in") and low.endswith(".cu") and low[2:-3].isdigit():
        return f"In{int(low[2:-3])}.Cu"
    return name


def kicad_layer_to_srj(name: str) -> str:
    """Map KiCad layer name (`F.Cu`, `B.Cu`, `In1.Cu`) to `tscircuit` SRJ layer name."""
    if name == "F.Cu":
        return "top"
    if name == "B.Cu":
        return "bottom"
    if name.startswith("In") and name.endswith(".Cu") and name[2:-3].isdigit():
        return f"inner{int(name[2:-3])}"
    return name.lower()


def _srj_stackup_layers(srj: Mapping[str, Any]) -> List[str]:
    raw_count = srj.get("layerCount")
    if raw_count is None:
        count = 2
    else:
        if isinstance(raw_count, bool) or not isinstance(raw_count, int):
            raise ValueError(f"SRJ layerCount must be an integer in 1..{MAX_ROUTE_LAYERS}, got {raw_count!r}")
        count = raw_count
    if count < 1 or count > MAX_ROUTE_LAYERS:
        raise ValueError(f"SRJ layerCount {count} out of supported range 1..{MAX_ROUTE_LAYERS}")
    if count == 1:
        return ["F.Cu"]
    if count == 2:
        return ["F.Cu", "B.Cu"]
    return ["F.Cu"] + [f"In{i}.Cu" for i in range(1, count - 1)] + ["B.Cu"]


def _obstacle_geom(obs: Mapping[str, Any]) -> sh.Geometry:
    pts = obs.get("points")
    if isinstance(pts, Sequence) and len(pts) >= 3 and isinstance(pts[0], Mapping):
        poly = sh.Polygon([(float(p["x"]), float(p["y"])) for p in pts])
        if not poly.is_valid:
            poly = poly.buffer(0)
        if not poly.is_empty:
            return poly
    center = obs.get("center") or {"x": 0.0, "y": 0.0}
    cx = float(center.get("x", 0.0))
    cy = float(center.get("y", 0.0))
    w = max(1e-4, float(obs.get("width", 0.1)))
    h = max(1e-4, float(obs.get("height", w)))
    shape = str(obs.get("shape") or obs.get("type") or "rect").lower()
    rot = float(obs.get("ccwRotationDegrees") or 0.0)
    if shape == "circle":
        r = max(w, h) / 2.0
        g: sh.Geometry = sh.Point(cx, cy).buffer(r, quad_segs=16)
    elif shape in ("oval", "pill", "oblong", "stadium"):
        if w >= h:
            half = max(0.0, (w - h) / 2.0)
            seg = sh.LineString([(cx - half, cy), (cx + half, cy)])
            r = h / 2.0
        else:
            half = max(0.0, (h - w) / 2.0)
            seg = sh.LineString([(cx, cy - half), (cx, cy + half)])
            r = w / 2.0
        g = seg.buffer(max(1e-4, r), quad_segs=16)
        if abs(rot) > 1e-6:
            g = rotate(g, rot, origin=(cx, cy))
    else:
        g = sh.box(cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)
        if abs(rot) > 1e-6:
            g = rotate(g, rot, origin=(cx, cy))
    return g


def _connection_point_layers(pt: Mapping[str, Any], valid_layers: List[str]) -> List[str]:
    valid_set = set(valid_layers)
    if "layers" in pt and pt["layers"] is not None:
        raw = pt["layers"]
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
            raise ValueError(f"SRJ connection point `layers` must be a list of layer names, got {raw!r}")
        if not raw:
            raise ValueError(f"SRJ connection point `layers` must not be empty: {pt!r}")
        out: List[str] = []
        for ln in raw:
            kl = srj_layer_to_kicad(str(ln))
            if kl not in valid_set:
                raise ValueError(f"SRJ connection point layer {ln!r} is outside stackup {valid_layers}")
            if kl not in out:
                out.append(kl)
        return out
    if "layer" in pt and pt["layer"] is not None:
        raw_l = pt["layer"]
        if not isinstance(raw_l, str) or not raw_l.strip():
            raise ValueError(f"SRJ connection point `layer` must be a non-empty string, got {raw_l!r}")
        kl = srj_layer_to_kicad(raw_l)
        if kl not in valid_set:
            raise ValueError(f"SRJ connection point layer {raw_l!r} is outside stackup {valid_layers}")
        return [kl]
    return [valid_layers[0]]


def _collect_warnings(srj: Mapping[str, Any]) -> List[str]:
    warnings: List[str] = []
    if srj.get("differentialPairs"):
        warnings.append("differentialPairs length/gap coupling is not yet strictly enforced; routed as standard nets.")
    if srj.get("buses"):
        warnings.append("buses skew constraints are not yet strictly enforced; traceWidth/allowedLayers honored where mapped.")
    if srj.get("jumpers") or srj.get("allowJumpers"):
        warnings.append("jumpers are not emitted by slime's planar router.")
    if srj.get("allowBlindAndBuriedVias"):
        warnings.append("allowBlindAndBuriedVias requested; slime emits through-hole vias across the stackup.")
    return warnings


def _clearance_mm_from_srj(srj: Mapping[str, Any]) -> Tuple[float, float, float]:
    clr_candidates = [
        srj.get("defaultObstacleMargin"),
        srj.get("minTraceToPadEdgeClearance"),
        srj.get("minPadEdgeToPadEdgeClearance"),
        srj.get("minTraceToHoleEdgeClearance"),
    ]
    clr = max(
        [float(x) for x in clr_candidates if isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0],
        default=0.15,
    )
    edge = float(srj.get("minBoardEdgeClearance") or max(0.25, clr))
    hole = float(srj.get("minTraceToHoleEdgeClearance") or max(0.18, clr))
    return clr, edge, hole


def resolve_srj_route_config(
    srj: Mapping[str, Any],
    cfg: Optional[RouteConfig] = None,
) -> RouteConfig:
    """Resolve one effective `RouteConfig` incorporating per-connection SRJ trace widths and layer locks."""
    if not isinstance(srj, Mapping):
        raise ValueError("SRJ payload must be a JSON object")
    layer_names = _srj_stackup_layers(srj)
    valid_set = set(layer_names)
    min_trace_mm = max(0.05, float(srj.get("minTraceWidth") or 0.15))

    rc = RouteConfig.from_dict(cfg.to_dict()) if cfg is not None else RouteConfig()
    for ci, conn in enumerate(srj.get("connections") or ()):
        if not isinstance(conn, Mapping):
            continue
        cname = str(conn.get("name") or f"net_{ci}")
        tw = conn.get("traceWidth") or conn.get("minTraceWidth")
        if isinstance(tw, (int, float)) and not isinstance(tw, bool) and tw > 0:
            rc.target_widths_mm.setdefault(cname, max(min_trace_mm, float(tw)))
        allowed = conn.get("allowedLayers")
        if isinstance(allowed, Sequence) and not isinstance(allowed, (str, bytes)) and len(allowed) > 0:
            mapped = []
            for ln in allowed:
                kl = srj_layer_to_kicad(str(ln))
                if kl not in valid_set:
                    raise ValueError(f"SRJ connection {cname!r} allowedLayers entry {ln!r} is outside stackup {layer_names}")
                if kl not in mapped:
                    mapped.append(kl)
            if len(mapped) == 1:
                rc.layer_locked_nets.setdefault(cname, mapped[0])
    return rc


def _unpack_polygons(geom: sh.Geometry) -> List[sh.Geometry]:
    """Unpack a Polygon/MultiPolygon/GeometryCollection into individual non-empty Polygon parts."""
    if geom is None or geom.is_empty:
        return []
    gtype = geom.geom_type
    if gtype == "Polygon":
        return [geom]
    if gtype in ("MultiPolygon", "GeometryCollection"):
        out: List[sh.Geometry] = []
        for sub in geom.geoms:
            out.extend(_unpack_polygons(sub))
        return out
    return [geom]


def _ceil_um(val_mm: float) -> int:
    if val_mm <= 0.0:
        return 0
    return int(math.ceil(val_mm * 1000.0 - 1e-9))


def _verify_pour_connectivity(
    pads: Sequence[NeutralPadSpec],
    pours: Sequence[Tuple[sh.Geometry, List[str]]],
    *,
    existing_vias: Sequence[Tuple[float, float]] = (),
    via_od_mm: float = 0.5,
) -> bool:
    """Return True iff EVERY pad contacts a pour on a shared layer and all pads form ONE connected component.

    Creates one distinct graph node per `(layer_name, polygon_piece)` — NEVER one cross-layer node
    for a multi-layer pour. Layers join ONLY through real vertical copper (multi-layer/PTH pads or
    retained through-vias physically contacting both layers).
    """
    if not pads or not pours:
        return False

    layer_pours: List[Tuple[str, sh.Geometry]] = []
    for pg, players in pours:
        pieces = _unpack_polygons(pg)
        if not pieces:
            continue
        for ln in dict.fromkeys(players):
            for piece in pieces:
                layer_pours.append((ln, piece))
    if not layer_pours:
        return False

    n_pads = len(pads)
    n_lpours = len(layer_pours)
    n_vias = len(existing_vias)
    parent = list(range(n_pads + n_lpours + n_vias))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    eps = 1e-4
    pad_touches_pour = [False] * n_pads
    for i, pad in enumerate(pads):
        for q, (ln, piece) in enumerate(layer_pours):
            pad_g = pad.cu_polys_by_layer.get(ln)
            if pad_g is not None and not pad_g.is_empty and pad_g.distance(piece) <= eps:
                _union(i, n_pads + q)
                pad_touches_pour[i] = True

    if not all(pad_touches_pour):
        return False

    # Join overlapping pours ONLY on the SAME layer.
    for q1 in range(n_lpours):
        ln1, g1 = layer_pours[q1]
        for q2 in range(q1 + 1, n_lpours):
            ln2, g2 = layer_pours[q2]
            if ln1 == ln2 and g1.distance(g2) <= eps:
                _union(n_pads + q1, n_pads + q2)

    # Retained through-vias join every layer-pour and pad they physically touch.
    via_r = max(0.0, float(via_od_mm) / 2.0)
    via_base = n_pads + n_lpours
    for vi, (vx, vy) in enumerate(existing_vias):
        vpt = sh.Point(vx, vy)
        node_v = via_base + vi
        for q, (_ln, piece) in enumerate(layer_pours):
            if vpt.distance(piece) <= via_r + eps:
                _union(node_v, n_pads + q)
        for i, pad in enumerate(pads):
            for pad_g in pad.cu_polys_by_layer.values():
                if pad_g is not None and not pad_g.is_empty and vpt.distance(pad_g) <= via_r + eps:
                    _union(node_v, i)
                    break

    roots = {_find(i) for i in range(n_pads)}
    return len(roots) == 1


def _extract_srj_trace_segments(
    srj: Mapping[str, Any],
    valid_layers: Sequence[str],
    default_width_mm: float = 0.15,
) -> Tuple[List[Tuple[str, str, float, Tuple[float, float], Tuple[float, float]]], List[Tuple[str, float, float]]]:
    """Extract existing `(net, kicad_layer, width_mm, p0, p1)` tracks and `(net, x, y)` vias from `srj['traces']`."""
    tracks, vias, _dims = _extract_srj_trace_segments_with_dims(srj, valid_layers, default_width_mm=default_width_mm)
    return tracks, vias


def _extract_srj_trace_segments_with_dims(
    srj: Mapping[str, Any],
    valid_layers: Sequence[str],
    *,
    default_width_mm: float = 0.15,
    default_via_od_mm: float = 0.6,
    default_via_drill_mm: float = 0.3,
) -> Tuple[List[Tuple[str, str, float, Tuple[float, float], Tuple[float, float]]], List[Tuple[str, float, float]], List[Tuple[float, float]]]:
    """Extract `(tracks, vias, via_dims_mm)` from `srj['traces']` preserving per-via diameters."""
    valid_set = set(valid_layers)
    tracks: List[Tuple[str, str, float, Tuple[float, float], Tuple[float, float]]] = []
    vias: List[Tuple[str, float, float]] = []
    via_dims: List[Tuple[float, float]] = []
    conn_to_net: Dict[str, str] = {}
    for c in srj.get("connections") or ():
        if isinstance(c, Mapping) and c.get("name"):
            nm = str(c["name"])
            conn_to_net[nm] = nm
    for tr in srj.get("traces") or ():
        if not isinstance(tr, Mapping):
            continue
        raw_net = str(tr.get("connection_name") or tr.get("net") or "")
        net = conn_to_net.get(raw_net, raw_net)
        route = tr.get("route")
        if not isinstance(route, Sequence):
            continue
        prev_wire: Optional[Tuple[str, float, Tuple[float, float]]] = None
        for item in route:
            if not isinstance(item, Mapping):
                prev_wire = None
                continue
            rtype = str(item.get("route_type") or "").lower()
            if rtype == "wire":
                kl = srj_layer_to_kicad(str(item.get("layer") or ""))
                if kl not in valid_set:
                    prev_wire = None
                    continue
                pt = (float(item["x"]), float(item["y"]))
                w = float(item.get("width") or default_width_mm)
                if prev_wire is not None and prev_wire[0] == kl:
                    tracks.append((net, kl, min(prev_wire[1], w), prev_wire[2], pt))
                prev_wire = (kl, w, pt)
            elif rtype == "via":
                vias.append((net, float(item["x"]), float(item["y"])))
                raw_od = (
                    item.get("outer_diameter")
                    or item.get("outerDiameter")
                    or item.get("via_outer_diameter")
                    or item.get("via_diameter")
                    or item.get("diameter")
                )
                raw_dr = (
                    item.get("hole_diameter")
                    or item.get("holeDiameter")
                    or item.get("via_hole_diameter")
                    or item.get("drill_diameter")
                    or item.get("drill")
                )
                od = float(raw_od) if raw_od is not None else float(default_via_od_mm)
                dr = float(raw_dr) if raw_dr is not None else float(default_via_drill_mm)
                via_dims.append((od, dr))
                prev_wire = None
            else:
                prev_wire = None
    return tracks, vias, via_dims


def srj_traces_to_inmem_result(srj: Mapping[str, Any], eb: Any) -> InMemRouteResult:
    """Import pre-existing `srj['traces']` into an `InMemRouteResult` for DRC / validation."""
    default_w = eb.width_um[0] / 1000.0 if eb.width_um else 0.15
    default_od = eb.via_od_um / 1000.0
    default_dr = eb.via_drill_um / 1000.0
    raw_tracks, vias, via_dims = _extract_srj_trace_segments_with_dims(
        srj,
        eb.route_layers,
        default_width_mm=default_w,
        default_via_od_mm=default_od,
        default_via_drill_mm=default_dr,
    )
    layer_to_idx = {ln: i for i, ln in enumerate(eb.route_layers)}
    tracks = [
        (net, layer_to_idx[kl], w_mm, p0, p1)
        for net, kl, w_mm, p0, p1 in raw_tracks
        if kl in layer_to_idx
    ]
    res = InMemRouteResult(
        tracks=tracks,
        vias=vias,
        route_layers=list(eb.route_layers),
        via_od_mm=default_od,
        via_drill_mm=default_dr,
        converged=False,
        cancelled=False,
        iterations=0,
        remaining_conflicts=0,
    )
    if via_dims:
        res._via_dims_mm = via_dims  # type: ignore[attr-defined]
    return res


def srj_to_extracted_board(
    srj: Mapping[str, Any],
    cfg: Optional[RouteConfig] = None,
) -> Any:
    """Convert a `tscircuit` `SimpleRouteJson` dict into an `ExtractedBoard` with zero `pcbnew` import."""
    if not isinstance(srj, Mapping):
        raise ValueError("SRJ payload must be a JSON object")
    rc = resolve_srj_route_config(srj, cfg)
    layer_names = _srj_stackup_layers(srj)
    valid_set = set(layer_names)

    # Board polygon: prefer explicit outline, else bounds rectangle
    outline = srj.get("outline")
    board_poly: Optional[sh.Geometry] = None
    if isinstance(outline, Sequence) and len(outline) >= 3:
        pts = [(float(p["x"]), float(p["y"])) for p in outline]
        poly = sh.Polygon(pts)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if not poly.is_empty:
            board_poly = poly

    if board_poly is None:
        bounds = srj.get("bounds")
        if not isinstance(bounds, Mapping):
            raise ValueError("SRJ missing required `bounds` object")
        min_x = float(bounds["minX"])
        max_x = float(bounds["maxX"])
        min_y = float(bounds["minY"])
        max_y = float(bounds["maxY"])
        if not all(math.isfinite(v) for v in (min_x, max_x, min_y, max_y)) or max_x <= min_x or max_y <= min_y:
            raise ValueError(f"SRJ bounds invalid: {bounds!r}")
        board_poly = sh.box(min_x, min_y, max_x, max_y)

    min_trace_mm = max(0.05, float(srj.get("minTraceWidth") or 0.15))
    nominal_trace_mm = float(srj.get("nominalTraceWidth") or min_trace_mm)
    via_od_mm = max(0.2, float(srj.get("minViaPadDiameter") or max(0.5, min_trace_mm * 3.0)))
    via_drill_mm = max(0.1, float(srj.get("minViaHoleDiameter") or via_od_mm * 0.5))
    clr_mm, edge_clr_mm, hole_clr_mm = _clearance_mm_from_srj(srj)
    allow_via_in_pad = srj.get("allowViaInPad")

    # Map connection points to nets and build owner lookup
    pads: List[NeutralPadSpec] = []
    holes: List[sh.Geometry] = []
    keepouts: List[NeutralKeepoutSpec] = []
    locked_obs: List[NeutralObstacleSpec] = []
    via_exclude_extra: List[sh.Geometry] = []
    pours_by_net: Dict[str, List[Tuple[sh.Geometry, List[str]]]] = defaultdict(list)

    conn_names: Set[str] = set()
    point_owner_to_net: Dict[str, str] = {}
    for ci, conn in enumerate(srj.get("connections") or ()):
        if not isinstance(conn, Mapping):
            continue
        cname = str(conn.get("name") or f"net_{ci}")
        conn_names.add(cname)
        for pi, pt in enumerate(conn.get("pointsToConnect") or ()):
            if not isinstance(pt, Mapping):
                continue
            for id_key in ("pointId", "pcb_port_id"):
                val = pt.get(id_key)
                if val:
                    point_owner_to_net[str(val)] = cname
            px, py = float(pt["x"]), float(pt["y"])
            players = _connection_point_layers(pt, layer_names)
            pad_half = max(min_trace_mm * 0.65, 0.08)
            cu_by_layer = {ln: sh.box(px - pad_half, py - pad_half, px + pad_half, py + pad_half) for ln in players}
            pkey = str(pt.get("pointId") or pt.get("port_selector") or f"{cname}.P{pi}")
            ref, num = (pkey.split(".", 1) if "." in pkey else (cname, str(pi)))
            is_pth = len(players) > 1
            pads.append(
                NeutralPadSpec(
                    key=pkey,
                    ref=ref,
                    num=num,
                    net=cname,
                    xy_mm=(px, py),
                    layer_names=players,
                    cu_polys_by_layer=cu_by_layer,
                    is_pth=is_pth,
                    clearance_mm=clr_mm,
                )
            )
            if allow_via_in_pad is False and not is_pth:
                via_exclude_extra.extend(cu_by_layer.values())

    # Map obstacles (connected pads, non-plated holes, copper pours, generic barriers)
    for oi, obs in enumerate(srj.get("obstacles") or ()):
        if not isinstance(obs, Mapping):
            continue
        og = _obstacle_geom(obs)
        if og.is_empty:
            continue
        raw_layers = obs.get("layers")
        if raw_layers is not None and isinstance(raw_layers, Sequence) and not isinstance(raw_layers, (str, bytes)) and len(raw_layers) > 0:
            olayers_unsorted: List[str] = []
            for ln in raw_layers:
                kl = srj_layer_to_kicad(str(ln))
                if kl not in valid_set:
                    raise ValueError(f"SRJ obstacle {oi} layer {ln!r} is outside stackup {layer_names}")
                if kl not in olayers_unsorted:
                    olayers_unsorted.append(kl)
            olayers = sorted(olayers_unsorted, key=layer_stack_sort_key)
        else:
            olayers = list(layer_names)

        connected = [str(x) for x in (obs.get("connectedTo") or ())]
        if obs.get("isNonPlatedHole"):
            holes.append(og)
            continue
        # Match obstacle owner to a connection net when connectedTo references a connection/pointId
        matched_net = ""
        for cid in connected:
            if cid in conn_names:
                matched_net = cid
                break
            if cid in point_owner_to_net:
                matched_net = point_owner_to_net[cid]
                break
        if obs.get("isCopperPour"):
            if matched_net:
                # Preserve copper pour geometry as a net-aware obstacle for foreign nets,
                # and verify actual layer-aware polygon connectivity before skipping net routing!
                locked_obs.append(
                    NeutralObstacleSpec(
                        geom=og,
                        layer_names=olayers,
                        net=matched_net,
                        blocks_vias=True,
                        clearance_mm=clr_mm,
                    )
                )
                pours_by_net[matched_net].append((og, olayers))
            else:
                keepouts.append(NeutralKeepoutSpec(poly=og, layer_names=olayers, block_tracks=True, block_vias=True))
            continue
        if matched_net:
            center = obs.get("center") or {"x": og.centroid.x, "y": og.centroid.y}
            is_pth_obs = len(olayers) > 1
            pads.append(
                NeutralPadSpec(
                    key=str(obs.get("obstacleId") or f"OBS_{oi}"),
                    ref=str(obs.get("componentId") or f"OBS_{oi}"),
                    num=str(oi),
                    net=matched_net,
                    xy_mm=(float(center["x"]), float(center["y"])),
                    layer_names=olayers,
                    cu_polys_by_layer={ln: og for ln in olayers},
                    is_pth=is_pth_obs,
                    clearance_mm=clr_mm,
                )
            )
            if allow_via_in_pad is False and not is_pth_obs:
                via_exclude_extra.append(og)
        else:
            # Unowned obstacles ALWAYS block vias regardless of allowViaInPad.
            locked_obs.append(
                NeutralObstacleSpec(
                    geom=og,
                    layer_names=olayers,
                    net="",
                    blocks_vias=True,
                    clearance_mm=clr_mm,
                )
            )

    # Lock pre-existing SRJ traces when lock_existing_copper is requested
    ex_vias_by_net: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    if rc.lock_existing_copper and srj.get("traces"):
        ex_tracks, ex_vias = _extract_srj_trace_segments(srj, layer_names, default_width_mm=min_trace_mm)
        for net, kl, w_mm, p0, p1 in ex_tracks:
            if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) >= 1e-6:
                locked_obs.append(
                    NeutralObstacleSpec(
                        geom=sh.LineString([p0, p1]).buffer(max(0.01, w_mm / 2.0), quad_segs=8),
                        layer_names=[kl],
                        net=net,
                        blocks_vias=True,
                        clearance_mm=clr_mm,
                    )
                )
        for net, vx, vy in ex_vias:
            ex_vias_by_net[net].append((vx, vy))
            locked_obs.append(
                NeutralObstacleSpec(
                    geom=sh.Point(vx, vy).buffer(via_od_mm / 2.0, quad_segs=12),
                    layer_names=list(layer_names),
                    net=net,
                    blocks_vias=True,
                    clearance_mm=clr_mm,
                )
            )

    # Only mark a net in pour_nets when its copper pours ACTUALLY establish layer-aware
    # polygon connectivity across ALL of that net's pads! Never suppress disconnected GND routing.
    pour_nets: Set[str] = set()
    pour_geoms: Dict[str, List[Tuple[str, sh.Geometry]]] = {}
    pads_by_net: Dict[str, List[NeutralPadSpec]] = defaultdict(list)
    for p in pads:
        if p.net:
            pads_by_net[p.net].append(p)
    for net_name, net_pours in pours_by_net.items():
        lp_entries: List[Tuple[str, sh.Geometry]] = []
        for pg, players in net_pours:
            for piece in _unpack_polygons(pg):
                for ln in dict.fromkeys(players):
                    lp_entries.append((ln, piece))
        if lp_entries:
            pour_geoms[net_name] = lp_entries
        if _verify_pour_connectivity(
            pads_by_net.get(net_name, ()),
            net_pours,
            existing_vias=ex_vias_by_net.get(net_name, ()),
            via_od_mm=via_od_mm,
        ):
            pour_nets.add(net_name)

    min_w_um = max(50, _ceil_um(min_trace_mm))
    nom_w_um = max(min_w_um, _ceil_um(nominal_trace_mm))
    width_set = {min_w_um, nom_w_um, max(nom_w_um, 200), max(nom_w_um, 300), max(nom_w_um, 450)}
    for tw in rc.target_widths_mm.values():
        width_set.add(max(min_w_um, _ceil_um(float(tw))))
    width_um = sorted(width_set)

    spec = NeutralBoardSpec(
        source_path=Path("inline.srj.json"),
        board_poly=board_poly,
        layer_names=layer_names,
        pads=pads,
        holes=holes,
        keepouts=keepouts,
        locked_obstacles=locked_obs,
        via_exclude_extra=via_exclude_extra,
        pour_nets=pour_nets,
        pour_geoms=pour_geoms,
        min_track_um=min_w_um,
        clearance_um=max(50, _ceil_um(clr_mm)),
        via_od_um=max(150, _ceil_um(via_od_mm)),
        via_drill_um=max(75, _ceil_um(via_drill_mm)),
        hole_clr_um=max(100, _ceil_um(hole_clr_mm)),
        edge_clr_um=max(100, _ceil_um(edge_clr_mm)),
        width_um=width_um,
    )
    return build_extracted_board(spec, rc)


def result_to_srj_traces(
    result: InMemRouteResult,
    *,
    tol_mm: float = 1e-3,
) -> List[Dict[str, Any]]:
    """Convert `InMemRouteResult` into topology-faithful `tscircuit` `SimplifiedPcbTrace[]`.

    Builds a per-net `(point_id, layer)` adjacency graph where vias act as explicit interlayer
    transition edges, decomposing walks and T-branches cleanly with zero layer or position teleports.
    """
    tol = max(float(tol_mm), 1e-6)
    inv_tol = 1.0 / tol

    def _bucket(pt: Tuple[float, float]) -> Tuple[int, int]:
        return (round(pt[0] * inv_tol), round(pt[1] * inv_tol))

    def _srj_layer_sort_key(s_layer: str) -> Tuple[int, int, str]:
        k0, k1 = layer_stack_sort_key(srj_layer_to_kicad(s_layer))
        return (k0, k1, s_layer)

    tracks_by_net: Dict[str, List[Tuple[str, float, Tuple[float, float], Tuple[float, float]]]] = defaultdict(list)
    for net, li, w_mm, p0, p1 in result.tracks:
        if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 1e-6:
            continue
        k_layer = result.route_layers[li] if li < len(result.route_layers) else f"L{li}"
        s_layer = kicad_layer_to_srj(k_layer)
        tracks_by_net[net].append((s_layer, round(float(w_mm), 6), (float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1]))))

    vias_by_net: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    for net, vx, vy in result.vias:
        vias_by_net[net].append((float(vx), float(vy)))

    traces: List[Dict[str, Any]] = []
    all_nets = sorted(set(tracks_by_net.keys()) | set(vias_by_net.keys()))
    default_from = kicad_layer_to_srj(result.route_layers[0]) if result.route_layers else "top"
    default_to = kicad_layer_to_srj(result.route_layers[-1]) if result.route_layers else "bottom"
    via_diam = round(float(result.via_od_mm), 6)
    via_drill = round(float(result.via_drill_mm), 6)

    for ni, net in enumerate(all_nets):
        net_segs = tracks_by_net.get(net, [])
        net_vias = vias_by_net.get(net, [])

        # Canonicalize 2D points within `tol` (anchoring on vias first so wire & via coords align exactly)
        pts_xy: List[Tuple[float, float]] = []
        pt_buckets: Dict[Tuple[int, int], List[int]] = defaultdict(list)

        def _intern_pt(x: float, y: float) -> int:
            bx, by = _bucket((x, y))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for pid in pt_buckets.get((bx + dx, by + dy), ()):
                        px, py = pts_xy[pid]
                        if math.hypot(px - x, py - y) <= tol:
                            return pid
            pid = len(pts_xy)
            pts_xy.append((round(x, 6), round(y, 6)))
            pt_buckets[(bx, by)].append(pid)
            return pid

        via_pids: List[int] = [_intern_pt(vx, vy) for vx, vy in net_vias]
        vias_at_pid: Dict[int, List[int]] = defaultdict(list)
        for v_idx, vpid in enumerate(via_pids):
            vias_at_pid[vpid].append(v_idx)

        edges: List[Tuple[int, int, str, float]] = []
        adj: Dict[Tuple[int, str], List[int]] = defaultdict(list)
        layers_at_pid: Dict[int, Set[str]] = defaultdict(set)
        for s_layer, w_mm, p0, p1 in net_segs:
            pa = _intern_pt(p0[0], p0[1])
            pb = _intern_pt(p1[0], p1[1])
            if pa == pb:
                continue
            e_idx = len(edges)
            edges.append((pa, pb, s_layer, w_mm))
            adj[(pa, s_layer)].append(e_idx)
            adj[(pb, s_layer)].append(e_idx)
            layers_at_pid[pa].add(s_layer)
            layers_at_pid[pb].add(s_layer)

        edge_used = [False] * len(edges)
        via_used = [False] * len(via_pids)

        def _unused_edges(pid: int, layer: str) -> List[int]:
            return [ei for ei in adj.get((pid, layer), ()) if not edge_used[ei]]

        def _unused_via_at(pid: int) -> Optional[int]:
            for v_idx in vias_at_pid.get(pid, ()):
                if not via_used[v_idx]:
                    return v_idx
            return None

        def _has_cross_layer_unused(pid: int, layer: str) -> bool:
            if _unused_via_at(pid) is None:
                return False
            for other_l in layers_at_pid.get(pid, ()):
                if other_l != layer and _unused_edges(pid, other_l):
                    return True
            return False

        def _unit_dir(pa: int, pb: int) -> Tuple[float, float]:
            dx = pts_xy[pb][0] - pts_xy[pa][0]
            dy = pts_xy[pb][1] - pts_xy[pa][1]
            mag = math.hypot(dx, dy)
            return (dx / mag, dy / mag) if mag > 1e-9 else (0.0, 0.0)

        def _wire_entry(pid: int, w: float, layer: str) -> Dict[str, Any]:
            x, y = pts_xy[pid]
            return {
                "route_type": "wire",
                "x": x,
                "y": y,
                "width": w,
                "layer": layer,
            }

        def _via_entry(pid: int, from_l: str, to_l: str) -> Dict[str, Any]:
            x, y = pts_xy[pid]
            return {
                "route_type": "via",
                "x": x,
                "y": y,
                "from_layer": from_l,
                "to_layer": to_l,
                "via_diameter": via_diam,
                "via_hole_diameter": via_drill,
            }

        branch_idx = 0

        def _emit_trace(route_entries: List[Dict[str, Any]]) -> None:
            nonlocal branch_idx
            if not route_entries:
                return
            tid = f"pcb_trace_{ni}_{net}" if branch_idx == 0 else f"pcb_trace_{ni}_{net}_{branch_idx}"
            branch_idx += 1
            traces.append(
                {
                    "type": "pcb_trace",
                    "pcb_trace_id": tid,
                    "connection_name": net,
                    "route": route_entries,
                }
            )

        # Decompose all wire edges (and interconnecting vias) into maximal teleport-free walks.
        while True:
            active_verts: List[Tuple[int, str, int, bool]] = []
            for (pid, layer), elist in adj.items():
                deg = sum(1 for ei in elist if not edge_used[ei])
                if deg > 0:
                    active_verts.append((pid, layer, deg, _has_cross_layer_unused(pid, layer)))
            if not active_verts:
                break

            # Prefer true terminal endpoints (deg == 1 and not an active via-bridge), then odd-degree junctions, then cycles.
            def _start_key(item: Tuple[int, str, int, bool]) -> Tuple[int, Tuple[int, int, str], float, float]:
                pid, layer, deg, has_via_bridge = item
                if deg == 1 and not has_via_bridge:
                    prio = 0
                elif deg == 1:
                    prio = 1
                elif deg % 2 == 1:
                    prio = 2
                else:
                    prio = 3
                x, y = pts_xy[pid]
                return (prio, _srj_layer_sort_key(layer), x, y)

            start_pid, cur_layer, _, _ = min(active_verts, key=_start_key)
            first_candidates = _unused_edges(start_pid, cur_layer)
            e0 = first_candidates[0]
            edge_used[e0] = True
            pa0, pb0, _, cur_w = edges[e0]
            next_pid = pb0 if pa0 == start_pid else pa0

            route_entries: List[Dict[str, Any]] = [
                _wire_entry(start_pid, cur_w, cur_layer),
                _wire_entry(next_pid, cur_w, cur_layer),
            ]
            prev_dir = _unit_dir(start_pid, next_pid)
            cur_pid = next_pid

            while True:
                # 1. Continue on same layer with same width (prefer collinear continuation at junctions).
                same_layer_cands = [
                    ei for ei in _unused_edges(cur_pid, cur_layer) if abs(edges[ei][3] - cur_w) <= 1e-6
                ]
                if same_layer_cands:
                    def _cand_score(ei: int) -> Tuple[float, int]:
                        ea, eb, _, _ = edges[ei]
                        npid = eb if ea == cur_pid else ea
                        d = _unit_dir(cur_pid, npid)
                        dot = prev_dir[0] * d[0] + prev_dir[1] * d[1]
                        return (-dot, ei)

                    best_e = min(same_layer_cands, key=_cand_score)
                    edge_used[best_e] = True
                    ea, eb, _, _ = edges[best_e]
                    npid = eb if ea == cur_pid else ea
                    route_entries.append(_wire_entry(npid, cur_w, cur_layer))
                    prev_dir = _unit_dir(cur_pid, npid)
                    cur_pid = npid
                    continue

                # 2. Cross an unused via at cur_pid onto another layer that has an unused wire edge.
                v_idx = _unused_via_at(cur_pid)
                if v_idx is not None:
                    other_layers = sorted(
                        (
                            ol
                            for ol in layers_at_pid.get(cur_pid, ())
                            if ol != cur_layer and _unused_edges(cur_pid, ol)
                        ),
                        key=_srj_layer_sort_key,
                    )
                    if other_layers:
                        next_layer = other_layers[0]
                        next_e = _unused_edges(cur_pid, next_layer)[0]
                        via_used[v_idx] = True
                        edge_used[next_e] = True
                        ea, eb, _, next_w = edges[next_e]
                        npid = eb if ea == cur_pid else ea
                        route_entries.append(_via_entry(cur_pid, cur_layer, next_layer))
                        route_entries.append(_wire_entry(cur_pid, next_w, next_layer))
                        route_entries.append(_wire_entry(npid, next_w, next_layer))
                        prev_dir = _unit_dir(cur_pid, npid)
                        cur_pid = npid
                        cur_layer = next_layer
                        cur_w = next_w
                        continue
                break

            _emit_trace(route_entries)

        # Emit any remaining standalone vias (stitching / plane-drop vias not traversed during wire walks).
        for v_idx, vpid in enumerate(via_pids):
            if via_used[v_idx]:
                continue
            via_used[v_idx] = True
            inc = sorted(layers_at_pid.get(vpid, ()), key=_srj_layer_sort_key)
            from_l = inc[0] if len(inc) >= 1 else default_from
            to_l = inc[1] if len(inc) >= 2 else (default_to if default_to != from_l else default_from)
            _emit_trace([_via_entry(vpid, from_l, to_l)])

    return traces


def merge_retained_srj_traces(
    srj: Mapping[str, Any],
    new_traces: Sequence[Dict[str, Any]],
    *,
    lock_existing_copper: bool,
) -> List[Dict[str, Any]]:
    """Retain existing input `srj['traces']` alongside newly routed traces when `lock_existing_copper=True`."""
    if not lock_existing_copper:
        return list(new_traces)
    raw_existing = srj.get("traces")
    if not isinstance(raw_existing, Sequence) or isinstance(raw_existing, (str, bytes)) or not raw_existing:
        return list(new_traces)

    merged: List[Dict[str, Any]] = []
    used_ids: Set[str] = set()
    for item in raw_existing:
        if not isinstance(item, Mapping):
            continue
        cloned = copy.deepcopy(dict(item))
        tid = str(cloned.get("pcb_trace_id") or "")
        if tid:
            used_ids.add(tid)
        merged.append(cloned)

    for idx, tr in enumerate(new_traces):
        cloned = copy.deepcopy(dict(tr))
        tid = str(cloned.get("pcb_trace_id") or f"pcb_trace_new_{idx}")
        if tid in used_ids:
            suffix = 1
            while f"{tid}_new_{suffix}" in used_ids:
                suffix += 1
            tid = f"{tid}_new_{suffix}"
            cloned["pcb_trace_id"] = tid
        used_ids.add(tid)
        merged.append(cloned)
    return merged


def route_srj(
    srj: Mapping[str, Any],
    cfg: Optional[RouteConfig] = None,
    *,
    on_progress=None,
    cancel_event=None,
) -> Dict[str, Any]:
    """Route a `SimpleRouteJson` dict through `route_inmem()` and emit SRJ + `SimplifiedPcbTrace[]`."""
    warnings = _collect_warnings(srj)
    eff_cfg = resolve_srj_route_config(srj, cfg)
    eb = srj_to_extracted_board(srj, eff_cfg)
    result = call_route_inmem(eb, eff_cfg, on_progress=on_progress, cancel_event=cancel_event)
    traces = merge_retained_srj_traces(
        srj,
        result_to_srj_traces(result),
        lock_existing_copper=bool(eff_cfg.lock_existing_copper),
    )
    out_srj = dict(srj)
    out_srj["traces"] = traces
    return {
        "output_simple_route_json": out_srj,
        "output_traces": traces,
        "stats": {
            "converged": result.converged,
            "cancelled": result.cancelled,
            "iterations": result.iterations,
            "remaining_conflicts": result.remaining_conflicts,
            "track_count": len(result.tracks),
            "via_count": len(result.vias),
            "unrouted_net_failures": [f.to_dict() for f in result.unrouted_net_failures],
            "timing_seconds": dict(result.timing_seconds),
            "warnings": warnings,
        },
    }
