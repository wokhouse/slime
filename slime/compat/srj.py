"""`tscircuit` `SimpleRouteJson` (`srj-types.ts`) adapter for `slime.route.solver.route_inmem()`."""
from __future__ import annotations

from collections import defaultdict, deque
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import shapely as sh
from shapely.affinity import rotate

from slime.compat._board_builder import (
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
    count = int(srj.get("layerCount") or 2)
    if count <= 1:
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
    if "layers" in pt and isinstance(pt["layers"], Sequence) and not isinstance(pt["layers"], (str, bytes)):
        out = [srj_layer_to_kicad(str(ln)) for ln in pt["layers"]]
        return [ln for ln in out if ln in valid_layers] or [valid_layers[0]]
    if "layer" in pt and isinstance(pt["layer"], str):
        kl = srj_layer_to_kicad(pt["layer"])
        return [kl] if kl in valid_layers else [valid_layers[0]]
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
    clr = max([float(x) for x in clr_candidates if isinstance(x, (int, float)) and x > 0], default=0.15)
    edge = float(srj.get("minBoardEdgeClearance") or max(0.25, clr))
    hole = float(srj.get("minTraceToHoleEdgeClearance") or max(0.18, clr))
    return clr, edge, hole


def srj_to_extracted_board(
    srj: Mapping[str, Any],
    cfg: Optional[RouteConfig] = None,
) -> Any:
    """Convert a `tscircuit` `SimpleRouteJson` dict into an `ExtractedBoard` with zero `pcbnew` import."""
    if not isinstance(srj, Mapping):
        raise ValueError("SRJ payload must be a JSON object")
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
        if max_x <= min_x or max_y <= min_y:
            raise ValueError(f"SRJ bounds invalid: {bounds!r}")
        board_poly = sh.box(min_x, min_y, max_x, max_y)

    min_trace_mm = max(0.05, float(srj.get("minTraceWidth") or 0.15))
    nominal_trace_mm = float(srj.get("nominalTraceWidth") or min_trace_mm)
    via_od_mm = max(0.2, float(srj.get("minViaPadDiameter") or max(0.5, min_trace_mm * 3.0)))
    via_drill_mm = max(0.1, float(srj.get("minViaHoleDiameter") or via_od_mm * 0.5))
    clr_mm, edge_clr_mm, hole_clr_mm = _clearance_mm_from_srj(srj)

    # Map connection points to nets and build owner lookup
    pads: List[NeutralPadSpec] = []
    holes: List[sh.Geometry] = []
    keepouts: List[NeutralKeepoutSpec] = []
    locked_obs: List[NeutralObstacleSpec] = []
    pour_nets: set[str] = set()

    conn_names: set[str] = set()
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
            pads.append(
                NeutralPadSpec(
                    key=pkey,
                    ref=ref,
                    num=num,
                    net=cname,
                    xy_mm=(px, py),
                    layer_names=players,
                    cu_polys_by_layer=cu_by_layer,
                    is_pth=len(players) > 1,
                    clearance_mm=clr_mm,
                )
            )

    # Map obstacles (connected pads, non-plated holes, copper pours, generic barriers)
    for oi, obs in enumerate(srj.get("obstacles") or ()):
        if not isinstance(obs, Mapping):
            continue
        og = _obstacle_geom(obs)
        if og.is_empty:
            continue
        raw_layers = obs.get("layers") or []
        olayers = sorted(
            [srj_layer_to_kicad(str(ln)) for ln in raw_layers if srj_layer_to_kicad(str(ln)) in valid_set],
            key=layer_stack_sort_key,
        ) or list(layer_names)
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
                pour_nets.add(matched_net)
            else:
                keepouts.append(NeutralKeepoutSpec(poly=og, layer_names=olayers, block_tracks=True, block_vias=True))
            continue
        if matched_net:
            center = obs.get("center") or {"x": og.centroid.x, "y": og.centroid.y}
            pads.append(
                NeutralPadSpec(
                    key=str(obs.get("obstacleId") or f"OBS_{oi}"),
                    ref=str(obs.get("componentId") or f"OBS_{oi}"),
                    num=str(oi),
                    net=matched_net,
                    xy_mm=(float(center["x"]), float(center["y"])),
                    layer_names=olayers,
                    cu_polys_by_layer={ln: og for ln in olayers},
                    is_pth=len(olayers) > 1,
                    clearance_mm=clr_mm,
                )
            )
        else:
            locked_obs.append(
                NeutralObstacleSpec(
                    geom=og,
                    layer_names=olayers,
                    net="",
                    blocks_vias=not bool(srj.get("allowViaInPad")),
                    clearance_mm=clr_mm,
                )
            )

    min_w_um = max(50, round(min_trace_mm * 1000.0))
    nom_w_um = max(min_w_um, round(nominal_trace_mm * 1000.0))
    width_um = sorted({min_w_um, nom_w_um, max(nom_w_um, 200), max(nom_w_um, 300), max(nom_w_um, 450)})

    spec = NeutralBoardSpec(
        source_path=Path("inline.srj.json"),
        board_poly=board_poly,
        layer_names=layer_names,
        pads=pads,
        holes=holes,
        keepouts=keepouts,
        locked_obstacles=locked_obs,
        pour_nets=pour_nets,
        min_track_um=min_w_um,
        clearance_um=max(50, round(clr_mm * 1000.0)),
        via_od_um=max(150, round(via_od_mm * 1000.0)),
        via_drill_um=max(75, round(via_drill_mm * 1000.0)),
        hole_clr_um=max(100, round(hole_clr_mm * 1000.0)),
        edge_clr_um=max(100, round(edge_clr_mm * 1000.0)),
        width_um=width_um,
    )
    return build_extracted_board(spec, cfg)


def result_to_srj_traces(
    result: InMemRouteResult,
    *,
    tol_mm: float = 1e-3,
) -> List[Dict[str, Any]]:
    """Convert `InMemRouteResult` into `tscircuit` `SimplifiedPcbTrace[]` in O(N) time."""
    inv_tol = 1.0 / max(tol_mm, 1e-6)

    def _bucket(pt: Tuple[float, float]) -> Tuple[int, int]:
        return (round(pt[0] * inv_tol), round(pt[1] * inv_tol))

    tracks_by_net: Dict[str, List[Tuple[str, float, Tuple[float, float], Tuple[float, float]]]] = defaultdict(list)
    endpoint_layers: Dict[Tuple[str, Tuple[int, int]], List[str]] = defaultdict(list)
    for net, li, w_mm, p0, p1 in result.tracks:
        k_layer = result.route_layers[li] if li < len(result.route_layers) else f"L{li}"
        s_layer = kicad_layer_to_srj(k_layer)
        tracks_by_net[net].append((s_layer, float(w_mm), p0, p1))
        for ep in (p0, p1):
            el = endpoint_layers[(net, _bucket(ep))]
            if s_layer not in el:
                el.append(s_layer)

    vias_by_net: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    for net, vx, vy in result.vias:
        vias_by_net[net].append((float(vx), float(vy)))

    def _layers_at(net: str, x: float, y: float) -> List[str]:
        bx, by = _bucket((x, y))
        found: List[str] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for sl in endpoint_layers.get((net, (bx + dx, by + dy)), ()):
                    if sl not in found:
                        found.append(sl)
        return found

    traces: List[Dict[str, Any]] = []
    all_nets = sorted(set(tracks_by_net.keys()) | set(vias_by_net.keys()))
    default_from = kicad_layer_to_srj(result.route_layers[0]) if result.route_layers else "top"
    default_to = kicad_layer_to_srj(result.route_layers[-1]) if result.route_layers else "bottom"

    for ni, net in enumerate(all_nets):
        route_entries: List[Dict[str, Any]] = []
        # Group wires into contiguous chains per layer in O(N) via endpoint hash
        by_layer: Dict[str, List[Tuple[float, Tuple[float, float], Tuple[float, float]]]] = defaultdict(list)
        for s_layer, w_mm, p0, p1 in tracks_by_net.get(net, ()):
            by_layer[s_layer].append((w_mm, p0, p1))

        for s_layer, segs in sorted(by_layer.items()):
            adj: Dict[Tuple[int, int], List[int]] = defaultdict(list)
            for idx, (_w, a, b) in enumerate(segs):
                adj[_bucket(a)].append(idx)
                adj[_bucket(b)].append(idx)
            used = [False] * len(segs)

            def _take(pt: Tuple[float, float]) -> Optional[Tuple[float, float, float]]:
                bx, by = _bucket(pt)
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for idx in adj.get((bx + dx, by + dy), ()):
                            if used[idx]:
                                continue
                            w_i, a, b = segs[idx]
                            if math.hypot(a[0] - pt[0], a[1] - pt[1]) <= tol_mm:
                                used[idx] = True
                                return (b[0], b[1], w_i)
                            if math.hypot(b[0] - pt[0], b[1] - pt[1]) <= tol_mm:
                                used[idx] = True
                                return (a[0], a[1], w_i)
                return None

            for start_idx, (w0, a, b) in enumerate(segs):
                if used[start_idx]:
                    continue
                used[start_idx] = True
                chain: deque[Tuple[float, float, float]] = deque(((a[0], a[1], w0), (b[0], b[1], w0)))
                while True:
                    nxt = _take((chain[-1][0], chain[-1][1]))
                    if nxt is None:
                        break
                    chain.append(nxt)
                while True:
                    prv = _take((chain[0][0], chain[0][1]))
                    if prv is None:
                        break
                    chain.appendleft(prv)
                for x, y, w in chain:
                    route_entries.append(
                        {
                            "route_type": "wire",
                            "x": round(x, 6),
                            "y": round(y, 6),
                            "width": round(w, 6),
                            "layer": s_layer,
                        }
                    )

        for vx, vy in vias_by_net.get(net, ()):
            vlayers = _layers_at(net, vx, vy)
            from_l = vlayers[0] if len(vlayers) >= 1 else default_from
            to_l = vlayers[1] if len(vlayers) >= 2 else (default_to if default_to != from_l else default_from)
            route_entries.append(
                {
                    "route_type": "via",
                    "x": round(vx, 6),
                    "y": round(vy, 6),
                    "from_layer": from_l,
                    "to_layer": to_l,
                    "via_diameter": round(result.via_od_mm, 6),
                    "via_hole_diameter": round(result.via_drill_mm, 6),
                }
            )

        traces.append(
            {
                "type": "pcb_trace",
                "pcb_trace_id": f"pcb_trace_{ni}_{net}",
                "connection_name": net,
                "route": route_entries,
            }
        )
    return traces


def route_srj(
    srj: Mapping[str, Any],
    cfg: Optional[RouteConfig] = None,
    *,
    on_progress=None,
    cancel_event=None,
) -> Dict[str, Any]:
    """Route a `SimpleRouteJson` dict through `route_inmem()` and emit SRJ + `SimplifiedPcbTrace[]`."""
    warnings = _collect_warnings(srj)
    eb = srj_to_extracted_board(srj, cfg)
    result = call_route_inmem(eb, cfg, on_progress=on_progress, cancel_event=cancel_event)
    traces = result_to_srj_traces(result)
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
