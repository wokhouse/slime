"""Comprehensive post-route electrical, ground-plane, and JLCPCB DFM quality auditor."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
import json
import math
from pathlib import Path
import re
import tempfile
from typing import Any

import shapely as sh

from slime._kicad import pcbnew, run_kicad_drc, shape_poly_set_to_shapely
from slime.config import NM
from slime.nets import classify_part_role, is_ground_net, is_power_net
from slime.route.straighten import audit_octilinear_angles

_REF_PREFIX_RE = re.compile(r"^([A-Za-z]+)")


def _resolve_pcb_file(path: str | Path) -> Path:
    p = Path(path).resolve(strict=True)
    if p.is_dir():
        pcbs = sorted(p.glob("*.kicad_pcb"))
        if len(pcbs) != 1:
            raise ValueError(f"expected 1 .kicad_pcb in {p}, found {len(pcbs)}")
        return pcbs[0]
    if p.suffix != ".kicad_pcb":
        raise ValueError(f"expected a .kicad_pcb file or KiCad project directory, got {p}")
    return p


def _ref_prefix(ref: str) -> str:
    m = _REF_PREFIX_RE.match((ref or "").strip())
    return m.group(1).upper() if m else ""


def _unpack_polygons(geom: sh.Geometry) -> list[sh.Polygon]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, sh.Polygon):
        return [geom] if geom.area > 0 else []
    if isinstance(geom, (sh.MultiPolygon, sh.GeometryCollection)):
        out: list[sh.Polygon] = []
        for sub in geom.geoms:
            out.extend(_unpack_polygons(sub))
        return out
    return []


def _stack_order(item: tuple[int, str]) -> tuple[int, int]:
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


def _read_pro_rules(pcb_path: Path) -> dict[str, float]:
    pro_path = pcb_path.with_suffix(".kicad_pro")
    if not pro_path.is_file():
        return {}
    try:
        data = json.loads(pro_path.read_text(encoding="utf-8"))
        rules = data.get("board", {}).get("design_settings", {}).get("rules", {})
        if not isinstance(rules, dict):
            return {}
        return {
            k: float(v)
            for k, v in rules.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
        }
    except (OSError, json.JSONDecodeError, ValueError):
        return {}


def _summarize_drc_dict(dr: Any, *, expected_board_name: str | None = None) -> dict[str, Any]:
    if not isinstance(dr, Mapping):
        raise ValueError(f"Invalid KiCad DRC JSON: expected a JSON object, got {type(dr).__name__}")
    for key in ("violations", "unconnected_items", "schematic_parity"):
        if key not in dr or not isinstance(dr[key], list):
            raise ValueError(
                f"Invalid KiCad DRC JSON: missing list-typed {key!r} field (pass a kicad-cli DRC JSON report)"
            )
    ignored = dr.get("ignored_checks", [])
    if not isinstance(ignored, list):
        raise ValueError("Invalid KiCad DRC JSON: 'ignored_checks' must be a list when present")
    src_field = dr.get("source")
    if src_field is not None:
        if not isinstance(src_field, str) or not src_field.strip():
            raise ValueError(f"Invalid KiCad DRC JSON 'source' field: {src_field!r}")
        if expected_board_name is not None and Path(src_field).name != expected_board_name:
            raise ValueError(
                f"KiCad DRC JSON source {src_field!r} does not match audited board {expected_board_name!r}"
            )
    viols = dr["violations"]
    for idx, v in enumerate(viols):
        if not isinstance(v, Mapping):
            raise ValueError(f"Invalid KiCad DRC JSON: violations[{idx}] must be an object")
    vtypes = Counter(str(v.get("type", "")) for v in viols)
    return {
        "violations": len(viols),
        "unconnected": len(dr["unconnected_items"]),
        "schematic_parity": len(dr["schematic_parity"]),
        "ignored": len(ignored),
        "violation_types": dict(sorted(vtypes.items())),
    }


def _collect_silk_metrics(k: Any, board: Any) -> tuple[float | None, float | None, int, int]:
    """Return `(min_height_mm, min_stroke_mm, text_count, nonzero_angle_count)` across visible silk text."""
    min_h: float | None = None
    min_t: float | None = None
    count = 0
    nonzero = 0

    def _inspect_text(item: Any) -> None:
        nonlocal min_h, min_t, count, nonzero
        if item is None or not item.IsVisible():
            return
        if not item.GetText().strip():
            return
        ln = board.GetLayerName(item.GetLayer())
        if ln not in ("F.Silkscreen", "B.Silkscreen"):
            return
        count += 1
        sz = item.GetTextSize()
        h_mm = min(sz.x, sz.y) / NM if (sz.x > 0 and sz.y > 0) else max(sz.x, sz.y) / NM
        t_mm = item.GetTextThickness() / NM
        if min_h is None or h_mm < min_h:
            min_h = h_mm
        if min_t is None or t_mm < min_t:
            min_t = t_mm
        ang = abs(math.remainder(float(item.GetTextAngleDegrees()), 360.0))
        if ang > 0.05:
            nonzero += 1

    text_types = tuple(getattr(k, attr) for attr in ("PCB_TEXT_T", "PCB_TEXTBOX_T") if hasattr(k, attr))
    for drw in board.GetDrawings():
        if drw.Type() == k.PCB_TEXT_T:
            _inspect_text(k.Cast_to_PCB_TEXT(drw))
        elif hasattr(k, "PCB_TEXTBOX_T") and drw.Type() == k.PCB_TEXTBOX_T:
            _inspect_text(k.Cast_to_PCB_TEXTBOX(drw))
    for fp in board.GetFootprints():
        seen_names: set[str] = set()
        for field in (fp.Reference(), fp.Value(), *(fp.GetFields() if hasattr(fp, "GetFields") else ())):
            if field is None:
                continue
            fname = field.GetName() if hasattr(field, "GetName") else str(id(field))
            if fname in seen_names:
                continue
            seen_names.add(fname)
            _inspect_text(field)
        for gi in fp.GraphicalItems():
            if gi.Type() in text_types:
                cast_item = k.Cast_to_PCB_TEXT(gi) if gi.Type() == k.PCB_TEXT_T else k.Cast_to_PCB_TEXTBOX(gi)
                _inspect_text(cast_item)

    return (
        round(min_h, 4) if min_h is not None else None,
        round(min_t, 4) if min_t is not None else None,
        count,
        nonzero,
    )


def audit_board(
    pcb_path: str | Path,
    *,
    drc_json: str | Path | Mapping[str, Any] | None = None,
    run_drc: bool = False,
) -> dict[str, Any]:
    """Audit a KiCad 10 board for routing, octilinearity, return-path locality, power rails,
    ground-plane continuity, JLCPCB DFM advisories, and optional DRC summary.
    """
    if drc_json is not None and run_drc:
        raise ValueError("Cannot pass both drc_json and run_drc=True; choose a single DRC source")
    resolved = _resolve_pcb_file(pcb_path)

    # Validate any supplied DRC report up front before loading KiCad board state.
    drc_summary: dict[str, Any] | None = None
    if drc_json is not None:
        if isinstance(drc_json, Mapping):
            raw_dr: Any = drc_json
        else:
            drc_path = Path(drc_json)
            if not drc_path.is_file():
                raise FileNotFoundError(f"DRC JSON file not found: {drc_path}")
            try:
                raw_dr = json.loads(drc_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in DRC report {drc_path}: {exc}") from exc
        drc_summary = _summarize_drc_dict(raw_dr, expected_board_name=resolved.name)

    pro_rules = _read_pro_rules(resolved)
    k = pcbnew()
    board = k.LoadBoard(str(resolved))
    try:
        ds = board.GetDesignSettings()
        copper_layers = int(board.GetCopperLayerCount())
        max_lid = int(getattr(k, "PCB_LAYER_ID_COUNT", 64))
        cu_layers = sorted(
            [
                (lid, board.GetLayerName(lid))
                for lid in range(max_lid)
                if board.IsLayerEnabled(lid) and k.IsCopperLayer(lid)
            ],
            key=_stack_order,
        )
        lid_to_idx = {lid: idx for idx, (lid, _) in enumerate(cu_layers)}

        # Board size from Edge.Cuts
        board_size_mm: list[float] | None = None
        outlines = k.SHAPE_POLY_SET()
        if board.GetBoardPolygonOutlines(outlines, False):
            edge = shape_poly_set_to_shapely(outlines, unit="mm", fix_invalid=True, allow_empty=True)
            if not edge.is_empty:
                x0, y0, x1, y1 = edge.bounds
                board_size_mm = [round(x1 - x0, 3), round(y1 - y0, 3)]

        # Tracks, arcs, and vias
        length_by_layer: dict[str, float] = {lname: 0.0 for _, lname in cu_layers}
        tracks_for_oct: list[tuple[str, int, float, tuple[float, float], tuple[float, float]]] = []
        arc_segments = 0
        signal_vias = 0
        gnd_vias = 0
        vias_by_net: dict[str, list[tuple[float, float]]] = defaultdict(list)

        # Per-net track stats for power rails & global min widths
        net_seg_widths_lens: dict[str, list[tuple[float, float]]] = defaultdict(list)
        net_vias: Counter[str] = Counter()
        min_routed_track_w: float | None = None
        min_via_drill_mm: float | None = None
        min_via_od_mm: float | None = None

        for tr in board.GetTracks():
            ttype = tr.Type()
            nn = tr.GetNetname()
            if ttype == k.PCB_TRACE_T:
                t = k.Cast_to_PCB_TRACK(tr)
                lid = t.GetLayer()
                ln = board.GetLayerName(lid)
                u = (t.GetStart().x / NM, t.GetStart().y / NM)
                v = (t.GetEnd().x / NM, t.GetEnd().y / NM)
                seg_len = math.dist(u, v)
                w_mm = t.GetWidth() / NM
                length_by_layer[ln] = length_by_layer.get(ln, 0.0) + seg_len
                tracks_for_oct.append((nn, lid_to_idx.get(lid, 0), w_mm, u, v))
                if nn:
                    net_seg_widths_lens[nn].append((w_mm, seg_len))
                if w_mm > 0 and (min_routed_track_w is None or w_mm < min_routed_track_w):
                    min_routed_track_w = w_mm
            elif ttype == k.PCB_ARC_T:
                a = k.Cast_to_PCB_ARC(tr)
                lid = a.GetLayer()
                ln = board.GetLayerName(lid)
                seg_len = a.GetLength() / NM
                w_mm = a.GetWidth() / NM
                arc_segments += 1
                length_by_layer[ln] = length_by_layer.get(ln, 0.0) + seg_len
                if nn:
                    net_seg_widths_lens[nn].append((w_mm, seg_len))
                if w_mm > 0 and (min_routed_track_w is None or w_mm < min_routed_track_w):
                    min_routed_track_w = w_mm
            elif ttype == k.PCB_VIA_T:
                v = k.Cast_to_PCB_VIA(tr)
                vp = v.GetPosition()
                if is_ground_net(nn):
                    gnd_vias += 1
                else:
                    signal_vias += 1
                if nn:
                    net_vias[nn] += 1
                    vias_by_net[nn].append((vp.x / NM, vp.y / NM))
                drill_mm = v.GetDrill() / NM
                od_mm = v.GetWidth(k.F_Cu) / NM
                if drill_mm > 0 and (min_via_drill_mm is None or drill_mm < min_via_drill_mm):
                    min_via_drill_mm = drill_mm
                if od_mm > 0 and (min_via_od_mm is None or od_mm < min_via_od_mm):
                    min_via_od_mm = od_mm

        non_oct_segments, max_angle_error_deg = audit_octilinear_angles(tracks_for_oct)

        # Bypass / IC return-path locality & discover all power nets present on pads/tracks
        all_power_nets: set[str] = {nn for nn in net_seg_widths_lens if is_power_net(nn)}
        local_return_via_mm: dict[str, float | None] = {}

        for fp in sorted(board.GetFootprints(), key=lambda f: f.GetReference()):
            ref = fp.GetReference()
            if not ref or fp.IsDNP():
                continue
            pads = list(fp.Pads())
            pad_nets = {pd.GetNetname() for pd in pads if pd.GetNetname()}
            for nn in pad_nets:
                if is_power_net(nn):
                    all_power_nets.add(nn)

            gnd_pads_by_net: dict[str, list[tuple[float, float]]] = defaultdict(list)
            for pd in pads:
                pnet = pd.GetNetname()
                if pnet and is_ground_net(pnet):
                    gnd_pads_by_net[pnet].append((pd.GetPosition().x / NM, pd.GetPosition().y / NM))
            if not gnd_pads_by_net:
                continue

            is_ic = classify_part_role(ref) == "ic"
            unique_pad_nums = {str(pd.GetNumber()).strip() for pd in pads if str(pd.GetNumber()).strip()}
            is_bypass_cap = (
                _ref_prefix(ref) == "C"
                and (len(pads) == 2 or len(unique_pad_nums) == 2)
                and any(is_power_net(nn) for nn in pad_nets)
            )
            if not (is_ic or is_bypass_cap):
                continue

            # Measure each ground net strictly against vias on that exact same net (never cross-domain).
            domain_dists: list[float] = []
            missing_domain_via = False
            for gnet, gpts in gnd_pads_by_net.items():
                same_net_vias = vias_by_net.get(gnet, ())
                if not same_net_vias:
                    missing_domain_via = True
                    break
                domain_dists.append(min(math.dist(gp, vp) for gp in gpts for vp in same_net_vias))

            if missing_domain_via or not domain_dists:
                local_return_via_mm[ref] = None
            else:
                local_return_via_mm[ref] = round(max(domain_dists), 3)

        measured_returns = [d for d in local_return_via_mm.values() if d is not None]
        max_local_return = round(max(measured_returns), 3) if measured_returns else None
        outliers_over_2mm: dict[str, float | None] = dict(
            sorted(
                ((r, d) for r, d in local_return_via_mm.items() if d is None or d > 2.0),
                key=lambda kv: (kv[1] is not None, -(kv[1] or 0.0), kv[0]),
            )
        )

        # Design-rule floors (combining board design settings and .kicad_pro overrides)
        rule_min_track_mm = max(ds.m_TrackMinWidth / NM, pro_rules.get("min_track_width", 0.0))
        min_clearance_mm = max(ds.GetSmallestClearanceValue() / NM, pro_rules.get("min_clearance", 0.0))
        eff_min_track_mm = (
            min(min_routed_track_w, rule_min_track_mm)
            if (min_routed_track_w is not None and rule_min_track_mm > 0)
            else (min_routed_track_w if min_routed_track_w is not None else rule_min_track_mm)
        )
        if min_via_drill_mm is None:
            ds_drill = max(ds.m_MinThroughDrill / NM, pro_rules.get("min_through_hole_diameter", 0.0))
            min_via_drill_mm = ds_drill if ds_drill > 0 else None
        if min_via_od_mm is None:
            ds_od = max(ds.m_ViasMinSize / NM, pro_rules.get("min_via_diameter", 0.0))
            min_via_od_mm = ds_od if ds_od > 0 else None

        # Power-rail quality metrics
        power_rails: dict[str, dict[str, Any]] = {}
        board_min_thresh = (eff_min_track_mm or 0.0) + 0.015
        for nn in sorted(all_power_nets):
            segs = net_seg_widths_lens.get(nn, [])
            tot_len = sum(sl for _, sl in segs)
            if segs:
                rail_min_w = min(w for w, _ in segs)
                rail_max_w = max(w for w, _ in segs)
                len_at_rail_min = sum(sl for w, sl in segs if abs(w - rail_min_w) <= 0.005)
                len_at_board_min = sum(sl for w, sl in segs if w <= board_min_thresh)
            else:
                rail_min_w = None
                rail_max_w = None
                len_at_rail_min = 0.0
                len_at_board_min = 0.0
            power_rails[nn] = {
                "total_length_mm": round(tot_len, 3),
                "min_width_mm": round(rail_min_w, 4) if rail_min_w is not None else None,
                "max_width_mm": round(rail_max_w, 4) if rail_max_w is not None else None,
                "length_at_min_width_mm": round(len_at_rail_min, 3),
                "length_at_board_min_mm": round(len_at_board_min, 3),
                "segments": len(segs),
                "vias": int(net_vias.get(nn, 0)),
            }

        # Ground-plane continuity per copper layer (unpacking MultiPolygons, preserving holes!)
        ground_plane_continuity: dict[str, dict[str, Any]] = {}
        gnd_merged_by_lid: dict[int, sh.Geometry] = {}
        for lid, lname in cu_layers:
            raw_polys: list[sh.Polygon] = []
            for z in board.Zones():
                if z.GetIsRuleArea() or not is_ground_net(z.GetNetname()):
                    continue
                if lid not in set(z.GetLayerSet().Seq()):
                    continue
                ps = z.GetFilledPolysList(lid)
                if ps.OutlineCount() == 0:
                    continue
                geom = shape_poly_set_to_shapely(ps, unit="mm", fix_invalid=True, allow_empty=True)
                raw_polys.extend(_unpack_polygons(geom))
            if raw_polys:
                merged = sh.unary_union(raw_polys)
                gnd_merged_by_lid[lid] = merged
                islands = _unpack_polygons(merged)
                areas = [p.area for p in islands]
                total_area = sum(areas)
                largest = max(areas) if areas else 0.0
                ratio = (largest / total_area) if total_area > 0 else 0.0
                ground_plane_continuity[lname] = {
                    "pour_regions": len(islands),
                    "pour_area_mm2": round(total_area, 2),
                    "largest_region_mm2": round(largest, 2),
                    "continuity_ratio": round(ratio, 4),
                }
            else:
                ground_plane_continuity[lname] = {
                    "pour_regions": 0,
                    "pour_area_mm2": 0.0,
                    "largest_region_mm2": 0.0,
                    "continuity_ratio": 0.0,
                }

        # Silkscreen & JLCPCB DFM metrics
        silk_min_h, silk_min_t, silk_text_count, nonzero_silk_angles = _collect_silk_metrics(k, board)
    finally:
        del board

    from slime.nets import is_rf_or_clock_net
    from slime.physics.return_path import audit_return_paths

    ref_by_idx: dict[int, sh.Geometry] = {}
    for idx, (_lid, _ln) in enumerate(cu_layers):
        adj = [
            gnd_merged_by_lid[o_lid]
            for o_idx, (o_lid, _oln) in enumerate(cu_layers)
            if o_idx != idx and o_lid in gnd_merged_by_lid
        ]
        if adj:
            ref_by_idx[idx] = sh.unary_union(adj)
    fast_net_names = {nn for nn in net_seg_widths_lens if is_rf_or_clock_net(nn)}
    sig_vias_flat = [
        (nn, xy[0], xy[1])
        for nn, pts in vias_by_net.items()
        if not is_ground_net(nn)
        for xy in pts
    ]
    gnd_vias_flat = [xy for nn, pts in vias_by_net.items() if is_ground_net(nn) for xy in pts]
    return_path_audit = audit_return_paths(
        tracks_for_oct,
        sig_vias_flat,
        ref_by_idx,
        fast_net_names,
        return_via_coords=gnd_vias_flat,
    )

    dfm_advisories: list[dict[str, Any]] = []
    if return_path_audit["split_crossings"]:
        dfm_advisories.append(
            {
                "code": "return_path_split_crossing",
                "severity": "warning",
                "value": len(return_path_audit["split_crossings"]),
                "message": (
                    f"{len(return_path_audit['split_crossings'])} fast/RF/clock trace segment(s) "
                    "cross a ground-plane split or void (>0.05 mm)."
                ),
            }
        )
    if copper_layers <= 2 and min_via_drill_mm is not None and min_via_drill_mm <= 0.2001:
        dfm_advisories.append(
            {
                "code": "jlcpcb_2l_small_via_drill",
                "severity": "warning",
                "value": round(min_via_drill_mm, 4),
                "message": (
                    f"2-layer board uses <= 0.20 mm via drill ({min_via_drill_mm:.3f} mm): "
                    "JLCPCB charges plugged-via / 4-wire Kelvin test surcharge below 0.30 mm drill on 2L."
                ),
            }
        )
    fine_trace_limit = 0.127 if copper_layers <= 2 else 0.090
    if min_routed_track_w is not None and min_routed_track_w < fine_trace_limit:
        dfm_advisories.append(
            {
                "code": "jlcpcb_fine_trace",
                "severity": "warning",
                "value": round(min_routed_track_w, 4),
                "message": (
                    f"Minimum routed track width {min_routed_track_w:.3f} mm is below "
                    f"JLCPCB standard {copper_layers}L floor ({fine_trace_limit:.3f} mm)."
                ),
            }
        )
    if min_clearance_mm > 0 and min_clearance_mm < fine_trace_limit:
        dfm_advisories.append(
            {
                "code": "jlcpcb_tight_clearance",
                "severity": "warning",
                "value": round(min_clearance_mm, 4),
                "message": (
                    f"Minimum clearance {min_clearance_mm:.3f} mm is below "
                    f"JLCPCB standard {copper_layers}L floor ({fine_trace_limit:.3f} mm)."
                ),
            }
        )
    if silk_min_h is not None and silk_min_h < 0.80:
        dfm_advisories.append(
            {
                "code": "silk_below_min_height",
                "severity": "warning",
                "value": silk_min_h,
                "message": f"Minimum silkscreen text height {silk_min_h:.3f} mm is below 0.80 mm legibility floor.",
            }
        )
    if silk_min_t is not None and silk_min_t < 0.15:
        dfm_advisories.append(
            {
                "code": "silk_below_min_stroke",
                "severity": "warning",
                "value": silk_min_t,
                "message": f"Minimum silkscreen stroke thickness {silk_min_t:.3f} mm is below 0.15 mm JLCPCB floor.",
            }
        )
    if nonzero_silk_angles > 0:
        dfm_advisories.append(
            {
                "code": "silk_rotated_text",
                "severity": "info",
                "value": nonzero_silk_angles,
                "message": f"{nonzero_silk_angles} visible silkscreen text item(s) are not strictly 0-degree horizontal.",
            }
        )

    # Optional live read-only DRC (mutually exclusive with drc_json, validated above)
    if run_drc:
        with tempfile.TemporaryDirectory(prefix="slime-audit-drc-") as tmp_d:
            raw_dr = run_kicad_drc(
                resolved,
                Path(tmp_d) / "drc-readonly.json",
                refill_zones=False,
                save_board=False,
            )
            drc_summary = _summarize_drc_dict(raw_dr, expected_board_name=resolved.name)

    total_len_mm = sum(length_by_layer.values())
    drc_ok = (
        True
        if drc_summary is None
        else (
            drc_summary["violations"] == 0
            and drc_summary["unconnected"] == 0
            and drc_summary["schematic_parity"] == 0
        )
    )
    ok = bool(drc_ok and non_oct_segments == 0)

    return {
        "ok": ok,
        "board": resolved.name,
        "pcb_path": str(resolved),
        "copper_layers": copper_layers,
        "board_size_mm": board_size_mm,
        "track_segments": len(tracks_for_oct),
        "arc_segments": arc_segments,
        "total_track_length_mm": round(total_len_mm, 3),
        "length_by_layer_mm": {ln: round(val, 3) for ln, val in length_by_layer.items()},
        "total_vias": signal_vias + gnd_vias,
        "signal_vias": signal_vias,
        "gnd_vias": gnd_vias,
        "non_oct_segments": non_oct_segments,
        "max_angle_error_deg": round(max_angle_error_deg, 5),
        "local_return_via_mm": local_return_via_mm,
        "max_local_return_via_mm": max_local_return,
        "outliers_over_2mm": outliers_over_2mm,
        "power_rails": power_rails,
        "ground_plane_continuity": ground_plane_continuity,
        "return_path_audit": return_path_audit,
        "dfm": {
            "min_track_width": round(min_routed_track_w, 4) if min_routed_track_w is not None else None,
            "rule_min_track_width": round(rule_min_track_mm, 4) if rule_min_track_mm > 0 else None,
            "min_clearance": round(min_clearance_mm, 4) if min_clearance_mm > 0 else None,
            "min_via_drill_mm": round(min_via_drill_mm, 4) if min_via_drill_mm is not None else None,
            "min_via_od_mm": round(min_via_od_mm, 4) if min_via_od_mm is not None else None,
            "silk_text_count": silk_text_count,
            "silk_min_height_mm": silk_min_h,
            "silk_min_stroke_mm": silk_min_t,
            "nonzero_silk_angles": nonzero_silk_angles,
        },
        "dfm_advisories": dfm_advisories,
        "drc": drc_summary,
    }
