"""Board-agnostic automated 0-degree horizontal silkscreen and Pin-1 dot generator."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

import numpy as np
import shapely as sh

from slime._kicad import pcbnew, run_kicad_drc, shape_poly_set_to_shapely
from slime.config import NM
from slime.io_utils import (
    _assert_no_symlink_components,
    _is_within,
    assert_owned_or_empty_dir,
    assert_safe_output_dir,
    atomic_write_bytes,
    atomic_write_json,
    copy_kicad_sidecars,
    mark_dir_owned,
    replace_dir_atomically,
)
from slime.nets import classify_part_role

_REF_PREFIX_RE = re.compile(r"^([A-Za-z]+)")
_REF_SPLIT_RE = re.compile(r"^([A-Za-z]+)(\d+)(.*)$")
_TEXT_ITEM_RE = re.compile(r"Text\s+'([^']+)'")

_IC_PREFIXES = frozenset({"U", "IC", "Q", "VR", "PMIC", "MCU", "MPU", "REG", "LDO", "AMP", "DAC", "ADC"})
_CTRL_CONN_PREFIXES = frozenset({"J", "P", "CON", "CONN", "USB", "SW", "BTN", "BT", "CN", "X", "LED", "MK", "MIC", "SPK", "RT", "RTH"})
_POLAR_DIODE_PREFIXES = frozenset({"D", "LED"})
_POLAR_CONN_PREFIXES = frozenset({"J", "P", "CON", "CONN", "CN", "BT", "USB"})
_SEMI_CRITICAL_PREFIXES = frozenset({"D", "Y", "RN", "L", "FB", "F"})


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


def _natural_ref_key(ref: str) -> tuple[str, int, str]:
    m = _REF_SPLIT_RE.match(ref)
    if m:
        return (m.group(1).upper(), int(m.group(2)), m.group(3))
    return (ref.upper(), 0, ref)


def _read_pro_silk_rules(pcb_path: Path) -> dict[str, float]:
    pro_path = pcb_path.with_suffix(".kicad_pro")
    if not pro_path.is_file():
        return {}
    try:
        data = json.loads(pro_path.read_text(encoding="utf-8"))
        rules = data.get("board", {}).get("design_settings", {}).get("rules", {})
        if not isinstance(rules, dict):
            return {}
        out: dict[str, float] = {}
        for key in (
            "min_silk_text_height",
            "min_silk_text_thickness",
            "silk_clearance",
            "solder_mask_expansion",
            "silk_edge_clearance",
        ):
            val = rules.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val >= 0:
                out[key] = float(val)
        return out
    except (OSError, json.JSONDecodeError, ValueError):
        return {}


def _poly_set_mm(ps: Any) -> sh.Geometry:
    g = shape_poly_set_to_shapely(ps, unit="mm", fix_invalid=True, allow_empty=True)
    if g.is_empty:
        return sh.Polygon()
    return g


def _fill_exteriors(geom: sh.Geometry) -> sh.Geometry:
    if geom.is_empty:
        return sh.Polygon()
    if isinstance(geom, sh.Polygon):
        return sh.Polygon(geom.exterior)
    if isinstance(geom, (sh.MultiPolygon, sh.GeometryCollection)):
        polys = [sh.Polygon(g.exterior) for g in geom.geoms if isinstance(g, sh.Polygon) and not g.is_empty]
        return sh.unary_union(polys) if polys else sh.Polygon()
    return geom


def _is_fitted_component(k: Any, fp: Any, ref: str) -> bool:
    if not ref or ref.endswith("?"):
        return False
    if fp.IsDNP():
        return False
    if bool(fp.GetAttributes() & k.FP_EXCLUDE_FROM_BOM):
        return False
    if classify_part_role(ref) == "mounting":
        return False
    return len(list(fp.Pads())) > 0


def _is_critical_component(ref: str, pad_count: int) -> bool:
    pfx = _ref_prefix(ref)
    if pfx == "RN":
        return False
    role = classify_part_role(ref)
    return (
        role in ("ic", "connector")
        or pfx in _IC_PREFIXES
        or pfx in _CTRL_CONN_PREFIXES
        or pfx in _POLAR_DIODE_PREFIXES
        or (pad_count >= 4 and role != "passive")
    )


def _component_priority(ref: str, pad_count: int, body_area: float) -> tuple[int, float, tuple[str, int, str]]:
    pfx = _ref_prefix(ref)
    role = classify_part_role(ref)
    if role == "ic" or pfx in _IC_PREFIXES:
        tier = 0
    elif role == "connector" or pfx in _CTRL_CONN_PREFIXES:
        tier = 1
    elif pfx in _SEMI_CRITICAL_PREFIXES or pad_count >= 4:
        tier = 2
    else:
        tier = 3
    return (tier, -body_area, _natural_ref_key(ref))


def _needs_pin1_dot(ref: str, pad_count: int) -> bool:
    pfx = _ref_prefix(ref)
    if pfx in _POLAR_DIODE_PREFIXES:
        return True
    if pfx in _POLAR_CONN_PREFIXES and pad_count >= 2:
        return True
    if pad_count >= 4 and (
        classify_part_role(ref) in ("ic", "connector")
        or pfx in _IC_PREFIXES
        or pfx in _CTRL_CONN_PREFIXES
        or pfx == "RN"
    ):
        return True
    return False


def _find_pin1_pad(fp: Any, ref: str = "") -> Any | None:
    pads = list(fp.Pads())
    if not pads:
        return None
    for target in ("1", "A1", "K", "C", "+"):
        for pd in pads:
            if str(pd.GetNumber()).strip().upper() == target:
                return pd
    if _ref_prefix(ref) in _POLAR_CONN_PREFIXES:
        numeric: list[tuple[int, Any]] = []
        for pd in pads:
            num = str(pd.GetNumber()).strip()
            if num.isdigit():
                numeric.append((int(num), pd))
        if numeric:
            numeric.sort(key=lambda item: item[0])
            return numeric[0][1]
    return None


def _fp_body_poly(k: Any, fp: Any, face: str) -> sh.Geometry:
    fab_layer = k.F_Fab if face == "F" else k.B_Fab
    court_layer = k.F_CrtYd if face == "F" else k.B_CrtYd
    cu_layer = k.F_Cu if face == "F" else k.B_Cu

    ps_fab = k.SHAPE_POLY_SET()
    fp.TransformFPShapesToPolySet(ps_fab, fab_layer, 0, 15_000, k.ERROR_OUTSIDE, False, True)
    if ps_fab.OutlineCount():
        ps_fab.Simplify()
        fab = _fill_exteriors(_poly_set_mm(ps_fab))
        if not fab.is_empty and fab.area > 0:
            return fab

    crt = _poly_set_mm(fp.GetCourtyard(court_layer))
    if not crt.is_empty and crt.area > 0:
        shrunk = crt.buffer(-0.08)
        return shrunk if (not shrunk.is_empty and shrunk.area > 0) else crt

    pad_geoms: list[sh.Geometry] = []
    for pd in fp.Pads():
        lset = set(pd.GetLayerSet().Seq())
        if cu_layer in lset:
            ps_p = k.SHAPE_POLY_SET()
            pd.TransformShapeToPolygon(ps_p, cu_layer, 0, 15_000, k.ERROR_OUTSIDE)
            pg = _poly_set_mm(ps_p)
            if not pg.is_empty:
                pad_geoms.append(pg)
    if pad_geoms:
        return sh.unary_union(pad_geoms).convex_hull
    pos = fp.GetPosition()
    return sh.Point(pos.x / NM, pos.y / NM).buffer(0.25)


def _measure_text_extents(
    k: Any,
    board: Any,
    text: str,
    height_mm: float,
    stroke_mm: float,
    layer: int,
    mirrored: bool,
    cache: dict[tuple[str, float, float, bool], tuple[float, float, float, float]],
) -> tuple[float, float, float, float]:
    """Return `(width_mm, height_mm, cx_offset_mm, cy_offset_mm)` of stroked silkscreen text at origin."""
    key = (text, round(height_mm, 4), round(stroke_mm, 4), mirrored)
    cached = cache.get(key)
    if cached is not None:
        return cached

    tmp = k.PCB_TEXT(board)
    board.Add(tmp)
    try:
        tmp.SetLayer(layer)
        tmp.SetMirrored(mirrored)
        tmp.SetKeepUpright(not mirrored)
        tmp.SetText(text)
        tmp.SetTextSize(k.VECTOR2I(round(height_mm * NM), round(height_mm * NM)))
        tmp.SetTextThickness(round(stroke_mm * NM))
        tmp.SetTextAngleDegrees(0.0)
        tmp.SetPosition(k.VECTOR2I(0, 0))

        ps = k.SHAPE_POLY_SET()
        tmp.TransformTextToPolySet(ps, 0, 25_000, k.ERROR_OUTSIDE)
        g = _poly_set_mm(ps)
        if not g.is_empty:
            x0, y0, x1, y1 = g.bounds
            res = (
                max(x1 - x0, height_mm * 0.5),
                max(y1 - y0, height_mm + stroke_mm),
                0.5 * (x0 + x1),
                0.5 * (y0 + y1),
            )
        else:
            bb = tmp.GetBoundingBox()
            res = (
                max(bb.GetWidth() / NM, height_mm * 0.5),
                max(bb.GetHeight() / NM, height_mm + stroke_mm),
                0.0,
                0.0,
            )
    finally:
        board.Delete(tmp)

    cache[key] = res
    return res


def _is_silk_violation(vtype: str) -> bool:
    if not vtype:
        return False
    return (
        vtype.startswith("silk_")
        or vtype.startswith("text_")
        or "silk" in vtype
    )


def _summarize_drc(dr: dict[str, Any], pcb_path: Path) -> dict[str, Any]:
    viols = dr.get("violations", [])
    vtypes = Counter(str(v.get("type", "")) for v in viols)
    silk_types = {vt: cnt for vt, cnt in vtypes.items() if _is_silk_violation(vt)}
    return {
        "pcb_sha256": hashlib.sha256(pcb_path.read_bytes()).hexdigest(),
        "violations": len(viols),
        "violation_types": dict(sorted(vtypes.items())),
        "silk_drc_violations": sum(silk_types.values()),
        "silk_drc_types": dict(sorted(silk_types.items())),
        "unconnected": len(dr.get("unconnected_items", [])),
        "schematic_parity": len(dr.get("schematic_parity", [])),
        "ignored": len(dr.get("ignored_checks", [])),
    }


def _count_nonzero_silk_angles(k: Any, board: Any) -> int:
    nonzero = 0
    text_types = tuple(getattr(k, attr) for attr in ("PCB_TEXT_T", "PCB_TEXTBOX_T") if hasattr(k, attr))

    def _check_text_item(item: Any) -> None:
        nonlocal nonzero
        if item is None or not item.IsVisible():
            return
        ln = board.GetLayerName(item.GetLayer())
        if ln not in ("F.Silkscreen", "B.Silkscreen"):
            return
        if not item.GetText().strip():
            return
        ang = abs(math.remainder(float(item.GetTextAngleDegrees()), 360.0))
        if ang > 0.05:
            nonzero += 1

    for drw in board.GetDrawings():
        if drw.Type() == k.PCB_TEXT_T:
            _check_text_item(k.Cast_to_PCB_TEXT(drw))
        elif hasattr(k, "PCB_TEXTBOX_T") and drw.Type() == k.PCB_TEXTBOX_T:
            _check_text_item(k.Cast_to_PCB_TEXTBOX(drw))
    for fp in board.GetFootprints():
        seen_names: set[str] = set()
        for txt_item in (fp.Reference(), fp.Value(), *(fp.GetFields() if hasattr(fp, "GetFields") else ())):
            if txt_item is None:
                continue
            fname = txt_item.GetName() if hasattr(txt_item, "GetName") else str(id(txt_item))
            if fname in seen_names:
                continue
            seen_names.add(fname)
            _check_text_item(txt_item)
        for gi in fp.GraphicalItems():
            if gi.Type() in text_types:
                cast_item = k.Cast_to_PCB_TEXT(gi) if gi.Type() == k.PCB_TEXT_T else k.Cast_to_PCB_TEXTBOX(gi)
                _check_text_item(cast_item)
    return nonzero


class _FaceObstacles:
    """STRtree-accelerated silkscreen clearance obstacles for one PCB face."""

    def __init__(
        self,
        safe_frame: sh.Geometry,
        hard_obs: list[sh.Geometry],
        body_obs: list[sh.Geometry],
        soft_via_obs: list[sh.Geometry],
    ) -> None:
        self.safe_frame = safe_frame
        sh.prepare(self.safe_frame)
        self.hard_obs = [g for g in hard_obs if g is not None and not g.is_empty]
        self.body_obs = [g for g in body_obs if g is not None and not g.is_empty]
        self.soft_via_obs = [g for g in soft_via_obs if g is not None and not g.is_empty]
        self.hard_tree = sh.STRtree(self.hard_obs) if self.hard_obs else None
        self.body_tree = sh.STRtree(self.body_obs) if self.body_obs else None
        self.soft_via_tree = sh.STRtree(self.soft_via_obs) if self.soft_via_obs else None
        # Dynamic placed text & dot bounding boxes: (x0, y0, x1, y1)
        self.placed_aabbs: list[tuple[float, float, float, float]] = []
        self.extra_hard_obs: list[sh.Geometry] = []
        self.extra_hard_tree: sh.STRtree | None = None

    def add_extra_hard(self, geom: sh.Geometry) -> None:
        if geom is not None and not geom.is_empty:
            self.extra_hard_obs.append(geom)
            self.extra_hard_tree = sh.STRtree(self.extra_hard_obs)

    def add_placed_box(self, x0: float, y0: float, x1: float, y1: float) -> None:
        self.placed_aabbs.append((x0, y0, x1, y1))

    def remove_placed_box(self, aabb: tuple[float, float, float, float]) -> None:
        try:
            self.placed_aabbs.remove(aabb)
        except ValueError:
            pass

    def hits_placed(self, x0: float, y0: float, x1: float, y1: float, pad: float = 0.14) -> bool:
        qx0, qy0, qx1, qy1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
        for ax0, ay0, ax1, ay1 in self.placed_aabbs:
            if qx0 < ax1 and qx1 > ax0 and qy0 < ay1 and qy1 > ay0:
                return True
        return False

    def is_clear(
        self,
        geom: sh.Geometry,
        *,
        avoid_bodies: bool = True,
        avoid_vias: bool = True,
        placed_pad: float = 0.14,
    ) -> bool:
        if not self.safe_frame.covers(geom):
            return False
        gx0, gy0, gx1, gy1 = geom.bounds
        if self.hits_placed(gx0, gy0, gx1, gy1, pad=placed_pad):
            return False
        if self.hard_tree is not None and len(self.hard_tree.query(geom, predicate="intersects")) > 0:
            return False
        if self.extra_hard_tree is not None and len(self.extra_hard_tree.query(geom, predicate="intersects")) > 0:
            return False
        if avoid_bodies and self.body_tree is not None:
            if len(self.body_tree.query(geom, predicate="intersects")) > 0:
                return False
        if avoid_vias and self.soft_via_tree is not None:
            if len(self.soft_via_tree.query(geom, predicate="intersects")) > 0:
                return False
        return True


def _build_face_obstacles(
    k: Any,
    board: Any,
    board_poly: sh.Geometry,
    *,
    face: str,
    silk_clr_mm: float,
    edge_clr_mm: float,
    mask_exp_fallback_mm: float,
    bodies_by_ref: dict[str, sh.Geometry],
    ignore_board_text_refs: set[str] | None = None,
) -> _FaceObstacles:
    cu_layer = k.F_Cu if face == "F" else k.B_Cu
    mask_layer = k.F_Mask if face == "F" else k.B_Mask
    silk_layer = k.F_SilkS if face == "F" else k.B_SilkS
    court_layer = k.F_CrtYd if face == "F" else k.B_CrtYd
    silk_name = "F.Silkscreen" if face == "F" else "B.Silkscreen"
    mask_name = "F.Mask" if face == "F" else "B.Mask"

    mask_clr = max(0.20, silk_clr_mm + 0.06)
    existing_silk_clr = max(0.20, silk_clr_mm + 0.05)

    hard_obs: list[sh.Geometry] = []
    body_obs: list[sh.Geometry] = []
    soft_via_obs: list[sh.Geometry] = []

    for fp in board.GetFootprints():
        ref = fp.GetReference()
        fp_face = "B" if fp.IsFlipped() else "F"
        role = classify_part_role(ref)
        pads = list(fp.Pads())

        for pd in pads:
            lset = set(pd.GetLayerSet().Seq())
            if mask_layer in lset:
                ps_m = k.SHAPE_POLY_SET()
                pd.TransformShapeToPolygon(ps_m, mask_layer, 0, 15_000, k.ERROR_OUTSIDE)
                gm = _poly_set_mm(ps_m)
                if gm.is_empty and cu_layer in lset:
                    ps_c = k.SHAPE_POLY_SET()
                    pd.TransformShapeToPolygon(ps_c, cu_layer, 0, 15_000, k.ERROR_OUTSIDE)
                    gm = _poly_set_mm(ps_c)
                if not gm.is_empty:
                    extra_exp = max(0.0, pd.GetSolderMaskExpansion(mask_layer) / NM, mask_exp_fallback_mm)
                    hard_obs.append(gm.buffer(mask_clr + extra_exp, quad_segs=10))
            dsz = pd.GetDrillSize()
            if dsz.x > 0 or dsz.y > 0:
                ps_h = k.SHAPE_POLY_SET()
                if pd.TransformHoleToPolygon(ps_h, 0, 15_000, k.ERROR_OUTSIDE):
                    gh = _poly_set_mm(ps_h)
                    if not gh.is_empty:
                        is_npth = pd.GetAttribute() == k.PAD_ATTRIB_NPTH or role == "mounting"
                        drill_buf = max(0.36, mask_clr + 0.14) if is_npth else max(0.30, mask_clr + 0.10)
                        hard_obs.append(gh.buffer(drill_buf, quad_segs=12))

        # Preserve any footprint-embedded silkscreen graphics as obstacles
        for gi in fp.GraphicalItems():
            if gi.GetLayer() != silk_layer:
                continue
            if hasattr(gi, "IsVisible") and not gi.IsVisible():
                continue
            ps_g = k.SHAPE_POLY_SET()
            if hasattr(gi, "TransformTextToPolySet"):
                gi.TransformTextToPolySet(ps_g, 0, 25_000, k.ERROR_OUTSIDE)
            elif hasattr(gi, "TransformShapeToPolygon"):
                gi.TransformShapeToPolygon(ps_g, silk_layer, 0, 25_000, k.ERROR_OUTSIDE)
            gg = _poly_set_mm(ps_g)
            if not gg.is_empty:
                hard_obs.append(gg.buffer(existing_silk_clr, quad_segs=8))

        # Component body exclusion on its mounted face
        if fp_face == face:
            if role == "mounting":
                crt = _poly_set_mm(fp.GetCourtyard(court_layer))
                if not crt.is_empty:
                    hard_obs.append(crt.buffer(0.12, quad_segs=12))
            else:
                body = bodies_by_ref.get(ref)
                if body is not None and not body.is_empty:
                    is_tall = (
                        body.area >= 4.0
                        or len(pads) >= 4
                        or _is_critical_component(ref, len(pads))
                    )
                    body_obs.append(body.buffer(0.06 if is_tall else 0.02, quad_segs=6))
        elif role == "mounting":
            # Mounting hardware screw heads / nuts also sit on opposite side
            opp_crt = _poly_set_mm(fp.GetCourtyard(k.F_CrtYd if face == "B" else k.B_CrtYd))
            if not opp_crt.is_empty:
                hard_obs.append(opp_crt.buffer(0.12, quad_segs=12))

    # Vias: untented vias are hard mask obstacles; tented vias are soft Pass-1 obstacles
    for tr in board.GetTracks():
        if tr.Type() != k.PCB_VIA_T:
            continue
        v = k.Cast_to_PCB_VIA(tr)
        vp = v.GetPosition()
        vx, vy = vp.x / NM, vp.y / NM
        vr = max(v.GetWidth(cu_layer), v.GetDrill()) / (2.0 * NM)
        tented = bool(v.IsTented(cu_layer)) if hasattr(v, "IsTented") else (not bool(v.HasSolderMask()))
        if not tented or bool(v.HasSolderMask()):
            hard_obs.append(sh.Point(vx, vy).buffer(vr + mask_clr, quad_segs=12))
        else:
            soft_via_obs.append(sh.Point(vx, vy).buffer(vr + 0.12, quad_segs=10))

    # Existing board-level mask openings & preserved silkscreen graphics/artwork
    for drw in board.GetDrawings():
        ln = board.GetLayerName(drw.GetLayer())
        if ln not in (silk_name, mask_name):
            continue
        if hasattr(drw, "IsVisible") and not drw.IsVisible():
            continue
        if (
            ignore_board_text_refs
            and ln == silk_name
            and drw.Type() == k.PCB_TEXT_T
            and k.Cast_to_PCB_TEXT(drw).GetText().strip() in ignore_board_text_refs
        ):
            continue
        ps_d = k.SHAPE_POLY_SET()
        if hasattr(drw, "TransformTextToPolySet"):
            drw.TransformTextToPolySet(ps_d, 0, 25_000, k.ERROR_OUTSIDE)
        elif hasattr(drw, "TransformShapeToPolygon"):
            drw.TransformShapeToPolygon(ps_d, drw.GetLayer(), 0, 25_000, k.ERROR_OUTSIDE)
        gd = _poly_set_mm(ps_d)
        if not gd.is_empty:
            buf = mask_clr if ln == mask_name else existing_silk_clr
            hard_obs.append(gd.buffer(buf, quad_segs=8))

    safe_frame = board_poly.buffer(-max(0.35, edge_clr_mm), quad_segs=16)
    if safe_frame.is_empty:
        safe_frame = board_poly.buffer(-0.20, quad_segs=16)
    return _FaceObstacles(safe_frame, hard_obs, body_obs, soft_via_obs)


def _generate_shell_candidates(
    anchor_bounds: tuple[float, float, float, float],
    text_w: float,
    text_h: float,
    max_dist_mm: float,
    *,
    ring_step: float = 0.25,
    tang_step: float = 0.30,
) -> list[tuple[float, float, float]]:
    """Yield `(shell_dist, cx, cy)` candidates expanding outward around `anchor_bounds`."""
    bx0, by0, bx1, by1 = anchor_bounds
    hw = text_w * 0.5
    hh = text_h * 0.5
    out: list[tuple[float, float, float]] = []

    n_rings = max(1, int(math.ceil(max_dist_mm / ring_step)))
    for ri in range(n_rings + 1):
        d = min(max_dist_mm, 0.12 + ri * ring_step) if ri > 0 else 0.12
        x_lo = bx0 - hw - d
        x_hi = bx1 + hw + d
        y_lo = by0 - hh - d
        y_hi = by1 + hh + d

        xs = np.linspace(x_lo, x_hi, max(3, int(round((x_hi - x_lo) / tang_step)) + 1))
        ys = np.linspace(y_lo, y_hi, max(3, int(round((y_hi - y_lo) / tang_step)) + 1))

        # Top & bottom edges of the shell (centered first for visual balance)
        cx_mid = 0.5 * (bx0 + bx1)
        cy_mid = 0.5 * (by0 + by1)
        xs_ord = sorted((float(x) for x in xs), key=lambda v: abs(v - cx_mid))
        ys_ord = sorted((float(y) for y in ys), key=lambda v: abs(v - cy_mid))

        for x in xs_ord:
            out.append((d, x, y_lo))
            out.append((d, x, y_hi))
        for y in ys_ord[1:-1] if len(ys_ord) > 2 else ys_ord:
            out.append((d, x_lo, y))
            out.append((d, x_hi, y))
    return out


def _find_label_position(
    body_poly: sh.Geometry,
    anchor_xy: tuple[float, float],
    text_w: float,
    text_h: float,
    cx_off: float,
    cy_off: float,
    max_dist_mm: float,
    face_obs: _FaceObstacles,
    *,
    avoid_bodies: bool = True,
    avoid_vias: bool = True,
    allow_on_anchor: bool = False,
) -> tuple[float, float, float, tuple[float, float, float, float]] | None:
    """Search for the nearest legal 0-degree label position `(lx, ly, dist_mm, aabb)`."""
    hw = text_w * 0.5
    hh = text_h * 0.5
    ax, ay = anchor_xy
    sh.prepare(body_poly)

    best: tuple[float, float, float, float, tuple[float, float, float, float]] | None = None

    # Optional center candidate (useful on rear face directly behind a front passive)
    if allow_on_anchor:
        x0, y0, x1, y1 = ax - hw, ay - hh, ax + hw, ay + hh
        tb = sh.box(x0, y0, x1, y1)
        if face_obs.is_clear(tb, avoid_bodies=avoid_bodies, avoid_vias=avoid_vias):
            return (round(ax - cx_off, 3), round(ay - cy_off, 3), 0.0, (x0, y0, x1, y1))

    ring_step = 0.22 if max_dist_mm <= 4.0 else 0.30
    tang_step = 0.26 if max_dist_mm <= 4.0 else 0.35
    candidates = _generate_shell_candidates(
        body_poly.bounds, text_w, text_h, max_dist_mm, ring_step=ring_step, tang_step=tang_step
    )

    best_shell_cutoff = float("inf")
    for shell_d, cx, cy in candidates:
        if shell_d > best_shell_cutoff:
            break
        x0, y0, x1, y1 = cx - hw, cy - hh, cx + hw, cy + hh
        tb = sh.box(x0, y0, x1, y1)
        if not face_obs.is_clear(tb, avoid_bodies=avoid_bodies, avoid_vias=avoid_vias):
            continue
        dist = float(tb.distance(body_poly))
        if dist > max_dist_mm + 1e-6:
            continue
        score = dist + 0.02 * math.hypot(cx - ax, cy - ay)
        if best is None or score < best[0]:
            best = (score, dist, round(cx - cx_off, 3), round(cy - cy_off, 3), (x0, y0, x1, y1))
            best_shell_cutoff = min(best_shell_cutoff, shell_d + ring_step * 1.5)

    if best is None:
        return None
    _, dist, lx, ly, aabb = best
    return (lx, ly, dist, aabb)


def _add_silk_text(
    k: Any,
    board: Any,
    text: str,
    x_mm: float,
    y_mm: float,
    height_mm: float,
    stroke_mm: float,
    *,
    face: str,
) -> Any:
    """Add a strictly 0-degree horizontal PCB_TEXT using KiCad 10 SWIG-safe ordering (`Add` before setters)."""
    t = k.PCB_TEXT(board)
    board.Add(t)
    t.SetLayer(k.F_SilkS if face == "F" else k.B_SilkS)
    t.SetMirrored(face == "B")
    t.SetKeepUpright(face == "F")
    t.SetText(text)
    t.SetTextSize(k.VECTOR2I(round(height_mm * NM), round(height_mm * NM)))
    t.SetTextThickness(round(stroke_mm * NM))
    t.SetTextAngleDegrees(0.0)
    t.SetPosition(k.VECTOR2I(round(x_mm * NM), round(y_mm * NM)))
    return t


def _add_pin1_dot(
    k: Any,
    board: Any,
    x_mm: float,
    y_mm: float,
    stroke_mm: float,
    *,
    face: str,
    radius_mm: float = 0.15,
) -> Any:
    """Add a filled Pin-1 orientation dot using KiCad 10 SWIG-safe ordering (`Add` before setters)."""
    g = k.PCB_SHAPE(board, k.SHAPE_T_CIRCLE)
    board.Add(g)
    g.SetLayer(k.F_SilkS if face == "F" else k.B_SilkS)
    g.SetCenter(k.VECTOR2I(round(x_mm * NM), round(y_mm * NM)))
    g.SetEnd(k.VECTOR2I(round((x_mm + radius_mm) * NM), round(y_mm * NM)))
    g.SetFilled(True)
    g.SetWidth(round(stroke_mm * NM))
    return g


def _place_pin1_dot_for_fp(
    k: Any,
    fp: Any,
    ref: str,
    face_obs: _FaceObstacles,
    stroke_mm: float,
    dot_radius_mm: float = 0.15,
) -> tuple[float, float, tuple[float, float, float, float]] | None:
    p1 = _find_pin1_pad(fp, ref)
    if p1 is None:
        return None
    px, py = p1.GetPosition().x / NM, p1.GetPosition().y / NM
    fx, fy = fp.GetPosition().x / NM, fp.GetPosition().y / NM
    if math.hypot(px - fx, py - fy) < 0.05:
        other_pts = [
            (pd.GetPosition().x / NM, pd.GetPosition().y / NM)
            for pd in fp.Pads()
            if pd != p1
        ]
        if other_pts:
            ox = sum(p[0] for p in other_pts) / len(other_pts)
            oy = sum(p[1] for p in other_pts) / len(other_pts)
            ang0 = math.atan2(py - oy, px - ox)
        else:
            ang0 = math.radians(-135.0)
    else:
        ang0 = math.atan2(py - fy, px - fx)

    p1_sz = p1.GetSize()
    pad_half = max(p1_sz.x, p1_sz.y) / (2.0 * NM)
    r_start = max(0.42, pad_half + 0.25)
    outer_r = dot_radius_mm + stroke_mm * 0.5 + 0.03

    for avoid_bodies, avoid_vias in ((True, True), (True, False), (False, True), (False, False)):
        best: tuple[float, float, float] | None = None
        for r_d in np.arange(r_start, 2.25, 0.08):
            for da_deg in (0, 20, -20, 40, -40, 60, -60, 90, -90, 120, -120):
                a = ang0 + math.radians(da_deg)
                dx = round(px + float(r_d) * math.cos(a), 3)
                dy = round(py + float(r_d) * math.sin(a), 3)
                circ = sh.Point(dx, dy).buffer(outer_r, quad_segs=10)
                if not face_obs.is_clear(circ, avoid_bodies=avoid_bodies, avoid_vias=avoid_vias, placed_pad=0.16):
                    continue
                sc = float(r_d) + 0.004 * abs(da_deg)
                if best is None or sc < best[0]:
                    best = (sc, dx, dy)
            if best is not None:
                break
        if best is not None:
            _, dx, dy = best
            aabb = (dx - outer_r, dy - outer_r, dx + outer_r, dy + outer_r)
            return (dx, dy, aabb)
    return None


def author_silkscreen(
    pcb_path: str | Path,
    out_dir: str | Path | None = None,
    *,
    in_place: bool = False,
    min_height_mm: float = 0.85,
    stroke_mm: float = 0.15,
    allow_back_overflow: bool = True,
    add_pin1_dots: bool = True,
    run_drc: bool = True,
) -> dict[str, Any]:
    """Generate clean 0-degree horizontal silkscreen refdes and Pin-1 dots on a KiCad 10 board.

    Preserves existing rear artwork/graphics and non-refdes labels, honors KiCad `.kicad_pro`
    minimum silkscreen height/thickness rules, and verifies zero silkscreen DRC violations when
    `run_drc=True`.
    """
    if isinstance(min_height_mm, bool) or not isinstance(min_height_mm, (int, float)) or not math.isfinite(min_height_mm) or min_height_mm <= 0:
        raise ValueError(f"min_height_mm must be a positive finite number, got {min_height_mm!r}")
    if isinstance(stroke_mm, bool) or not isinstance(stroke_mm, (int, float)) or not math.isfinite(stroke_mm) or stroke_mm <= 0:
        raise ValueError(f"stroke_mm must be a positive finite number, got {stroke_mm!r}")

    raw_input = Path(pcb_path)
    src_pcb = _resolve_pcb_file(raw_input)
    out_root: Path | None = None

    if in_place:
        _assert_no_symlink_components(raw_input)
        _assert_no_symlink_components(src_pcb)
        if out_dir is not None:
            _assert_no_symlink_components(out_dir)
            out_root = Path(out_dir).resolve()
            if _is_within(src_pcb, out_root):
                raise ValueError(f"out_dir ({out_root}) must not contain input board ({src_pcb})")
            if out_root.exists() and not out_root.is_dir():
                raise FileExistsError(f"Output directory path exists and is not a directory: {out_root}")
            report_path = out_root / "silk-report.json"
            _assert_no_symlink_components(report_path, root=out_root)
            if report_path.is_dir():
                raise IsADirectoryError(f"Cannot write file over directory: {report_path}")
            if run_drc:
                pub_drc_check = out_root / "silk-drc"
                _assert_no_symlink_components(pub_drc_check, root=out_root)
                if pub_drc_check.exists() and not pub_drc_check.is_dir():
                    raise FileExistsError(f"Silk DRC directory path exists and is not a directory: {pub_drc_check}")
        final_pcb = src_pcb
        stage_parent = src_pcb.parent
        stage_prefix = ".silk-inplace-"
        proj_dir: Path | None = None
    else:
        if out_dir is None:
            raise ValueError("out_dir is required unless in_place=True")
        _, out_root = assert_safe_output_dir(raw_input, out_dir)
        if out_root.exists() and not out_root.is_dir():
            raise FileExistsError(f"Output directory path exists and is not a directory: {out_root}")
        proj_dir = out_root / "project"
        _assert_no_symlink_components(proj_dir, root=out_root)
        assert_owned_or_empty_dir(proj_dir)
        report_path = out_root / "silk-report.json"
        _assert_no_symlink_components(report_path, root=out_root)
        if report_path.is_dir():
            raise IsADirectoryError(f"Cannot write file over directory: {report_path}")
        if run_drc:
            pub_drc_check = out_root / "silk-drc"
            _assert_no_symlink_components(pub_drc_check, root=out_root)
            if pub_drc_check.exists() and not pub_drc_check.is_dir():
                raise FileExistsError(f"Silk DRC directory path exists and is not a directory: {pub_drc_check}")
        final_pcb = proj_dir / src_pcb.name
        out_root.mkdir(parents=True, exist_ok=True)
        stage_parent = out_root
        stage_prefix = ".silk-stage-"

    with tempfile.TemporaryDirectory(prefix=stage_prefix, dir=str(stage_parent)) as stage_tmp:
        stage_root = Path(stage_tmp)
        staged_proj = stage_root / "project"
        work_pcb = copy_kicad_sidecars(
            src_pcb,
            staged_proj,
            copy_pcb=True,
            include_schematic=True,
            include_fab=True,
            include_shapes=(not in_place),
        )
        staged_drc_dir = stage_root / "silk-drc"

        pro_rules = _read_pro_silk_rules(work_pcb)
        k = pcbnew()
        board = k.LoadBoard(str(work_pcb))
        try:
            ds = board.GetDesignSettings()
            ds_min_h = max(0.0, getattr(ds, "m_MinSilkTextHeight", 0) / NM)
            ds_min_t = max(0.0, getattr(ds, "m_MinSilkTextThickness", 0) / NM)
            ds_silk_clr = max(0.0, getattr(ds, "m_SilkClearance", 0) / NM)
            ds_mask_exp = max(0.0, getattr(ds, "m_SolderMaskExpansion", 0) / NM)

            eff_min_h = max(float(min_height_mm), ds_min_h, pro_rules.get("min_silk_text_height", 0.0))
            eff_stroke = max(float(stroke_mm), ds_min_t, pro_rules.get("min_silk_text_thickness", 0.0), 0.15)
            pref_h = max(1.0, eff_min_h)
            heights_to_try = [pref_h] if abs(pref_h - eff_min_h) < 1e-4 else [pref_h, eff_min_h]
            silk_clr_mm = max(0.15, ds_silk_clr, pro_rules.get("silk_clearance", 0.0))
            edge_clr_mm = max(0.35, pro_rules.get("silk_edge_clearance", 0.0) + 0.05)
            mask_exp_fallback = max(ds_mask_exp, pro_rules.get("solder_mask_expansion", 0.0))

            outlines = k.SHAPE_POLY_SET()
            if not board.GetBoardPolygonOutlines(outlines, False):
                raise ValueError(f"invalid or unclosed Edge.Cuts in {work_pcb.name}")
            board_poly = _poly_set_mm(outlines)
            if board_poly.is_empty:
                raise ValueError(f"empty board outline in {work_pcb.name}")

            # Collect fitted footprints; preserve original Reference/Value fields until a replacement label fits.
            fps_by_ref: dict[str, Any] = {}
            fitted_refs: set[str] = set()
            bodies_by_ref: dict[str, sh.Geometry] = {}
            orig_ref_visible: dict[str, bool] = {}
            orig_val_visible: dict[str, bool] = {}
            for fp in board.GetFootprints():
                ref = fp.GetReference()
                if not ref:
                    fp.Reference().SetVisible(False)
                    fp.Value().SetVisible(False)
                    continue
                fps_by_ref[ref] = fp
                fp_face = "B" if fp.IsFlipped() else "F"
                bodies_by_ref[ref] = _fp_body_poly(k, fp, fp_face)
                if _is_fitted_component(k, fp, ref):
                    fitted_refs.add(ref)
                    orig_ref_visible[ref] = bool(fp.Reference().IsVisible())
                    orig_val_visible[ref] = bool(fp.Value().IsVisible())
                else:
                    fp.Reference().SetVisible(False)
                    fp.Value().SetVisible(False)

            # Index previously placed board-level refdes PCB_TEXT so they are replaced only when a new label fits.
            old_board_ref_texts: dict[str, list[Any]] = {}
            for drw in list(board.GetDrawings()):
                ln = board.GetLayerName(drw.GetLayer())
                if ln in ("F.Silkscreen", "B.Silkscreen") and drw.Type() == k.PCB_TEXT_T:
                    t = k.Cast_to_PCB_TEXT(drw)
                    txt = t.GetText().strip()
                    if txt in fitted_refs:
                        old_board_ref_texts.setdefault(txt, []).append(drw)

            obs_f = _build_face_obstacles(
                k,
                board,
                board_poly,
                face="F",
                silk_clr_mm=silk_clr_mm,
                edge_clr_mm=edge_clr_mm,
                mask_exp_fallback_mm=mask_exp_fallback,
                bodies_by_ref=bodies_by_ref,
                ignore_board_text_refs=fitted_refs,
            )
            obs_b = _build_face_obstacles(
                k,
                board,
                board_poly,
                face="B",
                silk_clr_mm=silk_clr_mm,
                edge_clr_mm=edge_clr_mm,
                mask_exp_fallback_mm=mask_exp_fallback,
                bodies_by_ref=bodies_by_ref,
                ignore_board_text_refs=fitted_refs,
            )

            # Order fitted components: ICs -> switches/connectors/LEDs -> diodes/arrays -> passives
            ordered_refs = sorted(
                fitted_refs,
                key=lambda r: _component_priority(
                    r,
                    len(list(fps_by_ref[r].Pads())),
                    bodies_by_ref[r].area if not bodies_by_ref[r].is_empty else 0.0,
                ),
            )

            text_cache: dict[tuple[str, float, float, bool], tuple[float, float, float, float]] = {}
            placements: dict[str, dict[str, Any]] = {}
            placed_text_objs: dict[str, tuple[Any, str, tuple[float, float, float, float]]] = {}
            back_overflow_refs: list[str] = []
            unplaced_refs: list[str] = []

            def _try_place_ref_on_face(
                board_obj: Any,
                ref: str,
                face: str,
                max_r: float,
                *,
                allow_on_anchor: bool = False,
            ) -> tuple[float, float, float, float, tuple[float, float, float, float]] | None:
                fp = fps_by_ref[ref]
                fx, fy = fp.GetPosition().x / NM, fp.GetPosition().y / NM
                body = bodies_by_ref[ref]
                f_obs = obs_f if face == "F" else obs_b
                layer_id = k.F_SilkS if face == "F" else k.B_SilkS
                mirrored = face == "B"

                for h_mm in heights_to_try:
                    tw, th, cx_off, cy_off = _measure_text_extents(
                        k, board_obj, ref, h_mm, eff_stroke, layer_id, mirrored, text_cache
                    )
                    for avoid_vias in (True, False):
                        found = _find_label_position(
                            body,
                            (fx, fy),
                            tw,
                            th,
                            cx_off,
                            cy_off,
                            max_r,
                            f_obs,
                            avoid_bodies=True,
                            avoid_vias=avoid_vias,
                            allow_on_anchor=allow_on_anchor,
                        )
                        if found is not None:
                            lx, ly, dist, aabb = found
                            return (lx, ly, h_mm, dist, aabb)
                return None

            for ref in ordered_refs:
                fp = fps_by_ref[ref]
                primary_face = "B" if fp.IsFlipped() else "F"
                pad_count = len(list(fp.Pads()))
                critical = _is_critical_component(ref, pad_count)
                primary_radius = 8.0 if critical else 3.0

                placed = _try_place_ref_on_face(board, ref, primary_face, primary_radius, allow_on_anchor=False)
                if placed is None and critical and not allow_back_overflow:
                    placed = _try_place_ref_on_face(board, ref, primary_face, 12.0, allow_on_anchor=False)

                chosen_face = primary_face
                is_overflow = False
                if placed is None and allow_back_overflow and primary_face == "F":
                    for b_rad in (4.5, 9.0, 16.0, 26.0):
                        placed = _try_place_ref_on_face(board, ref, "B", b_rad, allow_on_anchor=True)
                        if placed is not None:
                            chosen_face = "B"
                            is_overflow = True
                            break

                if placed is None:
                    # Leave original footprint fields and any existing board-level label untouched.
                    unplaced_refs.append(ref)
                    continue

                fp.Reference().SetVisible(False)
                fp.Value().SetVisible(False)
                for old_drw in old_board_ref_texts.pop(ref, ()):
                    board.Delete(old_drw)

                lx, ly, h_mm, dist, aabb = placed
                txt_obj = _add_silk_text(k, board, ref, lx, ly, h_mm, eff_stroke, face=chosen_face)
                (obs_f if chosen_face == "F" else obs_b).add_placed_box(*aabb)
                placed_text_objs[ref] = (txt_obj, chosen_face, aabb)
                if is_overflow:
                    back_overflow_refs.append(ref)
                placements[ref] = {
                    "ref": ref,
                    "layer": "F.Silkscreen" if chosen_face == "F" else "B.Silkscreen",
                    "x_mm": lx,
                    "y_mm": ly,
                    "height_mm": round(h_mm, 3),
                    "stroke_mm": round(eff_stroke, 3),
                    "angle_deg": 0.0,
                    "dist_mm": round(dist, 3),
                    "overflow": is_overflow,
                }

            # Detect existing small filled silkscreen circles (e.g. from a prior run) so re-runs stay idempotent
            existing_dot_pts: dict[str, list[tuple[float, float]]] = {"F": [], "B": []}
            for drw in board.GetDrawings():
                ln = board.GetLayerName(drw.GetLayer())
                if ln not in ("F.Silkscreen", "B.Silkscreen"):
                    continue
                if drw.Type() == k.PCB_SHAPE_T:
                    shp = k.Cast_to_PCB_SHAPE(drw)
                    if shp.GetShape() == k.SHAPE_T_CIRCLE:
                        r_mm = shp.GetRadius() / NM
                        if 0.05 <= r_mm <= 0.25:
                            c = shp.GetCenter()
                            existing_dot_pts["F" if ln == "F.Silkscreen" else "B"].append((c.x / NM, c.y / NM))

            # Place Pin-1 orientation dots on F.Silkscreen (and B.Silkscreen for back-mounted polarized parts)
            placed_dots: dict[str, dict[str, Any]] = {}
            placed_dot_objs: dict[str, tuple[Any, str, tuple[float, float, float, float]]] = {}
            if add_pin1_dots:
                for ref in ordered_refs:
                    fp = fps_by_ref[ref]
                    pad_count = len(list(fp.Pads()))
                    if not _needs_pin1_dot(ref, pad_count):
                        continue
                    dot_face = "B" if fp.IsFlipped() else "F"
                    p1_chk = _find_pin1_pad(fp, ref)
                    if p1_chk is not None:
                        p1x, p1y = p1_chk.GetPosition().x / NM, p1_chk.GetPosition().y / NM
                        existing_near = next(
                            (
                                (ex, ey)
                                for ex, ey in existing_dot_pts[dot_face]
                                if math.hypot(ex - p1x, ey - p1y) <= 2.30
                            ),
                            None,
                        )
                        if existing_near is not None:
                            placed_dots[ref] = {
                                "ref": ref,
                                "layer": "F.Silkscreen" if dot_face == "F" else "B.Silkscreen",
                                "x_mm": round(existing_near[0], 3),
                                "y_mm": round(existing_near[1], 3),
                                "radius_mm": 0.15,
                            }
                            continue
                    f_obs = obs_f if dot_face == "F" else obs_b
                    res = _place_pin1_dot_for_fp(k, fp, ref, f_obs, eff_stroke, dot_radius_mm=0.15)
                    if res is None:
                        continue
                    dx, dy, aabb = res
                    dot_obj = _add_pin1_dot(k, board, dx, dy, eff_stroke, face=dot_face, radius_mm=0.15)
                    f_obs.add_placed_box(*aabb)
                    placed_dot_objs[ref] = (dot_obj, dot_face, aabb)
                    placed_dots[ref] = {
                        "ref": ref,
                        "layer": "F.Silkscreen" if dot_face == "F" else "B.Silkscreen",
                        "x_mm": dx,
                        "y_mm": dy,
                        "radius_mm": 0.15,
                    }

            if not k.SaveBoard(str(work_pcb), board, True):
                raise RuntimeError(f"KiCad SaveBoard failed for {work_pcb}")

            drc_summary: dict[str, Any] | None = None
            drc_files: list[Path] = []
            if run_drc:
                staged_drc_dir.mkdir(parents=True, exist_ok=True)
                for repair_round in range(3):
                    drc_out = staged_drc_dir / f"drc-silk-{repair_round}.json"
                    dr = run_kicad_drc(
                        work_pcb,
                        drc_out,
                        refill_zones=False,
                        save_board=False,
                    )
                    drc_files.append(drc_out)
                    drc_summary = _summarize_drc(dr, work_pcb)
                    if drc_summary["silk_drc_violations"] == 0 or repair_round == 2:
                        break

                    # Self-heal any residual silkscreen DRC violation on newly added texts or Pin-1 dots
                    bad_refs: dict[str, list[tuple[float, float]]] = {}
                    bad_dots: list[tuple[str, float, float]] = []
                    for viol in dr.get("violations", []):
                        vtype = str(viol.get("type", ""))
                        if not _is_silk_violation(vtype):
                            continue
                        for item in viol.get("items", []):
                            desc = str(item.get("description", ""))
                            pos = item.get("pos", {})
                            vx = float(pos.get("x", 0.0))
                            vy = float(pos.get("y", 0.0))
                            m_txt = _TEXT_ITEM_RE.search(desc)
                            if m_txt and m_txt.group(1) in placed_text_objs:
                                bad_refs.setdefault(m_txt.group(1), []).append((vx, vy))
                            elif "circle" in desc.lower() or "shape" in desc.lower():
                                # Match nearest placed Pin-1 dot within 0.6 mm
                                for dref, dinfo in placed_dots.items():
                                    if math.hypot(dinfo["x_mm"] - vx, dinfo["y_mm"] - vy) <= 0.60:
                                        bad_dots.append((dref, vx, vy))

                    repaired_any = False
                    for dref, vx, vy in bad_dots:
                        if dref not in placed_dot_objs:
                            continue
                        dot_obj, dot_face, aabb = placed_dot_objs.pop(dref)
                        f_obs = obs_f if dot_face == "F" else obs_b
                        f_obs.remove_placed_box(aabb)
                        f_obs.add_extra_hard(sh.Point(vx, vy).buffer(0.42))
                        board.Delete(dot_obj)
                        placed_dots.pop(dref, None)
                        retry_dot = _place_pin1_dot_for_fp(
                            k, fps_by_ref[dref], dref, f_obs, eff_stroke, dot_radius_mm=0.15
                        )
                        if retry_dot is not None:
                            ndx, ndy, naabb = retry_dot
                            new_dot = _add_pin1_dot(k, board, ndx, ndy, eff_stroke, face=dot_face, radius_mm=0.15)
                            f_obs.add_placed_box(*naabb)
                            placed_dot_objs[dref] = (new_dot, dot_face, naabb)
                            placed_dots[dref] = {
                                "ref": dref,
                                "layer": "F.Silkscreen" if dot_face == "F" else "B.Silkscreen",
                                "x_mm": ndx,
                                "y_mm": ndy,
                                "radius_mm": 0.15,
                            }
                        repaired_any = True

                    for rref, pts in bad_refs.items():
                        if rref not in placed_text_objs:
                            continue
                        txt_obj, cur_face, aabb = placed_text_objs.pop(rref)
                        f_obs = obs_f if cur_face == "F" else obs_b
                        f_obs.remove_placed_box(aabb)
                        for vx, vy in pts:
                            f_obs.add_extra_hard(sh.Point(vx, vy).buffer(0.45))
                        board.Delete(txt_obj)
                        placements.pop(rref, None)
                        if rref in back_overflow_refs:
                            back_overflow_refs.remove(rref)

                        pad_count = len(list(fps_by_ref[rref].Pads()))
                        crit = _is_critical_component(rref, pad_count)
                        new_placed = _try_place_ref_on_face(
                            board, rref, cur_face, 8.0 if crit else 3.0, allow_on_anchor=(cur_face == "B")
                        )
                        new_face = cur_face
                        is_ov = cur_face == "B" and not fps_by_ref[rref].IsFlipped()
                        if new_placed is None and cur_face == "F" and allow_back_overflow:
                            for b_rad in (6.0, 14.0, 26.0):
                                new_placed = _try_place_ref_on_face(board, rref, "B", b_rad, allow_on_anchor=True)
                                if new_placed is not None:
                                    new_face = "B"
                                    is_ov = True
                                    break
                        if new_placed is not None:
                            lx, ly, h_mm, dist, naabb = new_placed
                            new_obj = _add_silk_text(k, board, rref, lx, ly, h_mm, eff_stroke, face=new_face)
                            (obs_f if new_face == "F" else obs_b).add_placed_box(*naabb)
                            placed_text_objs[rref] = (new_obj, new_face, naabb)
                            if is_ov:
                                back_overflow_refs.append(rref)
                            placements[rref] = {
                                "ref": rref,
                                "layer": "F.Silkscreen" if new_face == "F" else "B.Silkscreen",
                                "x_mm": lx,
                                "y_mm": ly,
                                "height_mm": round(h_mm, 3),
                                "stroke_mm": round(eff_stroke, 3),
                                "angle_deg": 0.0,
                                "dist_mm": round(dist, 3),
                                "overflow": is_ov,
                            }
                        else:
                            # Restore original footprint fields so labels are never silently erased.
                            fps_by_ref[rref].Reference().SetVisible(orig_ref_visible.get(rref, True))
                            fps_by_ref[rref].Value().SetVisible(orig_val_visible.get(rref, False))
                            if rref not in unplaced_refs:
                                unplaced_refs.append(rref)
                        repaired_any = True

                    if not repaired_any:
                        break
                    if not k.SaveBoard(str(work_pcb), board, True):
                        raise RuntimeError(f"KiCad SaveBoard failed during silk repair for {work_pcb}")

            nonzero_angles = _count_nonzero_silk_angles(k, board)
        finally:
            del board

        front_count = sum(1 for p in placements.values() if p["layer"] == "F.Silkscreen")
        back_count = sum(1 for p in placements.values() if p["layer"] == "B.Silkscreen")
        silk_drc_viols = drc_summary["silk_drc_violations"] if drc_summary is not None else None
        silk_ok = (
            (silk_drc_viols == 0 if run_drc else (silk_drc_viols in (0, None)))
            and len(unplaced_refs) == 0
            and nonzero_angles == 0
        )
        report: dict[str, Any] = {
            "ok": bool(silk_ok),
            "pcb_path": str(final_pcb),
            "total_fitted": len(fitted_refs),
            "front_labels": front_count,
            "back_labels": back_count,
            "back_overflow": len(back_overflow_refs),
            "back_overflow_refs": sorted(back_overflow_refs, key=_natural_ref_key),
            "unplaced_refs": sorted(unplaced_refs, key=_natural_ref_key),
            "pin1_dots": len(placed_dots),
            "effective_min_height_mm": round(eff_min_h, 3),
            "effective_stroke_mm": round(eff_stroke, 3),
            "nonzero_angle_count": nonzero_angles,
            "silk_drc_violations": silk_drc_viols,
            "silk_drc_types": drc_summary["silk_drc_types"] if drc_summary is not None else {},
            "drc": drc_summary,
            "placements": [placements[r] for r in sorted(placements, key=_natural_ref_key)],
            "dots": [placed_dots[r] for r in sorted(placed_dots, key=_natural_ref_key)],
        }

        # Validate and write ALL report/DRC artifacts BEFORE mutating/replacing the PCB
        # so a late publication error (e.g. FileExistsError) never alters the source PCB.
        if out_root is not None:
            if out_root.exists() and not out_root.is_dir():
                raise FileExistsError(f"Output directory path exists and is not a directory: {out_root}")
            out_root.mkdir(parents=True, exist_ok=True)
            if drc_files:
                pub_drc_dir = out_root / "silk-drc"
                _assert_no_symlink_components(pub_drc_dir, root=out_root)
                if pub_drc_dir.exists() and not pub_drc_dir.is_dir():
                    raise FileExistsError(f"Silk DRC directory path exists and is not a directory: {pub_drc_dir}")
                pub_drc_dir.mkdir(parents=True, exist_ok=True)
                for df in drc_files:
                    atomic_write_bytes(pub_drc_dir / df.name, df.read_bytes())
            atomic_write_json(out_root / "silk-report.json", report, indent=2)

        # Atomically publish staged PCB ONLY after authoring, DRC, and all report writes succeed.
        if in_place:
            try:
                mode = src_pcb.stat().st_mode & 0o777
                os.chmod(work_pcb, mode)
            except OSError:
                pass
            os.replace(work_pcb, src_pcb)
        else:
            assert proj_dir is not None
            assert_owned_or_empty_dir(proj_dir)
            mark_dir_owned(staged_proj)
            replace_dir_atomically(staged_proj, proj_dir, require_owned=True)

    print(
        f"[silk] {final_pcb.name}: front={front_count} back_overflow={len(back_overflow_refs)} "
        f"unplaced={len(unplaced_refs)} pin1_dots={len(placed_dots)} "
        f"nonzero_angles={nonzero_angles} silk_drc={report['silk_drc_violations']}",
        file=sys.stderr,
        flush=True,
    )
    return report
