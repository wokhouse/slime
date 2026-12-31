"""KiCad 10 placement I/O. Coordinates on both faces use the absolute front frame."""

from __future__ import annotations

import json
import math
import re
import shutil
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

import shapely as sh

from ._kicad import pcbnew, shape_poly_set_to_shapely
from .config import (
    DEFAULT_COPPER_GAP_NM,
    DEFAULT_EDGE_INSET_NM,
    DEFAULT_GAP_NM,
    NM,
    validate_kicad_nm,
)
from .io_utils import _assert_no_symlink_components, atomic_write_json, copy_kicad_sidecars
from .model import BoardSpec, MovingRuleSpec, NetSpec, ObstacleSpec, PadSpec, PartSpec, Pose
from .nets import classify_net_tier, classify_part_role

_AUTO_NET_RE = re.compile(r"^Net-\([^)]*-([^)]+)\)$", re.IGNORECASE)


def _check_pose(ref: str, pose: Pose) -> Pose:
    if type(pose.x_nm) is not int or type(pose.y_nm) is not int or not math.isfinite(pose.ang_deg):
        raise ValueError(f"{ref}: expected integer nm and a finite angle")
    validate_kicad_nm(pose.x_nm, f"{ref}.x_nm")
    validate_kicad_nm(pose.y_nm, f"{ref}.y_nm")
    return pose


def save_poses_json(path: str | Path, poses: Mapping[str, Pose]) -> Path:
    path = Path(path)
    data = {}
    for ref, q in poses.items():
        _check_pose(ref, q)
        data[ref] = {
            "x_nm": q.x_nm,
            "y_nm": q.y_nm,
            "x_mm": q.x_nm / NM,
            "y_mm": q.y_nm / NM,
            "ang_deg": float(q.ang_deg),
        }
    return atomic_write_json(path, data, indent=2, sort_keys=True)


def load_poses_json(path: str | Path) -> dict[str, Pose]:
    def coord(ref, record, axis):
        if axis + "_nm" in record:
            return record[axis + "_nm"]
        if axis + "_mm" in record:
            val = record[axis + "_mm"]
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"{ref}: {axis}_mm must be a finite number")
            return round(val * NM)
        raise ValueError(f"{ref}: missing {axis}_nm / {axis}_mm")

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"{path}: expected a JSON object mapping references to poses")
    out: dict[str, Pose] = {}
    for ref, q in raw.items():
        if not isinstance(q, Mapping) or "ang_deg" not in q:
            raise ValueError(f"{ref}: pose must be an object containing ang_deg")
        ang = q["ang_deg"]
        if isinstance(ang, bool) or not isinstance(ang, (int, float)) or not math.isfinite(ang):
            raise ValueError(f"{ref}: ang_deg must be a finite number")
        out[ref] = _check_pose(ref, Pose(coord(ref, q, "x"), coord(ref, q, "y"), float(ang)))
    return out


def _pcbnew():
    # Keep the JSON and in-memory APIs usable without the KiCad Python bindings.
    return pcbnew()


def _footprints(board):
    by_ref = {}
    for f in board.GetFootprints():
        ref = f.GetReference()
        if not ref or ref.endswith("?") or ref in by_ref or ref.startswith("OPP_"):
            raise ValueError(f"invalid, reserved or duplicate footprint reference: {ref!r}")
        by_ref[ref] = f
    return by_ref


def _single(poly):
    # SL01 has one polygon slot per pad, fab, and courtyard. Preserve interior
    # holes on single polygons and try exact union before falling back to convex_hull
    # only for genuinely disjoint islands.
    if isinstance(poly, sh.Polygon):
        return poly
    if poly.is_empty:
        return sh.Polygon()
    if isinstance(poly, sh.GeometryCollection):
        polys = [g for g in poly.geoms if isinstance(g, sh.Polygon) and not g.is_empty]
        if len(polys) == 1:
            return polys[0]
        if not polys:
            return sh.Polygon()
        poly = sh.unary_union(polys)
    if isinstance(poly, sh.Polygon):
        return poly
    merged = sh.unary_union(poly)
    if isinstance(merged, sh.Polygon):
        return merged
    return merged.convex_hull


def _body(k, fp, layer):
    shapes = k.SHAPE_POLY_SET()
    fp.TransformFPShapesToPolySet(shapes, layer, 0, 250, k.ERROR_OUTSIDE, False, True)
    if not shapes.OutlineCount():
        return None
    shapes.Simplify()
    # Fab is often an outline of strokes; fill the body interior so component center is occupied.
    geom = _single(shape_poly_set_to_shapely(shapes, unit="nm", fix_invalid=True))
    return sh.Polygon(geom.exterior) if isinstance(geom, sh.Polygon) and not geom.is_empty else geom


def _court(fp, layer, pads, fab):
    native = fp.GetCourtyard(layer)
    if native.OutlineCount():
        return _single(shape_poly_set_to_shapely(native, unit="nm", fix_invalid=True))
    pieces = [g for g in (fab, *(d.poly0 for d in pads)) if g is not None and not g.is_empty]
    fallback = sh.union_all(pieces) if pieces else sh.Polygon()
    if fallback.is_empty:
        fallback = shape_poly_set_to_shapely(fp.GetBoundingHull(), unit="nm", fix_invalid=True)
    return _single(fallback)


def _pads(k, fp, layer):
    pads = []
    for i, d in enumerate(fp.Pads()):
        pos = d.GetPosition()
        shape = sh.Polygon()
        if layer is not None and d.FlashLayer(layer):
            geom = k.SHAPE_POLY_SET()
            d.TransformShapeToPolygon(geom, layer, 0, 250, k.ERROR_OUTSIDE)
            geom.Unfracture()  # Custom pads can encode a hole as a zero-width slit.
            shape = _single(shape_poly_set_to_shapely(geom, unit="nm", fix_invalid=True))
        pads.append(PadSpec(d.GetNumber(), d.GetNetname(), pos.x, pos.y, shape, i))
    return pads


def _net(name, pins, parts):
    tier, weight = classify_net_tier(name, pins, parts)
    if tier > 1:
        # KiCad auto-generated nets wrap pin tokens as `Net-(U4-SW1)`.
        match = _AUTO_NET_RE.match(name)
        if match:
            inner_tier, inner_weight = classify_net_tier(match.group(1), pins, parts)
            if inner_tier < tier:
                tier, weight = inner_tier, inner_weight
    return NetSpec(name, tier, weight, pins)


def _locked(fp, *, fix_groups: bool = True):
    return bool(
        fp.IsLocked()
        or (fix_groups and fp.GetParentGroup())
        or any(p.IsLocked() for p in fp.Pads())
    )


def _clip_to_edge(poly: sh.Geometry, edge: sh.Geometry) -> sh.Geometry:
    """Clip a keepout/rule polygon to the board outline, dropping degenerate boundary artifacts."""
    if poly.is_empty:
        return sh.Polygon()
    clipped = poly.intersection(edge)
    if clipped.is_empty:
        return sh.Polygon()
    if isinstance(clipped, sh.GeometryCollection):
        polys = [g for g in clipped.geoms if isinstance(g, (sh.Polygon, sh.MultiPolygon)) and not g.is_empty]
        if not polys:
            return sh.Polygon()
        clipped = sh.unary_union(polys)
    if not isinstance(clipped, (sh.Polygon, sh.MultiPolygon)) or clipped.is_empty or clipped.area <= 0:
        return sh.Polygon()
    return clipped


def _is_placement_rule_area(zone, cu_layer: int) -> bool:
    """Return True when a KiCad 10 RULE_AREA blocks pads or footprints on `cu_layer`."""
    if not zone.GetIsRuleArea():
        return False
    if not zone.IsOnLayer(cu_layer):
        return False
    return bool(zone.GetDoNotAllowPads() or zone.GetDoNotAllowFootprints())


def _drills(k, fp, face, gap_nm, *, cu_layer=None):
    for i, d in enumerate(fp.Pads()):
        sz = d.GetDrillSize()
        if sz.x > 0 or sz.y > 0:
            hole = k.SHAPE_POLY_SET()
            if not d.TransformHoleToPolygon(hole, 0, 250, k.ERROR_OUTSIDE):
                raise ValueError(f"{fp.GetReference()}: cannot extract drill {i}")
            poly = shape_poly_set_to_shapely(hole, unit="nm", fix_invalid=True, allow_empty=True)
            if poly.is_empty:
                raise ValueError(f"{fp.GetReference()}: empty drill geometry for pad {i}")
            # Include the THT pad's copper annular ring on `cu_layer` so opposite-face
            # SMD parts never land on top of through-hole copper rings or mask apertures.
            if cu_layer is not None and d.FlashLayer(cu_layer):
                cu_s = k.SHAPE_POLY_SET()
                d.TransformShapeToPolygon(cu_s, cu_layer, 0, 250, k.ERROR_OUTSIDE)
                cu_s.Unfracture()
                cu_p = shape_poly_set_to_shapely(cu_s, unit="nm", fix_invalid=True, allow_empty=True)
                if not cu_p.is_empty:
                    poly = _single(sh.unary_union([poly, cu_p]))
            yield ObstacleSpec(
                f"drill:{fp.GetReference()}:{i}",
                face,
                poly,
                gap_nm,
                "drill",
            )


def _opp_array_via_escape_obstacles(ref: str, pads: list[PadSpec], face: str, edge: sh.Geometry) -> list[ObstacleSpec]:
    """Reserve one diagonal dogbone via-escape site per interior connected pad of an opposite-face SMD array (BGA/LGA).

    Interior balls surrounded on all 4 cardinal sides can only escape through a via in the
    diagonal cavity `(x + pitch/2, y + pitch/2)`. Keeping that tiny 0.22 mm radius site clear
    of opposite-face SMD paste pads guarantees clean 0-open via-in-cavity escape without pushing
    decoupling caps outside the ball field.
    """
    if len(pads) < 16:
        return []
    pts = [(p.x0_nm, p.y0_nm) for p in pads]
    nn_dists: list[float] = []
    for i, (xi, yi) in enumerate(pts):
        best = float("inf")
        for j, (xj, yj) in enumerate(pts):
            if i == j:
                continue
            d = math.hypot(xi - xj, yi - yj)
            if 0.25 * NM <= d < best:
                best = d
        if math.isfinite(best):
            nn_dists.append(best)
    if len(nn_dists) < 16:
        return []
    nn_dists.sort()
    pitch_nm = nn_dists[len(nn_dists) // 2]
    if not (0.40 * NM <= pitch_nm <= 1.27 * NM):
        return []
    rad_nm = round(0.22 * NM)
    gap_nm = round(0.08 * NM)
    half_p = round(0.5 * pitch_nm)
    nbr_lim = 1.25 * pitch_nm
    out: list[ObstacleSpec] = []
    for i, pd in enumerate(pads):
        if not pd.net:
            continue
        xi, yi = pts[i]
        # True interior array ball: at least 4 close cardinal neighbors
        n_close = sum(1 for j, (xj, yj) in enumerate(pts) if j != i and math.hypot(xi - xj, yi - yj) <= nbr_lim)
        if n_close < 4:
            continue
        dot = _clip_to_edge(sh.Point(xi + half_p, yi + half_p).buffer(rad_nm, quad_segs=6), edge)
        if not dot.is_empty:
            out.append(ObstacleSpec(f"via_esc:{ref}:{pd.num}", face, dot, gap_nm, "via_escape"))
    return out


def load_kicad_board(
    pcb_path: str | Path,
    face: str = "F",
    *,
    edge_inset_mm: float = DEFAULT_EDGE_INSET_NM / NM,
    gap_mm: float = DEFAULT_GAP_NM / NM,
    copper_gap_mm: float = DEFAULT_COPPER_GAP_NM / NM,
    fix_locked: bool = True,
    fix_groups: bool = True,
    fix_connectors: bool = True,
    fix_mounting: bool = True,
    mount_courtyards_both_faces: bool = False,
    allow_routed: bool = False,
    include_opposite_anchors: bool = True,
) -> BoardSpec:
    """Extract one placement face without writing the board or project settings."""
    if face not in ("F", "B"):
        raise ValueError("face must be F or B")
    if any(not math.isfinite(v) or v < 0 for v in (edge_inset_mm, gap_mm, copper_gap_mm)):
        raise ValueError("inset and gaps must be nonnegative and finite")
    path = Path(pcb_path).resolve(strict=True)
    if not path.is_file() or path.suffix != ".kicad_pcb":
        raise ValueError(f"expected a .kicad_pcb file, got {path}")
    k = _pcbnew()
    board = k.LoadBoard(str(path))
    try:
        has_tracks = bool(board.GetTracks())
        has_filled_zones = any(not z.GetIsRuleArea() and z.IsFilled() for z in board.Zones())
        if not allow_routed and (has_tracks or has_filled_zones):
            raise ValueError("routed, via-bearing, or zone-filled board; pass allow_routed=True to inspect")
        outlines = k.SHAPE_POLY_SET()
        if not board.GetBoardPolygonOutlines(outlines, False):
            raise ValueError(f"invalid or unclosed Edge.Cuts in {path.name}")
        edge = shape_poly_set_to_shapely(outlines, unit="nm", fix_invalid=True)
        allowed = edge.buffer(-edge_inset_mm * NM, join_style="mitre")
        if allowed.is_empty:
            allowed = edge

        cu, court_layer, fab_layer = (
            (k.F_Cu, k.F_CrtYd, k.F_Fab) if face == "F" else (k.B_Cu, k.B_CrtYd, k.B_Fab)
        )
        parts = {}
        obstacles = []
        moving_rules: list[MovingRuleSpec] = []
        face_cu_layer = ("F.Cu",) if face == "F" else ("B.Cu",)
        for i, zone in enumerate(board.Zones()):
            if _is_placement_rule_area(zone, cu):
                raw_poly = shape_poly_set_to_shapely(zone.Outline(), unit="nm", fix_invalid=True, allow_empty=True)
                clipped = _clip_to_edge(raw_poly, edge)
                if not clipped.is_empty:
                    obstacles.append(
                        ObstacleSpec(
                            f"zone{i}:{zone.GetZoneName()}",
                            face,
                            clipped,
                            0,
                            "rule",
                        )
                    )
        pins = defaultdict(list)
        for ref, fp in sorted(_footprints(board).items()):
            side = "B" if fp.IsFlipped() else "F"
            opposite = side != face
            pad_count = len(fp.Pads())
            # Classify by reference prefix without pad_count promotion so high-pin passive test
            # footprints do not trigger mixed ic+passive local-loop promotion in slime.nets.
            role = classify_part_role(ref)
            fixed = (
                opposite
                or (fix_locked and _locked(fp, fix_groups=fix_groups))
                or (fix_connectors and role == "connector")
                or (fix_mounting and role == "mounting")
            )
            if fixed:
                # Drills + their copper annular rings pass through the board even when opposite-face.
                tht_gap_nm = round(max(copper_gap_mm, 0.22 if opposite else copper_gap_mm) * NM)
                obstacles.extend(_drills(k, fp, face, tht_gap_nm, cu_layer=cu if opposite else None))
                # Mounting holes (H*) carry mechanical head/standoff courtyards on BOTH faces.
                if mount_courtyards_both_faces and role == "mounting" and opposite:
                    opp_court_layer = k.F_CrtYd if side == "F" else k.B_CrtYd
                    mc = fp.GetCourtyard(opp_court_layer)
                    if mc.OutlineCount():
                        mc_poly = _clip_to_edge(
                            shape_poly_set_to_shapely(mc, unit="nm", fix_invalid=True, allow_empty=True),
                            edge,
                        )
                        if not mc_poly.is_empty:
                            obstacles.append(
                                ObstacleSpec(f"mount_court:{ref}", face, mc_poly, round(gap_mm * NM), "rule")
                            )
            # Enumerate footprint-owned RULE_AREA zones on BOTH fixed and movable footprints.
            if hasattr(fp, "Zones"):
                for zi, zone in enumerate(fp.Zones()):
                    if _is_placement_rule_area(zone, cu):
                        raw_poly = shape_poly_set_to_shapely(
                            zone.Outline(), unit="nm", fix_invalid=True, allow_empty=True
                        )
                        clipped = _clip_to_edge(raw_poly, edge)
                        if clipped.is_empty:
                            continue
                        zone_id = f"fpzone:{ref}:{zi}"
                        if fixed or opposite:
                            obstacles.append(
                                ObstacleSpec(
                                    zone_id,
                                    face,
                                    clipped,
                                    0,
                                    "rule",
                                )
                            )
                        else:
                            moving_rules.append(
                                MovingRuleSpec(
                                    id=zone_id,
                                    owners=(ref,),
                                    poly0=clipped,
                                    gap_nm=0,
                                    layers=face_cu_layer,
                                    keep_angle_fixed=False,
                                )
                            )
            if opposite and (not include_opposite_anchors or pad_count < 3):
                continue
            pos = fp.GetPosition()
            if opposite:
                # Keep pin positions for attraction, but *no* same-face occupancy; reserve
                # diagonal dogbone via-escape sites for interior pads of dense SMD arrays.
                raw_ref = ref
                ref = "OPP_" + ref
                pads, fab, court = _pads(k, fp, None), None, sh.Polygon()
                if pad_count >= 16 and all(d.GetDrillSize().x == 0 and d.GetDrillSize().y == 0 for d in fp.Pads()):
                    obstacles.extend(_opp_array_via_escape_obstacles(raw_ref, pads, face, edge))
            else:
                pads = _pads(k, fp, cu)
                fab = _body(k, fp, fab_layer)
                court = _court(fp, court_layer, pads, fab)
            parts[ref] = PartSpec(
                ref,
                side,
                fixed,
                not fixed,
                pos.x,
                pos.y,
                fp.GetOrientationDegrees(),
                court,
                pads,
                len(pads) == 2,
                role,
                fab,
            )
            for pad in pads:
                if pad.net and pad.num:
                    pins[pad.net].append((ref, pad.num))
        nets = [_net(name, list(dict.fromkeys(refs)), parts) for name, refs in sorted(pins.items())]
        return BoardSpec(
            path.stem,
            face,
            edge,
            allowed,
            parts,
            obstacles,
            nets,
            round(gap_mm * NM),
            round(copper_gap_mm * NM),
            moving_rules=moving_rules,
        )
    finally:
        del board


def apply_poses_to_kicad(
    src_pcb_path: str | Path,
    dst_pcb_path: str | Path,
    poses: Mapping[str, Pose],
    *,
    copy_project_files: bool = True,
) -> Path:
    """Write a separate board, publishing it only after a native KiCad round trip."""
    src = Path(src_pcb_path).resolve(strict=True)
    if not src.is_file() or src.suffix != ".kicad_pcb":
        raise ValueError(f"expected a .kicad_pcb file, got {src}")
    dst = Path(dst_pcb_path)
    _assert_no_symlink_components(dst)
    if src == dst.resolve() or (dst.exists() and src.samefile(dst)):
        raise ValueError("destination must not be the source board")
    k = _pcbnew()
    dst.parent.mkdir(parents=True, exist_ok=True)
    # Stage on the destination filesystem. Never ask KiCad to save the original,
    # follow a destination symlink, or regenerate project settings.
    with TemporaryDirectory(dir=dst.parent) as tmp:
        work = Path(tmp) / dst.name
        shutil.copyfile(src, work)
        board = k.LoadBoard(str(work))
        try:
            fps = _footprints(board)
            expected = {}
            for ref, fp in fps.items():
                p = fp.GetPosition()
                expected[ref] = Pose(p.x, p.y, fp.GetOrientationDegrees())
            for ref, q in poses.items():
                if ref.startswith("OPP_"):
                    continue
                if ref not in fps:
                    raise ValueError(f"unknown footprint: {ref}")
                expected[ref] = _check_pose(ref, q)
                fps[ref].SetPosition(k.VECTOR2I(q.x_nm, q.y_nm))
                fps[ref].SetOrientationDegrees(q.ang_deg)
            if not k.SaveBoard(str(work), board, True):
                raise RuntimeError(f"KiCad could not save {dst}")
            del fps
        finally:
            # Release the writer SWIG BOARD before loading the verification instance.
            del board

        reloaded = k.LoadBoard(str(work))
        try:
            actual = _footprints(reloaded)
            if actual.keys() != expected.keys():
                raise RuntimeError("KiCad reload changed footprint references")
            for ref, q in expected.items():
                fp = actual[ref]
                p = fp.GetPosition()
                if (
                    abs(p.x - q.x_nm) > 1
                    or abs(p.y - q.y_nm) > 1
                    or abs(math.remainder(fp.GetOrientationDegrees() - q.ang_deg, 360)) > 1e-6
                ):
                    raise RuntimeError(f"KiCad reload pose mismatch: {ref}")
            del actual
        finally:
            del reloaded

        if copy_project_files:
            if src.parent != dst.parent.resolve():
                copy_kicad_sidecars(src, dst.parent, dst_stem=dst.stem, copy_pcb=False)
            elif src.stem != dst.stem:
                for sfx in (".kicad_pro", ".kicad_dru", ".kicad_sch", ".kicad_sym"):
                    s_side = src.with_suffix(sfx)
                    d_side = dst.with_suffix(sfx)
                    if s_side.is_file() and not d_side.exists():
                        shutil.copy2(s_side, d_side)
        work.replace(dst)
    return dst
