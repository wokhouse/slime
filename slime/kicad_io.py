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

from .model import NM, BoardSpec, NetSpec, ObstacleSpec, PadSpec, PartSpec, Pose


def _polygon(q):
    def ring(v):
        return [(v.CPoint(i).x, v.CPoint(i).y) for i in range(v.PointCount())]

    polys = []
    for i in range(q.OutlineCount()):
        p = sh.Polygon(ring(q.Outline(i)), [ring(q.Hole(i, j)) for j in range(q.HoleCount(i))])
        if not p.is_valid or not p.area:
            raise ValueError("invalid or empty contour")
        polys.append(p)
    if not polys:
        raise ValueError("geometry required")
    return sh.union_all(polys)


def _check_pose(ref: str, pose: Pose) -> Pose:
    if type(pose.x_nm) is not int or type(pose.y_nm) is not int or not math.isfinite(pose.ang_deg):
        raise ValueError(f"{ref}: expected integer nm and a finite angle")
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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return path


def load_poses_json(path: str | Path) -> dict[str, Pose]:
    def coord(record, axis):
        if axis + "_nm" in record:
            return record[axis + "_nm"]
        return round(record[axis + "_mm"] * NM)

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        ref: _check_pose(ref, Pose(coord(q, "x"), coord(q, "y"), float(q["ang_deg"])))
        for ref, q in data.items()
    }


def _pcbnew():
    # Keep the JSON and in-memory APIs usable without the KiCad Python bindings.
    import pcbnew as k

    if not hasattr(k.SwigPyIterator, "next"):
        k.SwigPyIterator.next = k.SwigPyIterator.__next__
    return k


def _footprints(board):
    by_ref = {}
    for f in board.GetFootprints():
        ref = f.GetReference()
        if not ref or ref.endswith("?") or ref in by_ref or ref.startswith("OPP_"):
            raise ValueError(f"invalid, reserved or duplicate footprint reference: {ref!r}")
        by_ref[ref] = f
    return by_ref


def _single(poly):
    # SL01 has just one polygon slot per pad, fab and courtyard. Enclose
    # disconnected islands conservatively rather than discarding any of them.
    return poly if isinstance(poly, sh.Polygon) else poly.convex_hull


def _body(k, fp, layer):
    shapes = k.SHAPE_POLY_SET()
    fp.TransformFPShapesToPolySet(shapes, layer, 0, 250, k.ERROR_OUTSIDE, False, True)
    if not shapes.OutlineCount():
        return None
    shapes.Simplify()
    # Fab is often an outline of strokes; its interior is occupied as well.
    return sh.Polygon(_single(_polygon(shapes)).exterior)


def _court(fp, layer, pads, fab):
    native = fp.GetCourtyard(layer)
    if native.OutlineCount():
        return _single(_polygon(native))
    fallback = sh.union_all([fab, *(d.poly0 for d in pads)])
    if fallback.is_empty:
        fallback = _polygon(fp.GetBoundingHull())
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
            shape = _single(_polygon(geom))
        pads.append(PadSpec(d.GetNumber(), d.GetNetname(), pos.x, pos.y, shape, i))
    return pads


_CRITICAL = re.compile(
    r"(?:^|[^A-Z])(?:SW[AB]?|LX[AB]?|BST|BOOT(?:STRAP)?|ANT(?:ENNA)?|RF(?:IN|OUT)?|"
    r"XTAL|OSC|DP|DM)(?![A-Z])|USB_?D"
)
_BUS = re.compile(r"VBUS|VBAT|VDD|VCC|3V3|5V|I2S|SPI|I2C|SDA|SCL|CLK|HP_|DAC|AMP|_[PN]$")


def _net(name, pins, parts):
    signal = name.rsplit("/", 1)[-1].upper()
    roles = {parts[ref].role for ref, _ in pins}
    local = 2 <= len(pins) <= 3 and "ic" in roles and not roles.isdisjoint({"cap", "inductor"})
    if signal in {"GND", "AGND", "DGND", "PGND"}:
        tier, weight = 3, 1.0
    elif local or _CRITICAL.search(signal):
        tier, weight = 1, 16.0
    elif _BUS.search(signal):
        tier, weight = 2, 10.0
    else:
        tier, weight = 3, 4.0
    return NetSpec(name, tier, weight, pins)


def _role(ref):
    prefix = ref.upper()
    if prefix.startswith(("J", "P", "CON", "USB", "SW", "BTN")):
        return "connector"
    if prefix.startswith(("H", "MH", "TP", "FID")):
        return "mounting"
    if prefix.startswith(("U", "IC")):
        return "ic"
    if prefix.startswith("C"):
        return "cap"
    if prefix.startswith("L") and not prefix.startswith("LED"):
        return "inductor"
    return "passive"


def _locked(fp):
    return bool(fp.IsLocked() or fp.GetParentGroup() or any(p.IsLocked() for p in fp.Pads()))


def _drills(k, fp, face, gap_nm):
    for i, d in enumerate(fp.Pads()):
        if d.GetDrillSize().x:
            hole = k.SHAPE_POLY_SET()
            if not d.TransformHoleToPolygon(hole, 0, 250, k.ERROR_OUTSIDE):
                raise ValueError(f"{fp.GetReference()}: cannot extract drill {i}")
            yield ObstacleSpec(f"drill:{fp.GetReference()}:{i}", face, _polygon(hole), gap_nm, "drill")


def load_kicad_board(
    pcb_path: str | Path,
    face: str = "F",
    *,
    edge_inset_mm: float = 0.5,
    gap_mm: float = 0.25,
    copper_gap_mm: float = 0.15,
    fix_locked: bool = True,
    fix_connectors: bool = True,
    fix_mounting: bool = True,
    allow_routed: bool = False,
    include_opposite_anchors: bool = True,
) -> BoardSpec:
    """Extract one placement face without writing the board or project settings."""
    if face not in ("F", "B"):
        raise ValueError("face must be F or B")
    if any(not math.isfinite(v) or v < 0 for v in (edge_inset_mm, gap_mm, copper_gap_mm)):
        raise ValueError("inset and gaps must be nonnegative and finite")
    k = _pcbnew()
    path = Path(pcb_path).resolve(strict=True)
    board = k.LoadBoard(str(path))
    if not allow_routed and board.GetTracks():
        raise ValueError("routed or via-bearing board; pass allow_routed=True to inspect")
    outlines = k.SHAPE_POLY_SET()
    if not board.GetBoardPolygonOutlines(outlines, False):
        raise ValueError("invalid Edge.Cuts")
    edge = _polygon(outlines)
    allowed = edge.buffer(-edge_inset_mm * NM, join_style="mitre")
    if allowed.is_empty:
        allowed = edge

    cu, court_layer, fab_layer = (k.F_Cu, k.F_CrtYd, k.F_Fab) if face == "F" else (k.B_Cu, k.B_CrtYd, k.B_Fab)
    parts = {}
    obstacles = []
    for i, zone in enumerate(board.Zones()):
        if (
            zone.GetIsRuleArea()
            and zone.IsOnLayer(cu)
            and (zone.GetDoNotAllowPads() or zone.GetDoNotAllowFootprints())
        ):
            obstacles.append(
                ObstacleSpec(f"zone{i}:{zone.GetZoneName()}", face, _polygon(zone.Outline()), 0, "rule")
            )
    pins = defaultdict(list)
    for ref, fp in sorted(_footprints(board).items()):
        if hasattr(fp, "Zones"):
            for zi, zone in enumerate(fp.Zones()):
                if (
                    zone.GetIsRuleArea()
                    and zone.IsOnLayer(cu)
                    and (zone.GetDoNotAllowPads() or zone.GetDoNotAllowFootprints())
                ):
                    obstacles.append(
                        ObstacleSpec(f"fpzone:{ref}:{zi}:{zone.GetZoneName()}", face, _polygon(zone.Outline()), 0, "rule")
                    )
        side = "B" if fp.IsFlipped() else "F"
        opposite = side != face
        role = _role(ref)
        fixed = (
            opposite
            or (fix_locked and _locked(fp))
            or (fix_connectors and role == "connector")
            or (fix_mounting and role == "mounting")
        )
        if fixed:
            # Drills pass through the board even when their owner isn't an anchor.
            obstacles.extend(_drills(k, fp, face, round(copper_gap_mm * NM)))
        if opposite and (not include_opposite_anchors or len(fp.Pads()) < 3):
            continue
        pos = fp.GetPosition()
        if opposite:
            # Keep pin positions for attraction, but *no* same-face occupancy.
            ref = "OPP_" + ref
            pads, fab, court = _pads(k, fp, None), None, sh.Polygon()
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
        path.stem, face, edge, allowed, parts, obstacles, nets, round(gap_mm * NM), round(copper_gap_mm * NM)
    )


def apply_poses_to_kicad(
    src_pcb_path: str | Path,
    dst_pcb_path: str | Path,
    poses: Mapping[str, Pose],
    *,
    copy_project_files: bool = True,
) -> Path:
    """Write a separate board, publishing it only after a native KiCad round trip."""
    src = Path(src_pcb_path).resolve(strict=True)
    dst = Path(dst_pcb_path)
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
        reloaded = k.LoadBoard(str(work))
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
        if copy_project_files and src.parent != dst.parent.resolve():
            for suffix in (".kicad_pro", ".kicad_dru"):
                sibling = src.with_suffix(suffix)
                if sibling.is_file():
                    shutil.copy2(sibling, work.with_suffix(suffix))
                    work.with_suffix(suffix).replace(dst.with_suffix(suffix))
        work.replace(dst)
    return dst
