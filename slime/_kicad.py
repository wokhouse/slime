"""Unified KiCad 10/11 backend helpers: lazy pcbnew seam, sidecars, polygons, and fast kicad-cli DRC."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from typing import Dict, Iterable, Tuple

import shapely as sh


def get_pcbnew():
    """Lazy-import SWIG pcbnew and apply the SwigPyIterator.next shim once."""
    import pcbnew as k

    if not hasattr(k.SwigPyIterator, "next"):
        k.SwigPyIterator.next = k.SwigPyIterator.__next__
    return k


def shape_poly_set_to_shapely(poly_set, scale: float = 1.0) -> sh.Geometry:
    """Convert KiCad SHAPE_POLY_SET to Shapely geometry (scale=1 for nm, 1/NM for mm)."""
    polys = []
    for i in range(poly_set.OutlineCount()):
        ext = poly_set.Outline(i)
        if ext.PointCount() < 3:
            continue
        ext_pts = [(ext.CPoint(j).x * scale, ext.CPoint(j).y * scale) for j in range(ext.PointCount())]
        holes = []
        for h in range(poly_set.HoleCount(i)):
            hc = poly_set.Hole(i, h)
            if hc.PointCount() >= 3:
                holes.append([(hc.CPoint(j).x * scale, hc.CPoint(j).y * scale) for j in range(hc.PointCount())])
        p = sh.Polygon(ext_pts, holes)
        if not p.is_valid:
            p = p.buffer(0)
        if not p.is_empty and p.area > 0:
            polys.append(p)
    if not polys:
        return sh.Polygon()
    return sh.union_all(polys) if len(polys) > 1 else polys[0]


def copy_kicad_sidecars(
    src_pcb: Path,
    dst_pcb: Path,
    suffixes: Iterable[str] = (".kicad_pro", ".kicad_dru", ".kicad_sch", "fp-lib-table", "sym-lib-table"),
) -> None:
    """Copy KiCad project sidecars safely before SaveBoard/DRC."""
    src_pcb = src_pcb.resolve()
    dst_pcb = dst_pcb.resolve()
    if src_pcb.parent == dst_pcb.parent:
        return
    for item in suffixes:
        if item.startswith("."):
            s = src_pcb.with_suffix(item)
            d = dst_pcb.with_suffix(item)
        else:
            s = src_pcb.parent / item
            d = dst_pcb.parent / item
        if s.is_file() and not d.exists():
            shutil.copy2(s, d)


def _strip_pro_severities_for_connectivity(pro_path: Path) -> None:
    """Set all KiCad DRC rule severities to 'ignore' except unconnected_items (KiCadRoutingTools #420)."""
    if not pro_path.is_file():
        return
    data = json.loads(pro_path.read_text(encoding="utf-8"))
    board = data.setdefault("board", {})
    ds = board.setdefault("design_settings", {})
    sev = ds.setdefault("rule_severities", {})
    for key in list(sev.keys()):
        if key != "unconnected_items":
            sev[key] = "ignore"
    sev["unconnected_items"] = "error"
    pro_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def run_kicad_drc(
    pcb_path: Path,
    out_json: Path,
    *,
    refill: bool = True,
    save_board: bool = True,
    fast_connectivity_only: bool = False,
    timeout_s: float = 120.0,
) -> Dict:
    """Run `kicad-cli pcb drc` with optional fast connectivity-only severity stripping."""
    pcb_path = Path(pcb_path)
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    if out_json.is_symlink():
        out_json.unlink()

    if fast_connectivity_only:
        with TemporaryDirectory(dir=pcb_path.parent) as tmp:
            work_pcb = Path(tmp) / pcb_path.name
            shutil.copy2(pcb_path, work_pcb)
            copy_kicad_sidecars(pcb_path, work_pcb, suffixes=(".kicad_pro", ".kicad_dru"))
            _strip_pro_severities_for_connectivity(work_pcb.with_suffix(".kicad_pro"))
            cmd = ["kicad-cli", "pcb", "drc", "--format", "json", "--severity-all", "-o", str(out_json)]
            if refill:
                cmd.append("--refill-zones")
            cmd.append(str(work_pcb))
            subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=timeout_s)
    else:
        cmd = [
            "kicad-cli", "pcb", "drc",
            "--format", "json",
            "--all-track-errors",
            "--severity-all",
            "--schematic-parity",
            "-o", str(out_json),
        ]
        if refill:
            cmd.append("--refill-zones")
        if save_board:
            cmd.append("--save-board")
        cmd.append(str(pcb_path))
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=timeout_s)

    return json.loads(out_json.read_text(encoding="utf-8"))
