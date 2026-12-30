"""Pure-Python Specctra `.dsn`/`.ses` parser, KiCad sidecar loader, and writer (zero Java/pcbnew)."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import shapely as sh
from shapely.affinity import rotate, scale, translate

from slime._kicad import _has_direct_child, _strip_subforms, iter_top_level_sexpr_spans
from slime.compat._board_builder import (
    NeutralBoardSpec,
    NeutralKeepoutSpec,
    NeutralObstacleSpec,
    NeutralPadSpec,
    build_extracted_board,
    call_route_inmem,
    layer_stack_sort_key,
    stitch_gnd_vias,
)
from slime.io_utils import atomic_write_text
from slime.route.config import InMemRouteResult, RouteConfig

_UNIT_TO_MM: Dict[str, float] = {
    "mm": 1.0,
    "um": 0.001,
    "cm": 10.0,
    "inch": 25.4,
    "in": 25.4,
    "mil": 0.0254,
}

_SAFE_ATOM_RE = re.compile(r"^[A-Za-z0-9_.\-+:$]+$")
_SEXPR_WS_RE = re.compile(r"\s+")
_SEXPR_ATOM_RE = re.compile(r"[^\s()]+")
_DRU_NUM_UNIT_RE = re.compile(r"^([0-9]+(?:\.[0-9]+)?)\s*(mm|um|mil|in|inch)?$", re.IGNORECASE)
_DRU_COMMENT_RE = re.compile(r"#[^\n]*")


def quote_sexpr_atom(value: str, *, string_quote: str = '"') -> str:
    """Quote a Specctra atom when needed, preserving leading `/` and special characters."""
    s = str(value)
    if s and _SAFE_ATOM_RE.match(s) and not s.startswith("/"):
        return s
    escaped = s.replace("\\", "\\\\").replace(string_quote, f"\\{string_quote}")
    return f"{string_quote}{escaped}{string_quote}"


def parse_sexpr(text: str) -> List[Any]:
    """Quote- and escape-aware Specctra S-expression parser returning nested Python lists/strings."""
    n = len(text)
    i = 0
    stack: List[List[Any]] = []
    roots: List[Any] = []
    string_quote = '"'
    ws_match = _SEXPR_WS_RE.match
    atom_match = _SEXPR_ATOM_RE.match

    while i < n:
        m_ws = ws_match(text, i)
        if m_ws is not None:
            i = m_ws.end()
            if i >= n:
                break
        ch = text[i]
        if ch == "#":
            # Line comment (rare, seen in some .rules/.kicad_dru files)
            nl = text.find("\n", i + 1)
            i = n if nl < 0 else nl + 1
            continue
        if ch == "(":
            lst: List[Any] = []
            if stack:
                stack[-1].append(lst)
            else:
                roots.append(lst)
            stack.append(lst)
            i += 1
            continue
        if ch == ")":
            if stack:
                finished = stack.pop()
                # Honor (string_quote ...) directive if encountered inside (parser ...)
                if (
                    len(finished) == 2
                    and isinstance(finished[0], str)
                    and finished[0].lower() == "string_quote"
                    and isinstance(finished[1], str)
                    and len(finished[1]) == 1
                ):
                    string_quote = finished[1]
            i += 1
            continue
        # Inside `(string_quote ")`, the single delimiter character is a literal atom, not a string opener.
        if (
            stack
            and len(stack[-1]) == 1
            and isinstance(stack[-1][0], str)
            and stack[-1][0].lower() == "string_quote"
            and (i + 1 >= n or text[i + 1].isspace() or text[i + 1] == ")")
        ):
            stack[-1].append(ch)
            i += 1
            continue
        if ch == string_quote or ch == '"':
            q = ch
            i += 1
            # Fast path when no escape occurs before closing quote
            end_q = text.find(q, i)
            bs = text.find("\\", i, end_q if end_q >= 0 else n)
            if end_q >= 0 and bs < 0:
                tok = text[i:end_q]
                i = end_q + 1
            else:
                buf: List[str] = []
                while i < n:
                    c = text[i]
                    if c == "\\" and i + 1 < n:
                        buf.append(text[i + 1])
                        i += 2
                        continue
                    if c == q:
                        i += 1
                        break
                    buf.append(c)
                    i += 1
                tok = "".join(buf)
            if stack:
                stack[-1].append(tok)
            else:
                roots.append(tok)
            continue
        # Bare atom
        m_atom = atom_match(text, i)
        if m_atom is None:
            i += 1
            continue
        tok = m_atom.group(0)
        i = m_atom.end()
        if stack:
            stack[-1].append(tok)
        else:
            roots.append(tok)

    return roots


def _head(node: Any) -> str:
    if isinstance(node, list) and node and isinstance(node[0], str):
        return node[0].lower()
    return ""


def _children(node: Any, head_name: str) -> List[List[Any]]:
    if not isinstance(node, list):
        return []
    target = head_name.lower()
    return [c for c in node[1:] if isinstance(c, list) and _head(c) == target]


def _child(node: Any, head_name: str) -> Optional[List[Any]]:
    found = _children(node, head_name)
    return found[0] if found else None


def _as_float(tok: Any, default: float = 0.0) -> float:
    try:
        return float(tok)
    except (TypeError, ValueError):
        return default


@dataclass
class SpecctraLayer:
    name: str
    layer_type: str = "signal"
    index: int = 0


@dataclass
class SpecctraPadstackShape:
    layer: str
    geom: sh.Geometry


@dataclass
class SpecctraPadstack:
    name: str
    shapes: List[SpecctraPadstackShape] = field(default_factory=list)
    drill_mm: Optional[Tuple[float, float]] = None


@dataclass
class SpecctraPin:
    padstack: str
    number: str
    xy_mm: Tuple[float, float]
    rotation_deg: float = 0.0


@dataclass
class SpecctraImage:
    name: str
    pins: List[SpecctraPin] = field(default_factory=list)
    keepouts: List[Tuple[str, sh.Geometry, str]] = field(default_factory=list)  # (kind, geom, layer)


@dataclass
class SpecctraPlacement:
    component: str
    reference: str
    xy_mm: Tuple[float, float]
    side: str = "front"
    rotation_deg: float = 0.0


@dataclass
class SpecctraKeepout:
    kind: str  # keepout | via_keepout | wire_keepout | place_keepout
    layer: str  # layer name or "signal"
    geom: sh.Geometry


@dataclass
class SpecctraWire:
    layer: str
    width_mm: float
    coords_mm: List[Tuple[float, float]]
    net: str = ""
    locked: bool = True


@dataclass
class SpecctraVia:
    padstack: str
    xy_mm: Tuple[float, float]
    net: str = ""
    locked: bool = True


@dataclass
class SpecctraNet:
    name: str
    pins: List[Tuple[str, str]] = field(default_factory=list)  # (ref, pin_num)


@dataclass
class SpecctraNetClass:
    name: str
    nets: List[str] = field(default_factory=list)
    width_mm: Optional[float] = None
    clearance_mm: Optional[float] = None
    via_padstack: Optional[str] = None


@dataclass
class SpecctraDesign:
    name: str
    source_path: Path
    unit: str = "um"
    resolution: float = 10.0
    has_explicit_unit: bool = False
    flip_y: bool = True
    layers: List[SpecctraLayer] = field(default_factory=list)
    boundary: Optional[sh.Geometry] = None
    keepouts: List[SpecctraKeepout] = field(default_factory=list)
    default_width_mm: float = 0.2
    default_clearance_mm: float = 0.15
    min_track_width_mm: float = 0.0
    min_clearance_mm: float = 0.0
    min_via_od_mm: float = 0.0
    min_via_drill_mm: float = 0.0
    min_via_annular_mm: float = 0.0
    edge_clearance_mm: float = 0.3
    hole_clearance_mm: float = 0.2
    hole_to_hole_mm: float = 0.25
    slot_clearance_mm: float = 0.0
    via_padstack_name: str = "Via[0-1]_600:300_um"
    via_od_mm: float = 0.6
    via_drill_mm: float = 0.3
    images: Dict[str, SpecctraImage] = field(default_factory=dict)
    padstacks: Dict[str, SpecctraPadstack] = field(default_factory=dict)
    placements: Dict[str, SpecctraPlacement] = field(default_factory=dict)
    nets: Dict[str, SpecctraNet] = field(default_factory=dict)
    classes: Dict[str, SpecctraNetClass] = field(default_factory=dict)
    wires: List[SpecctraWire] = field(default_factory=list)
    vias: List[SpecctraVia] = field(default_factory=list)
    holes: List[sh.Geometry] = field(default_factory=list)
    slot_holes: List[sh.Geometry] = field(default_factory=list)
    footprint_clearances_mm: Dict[str, float] = field(default_factory=dict)
    pad_clearances_mm: Dict[Tuple[str, str], float] = field(default_factory=dict)
    pour_nets: Set[str] = field(default_factory=set)
    sidecars: List[Path] = field(default_factory=list)

    @property
    def mm_per_coord(self) -> float:
        base = _UNIT_TO_MM.get(self.unit.lower(), 0.001)
        if self.has_explicit_unit:
            return base
        return base / max(self.resolution, 1e-9)

    def to_mm_xy(self, x: float, y: float) -> Tuple[float, float]:
        s = self.mm_per_coord
        return (x * s, (-y * s) if self.flip_y else (y * s))


def _shape_to_geom(
    shape_node: List[Any],
    scale_mm: float,
    flip_y: bool,
    *,
    closed_path_as_polygon: bool = False,
) -> Tuple[str, Optional[sh.Geometry]]:
    """Parse a Specctra `(polygon|rect|circle|path <layer> ...)` shape into Shapely geometry (mm)."""
    kind = _head(shape_node)
    if len(shape_node) < 3:
        return ("", None)
    layer = str(shape_node[1])
    nums = [_as_float(tok) for tok in shape_node[2:]]
    sy = -scale_mm if flip_y else scale_mm

    if kind == "rect" and len(nums) >= 4:
        x1, y1, x2, y2 = nums[0] * scale_mm, nums[1] * sy, nums[2] * scale_mm, nums[3] * sy
        return (layer, sh.box(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))

    if kind == "circle":
        if len(nums) >= 3:
            diam = nums[0] * scale_mm
            cx, cy = nums[1] * scale_mm, nums[2] * sy
        elif len(nums) >= 1:
            diam = nums[0] * scale_mm
            cx, cy = 0.0, 0.0
        else:
            return (layer, None)
        return (layer, sh.Point(cx, cy).buffer(max(1e-4, diam / 2.0), quad_segs=16))

    if kind == "polygon" and len(nums) >= 7:
        # (polygon <layer> <aperture_width> x1 y1 x2 y2 ...)
        aperture_mm = nums[0] * scale_mm
        pts = [(nums[i] * scale_mm, nums[i + 1] * sy) for i in range(1, len(nums) - 1, 2)]
        if len(pts) < 3:
            return (layer, None)
        poly = sh.Polygon(pts)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if not poly.is_empty and aperture_mm > 1e-6:
            poly = poly.buffer(aperture_mm / 2.0, quad_segs=8)
        return (layer, poly if not poly.is_empty else None)

    if kind == "path" and len(nums) >= 5:
        width_mm = nums[0] * scale_mm
        pts = [(nums[i] * scale_mm, nums[i + 1] * sy) for i in range(1, len(nums) - 1, 2)]
        if len(pts) < 2:
            return (layer, None)
        # KiCad exports board outlines & cutouts as `(boundary (path pcb 0 x1 y1 ... x1 y1))`
        if closed_path_as_polygon and width_mm <= 1e-6 and len(pts) >= 3:
            poly = sh.Polygon(pts)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if not poly.is_empty and poly.area > 0.0:
                return (layer, poly)
        line = sh.LineString(pts)
        return (layer, line.buffer(max(1e-4, width_mm / 2.0), quad_segs=12))

    return (layer, None)


def _parse_rules_block(node: List[Any], scale_mm: float) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Extract `(width_mm, clearance_mm, edge_clearance_mm)` from a `(rule ...)` node."""
    width_mm: Optional[float] = None
    clr_mm: Optional[float] = None
    edge_mm: Optional[float] = None
    for sub in node[1:]:
        if not isinstance(sub, list) or len(sub) < 2:
            continue
        h = _head(sub)
        if h == "width":
            width_mm = _as_float(sub[1]) * scale_mm
        elif h in ("clear", "clearance"):
            val = _as_float(sub[1]) * scale_mm
            tag = " ".join(str(x).lower() for x in sub[2:])
            if "edge" in tag:
                edge_mm = val
            else:
                clr_mm = max(clr_mm, val) if clr_mm is not None else val
    return width_mm, clr_mm, edge_mm


def _infer_via_dims(name: str) -> Tuple[Optional[float], Optional[float]]:
    """Infer `(via_od_mm, drill_mm)` from KiCad-style padstack name like `Via[0-1]_600:300_um`."""
    m = re.search(r"([0-9]+(?:\.[0-9]+)?):([0-9]+(?:\.[0-9]+)?)_(um|mm|mil)", name, re.IGNORECASE)
    if not m:
        return (None, None)
    factor = _UNIT_TO_MM.get(m.group(3).lower(), 0.001)
    return (float(m.group(1)) * factor, float(m.group(2)) * factor)


def split_design_spec(spec: Union[str, Path]) -> Tuple[Path, List[Path]]:
    """Split a Freerouting `+`-delimited `-de board.dsn+board.rules+board.kicad_dru` spec."""
    raw = str(spec)
    parts = [p.strip() for p in raw.split("+") if p.strip()]
    if not parts:
        raise ValueError("Empty design path specification")
    return Path(parts[0]), [Path(p) for p in parts[1:]]


def _enforce_hard_minima(design: SpecctraDesign) -> None:
    """Enforce hard board minima (`>=`) after all sidecars, defaults, and netclass updates."""
    if design.min_track_width_mm > 0:
        design.default_width_mm = max(design.default_width_mm, design.min_track_width_mm)
        for nc in design.classes.values():
            if nc.width_mm is not None and nc.width_mm > 0:
                nc.width_mm = max(nc.width_mm, design.min_track_width_mm)
    if design.min_clearance_mm > 0:
        design.default_clearance_mm = max(design.default_clearance_mm, design.min_clearance_mm)
        for nc in design.classes.values():
            if nc.clearance_mm is not None and nc.clearance_mm > 0:
                nc.clearance_mm = max(nc.clearance_mm, design.min_clearance_mm)
    if design.min_via_drill_mm > 0:
        design.via_drill_mm = max(design.via_drill_mm, design.min_via_drill_mm)
    annular_floor = design.via_drill_mm + (
        2.0 * design.min_via_annular_mm if design.min_via_annular_mm > 0 else 0.05
    )
    design.via_od_mm = max(design.via_od_mm, design.min_via_od_mm, annular_floor)


def _apply_rules_text(design: SpecctraDesign, text: str) -> None:
    roots = parse_sexpr(text)
    for root in roots:
        if not isinstance(root, list):
            continue
        res_node = _child(root, "resolution")
        unit = design.unit
        res = design.resolution
        if res_node and len(res_node) >= 3:
            unit = str(res_node[1]).lower()
            res = max(1e-9, _as_float(res_node[2], res))
        scale_mm = _UNIT_TO_MM.get(unit, 0.001) / res
        for rule in _children(root, "rule"):
            w, c, e = _parse_rules_block(rule, scale_mm)
            if w and w > 0:
                design.default_width_mm = w
            if c and c > 0:
                design.default_clearance_mm = c
            if e and e > 0:
                design.edge_clearance_mm = e
        for cls in _children(root, "class"):
            if len(cls) < 2:
                continue
            cname = str(cls[1])
            nc = design.classes.setdefault(cname, SpecctraNetClass(name=cname))
            for tok in cls[2:]:
                if isinstance(tok, str):
                    if tok not in nc.nets:
                        nc.nets.append(tok)
                elif isinstance(tok, list) and _head(tok) == "rule":
                    w, c, _ = _parse_rules_block(tok, scale_mm)
                    if w and w > 0:
                        nc.width_mm = w
                    if c and c > 0:
                        nc.clearance_mm = c


def _apply_rules_sidecar(design: SpecctraDesign, path: Path) -> None:
    _apply_rules_text(design, path.read_text(encoding="utf-8", errors="replace"))


def _parse_dru_length_mm(tokens: Sequence[Any]) -> Optional[float]:
    """Parse a KiCad `.kicad_dru` length like `0.25mm`, `150um`, or `0.25 mm` into mm."""
    if not tokens:
        return None
    joined = " ".join(str(t) for t in tokens[:2]).strip()
    m = _DRU_NUM_UNIT_RE.match(joined)
    if not m:
        m = _DRU_NUM_UNIT_RE.match(str(tokens[0]).strip())
    if not m:
        return None
    val = float(m.group(1))
    unit = (m.group(2) or "mm").lower()
    return val * _UNIT_TO_MM.get(unit, 1.0)


def _apply_kicad_dru_text(design: SpecctraDesign, raw_txt: str) -> None:
    """Parse KiCad `.kicad_dru` rules safely (stripping `#` comments and scoping conditional rules)."""
    dru_txt = _DRU_COMMENT_RE.sub("", raw_txt)
    roots = parse_sexpr(dru_txt)
    for node in roots:
        if not isinstance(node, list) or _head(node) != "rule":
            continue
        cond_node = _child(node, "condition")
        cond_str = " ".join(str(x) for x in cond_node[1:]).lower() if cond_node else ""
        is_conditional = bool(cond_str.strip())
        is_inner_or_slot = is_conditional and any(
            tok in cond_str for tok in ("in1", "in2", "in3", "in4", "inner", "slot", "oblong")
        )
        for cnode in _children(node, "constraint"):
            if len(cnode) < 3:
                continue
            ckind = str(cnode[1]).lower()
            min_node = _child(cnode, "min")
            if not min_node or len(min_node) < 2:
                continue
            val_mm = _parse_dru_length_mm(min_node[1:])
            if val_mm is None or val_mm <= 0:
                continue
            if is_conditional:
                if ckind == "hole_clearance" and is_inner_or_slot:
                    design.slot_clearance_mm = max(design.slot_clearance_mm, val_mm)
                continue
            if ckind == "hole_clearance":
                design.hole_clearance_mm = max(design.hole_clearance_mm, val_mm)
            elif ckind == "hole_to_hole":
                design.hole_to_hole_mm = max(design.hole_to_hole_mm, val_mm)
            elif ckind == "edge_clearance":
                design.edge_clearance_mm = max(design.edge_clearance_mm, val_mm)
            elif ckind == "clearance":
                design.min_clearance_mm = max(design.min_clearance_mm, val_mm)
                design.default_clearance_mm = max(design.default_clearance_mm, val_mm)
            elif ckind == "track_width":
                design.min_track_width_mm = max(design.min_track_width_mm, val_mm)
                design.default_width_mm = max(design.default_width_mm, val_mm)
            elif ckind == "via_diameter":
                design.min_via_od_mm = max(design.min_via_od_mm, val_mm)
                design.via_od_mm = max(design.via_od_mm, val_mm)
            elif ckind in ("via_hole", "hole_size"):
                design.min_via_drill_mm = max(design.min_via_drill_mm, val_mm)
                design.via_drill_mm = max(design.via_drill_mm, val_mm)
            elif ckind == "annular_width":
                design.min_via_annular_mm = max(design.min_via_annular_mm, val_mm)


def _apply_kicad_dru_sidecar(design: SpecctraDesign, path: Path) -> None:
    _apply_kicad_dru_text(design, path.read_text(encoding="utf-8", errors="replace"))


def _apply_kicad_pro_text(design: SpecctraDesign, raw_txt: str) -> None:
    try:
        data = json.loads(raw_txt)
    except json.JSONDecodeError:
        return
    if not isinstance(data, dict):
        return
    # Read board.design_settings.rules that Specctra DSN loses (hard minima & clearances)
    board_cfg = data.get("board")
    if isinstance(board_cfg, dict):
        ds = board_cfg.get("design_settings")
        rules = ds.get("rules") if isinstance(ds, dict) else None
        if isinstance(rules, dict):
            mtw = rules.get("min_track_width")
            if isinstance(mtw, (int, float)) and not isinstance(mtw, bool) and mtw > 0:
                val = float(mtw)
                design.min_track_width_mm = max(design.min_track_width_mm, val)
                design.default_width_mm = max(design.min_track_width_mm, val)
            mc = rules.get("min_clearance")
            if isinstance(mc, (int, float)) and not isinstance(mc, bool) and mc > 0:
                val = float(mc)
                design.min_clearance_mm = max(design.min_clearance_mm, val)
                design.default_clearance_mm = max(design.default_clearance_mm, val)
            mec = rules.get("min_copper_edge_clearance")
            if isinstance(mec, (int, float)) and not isinstance(mec, bool) and mec > 0:
                design.edge_clearance_mm = max(design.edge_clearance_mm, float(mec))
            mhc = rules.get("min_hole_clearance")
            if isinstance(mhc, (int, float)) and not isinstance(mhc, bool) and mhc > 0:
                design.hole_clearance_mm = max(design.hole_clearance_mm, float(mhc))
            mh2h = rules.get("min_hole_to_hole")
            if isinstance(mh2h, (int, float)) and not isinstance(mh2h, bool) and mh2h > 0:
                design.hole_to_hole_mm = max(design.hole_to_hole_mm, float(mh2h))
            mva = rules.get("min_via_annular_width")
            if isinstance(mva, (int, float)) and not isinstance(mva, bool) and mva > 0:
                design.min_via_annular_mm = max(design.min_via_annular_mm, float(mva))
            mtd = rules.get("min_through_hole_diameter")
            if isinstance(mtd, (int, float)) and not isinstance(mtd, bool) and mtd > 0:
                design.min_via_drill_mm = max(design.min_via_drill_mm, float(mtd))
            mvd = rules.get("min_via_diameter")
            if isinstance(mvd, (int, float)) and not isinstance(mvd, bool) and mvd > 0:
                design.min_via_od_mm = max(design.min_via_od_mm, float(mvd))

    ns = data.get("net_settings")
    if isinstance(ns, dict):
        for cls in ns.get("classes") or ():
            if not isinstance(cls, dict) or not cls.get("name"):
                continue
            cname = str(cls["name"])
            nc = design.classes.setdefault(cname, SpecctraNetClass(name=cname))
            if isinstance(cls.get("track_width"), (int, float)) and not isinstance(cls.get("track_width"), bool) and cls["track_width"] > 0:
                nc.width_mm = float(cls["track_width"])
            if isinstance(cls.get("clearance"), (int, float)) and not isinstance(cls.get("clearance"), bool) and cls["clearance"] > 0:
                nc.clearance_mm = float(cls["clearance"])
            if cname.lower() == "default":
                vd = cls.get("via_diameter")
                vdr = cls.get("via_drill")
                if (
                    isinstance(vd, (int, float))
                    and not isinstance(vd, bool)
                    and vd > 0
                    and isinstance(vdr, (int, float))
                    and not isinstance(vdr, bool)
                    and 0 < vdr < vd
                ):
                    design.via_od_mm = float(vd)
                    design.via_drill_mm = float(vdr)
        assignments = ns.get("netclass_assignments")
        if isinstance(assignments, dict):
            for net_name, cls_list in assignments.items():
                names = cls_list if isinstance(cls_list, list) else [cls_list]
                for cn in names:
                    nc = design.classes.setdefault(str(cn), SpecctraNetClass(name=str(cn)))
                    if net_name not in nc.nets:
                        nc.nets.append(str(net_name))
    _enforce_hard_minima(design)


def _apply_kicad_pro_sidecar(design: SpecctraDesign, path: Path) -> None:
    try:
        raw_txt = path.read_text(encoding="utf-8")
    except OSError:
        return
    _apply_kicad_pro_text(design, raw_txt)


_ADJACENT_SIDECAR_EXTS: Tuple[str, ...] = (".kicad_pro", ".kicad_pcb", ".kicad_dru", ".rules")


def discover_adjacent_sidecars(main_path: Path) -> List[Path]:
    """Return matching `<stem>.{kicad_pro,kicad_pcb,kicad_dru,rules}` files beside `main_path`."""
    found: List[Path] = []
    main_resolved = main_path.resolve()
    parent = main_path.parent
    stem = main_path.stem
    for ext in _ADJACENT_SIDECAR_EXTS:
        cand = parent / f"{stem}{ext}"
        if cand.is_file() and cand.resolve() != main_resolved:
            found.append(cand)
    return found


def _drill_geom_from_kicad_pad(
    fp_xy: Tuple[float, float],
    fp_rot_deg: float,
    pd_node: List[Any],
) -> Tuple[Optional[sh.Geometry], bool]:
    """Extract world-coordinate drill/slot Shapely polygon and `is_pth_slot` from a KiCad `(pad ...)` S-expr."""
    if len(pd_node) < 4:
        return (None, False)
    pad_type = str(pd_node[2]).lower()
    if pad_type not in ("thru_hole", "np_thru_hole"):
        return (None, False)
    drill_node = _child(pd_node, "drill")
    if not drill_node or len(drill_node) < 2:
        return (None, False)

    idx = 1
    is_oval = False
    if isinstance(drill_node[idx], str) and drill_node[idx].lower() == "oval":
        is_oval = True
        idx += 1
    nums: List[float] = []
    off_x, off_y = 0.0, 0.0
    for tok in drill_node[idx:]:
        if isinstance(tok, list) and _head(tok) == "offset" and len(tok) >= 3:
            off_x = _as_float(tok[1], 0.0)
            off_y = _as_float(tok[2], 0.0)
        elif isinstance(tok, str):
            try:
                nums.append(float(tok))
            except ValueError:
                pass
    if not nums or nums[0] <= 0.0:
        return (None, False)
    dx_mm = nums[0]
    dy_mm = nums[1] if len(nums) >= 2 and nums[1] > 0.0 else dx_mm

    at_node = _child(pd_node, "at")
    if not at_node or len(at_node) < 3:
        return (None, False)
    px = _as_float(at_node[1], 0.0) + off_x
    py = _as_float(at_node[2], 0.0) + off_y
    pad_rot = _as_float(at_node[3], 0.0) if len(at_node) >= 4 else 0.0

    # KiCad saves pad (px, py) in footprint-local coords (already Y-mirrored for B.Cu), rotated by -fp_rot_deg.
    rad = -math.radians(fp_rot_deg)
    wx = fp_xy[0] + px * math.cos(rad) - py * math.sin(rad)
    wy = fp_xy[1] + px * math.sin(rad) + py * math.cos(rad)

    if not is_oval and abs(dx_mm - dy_mm) < 1e-4:
        return (sh.Point(wx, wy).buffer(dx_mm / 2.0, quad_segs=16), False)

    if dx_mm >= dy_mm:
        half = (dx_mm - dy_mm) / 2.0
        seg = sh.LineString([(wx - half, wy), (wx + half, wy)])
        r = dy_mm / 2.0
    else:
        half = (dy_mm - dx_mm) / 2.0
        seg = sh.LineString([(wx, wy - half), (wx, wy + half)])
        r = dx_mm / 2.0
    geom = rotate(seg, -pad_rot, origin=(wx, wy)).buffer(max(1e-4, r), quad_segs=16)
    is_pth_slot = pad_type == "thru_hole" and abs(dx_mm - dy_mm) >= 1e-4
    return (geom, is_pth_slot)


def _apply_kicad_pcb_text(design: SpecctraDesign, text: str) -> None:
    """Extract footprint/pad clearance overrides, PTH/NPTH drills & slots, and pour nets from `.kicad_pcb` text (zero `pcbnew`)."""
    for head, start, end in iter_top_level_sexpr_spans(text):
        if head in ("footprint", "module"):
            parsed = parse_sexpr(text[start:end])
            if not parsed or not isinstance(parsed[0], list):
                continue
            fp_node = parsed[0]
            ref = ""
            for prop in _children(fp_node, "property"):
                if len(prop) >= 3 and str(prop[1]) == "Reference":
                    ref = str(prop[2]).strip()
                    break
            if not ref:
                for fpt in _children(fp_node, "fp_text"):
                    if len(fpt) >= 3 and str(fpt[1]).lower() == "reference":
                        ref = str(fpt[2]).strip()
                        break

            fp_at = _child(fp_node, "at")
            fp_xy = (_as_float(fp_at[1], 0.0), _as_float(fp_at[2], 0.0)) if (fp_at and len(fp_at) >= 3) else (0.0, 0.0)
            fp_rot = _as_float(fp_at[3], 0.0) if (fp_at and len(fp_at) >= 4) else 0.0

            if ref:
                fp_clr_node = _child(fp_node, "clearance")
                if fp_clr_node and len(fp_clr_node) >= 2:
                    fp_clr = _as_float(fp_clr_node[1], 0.0)
                    if fp_clr > 0.0:
                        design.footprint_clearances_mm[ref] = max(design.footprint_clearances_mm.get(ref, 0.0), fp_clr)

            for pd_node in _children(fp_node, "pad"):
                if len(pd_node) < 2:
                    continue
                if ref:
                    pnum = str(pd_node[1])
                    pd_clr_node = _child(pd_node, "clearance")
                    if pd_clr_node and len(pd_clr_node) >= 2:
                        pd_clr = _as_float(pd_clr_node[1], 0.0)
                        if pd_clr > 0.0:
                            key = (ref, pnum)
                            design.pad_clearances_mm[key] = max(design.pad_clearances_mm.get(key, 0.0), pd_clr)
                drill_g, is_pth_slot = _drill_geom_from_kicad_pad(fp_xy, fp_rot, pd_node)
                if drill_g is not None and not drill_g.is_empty:
                    design.holes.append(drill_g)
                    if is_pth_slot:
                        design.slot_holes.append(drill_g)
        elif head == "zone":
            blk = text[start:end]
            if _has_direct_child(blk, "keepout"):
                continue
            blk = _strip_subforms(blk, frozenset({"filled_polygon", "fill_segments"}))
            parsed = parse_sexpr(blk)
            if not parsed or not isinstance(parsed[0], list):
                continue
            znode = parsed[0]
            nn_node = _child(znode, "net_name")
            if nn_node and len(nn_node) >= 2:
                nn = str(nn_node[1]).strip()
                if nn:
                    design.pour_nets.add(nn)
            else:
                # KiCad 10 emits `(net "GND")` without a separate `(net_name ...)` form.
                net_node = _child(znode, "net")
                if net_node and len(net_node) >= 2:
                    nn = str(net_node[1]).strip()
                    if nn and not nn.isdigit():
                        design.pour_nets.add(nn)


def _apply_kicad_pcb_sidecar(design: SpecctraDesign, path: Path) -> None:
    _apply_kicad_pcb_text(design, path.read_text(encoding="utf-8", errors="replace"))


def apply_sidecar_texts(
    design: SpecctraDesign,
    *,
    kicad_pro_text: Optional[str] = None,
    kicad_pcb_text: Optional[str] = None,
    kicad_dru_text: Optional[str] = None,
    rules_text: Optional[str] = None,
) -> SpecctraDesign:
    """Apply inline sidecar texts in canonical `.kicad_pro -> .kicad_pcb -> .kicad_dru -> .rules` order (zero disk I/O)."""
    if kicad_pro_text and kicad_pro_text.strip():
        _apply_kicad_pro_text(design, kicad_pro_text)
    if kicad_pcb_text and kicad_pcb_text.strip():
        _apply_kicad_pcb_text(design, kicad_pcb_text)
    if kicad_dru_text and kicad_dru_text.strip():
        _apply_kicad_dru_text(design, kicad_dru_text)
    if rules_text and rules_text.strip():
        _apply_rules_text(design, rules_text)
    _enforce_hard_minima(design)
    return design


def parse_dsn_text(
    text: str,
    *,
    flip_y: bool = True,
) -> SpecctraDesign:
    """Pure inline Specctra `.dsn` parser. NEVER opens or probes any filesystem path."""
    if not isinstance(text, str):
        raise ValueError("DSN text must be a string")
    source_path = Path("inline.dsn")
    roots = parse_sexpr(text)
    pcb = next((r for r in roots if isinstance(r, list) and _head(r) == "pcb"), None)
    if pcb is None:
        raise ValueError("Invalid Specctra DSN: missing root (pcb ...) form")

    name = str(pcb[1]) if len(pcb) > 1 and isinstance(pcb[1], str) else source_path.stem
    unit = "um"
    resolution = 10.0
    has_explicit_unit = False

    res_node = _child(pcb, "resolution")
    if res_node and len(res_node) >= 3:
        unit = str(res_node[1]).lower()
        resolution = max(1e-9, _as_float(res_node[2], 10.0))
    unit_node = _child(pcb, "unit")
    if unit_node and len(unit_node) >= 2:
        # Per Specctra spec & KiCad ExportSpecctraDSN: `(unit <u_name>)` sets the coordinate
        # unit directly (e.g. `20000` in `(unit um)` = 20 mm), while `(resolution ...)` sets
        # the finer rounding resolution for `.ses` output.
        unit = str(unit_node[1]).lower()
        has_explicit_unit = True

    design = SpecctraDesign(
        name=name,
        source_path=source_path,
        unit=unit,
        resolution=resolution,
        has_explicit_unit=has_explicit_unit,
        flip_y=flip_y,
    )
    scale_mm = design.mm_per_coord

    # 1. Structure: layers, boundary, keepouts, global rules, via padstack
    struct = _child(pcb, "structure")
    if struct:
        for idx, lnode in enumerate(_children(struct, "layer")):
            if len(lnode) < 2:
                continue
            lname = str(lnode[1])
            ltype_node = _child(lnode, "type")
            ltype = str(ltype_node[1]).lower() if (ltype_node and len(ltype_node) >= 2) else "signal"
            design.layers.append(SpecctraLayer(name=lname, layer_type=ltype, index=idx))

        bnode = _child(struct, "boundary")
        if bnode:
            bgeoms = []
            bwindows = []
            for sub in bnode[1:]:
                if not isinstance(sub, list):
                    continue
                sh_head = _head(sub)
                if sh_head in ("polygon", "rect", "circle", "path"):
                    _, g = _shape_to_geom(sub, scale_mm, flip_y, closed_path_as_polygon=True)
                    if g is not None and not g.is_empty:
                        bgeoms.append(g)
                elif sh_head == "window":
                    for wsub in sub[1:]:
                        if isinstance(wsub, list) and _head(wsub) in ("polygon", "rect", "circle", "path"):
                            _, wg = _shape_to_geom(wsub, scale_mm, flip_y, closed_path_as_polygon=True)
                            if wg is not None and not wg.is_empty:
                                bwindows.append(wg)
            if bgeoms:
                # Largest polygon(s) are outer shells; smaller polygons contained inside are cutouts!
                bgeoms.sort(key=lambda g: g.area, reverse=True)
                board_geom = bgeoms[0]
                for sub_g in bgeoms[1:]:
                    if board_geom.contains(sub_g) or board_geom.covers(sub_g):
                        board_geom = board_geom.difference(sub_g)
                    else:
                        board_geom = board_geom.union(sub_g)
                for wg in bwindows:
                    board_geom = board_geom.difference(wg)
                design.boundary = board_geom

        for ko_kind in ("keepout", "via_keepout", "wire_keepout", "place_keepout"):
            for knode in _children(struct, ko_kind):
                kshapes: List[Tuple[str, sh.Geometry]] = []
                kwindows: List[sh.Geometry] = []
                for sub in knode[1:]:
                    if not isinstance(sub, list):
                        continue
                    sh_head = _head(sub)
                    if sh_head in ("polygon", "rect", "circle", "path"):
                        lname, g = _shape_to_geom(sub, scale_mm, flip_y, closed_path_as_polygon=True)
                        if g is not None and not g.is_empty:
                            kshapes.append((lname, g))
                    elif sh_head == "window":
                        for wsub in sub[1:]:
                            if isinstance(wsub, list) and _head(wsub) in ("polygon", "rect", "circle", "path"):
                                _, wg = _shape_to_geom(wsub, scale_mm, flip_y, closed_path_as_polygon=True)
                                if wg is not None and not wg.is_empty:
                                    kwindows.append(wg)
                for lname, g in kshapes:
                    for wg in kwindows:
                        g = g.difference(wg)
                    if not g.is_empty:
                        design.keepouts.append(SpecctraKeepout(kind=ko_kind, layer=lname, geom=g))

        for vnode in _children(struct, "via"):
            for tok in vnode[1:]:
                if isinstance(tok, str):
                    design.via_padstack_name = tok
                    od, dr = _infer_via_dims(tok)
                    if od:
                        design.via_od_mm = od
                    if dr:
                        design.via_drill_mm = dr
                    break

        for rnode in _children(struct, "rule"):
            w, c, e = _parse_rules_block(rnode, scale_mm)
            if w and w > 0:
                design.default_width_mm = w
            if c and c > 0:
                design.default_clearance_mm = c
            if e and e > 0:
                design.edge_clearance_mm = e

    # 2. Library: padstacks & images
    lib = _child(pcb, "library")
    if lib:
        for psnode in _children(lib, "padstack"):
            if len(psnode) < 2:
                continue
            psname = str(psnode[1])
            shapes: List[SpecctraPadstackShape] = []
            for snode in _children(psnode, "shape"):
                for sub in snode[1:]:
                    if isinstance(sub, list) and _head(sub) in ("polygon", "rect", "circle", "path"):
                        lname, g = _shape_to_geom(sub, scale_mm, flip_y)
                        if g is not None and not g.is_empty:
                            shapes.append(SpecctraPadstackShape(layer=lname, geom=g))
            od, dr = _infer_via_dims(psname)
            drill_pair = (dr, dr) if dr else None
            if psname == design.via_padstack_name and od and dr:
                design.via_od_mm = od
                design.via_drill_mm = dr
            design.padstacks[psname] = SpecctraPadstack(name=psname, shapes=shapes, drill_mm=drill_pair)

        for imnode in _children(lib, "image"):
            if len(imnode) < 2:
                continue
            imname = str(imnode[1])
            img = SpecctraImage(name=imname)
            for pin in _children(imnode, "pin"):
                # (pin <padstack> [(rotate <deg>)] <pin_num> <x> <y>)
                if len(pin) < 5:
                    continue
                psname = str(pin[1])
                rot = 0.0
                idx = 2
                if isinstance(pin[idx], list) and _head(pin[idx]) == "rotate" and len(pin[idx]) >= 2:
                    rot = _as_float(pin[idx][1])
                    idx += 1
                if idx + 2 >= len(pin):
                    continue
                pin_num = str(pin[idx])
                px, py = design.to_mm_xy(_as_float(pin[idx + 1]), _as_float(pin[idx + 2]))
                img.pins.append(SpecctraPin(padstack=psname, number=pin_num, xy_mm=(px, py), rotation_deg=rot))
            for ko_kind in ("keepout", "via_keepout", "wire_keepout"):
                for knode in _children(imnode, ko_kind):
                    for sub in knode[1:]:
                        if isinstance(sub, list) and _head(sub) in ("polygon", "rect", "circle", "path"):
                            lname, g = _shape_to_geom(sub, scale_mm, flip_y, closed_path_as_polygon=True)
                            if g is not None and not g.is_empty:
                                img.keepouts.append((ko_kind, g, lname))
            design.images[imname] = img

    # 3. Placement: component instances
    plc = _child(pcb, "placement")
    if plc:
        for comp in _children(plc, "component"):
            if len(comp) < 2:
                continue
            imname = str(comp[1])
            for pl in _children(comp, "place"):
                # (place <ref> <x> <y> <side> <rotation> ...)
                if len(pl) < 6:
                    continue
                ref = str(pl[1])
                xy = design.to_mm_xy(_as_float(pl[2]), _as_float(pl[3]))
                side = str(pl[4]).lower()
                rot = _as_float(pl[5])
                design.placements[ref] = SpecctraPlacement(
                    component=imname,
                    reference=ref,
                    xy_mm=xy,
                    side=side,
                    rotation_deg=rot,
                )

    # 4. Network: nets & net classes (preserving exact leading `/`!)
    net_sec = _child(pcb, "network")
    if net_sec:
        for nnode in _children(net_sec, "net"):
            if len(nnode) < 2:
                continue
            nname = str(nnode[1])
            pins: List[Tuple[str, str]] = []
            pins_node = _child(nnode, "pins")
            if pins_node:
                raw_tokens = [tok for tok in pins_node[1:] if isinstance(tok, str)]
                ti = 0
                while ti < len(raw_tokens):
                    tok = raw_tokens[ti]
                    # Handle KiCad Specctra split pin token: `"REF**" -1` -> ("REF**", "1")
                    if ti + 1 < len(raw_tokens) and raw_tokens[ti + 1].startswith("-") and len(raw_tokens[ti + 1]) > 1:
                        pins.append((tok, raw_tokens[ti + 1][1:]))
                        ti += 2
                        continue
                    if "-" in tok:
                        ref, pnum = tok.rsplit("-", 1)
                        pins.append((ref, pnum))
                    ti += 1
            design.nets[nname] = SpecctraNet(name=nname, pins=pins)

        for cnode in _children(net_sec, "class"):
            if len(cnode) < 2:
                continue
            cname = str(cnode[1])
            nc = SpecctraNetClass(name=cname)
            for tok in cnode[2:]:
                if isinstance(tok, str):
                    nc.nets.append(tok)
                elif isinstance(tok, list):
                    h = _head(tok)
                    if h == "rule":
                        w, c, _ = _parse_rules_block(tok, scale_mm)
                        if w and w > 0:
                            nc.width_mm = w
                        if c and c > 0:
                            nc.clearance_mm = c
                    elif h == "circuit":
                        uv = _child(tok, "use_via")
                        if uv and len(uv) >= 2:
                            nc.via_padstack = str(uv[1])
            design.classes[cname] = nc

    # 5. Wiring: pre-existing wires and vias
    wiring = _child(pcb, "wiring")
    if wiring:
        for wnode in _children(wiring, "wire"):
            path_node = _child(wnode, "path")
            if not path_node or len(path_node) < 7:
                continue
            layer = str(path_node[1])
            width_mm = _as_float(path_node[2]) * scale_mm
            raw_coords = [_as_float(t) for t in path_node[3:]]
            pts = [design.to_mm_xy(raw_coords[i], raw_coords[i + 1]) for i in range(0, len(raw_coords) - 1, 2)]
            net_node = _child(wnode, "net")
            nname = str(net_node[1]) if (net_node and len(net_node) >= 2) else ""
            type_node = _child(wnode, "type")
            locked = bool(type_node and len(type_node) >= 2 and str(type_node[1]).lower() in ("fix", "protect"))
            design.wires.append(SpecctraWire(layer=layer, width_mm=width_mm, coords_mm=pts, net=nname, locked=locked))

        for vnode in _children(wiring, "via"):
            if len(vnode) < 4:
                continue
            psname = str(vnode[1])
            xy = design.to_mm_xy(_as_float(vnode[2]), _as_float(vnode[3]))
            net_node = _child(vnode, "net")
            nname = str(net_node[1]) if (net_node and len(net_node) >= 2) else ""
            type_node = _child(vnode, "type")
            locked = bool(type_node and len(type_node) >= 2 and str(type_node[1]).lower() in ("fix", "protect"))
            design.vias.append(SpecctraVia(padstack=psname, xy_mm=xy, net=nname, locked=locked))

    _enforce_hard_minima(design)
    return design


def load_dsn(
    path_or_text: Union[str, Path],
    *,
    flip_y: bool = True,
    sidecars: Optional[Sequence[Union[str, Path]]] = None,
    load_adjacent_files: bool = False,
) -> SpecctraDesign:
    """Load a Specctra `.dsn` from a file path (including `+`-joined sidecars) or raw S-expression text."""
    extra_paths: List[Path] = [Path(p) for p in (sidecars or ())]
    raw_str = str(path_or_text)
    if "\n" not in raw_str and not raw_str.lstrip().startswith("("):
        main_path, split_extras = split_design_spec(raw_str)
        text = main_path.read_text(encoding="utf-8", errors="replace")
        source_path = main_path
        explicit_paths = split_extras + extra_paths
        if load_adjacent_files:
            explicit_resolved = {p.resolve() for p in explicit_paths if p.is_file()}
            adj_paths = [p for p in discover_adjacent_sidecars(main_path) if p.resolve() not in explicit_resolved]
            extra_paths = adj_paths + explicit_paths
        else:
            extra_paths = explicit_paths
    else:
        text = raw_str
        source_path = Path("inline.dsn")

    design = parse_dsn_text(text, flip_y=flip_y)
    design.source_path = source_path
    if not design.name:
        design.name = source_path.stem

    # Apply file sidecars (.rules, .kicad_dru, .kicad_pro, .kicad_pcb)
    seen_sidecars: Set[Path] = set()
    for sc in extra_paths:
        if not sc.is_file():
            continue
        resolved_sc = sc.resolve()
        if resolved_sc in seen_sidecars:
            continue
        seen_sidecars.add(resolved_sc)
        design.sidecars.append(sc)
        suf = sc.suffix.lower()
        if suf == ".rules":
            _apply_rules_sidecar(design, sc)
        elif suf == ".kicad_dru":
            _apply_kicad_dru_sidecar(design, sc)
        elif suf == ".kicad_pro":
            _apply_kicad_pro_sidecar(design, sc)
        elif suf == ".kicad_pcb":
            _apply_kicad_pcb_sidecar(design, sc)

    _enforce_hard_minima(design)
    return design


def _mirror_layer(layer_name: str, all_cu_layers: List[str]) -> str:
    """Mirror a copper layer top-to-bottom across the physical stackup (`F.Cu <-> B.Cu`, `In1.Cu <-> In2.Cu`)."""
    low = layer_name.lower()
    if low in ("signal", "all", "*", ""):
        return layer_name
    try:
        idx = all_cu_layers.index(layer_name)
        return all_cu_layers[len(all_cu_layers) - 1 - idx]
    except ValueError:
        if layer_name == "F.Cu" and "B.Cu" in all_cu_layers:
            return "B.Cu"
        if layer_name == "B.Cu" and "F.Cu" in all_cu_layers:
            return "F.Cu"
        return layer_name


def _resolve_pad_layers(shape_layer: str, all_layers: List[str]) -> List[str]:
    low = shape_layer.lower()
    if low in ("signal", "all", "*"):
        return list(all_layers)
    return [shape_layer] if shape_layer in all_layers else []


def _ceil_scaled(val_mm: float, scale: float) -> int:
    """Convert a positive mm lower bound to integer units, rounding UP without IEEE-754 +1 ulp bumps."""
    if val_mm <= 0.0:
        return 0
    return int(math.ceil(val_mm * scale - 1e-9))


def resolve_dsn_route_config(
    dsn: SpecctraDesign,
    cfg: Optional[RouteConfig] = None,
) -> RouteConfig:
    """Resolve one effective `RouteConfig` merging DSN netclass target widths and hard board minima."""
    _enforce_hard_minima(dsn)
    rc = RouteConfig.from_dict(cfg.to_dict()) if cfg is not None else RouteConfig()

    min_w = max(0.0, float(dsn.min_track_width_mm))
    if min_w > 0:
        for nn, w in list(rc.target_widths_mm.items()):
            rc.target_widths_mm[nn] = max(float(w), min_w)
        for nn, w in list(rc.min_widths_mm.items()):
            rc.min_widths_mm[nn] = max(float(w), min_w)

    for nc in dsn.classes.values():
        if nc.width_mm and nc.width_mm > 0:
            eff_w = max(float(nc.width_mm), min_w)
            for nn in nc.nets:
                rc.target_widths_mm.setdefault(nn, eff_w)

    # Validate explicit via overrides against hard minima & annular ring floor (round lower bounds UP)
    min_od_um = _ceil_scaled(dsn.min_via_od_mm, 1000.0) if dsn.min_via_od_mm > 0 else 0
    min_drill_um = _ceil_scaled(dsn.min_via_drill_mm, 1000.0) if dsn.min_via_drill_mm > 0 else 0
    min_ann_um = _ceil_scaled(dsn.min_via_annular_mm, 1000.0) if dsn.min_via_annular_mm > 0 else 0
    eff_drill_um = (
        int(rc.via_drill_override_um)
        if rc.via_drill_override_um is not None
        else max(75, _ceil_scaled(dsn.via_drill_mm, 1000.0))
    )
    eff_od_um = (
        int(rc.via_od_override_um)
        if rc.via_od_override_um is not None
        else max(150, _ceil_scaled(dsn.via_od_mm, 1000.0))
    )
    if rc.via_drill_override_um is not None and eff_drill_um < min_drill_um:
        raise ValueError(
            f"via_drill_override_um ({eff_drill_um} um) undercuts board minimum drill ({min_drill_um} um)"
        )
    if rc.via_od_override_um is not None and eff_od_um < min_od_um:
        raise ValueError(
            f"via_od_override_um ({eff_od_um} um) undercuts board minimum via diameter ({min_od_um} um)"
        )
    req_od_for_ann = eff_drill_um + 2 * min_ann_um
    if eff_od_um <= eff_drill_um or (min_ann_um > 0 and eff_od_um < req_od_for_ann):
        raise ValueError(
            f"Impossible via geometry: OD={eff_od_um} um, drill={eff_drill_um} um, "
            f"min_annular={min_ann_um} um (requires OD >= {max(eff_drill_um + 1, req_od_for_ann)} um)"
        )
    return rc


def dsn_existing_copper_result(dsn: SpecctraDesign, eb: Any) -> InMemRouteResult:
    """Import pre-existing `(wiring ...)` tracks & vias from a `SpecctraDesign` into an `InMemRouteResult`."""
    layer_to_idx = {ln: i for i, ln in enumerate(eb.route_layers)}
    tracks: List[Tuple[str, int, float, Tuple[float, float], Tuple[float, float]]] = []
    for w in dsn.wires:
        li = layer_to_idx.get(w.layer)
        if li is None or len(w.coords_mm) < 2:
            continue
        for p0, p1 in zip(w.coords_mm, w.coords_mm[1:]):
            tracks.append((w.net, li, float(w.width_mm), p0, p1))
    vias: List[Tuple[str, float, float]] = [(v.net, float(v.xy_mm[0]), float(v.xy_mm[1])) for v in dsn.vias]
    return InMemRouteResult(
        tracks=tracks,
        vias=vias,
        route_layers=list(eb.route_layers),
        via_od_mm=eb.via_od_um / 1000.0,
        via_drill_mm=eb.via_drill_um / 1000.0,
        converged=False,
        cancelled=False,
        iterations=0,
        remaining_conflicts=0,
    )


def dsn_to_extracted_board(
    dsn: SpecctraDesign,
    cfg: Optional[RouteConfig] = None,
) -> Any:
    """Convert a parsed `SpecctraDesign` into a valid `ExtractedBoard` with zero `pcbnew` import."""
    rc = resolve_dsn_route_config(dsn, cfg)
    all_cu_layers = sorted(dict.fromkeys(l.name for l in dsn.layers), key=layer_stack_sort_key)
    if not all_cu_layers:
        all_cu_layers = ["F.Cu", "B.Cu"]
    power_layers = [l.name for l in dsn.layers if l.layer_type == "power"]
    dedicated_planes = power_layers if (power_layers and len(power_layers) < len(all_cu_layers)) else None

    # Map (ref, pin_num) -> net_name, and net_name -> max netclass clearance
    pin_to_net: Dict[Tuple[str, str], str] = {}
    for nname, net in dsn.nets.items():
        for ref, pnum in net.pins:
            pin_to_net[(ref, pnum)] = nname

    net_class_clr: Dict[str, float] = {}
    for nc in dsn.classes.values():
        if nc.clearance_mm and nc.clearance_mm > 0:
            for nn in nc.nets:
                net_class_clr[nn] = max(net_class_clr.get(nn, 0.0), nc.clearance_mm)

    # Build pads from placements + images + padstacks
    pads: List[NeutralPadSpec] = []
    keepouts: List[NeutralKeepoutSpec] = []
    for pl in dsn.placements.values():
        img = dsn.images.get(pl.component)
        if not img:
            continue
        rot_deg = -pl.rotation_deg if dsn.flip_y else pl.rotation_deg
        rad = math.radians(rot_deg)
        cos_r = math.cos(rad)
        sin_r = math.sin(rad)
        is_back = pl.side in ("back", "bottom")
        for pin in img.pins:
            px, py = pin.xy_mm
            if is_back:
                px = -px
            rx = px * cos_r - py * sin_r + pl.xy_mm[0]
            ry = px * sin_r + py * cos_r + pl.xy_mm[1]
            ps = dsn.padstacks.get(pin.padstack)
            cu_by_layer: Dict[str, sh.Geometry] = {}
            drill_poly = None
            is_pth = False
            if ps:
                # Per Specctra spec: apply local pin rotation first, then X-mirror for back side,
                # then placement rotation & translation, and mirror stackup layers top-to-bottom.
                local_pin_rot = -pin.rotation_deg if dsn.flip_y else pin.rotation_deg
                for pshape in ps.shapes:
                    g = pshape.geom
                    if abs(local_pin_rot) > 1e-6:
                        g = rotate(g, local_pin_rot, origin=(0.0, 0.0))
                    if is_back:
                        g = scale(g, xfact=-1.0, yfact=1.0, origin=(0.0, 0.0))
                    if abs(rot_deg) > 1e-6:
                        g = rotate(g, rot_deg, origin=(0.0, 0.0))
                    g = translate(g, xoff=rx, yoff=ry)
                    eff_layer = _mirror_layer(pshape.layer, all_cu_layers) if is_back else pshape.layer
                    targets = _resolve_pad_layers(eff_layer, all_cu_layers)
                    for tl in targets:
                        cu_by_layer[tl] = sh.unary_union([cu_by_layer[tl], g]) if tl in cu_by_layer else g
                if len(cu_by_layer) > 1:
                    is_pth = True
                if ps.drill_mm:
                    drill_poly = sh.Point(rx, ry).buffer(ps.drill_mm[0] / 2.0, quad_segs=16)
            if not cu_by_layer:
                # Fallback small square pad on top/bottom
                fl = "B.Cu" if (is_back and "B.Cu" in all_cu_layers) else all_cu_layers[0]
                cu_by_layer[fl] = sh.box(rx - 0.15, ry - 0.15, rx + 0.15, ry + 0.15)
            nname = pin_to_net.get((pl.reference, pin.number), "")
            fp_clr = dsn.footprint_clearances_mm.get(pl.reference, 0.0)
            pad_clr = dsn.pad_clearances_mm.get((pl.reference, pin.number), 0.0)
            cls_clr = net_class_clr.get(nname, 0.0) if nname else 0.0
            local_clr = max(dsn.default_clearance_mm, fp_clr, pad_clr, cls_clr)
            pads.append(
                NeutralPadSpec(
                    key=f"{pl.reference}.{pin.number}",
                    ref=pl.reference,
                    num=pin.number,
                    net=nname,
                    xy_mm=(rx, ry),
                    layer_names=sorted(cu_by_layer.keys(), key=layer_stack_sort_key),
                    cu_polys_by_layer=cu_by_layer,
                    drill_poly=drill_poly,
                    is_pth=is_pth,
                    clearance_mm=local_clr,
                    component_center_mm=pl.xy_mm,
                )
            )
        for ko_kind, kg, klayer in img.keepouts:
            g = scale(kg, xfact=-1.0, yfact=1.0, origin=(0.0, 0.0)) if is_back else kg
            if abs(rot_deg) > 1e-6:
                g = rotate(g, rot_deg, origin=(0.0, 0.0))
            g = translate(g, xoff=pl.xy_mm[0], yoff=pl.xy_mm[1])
            eff_klayer = _mirror_layer(klayer, all_cu_layers) if is_back else klayer
            kl = None if eff_klayer.lower() in ("signal", "all", "") else [eff_klayer]
            keepouts.append(
                NeutralKeepoutSpec(
                    poly=g,
                    layer_names=kl,
                    block_tracks=ko_kind in ("keepout", "wire_keepout"),
                    block_vias=ko_kind in ("keepout", "via_keepout"),
                )
            )

    for ko in dsn.keepouts:
        if ko.kind == "place_keepout":
            continue
        kl = None if ko.layer.lower() in ("signal", "all", "") else [ko.layer]
        keepouts.append(
            NeutralKeepoutSpec(
                poly=ko.geom,
                layer_names=kl,
                block_tracks=ko.kind in ("keepout", "wire_keepout"),
                block_vias=ko.kind in ("keepout", "via_keepout"),
            )
        )

    # Locked existing wires & vias (or all if lock_existing_copper is set)
    locked_obs: List[NeutralObstacleSpec] = []
    lock_all = bool(cfg and cfg.lock_existing_copper)
    for w in dsn.wires:
        if (w.locked or lock_all) and len(w.coords_mm) >= 2:
            line = sh.LineString(w.coords_mm).buffer(max(0.01, w.width_mm / 2.0), quad_segs=8)
            locked_obs.append(
                NeutralObstacleSpec(
                    geom=line,
                    layer_names=[w.layer],
                    net=w.net,
                    blocks_vias=True,
                )
            )
    for v in dsn.vias:
        if v.locked or lock_all:
            od, _ = _infer_via_dims(v.padstack)
            rad = (od or dsn.via_od_mm) / 2.0
            locked_obs.append(
                NeutralObstacleSpec(
                    geom=sh.Point(v.xy_mm).buffer(rad, quad_segs=12),
                    layer_names=list(all_cu_layers),
                    net=v.net,
                    blocks_vias=True,
                )
            )

    # Board boundary polygon (fallback to pad bbox + 2 mm margin if missing)
    boundary = dsn.boundary
    if boundary is None or boundary.is_empty:
        if pads:
            xs = [p.xy_mm[0] for p in pads]
            ys = [p.xy_mm[1] for p in pads]
            boundary = sh.box(min(xs) - 2.0, min(ys) - 2.0, max(xs) + 2.0, max(ys) + 2.0)
        else:
            boundary = sh.box(0.0, 0.0, 20.0, 20.0)

    def_w_um = max(50, _ceil_scaled(max(dsn.default_width_mm, dsn.min_track_width_mm), 1000.0))
    width_set = {def_w_um, max(def_w_um, 200), max(def_w_um, 250), max(def_w_um, 350), max(def_w_um, 500)}
    for tw in rc.target_widths_mm.values():
        width_set.add(max(def_w_um, _ceil_scaled(float(tw), 1000.0)))
    for mw in rc.min_widths_mm.values():
        width_set.add(max(def_w_um, _ceil_scaled(float(mw), 1000.0)))
    width_um = sorted(width_set)

    spec = NeutralBoardSpec(
        source_path=dsn.source_path,
        board_poly=boundary,
        layer_names=all_cu_layers,
        pads=pads,
        holes=list(dsn.holes),
        slot_holes=list(dsn.slot_holes),
        keepouts=keepouts,
        locked_obstacles=locked_obs,
        dedicated_plane_layers=dedicated_planes,
        # Leave eb.pour_nets empty by default: route_inmem() skips routing ground nets in
        # pour_nets assuming route_board()'s KiCad zone-island repair pass runs afterward.
        # SES-only output keeps GND routed cleanly (0 unconnected); dsn.pour_nets preserves metadata.
        net_classes={k: list(v.nets) for k, v in dsn.classes.items()},
        min_track_um=def_w_um,
        clearance_um=max(50, _ceil_scaled(max(dsn.default_clearance_mm, dsn.min_clearance_mm), 1000.0)),
        via_od_um=max(150, _ceil_scaled(dsn.via_od_mm, 1000.0)),
        via_drill_um=max(75, _ceil_scaled(dsn.via_drill_mm, 1000.0)),
        hole_clr_um=max(100, _ceil_scaled(dsn.hole_clearance_mm, 1000.0)),
        hole_to_hole_um=max(120, _ceil_scaled(dsn.hole_to_hole_mm, 1000.0)),
        edge_clr_um=max(100, _ceil_scaled(dsn.edge_clearance_mm, 1000.0)),
        slot_clr_um=_ceil_scaled(dsn.slot_clearance_mm, 1000.0),
        width_um=width_um,
    )
    return build_extracted_board(spec, rc)


def _coalesce_segments(
    segs: List[Tuple[Tuple[float, float], Tuple[float, float]]],
    tol: float = 1e-4,
) -> List[List[Tuple[float, float]]]:
    """Chain contiguous `(p0, p1)` track segments into polylines in O(N) via endpoint hashing."""
    if not segs:
        return []
    inv_tol = 1.0 / max(tol, 1e-6)

    def _bucket(pt: Tuple[float, float]) -> Tuple[int, int]:
        return (round(pt[0] * inv_tol), round(pt[1] * inv_tol))

    adj: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for idx, (a, b) in enumerate(segs):
        adj[_bucket(a)].append(idx)
        adj[_bucket(b)].append(idx)

    used = [False] * len(segs)

    def _take_connected(pt: Tuple[float, float]) -> Optional[Tuple[float, float]]:
        bx, by = _bucket(pt)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                cands = adj.get((bx + dx, by + dy))
                if not cands:
                    continue
                for idx in cands:
                    if used[idx]:
                        continue
                    a, b = segs[idx]
                    if math.hypot(a[0] - pt[0], a[1] - pt[1]) <= tol:
                        used[idx] = True
                        return b
                    if math.hypot(b[0] - pt[0], b[1] - pt[1]) <= tol:
                        used[idx] = True
                        return a
        return None

    chains: List[List[Tuple[float, float]]] = []
    for start_idx, (p0, p1) in enumerate(segs):
        if used[start_idx]:
            continue
        used[start_idx] = True
        chain: deque[Tuple[float, float]] = deque((p0, p1))
        while True:
            nxt = _take_connected(chain[-1])
            if nxt is None:
                break
            chain.append(nxt)
        while True:
            prv = _take_connected(chain[0])
            if prv is None:
                break
            chain.appendleft(prv)
        chains.append(list(chain))
    return chains


def write_ses(
    dsn: SpecctraDesign,
    result: InMemRouteResult,
    out_path: Optional[Union[str, Path]] = None,
    *,
    flip_y: Optional[bool] = None,
    include_placement: bool = False,
) -> str:
    """Serialize `InMemRouteResult` to a KiCad-compatible Specctra `.ses` string (and optionally write atomically).

    Omits `(placement ...)` by default so KiCad `ImportSpecctraSES` never hits the duplicate `REF**` abort bug.
    """
    use_flip = dsn.flip_y if flip_y is None else flip_y
    ses_unit = "um"
    ses_res = 10
    coord_per_mm = 1000.0 * ses_res  # 10 units per um = 0.1 um step

    def to_ses_xy(x_mm: float, y_mm: float) -> Tuple[int, int]:
        sx = round(x_mm * coord_per_mm)
        sy = round((-y_mm if use_flip else y_mm) * coord_per_mm)
        return sx, sy

    eff_via_od_mm = max(float(result.via_od_mm), float(dsn.min_via_od_mm))
    eff_via_drill_mm = max(float(result.via_drill_mm), float(dsn.min_via_drill_mm))
    od_um = _ceil_scaled(eff_via_od_mm, 1000.0)
    drill_um = _ceil_scaled(eff_via_drill_mm, 1000.0)
    ses_via_layers = sorted(
        {l.name for l in dsn.layers} | set(result.route_layers),
        key=layer_stack_sort_key,
    ) or list(result.route_layers)
    layer_count = max(2, len(ses_via_layers))
    via_ps = dsn.via_padstack_name
    if via_ps:
        ps_od, ps_dr = _infer_via_dims(via_ps)
        if ps_od is not None and ps_dr is not None:
            if (
                ps_od + 1e-9 < eff_via_od_mm
                or ps_dr + 1e-9 < eff_via_drill_mm
                or abs(ps_od - eff_via_od_mm) > 0.001
                or abs(ps_dr - eff_via_drill_mm) > 0.001
            ):
                via_ps = f"Via[0-{layer_count - 1}]_{od_um}:{drill_um}_um"
    if not via_ps:
        via_ps = f"Via[0-{layer_count - 1}]_{od_um}:{drill_um}_um"
    via_ps_q = quote_sexpr_atom(via_ps)
    design_q = quote_sexpr_atom(dsn.name)
    via_diam_ses = max(1, _ceil_scaled(eff_via_od_mm, coord_per_mm))

    lines: List[str] = [
        f"(session {design_q}",
        f"  (base_design {design_q})",
    ]
    if include_placement and dsn.placements:
        lines.append("  (placement")
        lines.append(f"    (resolution {ses_unit} {ses_res})")
        by_comp: Dict[str, List[SpecctraPlacement]] = defaultdict(list)
        for pl in dsn.placements.values():
            by_comp[pl.component].append(pl)
        for comp, pls in sorted(by_comp.items()):
            lines.append(f"    (component {quote_sexpr_atom(comp)}")
            for pl in pls:
                sx, sy = to_ses_xy(pl.xy_mm[0], pl.xy_mm[1])
                lines.append(
                    f"      (place {quote_sexpr_atom(pl.reference)} {sx} {sy} {pl.side} {pl.rotation_deg:g})"
                )
            lines.append("    )")
        lines.append("  )")

    lines.extend(
        [
            "  (routes",
            f"    (resolution {ses_unit} {ses_res})",
            "    (parser",
            '      (string_quote ")',
            "      (space_in_quoted_tokens on)",
            "      (host_cad KiCad)",
            "      (host_version slime)",
            "    )",
            "    (library_out",
            f"      (padstack {via_ps_q}",
        ]
    )
    for lname in ses_via_layers:
        lines.append(f"        (shape (circle {quote_sexpr_atom(lname)} {via_diam_ses}))")
    lines.extend(
        [
            "        (attach off)",
            "      )",
            "    )",
            "    (network_out",
        ]
    )

    tracks_by_net_lw: Dict[str, Dict[Tuple[str, int], List[Tuple[Tuple[float, float], Tuple[float, float]]]]] = (
        defaultdict(lambda: defaultdict(list))
    )
    min_w_floor = max(0.0, float(dsn.min_track_width_mm))
    for net, li, w_mm, p0, p1 in result.tracks:
        lname = result.route_layers[li] if li < len(result.route_layers) else f"L{li}"
        eff_w_mm = max(float(w_mm), min_w_floor)
        w_ses = max(1, _ceil_scaled(eff_w_mm, coord_per_mm))
        tracks_by_net_lw[net][(lname, w_ses)].append((p0, p1))

    vias_by_net: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    for net, vx, vy in result.vias:
        vias_by_net[net].append((vx, vy))

    all_nets = sorted(set(tracks_by_net_lw.keys()) | set(vias_by_net.keys()))
    for net in all_nets:
        lines.append(f"      (net {quote_sexpr_atom(net)}")
        for (lname, w_ses), segs in sorted(tracks_by_net_lw.get(net, {}).items()):
            lname_q = quote_sexpr_atom(lname)
            for chain in _coalesce_segments(segs):
                coord_tokens: List[str] = []
                for px, py in chain:
                    sx, sy = to_ses_xy(px, py)
                    coord_tokens.append(f"{sx} {sy}")
                lines.append("        (wire")
                lines.append(f"          (path {lname_q} {w_ses} {' '.join(coord_tokens)})")
                lines.append("        )")
        for vx, vy in vias_by_net.get(net, ()):
            sx, sy = to_ses_xy(vx, vy)
            lines.append(f"        (via {via_ps_q} {sx} {sy})")
        lines.append("      )")

    lines.extend(["    )", "  )", ")"])
    ses_text = "\n".join(lines) + "\n"
    if out_path is not None:
        atomic_write_text(out_path, ses_text)
    return ses_text


def route_dsn_to_ses(
    dsn_input: Union[str, Path],
    out_ses: Optional[Union[str, Path]] = None,
    cfg: Optional[RouteConfig] = None,
    *,
    flip_y: bool = True,
    sidecars: Optional[Sequence[Union[str, Path]]] = None,
    load_adjacent_files: bool = False,
    stitch_gnd: bool = False,
    on_progress=None,
    cancel_event=None,
) -> Tuple[str, InMemRouteResult, SpecctraDesign, Any]:
    """End-to-end pure-Python DSN (+ sidecars) -> `route_inmem()` -> SES pipeline."""
    dsn = load_dsn(dsn_input, flip_y=flip_y, sidecars=sidecars, load_adjacent_files=load_adjacent_files)
    eff_cfg = resolve_dsn_route_config(dsn, cfg)
    eb = dsn_to_extracted_board(dsn, eff_cfg)
    result = call_route_inmem(eb, eff_cfg, on_progress=on_progress, cancel_event=cancel_event)
    if stitch_gnd and not result.cancelled:
        stitched = stitch_gnd_vias(eb, result)
        if stitched:
            result.vias.extend(stitched)
            result.octilinear_stats["gnd_stitch_vias"] = (
                int(result.octilinear_stats.get("gnd_stitch_vias", 0)) + len(stitched)
            )
    ses_text = write_ses(dsn, result, out_path=out_ses, flip_y=flip_y)
    return ses_text, result, dsn, eb
