"""Zero-dependency KiCad schematic (`.kicad_sch`) graph and functional cell extractor.

Parses KiCad 7/8/9/10 hierarchical `.kicad_sch` S-expressions via `slime.sexpr_io`
(no `pcbnew` dependency) to recover:
  - Full hierarchical sheet membership and reused-subsheet instance refdes
  - Exact transformed pin world coordinates and electrical pin types
  - Direct physical wire connectivity (without collapsing across global power/GND rails)
  - Local, global, and hierarchical label edges
  - True schematic-derived decoupling capacitor ownership on wide shared power rails
  - Functional `ModuleSpec` cell partitions for graph-driven cell packing
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from slime.model import BoardSpec
from slime.nets import classify_part_role, is_ground_net
from slime.sexpr_io import SExprList, SExprNode, parse_sexpr_forest
from slime.spatial import find_decoupling_assignments
from slime.synth import ModuleSpec

_REF_PREFIX_RE = re.compile(r"^([A-Za-z]+)")
_HOT_LOOP_TOKENS = frozenset(
    {
        "SW",
        "SWA",
        "SWB",
        "LX",
        "LXA",
        "LXB",
        "BST",
        "BOOT",
        "BOOTSTRAP",
        "PH",
        "PHASE",
        "RF",
        "RFIN",
        "RFOUT",
        "ANT",
        "ANTENNA",
    }
)
_NON_OWNER_PREFIXES = frozenset({"RN", "TP", "H", "MH", "FID", "MP", "NT", "LOGO", "G", "REF"})
_NON_IC_ANCHOR_PREFIXES = frozenset({"RN", "Y", "X", "L", "D", "Q", "LED", "FB", "C", "R", "F", "JP", "TP"})
_WIRE_TOL_MM = 0.05


def _ref_prefix(ref: str) -> str:
    clean = ref[4:] if ref.startswith("OPP_") else ref
    m = _REF_PREFIX_RE.match(clean)
    return m.group(1).upper() if m else ""


def _is_hot_loop_net(name: str) -> bool:
    base = name.rsplit("/", 1)[-1].upper()
    for tok in re.findall(r"[A-Z]+", base):
        if tok in _HOT_LOOP_TOKENS:
            return True
    return False


def _node_tag(node: SExprNode) -> str:
    if isinstance(node, list) and node and isinstance(node[0], str):
        return node[0]
    return ""


def _child_list(node: SExprList, tag: str) -> Optional[SExprList]:
    for ch in node[1:]:
        if isinstance(ch, list) and ch and ch[0] == tag:
            return ch
    return None


def _child_scalar(node: SExprList, tag: str, default: str = "") -> str:
    ch = _child_list(node, tag)
    if ch is not None and len(ch) >= 2 and isinstance(ch[1], str):
        return ch[1]
    return default


def _child_props(node: SExprList) -> Dict[str, str]:
    props: Dict[str, str] = {}
    for ch in node[1:]:
        if (
            isinstance(ch, list)
            and len(ch) >= 3
            and ch[0] == "property"
            and isinstance(ch[1], str)
            and isinstance(ch[2], str)
        ):
            props[ch[1]] = ch[2]
    return props


def _parse_at(node: SExprList) -> Tuple[float, float, float]:
    ch = _child_list(node, "at")
    if ch is None or len(ch) < 3 or not isinstance(ch[1], str) or not isinstance(ch[2], str):
        return (0.0, 0.0, 0.0)
    x = float(ch[1])
    y = float(ch[2])
    ang = float(ch[3]) if len(ch) >= 4 and isinstance(ch[3], str) else 0.0
    return (x, y, ang)


def _transform_lib_pin(
    px: float,
    py: float,
    sx: float,
    sy: float,
    ang_deg: float,
    mirror: Optional[str],
) -> Tuple[float, float]:
    """Transform a KiCad lib_symbols pin (Y-up) into sheet world coords (Y-down).

    Empirically verified against KiCad demos: KiCad rotates CCW in library Y-up
    first, then applies optional axis mirror (`x` flips Y, `y` flips X), then
    maps Y-up into sheet Y-down (`sx + rx, sy - ry`).
    """
    ang_mod = ang_deg % 360.0
    if abs(ang_mod) < 1e-6:
        c, s = 1.0, 0.0
    elif abs(ang_mod - 90.0) < 1e-6:
        c, s = 0.0, 1.0
    elif abs(ang_mod - 180.0) < 1e-6:
        c, s = -1.0, 0.0
    elif abs(ang_mod - 270.0) < 1e-6:
        c, s = 0.0, -1.0
    else:
        rad = math.radians(ang_deg)
        c, s = math.cos(rad), math.sin(rad)

    rx = c * px - s * py
    ry = s * px + c * py
    if mirror == "x":
        ry = -ry
    elif mirror == "y":
        rx = -rx
    return (sx + rx, sy - ry)


def _quant_pt(x: float, y: float) -> Tuple[int, int]:
    """Quantize schematic mm coordinate to 0.01 mm integer lattice for exact snapping."""
    return (round(x * 100.0), round(y * 100.0))


def _pt_on_segment(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    tol: float = _WIRE_TOL_MM,
) -> bool:
    min_x = min(ax, bx) - tol
    max_x = max(ax, bx) + tol
    min_y = min(ay, by) - tol
    max_y = max(ay, by) + tol
    if px < min_x or px > max_x or py < min_y or py > max_y:
        return False
    dx = bx - ax
    dy = by - ay
    seg_len2 = dx * dx + dy * dy
    if seg_len2 < 1e-12:
        return math.hypot(px - ax, py - ay) <= tol
    cross = abs((px - ax) * dy - (py - ay) * dx)
    return (cross * cross) <= (tol * tol) * seg_len2


@dataclass(frozen=True)
class SchematicPin:
    num: str
    name: str
    elec_type: str
    x_mm: float
    y_mm: float


@dataclass(frozen=True)
class SchematicSymbol:
    ref: str
    lib_id: str
    value: str
    sheet_path: str
    sheet_name: str
    sheet_file: str
    x_mm: float
    y_mm: float
    ang_deg: float
    mirror: Optional[str]
    unit: int
    is_power: bool
    dnp: bool
    on_board: bool
    pins: Tuple[SchematicPin, ...] = ()


@dataclass
class SchematicGraph:
    root_sch: Path
    sheets: Dict[str, str]
    symbols: Dict[str, SchematicSymbol]
    symbol_units: Dict[str, List[SchematicSymbol]]
    wire_edges: List[Tuple[str, str, str, float]]  # (ref_a, ref_b, sheet_path, weight)
    label_edges: List[Tuple[str, str, str, str]]  # (ref_a, ref_b, label_name, scope)
    pin_types: Dict[Tuple[str, str], str]
    missing_sheets: Tuple[str, ...] = ()


@dataclass(frozen=True)
class SchematicCell:
    cell_id: str
    sheet_path: str
    sheet_name: str
    anchor_ic: Optional[str]
    members: Tuple[str, ...]
    rigid_couples: Tuple[Tuple[str, ...], ...] = ()
    area_mm2: float = 0.0
    role: str = ""
    anchor_ref: Optional[str] = None
    binding_reasons: Dict[str, str] = field(default_factory=dict)


@dataclass
class SchematicCellPlan:
    graph: SchematicGraph
    cells: Tuple[SchematicCell, ...]
    modules: Tuple[ModuleSpec, ...]
    decoupling_owners: Dict[str, str]
    decoupling_reasons: Dict[str, str]
    cell_graph: Dict[Tuple[str, str], float]
    anchor_tethers: Dict[str, Dict[str, float]]
    cell_of: Dict[str, str]
    diagnostics: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _LibSymbolDef:
    lib_id: str
    is_power: bool
    extends: str
    pins: Tuple[Tuple[int, float, float, str, str, str], ...]  # (unit, px, py, num, name, elec_type)


def _parse_lib_symbols(root: SExprList) -> Dict[str, _LibSymbolDef]:
    raw: Dict[str, _LibSymbolDef] = {}
    lib_sec = _child_list(root, "lib_symbols")
    if lib_sec is None:
        return raw

    for item in lib_sec[1:]:
        if not (isinstance(item, list) and len(item) >= 2 and item[0] == "symbol"):
            continue
        lib_id = str(item[1])
        is_power = False
        extends = ""
        pins: List[Tuple[int, float, float, str, str, str]] = []
        for sub in item[2:]:
            if not (isinstance(sub, list) and sub):
                continue
            tag = _node_tag(sub)
            if tag == "power":
                is_power = True
            elif tag == "extends" and len(sub) >= 2 and isinstance(sub[1], str):
                extends = sub[1]
            elif tag == "symbol" and len(sub) >= 2 and isinstance(sub[1], str):
                parts = sub[1].rsplit("_", 2)
                unit = int(parts[1]) if len(parts) == 3 and parts[1].isdigit() else 0
                for g in sub[2:]:
                    if not (isinstance(g, list) and len(g) >= 3 and g[0] == "pin"):
                        continue
                    etype = str(g[1])
                    px, py, _ = _parse_at(g)
                    pnum = _child_scalar(g, "number", "")
                    pname = _child_scalar(g, "name", "")
                    if pnum:
                        pins.append((unit, px, py, pnum, pname, etype))
        raw[lib_id] = _LibSymbolDef(lib_id=lib_id, is_power=is_power, extends=extends, pins=tuple(pins))

    # Resolve `(extends "BaseSym")` inheritance (same library prefix if base omits ':')
    resolved: Dict[str, _LibSymbolDef] = {}
    for lid, ldef in raw.items():
        if not ldef.extends:
            resolved[lid] = ldef
            continue
        base_id = ldef.extends
        if ":" not in base_id and ":" in lid:
            base_id = lid.split(":", 1)[0] + ":" + base_id
        seen = {lid}
        cur_pins = list(ldef.pins)
        cur_pow = ldef.is_power
        while base_id and base_id in raw and base_id not in seen:
            seen.add(base_id)
            parent = raw[base_id]
            cur_pins.extend(parent.pins)
            cur_pow = cur_pow or parent.is_power
            nxt = parent.extends
            if nxt and ":" not in nxt and ":" in base_id:
                nxt = base_id.split(":", 1)[0] + ":" + nxt
            base_id = nxt
        resolved[lid] = _LibSymbolDef(lib_id=lid, is_power=cur_pow, extends=ldef.extends, pins=tuple(cur_pins))
    return resolved


def _resolve_symbol_instance(
    sym_node: SExprList,
    sheet_path: str,
    fallback_ref: str,
    fallback_unit: int,
) -> Tuple[str, int]:
    """Resolve exact refdes & unit for `sheet_path` from KiCad `(instances ...)` blocks."""
    inst_node = _child_list(sym_node, "instances")
    if inst_node is None:
        return (fallback_ref, fallback_unit)
    best_match: Optional[Tuple[str, int]] = None
    for proj in inst_node[1:]:
        if not (isinstance(proj, list) and proj and proj[0] == "project"):
            continue
        for pnode in proj[2:]:
            if not (isinstance(pnode, list) and len(pnode) >= 2 and pnode[0] == "path"):
                continue
            p_str = str(pnode[1]).rstrip("/") or "/"
            if p_str == sheet_path:
                ref = _child_scalar(pnode, "reference", fallback_ref)
                unit_s = _child_scalar(pnode, "unit", "")
                unit = int(unit_s) if unit_s.isdigit() else fallback_unit
                return (ref, unit)
            if best_match is None and sheet_path.endswith("/" + p_str.lstrip("/")):
                ref = _child_scalar(pnode, "reference", fallback_ref)
                unit_s = _child_scalar(pnode, "unit", "")
                unit = int(unit_s) if unit_s.isdigit() else fallback_unit
                best_match = (ref, unit)
    return best_match if best_match is not None else (fallback_ref, fallback_unit)


def resolve_schematic_path(path: str | Path) -> Path:
    """Resolve a `.kicad_sch` path directly or from a sibling `.kicad_pcb`."""
    p = Path(path).expanduser()
    if p.suffix.lower() == ".kicad_pcb":
        cand = p.with_suffix(".kicad_sch")
        if cand.is_file():
            return cand.resolve()
        raise FileNotFoundError(f"sibling schematic not found for {p}: expected {cand}")
    if not p.is_file():
        raise FileNotFoundError(f"schematic file not found: {p}")
    return p.resolve()


def load_schematic_graph(path: str | Path) -> SchematicGraph:
    """Parse a KiCad root schematic and all referenced hierarchical subsheets."""
    root_sch = resolve_schematic_path(path)
    sheets: Dict[str, str] = {}
    symbol_units: Dict[str, List[SchematicSymbol]] = defaultdict(list)
    pin_types: Dict[Tuple[str, str], str] = {}
    wire_edges: List[Tuple[str, str, str, float]] = []
    label_edges: List[Tuple[str, str, str, str]] = []
    global_label_refs: Dict[str, Set[str]] = defaultdict(set)
    missing_sheets: List[str] = []
    parsed_cache: Dict[Path, SExprList] = {}

    def _read_ast(sch_file: Path) -> SExprList:
        key = sch_file.resolve()
        if key not in parsed_cache:
            forest = parse_sexpr_forest(key.read_text(encoding="utf-8", errors="replace"))
            if not forest or not isinstance(forest[0], list) or _node_tag(forest[0]) != "kicad_sch":
                raise ValueError(f"not a valid .kicad_sch file: {sch_file}")
            parsed_cache[key] = forest[0]
        return parsed_cache[key]

    def _visit_sheet(
        sch_file: Path,
        sheet_path: str,
        sheet_name: str,
        active_stack: Set[Tuple[Path, str]],
    ) -> None:
        resolved_file = sch_file.resolve()
        stack_key = (resolved_file, sheet_path)
        if stack_key in active_stack:
            return
        active_stack.add(stack_key)
        try:
            root = _read_ast(resolved_file)
        except (OSError, ValueError):
            missing_sheets.append(str(sch_file))
            active_stack.discard(stack_key)
            return

        sheets[sheet_path] = sheet_name
        lib_defs = _parse_lib_symbols(root)

        # Collect sheet wires, junctions, labels, and symbols
        wires: List[Tuple[float, float, float, float]] = []
        junctions: List[Tuple[float, float]] = []
        labels: List[Tuple[float, float, str, str]] = []  # (x, y, text, scope)
        sheet_syms: List[SchematicSymbol] = []
        child_sheets: List[Tuple[Path, str, str]] = []

        for ch in root[1:]:
            if not (isinstance(ch, list) and ch):
                continue
            tag = _node_tag(ch)
            if tag == "wire":
                pts_node = _child_list(ch, "pts")
                if pts_node is None:
                    continue
                xy_pts: List[Tuple[float, float]] = []
                for pt in pts_node[1:]:
                    if (
                        isinstance(pt, list)
                        and len(pt) >= 3
                        and pt[0] == "xy"
                        and isinstance(pt[1], str)
                        and isinstance(pt[2], str)
                    ):
                        xy_pts.append((float(pt[1]), float(pt[2])))
                for i in range(len(xy_pts) - 1):
                    wires.append((xy_pts[i][0], xy_pts[i][1], xy_pts[i + 1][0], xy_pts[i + 1][1]))
            elif tag == "junction":
                jx, jy, _ = _parse_at(ch)
                junctions.append((jx, jy))
            elif tag in ("label", "global_label", "hierarchical_label") and len(ch) >= 2 and isinstance(ch[1], str):
                lx, ly, _ = _parse_at(ch)
                scope = "global" if tag == "global_label" else ("hierarchical" if tag == "hierarchical_label" else "local")
                labels.append((lx, ly, ch[1], scope))
            elif tag == "symbol":
                lib_id = _child_scalar(ch, "lib_id", "")
                sx, sy, sang = _parse_at(ch)
                mirror = _child_scalar(ch, "mirror", "") or None
                unit_s = _child_scalar(ch, "unit", "1")
                raw_unit = int(unit_s) if unit_s.isdigit() else 1
                props = _child_props(ch)
                raw_ref = props.get("Reference", "")
                val = props.get("Value", "")
                ref, unit = _resolve_symbol_instance(ch, sheet_path, raw_ref, raw_unit)
                dnp = _child_scalar(ch, "dnp", "no").lower() == "yes"
                on_board = _child_scalar(ch, "on_board", "yes").lower() != "no"
                ldef = lib_defs.get(lib_id)
                is_power = bool(
                    (ldef is not None and ldef.is_power)
                    or ref.startswith("#PWR")
                    or ref.startswith("#FLG")
                    or lib_id.lower().startswith("power:")
                )
                sym_pins: List[SchematicPin] = []
                if ldef is not None:
                    for p_unit, px, py, pnum, pname, etype in ldef.pins:
                        if p_unit not in (0, unit):
                            continue
                        wx, wy = _transform_lib_pin(px, py, sx, sy, sang, mirror)
                        sym_pins.append(SchematicPin(pnum, pname, etype, wx, wy))
                        if ref and not is_power:
                            pin_types[(ref, pnum)] = etype
                sym = SchematicSymbol(
                    ref=ref,
                    lib_id=lib_id,
                    value=val,
                    sheet_path=sheet_path,
                    sheet_name=sheet_name,
                    sheet_file=resolved_file.name,
                    x_mm=sx,
                    y_mm=sy,
                    ang_deg=sang,
                    mirror=mirror,
                    unit=unit,
                    is_power=is_power,
                    dnp=dnp,
                    on_board=on_board,
                    pins=tuple(sym_pins),
                )
                sheet_syms.append(sym)
                if ref and not is_power:
                    symbol_units[ref].append(sym)
            elif tag == "sheet":
                s_uuid = _child_scalar(ch, "uuid", "")
                s_props = _child_props(ch)
                s_file = s_props.get("Sheetfile") or s_props.get("Sheet file") or ""
                s_name = s_props.get("Sheetname") or s_props.get("Sheet name") or Path(s_file).stem
                if s_file and s_uuid:
                    child_path = f"{sheet_path.rstrip('/')}/{s_uuid}"
                    child_sheets.append((resolved_file.parent / s_file, child_path, s_name))

        # Build exact per-sheet physical wire connectivity Union-Find (without merging across power symbols).
        uf_parent: Dict[Tuple[int, int], Tuple[int, int]] = {}

        def _uf_find(pt: Tuple[int, int]) -> Tuple[int, int]:
            cur = pt
            while uf_parent.setdefault(cur, cur) != cur:
                uf_parent[cur] = uf_parent[uf_parent[cur]]
                cur = uf_parent[cur]
            return cur

        def _uf_union(a: Tuple[int, int], b: Tuple[int, int]) -> None:
            ra, rb = _uf_find(a), _uf_find(b)
            if ra != rb:
                uf_parent[rb] = ra

        # Register wire endpoints and union each wire's two endpoints
        wire_segs_q: List[Tuple[float, float, float, float, Tuple[int, int]]] = []
        for ax, ay, bx, by in wires:
            qa = _quant_pt(ax, ay)
            qb = _quant_pt(bx, by)
            _uf_union(qa, qb)
            wire_segs_q.append((ax, ay, bx, by, qa))

        # Collect all points that can sit on a wire interior (junctions, pins, labels)
        touch_pts: List[Tuple[float, float, Tuple[int, int]]] = []
        seen_q: Set[Tuple[int, int]] = set()
        for jx, jy in junctions:
            qj = _quant_pt(jx, jy)
            if qj not in seen_q:
                seen_q.add(qj)
                touch_pts.append((jx, jy, qj))
        for lx, ly, _, _ in labels:
            ql = _quant_pt(lx, ly)
            if ql not in seen_q:
                seen_q.add(ql)
                touch_pts.append((lx, ly, ql))
        for sym in sheet_syms:
            for pin in sym.pins:
                qp = _quant_pt(pin.x_mm, pin.y_mm)
                if qp not in seen_q:
                    seen_q.add(qp)
                    touch_pts.append((pin.x_mm, pin.y_mm, qp))

        # Snap T-junctions, pins, and labels onto passing wire segments
        for px, py, qp in touch_pts:
            _uf_find(qp)
            for ax, ay, bx, by, qa in wire_segs_q:
                if _pt_on_segment(px, py, ax, ay, bx, by):
                    _uf_union(qp, qa)

        # Group non-power symbol refs, power rails, and labels by wire root
        comp_refs: Dict[Tuple[int, int], Set[str]] = defaultdict(set)
        comp_power_names: Dict[Tuple[int, int], Set[str]] = defaultdict(set)
        comp_labels: Dict[Tuple[int, int], List[Tuple[str, str]]] = defaultdict(list)

        for sym in sheet_syms:
            for pin in sym.pins:
                root_pt = _uf_find(_quant_pt(pin.x_mm, pin.y_mm))
                if sym.is_power:
                    if sym.value:
                        comp_power_names[root_pt].add(sym.value)
                elif sym.ref:
                    comp_refs[root_pt].add(sym.ref)

        for lx, ly, ltext, lscope in labels:
            root_pt = _uf_find(_quant_pt(lx, ly))
            comp_labels[root_pt].append((ltext, lscope))

        # Emit direct physical wire edges between distinct non-power symbols on the same wire
        # Skip ground-connected wires and mega-fanout rail wires (> 12 symbols directly wired)
        local_label_refs: Dict[str, Set[str]] = defaultdict(set)
        for root_pt, refs in comp_refs.items():
            pnames = comp_power_names.get(root_pt, set())
            lbls = comp_labels.get(root_pt, [])
            is_gnd_wire = any(is_ground_net(n) for n in pnames) or any(is_ground_net(t) for t, _ in lbls)
            if not is_gnd_wire and 2 <= len(refs) <= 12:
                sorted_refs = sorted(refs)
                w = 1.0 / max(1.0, len(sorted_refs) - 1)
                for i in range(len(sorted_refs)):
                    for j in range(i + 1, len(sorted_refs)):
                        wire_edges.append((sorted_refs[i], sorted_refs[j], sheet_path, w))
            for ltext, lscope in lbls:
                if is_ground_net(ltext):
                    continue
                if lscope == "global":
                    global_label_refs[ltext].update(refs)
                else:
                    local_label_refs[ltext].update(refs)

        # Emit same-sheet local/hierarchical label edges (bounded fanout <= 16)
        for ltext, refs in local_label_refs.items():
            if 2 <= len(refs) <= 16:
                sorted_refs = sorted(refs)
                for i in range(len(sorted_refs)):
                    for j in range(i + 1, len(sorted_refs)):
                        label_edges.append((sorted_refs[i], sorted_refs[j], ltext, "local"))

        # Recurse into child sheets
        for child_file, child_path, child_name in child_sheets:
            if child_file.is_file():
                _visit_sheet(child_file, child_path, child_name, active_stack)
            else:
                missing_sheets.append(str(child_file))

        active_stack.discard(stack_key)

    root_ast = _read_ast(root_sch)
    root_uuid = _child_scalar(root_ast, "uuid", "")
    root_path = f"/{root_uuid}" if root_uuid else "/"
    _visit_sheet(root_sch, root_path, root_sch.stem, set())

    # Emit bounded global label edges (for inter-cell bus graph)
    for ltext, refs in global_label_refs.items():
        if 2 <= len(refs) <= 20:
            sorted_refs = sorted(refs)
            for i in range(len(sorted_refs)):
                for j in range(i + 1, len(sorted_refs)):
                    label_edges.append((sorted_refs[i], sorted_refs[j], ltext, "global"))

    # Merge multi-unit symbols into one canonical SchematicSymbol per ref
    merged_symbols: Dict[str, SchematicSymbol] = {}
    for ref, units in symbol_units.items():
        units_sorted = sorted(units, key=lambda s: (s.unit, s.sheet_path))
        primary = units_sorted[0]
        if len(units_sorted) == 1:
            merged_symbols[ref] = primary
        else:
            cx = sum(u.x_mm for u in units_sorted) / len(units_sorted)
            cy = sum(u.y_mm for u in units_sorted) / len(units_sorted)
            all_pins = tuple(p for u in units_sorted for p in u.pins)
            merged_symbols[ref] = SchematicSymbol(
                ref=ref,
                lib_id=primary.lib_id,
                value=primary.value,
                sheet_path=primary.sheet_path,
                sheet_name=primary.sheet_name,
                sheet_file=primary.sheet_file,
                x_mm=cx,
                y_mm=cy,
                ang_deg=primary.ang_deg,
                mirror=primary.mirror,
                unit=primary.unit,
                is_power=primary.is_power,
                dnp=all(u.dnp for u in units_sorted),
                on_board=any(u.on_board for u in units_sorted),
                pins=all_pins,
            )

    return SchematicGraph(
        root_sch=root_sch,
        sheets=sheets,
        symbols=merged_symbols,
        symbol_units=dict(symbol_units),
        wire_edges=wire_edges,
        label_edges=label_edges,
        pin_types=pin_types,
        missing_sheets=tuple(sorted(set(missing_sheets))),
    )


def _sch_ref(ref: str) -> str:
    return ref[4:] if ref.startswith("OPP_") else ref


def _min_unit_distance(
    graph: SchematicGraph,
    ref_a: str,
    ref_b: str,
    *,
    y_scale: float = 1.0,
) -> Tuple[bool, float]:
    """Return (same_sheet, min schematic distance in mm) across all units of `ref_a` and `ref_b`."""
    ua = graph.symbol_units.get(_sch_ref(ref_a))
    ub = graph.symbol_units.get(_sch_ref(ref_b))
    if not ua or not ub:
        return (False, math.inf)
    best_same = math.inf
    best_any = math.inf
    for a in ua:
        for b in ub:
            d = math.hypot(a.x_mm - b.x_mm, y_scale * (a.y_mm - b.y_mm))
            if a.sheet_path == b.sheet_path:
                if d < best_same:
                    best_same = d
            elif d < best_any:
                best_any = d
    if math.isfinite(best_same):
        return (True, best_same)
    return (False, best_any)


def _auto_rigid_couples(
    spec: BoardSpec,
    explicit_couples: Sequence[Sequence[str]] = (),
) -> List[Tuple[str, ...]]:
    """Mirror C++ `auto_condition_board` rigid hot-loop & moving-rule grouping."""
    refs = sorted(spec.parts.keys())
    parent = {r: r for r in refs}

    def _find(r: str) -> str:
        while parent[r] != r:
            parent[r] = parent[parent[r]]
            r = parent[r]
        return r

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    def _is_anchor(r: str) -> bool:
        p = spec.parts[r]
        return p.fixed or r.startswith("OPP_")

    def _is_ic(r: str) -> bool:
        p = spec.parts[r]
        pref = _ref_prefix(r)
        return pref in ("U", "IC", "VR", "PMIC", "MCU", "MPU", "REG", "LDO", "AMP", "DAC", "ADC") or p.role in (
            "ic",
            "pmic",
            "mcu",
            "regulator",
        )

    def _is_port(r: str) -> bool:
        p = spec.parts[r]
        pref = _ref_prefix(r)
        return pref in ("J", "CN", "CON", "CONN", "USB") or p.role in ("conn", "connector") or (
            _is_anchor(r) and len(p.pads) >= 2
        )

    for grp in explicit_couples:
        mov = [r for r in grp if r in spec.parts and not _is_anchor(r)]
        for r in mov[1:]:
            _union(mov[0], r)

    for mr in spec.moving_rules:
        mov = [r for r in mr.owners if r in spec.parts and not _is_anchor(r)]
        for r in mov[1:]:
            _union(mov[0], r)

    for net in spec.nets:
        if is_ground_net(net.name) or len(net.pins) < 2 or len(net.pins) > 20 or net.weight <= 0:
            continue
        hot = _is_hot_loop_net(net.name)
        if not (hot or (net.tier == 1 and len(net.pins) <= 3)):
            continue
        uniq_refs = list(dict.fromkeys(r for r, _ in net.pins if r in spec.parts))
        if len(uniq_refs) < 2:
            continue
        ic_lead = next((r for r in uniq_refs if _is_ic(r) and not _is_anchor(r)), None)
        leader = ic_lead
        for r in uniq_refs:
            if _is_anchor(r) or _is_ic(r) or _is_port(r):
                continue
            p = spec.parts[r]
            pref = _ref_prefix(r)
            boot_cap = pref in ("C", "CBOOT") and ("BOOT" in p.role.upper() or r.upper().startswith("CBOOT"))
            loop_dev = pref in ("L", "D", "FB") or boot_cap
            if not loop_dev and not (hot and (p.is_two_pin or len(p.pads) == 2)):
                continue
            if leader is not None:
                _union(leader, r)
            elif hot:
                leader = r

    groups: Dict[str, List[str]] = defaultdict(list)
    for r in refs:
        if not _is_anchor(r):
            groups[_find(r)].append(r)
    return [tuple(sorted(g)) for g in groups.values() if len(g) > 1]


def find_schematic_decoupling_owners(
    graph: SchematicGraph,
    spec: BoardSpec,
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Bind movable 2-pin decoupling caps to their true schematic owners.

    Solves the wide shared-rail ambiguity (`V33`, `V18`, `SYS`, `+5V`, etc.) that
    flat PCB netlist peelers drop, using:
      1. Direct same-sheet schematic wire connection to an owner on the rail
      2. Same-sheet schematic spatial proximity (preferring horizontal row bands,
         which matches how engineers draw IC + decoupling cap rows)
      3. Electrical pin type hints (`power_in` multi-pin ICs vs `power_out` LDOs)
      4. Graceful fallback to `find_decoupling_assignments` for caps missing from
         the schematic or placed in a disconnected "decoupling corner"
    """
    # Direct same-sheet physical wire neighbors per symbol ref
    direct_wire_nbrs: Dict[str, Set[str]] = defaultdict(set)
    for a, b, _spath, _w in graph.wire_edges:
        direct_wire_nbrs[a].add(b)
        direct_wire_nbrs[b].add(a)

    # Map rail net -> candidate owner refs in spec.parts (including fixed / OPP_ anchors)
    rail_members: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for net in spec.nets:
        if not net.name or is_ground_net(net.name):
            continue
        for ref, pnum in net.pins:
            if ref in spec.parts:
                rail_members[net.name].append((ref, pnum))

    def _is_candidate_owner(ref: str) -> bool:
        part = spec.parts[ref]
        pref = _ref_prefix(ref)
        if pref in _NON_OWNER_PREFIXES:
            return False
        role = classify_part_role(ref, len(part.pads))
        if role == "mounting":
            return False
        if part.is_two_pin and not part.fixed and role == "passive":
            return False
        if pref in ("R", "C", "L", "FB") and len(part.pads) <= 2:
            return False
        return role == "ic" or len(part.pads) >= 3 or part.fixed

    def _is_primary_ic(ref: str) -> bool:
        part = spec.parts[ref]
        pref = _ref_prefix(ref)
        if pref in _NON_OWNER_PREFIXES:
            return False
        role = classify_part_role(ref, len(part.pads))
        return role == "ic" or (len(part.pads) >= 5 and role not in ("mounting", "passive", "connector"))

    # Collect movable 2-pin decoupling caps (one GND pin + one non-GND rail pin)
    cap_candidates: List[Tuple[str, str]] = []
    for ref, part in sorted(spec.parts.items()):
        if part.fixed or ref.startswith("OPP_") or not part.is_two_pin or len(part.pads) != 2:
            continue
        if _ref_prefix(ref) != "C":
            continue
        p0, p1 = part.pads[0], part.pads[1]
        g0, g1 = is_ground_net(p0.net), is_ground_net(p1.net)
        if g0 == g1:
            continue
        rail = p1.net if g0 else p0.net
        if rail:
            cap_candidates.append((ref, rail))

    # Precompute fallback assignments once
    fallback = find_decoupling_assignments(spec)

    # Count distinct supply pads per (candidate_ref, rail) and detect single-pin power_out regulators
    rail_pin_counts: Dict[Tuple[str, str], int] = defaultdict(int)
    rail_is_source_only: Dict[Tuple[str, str], bool] = {}
    for rail, members in rail_members.items():
        pads_by_ref: Dict[str, Set[str]] = defaultdict(set)
        for r, pn in members:
            pads_by_ref[r].add(pn)
        for r, pns in pads_by_ref.items():
            rail_pin_counts[(r, rail)] = len(pns)
            etypes = {graph.pin_types.get((_sch_ref(r), pn), "") for pn in pns}
            etypes.discard("")
            # A regulator/LDO with only `power_out` on this rail typically wants ~1-2 local output caps,
            # not every load IC's bypass caps on the same rail!
            rail_is_source_only[(r, rail)] = bool(etypes and etypes <= {"power_out"})

    owners: Dict[str, str] = {}
    reasons: Dict[str, str] = {}
    assigned_load: Dict[Tuple[str, str], int] = defaultdict(int)

    # Order caps sharpest-first (unique owner / wire-connected / smallest distance first)
    def _cap_sort_key(item: Tuple[str, str]) -> Tuple[int, float, str]:
        cap_ref, rail = item
        members = rail_members.get(rail, ())
        cands = list(dict.fromkeys(r for r, _ in members if r != cap_ref and _is_candidate_owner(r)))
        if len(cands) <= 1:
            return (0, 0.0, cap_ref)
        if any(_sch_ref(r) in direct_wire_nbrs.get(cap_ref, ()) for r in cands):
            return (1, 0.0, cap_ref)
        min_d = min((_min_unit_distance(graph, cap_ref, r, y_scale=2.0)[1] for r in cands), default=1e6)
        return (2, min_d, cap_ref)

    for cap_ref, rail in sorted(cap_candidates, key=_cap_sort_key):
        members = rail_members.get(rail, ())
        cand_refs = list(dict.fromkeys(r for r, _ in members if r != cap_ref and _is_candidate_owner(r)))
        if not cand_refs:
            if cap_ref in fallback:
                owners[cap_ref] = fallback[cap_ref].parent_ref
                reasons[cap_ref] = f"fallback({rail})"
            continue

        # Trivial unique owner on a local bias/charge-pump/LDO net
        if len(cand_refs) == 1:
            owners[cap_ref] = cand_refs[0]
            reasons[cap_ref] = f"unique_net_owner({rail})"
            assigned_load[(cand_refs[0], rail)] += 1
            continue

        # Check direct physical schematic wire first
        wire_hits = [r for r in cand_refs if _sch_ref(r) in direct_wire_nbrs.get(cap_ref, ())]
        if wire_hits:
            best = min(
                wire_hits,
                key=lambda r: (
                    0 if not r.startswith("OPP_") else 1,
                    0 if _is_primary_ic(r) else 1,
                    _min_unit_distance(graph, cap_ref, r, y_scale=1.6)[1],
                    r,
                ),
            )
            owners[cap_ref] = best
            reasons[cap_ref] = f"sch_wire({rail})"
            assigned_load[(best, rail)] += 1
            continue

        # Same-sheet schematic spatial proximity (with horizontal band, reading-order, and pin-capacity awareness)
        same_sheet_scored: List[Tuple[float, float, int, str]] = []
        cap_sym = graph.symbols.get(cap_ref)
        if cap_sym is not None:
            for r in cand_refs:
                same_sh, eff_d = _min_unit_distance(graph, cap_ref, r, y_scale=2.2)
                if not same_sh or not math.isfinite(eff_d):
                    continue
                _, raw_d = _min_unit_distance(graph, cap_ref, r, y_scale=1.0)
                opp_pen = 18.0 if r.startswith("OPP_") else 0.0
                non_ic_pen = 0.0 if _is_primary_ic(r) else 14.0
                # Mild left-to-right reading-order tie-breaker (caps drawn right of their owner)
                cand_sym = graph.symbols.get(_sch_ref(r))
                ltr_pen = 0.0
                if cand_sym is not None and abs(cand_sym.y_mm - cap_sym.y_mm) <= 25.0 and cand_sym.x_mm > cap_sym.x_mm + 5.0:
                    ltr_pen = 8.0
                # Pin-capacity saturation: once a 1-pin `power_out` LDO already got its output cap(s),
                # avoid stealing extra caps from multi-pin `power_in` load ICs on the same rail.
                load = assigned_load[(r, rail)]
                n_rp = max(1, rail_pin_counts.get((r, rail), 1))
                cap_limit = 2 if rail_is_source_only.get((r, rail), False) else max(2, n_rp + 1)
                sat_pen = 95.0 * max(0, load - cap_limit + 1) if (rail_is_source_only.get((r, rail), False) and load >= 1 and len(cand_refs) >= 2) else 0.0
                if sat_pen == 0.0 and load >= cap_limit:
                    sat_pen = 22.0 * (load - cap_limit + 1)
                same_sheet_scored.append(
                    (eff_d + opp_pen + non_ic_pen + ltr_pen + sat_pen, raw_d, 0 if not r.startswith("OPP_") else 1, r)
                )

        if same_sheet_scored:
            same_sheet_scored.sort()
            best_eff, best_raw, _, best_ref = same_sheet_scored[0]
            # Guard against "decoupling corner" schematics where caps sit > 220 mm from every IC
            if best_raw <= 220.0 or len(same_sheet_scored) == 1:
                owners[cap_ref] = best_ref
                reasons[cap_ref] = f"sch_prox({rail},{best_raw:.0f}mm)"
                assigned_load[(best_ref, rail)] += 1
                continue

        # Fallback to native/netlist decoupling assignment
        if cap_ref in fallback:
            owners[cap_ref] = fallback[cap_ref].parent_ref
            reasons[cap_ref] = f"fallback({rail})"
            assigned_load[(fallback[cap_ref].parent_ref, rail)] += 1
        else:
            best = max(cand_refs, key=lambda r: (1 if _is_primary_ic(r) else 0, len(spec.parts[r].pads), r))
            owners[cap_ref] = best
            reasons[cap_ref] = f"rail_hub({rail})"
            assigned_load[(best, rail)] += 1

    return owners, reasons


def _partition_oversized_ic_cell(
    spec: BoardSpec,
    graph: SchematicGraph,
    ic_ref: str,
    members: List[str],
    rigid_sets: List[Set[str]],
    decoupling_owners: Mapping[str, str],
    max_members: int,
    max_area_mm2: float,
) -> Tuple[List[str], List[List[str]]]:
    """Keep IC + rigid couples + hottest/closest Tier-1 & bypass caps in core; peel overflow into satellite bank(s)."""
    if len(members) <= max_members:
        tot_area = sum(spec.parts[r].court0.area / 1e12 for r in members)
        if tot_area <= max_area_mm2:
            return members, []

    locked_core: Set[str] = {ic_ref}
    for rs in rigid_sets:
        if ic_ref in rs:
            locked_core.update(rs)

    # Map each member to its rigid group (atomic unit)
    unit_of: Dict[str, Tuple[str, ...]] = {}
    for rs in rigid_sets:
        tup = tuple(sorted(rs))
        for r in tup:
            unit_of[r] = tup
    for r in members:
        unit_of.setdefault(r, (r,))

    # Score non-core units by electrical tightness + schematic closeness to IC
    tier1_to_ic: Dict[str, float] = defaultdict(float)
    direct_to_ic: Dict[str, float] = defaultdict(float)
    for net in spec.nets:
        if is_ground_net(net.name) or len(net.pins) < 2 or len(net.pins) > 20:
            continue
        nrefs = {r for r, _ in net.pins if r in spec.parts}
        if ic_ref not in nrefs:
            continue
        w = net.weight / max(1.0, len(nrefs) - 1)
        for r in nrefs:
            if r != ic_ref:
                direct_to_ic[r] += w
                if net.tier == 1:
                    tier1_to_ic[r] += w

    units = list(dict.fromkeys(unit_of[r] for r in members if r not in locked_core))

    def _unit_priority(u: Tuple[str, ...]) -> Tuple[int, float, float, str]:
        has_t1 = any(tier1_to_ic[r] > 0 for r in u)
        is_decap = any(decoupling_owners.get(r) == ic_ref for r in u)
        # Rank: Tier-1 direct loops first, then schematic decoupling caps, then other direct nets
        bucket = 0 if has_t1 else (1 if is_decap else (2 if any(direct_to_ic[r] > 0 for r in u) else 3))
        min_d = min((_min_unit_distance(graph, ic_ref, r)[1] for r in u), default=1e6)
        w_sum = sum(direct_to_ic[r] + 2.0 * tier1_to_ic[r] for r in u)
        return (bucket, -w_sum, min_d, u[0])

    units.sort(key=_unit_priority)

    core: List[str] = sorted(locked_core)
    core_area = sum(spec.parts[r].court0.area / 1e12 for r in core)
    overflow: List[Tuple[str, ...]] = []

    for u in units:
        u_area = sum(spec.parts[r].court0.area / 1e12 for r in u)
        if len(core) + len(u) <= max_members and (core_area + u_area <= max_area_mm2 or len(core) <= len(locked_core) + 2):
            core.extend(u)
            core_area += u_area
        else:
            overflow.append(u)

    if not overflow:
        return core, []

    # Group overflow units into compact satellite bank(s) of <= 8 parts by schematic proximity
    banks: List[List[str]] = []
    cur_bank: List[str] = []
    for u in sorted(overflow, key=lambda tup: (
        graph.symbols[tup[0]].y_mm if tup[0] in graph.symbols else 0.0,
        graph.symbols[tup[0]].x_mm if tup[0] in graph.symbols else 0.0,
        tup[0],
    )):
        if cur_bank and len(cur_bank) + len(u) > 8:
            banks.append(cur_bank)
            cur_bank = []
        cur_bank.extend(u)
    if cur_bank:
        banks.append(cur_bank)
    return core, banks


def _split_passive_bank(
    graph: SchematicGraph,
    spec: BoardSpec,
    members: List[str],
    rigid_sets: List[Set[str]],
    max_bank_members: int,
) -> List[List[str]]:
    """Split a large standalone passive/satellite bank into compact schematic-coherent chunks."""
    if len(members) <= max_bank_members:
        return [sorted(members)]

    unit_of: Dict[str, Tuple[str, ...]] = {}
    for rs in rigid_sets:
        tup = tuple(sorted(rs))
        for r in tup:
            unit_of[r] = tup
    for r in members:
        unit_of.setdefault(r, (r,))

    units = list(dict.fromkeys(unit_of[r] for r in members))
    # Order by schematic coordinates (row-major bands of ~35 mm) so physically adjacent passives stay together
    units.sort(
        key=lambda u: (
            round((graph.symbols[u[0]].y_mm if u[0] in graph.symbols else spec.parts[u[0]].y0_nm / 1e6) / 35.0),
            graph.symbols[u[0]].x_mm if u[0] in graph.symbols else spec.parts[u[0]].x0_nm / 1e6,
            u[0],
        )
    )
    banks: List[List[str]] = []
    cur: List[str] = []
    for u in units:
        if cur and len(cur) + len(u) > max_bank_members:
            banks.append(sorted(cur))
            cur = []
        cur.extend(u)
    if cur:
        banks.append(sorted(cur))
    return banks


def build_schematic_cells(
    graph: SchematicGraph,
    spec: BoardSpec,
    *,
    max_cell_members: int = 14,
    max_bank_members: int = 8,
    max_cell_area_frac: float = 0.35,
    explicit_couples: Sequence[Sequence[str]] = (),
    min_ic_pads: int = 4,
) -> SchematicCellPlan:
    """Build functional `ModuleSpec` cells and an inter-cell graph from a schematic + `BoardSpec`.

    Replaces flat-netlist onion peeling + Voronoi territory inflation with:
      1. Hierarchical sheet scoping (`.kicad_sch` sheets / reused sheet instances)
      2. Exact schematic decoupling-cap ownership across wide shared rails
      3. Within-sheet schematic wire + local-net + 2D-proximity harmonic binding
      4. Rigid-couple preservation and size-aware core/satellite splitting
    """
    movable_refs = sorted(
        r for r, p in spec.parts.items() if not p.fixed and not r.startswith("OPP_")
    )
    movable_set = set(movable_refs)
    fixed_anchors = sorted(
        r
        for r, p in spec.parts.items()
        if (p.fixed or r.startswith("OPP_"))
        and len(p.pads) >= 2
        and classify_part_role(r, len(p.pads)) != "mounting"
    )
    fixed_anchor_set = set(fixed_anchors)

    # Free board area estimate for cell size cap
    board_area_mm2 = max(100.0, float(spec.edge_poly.area) / 1e12)
    fixed_area_mm2 = sum(
        spec.parts[r].court0.area / 1e12 for r in spec.parts if spec.parts[r].fixed and not r.startswith("OPP_")
    )
    free_area_mm2 = max(40.0, board_area_mm2 - fixed_area_mm2)
    max_cell_area_mm2 = max(35.0, free_area_mm2 * max_cell_area_frac)

    # Rigid hot-loop & moving-rule couples (must never split across cells)
    rigid_couples = _auto_rigid_couples(spec, explicit_couples=explicit_couples)
    rigid_sets = [set(g) for g in rigid_couples]
    rigid_partner: Dict[str, Set[str]] = defaultdict(set)
    for g in rigid_couples:
        for r in g:
            rigid_partner[r].update(g)

    # True schematic decoupling owners
    decoupling_owners, decoupling_reasons = find_schematic_decoupling_owners(graph, spec)

    # Build combined schematic + PCB affinity graph over all board refs (excluding GND & >20-pin rails)
    adj: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    sch_to_board_refs: Dict[str, List[str]] = defaultdict(list)
    for r in spec.parts:
        sch_to_board_refs[_sch_ref(r)].append(r)

    # 1) Direct schematic wire edges (strongest structural bond!)
    for ra, rb, _spath, w in graph.wire_edges:
        for ba in sch_to_board_refs.get(ra, ()):
            for bb in sch_to_board_refs.get(rb, ()):
                if ba == bb:
                    continue
                boost = 10.0 * w
                if ba.startswith("OPP_") or bb.startswith("OPP_"):
                    boost *= 0.65
                adj[ba][bb] += boost
                adj[bb][ba] += boost

    # 2) Same-sheet local label edges
    for ra, rb, _lname, scope in graph.label_edges:
        if scope != "local":
            continue
        for ba in sch_to_board_refs.get(ra, ()):
            for bb in sch_to_board_refs.get(rb, ()):
                if ba == bb:
                    continue
                adj[ba][bb] += 3.5
                adj[bb][ba] += 3.5

    # 3) PCB local net edges (<= 20 pins, non-GND)
    for net in spec.nets:
        if is_ground_net(net.name) or len(net.pins) < 2 or len(net.pins) > 20 or net.weight <= 0:
            continue
        nrefs = list(dict.fromkeys(r for r, _ in net.pins if r in spec.parts))
        if len(nrefs) < 2:
            continue
        base_w = net.weight / max(1.0, len(nrefs) - 1)
        tier_mult = 5.0 if net.tier == 1 else (2.2 if net.tier == 2 else 1.2)
        for i in range(len(nrefs)):
            for j in range(i + 1, len(nrefs)):
                a, b = nrefs[i], nrefs[j]
                same_sh, _ = _min_unit_distance(graph, a, b)
                sh_mult = 1.6 if same_sh else 0.7
                w = base_w * tier_mult * sh_mult
                adj[a][b] += w
                adj[b][a] += w

    # 4) Schematic decoupling owner edges (recovers wide shared-rail caps!)
    for cap_ref, owner_ref in decoupling_owners.items():
        if cap_ref in spec.parts and owner_ref in spec.parts:
            adj[cap_ref][owner_ref] += 30.0
            adj[owner_ref][cap_ref] += 30.0

    # 5) Rigid couple super-edges
    for g in rigid_couples:
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                adj[g[i]][g[j]] += 80.0
                adj[g[j]][g[i]] += 80.0

    # Identify movable IC anchors across the face
    def _is_movable_ic(ref: str) -> bool:
        p = spec.parts[ref]
        if p.fixed or p.is_two_pin or ref.startswith("OPP_"):
            return False
        pref = _ref_prefix(ref)
        if pref in _NON_IC_ANCHOR_PREFIXES:
            return False
        role = classify_part_role(ref, len(p.pads))
        if role == "ic" and len(p.pads) >= min_ic_pads:
            return True
        return role not in ("mounting", "passive", "connector") and len(p.pads) >= max(5, min_ic_pads)

    # Group movable parts by their schematic sheet_path (or fallback "__nosch__")
    def _sheet_of(ref: str) -> str:
        sym = graph.symbols.get(_sch_ref(ref))
        return sym.sheet_path if sym is not None else "__nosch__"

    # Add gentle same-sheet 2D schematic proximity edges among parts that share a sheet
    # so disconnected passive clusters drawn together stay cohesive.
    refs_by_sheet: Dict[str, List[str]] = defaultdict(list)
    for r in movable_refs + fixed_anchors:
        refs_by_sheet[_sheet_of(r)].append(r)

    for spath, srefs in refs_by_sheet.items():
        if spath == "__nosch__" or len(srefs) < 2:
            continue
        for i, a in enumerate(srefs):
            for b in srefs[i + 1 :]:
                same_sh, eff_d = _min_unit_distance(graph, a, b, y_scale=1.8)
                if not same_sh or eff_d > 75.0:
                    continue
                # Only add proximity pull if at least one is a passive/2-pin (don't merge two distinct ICs!)
                if not (spec.parts[a].is_two_pin or spec.parts[b].is_two_pin):
                    continue
                prox_w = 2.5 * math.exp(-((eff_d / 45.0) ** 2))
                if prox_w >= 0.2:
                    adj[a][b] += prox_w
                    adj[b][a] += prox_w

    # Identify all cell-level anchors: movable ICs + fixed anchors
    movable_ics = [r for r in movable_refs if _is_movable_ic(r)]
    # Fallback: if a sheet has non-2-pin movable parts (3+ pads like SOT-23 regulators/FETs)
    # and no larger IC, allow >= 3-pad IC/active parts on that sheet.
    mov_ic_set = set(movable_ics)
    for _spath, srefs in refs_by_sheet.items():
        mov_in_sh = [r for r in srefs if r in movable_set]
        if any(r in mov_ic_set for r in mov_in_sh):
            continue
        for r in mov_in_sh:
            p = spec.parts[r]
            pref = _ref_prefix(r)
            if not p.is_two_pin and len(p.pads) >= 3 and pref not in _NON_IC_ANCHOR_PREFIXES:
                movable_ics.append(r)
                mov_ic_set.add(r)

    all_anchors = list(dict.fromkeys(movable_ics + fixed_anchors))
    anchor_set = set(all_anchors)

    # Solve absorbing harmonic ownership on the schematic-enriched graph (within-sheet preference baked into weights)
    owner_of: Dict[str, Optional[str]] = {}
    reason_of: Dict[str, str] = {}

    if all_anchors and movable_refs:
        all_nodes = sorted(set(movable_refs) | anchor_set)
        n_idx = {r: i for i, r in enumerate(all_nodes)}
        a_idx = {r: k for k, r in enumerate(all_anchors)}
        n_tot = len(all_nodes)
        n_anc = len(all_anchors)

        A = np.eye(n_tot, dtype=np.float64)
        B = np.zeros((n_tot, n_anc), dtype=np.float64)
        damp = 0.90
        for i, r in enumerate(all_nodes):
            if r in anchor_set:
                B[i, a_idx[r]] = 1.0
                continue
            nbrs = adj.get(r, {})
            # Keep only edges to nodes in all_nodes
            valid_nbrs = [(nb, wt) for nb, wt in nbrs.items() if nb in n_idx and wt > 0.0]
            tot_w = sum(wt for _, wt in valid_nbrs)
            if tot_w > 0.0:
                for nb, wt in valid_nbrs:
                    A[i, n_idx[nb]] -= damp * (wt / tot_w)
            else:
                # Truly isolated part: bind to closest same-sheet anchor (or nearest native)
                same_anc = [ar for ar in all_anchors if _sheet_of(ar) == _sheet_of(r)]
                pool = same_anc if same_anc else all_anchors
                best_a = min(
                    pool,
                    key=lambda ar: (
                        _min_unit_distance(graph, r, ar, y_scale=1.5)[1],
                        math.hypot(spec.parts[r].x0_nm - spec.parts[ar].x0_nm, spec.parts[r].y0_nm - spec.parts[ar].y0_nm),
                        ar,
                    ),
                )
                B[i, a_idx[best_a]] = 1.0

        A += 1e-6 * np.eye(n_tot)
        H = np.linalg.solve(A, B)

        for r in movable_refs:
            if r in mov_ic_set:
                owner_of[r] = r
                reason_of[r] = "ic_anchor"
                continue
            if r in decoupling_owners and decoupling_owners[r] in anchor_set:
                owner_of[r] = decoupling_owners[r]
                reason_of[r] = decoupling_reasons.get(r, "decoupling")
                continue
            row = H[n_idx[r]]
            r_sheet = _sheet_of(r)
            best_a = None
            best_sc = -1.0
            for k, ar in enumerate(all_anchors):
                sc = float(row[k])
                if sc <= 1e-5:
                    continue
                if ar.startswith("OPP_"):
                    sc *= 0.80
                if r_sheet != "__nosch__" and _sheet_of(ar) == r_sheet:
                    sc *= 1.35
                if sc > best_sc:
                    best_sc = sc
                    best_a = ar
            if best_a is None:
                # Unreached component: group by sheet
                owner_of[r] = None
                reason_of[r] = "sheet_cluster"
            else:
                owner_of[r] = best_a
                reason_of[r] = (
                    "sch_same_sheet"
                    if (r_sheet != "__nosch__" and _sheet_of(best_a) == r_sheet)
                    else "net_harmonic"
                )
    else:
        for r in movable_refs:
            owner_of[r] = None
            reason_of[r] = "sheet_cluster"

    # Enforce rigid couples: every member of a rigid couple shares the couple's dominant owner
    for grp in rigid_couples:
        ic_in_grp = next((r for r in grp if r in mov_ic_set), None)
        dom = ic_in_grp if ic_in_grp is not None else owner_of.get(grp[0])
        for r in grp:
            owner_of[r] = dom
            if r != dom:
                reason_of[r] = f"rigid_couple({dom})"

    # Bucket movable parts into IC cells, fixed-anchor satellite cells, and pure-passive sheet banks
    ic_buckets: Dict[str, List[str]] = defaultdict(list)
    sat_buckets: Dict[Tuple[str, str], List[str]] = defaultdict(list)  # (sheet_path, anchor_or_bank) -> members

    for r in movable_refs:
        own = owner_of.get(r)
        if own is not None and own in mov_ic_set:
            ic_buckets[own].append(r)
        elif own is not None and own in fixed_anchor_set:
            sat_buckets[(_sheet_of(r), own)].append(r)
        else:
            sat_buckets[(_sheet_of(r), "__bank__")].append(r)

    cells: List[SchematicCell] = []
    used_ids: Set[str] = set()

    def _unique_id(base: str) -> str:
        clean = re.sub(r"[^A-Za-z0-9_]+", "_", base).strip("_") or "cell"
        cid = clean
        k = 2
        while cid in used_ids:
            cid = f"{clean}_{k}"
            k += 1
        used_ids.add(cid)
        return cid

    # 1) Emit IC-anchored cells (with size-aware core/satellite split for tight boards)
    for ic_ref in sorted(ic_buckets.keys()):
        members = sorted(set(ic_buckets[ic_ref]))
        spath = _sheet_of(ic_ref)
        sname = graph.sheets.get(spath, spath)
        core, overflow_banks = _partition_oversized_ic_cell(
            spec,
            graph,
            ic_ref,
            members,
            rigid_sets,
            decoupling_owners,
            max_members=max_cell_members,
            max_area_mm2=max_cell_area_mm2,
        )
        core_set = set(core)
        core_couples = tuple(g for g in rigid_couples if set(g) <= core_set)
        core_area = sum(spec.parts[r].court0.area / 1e12 for r in core)
        cid = _unique_id(f"cell_{ic_ref}")
        cells.append(
            SchematicCell(
                cell_id=cid,
                sheet_path=spath,
                sheet_name=sname,
                anchor_ic=ic_ref,
                members=tuple(core),
                rigid_couples=core_couples,
                area_mm2=core_area,
                role=spec.parts[ic_ref].role or "ic",
                anchor_ref=ic_ref,
                binding_reasons={r: reason_of.get(r, "") for r in core},
            )
        )
        for bi, b_mems in enumerate(overflow_banks, start=1):
            b_set = set(b_mems)
            b_couples = tuple(g for g in rigid_couples if set(g) <= b_set)
            b_area = sum(spec.parts[r].court0.area / 1e12 for r in b_mems)
            bcid = _unique_id(f"sat_{ic_ref}_{bi}")
            cells.append(
                SchematicCell(
                    cell_id=bcid,
                    sheet_path=spath,
                    sheet_name=sname,
                    anchor_ic=None,
                    members=tuple(sorted(b_mems)),
                    rigid_couples=b_couples,
                    area_mm2=b_area,
                    role="satellite",
                    anchor_ref=ic_ref,
                    binding_reasons={r: f"overflow_of({ic_ref})" for r in b_mems},
                )
            )

    # 2) Emit fixed-anchor satellite cells and standalone passive banks
    for (spath, anchor_key), raw_mems in sorted(sat_buckets.items()):
        sname = graph.sheets.get(spath, spath)
        chunks = _split_passive_bank(graph, spec, raw_mems, rigid_sets, max_bank_members=max_bank_members)
        for ci, chunk in enumerate(chunks, start=1):
            c_set = set(chunk)
            c_couples = tuple(g for g in rigid_couples if set(g) <= c_set)
            c_area = sum(spec.parts[r].court0.area / 1e12 for r in chunk)
            if anchor_key == "__bank__":
                label = f"bank_{sname}" if len(chunks) == 1 else f"bank_{sname}_{ci}"
                a_ref = None
            else:
                label = f"sat_{anchor_key}" if len(chunks) == 1 else f"sat_{anchor_key}_{ci}"
                a_ref = anchor_key
            cid = _unique_id(label)
            cells.append(
                SchematicCell(
                    cell_id=cid,
                    sheet_path=spath,
                    sheet_name=sname,
                    anchor_ic=None,
                    members=tuple(chunk),
                    rigid_couples=c_couples,
                    area_mm2=c_area,
                    role="satellite" if a_ref else "bank",
                    anchor_ref=a_ref,
                    binding_reasons={r: reason_of.get(r, "") for r in chunk},
                )
            )

    # Verify exact partition of movable_refs
    cell_of: Dict[str, str] = {}
    for cell in cells:
        for r in cell.members:
            cell_of[r] = cell.cell_id
    missing_mov = sorted(movable_set - cell_of.keys())
    if missing_mov:
        cid = _unique_id("bank_misc")
        cells.append(
            SchematicCell(
                cell_id=cid,
                sheet_path="__nosch__",
                sheet_name="misc",
                anchor_ic=None,
                members=tuple(missing_mov),
                rigid_couples=(),
                area_mm2=sum(spec.parts[r].court0.area / 1e12 for r in missing_mov),
                role="bank",
                anchor_ref=None,
                binding_reasons={r: "fallback_misc" for r in missing_mov},
            )
        )
        for r in missing_mov:
            cell_of[r] = cid

    # Build inter-cell weighted graph & fixed-anchor tethers from PCB nets + schematic decoupling/overflow links
    cell_graph: Dict[Tuple[str, str], float] = defaultdict(float)
    anchor_tethers: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))

    for net in spec.nets:
        if is_ground_net(net.name) or len(net.pins) < 2 or len(net.pins) > 24 or net.weight <= 0:
            continue
        ew = net.weight / max(1.0, len(net.pins) - 1)
        cids = list(dict.fromkeys(cell_of[r] for r, _ in net.pins if r in cell_of))
        anchors_on_net = list(dict.fromkeys(r for r, _ in net.pins if r in fixed_anchor_set))
        for i in range(len(cids)):
            for j in range(i + 1, len(cids)):
                key = (cids[i], cids[j]) if cids[i] < cids[j] else (cids[j], cids[i])
                cell_graph[key] += ew
        for cid in cids:
            for ar in anchors_on_net:
                anchor_tethers[cid][ar] += ew * (1.8 if not ar.startswith("OPP_") else 1.2)

    # Also add schematic decoupling & overflow-satellite pull to cell_graph / anchor_tethers
    # (critical when the shared rail had > 24 pins, like V33!)
    for cap_ref, owner_ref in decoupling_owners.items():
        if cap_ref not in cell_of:
            continue
        cid = cell_of[cap_ref]
        if owner_ref in cell_of and cell_of[owner_ref] != cid:
            other_cid = cell_of[owner_ref]
            key = (cid, other_cid) if cid < other_cid else (other_cid, cid)
            cell_graph[key] += 12.0
        elif owner_ref in fixed_anchor_set:
            anchor_tethers[cid][owner_ref] += 18.0

    for cell in cells:
        if cell.anchor_ic is None and cell.anchor_ref is not None:
            if cell.anchor_ref in cell_of and cell_of[cell.anchor_ref] != cell.cell_id:
                o = cell_of[cell.anchor_ref]
                key = (cell.cell_id, o) if cell.cell_id < o else (o, cell.cell_id)
                cell_graph[key] += 8.0
            elif cell.anchor_ref in fixed_anchor_set:
                anchor_tethers[cell.cell_id][cell.anchor_ref] += 14.0

    modules = tuple(
        ModuleSpec(
            id=c.cell_id,
            anchor_ic=c.anchor_ic,
            members=c.members,
            rigid_couples=c.rigid_couples,
            role=c.role,
        )
        for c in cells
    )

    diagnostics = {
        "root_sch": str(graph.root_sch),
        "sheet_count": len(graph.sheets),
        "symbol_count": len(graph.symbols),
        "wire_edge_count": len(graph.wire_edges),
        "label_edge_count": len(graph.label_edges),
        "cell_count": len(cells),
        "ic_cell_count": sum(1 for c in cells if c.anchor_ic is not None),
        "satellite_cell_count": sum(1 for c in cells if c.anchor_ic is None),
        "decoupling_bound_count": len(decoupling_owners),
        "missing_sheets": list(graph.missing_sheets),
        "cells": [
            {
                "id": c.cell_id,
                "sheet": c.sheet_name,
                "anchor_ic": c.anchor_ic,
                "anchor_ref": c.anchor_ref,
                "role": c.role,
                "count": len(c.members),
                "area_mm2": round(c.area_mm2, 2),
                "members": list(c.members),
            }
            for c in cells
        ],
    }

    return SchematicCellPlan(
        graph=graph,
        cells=tuple(cells),
        modules=modules,
        decoupling_owners=decoupling_owners,
        decoupling_reasons=decoupling_reasons,
        cell_graph=dict(cell_graph),
        anchor_tethers={k: dict(v) for k, v in anchor_tethers.items()},
        cell_of=cell_of,
        diagnostics=diagnostics,
    )
