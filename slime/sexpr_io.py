"""Zero-dependency lossless S-expression span scanner, AST reader, and .kicad_dru parser."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Dict, List, Mapping, Optional, Set, Tuple, Union


SExprAtom = str
SExprList = List["SExprNode"]
SExprNode = Union[SExprAtom, SExprList]


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    tag: str


def strip_line_comments(text: str) -> str:
    """Strip `#` line comments outside double-quoted strings."""
    out: List[str] = []
    i = 0
    n = len(text)
    in_str = False
    while i < n:
        ch = text[i]
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
        else:
            if ch == '"':
                in_str = True
                out.append(ch)
                i += 1
            elif ch == "#":
                while i < n and text[i] != "\n":
                    i += 1
            else:
                out.append(ch)
                i += 1
    return "".join(out)


def parse_sexpr_forest(text: str) -> List[SExprNode]:
    """Parse a sequence of S-expressions into nested Python lists/strings."""
    clean = strip_line_comments(text)
    stack: List[SExprList] = [[]]
    i = 0
    n = len(clean)
    while i < n:
        ch = clean[i]
        if ch.isspace():
            i += 1
        elif ch == "(":
            lst: SExprList = []
            stack[-1].append(lst)
            stack.append(lst)
            i += 1
        elif ch == ")":
            if len(stack) > 1:
                stack.pop()
            i += 1
        elif ch == '"':
            i += 1
            buf: List[str] = []
            while i < n:
                c = clean[i]
                if c == "\\" and i + 1 < n:
                    buf.append(clean[i + 1])
                    i += 2
                elif c == '"':
                    i += 1
                    break
                else:
                    buf.append(c)
                    i += 1
            stack[-1].append("".join(buf))
        else:
            j = i
            while j < n and not clean[j].isspace() and clean[j] not in ("(", ")"):
                j += 1
            stack[-1].append(clean[i:j])
            i = j
    return stack[0]


def scan_child_spans(text: str, parent_start: int = 0) -> List[Span]:
    """Return exact (start, end, tag) byte/char spans for direct child lists inside a parent list."""
    n = len(text)
    i = parent_start
    # Find opening '(' of root list if parent_start == 0
    while i < n and text[i] != "(":
        i += 1
    if i >= n:
        return []
    i += 1  # inside root
    spans: List[Span] = []
    depth = 1
    in_str = False
    child_start = -1
    while i < n and depth > 0:
        ch = text[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == "#":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "(":
            if depth == 1:
                child_start = i
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 1 and child_start >= 0:
                block = text[child_start : i + 1]
                # Extract first atom tag
                k = 1
                while k < len(block) and block[k].isspace():
                    k += 1
                k_end = k
                while k_end < len(block) and not block[k_end].isspace() and block[k_end] not in ("(", ")"):
                    k_end += 1
                spans.append(Span(child_start, i + 1, block[k:k_end]))
                child_start = -1
        i += 1
    return spans


_UNIT_RE = re.compile(r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*(mm|mil|in|um)?\s*$", re.IGNORECASE)


def parse_length_um(token: str) -> Optional[int]:
    m = _UNIT_RE.match(str(token))
    if not m:
        return None
    val = float(m.group(1))
    unit = (m.group(2) or "mm").lower()
    if unit == "mm":
        return round(val * 1000.0)
    if unit == "um":
        return round(val)
    if unit == "mil":
        return round(val * 25.4)
    if unit == "in":
        return round(val * 25400.0)
    return None


@dataclass(frozen=True)
class DruRulesSummary:
    hole_clearance_um: int = 0
    slot_hole_clearance_um: int = 0
    clearance_um: int = 0
    track_width_um: int = 0
    via_diameter_um: int = 0
    via_drill_um: int = 0
    hole_to_hole_um: int = 0
    edge_clearance_um: int = 0
    conditional_rules: Tuple[str, ...] = ()
    netclass_width_rules_um: Tuple[Tuple[str, str, int, int], ...] = ()
    diff_pair_gap_um: int = 0
    diff_pair_width_um: int = 0
    diff_pair_via_gap_um: int = 0
    diff_pair_skew_um: int = 0

    @property
    def netclass_min_widths_um(self) -> Tuple[Tuple[str, str, int], ...]:
        """Back-compatible view of `(netclass, layer_scope, min_um)`."""
        return tuple((nc, ls, mn) for nc, ls, mn, _mx in self.netclass_width_rules_um if mn > 0)


def load_kicad_pro_netclasses(pro_path: str | Path) -> Tuple[Dict[str, Dict[str, float]], Dict[str, List[str]], List[Tuple[str, str]]]:
    """Read `.kicad_pro` `net_settings` once -> `(class_specs_mm, netclass_assignments, netclass_patterns)`.

    `class_specs_mm[class_name]` holds finite positive numeric entries (e.g. `clearance`, `track_width`).
    """
    p = Path(pro_path)
    if not p.is_file():
        return {}, {}, []
    try:
        data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return {}, {}, []
    ns = data.get("net_settings") if isinstance(data, dict) else None
    if not isinstance(ns, dict):
        return {}, {}, []
    class_specs: Dict[str, Dict[str, float]] = {}
    for ce in ns.get("classes") or ():
        if not isinstance(ce, dict) or not isinstance(ce.get("name"), str):
            continue
        cname = ce["name"].strip()
        if not cname:
            continue
        spec: Dict[str, float] = {}
        for field in (
            "clearance",
            "track_width",
            "via_diameter",
            "via_drill",
            "diff_pair_width",
            "diff_pair_gap",
            "diff_pair_via_gap",
        ):
            val = ce.get(field)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
                spec[field] = float(val)
        class_specs[cname] = spec
    assignments: Dict[str, List[str]] = {}
    raw_assign = ns.get("netclass_assignments")
    if isinstance(raw_assign, dict):
        for nn, cls_vals in raw_assign.items():
            if isinstance(nn, str) and isinstance(cls_vals, list):
                cleaned = [str(c).strip() for c in cls_vals if isinstance(c, str) and c.strip()]
                if cleaned:
                    assignments[nn] = cleaned
    patterns: List[Tuple[str, str]] = []
    raw_pats = ns.get("netclass_patterns")
    if isinstance(raw_pats, list):
        for pe in raw_pats:
            if not isinstance(pe, dict):
                continue
            ps, cn = pe.get("pattern"), pe.get("netclass")
            if isinstance(ps, str) and ps and isinstance(cn, str) and cn.strip():
                patterns.append((ps, cn.strip()))
    return class_specs, assignments, patterns


def resolve_scoped_layer_width_bounds(
    dru: DruRulesSummary,
    net_classes: Mapping[str, Set[str]],
) -> Dict[Tuple[str, bool], Tuple[int, int]]:
    """Map `(net_name, is_inner_layer)` -> `(min_um, max_um)` from layer-scoped `.kicad_dru` netclass rules."""
    bounds: Dict[Tuple[str, bool], Tuple[int, int]] = {}
    for nc_nm, lscope, min_um, max_um in dru.netclass_width_rules_um:
        ls_low = lscope.lower()
        if ls_low not in ("inner", "outer") or (min_um <= 0 and max_um <= 0):
            continue
        is_inner = ls_low == "inner"
        for nn, cset in net_classes.items():
            if nc_nm not in cset:
                continue
            cur_min, cur_max = bounds.get((nn, is_inner), (0, 0))
            next_min = max(cur_min, min_um) if min_um > 0 else cur_min
            next_max = (min(cur_max, max_um) if cur_max > 0 else max_um) if max_um > 0 else cur_max
            bounds[(nn, is_inner)] = (next_min, next_max)
    return bounds


def parse_kicad_dru(dru_path: str | Path) -> DruRulesSummary:
    """Parse `.kicad_dru` custom rules with comment stripping, unit conversion, severity & condition awareness."""
    p = Path(dru_path)
    if not p.is_file():
        return DruRulesSummary()
    forest = parse_sexpr_forest(p.read_text(encoding="utf-8", errors="replace"))
    hole_clr = 0
    slot_clr = 0
    clr = 0
    trk = 0
    via_od = 0
    via_drl = 0
    h2h = 0
    edge_clr = 0
    dp_gap = 0
    dp_width = 0
    dp_via_gap = 0
    dp_skew = 0
    cond_names: List[str] = []
    nc_width_rules: List[Tuple[str, str, int, int]] = []

    for node in forest:
        if not isinstance(node, list) or not node or node[0] != "rule":
            continue
        rule_name = str(node[1]) if len(node) > 1 and isinstance(node[1], str) else ""
        severity = "error"
        cond_str = ""
        layer_scope = ""
        constraints: List[Tuple[str, Optional[int], Optional[int]]] = []
        for sub in node[1:]:
            if not isinstance(sub, list) or not sub:
                continue
            head = str(sub[0])
            if head == "severity" and len(sub) >= 2:
                severity = str(sub[1]).lower()
            elif head == "condition" and len(sub) >= 2:
                cond_str = str(sub[1])
            elif head == "layer" and len(sub) >= 2:
                layer_scope = str(sub[1]).strip()
            elif head == "constraint" and len(sub) >= 2:
                ctype = str(sub[1])
                min_um: Optional[int] = None
                max_um: Optional[int] = None
                for arg in sub[2:]:
                    if isinstance(arg, list) and len(arg) >= 2:
                        if str(arg[0]) == "min":
                            min_um = parse_length_um(str(arg[1]))
                        elif str(arg[0]) == "max":
                            max_um = parse_length_um(str(arg[1]))
                constraints.append((ctype, min_um, max_um))
        if severity == "ignore":
            continue
        if cond_str:
            cond_names.append(rule_name or cond_str)
        is_slot_cond = "slot" in cond_str.lower() or "oval" in cond_str.lower() or "slot" in rule_name.lower()
        nc_match = re.match(r"^\s*A\.NetClass\s*==\s*['\"]([^'\"]+)['\"]\s*$", cond_str)
        for ctype, min_um, max_um in constraints:
            if ctype == "track_width" and nc_match and (min_um is not None or max_um is not None):
                nc_width_rules.append((nc_match.group(1), layer_scope, min_um or 0, max_um or 0))
                continue
            if min_um is None:
                continue
            if ctype in ("hole_clearance", "physical_hole_clearance"):
                if is_slot_cond:
                    slot_clr = max(slot_clr, min_um)
                elif not cond_str:
                    hole_clr = max(hole_clr, min_um)
                else:
                    slot_clr = max(slot_clr, min_um)
            elif ctype == "clearance" and not cond_str:
                clr = max(clr, min_um)
            elif ctype == "track_width" and not cond_str:
                trk = max(trk, min_um)
            elif ctype == "via_diameter" and not cond_str:
                via_od = max(via_od, min_um)
            elif ctype == "via_drill" and not cond_str:
                via_drl = max(via_drl, min_um)
            elif ctype == "hole_to_hole" and not cond_str:
                h2h = max(h2h, min_um)
            elif ctype == "edge_clearance" and not cond_str:
                edge_clr = max(edge_clr, min_um)
            elif ctype == "diff_pair_gap":
                dp_gap = max(dp_gap, min_um)
            elif ctype == "diff_pair_width":
                dp_width = max(dp_width, min_um)
            elif ctype == "diff_pair_via_gap":
                dp_via_gap = max(dp_via_gap, min_um)
            elif ctype == "skew" and max_um is not None:
                dp_skew = min(dp_skew, max_um) if dp_skew > 0 else max_um

    return DruRulesSummary(
        hole_clearance_um=hole_clr,
        slot_hole_clearance_um=max(slot_clr, hole_clr),
        clearance_um=clr,
        track_width_um=trk,
        via_diameter_um=via_od,
        via_drill_um=via_drl,
        hole_to_hole_um=h2h,
        edge_clearance_um=edge_clr,
        conditional_rules=tuple(cond_names),
        netclass_width_rules_um=tuple(nc_width_rules),
        diff_pair_gap_um=dp_gap,
        diff_pair_width_um=dp_width,
        diff_pair_via_gap_um=dp_via_gap,
        diff_pair_skew_um=dp_skew,
    )


def clone_non_keepout_zones_sexpr(src_text: str, dst_text: str) -> str:
    """Losslessly copy non-keepout `(zone ...)` blocks from src_text into dst_text before final `)`."""
    src_spans = scan_child_spans(src_text)
    zone_blocks: List[str] = []
    for sp in src_spans:
        if sp.tag != "zone":
            continue
        block = src_text[sp.start : sp.end]
        parsed = parse_sexpr_forest(block)
        if not parsed or not isinstance(parsed[0], list):
            continue
        is_keepout = any(isinstance(sub, list) and sub and sub[0] == "keepout" for sub in parsed[0][1:])
        if is_keepout:
            continue
        zone_blocks.append(block)
    if not zone_blocks:
        return dst_text
    end_idx = dst_text.rfind(")")
    if end_idx < 0:
        raise ValueError("malformed destination .kicad_pcb (missing closing paren)")
    return dst_text[:end_idx] + "\n\t" + "\n\t".join(zone_blocks) + "\n" + dst_text[end_idx:]
