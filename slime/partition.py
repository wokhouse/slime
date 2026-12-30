"""Two-sided onion-cell F/B face partitioner for slime."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

import shapely as sh
from shapely.ops import unary_union

from .config import (
    DEFAULT_COPPER_GAP_NM,
    DEFAULT_EDGE_INSET_NM,
    DEFAULT_GAP_NM,
    NM,
)
from .io_utils import _assert_no_symlink_components, copy_kicad_sidecars
from .model import (
    BoardSpec,
    ObstacleSpec,
    PartSpec,
    Pose,
    part_court_at,
)
from .nets import classify_part_role, is_ground_net
from .onion import peel_circuit_web
from .spatial import find_decoupling_assignments

_UI_PREFIX_RE = re.compile(r"^(?:LED|DISP|LCD|OLED|KEY|ENC|SPK|MIC|BL)\d*$", re.IGNORECASE)
_UI_REF_LEADING_RE = re.compile(r"^([A-Za-z]+)")
_UI_FP_KEYWORDS = (
    "led",
    "everlight",
    "neopixel",
    "ws2812",
    "sk6812",
    "lcd",
    "oled",
    "display",
    "tft",
    "fpc_lcd",
    "switch",
    "button",
    "tact",
    "b3u-",
    "joystick",
    "dpad",
    "encoder",
    "speaker",
    "buzzer",
    "usb_c",
    "microsd",
    "card_socket",
    "jack",
    "pj_313",
)
_EXACT_THRESHOLD_DEFAULT = 14
_DEFAULT_PACKING_RATIO = 0.72


@dataclass(frozen=True)
class OnionCell:
    """One indivisible group of movable components assigned together to F or B."""

    cell_id: str
    nucleus: str
    members: Tuple[str, ...]
    area_mm2: float
    native_face: str
    anchor_affinity_f: float
    anchor_affinity_b: float


@dataclass(frozen=True)
class FacePartitionResult:
    """Result of partitioning movable onion cells across F and B faces."""

    assignments: Dict[str, str]
    cell_assignments: Dict[str, str]
    cells: Tuple[OnionCell, ...]
    fixed_anchors: Dict[str, str]
    method: str
    feasible: bool
    free_area_mm2: Dict[str, float]
    capacity_area_mm2: Dict[str, float]
    used_area_mm2: Dict[str, float]
    packing_ratio: float
    inter_face_cut_weight: float
    inter_face_cut_count: int
    all_inter_face_cut_count: int
    anchor_mismatch: float
    objective: float
    flipped_from_native: Tuple[str, ...]


def _is_ui_ref(ref: str, fp_name: str = "", value: str = "") -> bool:
    """Return True for UI, display, LED, switch, button, or connector footprints."""
    clean = ref[4:] if ref.startswith("OPP_") else ref
    m = _UI_REF_LEADING_RE.match(clean)
    prefix = m.group(1).upper() if m else ""
    if prefix in {"LED", "DISP", "LCD", "OLED", "KEY", "ENC", "SPK", "MIC", "SW", "BTN", "BT"}:
        return True
    if _UI_PREFIX_RE.match(clean):
        return True
    hay = f"{fp_name} {value}".lower()
    if any(kw in hay for kw in _UI_FP_KEYWORDS):
        return True
    return False


def _is_anchor_part(
    ref: str,
    part: PartSpec,
    *,
    fix_ui: bool = True,
    fp_meta: Optional[Mapping[str, Tuple[str, str]]] = None,
) -> bool:
    if part.fixed:
        return True
    role = classify_part_role(ref, len(part.pads))
    if role in ("connector", "mounting"):
        return True
    if fix_ui:
        fp_name, val = fp_meta.get(ref, ("", "")) if fp_meta else ("", "")
        if _is_ui_ref(ref, fp_name, val):
            return True
    return False


def _clip_to_edge(geom: sh.Geometry, edge: sh.Geometry) -> sh.Geometry:
    if geom is None or geom.is_empty or edge is None or edge.is_empty:
        return sh.Polygon()
    inter = geom.intersection(edge)
    if inter.is_empty:
        return sh.Polygon()
    if inter.geom_type in ("Polygon", "MultiPolygon"):
        return inter
    polys = [g for g in getattr(inter, "geoms", ()) if g.geom_type in ("Polygon", "MultiPolygon") and not g.is_empty]
    if not polys:
        return sh.Polygon()
    return unary_union(polys)


def _compute_free_area_mm2(
    spec: BoardSpec,
    fixed_anchors: Mapping[str, str],
    *,
    extra_obstacles_by_face: Optional[Mapping[str, Sequence[sh.Geometry]]] = None,
) -> Dict[str, float]:
    """Compute free courtyard area (mm^2) on F and B after subtracting keepouts, drills, and anchors."""
    edge = spec.edge_poly
    if edge is None or edge.is_empty:
        return {"F": 0.0, "B": 0.0}
    board_area_mm2 = float(edge.area) / 1e12
    out: Dict[str, float] = {}
    for face in ("F", "B"):
        blockers: List[sh.Geometry] = []
        for obs in spec.obstacles:
            if obs.kind not in ("rule", "drill"):
                continue
            if obs.kind == "drill" or obs.face == face:
                poly = obs.poly
                if poly is not None and not poly.is_empty:
                    if obs.kind == "drill" and obs.gap_nm > 0:
                        poly = poly.buffer(obs.gap_nm)
                    clipped = _clip_to_edge(poly, edge)
                    if not clipped.is_empty:
                        blockers.append(clipped)
        if extra_obstacles_by_face:
            for g in extra_obstacles_by_face.get(face, ()):
                clipped = _clip_to_edge(g, edge)
                if not clipped.is_empty:
                    blockers.append(clipped)
        for ref, a_face in fixed_anchors.items():
            if a_face != face:
                continue
            part = spec.parts.get(ref)
            if part is None or part.court0.is_empty:
                continue
            court = part_court_at(part, Pose(part.x0_nm, part.y0_nm, part.ang0_deg))
            clipped = _clip_to_edge(court, edge)
            if not clipped.is_empty:
                blockers.append(clipped)
        blocked_area_mm2 = (float(unary_union(blockers).area) / 1e12) if blockers else 0.0
        out[face] = max(0.0, board_area_mm2 - blocked_area_mm2)
    return out


def _build_unified_spec(
    spec: BoardSpec,
    fixed_anchors: Mapping[str, str],
) -> BoardSpec:
    """Return a copy of `spec` without OPP_ virtuals and with `fixed` synced to `fixed_anchors`."""
    parts: Dict[str, PartSpec] = {}
    for ref, part in spec.parts.items():
        if ref.startswith("OPP_"):
            continue
        is_fixed = ref in fixed_anchors
        parts[ref] = PartSpec(
            ref=part.ref,
            face=part.face,
            fixed=is_fixed,
            can_rotate=not is_fixed,
            x0_nm=part.x0_nm,
            y0_nm=part.y0_nm,
            ang0_deg=part.ang0_deg,
            court0=part.court0,
            pads=part.pads,
            is_two_pin=part.is_two_pin,
            role=part.role,
            fab0=part.fab0,
            allowed_angles=part.allowed_angles,
        )
    return BoardSpec(
        name=spec.name,
        face=spec.face,
        edge_poly=spec.edge_poly,
        allowed_poly=spec.allowed_poly,
        parts=parts,
        obstacles=list(spec.obstacles),
        nets=[
            type(net)(
                name=net.name,
                tier=net.tier,
                weight=net.weight,
                pins=[(r, pn) for r, pn in net.pins if r in parts],
            )
            for net in spec.nets
        ],
        gap_nm=spec.gap_nm,
        copper_gap_nm=spec.copper_gap_nm,
        moving_rules=list(spec.moving_rules),
    )


def _group_onion_cells(
    unified: BoardSpec,
    fixed_anchors: Mapping[str, str],
    *,
    min_nucleus_pads: int,
    min_nucleus_area_mm2: float,
) -> List[OnionCell]:
    """Group all movable components into indivisible IC onion cells using `peel_circuit_web`."""
    movable_refs = sorted(r for r in unified.parts if r not in fixed_anchors)
    if not movable_refs:
        return []

    web = peel_circuit_web(
        unified,
        min_nucleus_pads=min_nucleus_pads,
        min_nucleus_area_mm2=min_nucleus_area_mm2,
    )
    decap_map = find_decoupling_assignments(unified, poses=None, explicit_nuclei=web.movable_nuclei)
    movable_nuclei_set = set(web.movable_nuclei)

    # First assign each movable ref to its onion nucleus via peel_circuit_web
    cell_of: Dict[str, str] = {}
    for r in movable_refs:
        if r in movable_nuclei_set:
            cell_of[r] = r
            continue
        owner = web.owner1.get(r, "")
        if owner in movable_nuclei_set:
            cell_of[r] = owner
        elif owner in fixed_anchors:
            cell_of[r] = f"anchor_sat:{owner}"
        elif owner in unified.parts:
            cell_of[r] = owner
        else:
            cell_of[r] = f"solo:{r}"

    # Keep decoupling caps pinned into their parent IC's cell (even across >20-pin rails skipped by peel_circuit_web)
    for cap_ref, da in sorted(decap_map.items()):
        if cap_ref not in cell_of:
            continue
        parent = da.parent_ref
        if parent in cell_of:
            cell_of[cap_ref] = cell_of[parent]
        elif parent in fixed_anchors:
            cell_of[cap_ref] = f"anchor_sat:{parent}"

    # Build OnionCell records
    groups: Dict[str, List[str]] = defaultdict(list)
    for r in movable_refs:
        groups[cell_of[r]].append(r)

    cells: List[OnionCell] = []
    for cid in sorted(groups):
        members = tuple(sorted(groups[cid]))
        nucleus = cid.split(":", 1)[1] if ":" in cid else cid
        area_mm2 = sum(float(unified.parts[r].court0.area) / 1e12 for r in members if not unified.parts[r].court0.is_empty)
        aff_f = 0.0
        aff_b = 0.0
        for r in members:
            amap = web.affinity.get(r, {})
            for a_ref, a_val in amap.items():
                a_face = fixed_anchors.get(a_ref)
                if a_face == "F":
                    aff_f += float(a_val)
                elif a_face == "B":
                    aff_b += float(a_val)
        # If this cell is satellites directly owned by a fixed anchor, reinforce that anchor affinity
        if cid.startswith("anchor_sat:") and nucleus in fixed_anchors:
            a_face = fixed_anchors[nucleus]
            if a_face == "F":
                aff_f += 0.5 * len(members)
            else:
                aff_b += 0.5 * len(members)
        # Majority native face (weighted by courtyard area, tie-break by count then F)
        area_f = sum(
            float(unified.parts[r].court0.area) for r in members if unified.parts[r].face == "F"
        )
        area_b = sum(
            float(unified.parts[r].court0.area) for r in members if unified.parts[r].face == "B"
        )
        native_face = "B" if area_b > area_f else "F"
        cells.append(
            OnionCell(
                cell_id=cid,
                nucleus=nucleus,
                members=members,
                area_mm2=area_mm2,
                native_face=native_face,
                anchor_affinity_f=aff_f,
                anchor_affinity_b=aff_b,
            )
        )
    return cells


def _prepare_net_terms(
    unified: BoardSpec,
    cells: Sequence[OnionCell],
    fixed_anchors: Mapping[str, str],
) -> Tuple[List[Tuple[int, bool, bool, float]], List[Tuple[int, bool, bool]]]:
    """Return (scored_hyperedges, all_non_gnd_hyperedges) encoded as cell bitmasks."""
    cell_idx_of: Dict[str, int] = {}
    for ci, cell in enumerate(cells):
        for r in cell.members:
            cell_idx_of[r] = ci

    scored: List[Tuple[int, bool, bool, float]] = []
    all_non_gnd: List[Tuple[int, bool, bool]] = []
    for net in unified.nets:
        if is_ground_net(net.name) or len(net.pins) < 2:
            continue
        refs = list(dict.fromkeys(r for r, _ in net.pins if r in unified.parts))
        if len(refs) < 2:
            continue
        mask = 0
        fix_f = False
        fix_b = False
        for r in refs:
            if r in fixed_anchors:
                if fixed_anchors[r] == "B":
                    fix_b = True
                else:
                    fix_f = True
            elif r in cell_idx_of:
                mask |= 1 << cell_idx_of[r]
        if mask == 0 and not (fix_f and fix_b):
            continue
        all_non_gnd.append((mask, fix_f, fix_b))
        if len(refs) <= 20:
            # Strongly keep tier-1 hot-loop / power-input nets (e.g. VIN_CHG, SW/LX) on one face
            wt = float(net.weight) * (10.0 if net.tier == 1 else 1.0)
            scored.append((mask, fix_f, fix_b, wt))
    return scored, all_non_gnd


def _eval_mask(
    assign_bits: int,
    cell_areas: Sequence[float],
    mis_if_f: Sequence[float],
    mis_if_b: Sequence[float],
    scored_nets: Sequence[Tuple[int, bool, bool, float]],
    cap_f: float,
    cap_b: float,
    anchor_weight: float,
    balance_weight: float = 0.0,
) -> Tuple[float, float, float, float, float, int]:
    """Evaluate (overflow, objective, cut_weight, anchor_mismatch, used_b, cut_count)."""
    n_cells = len(cell_areas)
    used_f = 0.0
    used_b = 0.0
    mismatch = 0.0
    for ci in range(n_cells):
        if (assign_bits >> ci) & 1:
            used_b += cell_areas[ci]
            mismatch += mis_if_b[ci]
        else:
            used_f += cell_areas[ci]
            mismatch += mis_if_f[ci]
    overflow = max(0.0, used_f - cap_f) + max(0.0, used_b - cap_b)
    cut_w = 0.0
    cut_c = 0
    for mask, fix_f, fix_b, wt in scored_nets:
        has_b = fix_b or bool(assign_bits & mask)
        if has_b:
            has_f = fix_f or bool((~assign_bits) & mask)
            if has_f:
                cut_w += wt
                cut_c += 1
    tot_area = used_f + used_b
    imbalance = (abs(used_f - used_b) / tot_area) if tot_area > 1e-9 else 0.0
    obj = cut_w + anchor_weight * mismatch + balance_weight * imbalance
    return overflow, obj, cut_w, mismatch, used_b, cut_c


def _solve_exact(
    cells: Sequence[OnionCell],
    scored_nets: Sequence[Tuple[int, bool, bool, float]],
    cap_f: float,
    cap_b: float,
    anchor_weight: float,
    balance_weight: float = 0.0,
) -> Tuple[int, bool]:
    n = len(cells)
    areas = [c.area_mm2 for c in cells]
    mis_f = [c.anchor_affinity_b for c in cells]
    mis_b = [c.anchor_affinity_f for c in cells]
    total_area = sum(areas)
    native_bits = 0
    for ci, c in enumerate(cells):
        if c.native_face == "B":
            native_bits |= 1 << ci

    best_feasible_key: Optional[Tuple[float, float, int]] = None
    best_feasible_bits: int = 0
    best_infeas_key: Optional[Tuple[float, float, int]] = None
    best_infeas_bits: int = 0

    for bits in range(1 << n):
        used_b = 0.0
        mismatch = 0.0
        for ci in range(n):
            if (bits >> ci) & 1:
                used_b += areas[ci]
                mismatch += mis_b[ci]
            else:
                mismatch += mis_f[ci]
        used_f = total_area - used_b
        overflow = max(0.0, used_f - cap_f) + max(0.0, used_b - cap_b)
        cut_w = 0.0
        for mask, fix_f, fix_b, wt in scored_nets:
            if (fix_b or (bits & mask)) and (fix_f or ((~bits) & mask)):
                cut_w += wt
        imbalance = (abs(used_f - used_b) / total_area) if total_area > 1e-9 else 0.0
        obj = cut_w + anchor_weight * mismatch + balance_weight * imbalance
        flips = (bits ^ native_bits).bit_count()
        if overflow <= 1e-9:
            key = (obj, abs(used_f - used_b), flips)
            if best_feasible_key is None or key < best_feasible_key:
                best_feasible_key = key
                best_feasible_bits = bits
        else:
            key = (overflow, obj, flips)
            if best_infeas_key is None or key < best_infeas_key:
                best_infeas_key = key
                best_infeas_bits = bits

    if best_feasible_key is not None:
        return best_feasible_bits, True
    return best_infeas_bits, False


def _solve_greedy_local_swap(
    cells: Sequence[OnionCell],
    scored_nets: Sequence[Tuple[int, bool, bool, float]],
    cap_f: float,
    cap_b: float,
    anchor_weight: float,
    balance_weight: float = 0.0,
) -> Tuple[int, bool]:
    n = len(cells)
    areas = [c.area_mm2 for c in cells]
    mis_f = [c.anchor_affinity_b for c in cells]
    mis_b = [c.anchor_affinity_f for c in cells]

    # Greedy initialization: place largest cells first onto the best feasible face
    order = sorted(range(n), key=lambda ci: (-areas[ci], -(mis_f[ci] + mis_b[ci]), cells[ci].cell_id))
    bits = 0
    used_f = 0.0
    used_b = 0.0
    placed_mask = 0
    for ci in order:
        a = areas[ci]
        # Score marginal cut + anchor mismatch using already-placed cells & fixed anchors
        inc_f = anchor_weight * mis_f[ci]
        inc_b = anchor_weight * mis_b[ci]
        bit_ci = 1 << ci
        active_other = placed_mask
        for mask, fix_f, fix_b, wt in scored_nets:
            if not (mask & bit_ci):
                continue
            other = mask & active_other
            o_f = fix_f or bool((~bits) & other)
            o_b = fix_b or bool(bits & other)
            if o_b and not o_f:
                inc_f += wt
            elif o_f and not o_b:
                inc_b += wt
        fit_f = (used_f + a) <= cap_f + 1e-9
        fit_b = (used_b + a) <= cap_b + 1e-9
        if fit_f and fit_b:
            choose_b = (inc_b < inc_f) or (
                math.isclose(inc_b, inc_f, abs_tol=1e-9) and (used_b - cap_b) < (used_f - cap_f)
            )
        elif fit_f:
            choose_b = False
        elif fit_b:
            choose_b = True
        else:
            ov_f = max(0.0, used_f + a - cap_f) - max(0.0, used_f - cap_f)
            ov_b = max(0.0, used_b + a - cap_b) - max(0.0, used_b - cap_b)
            choose_b = (ov_b, inc_b) < (ov_f, inc_f)
        if choose_b:
            bits |= bit_ci
            used_b += a
        else:
            used_f += a
        placed_mask |= bit_ci

    def _key(b: int) -> Tuple[float, float]:
        ov, obj, *_ = _eval_mask(b, areas, mis_f, mis_b, scored_nets, cap_f, cap_b, anchor_weight, balance_weight)
        return (0.0 if ov <= 1e-9 else ov, obj)

    cur_key = _key(bits)
    # Multi-pass 1-cell flip + 2-cell swap local improvement
    for _ in range(max(4, n * 2)):
        best_bits = bits
        best_key = cur_key
        # 1-cell flips
        for i in range(n):
            cand = bits ^ (1 << i)
            k = _key(cand)
            if k < best_key:
                best_key = k
                best_bits = cand
        # 2-cell swaps (only across opposite faces)
        for i in range(n):
            bi = (bits >> i) & 1
            for j in range(i + 1, n):
                if ((bits >> j) & 1) == bi:
                    continue
                cand = bits ^ (1 << i) ^ (1 << j)
                k = _key(cand)
                if k < best_key:
                    best_key = k
                    best_bits = cand
        if best_bits == bits:
            break
        bits = best_bits
        cur_key = best_key

    return bits, (cur_key[0] <= 1e-9)


def partition_board_spec(
    spec: BoardSpec,
    *,
    packing_ratio: float = _DEFAULT_PACKING_RATIO,
    anchor_weight: float = 1.0,
    balance_weight: float = 120.0,
    exact_threshold: int = _EXACT_THRESHOLD_DEFAULT,
    fix_ui: bool = True,
    min_nucleus_pads: int = 4,
    min_nucleus_area_mm2: float = 4.0,
    fp_meta: Optional[Mapping[str, Tuple[str, str]]] = None,
    extra_obstacles_by_face: Optional[Mapping[str, Sequence[sh.Geometry]]] = None,
) -> FacePartitionResult:
    """Partition movable onion cells of `spec` across F and B faces.

    Fixed/locked/UI/connector/button/LED/display/mounting parts stay pinned on their current face.
    Uses exact bitmask enumeration when `len(cells) <= exact_threshold`, otherwise greedy + local swap.
    """
    if not (0.0 < packing_ratio <= 1.0):
        raise ValueError(f"packing_ratio must be in (0, 1], got {packing_ratio}")
    if not math.isfinite(anchor_weight) or anchor_weight < 0.0:
        raise ValueError(f"anchor_weight must be finite and >= 0, got {anchor_weight}")
    if exact_threshold < 0:
        raise ValueError(f"exact_threshold must be >= 0, got {exact_threshold}")

    fixed_anchors: Dict[str, str] = {}
    for ref, part in sorted(spec.parts.items()):
        if ref.startswith("OPP_"):
            continue
        if _is_anchor_part(ref, part, fix_ui=fix_ui, fp_meta=fp_meta):
            fixed_anchors[ref] = "B" if part.face == "B" else "F"

    unified = _build_unified_spec(spec, fixed_anchors)
    free_area = _compute_free_area_mm2(
        unified,
        fixed_anchors,
        extra_obstacles_by_face=extra_obstacles_by_face,
    )
    cap_area = {f: free_area[f] * packing_ratio for f in ("F", "B")}
    cells = _group_onion_cells(
        unified,
        fixed_anchors,
        min_nucleus_pads=min_nucleus_pads,
        min_nucleus_area_mm2=min_nucleus_area_mm2,
    )
    scored_nets, all_non_gnd = _prepare_net_terms(unified, cells, fixed_anchors)

    if not cells:
        bits, feasible, method = 0, True, "empty"
    elif len(cells) <= exact_threshold:
        bits, feasible = _solve_exact(cells, scored_nets, cap_area["F"], cap_area["B"], anchor_weight, balance_weight)
        method = "exact"
    else:
        bits, feasible = _solve_greedy_local_swap(cells, scored_nets, cap_area["F"], cap_area["B"], anchor_weight, balance_weight)
        method = "greedy_local_swap"

    areas = [c.area_mm2 for c in cells]
    mis_f = [c.anchor_affinity_b for c in cells]
    mis_b = [c.anchor_affinity_f for c in cells]
    _ov, obj, cut_w, mismatch, used_b, cut_c = _eval_mask(
        bits, areas, mis_f, mis_b, scored_nets, cap_area["F"], cap_area["B"], anchor_weight, balance_weight
    )
    total_cell_area = sum(areas)
    used_f = total_cell_area - used_b
    all_cut_c = sum(
        1 for mask, fix_f, fix_b, in all_non_gnd if (fix_b or (bits & mask)) and (fix_f or ((~bits) & mask))
    )

    cell_assignments: Dict[str, str] = {}
    assignments: Dict[str, str] = dict(fixed_anchors)
    for ci, cell in enumerate(cells):
        face = "B" if ((bits >> ci) & 1) else "F"
        cell_assignments[cell.cell_id] = face
        for r in cell.members:
            assignments[r] = face

    flipped = tuple(
        sorted(r for r, f in assignments.items() if r in unified.parts and unified.parts[r].face != f)
    )
    return FacePartitionResult(
        assignments=assignments,
        cell_assignments=cell_assignments,
        cells=tuple(cells),
        fixed_anchors=fixed_anchors,
        method=method,
        feasible=feasible,
        free_area_mm2=free_area,
        capacity_area_mm2=cap_area,
        used_area_mm2={"F": used_f, "B": used_b},
        packing_ratio=packing_ratio,
        inter_face_cut_weight=cut_w,
        inter_face_cut_count=cut_c,
        all_inter_face_cut_count=all_cut_c,
        anchor_mismatch=mismatch,
        objective=obj,
        flipped_from_native=flipped,
    )


def partition_kicad_board(
    pcb_path: str | Path,
    *,
    packing_ratio: float = _DEFAULT_PACKING_RATIO,
    anchor_weight: float = 1.0,
    balance_weight: float = 120.0,
    exact_threshold: int = _EXACT_THRESHOLD_DEFAULT,
    edge_inset_mm: float = DEFAULT_EDGE_INSET_NM / NM,
    gap_mm: float = DEFAULT_GAP_NM / NM,
    copper_gap_mm: float = DEFAULT_COPPER_GAP_NM / NM,
    fix_locked: bool = True,
    fix_connectors: bool = True,
    fix_mounting: bool = True,
    fix_ui: bool = True,
    allow_routed: bool = False,
    min_nucleus_pads: int = 4,
    min_nucleus_area_mm2: float = 4.0,
) -> FacePartitionResult:
    """Load a KiCad PCB (both faces) and partition movable onion cells between F and B."""
    from . import kicad_io as kio
    from ._kicad import shape_poly_set_to_shapely

    path = Path(pcb_path).resolve(strict=True)
    if not path.is_file() or path.suffix != ".kicad_pcb":
        raise ValueError(f"expected a .kicad_pcb file, got {path}")
    k = kio._pcbnew()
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

        obstacles: List[ObstacleSpec] = []
        for i, zone in enumerate(board.Zones()):
            for face_name, cu_id in (("F", k.F_Cu), ("B", k.B_Cu)):
                if kio._is_placement_rule_area(zone, cu_id):
                    raw_poly = shape_poly_set_to_shapely(
                        zone.Outline(), unit="nm", fix_invalid=True, allow_empty=True
                    )
                    clipped = kio._clip_to_edge(raw_poly, edge)
                    if not clipped.is_empty:
                        obstacles.append(
                            ObstacleSpec(f"zone{i}:{face_name}:{zone.GetZoneName()}", face_name, clipped, 0, "rule")
                        )

        parts: Dict[str, PartSpec] = {}
        fp_meta: Dict[str, Tuple[str, str]] = {}
        pins: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        for ref, fp in sorted(kio._footprints(board).items()):
            side = "B" if fp.IsFlipped() else "F"
            cu, court_layer, fab_layer = (
                (k.F_Cu, k.F_CrtYd, k.F_Fab) if side == "F" else (k.B_Cu, k.B_CrtYd, k.B_Fab)
            )
            role = classify_part_role(ref)
            fp_name = fp.GetFPIDAsString() if hasattr(fp, "GetFPIDAsString") else ""
            val = fp.GetValue() if hasattr(fp, "GetValue") else ""
            fp_meta[ref] = (fp_name, val)
            # Respect explicit footprint/pad locks, but do not treat KiCad organizational groups
            # (GetParentGroup) as locked anchors during F/B cell partitioning.
            locked = fix_locked and bool(fp.IsLocked() or any(p.IsLocked() for p in fp.Pads()))
            is_fixed = (
                locked
                or (fix_connectors and role == "connector")
                or (fix_mounting and role == "mounting")
                or (fix_ui and _is_ui_ref(ref, fp_name, val))
            )
            if is_fixed:
                obstacles.extend(kio._drills(k, fp, side, round(copper_gap_mm * NM)))
                if hasattr(fp, "Zones"):
                    for zi, zone in enumerate(fp.Zones()):
                        for face_name, cu_id in (("F", k.F_Cu), ("B", k.B_Cu)):
                            if kio._is_placement_rule_area(zone, cu_id):
                                raw_poly = shape_poly_set_to_shapely(
                                    zone.Outline(), unit="nm", fix_invalid=True, allow_empty=True
                                )
                                clipped = kio._clip_to_edge(raw_poly, edge)
                                if not clipped.is_empty:
                                    obstacles.append(
                                        ObstacleSpec(f"fpzone:{ref}:{zi}:{face_name}", face_name, clipped, 0, "rule")
                                    )
            pads = kio._pads(k, fp, cu)
            fab = kio._body(k, fp, fab_layer)
            court = kio._court(fp, court_layer, pads, fab)
            pos = fp.GetPosition()
            parts[ref] = PartSpec(
                ref=ref,
                face=side,
                fixed=is_fixed,
                can_rotate=not is_fixed,
                x0_nm=pos.x,
                y0_nm=pos.y,
                ang0_deg=fp.GetOrientationDegrees(),
                court0=court,
                pads=pads,
                is_two_pin=(len(pads) == 2),
                role=role,
                fab0=fab,
            )
            for pad in pads:
                if pad.net and pad.num:
                    pins[pad.net].append((ref, pad.num))

        nets = [kio._net(name, list(dict.fromkeys(refs)), parts) for name, refs in sorted(pins.items())]
        unified = BoardSpec(
            name=path.stem,
            face="F",
            edge_poly=edge,
            allowed_poly=allowed,
            parts=parts,
            obstacles=obstacles,
            nets=nets,
            gap_nm=round(gap_mm * NM),
            copper_gap_nm=round(copper_gap_mm * NM),
        )
    finally:
        del board

    return partition_board_spec(
        unified,
        packing_ratio=packing_ratio,
        anchor_weight=anchor_weight,
        balance_weight=balance_weight,
        exact_threshold=exact_threshold,
        fix_ui=fix_ui,
        min_nucleus_pads=min_nucleus_pads,
        min_nucleus_area_mm2=min_nucleus_area_mm2,
        fp_meta=fp_meta,
    )


def apply_face_partition_to_kicad(
    src_pcb_path: str | Path,
    dst_pcb_path: str | Path,
    assignments: Mapping[str, str],
    *,
    copy_project_files: bool = True,
) -> Path:
    """Copy `src_pcb_path` to `dst_pcb_path`, flipping only footprints whose assigned face changed."""
    from . import kicad_io as kio

    src = Path(src_pcb_path).resolve(strict=True)
    if not src.is_file() or src.suffix != ".kicad_pcb":
        raise ValueError(f"expected a .kicad_pcb file, got {src}")
    dst = Path(dst_pcb_path)
    _assert_no_symlink_components(dst)
    if src == dst.resolve() or (dst.exists() and src.samefile(dst)):
        raise ValueError("destination must not be the source board")

    k = kio._pcbnew()
    dst.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dst.parent) as tmp:
        work = Path(tmp) / dst.name
        shutil.copyfile(src, work)
        board = k.LoadBoard(str(work))
        try:
            fps = kio._footprints(board)
            expected: Dict[str, str] = {ref: ("B" if fp.IsFlipped() else "F") for ref, fp in fps.items()}
            for ref, face in assignments.items():
                if ref.startswith("OPP_"):
                    continue
                if face not in ("F", "B"):
                    raise ValueError(f"{ref}: face must be 'F' or 'B', got {face!r}")
                if ref not in fps:
                    raise ValueError(f"unknown footprint: {ref}")
                fp = fps[ref]
                cur = "B" if fp.IsFlipped() else "F"
                expected[ref] = face
                if cur != face:
                    fp.Flip(fp.GetPosition(), False)
            if not k.SaveBoard(str(work), board, True):
                raise RuntimeError(f"KiCad could not save {dst}")
            del fps
        finally:
            del board

        reloaded = k.LoadBoard(str(work))
        try:
            actual_fps = kio._footprints(reloaded)
            if actual_fps.keys() != expected.keys():
                raise RuntimeError("KiCad reload changed footprint references")
            for ref, want in expected.items():
                got = "B" if actual_fps[ref].IsFlipped() else "F"
                if got != want:
                    raise RuntimeError(f"KiCad reload face mismatch for {ref}: got {got}, expected {want}")
            del actual_fps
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
