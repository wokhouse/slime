"""Typed Pin-Relation Intermediate Representation (`PinRelationGraph`) between schematic and placement.

Compiles a `BoardSpec` plus optional `SchematicGraph` (`slime.schematic`) into explicit,
inspectable pin-to-pin electrical relations and compact semantic micro-cells:
  - `flying_cap`       : 2-pin passive with both pads on the same IC (`CPCA/CPCB`, `BOOT/SW`)
  - `hot_loop`         : Tier-1 <=3-pin local reservoir / switching / bias loop (`CP_P`, `VMID`, `SW`)
  - `osc_tank`         : crystal/resonator + load capacitors + IC clock pin pair
  - `decouples`        : 2-pin rail-to-GND cap bound to an exact `(owner_ref, supply_pad)`
  - `esd_guard`        : TVS/ESD clamp strictly ordered behind an external connector pin
  - `rc_snubber`       : 2-part series C+R shunt to GND off a signal/output net (e.g. Zobel)
  - `resistor_ladder`  : >=2 series resistors sharing private sense nodes between rail and GND
  - `pin_shunt`        : dedicated 2-pin config/sense shunt on a single IC pin (`ISET`, `VSET`, `TS`)
  - `series_inline`    : 2-pin passive bridging two distinct signal nets (with driver->load bias)
  - `pull_bias`        : 2-pin resistor/cap shunting a signal net to a power rail or GND
  - `diff_pair`        : matched signal pair (`_P/_N`, `+/-`, `HPL/HPR`, `TIP/RING`, `CC1/CC2`)
  - `bus_bundle`       : >=2 signal pins linking two multi-pin devices with physical pad edges
  - `power_stage`      : directed power-tree stage (`power_out` -> `power_in` loads)

Headless-importable (zero `pcbnew` dependency).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
import re
from collections.abc import Set as AbstractSet
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from slime.model import BoardSpec, NetSpec, PadSpec, PartSpec
from slime.nets import classify_part_role, is_ground_net
from slime.schematic import SchematicGraph, _auto_rigid_couples, _min_unit_distance, _ref_prefix, _sch_ref
from slime.spatial import find_decoupling_assignments

_NON_OWNER_PREFIXES = frozenset({"RN", "TP", "H", "MH", "FID", "MP", "NT", "LOGO", "G", "REF"})
_NON_IC_PREFIXES = frozenset({"RN", "Y", "X", "L", "D", "Q", "LED", "FB", "C", "R", "F", "JP", "TP", "RT", "SW", "BT", "BTN"})
_ESD_VALUE_RE = re.compile(r"(?:PESD|ESD|TVS|USBLC|PRTR|TPD|SMBJ|SMAJ|SMF|SP05|SRV05)", re.IGNORECASE)
_DIFF_SUFFIX_PAIRS = (
    ("_P", "_N"),
    ("+", "-"),
    ("P", "N"),
    ("L", "R"),
    ("1", "2"),
)
_EXPLICIT_PAIR_NAMES = (
    ("HPL", "HPR"),
    ("TIP", "RING"),
    ("CC1", "CC2"),
    ("DP", "DM"),
    ("D+", "D-"),
    ("SCL", "SDA"),
    ("TX", "RX"),
)


@dataclass(frozen=True)
class PinRef:
    ref: str
    pad: str

    def to_str(self) -> str:
        return f"{self.ref}.{self.pad}"


@dataclass(frozen=True)
class PinRelation:
    id: str
    kind: str
    priority: int  # 0=critical pin-pair/tank, 1=tight loop/decap/esd/motif, 2=inline/bias, 3=macro bus/power
    parts: Tuple[str, ...]
    src_pins: Tuple[PinRef, ...] = ()
    dst_pins: Tuple[PinRef, ...] = ()
    nets: Tuple[str, ...] = ()
    max_dist_mm: Optional[float] = None
    weight: float = 1.0
    ordered: bool = False
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "priority": self.priority,
            "parts": list(self.parts),
            "src_pins": [p.to_str() for p in self.src_pins],
            "dst_pins": [p.to_str() for p in self.dst_pins],
            "nets": list(self.nets),
            "max_dist_mm": self.max_dist_mm,
            "weight": round(self.weight, 3),
            "ordered": self.ordered,
            "meta": dict(self.meta),
        }


@dataclass(frozen=True)
class MicroCell:
    cell_id: str
    kind: str  # ic_core, pin_loop, esd_guard, decoupling, motif, inline, bias, misc
    priority: int  # 0=macro/critical, 1=tight pin-anchored, 2=inline/bias, 3=outer
    members: Tuple[str, ...]
    anchor_ref: Optional[str] = None
    src_pins: Tuple[PinRef, ...] = ()
    dst_pins: Tuple[PinRef, ...] = ()
    rigid: bool = False
    target_bias: float = 0.0  # 0.0=hug src_pins, 0.25=driver-biased, 0.50=midpoint(src, dst)
    porosity_exempt: bool = False
    max_dist_mm: Optional[float] = None
    relation_ids: Tuple[str, ...] = ()


@dataclass
class PinRelationGraph:
    board_name: str
    relations: Tuple[PinRelation, ...]
    micro_cells: Tuple[MicroCell, ...]
    active_refs: Tuple[str, ...]
    active_edges: Dict[Tuple[str, str], float]
    decoupling_owners: Dict[str, str]
    decoupling_pins: Dict[str, Tuple[str, str]]  # cap_ref -> (owner_ref, owner_pad_num)
    decoupling_reasons: Dict[str, str]
    local_area_reserve_mm2: Dict[str, float]
    pin_roles: Dict[Tuple[str, str], str]
    part_relation_kind: Dict[str, str]

    def relations_by_kind(self, kind: str) -> List[PinRelation]:
        return [r for r in self.relations if r.kind == kind]

    def to_engine_hints(self):
        """Convert schematic-derived pin relations into compact SL02 `RelationHints` for C++20."""
        from slime.engine import RelationHints

        decap_ties = tuple(
            (cap_ref, own_ref, own_pad)
            for cap_ref, (own_ref, own_pad) in sorted(self.decoupling_pins.items())
        )
        pin_roles = tuple(
            (ref, pad_num, role)
            for (ref, pad_num), role in sorted(self.pin_roles.items())
            if role in ("gnd", "power_in", "power_out", "output", "input", "bidirectional")
        )
        esd_parts = tuple(
            sorted({m for c in self.micro_cells if c.kind == "esd_guard" for m in c.members})
        )
        return RelationHints(decap_ties=decap_ties, pin_roles=pin_roles, esd_parts=esd_parts)

    def to_dict(self) -> Dict[str, Any]:
        counts: Dict[str, int] = defaultdict(int)
        for r in self.relations:
            counts[r.kind] += 1
        cell_counts: Dict[str, int] = defaultdict(int)
        for c in self.micro_cells:
            cell_counts[c.kind] += 1
        return {
            "board_name": self.board_name,
            "relation_counts": dict(sorted(counts.items())),
            "micro_cell_counts": dict(sorted(cell_counts.items())),
            "active_count": len(self.active_refs),
            "active_edge_count": len(self.active_edges),
            "decoupling_count": len(self.decoupling_owners),
            "relations": [r.to_dict() for r in self.relations],
            "micro_cells": [
                {
                    "id": c.cell_id,
                    "kind": c.kind,
                    "priority": c.priority,
                    "members": list(c.members),
                    "anchor_ref": c.anchor_ref,
                    "src_pins": [p.to_str() for p in c.src_pins],
                    "dst_pins": [p.to_str() for p in c.dst_pins],
                    "rigid": c.rigid,
                    "porosity_exempt": c.porosity_exempt,
                }
                for c in self.micro_cells
            ],
        }


def _pad_body_edge(part: PartSpec, pad: PadSpec) -> str:
    """Return dominant native courtyard edge ('N','S','E','W') for `pad` on `part`."""
    bx0, by0, bx1, by1 = part.court0.bounds
    d = {
        "N": abs(pad.y0_nm - by0),
        "S": abs(by1 - pad.y0_nm),
        "E": abs(bx1 - pad.x0_nm),
        "W": abs(pad.x0_nm - bx0),
    }
    return min(d, key=lambda k: d[k])


def _is_power_rail_net(
    net: NetSpec,
    spec: BoardSpec,
    graph: Optional[SchematicGraph],
) -> bool:
    """Identify supply rail nets (V33, V18, SYS, VBUS, BAT, +5V, VCC, etc.) using pin types + net semantics."""
    if not net.name or is_ground_net(net.name):
        return False
    base = net.name.rsplit("/", 1)[-1].upper()
    if len(net.pins) >= 8:
        return True
    if graph is not None:
        p_types = {graph.pin_types.get((_sch_ref(r), pn), "") for r, pn in net.pins}
        if "power_out" in p_types or sum(1 for r, pn in net.pins if graph.pin_types.get((_sch_ref(r), pn), "") == "power_in") >= 2:
            return True
    return bool(
        re.match(r"^(?:[+-]?\d+V\d*|[+-]?V(?:CC|DD|BUS|BAT|IN|OUT|SYS|33|18|5|3V3|1V8|REG|USB|CHG)|SYS|BAT|VDD|VCC|AVDD|DVDD|IOVDD)$", base)
    )


def _is_active_device(ref: str, part: PartSpec, graph: Optional[SchematicGraph]) -> bool:
    """Return True for multi-pin ICs, transistors/FETs, mics, switches, or connectors (non-passive)."""
    pref = _ref_prefix(ref)
    if pref in _NON_OWNER_PREFIXES:
        return False
    role = classify_part_role(ref, len(part.pads))
    if role == "mounting":
        return False
    if part.is_two_pin and not part.fixed:
        return False
    if pref in ("R", "C", "L", "FB", "Y", "X", "RT"):
        return False
    if pref == "D":
        # Exclude 2-pin diodes and ESD TVS arrays from active macro cores (they are esd_guard/LEDs)
        sym = graph.symbols.get(_sch_ref(ref)) if graph is not None else None
        val = sym.value if sym is not None else ""
        if _ESD_VALUE_RE.search(val):
            return False
        return part.fixed and len(part.pads) >= 2
    return len(part.pads) >= 3 or part.fixed


def _is_ic_device(ref: str, part: PartSpec) -> bool:
    pref = _ref_prefix(ref)
    if pref in _NON_OWNER_PREFIXES or pref in _NON_IC_PREFIXES:
        return False
    role = classify_part_role(ref, len(part.pads))
    return role == "ic" or (len(part.pads) >= 4 and role not in ("mounting", "passive", "connector"))


def _is_esd_part(ref: str, part: PartSpec, graph: Optional[SchematicGraph], conn_nets: Set[str]) -> bool:
    """Detect TVS/ESD clamp diodes (`D*` with ESD/TVS part value OR clamp attached directly to a connector pin + GND)."""
    if part.fixed or ref.startswith("OPP_"):
        return False
    pref = _ref_prefix(ref)
    if pref not in ("D", "TVS", "ESD", "VR", "Z"):
        return False
    sym = graph.symbols.get(_sch_ref(ref)) if graph is not None else None
    val = sym.value if sym is not None else ""
    has_gnd = any(is_ground_net(pd.net) for pd in part.pads)
    sig_nets = {pd.net for pd in part.pads if pd.net and not is_ground_net(pd.net)}
    if _ESD_VALUE_RE.search(val) and bool(sig_nets):
        return True
    return has_gnd and bool(sig_nets & conn_nets) and len(part.pads) <= 6


def _resolve_decoupling_relations(
    spec: BoardSpec,
    graph: Optional[SchematicGraph],
    power_rails: Set[str],
    pad_lookup: Mapping[Tuple[str, str], PadSpec],
) -> Tuple[Dict[str, str], Dict[str, Tuple[str, str]], Dict[str, str]]:
    """Bind every movable 2-pin rail-to-GND cap to its exact `(owner_ref, owner_pad)` using schematic truth."""
    direct_wire_nbrs: Dict[str, Set[str]] = defaultdict(set)
    if graph is not None:
        for a, b, _sp, _w in graph.wire_edges:
            direct_wire_nbrs[a].add(b)
            direct_wire_nbrs[b].add(a)

    rail_members: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for net in spec.nets:
        if not net.name or is_ground_net(net.name):
            continue
        for r, pn in net.pins:
            if r in spec.parts and (r, pn) in pad_lookup:
                rail_members[net.name].append((r, pn))

    def _is_owner_cand(ref: str) -> bool:
        p = spec.parts[ref]
        pref = _ref_prefix(ref)
        if pref in _NON_OWNER_PREFIXES:
            return False
        role = classify_part_role(ref, len(p.pads))
        if role == "mounting":
            return False
        if pref in ("R", "C", "L", "FB", "D", "LED") and not _is_ic_device(ref, p):
            return False
        return _is_ic_device(ref, p) or len(p.pads) >= 3 or p.fixed

    # Per-(cand, rail) pin counts and schematic pin types
    rail_pads_by_ref: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    rail_is_source_only: Dict[Tuple[str, str], bool] = {}
    rail_has_power_pin: Dict[Tuple[str, str], bool] = {}
    for rail, members in rail_members.items():
        tmp: Dict[str, List[str]] = defaultdict(list)
        for r, pn in members:
            if pn not in tmp[r]:
                tmp[r].append(pn)
        for r, pns in tmp.items():
            rail_pads_by_ref[(r, rail)] = pns
            if graph is not None:
                etypes = {graph.pin_types.get((_sch_ref(r), pn), "") for pn in pns}
                etypes.discard("")
                rail_is_source_only[(r, rail)] = bool(etypes and etypes <= {"power_out"})
                rail_has_power_pin[(r, rail)] = bool(etypes & {"power_in", "power_out"})
            else:
                rail_is_source_only[(r, rail)] = False
                rail_has_power_pin[(r, rail)] = False

    # Collect movable 2-pin decoupling caps (C* bridging GND + a power rail)
    caps: List[Tuple[str, str, str, str]] = []  # (cap_ref, rail, rail_pad, gnd_pad)
    for r, p in sorted(spec.parts.items()):
        if p.fixed or r.startswith("OPP_") or not p.is_two_pin or len(p.pads) != 2:
            continue
        if _ref_prefix(r) != "C":
            continue
        p0, p1 = p.pads[0], p.pads[1]
        g0, g1 = is_ground_net(p0.net), is_ground_net(p1.net)
        if g0 == g1:
            continue
        rpd, gpd = (p1, p0) if g0 else (p0, p1)
        if rpd.net and rpd.net in power_rails:
            caps.append((r, rpd.net, rpd.num, gpd.num))

    fallback = find_decoupling_assignments(spec)
    owners: Dict[str, str] = {}
    reasons: Dict[str, str] = {}
    assigned_load: Dict[Tuple[str, str], int] = defaultdict(int)

    def _cap_order(item: Tuple[str, str, str, str]) -> Tuple[int, float, str]:
        cap_ref, rail, _, _ = item
        cands = list(dict.fromkeys(r for r, _ in rail_members.get(rail, ()) if r != cap_ref and _is_owner_cand(r)))
        if len(cands) <= 1:
            return (0, 0.0, cap_ref)
        if graph is not None and any(_sch_ref(r) in direct_wire_nbrs.get(cap_ref, ()) for r in cands):
            return (1, 0.0, cap_ref)
        if graph is not None:
            md = min((_min_unit_distance(graph, cap_ref, r, y_scale=4.0)[1] for r in cands), default=1e6)
            return (2, md, cap_ref)
        return (3, 0.0, cap_ref)

    for cap_ref, rail, _rpad, _gpad in sorted(caps, key=_cap_order):
        cands = list(dict.fromkeys(r for r, _ in rail_members.get(rail, ()) if r != cap_ref and _is_owner_cand(r)))
        if not cands:
            if cap_ref in fallback:
                owners[cap_ref] = fallback[cap_ref].parent_ref
                reasons[cap_ref] = f"fallback({rail})"
            continue
        if len(cands) == 1:
            owners[cap_ref] = cands[0]
            reasons[cap_ref] = f"unique_rail_owner({rail})"
            assigned_load[(cands[0], rail)] += 1
            continue

        if graph is not None:
            wire_hits = [r for r in cands if _sch_ref(r) in direct_wire_nbrs.get(cap_ref, ())]
            if wire_hits:
                best = min(
                    wire_hits,
                    key=lambda r: (
                        0 if not r.startswith("OPP_") else 1,
                        0 if _is_ic_device(r, spec.parts[r]) else 1,
                        _min_unit_distance(graph, cap_ref, r, y_scale=3.0)[1],
                        r,
                    ),
                )
                owners[cap_ref] = best
                reasons[cap_ref] = f"sch_wire({rail})"
                assigned_load[(best, rail)] += 1
                continue

            cap_sym = graph.symbols.get(cap_ref)
            scored: List[Tuple[float, float, int, str]] = []
            if cap_sym is not None:
                for r in cands:
                    # Strong horizontal row-band affinity (y_scale=4.0) keeps IC + cap rows separated cleanly
                    same_sh, eff_d = _min_unit_distance(graph, cap_ref, r, y_scale=4.0)
                    if not same_sh or not math.isfinite(eff_d):
                        continue
                    _, raw_d = _min_unit_distance(graph, cap_ref, r, y_scale=1.0)
                    opp_pen = 22.0 if r.startswith("OPP_") else 0.0
                    is_ic = _is_ic_device(r, spec.parts[r])
                    has_pw = rail_has_power_pin.get((r, rail), False)
                    role_pen = 0.0 if (is_ic or has_pw) else 25.0
                    cand_sym = graph.symbols.get(_sch_ref(r))
                    ltr_pen = 0.0
                    if cand_sym is not None and abs(cand_sym.y_mm - cap_sym.y_mm) <= 25.0 and cand_sym.x_mm > cap_sym.x_mm + 5.0:
                        ltr_pen = 10.0
                    load = assigned_load[(r, rail)]
                    n_rp = max(1, len(rail_pads_by_ref.get((r, rail), ())))
                    is_src = rail_is_source_only.get((r, rail), False)
                    if is_src and load >= 1 and len(cands) >= 2:
                        sat_pen = 140.0 * load
                    elif load >= max(2, n_rp + 1):
                        sat_pen = 35.0 * (load - max(2, n_rp + 1) + 1)
                    else:
                        sat_pen = 0.0
                    scored.append((eff_d + opp_pen + role_pen + ltr_pen + sat_pen, raw_d, 0 if not r.startswith("OPP_") else 1, r))

            if scored:
                scored.sort()
                _, best_raw, _, best_ref = scored[0]
                if best_raw <= 240.0 or len(scored) == 1:
                    owners[cap_ref] = best_ref
                    reasons[cap_ref] = f"sch_row({rail},{best_raw:.0f}mm)"
                    assigned_load[(best_ref, rail)] += 1
                    continue

        if cap_ref in fallback:
            owners[cap_ref] = fallback[cap_ref].parent_ref
            reasons[cap_ref] = f"fallback({rail})"
            assigned_load[(fallback[cap_ref].parent_ref, rail)] += 1
        else:
            best = max(cands, key=lambda r: (1 if _is_ic_device(r, spec.parts[r]) else 0, len(spec.parts[r].pads), r))
            owners[cap_ref] = best
            reasons[cap_ref] = f"rail_hub({rail})"
            assigned_load[(best, rail)] += 1

    # Spread caps evenly across distinct supply pads of each owner; smallest footprint area first
    # so 0402 local decoupling caps claim distinct innermost balls ahead of bulk capacitors.
    owner_pin_load: Dict[Tuple[str, str], int] = defaultdict(int)
    decoupling_pins: Dict[str, Tuple[str, str]] = {}
    for cap_ref, rail, _rpad, _gpad in sorted(
        caps,
        key=lambda item: (
            round(float(spec.parts[item[0]].court0.area) / (1e12), 4) if item[0] in spec.parts and not spec.parts[item[0]].court0.is_empty else 999.0,
            item[0],
        ),
    ):
        own = owners.get(cap_ref)
        if not own or own not in spec.parts:
            continue
        pns = rail_pads_by_ref.get((own, rail), [])
        if pns:
            # Spread across distinct supply pads of `own` deterministically
            pick = min(pns, key=lambda pn: (owner_pin_load[(own, pn)], pn))
            owner_pin_load[(own, pick)] += 1
            decoupling_pins[cap_ref] = (own, pick)
        else:
            decoupling_pins[cap_ref] = (own, "")

    return owners, decoupling_pins, reasons


def extract_pin_relations(
    spec: BoardSpec,
    graph: Optional[SchematicGraph] = None,
    *,
    explicit_couples: Sequence[Sequence[str]] = (),
) -> PinRelationGraph:
    """Lower a `BoardSpec` (+ optional `SchematicGraph`) into a typed `PinRelationGraph` + micro-cells."""
    pad_lookup: Dict[Tuple[str, str], PadSpec] = {}
    part_nets: Dict[str, List[Tuple[str, str]]] = defaultdict(list)  # ref -> [(pad_num, net_name)]
    for r, p in spec.parts.items():
        for pd in p.pads:
            pad_lookup.setdefault((r, pd.num), pd)
            if pd.net:
                part_nets[r].append((pd.num, pd.net))

    net_by_name: Dict[str, NetSpec] = {n.name: n for n in spec.nets}
    power_rails: Set[str] = {n.name for n in spec.nets if _is_power_rail_net(n, spec, graph)}

    # Pin role table combining schematic pin electrical types + net semantics
    pin_roles: Dict[Tuple[str, str], str] = {}
    for r, p in spec.parts.items():
        for pd in p.pads:
            if is_ground_net(pd.net):
                pin_roles[(r, pd.num)] = "gnd"
            elif graph is not None and (_sch_ref(r), pd.num) in graph.pin_types:
                pin_roles[(r, pd.num)] = graph.pin_types[(_sch_ref(r), pd.num)]
            elif pd.net in power_rails:
                pin_roles[(r, pd.num)] = "power_in"
            elif p.is_two_pin:
                pin_roles[(r, pd.num)] = "passive"
            else:
                pin_roles[(r, pd.num)] = "io"

    # Identify active devices & fixed connectors
    active_set: Set[str] = {r for r, p in spec.parts.items() if _is_active_device(r, p, graph)}
    conn_refs: Set[str] = {
        r
        for r, p in spec.parts.items()
        if p.fixed and classify_part_role(r, len(p.pads)) == "connector"
    }
    conn_nets: Set[str] = {
        pd.net
        for r in conn_refs
        for pd in spec.parts[r].pads
        if pd.net and not is_ground_net(pd.net) and pd.net not in power_rails
    }

    # Resolve decoupling ownership first (covers wide shared rails!)
    decap_owners, decap_pins, decap_reasons = _resolve_decoupling_relations(spec, graph, power_rails, pad_lookup)

    relations: List[PinRelation] = []
    rel_counter = 0

    def _add_rel(
        kind: str,
        priority: int,
        parts: Sequence[str],
        *,
        src_pins: Sequence[PinRef] = (),
        dst_pins: Sequence[PinRef] = (),
        nets: Sequence[str] = (),
        max_dist_mm: Optional[float] = None,
        weight: float = 1.0,
        ordered: bool = False,
        meta: Optional[Dict[str, Any]] = None,
    ) -> str:
        nonlocal rel_counter
        rel_counter += 1
        rid = f"rel_{rel_counter:03d}_{kind}"
        relations.append(
            PinRelation(
                id=rid,
                kind=kind,
                priority=priority,
                parts=tuple(dict.fromkeys(parts)),
                src_pins=tuple(src_pins),
                dst_pins=tuple(dst_pins),
                nets=tuple(dict.fromkeys(nets)),
                max_dist_mm=max_dist_mm,
                weight=weight,
                ordered=ordered,
                meta=meta or {},
            )
        )
        return rid

    claimed_passives: Dict[str, str] = {}  # movable non-active ref -> relation_id
    part_rel_kind: Dict[str, str] = {}
    micro_cells: List[MicroCell] = []
    cell_counter = 0

    def _add_cell(
        kind: str,
        priority: int,
        members: Sequence[str],
        *,
        anchor_ref: Optional[str] = None,
        src_pins: Sequence[PinRef] = (),
        dst_pins: Sequence[PinRef] = (),
        rigid: bool = False,
        target_bias: float = 0.0,
        porosity_exempt: bool = False,
        max_dist_mm: Optional[float] = None,
        relation_ids: Sequence[str] = (),
        name_hint: str = "",
    ) -> None:
        nonlocal cell_counter
        cell_counter += 1
        base = name_hint or f"{kind}_{members[0]}"
        cid = f"mc_{cell_counter:02d}_{base}"
        micro_cells.append(
            MicroCell(
                cell_id=cid,
                kind=kind,
                priority=priority,
                members=tuple(dict.fromkeys(members)),
                anchor_ref=anchor_ref,
                src_pins=tuple(src_pins),
                dst_pins=tuple(dst_pins),
                rigid=rigid,
                target_bias=target_bias,
                porosity_exempt=porosity_exempt,
                max_dist_mm=max_dist_mm,
                relation_ids=tuple(relation_ids),
            )
        )

    # Helper: find active pins on a net
    def _active_pins_on(net_name: str, exclude: AbstractSet[str] = frozenset()) -> List[PinRef]:
        net = net_by_name.get(net_name)
        if net is None:
            return []
        return [
            PinRef(r, pn)
            for r, pn in net.pins
            if r in active_set and r not in exclude and (r, pn) in pad_lookup
        ]

    # Movable non-active parts to classify into typed pin relations
    movable_non_active = sorted(
        r for r, p in spec.parts.items() if not p.fixed and not r.startswith("OPP_") and r not in active_set
    )

    # 1. FLYING CAPS / SAME-IC PIN-PAIR LOOPS (2-pin C/L/FB whose BOTH pads hit the same IC!)
    for r in movable_non_active:
        p = spec.parts[r]
        if not p.is_two_pin or len(p.pads) != 2:
            continue
        if _ref_prefix(r) not in ("C", "L", "FB"):
            continue
        n0, n1 = p.pads[0].net, p.pads[1].net
        if not n0 or not n1 or is_ground_net(n0) or is_ground_net(n1) or n0 == n1:
            continue
        if n0 in power_rails or n1 in power_rails:
            continue
        a0 = _active_pins_on(n0, {r})
        a1 = _active_pins_on(n1, {r})
        common_ics = {pr.ref for pr in a0} & {pr.ref for pr in a1}
        if common_ics:
            ic_ref = sorted(common_ics)[0]
            p_a = [pr for pr in a0 if pr.ref == ic_ref]
            p_b = [pr for pr in a1 if pr.ref == ic_ref]
            rid = _add_rel(
                "flying_cap",
                0,
                (ic_ref, r),
                src_pins=(p_a[0], p_b[0]),
                dst_pins=(PinRef(r, p.pads[0].num), PinRef(r, p.pads[1].num)),
                nets=(n0, n1),
                max_dist_mm=1.8,
                weight=18.0,
                meta={"ic": ic_ref},
            )
            claimed_passives[r] = rid
            part_rel_kind[r] = "flying_cap"
            _add_cell(
                "pin_loop",
                0,
                (r,),
                anchor_ref=ic_ref,
                src_pins=(p_a[0], p_b[0]),
                target_bias=0.0,
                porosity_exempt=True,
                max_dist_mm=1.8,
                relation_ids=(rid,),
                name_hint=f"fly_{r}_{ic_ref}",
            )

    # 2. OSCILLATOR TANKS (Y* / X* crystal + load caps)
    for r in movable_non_active:
        if r in claimed_passives:
            continue
        if _ref_prefix(r) not in ("Y", "X"):
            continue
        p = spec.parts[r]
        sig_nets = [pd.net for pd in p.pads if pd.net and not is_ground_net(pd.net) and pd.net not in power_rails]
        ic_pins: List[PinRef] = []
        load_caps: List[str] = []
        for nn in sig_nets:
            ic_pins.extend(_active_pins_on(nn, {r}))
            net = net_by_name.get(nn)
            if net is not None:
                for pr, _ in net.pins:
                    if pr != r and pr in movable_non_active and pr not in claimed_passives and _ref_prefix(pr) == "C":
                        if any(is_ground_net(pd.net) for pd in spec.parts[pr].pads):
                            load_caps.append(pr)
        if ic_pins:
            ic_ref = ic_pins[0].ref
            mems = tuple(dict.fromkeys([r, *sorted(load_caps)]))
            rid = _add_rel(
                "osc_tank",
                0,
                (ic_ref, *mems),
                src_pins=tuple(ic_pins[:2]),
                nets=tuple(sig_nets),
                max_dist_mm=2.5,
                weight=16.0,
                meta={"ic": ic_ref},
            )
            for m in mems:
                claimed_passives[m] = rid
                part_rel_kind[m] = "osc_tank"
            _add_cell(
                "pin_loop",
                0,
                mems,
                anchor_ref=ic_ref,
                src_pins=tuple(ic_pins[:2]),
                rigid=len(mems) <= 3,
                target_bias=0.0,
                porosity_exempt=True,
                max_dist_mm=2.5,
                relation_ids=(rid,),
                name_hint=f"osc_{r}",
            )

    # 3. ESD / PORT PROTECTION CLAMPS (strictly ordered connector -> ESD -> downstream IC)
    for r in movable_non_active:
        if r in claimed_passives:
            continue
        p = spec.parts[r]
        if not _is_esd_part(r, p, graph, conn_nets):
            continue
        c_pins: List[PinRef] = []
        d_pins: List[PinRef] = []
        e_nets: List[str] = []
        for pd in p.pads:
            if not pd.net or is_ground_net(pd.net) or pd.net in power_rails:
                continue
            e_nets.append(pd.net)
            for pr in _active_pins_on(pd.net, {r}):
                if pr.ref in conn_refs:
                    c_pins.append(pr)
                else:
                    d_pins.append(pr)
        if c_pins:
            conn_ref = c_pins[0].ref
            rid = _add_rel(
                "esd_guard",
                1,
                (conn_ref, r, *(p_.ref for p_ in d_pins)),
                src_pins=tuple(c_pins),
                dst_pins=tuple(d_pins),
                nets=tuple(e_nets),
                max_dist_mm=3.5,
                weight=12.0,
                ordered=True,
                meta={"connector": conn_ref},
            )
            claimed_passives[r] = rid
            part_rel_kind[r] = "esd_guard"
            _add_cell(
                "esd_guard",
                1,
                (r,),
                anchor_ref=conn_ref,
                src_pins=tuple(c_pins),
                dst_pins=tuple(d_pins),
                target_bias=0.15 if d_pins else 0.0,
                porosity_exempt=True,
                max_dist_mm=3.5,
                relation_ids=(rid,),
                name_hint=f"esd_{r}_{conn_ref}",
            )

    # 4. RC SNUBBERS / ZOBEL NETWORKS (signal -> C -> private_mid -> R -> GND)
    for r in movable_non_active:
        if r in claimed_passives or _ref_prefix(r) != "C":
            continue
        cp = spec.parts[r]
        if not cp.is_two_pin or len(cp.pads) != 2:
            continue
        n0, n1 = cp.pads[0].net, cp.pads[1].net
        if not n0 or not n1 or is_ground_net(n0) or is_ground_net(n1):
            continue
        for sig_net, mid_net in ((n0, n1), (n1, n0)):
            m_net = net_by_name.get(mid_net)
            if m_net is None or len(m_net.pins) != 2:
                continue
            other_ref = next((pr for pr, _ in m_net.pins if pr != r), None)
            if not other_ref or other_ref in claimed_passives or other_ref not in movable_non_active:
                continue
            if _ref_prefix(other_ref) != "R" or not spec.parts[other_ref].is_two_pin:
                continue
            rp = spec.parts[other_ref]
            r_other_net = next((pd.net for pd in rp.pads if pd.net != mid_net), "")
            if not is_ground_net(r_other_net):
                continue
            sig_actives = _active_pins_on(sig_net, {r, other_ref})
            if not sig_actives:
                continue
            # Prefer IC output pin as primary anchor
            sig_actives.sort(key=lambda pr: (0 if pin_roles.get((pr.ref, pr.pad)) == "output" else 1, pr.ref))
            anc = sig_actives[0]
            rid = _add_rel(
                "rc_snubber",
                1,
                (anc.ref, r, other_ref),
                src_pins=tuple(sig_actives[:2]),
                nets=(sig_net, mid_net),
                max_dist_mm=3.5,
                weight=10.0,
                ordered=True,
                meta={"cap": r, "res": other_ref},
            )
            claimed_passives[r] = rid
            claimed_passives[other_ref] = rid
            part_rel_kind[r] = "rc_snubber"
            part_rel_kind[other_ref] = "rc_snubber"
            _add_cell(
                "motif",
                1,
                (r, other_ref),
                anchor_ref=anc.ref,
                src_pins=tuple(sig_actives[:2]),
                rigid=True,
                target_bias=0.15 if len(sig_actives) > 1 else 0.0,
                porosity_exempt=False,
                max_dist_mm=3.5,
                relation_ids=(rid,),
                name_hint=f"snub_{r}_{other_ref}",
            )
            break

    # 5. RESISTOR DIVIDERS / THRESHOLD LADDERS (rail -> R1 -> tap1(IC) -> R2 -> tap2(IC) -> ... -> GND)
    res_pool = [
        r for r in movable_non_active
        if r not in claimed_passives and _ref_prefix(r) == "R" and spec.parts[r].is_two_pin and len(spec.parts[r].pads) == 2
    ]
    res_set = set(res_pool)
    tap_adj: Dict[str, Set[str]] = defaultdict(set)
    tap_nets_of: Dict[str, List[str]] = defaultdict(list)
    for r in res_pool:
        for pd in spec.parts[r].pads:
            if not pd.net or is_ground_net(pd.net) or pd.net in power_rails:
                continue
            net = net_by_name.get(pd.net)
            if net is None or len(net.pins) > 4:
                continue
            peer_res = [pr for pr, _ in net.pins if pr != r and pr in res_set]
            act_pins = _active_pins_on(pd.net, {r})
            if peer_res and act_pins:
                for pr in peer_res:
                    tap_adj[r].add(pr)
                    tap_adj[pr].add(r)
                tap_nets_of[r].append(pd.net)

    visited_r: Set[str] = set()
    for r in res_pool:
        if r in visited_r or r not in tap_adj:
            continue
        comp: List[str] = []
        stack = [r]
        while stack:
            u = stack.pop()
            if u in visited_r:
                continue
            visited_r.add(u)
            comp.append(u)
            for v in tap_adj[u]:
                if v not in visited_r:
                    stack.append(v)
        if len(comp) < 2:
            continue
        comp.sort()
        ic_pins_l: List[PinRef] = []
        l_nets: List[str] = []
        for cr in comp:
            for tn in tap_nets_of[cr]:
                l_nets.append(tn)
                ic_pins_l.extend(_active_pins_on(tn, set(comp)))
        if not ic_pins_l:
            continue
        anc_ref = ic_pins_l[0].ref
        rid = _add_rel(
            "resistor_ladder",
            1,
            (anc_ref, *comp),
            src_pins=tuple(dict.fromkeys(ic_pins_l)),
            nets=tuple(dict.fromkeys(l_nets)),
            max_dist_mm=4.0,
            weight=11.0,
            meta={"ic": anc_ref},
        )
        for cr in comp:
            claimed_passives[cr] = rid
            part_rel_kind[cr] = "resistor_ladder"
        _add_cell(
            "motif",
            1,
            comp,
            anchor_ref=anc_ref,
            src_pins=tuple(dict.fromkeys(ic_pins_l)),
            rigid=len(comp) <= 4,
            target_bias=0.0,
            porosity_exempt=False,
            max_dist_mm=4.0,
            relation_ids=(rid,),
            name_hint=f"lad_{anc_ref}",
        )

    # 6. TIER-0 LOCAL RESERVOIR / HOT-LOOP CAPS & INDUCTORS (unique IC pin <-> GND on non-rail local net)
    for r in movable_non_active:
        if r in claimed_passives:
            continue
        p = spec.parts[r]
        if not p.is_two_pin or len(p.pads) != 2:
            continue
        pref = _ref_prefix(r)
        if pref not in ("C", "L", "FB"):
            continue
        p0, p1 = p.pads[0], p.pads[1]
        g0, g1 = is_ground_net(p0.net), is_ground_net(p1.net)
        if g0 == g1:
            continue
        sig_pd = p1 if g0 else p0
        if not sig_pd.net or sig_pd.net in power_rails:
            continue
        net = net_by_name.get(sig_pd.net)
        if net is None or len(net.pins) > 4:
            continue
        acts = _active_pins_on(sig_pd.net, {r})
        if len({a.ref for a in acts}) == 1:
            anc = acts[0]
            prio = 0 if (net.tier == 1 or pref in ("C", "L")) else 1
            rid = _add_rel(
                "hot_loop",
                prio,
                (anc.ref, r),
                src_pins=(anc,),
                dst_pins=(PinRef(r, sig_pd.num),),
                nets=(sig_pd.net,),
                max_dist_mm=2.2,
                weight=max(12.0, net.weight),
                meta={"ic": anc.ref},
            )
            claimed_passives[r] = rid
            part_rel_kind[r] = "hot_loop"
            _add_cell(
                "pin_loop",
                prio,
                (r,),
                anchor_ref=anc.ref,
                src_pins=(anc,),
                target_bias=0.0,
                porosity_exempt=True,
                max_dist_mm=2.2,
                relation_ids=(rid,),
                name_hint=f"loop_{r}_{anc.ref}",
            )

    # 7. WIDE-RAIL DECOUPLING CAPACITORS (`decouples` -> exact schematic `(owner_ref, owner_pad)`)
    for cap_ref, owner_ref in sorted(decap_owners.items()):
        if cap_ref in claimed_passives or cap_ref not in spec.parts or owner_ref not in spec.parts:
            continue
        p = spec.parts[cap_ref]
        rpad = next((pd for pd in p.pads if pd.net and not is_ground_net(pd.net)), None)
        if rpad is None:
            continue
        own_ref, own_pad = decap_pins.get(cap_ref, (owner_ref, ""))
        src = (PinRef(own_ref, own_pad),) if own_pad else ()
        rid = _add_rel(
            "decouples",
            1,
            (own_ref, cap_ref),
            src_pins=src,
            dst_pins=(PinRef(cap_ref, rpad.num),),
            nets=(rpad.net,),
            max_dist_mm=2.5,
            weight=12.0,
            meta={"owner": own_ref, "owner_pad": own_pad, "reason": decap_reasons.get(cap_ref, "")},
        )
        claimed_passives[cap_ref] = rid
        part_rel_kind[cap_ref] = "decouples"
        _add_cell(
            "decoupling",
            1,
            (cap_ref,),
            anchor_ref=own_ref,
            src_pins=src,
            target_bias=0.0,
            porosity_exempt=True,
            max_dist_mm=2.5,
            relation_ids=(rid,),
            name_hint=f"decap_{cap_ref}_{own_ref}",
        )

    # 8. DEDICATED IC PIN SHUNTS (`ISET`, `VSET`, `TS` — 2-pin R/C from single IC pin to GND/rail)
    for r in movable_non_active:
        if r in claimed_passives:
            continue
        p = spec.parts[r]
        if not p.is_two_pin or len(p.pads) != 2:
            continue
        p0, p1 = p.pads[0], p.pads[1]
        is_ref0 = is_ground_net(p0.net) or p0.net in power_rails
        is_ref1 = is_ground_net(p1.net) or p1.net in power_rails
        if is_ref0 == is_ref1:
            continue
        sig_pd = p1 if is_ref0 else p0
        net = net_by_name.get(sig_pd.net)
        if net is None or len(net.pins) > 3:
            continue
        acts = _active_pins_on(sig_pd.net, {r})
        if len({a.ref for a in acts}) == 1:
            anc = acts[0]
            rid = _add_rel(
                "pin_shunt",
                1,
                (anc.ref, r),
                src_pins=(anc,),
                dst_pins=(PinRef(r, sig_pd.num),),
                nets=(sig_pd.net,),
                max_dist_mm=3.2,
                weight=max(8.0, net.weight * 0.6),
                meta={"ic": anc.ref},
            )
            claimed_passives[r] = rid
            part_rel_kind[r] = "pin_shunt"
            _add_cell(
                "bias",
                1,
                (r,),
                anchor_ref=anc.ref,
                src_pins=(anc,),
                target_bias=0.0,
                porosity_exempt=False,
                max_dist_mm=3.2,
                relation_ids=(rid,),
                name_hint=f"shunt_{r}_{anc.ref}",
            )

    # 9. SERIES INLINE ELEMENTS (2-pin passive bridging two distinct signal nets, with driver->load direction!)
    inline_bridges: List[Tuple[str, str, str, float]] = []  # (active_a, active_b, passive_ref, weight)
    for r in movable_non_active:
        if r in claimed_passives:
            continue
        p = spec.parts[r]
        if not p.is_two_pin or len(p.pads) != 2:
            continue
        n0, n1 = p.pads[0].net, p.pads[1].net
        if not n0 or not n1 or is_ground_net(n0) or is_ground_net(n1) or n0 == n1:
            continue
        # Allow one side to be a power rail ONLY for LED ballasts (e.g. V33 --[R38]--> D7.1)
        a0 = _active_pins_on(n0, {r})
        a1 = _active_pins_on(n1, {r})
        if (n0 in power_rails) and (n1 in power_rails):
            continue
        # Rail-to-device ballast ONLY when the signal net is a private 2-pin link (e.g. V33 --[R38]--> D7.1);
        # multi-pin signal pull-ups (SCL/SDA/EN/BOOT/NTC/PTT_N) belong to `pull_bias` in step 10!
        if n0 in power_rails and a1 and len(net_by_name[n1].pins) == 2:
            anc = a1[0]
            rid = _add_rel(
                "series_inline",
                2,
                (anc.ref, r),
                src_pins=(anc,),
                nets=(n0, n1),
                max_dist_mm=4.0,
                weight=6.0,
                ordered=True,
                meta={"ballast": True},
            )
            claimed_passives[r] = rid
            part_rel_kind[r] = "series_inline"
            _add_cell(
                "inline",
                2,
                (r,),
                anchor_ref=anc.ref,
                src_pins=(anc,),
                target_bias=0.0,
                porosity_exempt=False,
                relation_ids=(rid,),
                name_hint=f"bal_{r}_{anc.ref}",
            )
            continue
        if n1 in power_rails and a0 and len(net_by_name[n0].pins) == 2:
            anc = a0[0]
            rid = _add_rel(
                "series_inline",
                2,
                (anc.ref, r),
                src_pins=(anc,),
                nets=(n0, n1),
                max_dist_mm=4.0,
                weight=6.0,
                ordered=True,
                meta={"ballast": True},
            )
            claimed_passives[r] = rid
            part_rel_kind[r] = "series_inline"
            _add_cell(
                "inline",
                2,
                (r,),
                anchor_ref=anc.ref,
                src_pins=(anc,),
                target_bias=0.0,
                porosity_exempt=False,
                relation_ids=(rid,),
                name_hint=f"bal_{r}_{anc.ref}",
            )
            continue
        if n0 in power_rails or n1 in power_rails:
            continue

        if a0 and a1:
            # Detect driver side from schematic pin electrical types (`output` drives `input`/`passive`)
            has_out0 = any(pin_roles.get((pr.ref, pr.pad)) == "output" for pr in a0)
            has_out1 = any(pin_roles.get((pr.ref, pr.pad)) == "output" for pr in a1)
            if has_out1 and not has_out0:
                src_p, dst_p = tuple(a1), tuple(a0)
                bias = 0.25 if _ref_prefix(r) == "R" else 0.45
            elif has_out0 and not has_out1:
                src_p, dst_p = tuple(a0), tuple(a1)
                bias = 0.25 if _ref_prefix(r) == "R" else 0.45
            else:
                src_p, dst_p = tuple(a0), tuple(a1)
                bias = 0.50
            w0 = net_by_name[n0].weight if n0 in net_by_name else 4.0
            w1 = net_by_name[n1].weight if n1 in net_by_name else 4.0
            w_eff = 0.5 * (w0 + w1)
            rid = _add_rel(
                "series_inline",
                2,
                (*(pr.ref for pr in src_p), r, *(pr.ref for pr in dst_p)),
                src_pins=src_p,
                dst_pins=dst_p,
                nets=(n0, n1),
                weight=w_eff,
                ordered=True,
                meta={"driver_bias": bias},
            )
            claimed_passives[r] = rid
            part_rel_kind[r] = "series_inline"
            _add_cell(
                "inline",
                2,
                (r,),
                anchor_ref=src_p[0].ref,
                src_pins=src_p,
                dst_pins=dst_p,
                target_bias=bias,
                porosity_exempt=False,
                relation_ids=(rid,),
                name_hint=f"ser_{r}",
            )
            for sp in src_p:
                for dp in dst_p:
                    if sp.ref != dp.ref:
                        inline_bridges.append((sp.ref, dp.ref, r, w_eff))

    # 10. PULL-UP / PULL-DOWN / SIGNAL BIAS (remaining 2-pin passives on signal <-> rail/GND)
    for r in movable_non_active:
        if r in claimed_passives:
            continue
        p = spec.parts[r]
        sig_nets = [pd.net for pd in p.pads if pd.net and not is_ground_net(pd.net) and pd.net not in power_rails]
        acts: List[PinRef] = []
        for nn in sig_nets:
            acts.extend(_active_pins_on(nn, {r}))
        if acts:
            # Prefer IC or connector pin as primary anchor (connectors for CC1/CC2/TIP/RING pull-downs!)
            acts.sort(
                key=lambda pr: (
                    0 if pr.ref in conn_refs else (1 if _is_ic_device(pr.ref, spec.parts[pr.ref]) else 2),
                    0 if not spec.parts[pr.ref].fixed else 1,
                    pr.ref,
                )
            )
            anc = acts[0]
            w_eff = max((net_by_name[nn].weight for nn in sig_nets if nn in net_by_name), default=4.0)
            rid = _add_rel(
                "pull_bias",
                2,
                (anc.ref, r),
                src_pins=tuple(acts[:2]),
                nets=tuple(sig_nets),
                weight=w_eff * 0.5,
                meta={"anchor": anc.ref},
            )
            claimed_passives[r] = rid
            part_rel_kind[r] = "pull_bias"
            _add_cell(
                "bias",
                2,
                (r,),
                anchor_ref=anc.ref,
                src_pins=tuple(acts[:2]),
                target_bias=0.25 if len(acts) > 1 else 0.0,
                porosity_exempt=False,
                relation_ids=(rid,),
                name_hint=f"bias_{r}_{anc.ref}",
            )
        else:
            # Truly orphan movable passive / testpoint (e.g. TP7 on UPDI already covered above if UPDI hits U9)
            rid = _add_rel("misc", 3, (r,), weight=1.0)
            claimed_passives[r] = rid
            part_rel_kind[r] = "misc"
            _add_cell("misc", 3, (r,), relation_ids=(rid,), name_hint=f"misc_{r}")

    # 11. MACRO DIFF PAIRS & BUS BUNDLES BETWEEN ACTIVE DEVICES
    pair_nets: Dict[Tuple[str, str], List[Tuple[str, PinRef, PinRef, float]]] = defaultdict(list)
    for net in spec.nets:
        if is_ground_net(net.name) or net.name in power_rails or len(net.pins) < 2 or len(net.pins) > 16:
            continue
        acts = _active_pins_on(net.name)
        uniq_by_ref: Dict[str, PinRef] = {}
        for pr in acts:
            uniq_by_ref.setdefault(pr.ref, pr)
        aref_list = sorted(uniq_by_ref.keys())
        if len(aref_list) < 2:
            continue
        ew = net.weight / max(1.0, len(aref_list) - 1)
        for i in range(len(aref_list)):
            for j in range(i + 1, len(aref_list)):
                a, b = aref_list[i], aref_list[j]
                pair_nets[(a, b)].append((net.name, uniq_by_ref[a], uniq_by_ref[b], ew))

    active_edges: Dict[Tuple[str, str], float] = defaultdict(float)
    for (a, b), items in sorted(pair_nets.items()):
        w_sum = sum(x[3] for x in items)
        active_edges[(a, b)] += w_sum
        net_names = {x[0].rsplit("/", 1)[-1].upper(): x for x in items}

        # Detect explicit differential / stereo pairs
        used_diff: Set[str] = set()
        for n_a, n_b in _EXPLICIT_PAIR_NAMES:
            if n_a in net_names and n_b in net_names:
                ia, ib = net_names[n_a], net_names[n_b]
                _add_rel(
                    "diff_pair",
                    1,
                    (a, b),
                    src_pins=(ia[1], ib[1]),
                    dst_pins=(ia[2], ib[2]),
                    nets=(ia[0], ib[0]),
                    weight=ia[3] + ib[3],
                )
                used_diff.update((n_a, n_b))
        for k, ia in list(net_names.items()):
            if k in used_diff:
                continue
            for sp, sn in _DIFF_SUFFIX_PAIRS[:2]:
                if k.endswith(sp):
                    mate = k[: -len(sp)] + sn
                    if mate in net_names and mate not in used_diff:
                        ib = net_names[mate]
                        _add_rel(
                            "diff_pair",
                            1,
                            (a, b),
                            src_pins=(ia[1], ib[1]),
                            dst_pins=(ia[2], ib[2]),
                            nets=(ia[0], ib[0]),
                            weight=ia[3] + ib[3],
                        )
                        used_diff.update((k, mate))

        if len(items) >= 2:
            a_pins = tuple(x[1] for x in items)
            b_pins = tuple(x[2] for x in items)
            a_edges = defaultdict(int)
            b_edges = defaultdict(int)
            for pr in a_pins:
                a_edges[_pad_body_edge(spec.parts[a], pad_lookup[(a, pr.pad)])] += 1
            for pr in b_pins:
                b_edges[_pad_body_edge(spec.parts[b], pad_lookup[(b, pr.pad)])] += 1
            _add_rel(
                "bus_bundle",
                3,
                (a, b),
                src_pins=a_pins,
                dst_pins=b_pins,
                nets=tuple(x[0] for x in items),
                weight=w_sum,
                meta={
                    "edge_a": max(a_edges, key=lambda k: a_edges[k]),
                    "edge_b": max(b_edges, key=lambda k: b_edges[k]),
                    "width": len(items),
                },
            )

    # Fold collapsed 1-hop series_inline bridges into active_edges!
    for a, b, _pref, w in inline_bridges:
        key = (a, b) if a < b else (b, a)
        active_edges[key] += w * 0.75

    # 12. DIRECTED POWER STAGES (`power_out` -> `power_in` across supply rails)
    for rail in sorted(power_rails):
        net = net_by_name.get(rail)
        if net is None or len(net.pins) < 2:
            continue
        sources: List[PinRef] = []
        loads: List[PinRef] = []
        for r, pn in net.pins:
            if r not in active_set or (r, pn) not in pad_lookup:
                continue
            pr = PinRef(r, pn)
            role = pin_roles.get((r, pn), "")
            if role == "power_out" or r in conn_refs:
                sources.append(pr)
            else:
                loads.append(pr)
        if sources and loads:
            src_refs = list(dict.fromkeys(p.ref for p in sources))
            load_refs = list(dict.fromkeys(p.ref for p in loads if p.ref not in src_refs))
            if load_refs:
                _add_rel(
                    "power_stage",
                    3,
                    (*src_refs, *load_refs),
                    src_pins=tuple(sources),
                    dst_pins=tuple(loads),
                    nets=(rail,),
                    weight=max(2.0, net.weight * 0.4),
                    ordered=True,
                    meta={"rail": rail, "fanout": len(load_refs)},
                )
                # Moderate power-flow spring between regulator/source and its small-fanout loads
                pw = max(1.5, 8.0 / max(1.0, len(load_refs)))
                for sr in src_refs:
                    for lr in load_refs:
                        key = (sr, lr) if sr < lr else (lr, sr)
                        active_edges[key] += pw

    # 13. Emit `ic_core` micro-cells for movable active devices (merging rigid hot-loop couples if any)
    rigid_couples = _auto_rigid_couples(spec, explicit_couples=explicit_couples)
    rigid_by_ref: Dict[str, Tuple[str, ...]] = {}
    for g in rigid_couples:
        for r in g:
            rigid_by_ref[r] = g

    movable_actives = sorted(r for r in active_set if not spec.parts[r].fixed and not r.startswith("OPP_"))
    emitted_ic_members: Set[str] = set()
    for r in movable_actives:
        if r in emitted_ic_members:
            continue
        grp = tuple(x for x in rigid_by_ref.get(r, (r,)) if not spec.parts[x].fixed and x not in emitted_ic_members)
        if not grp:
            continue
        emitted_ic_members.update(grp)
        for x in grp:
            part_rel_kind.setdefault(x, "ic_core")
        _add_cell(
            "ic_core",
            0,
            grp,
            anchor_ref=r,
            rigid=len(grp) > 1,
            porosity_exempt=True,
            name_hint=f"ic_{r}",
        )

    # Remove any passive already absorbed into a rigid `ic_core` from standalone micro_cells
    if emitted_ic_members:
        cleaned_cells: List[MicroCell] = []
        for c in micro_cells:
            if c.kind == "ic_core":
                cleaned_cells.append(c)
                continue
            rem = tuple(m for m in c.members if m not in emitted_ic_members)
            if rem:
                cleaned_cells.append(
                    MicroCell(
                        cell_id=c.cell_id,
                        kind=c.kind,
                        priority=c.priority,
                        members=rem,
                        anchor_ref=c.anchor_ref,
                        src_pins=c.src_pins,
                        dst_pins=c.dst_pins,
                        rigid=c.rigid and len(rem) > 1,
                        target_bias=c.target_bias,
                        porosity_exempt=c.porosity_exempt,
                        max_dist_mm=c.max_dist_mm,
                        relation_ids=c.relation_ids,
                    )
                )
        micro_cells = cleaned_cells

    # Compute per-IC local area reserve (area of Tier-0/1 parts anchored to this IC)
    # Replaces Voronoi territory inflation with exact pin-relation local area reservation!
    local_reserve: Dict[str, float] = defaultdict(float)
    for c in micro_cells:
        if c.kind != "ic_core" and c.anchor_ref and c.priority <= 1:
            local_reserve[c.anchor_ref] += sum(spec.parts[m].court0.area / 1e12 for m in c.members)

    return PinRelationGraph(
        board_name=spec.name,
        relations=tuple(relations),
        micro_cells=tuple(micro_cells),
        active_refs=tuple(sorted(active_set)),
        active_edges=dict(active_edges),
        decoupling_owners=decap_owners,
        decoupling_pins=decap_pins,
        decoupling_reasons=decap_reasons,
        local_area_reserve_mm2=dict(local_reserve),
        pin_roles=pin_roles,
        part_relation_kind=part_rel_kind,
    )
