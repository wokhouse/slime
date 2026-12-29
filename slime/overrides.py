"""Editable placement policy and JSON diagnostics for Slime."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import shapely as sh

from .config import NM, branch_refs, validate_kicad_nm
from .engine import SlimeConfig, SlimeResult
from .io_utils import atomic_write_json
from .model import (
    BoardSpec,
    MovingRuleSpec,
    ObstacleSpec,
    PartSpec,
    Pose,
    _gap_violated,
    architectural_metrics,
    norm_angle,
    part_court_at,
    part_fab_at,
    part_pads_at,
    transformed_poly,
)
from .spatial import detect_circle_center_nm

_DEFAULT_CARDINAL_SET = frozenset({0.0, 90.0, 180.0, 270.0})
_OCTILINEAR_ANGLES = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)
_RADIAL_15_ANGLES = tuple(float(a) for a in range(0, 360, 15))

# Backward-compatible alias for older callers/plugins
_branch_refs = branch_refs


@dataclass
class BoardOverrides:
    fix_parts: list[str] = field(default_factory=list)
    unfix_parts: list[str] = field(default_factory=list)
    pin_poses: dict[str, list[float]] = field(default_factory=dict)
    nudge_mm: dict[str, list[float]] = field(default_factory=dict)
    allowed_angles: dict[str, list[float]] = field(default_factory=dict)
    explicit_nuclei: list[str] = field(default_factory=list)
    rigid_couples: list[list[str]] = field(default_factory=list)
    net_weights: dict[str, float] = field(default_factory=dict)
    net_tiers: dict[str, int] = field(default_factory=dict)
    extra_keepouts: list[dict[str, Any]] = field(default_factory=list)
    dirty_parts: list[str] = field(default_factory=list)
    solver: dict[str, Any] = field(default_factory=dict)
    hooks: list[str] = field(default_factory=list)
    disable_default_hooks: bool = False
    _comment: str | None = field(default=None, kw_only=True, repr=False, compare=False)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> BoardOverrides:
        if not isinstance(d, Mapping):
            raise TypeError("overrides must be a JSON object")
        data = deepcopy(dict(d))
        unknown = data.keys() - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown override fields: {sorted(unknown)}")
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self._comment is None:
            data.pop("_comment")
        return data

    @classmethod
    def load(cls, path: str | Path) -> BoardOverrides:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path: str | Path) -> Path:
        return atomic_write_json(path, self.to_dict(), indent=2)


def _native(p: PartSpec) -> Pose:
    return Pose(p.x0_nm, p.y0_nm, p.ang0_deg)


def _pin(p: PartSpec, q: Pose) -> PartSpec:
    # Model geometry is absolute: changing just the origin leaves copper behind.
    pads = [replace(d, x0_nm=x, y0_nm=y, poly0=g) for d, x, y, g in part_pads_at(p, q)]
    return replace(
        p,
        fixed=True,
        can_rotate=False,
        x0_nm=q.x_nm,
        y0_nm=q.y_nm,
        ang0_deg=q.ang_deg,
        court0=part_court_at(p, q),
        fab0=part_fab_at(p, q),
        pads=pads,
    )


def _finite(values):
    return all(type(v) in (int, float) and math.isfinite(v) for v in values)


def _keepout(d, face):
    if not isinstance(d, Mapping):
        raise ValueError(f"invalid keepout (expected object): {d!r}")
    xy = [d.get(key) for key in ("x0_mm", "y0_mm", "x1_mm", "y1_mm")]
    gap = d.get("gap_mm", 0.0)
    if not isinstance(d.get("id"), str) or not d.get("id") or not _finite([*xy, gap]) or gap < 0:
        raise ValueError(f"invalid keepout: {d}")
    x0, y0, x1, y1 = (validate_kicad_nm(v * NM, f"keepout {d['id']}") for v in xy)
    if x0 >= x1 or y0 >= y1:
        raise ValueError(f"empty or reversed keepout: {d['id']}")
    kind = d.get("kind", "rule")
    if not isinstance(kind, str) or not kind:
        raise ValueError(f"invalid keepout kind: {d}")
    return ObstacleSpec(d["id"], face, sh.box(x0, y0, x1, y1), round(gap * NM), kind)


def _solver_options(config, opts):
    knobs = deepcopy(opts.solver)
    unknown = knobs.keys() - {f.name for f in fields(config)}
    if unknown:
        raise ValueError(f"unknown solver settings: {sorted(unknown)}")
    if "warm_poses" in knobs:
        raise ValueError("pass warm_poses separately, not as a solver setting")
    if opts.explicit_nuclei:
        if "explicit_nuclei" in knobs:
            raise ValueError("specify explicit_nuclei either at top level or in solver, not both")
        knobs["explicit_nuclei"] = tuple(opts.explicit_nuclei)
    if opts.rigid_couples:
        if "explicit_couples" in knobs:
            raise ValueError("specify rigid_couples at top level or explicit_couples in solver, not both")
        knobs["explicit_couples"] = tuple(map(tuple, opts.rigid_couples))
    if opts.dirty_parts:
        if "dirty_parts" in knobs:
            raise ValueError("specify dirty_parts either at top level or in solver, not both")
        knobs["dirty_parts"] = tuple(opts.dirty_parts)
    if "seeds" in knobs:
        raw_seeds = knobs["seeds"]
        if isinstance(raw_seeds, (str, bytes)) or not hasattr(raw_seeds, "__iter__"):
            raise ValueError("seeds must be a non-empty sequence of uint32 integers")
        seeds = tuple(raw_seeds)
        if not seeds or any(type(s) is not int or not 0 <= s <= 0xFFFFFFFF for s in seeds):
            raise ValueError("seeds must be nonempty uint32 integers")
        knobs["seeds"] = seeds
    return replace(config, **knobs)


def _validate_targets(spec, cfg, opts):
    modified = {*opts.unfix_parts, *opts.pin_poses, *opts.nudge_mm}
    if any(r.startswith("OPP_") for r in modified):
        raise ValueError("virtual OPP_ anchors cannot move")
    refs = {*modified, *opts.fix_parts, *opts.allowed_angles, *cfg.explicit_nuclei, *cfg.dirty_parts}
    for group in cfg.explicit_couples:
        refs.update(group)
    unknown = refs - spec.parts.keys()
    if unknown:
        raise ValueError(f"unknown parts: {sorted(unknown)}")
    unknown = (opts.net_weights.keys() | opts.net_tiers.keys()) - {n.name for n in spec.nets}
    if unknown:
        raise ValueError(f"unknown nets: {sorted(unknown)}")
    if any(type(t) is not int or t not in (1, 2, 3) for t in opts.net_tiers.values()):
        raise ValueError("net tiers must be 1, 2 or 3")
    if not _finite(opts.net_weights.values()) or any(w < 0 for w in opts.net_weights.values()):
        raise ValueError("net weights must be finite and nonnegative")
    if set(opts.fix_parts) & set(opts.unfix_parts):
        raise ValueError("a part cannot be both fixed and unfixed")
    if opts.pin_poses.keys() & opts.nudge_mm.keys():
        raise ValueError("a part cannot have both pin_poses and nudge_mm")
    unfixed_conflicts = set(opts.unfix_parts) & (opts.pin_poses.keys() | opts.nudge_mm.keys())
    if unfixed_conflicts:
        raise ValueError(
            f"a part cannot be both unfixed and pinned/nudged: {sorted(unfixed_conflicts)}"
        )


def _owned_obstacle_ref(ob: ObstacleSpec) -> str | None:
    """Return owning footprint reference for static `drill:<ref>:<idx>` or `fpzone:<ref>:*` obstacles."""
    if ob.kind == "drill":
        match = re.fullmatch(r"drill:(.+):\d+", ob.id)
        return match[1] if match else None
    if ob.kind == "rule":
        match = re.fullmatch(r"fpzone:([^:]+):\d+(?::.*)?", ob.id)
        return match[1] if match else None
    return None


def _rebase_obstacles(spec, board):
    """Rebase static drill/fpzone obstacles for moved fixed parts; promote unfixed owned obstacles to moving rules."""
    static_obs: list[ObstacleSpec] = []
    promoted_rules: list[MovingRuleSpec] = []
    existing_rule_ids = {mr.id for mr in board.moving_rules}
    for ob in board.obstacles:
        # KiCad drill and fpzone IDs include the owning ref. Opposite-face items remain
        # static even when the corresponding virtual anchor wasn't requested.
        ref = _owned_obstacle_ref(ob)
        if ref is not None and ref in spec.parts:
            before = spec.parts[ref]
            after = board.parts[ref]
            if not after.fixed:
                # Convert static owned drill/fpzone into a moving rule attached to the unfixed part
                # so no phantom keepout remains at the old site and the geometry follows the part.
                if ob.id not in existing_rule_ids:
                    layers = (
                        ("F.Cu", "B.Cu")
                        if ob.kind == "drill"
                        else (("F.Cu",) if ob.face == "F" else ("B.Cu",))
                    )
                    promoted_rules.append(
                        MovingRuleSpec(
                            id=ob.id,
                            owners=(ref,),
                            poly0=ob.poly,
                            gap_nm=ob.gap_nm,
                            layers=layers,
                            keep_angle_fixed=False,
                        )
                    )
                    existing_rule_ids.add(ob.id)
                continue
            if _native(before) != _native(after):
                poly = transformed_poly(
                    ob.poly,
                    before.x0_nm,
                    before.y0_nm,
                    before.ang0_deg,
                    after.x0_nm,
                    after.y0_nm,
                    after.ang0_deg,
                )
                ob = replace(ob, poly=poly)
        static_obs.append(ob)
    return static_obs, promoted_rules


def _rebase_moving_rules(spec: BoardSpec, board: BoardSpec) -> tuple[list[MovingRuleSpec], list[ObstacleSpec]]:
    """Rebase existing moving-rule polygons when all owners moved together via pin/nudge/fix.

    Single-owner `fpzone:<ref>:*` moving rules whose owner became fixed are demoted to static
    rule obstacles so static legality/SAT/routing environments treat them identically to native fixed zones.
    """
    out_rules: list[MovingRuleSpec] = []
    demoted_obs: list[ObstacleSpec] = []
    for mr in board.moving_rules:
        if mr.owners and all(o in spec.parts and o in board.parts for o in mr.owners):
            deltas = []
            for o in mr.owners:
                b_p = spec.parts[o]
                a_p = board.parts[o]
                deltas.append((a_p.x0_nm - b_p.x0_nm, a_p.y0_nm - b_p.y0_nm, norm_angle(a_p.ang0_deg - b_p.ang0_deg)))
            if len(set(deltas)) == 1 and deltas[0] != (0, 0, 0.0):
                dx, dy, da = deltas[0]
                if mr.keep_angle_fixed or da == 0.0:
                    poly = sh.affinity.translate(mr.poly0, dx, dy)
                else:
                    b0 = spec.parts[mr.owners[0]]
                    a0 = board.parts[mr.owners[0]]
                    poly = transformed_poly(
                        mr.poly0, b0.x0_nm, b0.y0_nm, b0.ang0_deg, a0.x0_nm, a0.y0_nm, a0.ang0_deg
                    )
                mr = replace(mr, poly0=poly)
            if (
                len(mr.owners) == 1
                and re.fullmatch(r"fpzone:([^:]+):\d+(?::.*)?", mr.id)
                and board.parts[mr.owners[0]].fixed
            ):
                demoted_obs.append(
                    ObstacleSpec(
                        id=mr.id,
                        face=board.face,
                        poly=mr.poly0,
                        gap_nm=mr.gap_nm,
                        kind="rule",
                    )
                )
                continue
        out_rules.append(mr)
    return out_rules, demoted_obs


def _validate_pinned_parts(spec: BoardSpec, board: BoardSpec, opts: BoardOverrides) -> None:
    """Validate newly pinned/nudged/fixed anchors before granting fixed exemptions in verification."""
    explicit_pinned = set(opts.pin_poses) | set(opts.nudge_mm) | set(opts.fix_parts)
    if not explicit_pinned:
        return

    moved_map: dict[str, bool] = {}
    for ref, after in board.parts.items():
        before = spec.parts[ref]
        moved_map[ref] = (
            after.x0_nm != before.x0_nm
            or after.y0_nm != before.y0_nm
            or norm_angle(after.ang0_deg) != norm_angle(before.ang0_deg)
        )

    for ref in sorted(explicit_pinned):
        before = spec.parts[ref]
        after = board.parts[ref]
        if after.court0.is_empty:
            continue
        unchanged = not moved_map[ref]

        # Reject off-outline / outside-allowed pins unless the part was already unchanged outside.
        before_in_edge = board.edge_poly.covers(before.court0)
        before_in_allowed = board.allowed_poly.covers(before.court0)
        if not board.edge_poly.covers(after.court0) and not (unchanged and not before_in_edge):
            raise ValueError(f"Pinned/nudged part {ref} lies outside board outline")
        if not board.allowed_poly.covers(after.court0) and not (unchanged and not before_in_allowed):
            raise ValueError(f"Pinned/nudged part {ref} lies outside allowed placement area")

        # Validate against static obstacles (excluding obstacles owned by `ref` itself).
        for ob in board.obstacles:
            if ob.poly.is_empty or _owned_obstacle_ref(ob) == ref:
                continue
            if unchanged and _gap_violated(before.court0, ob.poly, ob.gap_nm):
                continue
            if _gap_violated(after.court0, ob.poly, ob.gap_nm):
                raise ValueError(f"Pinned/nudged part {ref} violates obstacle {ob.id}")

        # Validate against other same-face fixed parts so newly pinned/nudged anchors cannot stack.
        for other_ref, other in sorted(board.parts.items()):
            if other_ref == ref or not other.fixed or other.face != after.face or other.court0.is_empty:
                continue
            both_unchanged_native_fixed = (
                unchanged
                and not moved_map[other_ref]
                and spec.parts[ref].fixed
                and spec.parts[other_ref].fixed
            )
            if both_unchanged_native_fixed:
                continue
            pair_key = (ref, other_ref) if ref < other_ref else (other_ref, ref)
            floor = board.gap_nm
            if unchanged and not moved_map[other_ref] and pair_key in board.fixed_pair_exceptions:
                floor = board.fixed_pair_exceptions[pair_key]
            if _gap_violated(after.court0, other.court0, floor):
                raise ValueError(
                    f"Pinned/nudged part {ref} violates courtyard clearance with fixed part {other_ref}"
                )
            for pa in after.pads:
                if pa.poly0.is_empty:
                    continue
                for pb in other.pads:
                    if pb.poly0.is_empty or (pa.net and pa.net == pb.net):
                        continue
                    if _gap_violated(pa.poly0, pb.poly0, board.copper_gap_nm):
                        raise ValueError(
                            f"Pinned/nudged part {ref} violates copper clearance with fixed part {other_ref}"
                        )


def _expand_angles_for_mode(board: BoardSpec, cfg: SlimeConfig, opts: BoardOverrides) -> SlimeConfig:
    """Keep Python PartSpec.allowed_angles in lockstep with C++ octilinear/radial_rim angle expansion."""
    mode = cfg.angle_mode
    if mode not in ("octilinear", "radial_rim", 1, 2):
        return cfg
    is_radial = mode in ("radial_rim", 2)
    if is_radial and cfg.circle_center_nm is None:
        detected = detect_circle_center_nm(board.edge_poly)
        if detected is not None:
            cfg = replace(cfg, circle_center_nm=detected)
    extra_fixed: list[float] = []
    if is_radial:
        for p in board.parts.values():
            if p.fixed and not p.ref.startswith("OPP_"):
                base = norm_angle(p.ang0_deg)
                for off in (0.0, 90.0, 180.0, 270.0):
                    extra_fixed.append(norm_angle(base + off))
    radial_2p = tuple(dict.fromkeys((*_RADIAL_15_ANGLES, *_OCTILINEAR_ANGLES, *extra_fixed)))
    for ref, part in list(board.parts.items()):
        if part.fixed or not part.can_rotate or ref in opts.allowed_angles:
            continue
        cur_set = {norm_angle(a) for a in part.allowed_angles}
        if cur_set != _DEFAULT_CARDINAL_SET:
            continue
        if is_radial:
            expanded = radial_2p if part.is_two_pin else _OCTILINEAR_ANGLES
            board.parts[ref] = replace(part, allowed_angles=expanded)
        elif part.is_two_pin:
            board.parts[ref] = replace(part, allowed_angles=_OCTILINEAR_ANGLES)
    return cfg


def apply_overrides(
    spec: BoardSpec,
    config: SlimeConfig,
    overrides: BoardOverrides,
    *,
    warm_poses: Mapping[str, Pose] | None = None,
) -> tuple[BoardSpec, SlimeConfig, dict[str, Pose] | None]:
    """Return an independent board, solver options and (if supplied) revised warm map."""
    opts = overrides
    cfg = _solver_options(config, opts)
    _validate_targets(spec, cfg, opts)
    source = config.warm_poses if warm_poses is None else warm_poses
    warm = dict(source) if source is not None else None
    if warm and warm.keys() != spec.parts.keys():
        raise ValueError("warm_poses must contain exactly the board references")
    board = deepcopy(spec)
    board.nets = [
        replace(n, weight=opts.net_weights.get(n.name, n.weight), tier=opts.net_tiers.get(n.name, n.tier))
        for n in board.nets
    ]
    for ref, part in board.parts.items():
        base = warm[ref] if warm and ref in warm else _native(part)
        if ref in opts.unfix_parts:
            part = replace(part, fixed=False, can_rotate=True)
        if ref in opts.allowed_angles:
            angles = opts.allowed_angles[ref]
            if not isinstance(angles, (list, tuple)) or not angles or not _finite(angles):
                raise ValueError(f"{ref}: expected nonempty finite allowed_angles")
            part = replace(part, allowed_angles=tuple(angles), can_rotate=not part.fixed)
        if ref in opts.pin_poses or ref in opts.nudge_mm:
            absolute = ref in opts.pin_poses
            values = (opts.pin_poses if absolute else opts.nudge_mm)[ref]
            if not isinstance(values, (list, tuple)) or len(values) != 3 or not _finite(values):
                raise ValueError(f"{ref}: expected [x_mm, y_mm, ang_deg]")
            x, y, angle = values
            origin = Pose(0, 0, 0.0) if absolute else base
            x_nm = validate_kicad_nm(origin.x_nm + round(x * NM), f"{ref}.x_nm")
            y_nm = validate_kicad_nm(origin.y_nm + round(y * NM), f"{ref}.y_nm")
            pose = Pose(x_nm, y_nm, origin.ang_deg + angle)
            part = _pin(part, pose)
        elif ref in opts.fix_parts and not part.fixed:
            part = _pin(part, base)
        if warm is not None:
            warm[ref] = _native(part) if part.fixed else base
        board.parts[ref] = part
    board.moving_rules, demoted_obs = _rebase_moving_rules(spec, board)
    static_obs, promoted_rules = _rebase_obstacles(spec, board)
    board.obstacles = static_obs
    if demoted_obs:
        existing_obs_ids = {ob.id for ob in board.obstacles}
        board.obstacles.extend(ob for ob in demoted_obs if ob.id not in existing_obs_ids)
    board.obstacles.extend(_keepout(d, spec.face) for d in opts.extra_keepouts)
    if promoted_rules:
        board.moving_rules.extend(promoted_rules)
    _validate_pinned_parts(spec, board, opts)
    cfg = _expand_angles_for_mode(board, cfg, opts)
    # Only incremental SL01 requests may carry a warm pose map.
    cfg = replace(cfg, warm_poses=warm if cfg.dirty_parts else None)
    return board, cfg, warm


def _tight_clearances(spec, poses, k):
    refs = sorted(r for r, p in spec.parts.items() if r in poses and not p.court0.is_empty)
    movable = [i for i, r in enumerate(refs) if not spec.parts[r].fixed]
    if not k or not movable or len(refs) < 2:
        return []
    courts = [part_court_at(spec.parts[r], poses[r]) for r in refs]
    tree = sh.STRtree(courts)
    held = {
        r
        for r in refs
        if (poses[r].x_nm, poses[r].y_nm, norm_angle(poses[r].ang_deg))
        == (spec.parts[r].x0_nm, spec.parts[r].y0_nm, norm_angle(spec.parts[r].ang0_deg))
    }
    # Grow a clearance window until no unseen pair could enter the top K.
    # Fixed-fixed pairs and empty opposite anchors never enter the search.
    max_gap = max([spec.gap_nm, *spec.fixed_pair_exceptions.values()])
    x0, y0, x1, y1 = sh.total_bounds(courts)
    limit = math.hypot(x1 - x0, y1 - y0)
    margin = NM / 4
    while True:
        pairs = tree.query([courts[i] for i in movable], predicate="dwithin", distance=max_gap + margin)
        gaps = []
        for m, j in pairs.T:
            i = movable[m]
            if i == j or (i > j and not spec.parts[refs[j]].fixed):
                continue
            a, b = sorted((refs[i], refs[j]))
            required = spec.gap_nm
            if a in held and b in held:
                required = spec.fixed_pair_exceptions.get((a, b), required)
            d = courts[i].distance(courts[j])
            gaps.append((d - required, a, b, d, required))
        gaps.sort()
        if margin >= limit or (len(gaps) >= k and gaps[k - 1][0] <= margin):
            return [
                {"ref_a": a, "ref_b": b, "gap_mm": d / NM, "required_mm": req / NM, "margin_mm": m / NM}
                for m, a, b, d, req in gaps[:k]
            ]
        margin *= 2


def _number(value):
    # Missing routes may carry infinity, which is not a JSON number.
    return value if value is not None and math.isfinite(value) else None


def diagnose_result(spec: BoardSpec, result: SlimeResult, *, top_k: int = 5) -> dict[str, Any]:
    """Describe the final placement and seed a human-editable incremental replay."""
    if top_k < 0:
        raise ValueError("top_k must be nonnegative")
    route = result.route_summary
    metrics = result.metrics
    if result.poses.keys() != spec.parts.keys():
        metrics = {}
    elif not {"weighted_hpwl_mm", "local_loop_mm"} <= metrics.keys():
        # total_wl_mm is an unweighted spanning-tree length, not weighted HPWL.
        metrics = architectural_metrics(spec, result.poses)
    summary = {
        "hard_ok": result.hard_ok,
        "hard_error": result.hard_error,
        "backend": result.backend,
        "runtime_ms": _number(result.runtime_ms),
        "seed_used": result.seed_used,
        "alns_accepted": result.alns_accepted,
        "weighted_hpwl_mm": _number(metrics.get("weighted_hpwl_mm")),
        "local_loop_mm": _number(metrics.get("local_loop_mm")),
        "crossings": result.crossings,
        "unroutable_count": route.unroutable_count,
        "overlap_cells": route.overlap_cells,
        "total_vias": route.total_vias,
        "worst_detour_ratio": _number(route.worst_detour_ratio),
        "mean_detour_ratio": _number(route.mean_detour_ratio),
        "stage_timings_ms": {name: _number(ms) for name, ms in result.timings.items()},
    }
    branches = sorted(route.results, reverse=True, key=lambda b: (not b.found, b.detour_ratio, b.via_count))[
        :top_k
    ]
    trouble = [
        {
            "branch_id": b.branch_id,
            "found": b.found,
            "detour_ratio": _number(b.detour_ratio),
            "via_count": b.via_count,
            "straight_mm": _number(b.straight_mm),
            "length_mm": _number(b.length_mm),
        }
        for b in branches
    ]
    tight = _tight_clearances(spec, result.poses, top_k)
    candidates = {r for b in branches for r in branch_refs(spec, b.branch_id)}
    for pair in tight:
        candidates.update((pair["ref_a"], pair["ref_b"]))
    dirty = sorted(r for r in candidates if r in spec.parts and not spec.parts[r].fixed)
    hint = (
        "Replay with poses.json and edit dirty_parts to choose what can move. "
        "pin_poses: [x_mm, y_mm, degrees]; nudge_mm: [dx_mm, dy_mm, delta_degrees]. "
        "Both pin the edited part."
    )
    return {
        "ok": result.hard_ok and route.unroutable_count == 0 and route.overlap_cells == 0,
        "summary": summary,
        "trouble_branches": trouble,
        "tight_clearances": tight,
        "suggested_dirty_parts": dirty,
        "starter_overrides": BoardOverrides(dirty_parts=dirty, _comment=hint).to_dict(),
    }
