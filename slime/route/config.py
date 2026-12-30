"""Centralized routing configuration, CLI flag definitions, and in-memory result schemas."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field, fields
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from slime.config import (
    DEFAULT_MAX_ITERS,
    DEFAULT_PHYSARUM_GAMMA,
    DEFAULT_PHYSARUM_ITERS,
    DEFAULT_PHYSARUM_PITCH_MM,
    DEFAULT_SEED,
    DEFAULT_STEP_UM,
    DEFAULT_TURN_COST,
    DEFAULT_VIA_COST,
)


DEFAULT_MAX_GRID_CELLS = 4_000_000

_BOOL_CONFIG_FIELDS = (
    "fast_mode",
    "use_physarum",
    "enforce_octilinear",
    "straighten_octilinear",
    "lock_existing_copper",
    "run_drc",
    "self_heal",
    "heal_starved_thermals",
    "auto_config",
    "allow_blind_buried_vias",
    "allow_microvias",
)


def _validate_str_list(val: Any, name: str, *, allow_none: bool = False) -> Optional[List[str]]:
    if val is None:
        if allow_none:
            return None
        raise ValueError(f"{name} must be a list/tuple/set of strings, got None")
    if isinstance(val, (str, bytes)) or not isinstance(val, (list, tuple, set)):
        raise ValueError(f"{name} must be a list/tuple/set of strings, got {type(val).__name__}")
    out: List[str] = []
    for item in val:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{name} entries must be non-empty strings, got {item!r}")
        out.append(item)
    return out


def _validate_positive_float_map(val: Any, name: str) -> None:
    if not isinstance(val, Mapping):
        raise ValueError(f"{name} must be a mapping of net name -> positive float, got {type(val).__name__}")
    for k, v in val.items():
        if not isinstance(k, str) or not k.strip():
            raise ValueError(f"{name} keys must be non-empty strings, got {k!r}")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) <= 0.0:
            raise ValueError(f"{name}[{k!r}] must be a finite positive number, got {v!r}")


def _validate_str_map(val: Any, name: str) -> None:
    if not isinstance(val, Mapping):
        raise ValueError(f"{name} must be a mapping of str -> str, got {type(val).__name__}")
    for k, v in val.items():
        if not isinstance(k, str) or not k.strip():
            raise ValueError(f"{name} keys must be non-empty strings, got {k!r}")
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"{name}[{k!r}] must be a non-empty string, got {v!r}")


def _validate_direct_returns(val: Any) -> List[Tuple[str, str, str, float]]:
    if isinstance(val, (str, bytes)) or not isinstance(val, (list, tuple)):
        raise ValueError("direct_returns must be a sequence of 4-tuples (name, pad_a, pad_b, width_mm)")
    out: List[Tuple[str, str, str, float]] = []
    for idx, row in enumerate(val):
        if isinstance(row, (str, bytes)) or not isinstance(row, (list, tuple)) or len(row) != 4:
            raise ValueError(
                f"direct_returns[{idx}] must be a 4-tuple (name, pad_a, pad_b, width_mm), got {row!r}"
            )
        dname, pad_a, pad_b, w_mm = row
        if not isinstance(dname, str) or not dname.strip():
            raise ValueError(f"direct_returns[{idx}][0] (name) must be a non-empty string, got {dname!r}")
        if not isinstance(pad_a, str) or not pad_a.strip():
            raise ValueError(f"direct_returns[{idx}][1] (pad_a) must be a non-empty string, got {pad_a!r}")
        if not isinstance(pad_b, str) or not pad_b.strip():
            raise ValueError(f"direct_returns[{idx}][2] (pad_b) must be a non-empty string, got {pad_b!r}")
        if isinstance(w_mm, bool) or not isinstance(w_mm, (int, float)) or not math.isfinite(float(w_mm)) or float(w_mm) <= 0.0:
            raise ValueError(f"direct_returns[{idx}][3] (width_mm) must be a finite positive number, got {w_mm!r}")
        out.append((dname, pad_a, pad_b, float(w_mm)))
    return out


def route_succeeded(summary: Mapping[str, Any]) -> bool:
    """Canonical success predicate shared across CLI and build entry points."""
    if not isinstance(summary, Mapping):
        return False
    if summary.get("cancelled"):
        return False
    drc = summary.get("drc")
    if not isinstance(drc, Mapping) or drc.get("drc_skipped"):
        if not summary.get("grid_solved_clean"):
            return False
        if int(summary.get("grid_final_conflicts", 0) or 0) != 0:
            return False
        if summary.get("plane_drop_misses"):
            return False
        for fail in summary.get("unrouted_net_failures") or ():
            ftype = fail.get("failure_type", "") if isinstance(fail, Mapping) else getattr(fail, "failure_type", "")
            if ftype != "pin_escape_fallback":
                return False
        return True
    viols = drc.get("violations")
    unconn = drc.get("unconnected")
    parity = drc.get("schematic_parity")
    if viols is None or unconn is None or parity is None:
        return False
    return int(viols) == 0 and int(unconn) == 0 and int(parity) == 0


@dataclass
class RouteConfig:
    """Configuration for the negotiated C router, Physarum guide, and octilinear straightener."""

    step_um: int = DEFAULT_STEP_UM
    max_iters: int = DEFAULT_MAX_ITERS
    hard_iter: int = 18
    seed: int = DEFAULT_SEED
    via_cost: float = DEFAULT_VIA_COST
    fast_mode: bool = False
    # Optional net -> target_width_mm (e.g. {'BAT': 0.45, 'V33': 0.45})
    target_widths_mm: Dict[str, float] = field(default_factory=dict)
    # Optional net -> minimum enforced width_mm
    min_widths_mm: Dict[str, float] = field(default_factory=dict)
    # Optional net -> required single routing layer name (e.g. {'LX1': 'B.Cu'})
    layer_locked_nets: Dict[str, str] = field(default_factory=dict)
    # Optional net -> rigid parent ref to copy exact donor copper segments translated by delta
    preseed_donor_nets: Dict[str, str] = field(default_factory=dict)
    # Optional critical front-side direct return branches: [(name, padA_key, padB_key, width_mm)]
    direct_returns: List[Tuple[str, str, str, float]] = field(default_factory=list)
    # Optional explicit layer costs matching route_layers order
    layer_costs: Optional[List[float]] = None
    via_od_override_um: Optional[int] = None
    via_drill_override_um: Optional[int] = None
    # Slime-mold (Physarum) global guidance & exact octilinear post-route straightening
    use_physarum: bool = True
    physarum_pitch_mm: float = DEFAULT_PHYSARUM_PITCH_MM
    physarum_iters: int = DEFAULT_PHYSARUM_ITERS
    physarum_gamma: float = DEFAULT_PHYSARUM_GAMMA
    physarum_remote: Optional[str] = None
    turn_cost: float = DEFAULT_TURN_COST
    enforce_octilinear: bool = True
    straighten_octilinear: bool = True
    # Drop-in compatibility / scoping & execution controls
    ignore_nets: List[str] = field(default_factory=list)
    ignore_net_classes: List[str] = field(default_factory=list)
    include_nets: Optional[List[str]] = None
    lock_existing_copper: bool = False
    dedicated_plane_layers: Optional[List[str]] = None
    run_drc: bool = True
    # Hands-off post-DRC self-healing for disconnected pour islands and starved thermals
    self_heal: bool = True
    heal_starved_thermals: bool = True
    # Board-aware automatic configuration (step_um pitch divisor, 2L B.Cu protection, power widths, local GND vias)
    auto_config: bool = True
    # Automatic backup seed / relaxed layer-cost retries when self_heal=True leaves conflicts or opens
    auto_retry_seeds: int = 2
    # Safety cap on per-layer routing grid cells (W * H) to prevent runaway memory allocations
    max_grid_cells: int = DEFAULT_MAX_GRID_CELLS
    # Span-aware via technologies (default off -> standard through-vias)
    allow_blind_buried_vias: bool = False
    allow_microvias: bool = False

    def validate(self) -> "RouteConfig":
        """Validate scalar, mapping, and sequence types and bounds; raises ValueError on invalid config."""
        for bname in _BOOL_CONFIG_FIELDS:
            bval = getattr(self, bname)
            if not isinstance(bval, bool):
                raise ValueError(f"{bname} must be a bool, got {bval!r} ({type(bval).__name__})")
        if isinstance(self.step_um, bool) or not isinstance(self.step_um, int) or self.step_um < 0:
            raise ValueError(f"step_um must be a non-negative int (0 = auto), got {self.step_um!r}")
        if isinstance(self.max_grid_cells, bool) or not isinstance(self.max_grid_cells, int) or self.max_grid_cells < 1:
            raise ValueError(f"max_grid_cells must be a positive int, got {self.max_grid_cells!r}")
        if isinstance(self.auto_retry_seeds, bool) or not isinstance(self.auto_retry_seeds, int) or self.auto_retry_seeds < 0:
            raise ValueError(f"auto_retry_seeds must be a non-negative int, got {self.auto_retry_seeds!r}")
        if isinstance(self.max_iters, bool) or not isinstance(self.max_iters, int) or self.max_iters < 0:
            raise ValueError(f"max_iters must be a non-negative int, got {self.max_iters!r}")
        if isinstance(self.hard_iter, bool) or not isinstance(self.hard_iter, int) or self.hard_iter < 0:
            raise ValueError(f"hard_iter must be a non-negative int, got {self.hard_iter!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError(f"seed must be an int, got {self.seed!r}")
        for name in ("via_cost", "turn_cost", "physarum_pitch_mm", "physarum_gamma"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"{name} must be a finite number, got {val!r}")
        if self.via_cost < 0 or self.turn_cost < 0:
            raise ValueError("via_cost and turn_cost must be non-negative")
        if self.physarum_pitch_mm <= 0:
            raise ValueError(f"physarum_pitch_mm must be positive, got {self.physarum_pitch_mm!r}")
        if self.physarum_gamma <= 0 or self.physarum_gamma > 4.0:
            raise ValueError(f"physarum_gamma must be in (0, 4], got {self.physarum_gamma!r}")
        if isinstance(self.physarum_iters, bool) or not isinstance(self.physarum_iters, int) or self.physarum_iters < 0:
            raise ValueError(f"physarum_iters must be a non-negative int, got {self.physarum_iters!r}")
        if self.physarum_remote is not None and not isinstance(self.physarum_remote, str):
            raise ValueError(f"physarum_remote must be a string or None, got {self.physarum_remote!r}")
        if self.via_od_override_um is not None and (
            isinstance(self.via_od_override_um, bool)
            or not isinstance(self.via_od_override_um, int)
            or self.via_od_override_um <= 0
        ):
            raise ValueError(f"via_od_override_um must be a positive int, got {self.via_od_override_um!r}")
        if self.via_drill_override_um is not None and (
            isinstance(self.via_drill_override_um, bool)
            or not isinstance(self.via_drill_override_um, int)
            or self.via_drill_override_um <= 0
        ):
            raise ValueError(f"via_drill_override_um must be a positive int, got {self.via_drill_override_um!r}")
        if self.layer_costs is not None:
            if isinstance(self.layer_costs, (str, bytes)) or not isinstance(self.layer_costs, (list, tuple)) or not self.layer_costs:
                raise ValueError(f"layer_costs must be a non-empty list of non-negative numbers, got {self.layer_costs!r}")
            for lc in self.layer_costs:
                if isinstance(lc, bool) or not isinstance(lc, (int, float)) or not math.isfinite(float(lc)) or float(lc) < 0.0:
                    raise ValueError(f"layer_costs entries must be finite non-negative numbers, got {lc!r}")
        _validate_positive_float_map(self.target_widths_mm, "target_widths_mm")
        _validate_positive_float_map(self.min_widths_mm, "min_widths_mm")
        _validate_str_map(self.layer_locked_nets, "layer_locked_nets")
        _validate_str_map(self.preseed_donor_nets, "preseed_donor_nets")
        self.direct_returns = _validate_direct_returns(self.direct_returns)
        self.ignore_nets = _validate_str_list(self.ignore_nets, "ignore_nets", allow_none=False) or []
        self.ignore_net_classes = _validate_str_list(self.ignore_net_classes, "ignore_net_classes", allow_none=False) or []
        self.include_nets = _validate_str_list(self.include_nets, "include_nets", allow_none=True)
        self.dedicated_plane_layers = _validate_str_list(self.dedicated_plane_layers, "dedicated_plane_layers", allow_none=True)
        return self

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RouteConfig":
        """Build a `RouteConfig` from a mapping, rejecting unknown keys and malformed types loudly."""
        if not isinstance(data, Mapping):
            raise ValueError(f"RouteConfig expects a JSON object, got {type(data).__name__}")
        valid_keys = {f.name for f in fields(cls)}
        unknown = sorted(set(data.keys()) - valid_keys)
        if unknown:
            raise ValueError(f"Unknown RouteConfig key(s): {', '.join(unknown)}")
        kwargs: Dict[str, Any] = {}
        for k, v in data.items():
            if k == "direct_returns":
                kwargs[k] = _validate_direct_returns(v)
            elif k in ("ignore_nets", "ignore_net_classes"):
                kwargs[k] = _validate_str_list(v, k, allow_none=False)
            elif k in ("include_nets", "dedicated_plane_layers"):
                kwargs[k] = _validate_str_list(v, k, allow_none=True)
            elif k in ("target_widths_mm", "min_widths_mm"):
                _validate_positive_float_map(v, k)
                kwargs[k] = {str(nk): float(nv) for nk, nv in v.items()}
            elif k in ("layer_locked_nets", "preseed_donor_nets"):
                _validate_str_map(v, k)
                kwargs[k] = dict(v)
            elif k == "layer_costs":
                if v is None:
                    kwargs[k] = None
                elif isinstance(v, (str, bytes)) or not isinstance(v, (list, tuple)):
                    raise ValueError(f"layer_costs must be a list of numbers or None, got {type(v).__name__}")
                else:
                    kwargs[k] = list(v)
            else:
                kwargs[k] = v
        return cls(**kwargs).validate()

    @classmethod
    def from_json(
        cls,
        path: str | Path | None,
        overrides: Mapping[str, Any] | None = None,
    ) -> "RouteConfig":
        """Load `RouteConfig` from an optional JSON file, merging explicit overrides on top."""
        merged: Dict[str, Any] = {}
        if path is not None:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
            if not isinstance(raw, Mapping):
                raise ValueError(f"Route config file {path} must contain a JSON object")
            merged.update(raw)
        if overrides:
            for k, v in overrides.items():
                if v is not None:
                    merged[k] = v
        return cls.from_dict(merged)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        out = asdict(self)
        out["direct_returns"] = [list(r) for r in self.direct_returns]
        return out

    @classmethod
    def to_json_schema(cls) -> Dict[str, Any]:
        """Return a JSON Schema (draft 2020-12) describing `RouteConfig` for daemon/CLI introspection."""
        return {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": "SlimeRouteConfig",
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "step_um": {"type": "integer", "minimum": 0, "default": DEFAULT_STEP_UM},
                "max_iters": {"type": "integer", "minimum": 0, "default": DEFAULT_MAX_ITERS},
                "hard_iter": {"type": "integer", "minimum": 0, "default": 18},
                "seed": {"type": "integer", "default": DEFAULT_SEED},
                "via_cost": {"type": "number", "minimum": 0, "default": DEFAULT_VIA_COST},
                "fast_mode": {"type": "boolean", "default": False},
                "target_widths_mm": {"type": "object", "additionalProperties": {"type": "number"}},
                "min_widths_mm": {"type": "object", "additionalProperties": {"type": "number"}},
                "layer_locked_nets": {"type": "object", "additionalProperties": {"type": "string"}},
                "preseed_donor_nets": {"type": "object", "additionalProperties": {"type": "string"}},
                "direct_returns": {"type": "array", "items": {"type": "array"}},
                "layer_costs": {"type": ["array", "null"], "items": {"type": "number"}},
                "via_od_override_um": {"type": ["integer", "null"], "minimum": 1},
                "via_drill_override_um": {"type": ["integer", "null"], "minimum": 1},
                "use_physarum": {"type": "boolean", "default": True},
                "physarum_pitch_mm": {"type": "number", "exclusiveMinimum": 0, "default": DEFAULT_PHYSARUM_PITCH_MM},
                "physarum_iters": {"type": "integer", "minimum": 0, "default": DEFAULT_PHYSARUM_ITERS},
                "physarum_gamma": {"type": "number", "exclusiveMinimum": 0, "maximum": 4.0, "default": DEFAULT_PHYSARUM_GAMMA},
                "physarum_remote": {"type": ["string", "null"]},
                "turn_cost": {"type": "number", "minimum": 0, "default": DEFAULT_TURN_COST},
                "enforce_octilinear": {"type": "boolean", "default": True},
                "straighten_octilinear": {"type": "boolean", "default": True},
                "ignore_nets": {"type": "array", "items": {"type": "string"}},
                "ignore_net_classes": {"type": "array", "items": {"type": "string"}},
                "include_nets": {"type": ["array", "null"], "items": {"type": "string"}},
                "lock_existing_copper": {"type": "boolean", "default": False},
                "dedicated_plane_layers": {"type": ["array", "null"], "items": {"type": "string"}},
                "run_drc": {"type": "boolean", "default": True},
                "self_heal": {"type": "boolean", "default": True},
                "heal_starved_thermals": {"type": "boolean", "default": True},
                "auto_config": {"type": "boolean", "default": True},
                "auto_retry_seeds": {"type": "integer", "minimum": 0, "default": 2},
                "max_grid_cells": {"type": "integer", "minimum": 1, "default": DEFAULT_MAX_GRID_CELLS},
                "allow_blind_buried_vias": {"type": "boolean", "default": False},
                "allow_microvias": {"type": "boolean", "default": False},
            },
        }


@dataclass
class UnroutedNetFailure:
    """Structured failure entry matching Freerouting's `unrouted_net_failures[]` taxonomy."""

    net_name: str
    failure_type: str
    category: str  # DESIGN | RULES | CONGESTION | INTERRUPTED | INTERNAL
    retryable: bool
    permanent_blocker: bool
    description: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class InMemRouteResult:
    """KiCad-independent routing result returned by `route_inmem()`."""

    tracks: List[Tuple[str, int, float, Tuple[float, float], Tuple[float, float]]]
    vias: List[Tuple[str, float, float]]
    route_layers: List[str]
    via_od_mm: float
    via_drill_mm: float
    converged: bool
    cancelled: bool
    iterations: int
    remaining_conflicts: int
    unrouted_net_failures: List[UnroutedNetFailure] = field(default_factory=list)
    physarum_backend: str = "off"
    physarum_fallback_reason: Optional[str] = None
    timing_seconds: Dict[str, float] = field(default_factory=dict)
    octilinear_stats: Dict[str, Any] = field(default_factory=dict)
    plane_drop_misses: List[str] = field(default_factory=list)
    # Optional span-aware via records: (net, x_mm, y_mm, l_lo, l_hi, via_kind)
    via_spans: List[Tuple[str, float, float, int, int, int]] = field(default_factory=list)
    # Optional native circular copper arcs: (net, lay_idx, width_mm, start_xy, mid_xy, end_xy)
    arcs: List[Tuple[str, int, float, Tuple[float, float], Tuple[float, float], Tuple[float, float]]] = field(default_factory=list)


def _parse_csv(raw: Optional[str]) -> List[str]:
    if not raw:
        return []
    return [tok.strip() for tok in raw.split(",") if tok.strip()]


def add_route_cli_args(parser: argparse.ArgumentParser) -> None:
    """Attach the canonical `route` flags shared by `slime route` and `slime.route run`."""
    parser.add_argument("--donor", type=Path, default=None, help="Optional donor .kicad_pcb to restore copper pours.")
    parser.add_argument("--step-um", type=int, default=None, help=f"Routing grid pitch in microns (default: {DEFAULT_STEP_UM}).")
    parser.add_argument("--max-iters", type=int, default=None, help=f"Max negotiated rip-up iterations (default: {DEFAULT_MAX_ITERS}).")
    parser.add_argument("--via-cost", type=float, default=None, help=f"Via transition cost in grid cells (default: {DEFAULT_VIA_COST}).")
    parser.add_argument("--turn-cost", type=float, default=None, help=f"Corner penalty in grid cells (default: {DEFAULT_TURN_COST}).")
    parser.add_argument("--seed", type=int, default=None, help=f"Deterministic RNG seed (default: {DEFAULT_SEED}).")
    parser.add_argument("--physarum", action=argparse.BooleanOptionalAction, default=None, help="Enable 2-layer Physarum corridor guide (default: on).")
    parser.add_argument("--physarum-pitch", type=float, default=None, help=f"Physarum grid pitch in mm (default: {DEFAULT_PHYSARUM_PITCH_MM}).")
    parser.add_argument("--physarum-iters", type=int, default=None, help=f"Physarum adaptation iterations (default: {DEFAULT_PHYSARUM_ITERS}).")
    parser.add_argument("--remote", type=str, default=None, help="Optional remote slime_server host:port (or 'local').")
    parser.add_argument("--octilinear", action=argparse.BooleanOptionalAction, default=None, help="Enforce pure 0/45/90 pad escape miters (default: on).")
    parser.add_argument("--straighten", action=argparse.BooleanOptionalAction, default=None, help="Collapse staircases & push mid-line jogs (default: on).")
    parser.add_argument("--ignore-nets", type=str, default=None, help="Comma-separated net names to skip routing.")
    parser.add_argument("--include-nets", type=str, default=None, help="Comma-separated subset of net names to route.")
    parser.add_argument("--keep-existing-tracks", action="store_true", default=None, help="Preserve and avoid pre-existing copper tracks/vias.")
    parser.add_argument("--drc", action=argparse.BooleanOptionalAction, default=None, help="Run KiCad CLI DRC refill check (default: on).")
    parser.add_argument("--self-heal", action=argparse.BooleanOptionalAction, default=None, help="Enable multi-stage self-healing for disconnected pour islands (default: on).")
    parser.add_argument("--heal-thermals", action=argparse.BooleanOptionalAction, default=None, help="Convert starved_thermal SMD pads on pour nets to full zone connection (default: on).")
    parser.add_argument("--auto-config", action=argparse.BooleanOptionalAction, default=None, help="Enable board-aware auto-configuration of step_um, layer costs, power widths, and local GND vias (default: on).")
    parser.add_argument("--auto-retry-seeds", type=int, default=None, help="Number of backup seed / relaxed layer-cost retries if first seed has conflicts or opens (default: 2).")
    parser.add_argument("--fast", action="store_true", default=None, help="Single zone refill DRC (skip double-refill replay).")
    parser.add_argument("--config", type=Path, default=None, help="Optional JSON file with RouteConfig fields (rejects unknown keys).")
    parser.add_argument("--json", action="store_true", help="Emit clean JSON summary to stdout.")


def route_config_from_args(args: argparse.Namespace) -> RouteConfig:
    """Construct a validated `RouteConfig` merging optional `--config` JSON and explicit CLI flags."""
    overrides: Dict[str, Any] = {
        "step_um": getattr(args, "step_um", None),
        "max_iters": getattr(args, "max_iters", None),
        "via_cost": getattr(args, "via_cost", None),
        "turn_cost": getattr(args, "turn_cost", None),
        "seed": getattr(args, "seed", None),
        "use_physarum": getattr(args, "physarum", None),
        "physarum_pitch_mm": getattr(args, "physarum_pitch", None),
        "physarum_iters": getattr(args, "physarum_iters", None),
        "physarum_remote": getattr(args, "remote", None),
        "enforce_octilinear": getattr(args, "octilinear", None),
        "straighten_octilinear": getattr(args, "straighten", None),
        "fast_mode": True if getattr(args, "fast", None) else None,
        "lock_existing_copper": True if getattr(args, "keep_existing_tracks", None) else None,
        "run_drc": getattr(args, "drc", None),
        "self_heal": getattr(args, "self_heal", None),
        "heal_starved_thermals": getattr(args, "heal_thermals", None),
        "auto_config": getattr(args, "auto_config", None),
        "auto_retry_seeds": getattr(args, "auto_retry_seeds", None),
    }
    if getattr(args, "ignore_nets", None):
        overrides["ignore_nets"] = _parse_csv(args.ignore_nets)
    if getattr(args, "include_nets", None):
        overrides["include_nets"] = _parse_csv(args.include_nets)
    return RouteConfig.from_json(getattr(args, "config", None), overrides=overrides)
