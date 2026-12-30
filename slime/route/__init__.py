"""Slime C-accelerated Physarum-guided multi-layer KiCad 10 PCB router (lazy exports)."""
from __future__ import annotations

import importlib
from typing import Any

_EXPORTS = {
    "InMemRouteResult": ("slime.route.config", "InMemRouteResult"),
    "RouteConfig": ("slime.route.config", "RouteConfig"),
    "UnroutedNetFailure": ("slime.route.config", "UnroutedNetFailure"),
    "route_succeeded": ("slime.route.config", "route_succeeded"),
    "KernelHandle": ("slime.route.kernel", "KernelHandle"),
    "ensure_kernel_built": ("slime.route.kernel", "ensure_kernel_built"),
    "LayerSpec": ("slime.route.physarum", "LayerSpec"),
    "PhysarumGuide": ("slime.route.physarum", "PhysarumGuide"),
    "ViaTypeSpec": ("slime.route.physarum", "ViaTypeSpec"),
    "build_board_stackup_specs": ("slime.route.physarum", "build_board_stackup_specs"),
    "build_default_via_specs": ("slime.route.physarum", "build_default_via_specs"),
    "build_stackup_layer_specs": ("slime.route.physarum", "build_stackup_layer_specs"),
    "decode_physarum_response": ("slime.route.physarum", "decode_physarum_response"),
    "decode_physarum_v2_response": ("slime.route.physarum", "decode_physarum_v2_response"),
    "encode_physarum_request": ("slime.route.physarum", "encode_physarum_request"),
    "encode_physarum_v2_request": ("slime.route.physarum", "encode_physarum_v2_request"),
    "encode_physarum_v2_response": ("slime.route.physarum", "encode_physarum_v2_response"),
    "infer_board_net_currents": ("slime.route.physarum", "infer_board_net_currents"),
    "infer_step_um_from_pcb": ("slime.route.extract", "infer_step_um_from_pcb"),
    "place_local_gnd_return_vias": ("slime.route.emit", "place_local_gnd_return_vias"),
    "resolve_via_emit_records": ("slime.route.emit", "resolve_via_emit_records"),
    "solve_physarum_2layer": ("slime.route.physarum", "solve_physarum_2layer"),
    "solve_physarum_nlayer": ("slime.route.physarum", "solve_physarum_nlayer"),
    "auto_configure_board": ("slime.route.solver", "auto_configure_board"),
    "route_board": ("slime.route.solver", "route_board"),
    "route_inmem": ("slime.route.solver", "route_inmem"),
    "simplify_collinear_tracks": ("slime.route.solver", "simplify_collinear_tracks"),
    "audit_octilinear_angles": ("slime.route.straighten", "audit_octilinear_angles"),
    "enforce_octilinear_tracks": ("slime.route.straighten", "enforce_octilinear_tracks"),
    "straighten_octilinear_chains": ("slime.route.straighten", "straighten_octilinear_chains"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    spec = _EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
