"""Board-agnostic architectural slime PCB placement and routing engine.

Uses PEP 562 lazy attribute loading so `import slime` never eagerly imports
heavy optional dependencies (`pcbnew`, `scipy`, `PIL`, or `fieldplace`).

Stable core public API:
    BoardSpec, PartSpec, PadSpec, ObstacleSpec, MovingRuleSpec, NetSpec, Pose,
    SlimeConfig, SlimeResult, BranchRouteResult, NegotiatedSummary,
    solve_slime, solve_slime_incremental, solve_slime_portfolio,
    load_kicad_board, apply_poses_to_kicad, save_poses_json, load_poses_json,
    BoardOverrides, apply_overrides, diagnose_result, plan_board, PlanArtifacts,
    author_silkscreen, audit_board, build_board, BuildArtifacts,
    architectural_metrics, count_ratsnest_crossings, verify_hard_geometry.
"""
from __future__ import annotations

import importlib
from typing import Any

from slime.config import VERSION as __version__

_EXPORTS: dict[str, tuple[str, str]] = {
    # Model & geometry
    "NM": ("slime.model", "NM"),
    "BoardSpec": ("slime.model", "BoardSpec"),
    "PartSpec": ("slime.model", "PartSpec"),
    "PadSpec": ("slime.model", "PadSpec"),
    "ObstacleSpec": ("slime.model", "ObstacleSpec"),
    "MovingRuleSpec": ("slime.model", "MovingRuleSpec"),
    "NetSpec": ("slime.model", "NetSpec"),
    "Pose": ("slime.model", "Pose"),
    "architectural_metrics": ("slime.model", "architectural_metrics"),
    "count_ratsnest_crossings": ("slime.model", "count_ratsnest_crossings"),
    "verify_hard_geometry": ("slime.model", "verify_hard_geometry"),
    # Detour router
    "BranchSpec": ("slime.detour", "BranchSpec"),
    "DetourResult": ("slime.detour", "DetourResult"),
    "DetourRouter": ("slime.detour", "DetourRouter"),
    # Native / remote C++ placement engine
    "RelationHints": ("slime.engine", "RelationHints"),
    "SlimeConfig": ("slime.engine", "SlimeConfig"),
    "SlimeResult": ("slime.engine", "SlimeResult"),
    "BranchRouteResult": ("slime.engine", "BranchRouteResult"),
    "NegotiatedSummary": ("slime.engine", "NegotiatedSummary"),
    "RemoteSolverClient": ("slime.engine", "RemoteSolverClient"),
    "solve_slime": ("slime.engine", "solve_slime"),
    "solve_slime_incremental": ("slime.engine", "solve_slime_incremental"),
    "solve_slime_portfolio": ("slime.engine", "solve_slime_portfolio"),
    # KiCad I/O
    "load_kicad_board": ("slime.kicad_io", "load_kicad_board"),
    "apply_poses_to_kicad": ("slime.kicad_io", "apply_poses_to_kicad"),
    "save_poses_json": ("slime.kicad_io", "save_poses_json"),
    "load_poses_json": ("slime.kicad_io", "load_poses_json"),
    # Overrides & diagnostics
    "BoardOverrides": ("slime.overrides", "BoardOverrides"),
    "apply_overrides": ("slime.overrides", "apply_overrides"),
    "diagnose_result": ("slime.overrides", "diagnose_result"),
    # Plugins
    "HookContext": ("slime.plugins", "HookContext"),
    "SlimePlugin": ("slime.plugins", "SlimePlugin"),
    "list_plugins": ("slime.plugins", "list_plugins"),
    "load_plugin": ("slime.plugins", "load_plugin"),
    "load_active_plugins": ("slime.plugins", "load_active_plugins"),
    "promote_plugin": ("slime.plugins", "promote_plugin"),
    "set_default_plugins": ("slime.plugins", "set_default_plugins"),
    # Pipeline & end-to-end build / silk / audit
    "PlanArtifacts": ("slime.pipeline", "PlanArtifacts"),
    "plan_board": ("slime.pipeline", "plan_board"),
    "author_silkscreen": ("slime.silk", "author_silkscreen"),
    "audit_board": ("slime.audit", "audit_board"),
    "BuildArtifacts": ("slime.build", "BuildArtifacts"),
    "build_board": ("slime.build", "build_board"),
    # Rendering
    "RenderArtifacts": ("slime.render", "RenderArtifacts"),
    "render_kicad_catalog": ("slime.render", "render_kicad_catalog"),
    "preset_fingerprint": ("slime.render", "preset_fingerprint"),
    # Pure-Python placement stack (legacy / experimental)
    "ModuleSpec": ("slime.synth", "ModuleSpec"),
    "MacroTemplate": ("slime.synth", "MacroTemplate"),
    "ArchitectResult": ("slime.architect", "ArchitectResult"),
    "synthesize_macro_templates": ("slime.synth", "synthesize_macro_templates"),
    "solve_architectural": ("slime.architect", "solve_architectural"),
    "OnionWeb": ("slime.onion", "OnionWeb"),
    "OnionResult": ("slime.onion", "OnionResult"),
    "peel_circuit_web": ("slime.onion", "peel_circuit_web"),
    "solve_onion_skin": ("slime.onion", "solve_onion_skin"),
    # Schematic parser & typed pin-relation IR stack
    "SchematicPin": ("slime.schematic", "SchematicPin"),
    "SchematicSymbol": ("slime.schematic", "SchematicSymbol"),
    "SchematicGraph": ("slime.schematic", "SchematicGraph"),
    "SchematicCell": ("slime.schematic", "SchematicCell"),
    "SchematicCellPlan": ("slime.schematic", "SchematicCellPlan"),
    "load_schematic_graph": ("slime.schematic", "load_schematic_graph"),
    "build_schematic_cells": ("slime.schematic", "build_schematic_cells"),
    "find_schematic_decoupling_owners": ("slime.schematic", "find_schematic_decoupling_owners"),
    "PinRef": ("slime.relations", "PinRef"),
    "PinRelation": ("slime.relations", "PinRelation"),
    "MicroCell": ("slime.relations", "MicroCell"),
    "PinRelationGraph": ("slime.relations", "PinRelationGraph"),
    "extract_pin_relations": ("slime.relations", "extract_pin_relations"),
    "RelationPackMetadata": ("slime.relation_pack", "RelationPackMetadata"),
    "solve_pin_relations": ("slime.relation_pack", "solve_pin_relations"),
    # Routing stack
    "LayerSpec": ("slime.route", "LayerSpec"),
    "PhysarumGuide": ("slime.route", "PhysarumGuide"),
    "RouteConfig": ("slime.route", "RouteConfig"),
    "ViaTypeSpec": ("slime.route", "ViaTypeSpec"),
    "route_board": ("slime.route", "route_board"),
    "solve_physarum_2layer": ("slime.route", "solve_physarum_2layer"),
    "solve_physarum_nlayer": ("slime.route", "solve_physarum_nlayer"),
    "enforce_octilinear_tracks": ("slime.route", "enforce_octilinear_tracks"),
    "straighten_octilinear_chains": ("slime.route", "straighten_octilinear_chains"),
    "audit_octilinear_angles": ("slime.route", "audit_octilinear_angles"),
}

_LAZY_EXPORTS = _EXPORTS
__all__ = ["__version__", *_EXPORTS.keys()]


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
