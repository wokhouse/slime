"""Board-agnostic architectural cloister PCB placement engine.

Public API:
    from cloister import (
        BoardSpec, PartSpec, PadSpec, ObstacleSpec, MovingRuleSpec, NetSpec, Pose,
        BranchSpec, DetourRouter, ModuleSpec, MacroTemplate,
        synthesize_macro_templates, solve_architectural,
        architectural_metrics, count_ratsnest_crossings, verify_hard_geometry,
    )
"""
from cloister.architect import ArchitectResult, solve_architectural
from cloister.detour import BranchSpec, DetourResult, DetourRouter
from cloister.kicad_io import (
    apply_poses_to_kicad,
    load_kicad_board,
    load_poses_json,
    save_poses_json,
)
from cloister.onion import OnionResult, OnionWeb, peel_circuit_web, solve_onion_skin
from cloister.overrides import BoardOverrides, apply_overrides, diagnose_result
from cloister.pipeline import PlanArtifacts, plan_board
from cloister.plugins import (
    HookContext,
    RouteFlowPlugin,
    list_plugins,
    load_active_plugins,
    load_plugin,
    promote_plugin,
    set_default_plugins,
)
from cloister.render import RenderArtifacts, preset_fingerprint, render_kicad_catalog
from cloister.routeflow import (
    BranchRouteResult,
    NegotiatedSummary,
    RemoteSolverClient,
    RouteFlowConfig,
    RouteFlowResult,
    solve_routeflow,
    solve_routeflow_incremental,
    solve_routeflow_portfolio,
)
from cloister.model import (
    NM,
    BoardSpec,
    MovingRuleSpec,
    NetSpec,
    ObstacleSpec,
    PadSpec,
    PartSpec,
    Pose,
    architectural_metrics,
    count_ratsnest_crossings,
    verify_hard_geometry,
)
from cloister.synth import MacroTemplate, ModuleSpec, synthesize_macro_templates

__all__ = [
    "NM",
    "BoardSpec",
    "PartSpec",
    "PadSpec",
    "ObstacleSpec",
    "MovingRuleSpec",
    "NetSpec",
    "Pose",
    "BranchSpec",
    "DetourResult",
    "DetourRouter",
    "ModuleSpec",
    "MacroTemplate",
    "ArchitectResult",
    "synthesize_macro_templates",
    "solve_architectural",
    "OnionWeb",
    "OnionResult",
    "peel_circuit_web",
    "solve_onion_skin",
    "RouteFlowConfig",
    "RouteFlowResult",
    "BranchRouteResult",
    "NegotiatedSummary",
    "RemoteSolverClient",
    "solve_routeflow",
    "solve_routeflow_incremental",
    "solve_routeflow_portfolio",
    "load_kicad_board",
    "apply_poses_to_kicad",
    "save_poses_json",
    "load_poses_json",
    "BoardOverrides",
    "apply_overrides",
    "diagnose_result",
    "HookContext",
    "RouteFlowPlugin",
    "list_plugins",
    "load_plugin",
    "load_active_plugins",
    "promote_plugin",
    "set_default_plugins",
    "PlanArtifacts",
    "plan_board",
    "RenderArtifacts",
    "render_kicad_catalog",
    "preset_fingerprint",
    "architectural_metrics",
    "count_ratsnest_crossings",
    "verify_hard_geometry",
]
