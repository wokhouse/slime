"""Board-agnostic architectural slime PCB placement engine.

Public API:
    from slime import (
        BoardSpec, PartSpec, PadSpec, ObstacleSpec, MovingRuleSpec, NetSpec, Pose,
        BranchSpec, DetourRouter, ModuleSpec, MacroTemplate,
        synthesize_macro_templates, solve_architectural,
        architectural_metrics, count_ratsnest_crossings, verify_hard_geometry,
    )
"""
from slime.architect import ArchitectResult, solve_architectural
from slime.detour import BranchSpec, DetourResult, DetourRouter
from slime.kicad_io import (
    apply_poses_to_kicad,
    load_kicad_board,
    load_poses_json,
    save_poses_json,
)
from slime.onion import OnionResult, OnionWeb, peel_circuit_web, solve_onion_skin
from slime.overrides import BoardOverrides, apply_overrides, diagnose_result
from slime.pipeline import PlanArtifacts, plan_board
from slime.plugins import (
    HookContext,
    SlimePlugin,
    list_plugins,
    load_active_plugins,
    load_plugin,
    promote_plugin,
    set_default_plugins,
)
from slime.render import RenderArtifacts, preset_fingerprint, render_kicad_catalog
from slime.engine import (
    BranchRouteResult,
    NegotiatedSummary,
    RemoteSolverClient,
    SlimeConfig,
    SlimeResult,
    solve_slime,
    solve_slime_incremental,
    solve_slime_portfolio,
)
from slime.model import (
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
from slime.route import (
    PhysarumGuide,
    RouteConfig,
    audit_octilinear_angles,
    enforce_octilinear_tracks,
    route_board,
    solve_physarum_2layer,
    straighten_octilinear_chains,
)
from slime.synth import MacroTemplate, ModuleSpec, synthesize_macro_templates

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
    "SlimeConfig",
    "SlimeResult",
    "BranchRouteResult",
    "NegotiatedSummary",
    "RemoteSolverClient",
    "solve_slime",
    "solve_slime_incremental",
    "solve_slime_portfolio",
    "load_kicad_board",
    "apply_poses_to_kicad",
    "save_poses_json",
    "load_poses_json",
    "BoardOverrides",
    "apply_overrides",
    "diagnose_result",
    "HookContext",
    "SlimePlugin",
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
    "PhysarumGuide",
    "RouteConfig",
    "route_board",
    "solve_physarum_2layer",
    "enforce_octilinear_tracks",
    "straighten_octilinear_chains",
    "audit_octilinear_angles",
]
