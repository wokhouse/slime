"""Fast, deterministic EE/PI/thermal physics surrogates for slime."""
from .ampacity import (
    PhysicsSpec,
    ipc2221_min_width_mm,
    ipc2221_via_max_current_a,
    load_physics_spec,
    recommended_via_count,
)
from .inductance import (
    estimate_board_loop_inductance,
    grover_mutual_nh,
    rosa_grover_self_nh,
    via_inductance_nh,
)
from .integrity import snapshot_board_integrity, verify_board_integrity
from .return_path import audit_return_paths, build_return_path_cost_bias

__all__ = [
    "PhysicsSpec",
    "load_physics_spec",
    "ipc2221_min_width_mm",
    "ipc2221_via_max_current_a",
    "recommended_via_count",
    "rosa_grover_self_nh",
    "grover_mutual_nh",
    "via_inductance_nh",
    "estimate_board_loop_inductance",
    "build_return_path_cost_bias",
    "audit_return_paths",
    "snapshot_board_integrity",
    "verify_board_integrity",
]
