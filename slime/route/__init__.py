"""Slime C-accelerated Physarum-guided multi-layer KiCad 10 PCB router."""
from slime.route.physarum import (
    PhysarumGuide,
    decode_physarum_response,
    encode_physarum_request,
    infer_board_net_currents,
    solve_physarum_2layer,
)
from slime.route.solver import (
    KernelHandle,
    RouteConfig,
    ensure_kernel_built,
    route_board,
    simplify_collinear_tracks,
)
from slime.route.straighten import (
    audit_octilinear_angles,
    enforce_octilinear_tracks,
    straighten_octilinear_chains,
)

__all__ = [
    "KernelHandle",
    "PhysarumGuide",
    "RouteConfig",
    "audit_octilinear_angles",
    "decode_physarum_response",
    "encode_physarum_request",
    "enforce_octilinear_tracks",
    "ensure_kernel_built",
    "infer_board_net_currents",
    "route_board",
    "simplify_collinear_tracks",
    "solve_physarum_2layer",
    "straighten_octilinear_chains",
]
