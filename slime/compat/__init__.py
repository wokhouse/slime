"""Drop-in autorouter compatibility adapters (Specctra DSN/SES, tscircuit SRJ, Freerouting CLI, NDJSON daemon, HTTP/MCP server)."""
from __future__ import annotations

import importlib
from typing import Any, List

_SPECCTRA_EXPORTS = frozenset(
    {
        "SpecctraDesign",
        "dsn_to_extracted_board",
        "load_dsn",
        "parse_dsn_text",
        "resolve_dsn_route_config",
        "route_dsn_to_ses",
        "split_design_spec",
        "write_ses",
    }
)

_SRJ_EXPORTS = frozenset(
    {
        "kicad_layer_to_srj",
        "resolve_srj_route_config",
        "result_to_srj_traces",
        "route_srj",
        "srj_layer_to_kicad",
        "srj_to_extracted_board",
    }
)

__all__ = [
    "SpecctraDesign",
    "dsn_to_extracted_board",
    "kicad_layer_to_srj",
    "load_dsn",
    "parse_dsn_text",
    "resolve_dsn_route_config",
    "resolve_srj_route_config",
    "result_to_srj_traces",
    "route_dsn_to_ses",
    "route_srj",
    "split_design_spec",
    "srj_layer_to_kicad",
    "srj_to_extracted_board",
    "write_ses",
]


def __getattr__(name: str) -> Any:
    if name in _SPECCTRA_EXPORTS:
        mod = importlib.import_module("slime.compat.specctra")
        val = getattr(mod, name)
        globals()[name] = val
        return val
    if name in _SRJ_EXPORTS:
        mod = importlib.import_module("slime.compat.srj")
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(__all__))
