"""Drop-in autorouter compatibility adapters (Specctra DSN/SES, tscircuit SRJ, Freerouting CLI, NDJSON daemon, HTTP/MCP server)."""
from slime.compat.specctra import (
    SpecctraDesign,
    dsn_to_extracted_board,
    load_dsn,
    route_dsn_to_ses,
    split_design_spec,
    write_ses,
)
from slime.compat.srj import (
    kicad_layer_to_srj,
    result_to_srj_traces,
    route_srj,
    srj_layer_to_kicad,
    srj_to_extracted_board,
)

__all__ = [
    "SpecctraDesign",
    "dsn_to_extracted_board",
    "kicad_layer_to_srj",
    "load_dsn",
    "result_to_srj_traces",
    "route_dsn_to_ses",
    "route_srj",
    "split_design_spec",
    "srj_layer_to_kicad",
    "srj_to_extracted_board",
    "write_ses",
]
