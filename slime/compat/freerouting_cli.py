"""Drop-in Freerouting CLI shim supporting canonical dotted flags and legacy shorthands."""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, TYPE_CHECKING

from slime.config import VERSION
from slime.io_utils import atomic_write_bytes, atomic_write_json
from slime.route.config import InMemRouteResult, RouteConfig, UnroutedNetFailure

if TYPE_CHECKING:
    from slime.compat.specctra import SpecctraDesign

_REMOVED_FLAGS = frozenset({"-im", "-us", "-hr"})

_HELP_TEXT = f"""slime-freerouting {VERSION} (Freerouting CLI compatible shim)

Usage:
  slime-freerouting -de <input[+sidecars]> -do <output> [options]

Inputs (-de):
  .dsn                 Specctra DSN (+ optional .rules/.kicad_dru/.kicad_pro joined by '+')
  .srj.json / .json    tscircuit SimpleRouteJson
  .kicad_pcb           KiCad PCB file

Outputs (-do):
  .ses                 Specctra session file (default for DSN)
  .json                JSON route output (SRJ or generic tracks/vias)
  .kicad_pcb           Routed KiCad PCB (for .kicad_pcb input)

Common options:
  -dr <rules>                                 Extra Specctra .rules file
  -drc <path>                                 Write KiCad DRC v1 JSON report
  -mp N, --router.autorouter.max_passes=N     Max routing iterations (0 = unlimited)
  -mt N, --router.max_threads=N               Thread hint (accepted for compatibility)
  -inc A,B, --router.autorouter.ignore_net_classes=A,B
  -spl N                                      Stagnation pass limit (accepted)
  -oit P                                      Optimizer improvement threshold (accepted)
  -dct S                                      Dialog confirmation timeout (ignored headless)
  -l LANG, -host NAME, -dl, -ll LVL           Compatibility metadata / logging flags
  --router.autorouter.item_order_seed=S       Deterministic RNG seed
  --router.scoring.via_costs=V                Via transition cost
  --router.result_json=PATH                   Write Freerouting-compatible result manifest
  --cli.progress_format=none|ndjson           Emit NDJSON progress events on stdout
  --cli.daemon=none|stdio                     Run persistent bidirectional NDJSON stdio daemon
  --api_server.enabled=true|false             Launch local REST/SRJ/MCP HTTP server
  --gui.enabled=false                         Headless mode (always headless)
  --feature_flags.offline_mode=true           Offline mode (always offline)
  --feature_flags.load_adjacent_files=true    Auto-load adjacent .kicad_pro/.kicad_pcb/.kicad_dru/.rules
  --slime.stitch-gnd                          Add DRC-safe GND return & pour stitching vias after routing
  --slime.step-um=N                           Override routing grid pitch in microns
  --slime.physarum=true|false                 Enable/disable 2-layer Physarum corridor guide
  --slime.strict-exit                         Exit 2 on DRC violations or unrouted nets
  --version                                   Print version and exit 0
  -help, --help, -h                           Show this help and exit 0
"""


def _parse_bool(raw: str) -> bool:
    low = raw.strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean value: {raw!r}")


def _parse_csv(raw: str) -> List[str]:
    return [tok.strip() for tok in raw.split(",") if tok.strip()]


def parse_freerouting_args(argv: Sequence[str]) -> Dict[str, Any]:
    """Parse canonical dotted Freerouting flags AND legacy single-dash shorthands."""
    opts: Dict[str, Any] = {
        "de": None,
        "do": None,
        "dr": None,
        "drc": None,
        "max_passes": None,
        "max_threads": None,
        "ignore_net_classes": [],
        "item_order_seed": None,
        "via_costs": None,
        "stagnation_pass_limit": None,
        "optimizer_threshold": None,
        "result_json": None,
        "progress_format": "none",
        "daemon": "none",
        "api_server_enabled": False,
        "api_server_endpoints": None,
        "api_server_auth": False,
        "strict_exit": False,
        "stitch_gnd": False,
        "step_um": None,
        "use_physarum": None,
        "load_adjacent_files": False,
        "lang": None,
        "host": None,
        "log_level": None,
        "disable_log_file": False,
        "show_version": False,
        "show_help": False,
        "flip_y": True,
        "warnings": [],
    }

    i = 0
    n = len(argv)

    def _next_val(flag: str) -> str:
        nonlocal i
        if i + 1 >= n:
            raise ValueError(f"Flag {flag} requires a value")
        i += 1
        return argv[i]

    while i < n:
        tok = argv[i]
        if tok in ("--version", "-v"):
            opts["show_version"] = True
            i += 1
            continue
        if tok in ("-help", "--help", "-h"):
            opts["show_help"] = True
            i += 1
            continue
        if tok in _REMOVED_FLAGS:
            opts["warnings"].append(f"Removed Freerouting flag {tok} ignored.")
            i += 1
            continue
        if tok == "-dl":
            opts["disable_log_file"] = True
            i += 1
            continue
        if tok == "--slime.strict-exit":
            opts["strict_exit"] = True
            i += 1
            continue
        if tok == "--slime.stitch-gnd":
            opts["stitch_gnd"] = True
            i += 1
            continue

        # Split --key=value or -flag=value
        if "=" in tok and tok.startswith("-"):
            key, val = tok.split("=", 1)
        else:
            key, val = tok, None

        canon = key.lstrip("-").replace(":", ".").lower()

        if key == "-de":
            opts["de"] = val if val is not None else _next_val(key)
        elif key == "-do":
            opts["do"] = val if val is not None else _next_val(key)
        elif key == "-dr":
            opts["dr"] = val if val is not None else _next_val(key)
        elif key == "-drc":
            opts["drc"] = val if val is not None else _next_val(key)
        elif key == "-mp" or canon == "router.autorouter.max_passes":
            opts["max_passes"] = int(val if val is not None else _next_val(key))
        elif key == "-mt" or canon == "router.max_threads":
            opts["max_threads"] = int(val if val is not None else _next_val(key))
        elif key == "-inc" or canon == "router.autorouter.ignore_net_classes":
            raw = val if val is not None else _next_val(key)
            opts["ignore_net_classes"].extend(_parse_csv(raw))
        elif key == "-spl" or canon == "router.autorouter.stagnation_pass_limit":
            opts["stagnation_pass_limit"] = int(val if val is not None else _next_val(key))
        elif key == "-oit" or canon == "router.optimizer.improvement_threshold":
            opts["optimizer_threshold"] = float(val if val is not None else _next_val(key))
        elif key == "-dct" or canon == "gui.dialog_confirmation_timeout":
            _ = val if val is not None else _next_val(key)
        elif key == "-l":
            opts["lang"] = val if val is not None else _next_val(key)
        elif key == "-host":
            opts["host"] = val if val is not None else _next_val(key)
        elif key == "-ll" or canon == "logging.console.level":
            opts["log_level"] = val if val is not None else _next_val(key)
        elif canon == "router.autorouter.item_order_seed":
            opts["item_order_seed"] = int(val if val is not None else _next_val(key))
        elif canon == "router.scoring.via_costs":
            opts["via_costs"] = float(val if val is not None else _next_val(key))
        elif canon in ("router.result_json", "router.result_json_path"):
            opts["result_json"] = val if val is not None else _next_val(key)
        elif canon == "cli.progress_format":
            pf = (val if val is not None else _next_val(key)).strip().lower()
            if pf not in ("none", "ndjson"):
                raise ValueError(f"Unsupported --cli.progress_format: {pf!r}")
            opts["progress_format"] = pf
        elif canon == "cli.daemon":
            dm = (val if val is not None else _next_val(key)).strip().lower()
            if dm not in ("none", "stdio"):
                raise ValueError(f"Unsupported --cli.daemon: {dm!r} (supported: none, stdio)")
            opts["daemon"] = dm
        elif canon == "api_server.enabled":
            opts["api_server_enabled"] = _parse_bool(val if val is not None else _next_val(key))
        elif canon == "api_server.endpoints":
            opts["api_server_endpoints"] = val if val is not None else _next_val(key)
        elif canon == "api_server.authentication.enabled":
            opts["api_server_auth"] = _parse_bool(val if val is not None else _next_val(key))
        elif canon == "slime.strict-exit":
            opts["strict_exit"] = _parse_bool(val if val is not None else "true")
        elif canon == "slime.stitch-gnd":
            opts["stitch_gnd"] = _parse_bool(val if val is not None else "true")
        elif canon == "slime.step-um":
            opts["step_um"] = int(val if val is not None else _next_val(key))
        elif canon == "slime.physarum":
            opts["use_physarum"] = _parse_bool(val if val is not None else "true")
        elif canon == "slime.flip-y":
            opts["flip_y"] = _parse_bool(val if val is not None else _next_val(key))
        elif canon == "feature_flags.load_adjacent_files":
            if val is not None:
                opts["load_adjacent_files"] = _parse_bool(val)
            elif i + 1 < n and not argv[i + 1].startswith("-"):
                opts["load_adjacent_files"] = _parse_bool(_next_val(key))
            else:
                opts["load_adjacent_files"] = True
        elif canon in ("gui.enabled", "feature_flags.offline_mode", "user_data_path", "logging.file.enabled"):
            # Accepted for drop-in CLI compatibility; consume value when separate token
            if val is None and i + 1 < n and not argv[i + 1].startswith("-"):
                i += 1
        elif canon.startswith("router.") or canon.startswith("optimizer.") or canon.startswith("gui.") or canon.startswith("logging."):
            if val is None and i + 1 < n and not argv[i + 1].startswith("-"):
                i += 1
            opts["warnings"].append(f"Flag {key} accepted as no-op compatibility option.")
        else:
            raise ValueError(f"Unknown argument: {tok}")
        i += 1

    return opts


def _build_route_config(opts: Dict[str, Any]) -> RouteConfig:
    overrides: Dict[str, Any] = {}
    if opts["max_passes"] is not None:
        mp = int(opts["max_passes"])
        overrides["max_iters"] = 250 if mp == 0 else max(1, mp)
    if opts["item_order_seed"] is not None:
        overrides["seed"] = int(opts["item_order_seed"])
    if opts["via_costs"] is not None:
        overrides["via_cost"] = float(opts["via_costs"])
    if opts["step_um"] is not None:
        overrides["step_um"] = int(opts["step_um"])
    if opts["use_physarum"] is not None:
        overrides["use_physarum"] = bool(opts["use_physarum"])
    if opts["ignore_net_classes"]:
        overrides["ignore_net_classes"] = list(dict.fromkeys(opts["ignore_net_classes"]))
    if opts["drc"] is None:
        overrides["run_drc"] = False
    return RouteConfig.from_dict(overrides)


def _emit_ndjson(event: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(event, separators=(",", ":"), allow_nan=False) + "\n")
    sys.stdout.flush()


def _detect_input_kind(path: Path) -> str:
    low = path.name.lower()
    if low.endswith(".dsn"):
        return "dsn"
    if low.endswith(".kicad_pcb"):
        return "kicad_pcb"
    if low.endswith(".srj.json") or low.endswith(".json"):
        return "srj"
    raise ValueError(f"Unsupported input format for {path} (expected .dsn, .kicad_pcb, or .srj.json)")


def _result_manifest(
    *,
    status: str,
    duration_s: float,
    output_written: bool,
    output_path: Optional[str],
    result: Optional[InMemRouteResult],
    drc_summary: Optional[Dict[str, Any]],
    message: str = "",
) -> Dict[str, Any]:
    failures = [f.to_dict() for f in result.unrouted_net_failures] if result is not None else []
    return {
        "status": status,
        "version": VERSION,
        "duration_seconds": round(duration_s, 4),
        "output_written": output_written,
        "output_path": output_path,
        "message": message,
        "board_statistics": {
            "unrouted_connections": len(failures),
            "unrouted_net_failures": failures,
            "track_count": len(result.tracks) if result is not None else 0,
            "via_count": len(result.vias) if result is not None else 0,
            "iterations": result.iterations if result is not None else 0,
            "remaining_conflicts": result.remaining_conflicts if result is not None else 0,
            "converged": bool(result.converged) if result is not None else False,
            "cancelled": bool(result.cancelled) if result is not None else False,
        },
        "drc_summary": drc_summary,
    }


def _generic_result_json(dsn: Optional[SpecctraDesign], result: InMemRouteResult) -> Dict[str, Any]:
    return {
        "version": VERSION,
        "design": dsn.name if dsn else "board",
        "route_layers": list(result.route_layers),
        "via_od_mm": result.via_od_mm,
        "via_drill_mm": result.via_drill_mm,
        "tracks": [
            {
                "net": net,
                "layer": result.route_layers[li] if li < len(result.route_layers) else f"L{li}",
                "width_mm": w_mm,
                "start_mm": list(p0),
                "end_mm": list(p1),
            }
            for net, li, w_mm, p0, p1 in result.tracks
        ],
        "vias": [{"net": net, "x_mm": vx, "y_mm": vy} for net, vx, vy in result.vias],
        "converged": result.converged,
        "cancelled": result.cancelled,
        "iterations": result.iterations,
        "remaining_conflicts": result.remaining_conflicts,
        "unrouted_net_failures": [f.to_dict() for f in result.unrouted_net_failures],
    }


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    route_fn: Optional[Callable[..., InMemRouteResult]] = None,
) -> int:
    """Entry point for the drop-in `slime-freerouting` CLI."""
    raw_args = list(sys.argv[1:] if argv is None else argv)
    try:
        opts = parse_freerouting_args(raw_args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    for warn in opts["warnings"]:
        print(f"warning: {warn}", file=sys.stderr)

    if opts["show_version"]:
        print(f"slime {VERSION}")
        return 0
    if opts["show_help"]:
        print(_HELP_TEXT.rstrip())
        return 0

    if opts["daemon"] == "stdio":
        from slime.compat.daemon import run_stdio_daemon

        return run_stdio_daemon()

    if opts["api_server_enabled"]:
        from slime.compat.server import serve

        host, port = "127.0.0.1", 37864
        ep = opts.get("api_server_endpoints")
        if ep:
            from urllib.parse import urlparse

            parsed = urlparse(ep.split(",")[0].strip())
            if parsed.hostname:
                host = parsed.hostname
            if parsed.port:
                port = parsed.port
        auth_enabled = bool(opts["api_server_auth"])
        api_key = os.environ.get("SLIME_API_KEY") if auth_enabled else None
        if auth_enabled and not (api_key and api_key.strip()):
            print(
                "error: --api_server.authentication.enabled=true requires non-empty SLIME_API_KEY",
                file=sys.stderr,
            )
            return 1
        try:
            serve(host=host, port=port, compat="all", no_auth=not auth_enabled, api_key=api_key)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        return 0

    if not opts["de"]:
        print("error: missing required -de <design> argument (or pass --version / -help / --cli.daemon=stdio)", file=sys.stderr)
        return 1

    t0 = time.monotonic()
    ndjson = opts["progress_format"] == "ndjson"
    on_progress = (lambda ev: _emit_ndjson({"type": "progress", **ev})) if ndjson else None
    cancel_event = threading.Event()

    result: Optional[InMemRouteResult] = None
    drc_report: Optional[Dict[str, Any]] = None
    drc_summary: Optional[Dict[str, Any]] = None
    pcb_board_stats: Optional[Dict[str, Any]] = None
    output_written = False
    out_path_str: Optional[str] = opts["do"]

    prev_sigint = None
    in_main_thread = threading.current_thread() is threading.main_thread()
    if in_main_thread:
        prev_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, lambda _s, _f: cancel_event.set())

    try:
        from slime.compat._board_builder import (
            call_route_inmem,
            make_internal_drc_report,
            stitch_gnd_vias,
            summarize_drc_report,
        )
        from slime.compat.specctra import (
            dsn_to_extracted_board,
            load_dsn,
            resolve_dsn_route_config,
            split_design_spec,
            write_ses,
        )
        from slime.compat.srj import (
            _collect_warnings,
            resolve_srj_route_config,
            result_to_srj_traces,
            srj_to_extracted_board,
        )

        main_path, split_sidecars = split_design_spec(opts["de"])
        if not main_path.is_file():
            raise FileNotFoundError(f"input design not found: {main_path}")
        extra_sidecars = list(split_sidecars)
        if opts["dr"]:
            dr_path = Path(opts["dr"])
            if not dr_path.is_file():
                raise FileNotFoundError(f"rules file not found: {dr_path}")
            extra_sidecars.append(dr_path)

        cfg = _build_route_config(opts)
        solver_fn = route_fn or call_route_inmem

        kind = _detect_input_kind(main_path)
        if kind == "dsn":
            dsn = load_dsn(
                main_path,
                flip_y=opts["flip_y"],
                sidecars=extra_sidecars,
                load_adjacent_files=opts["load_adjacent_files"],
            )
            eff_cfg = resolve_dsn_route_config(dsn, cfg)
            eb = dsn_to_extracted_board(dsn, eff_cfg)
            result = solver_fn(eb, eff_cfg, on_progress=on_progress, cancel_event=cancel_event)
            if opts["stitch_gnd"] and result is not None and not result.cancelled:
                stitched = stitch_gnd_vias(eb, result)
                if stitched:
                    result.vias.extend(stitched)
                    result.octilinear_stats["gnd_stitch_vias"] = (
                        int(result.octilinear_stats.get("gnd_stitch_vias", 0)) + len(stitched)
                    )

            out_path = Path(opts["do"]) if opts["do"] else main_path.with_suffix(".ses")
            out_path_str = str(out_path)
            if out_path.suffix.lower() == ".json":
                atomic_write_json(out_path, _generic_result_json(dsn, result))
            else:
                write_ses(dsn, result, out_path=out_path, flip_y=opts["flip_y"])
            output_written = out_path.is_file()

            if opts["drc"]:
                drc_report = make_internal_drc_report(eb, result, source_name=str(main_path))
                drc_summary = summarize_drc_report(drc_report)
                atomic_write_json(opts["drc"], drc_report)

        elif kind == "srj":
            srj_payload = json.loads(main_path.read_text(encoding="utf-8"))
            if "input_simple_route_json" in srj_payload and isinstance(srj_payload["input_simple_route_json"], dict):
                srj_payload = srj_payload["input_simple_route_json"]
            srj_warnings = _collect_warnings(srj_payload)
            eff_cfg = resolve_srj_route_config(srj_payload, cfg)
            eb = srj_to_extracted_board(srj_payload, eff_cfg)
            result = solver_fn(eb, eff_cfg, on_progress=on_progress, cancel_event=cancel_event)
            if opts["stitch_gnd"] and result is not None and not result.cancelled:
                stitched = stitch_gnd_vias(eb, result)
                if stitched:
                    result.vias.extend(stitched)
            traces = result_to_srj_traces(result)
            out_srj = dict(srj_payload)
            out_srj["traces"] = traces
            srj_out = {
                "output_simple_route_json": out_srj,
                "output_traces": traces,
                "stats": {
                    "converged": result.converged,
                    "cancelled": result.cancelled,
                    "iterations": result.iterations,
                    "remaining_conflicts": result.remaining_conflicts,
                    "track_count": len(result.tracks),
                    "via_count": len(result.vias),
                    "unrouted_net_failures": [f.to_dict() for f in result.unrouted_net_failures],
                    "timing_seconds": dict(result.timing_seconds),
                    "warnings": srj_warnings,
                },
            }

            out_path = Path(opts["do"]) if opts["do"] else main_path.with_suffix(".routed.json")
            out_path_str = str(out_path)
            atomic_write_json(out_path, srj_out)
            output_written = out_path.is_file()

            if opts["drc"]:
                drc_report = make_internal_drc_report(eb, result, source_name=str(main_path))
                drc_summary = summarize_drc_report(drc_report)
                atomic_write_json(opts["drc"], drc_report)

        else:  # .kicad_pcb
            from slime.route.solver import route_board

            out_path = Path(opts["do"]) if opts["do"] else main_path.with_suffix(".routed.kicad_pcb")
            out_path_str = str(out_path)
            # For native .kicad_pcb routing, enable DRC when requested OR when strict_exit needs real counts.
            if opts["drc"] or opts["strict_exit"]:
                cfg = RouteConfig.from_dict({**cfg.to_dict(), "run_drc": True})
            with tempfile.TemporaryDirectory(prefix="slime-cli-") as tmpdir:
                out_dir = Path(tmpdir) / "route"
                summary = route_board(
                    main_path,
                    out_dir,
                    cfg=cfg,
                    on_progress=on_progress,
                    cancel_event=cancel_event,
                )
                routed_src: Optional[Path] = None
                if isinstance(summary, dict) and summary.get("routed_pcb"):
                    cand = Path(str(summary["routed_pcb"]))
                    if cand.is_file():
                        routed_src = cand
                if routed_src is None:
                    routed_files = sorted(out_dir.glob("*.routed.kicad_pcb")) or sorted(out_dir.glob("*.kicad_pcb"))
                    if routed_files:
                        routed_src = routed_files[0]
                if routed_src is not None:
                    atomic_write_bytes(out_path, routed_src.read_bytes())
                    output_written = out_path.is_file()

                drc_obj = summary.get("drc") if isinstance(summary, dict) else None
                raw_failures = list(summary.get("unrouted_net_failures") or ()) if isinstance(summary, dict) else []
                failures = [
                    UnroutedNetFailure(**f) if isinstance(f, dict) else f
                    for f in raw_failures
                ]
                pcb_board_stats = {
                    "unrouted_connections": len(failures),
                    "unrouted_net_failures": [f.to_dict() if hasattr(f, "to_dict") else f for f in failures],
                    "track_count": int(drc_obj.get("emitted_tracks", 0)) if isinstance(drc_obj, dict) else 0,
                    "via_count": int(drc_obj.get("emitted_vias", 0)) if isinstance(drc_obj, dict) else 0,
                    "iterations": int(summary.get("negotiate_iters", 0)) if isinstance(summary, dict) else 0,
                    "remaining_conflicts": int(summary.get("grid_final_conflicts", 0)) if isinstance(summary, dict) else 0,
                    "converged": bool(summary.get("grid_solved_clean", False)) if isinstance(summary, dict) else False,
                    "cancelled": bool(summary.get("cancelled", False)) if isinstance(summary, dict) else False,
                }

                # Reuse KiCad DRC JSON produced inside out_dir before tempdir cleanup
                for drc_name in ("drc-readonly.json", "drc-refill2.json", "drc-refill1.json"):
                    cand_drc = out_dir / drc_name
                    if cand_drc.is_file():
                        drc_report = json.loads(cand_drc.read_text(encoding="utf-8"))
                        break

                if drc_report is not None:
                    drc_summary = summarize_drc_report(drc_report)
                    if opts["drc"]:
                        atomic_write_json(opts["drc"], drc_report)
                elif isinstance(drc_obj, dict) and not drc_obj.get("drc_skipped"):
                    v_cnt = int(drc_obj.get("violations", 0))
                    u_cnt = int(drc_obj.get("unconnected", 0))
                    p_cnt = int(drc_obj.get("schematic_parity", 0))
                    drc_summary = {
                        "violation_count": v_cnt,
                        "unconnected_count": u_cnt,
                        "schematic_parity_count": p_cnt,
                        "by_type": {},
                        "clean": (v_cnt == 0 and u_cnt == 0 and p_cnt == 0),
                    }
                    if opts["drc"]:
                        from slime._kicad import run_kicad_drc

                        try:
                            drc_report = run_kicad_drc(routed_src or out_path, opts["drc"], refill_zones=False)
                            drc_summary = summarize_drc_report(drc_report)
                        except RuntimeError:
                            drc_report = {
                                "$schema": "https://schemas.kicad.org/drc.v1.json",
                                "coordinate_units": "mm",
                                "slime_version": VERSION,
                                "source": str(out_path),
                                "violations": [],
                                "unconnected_items": [],
                                "schematic_parity": [],
                            }
                            atomic_write_json(opts["drc"], drc_report)
                elif opts["drc"]:
                    drc_report = {
                        "$schema": "https://schemas.kicad.org/drc.v1.json",
                        "coordinate_units": "mm",
                        "slime_version": VERSION,
                        "source": str(out_path),
                        "violations": [],
                        "unconnected_items": [],
                        "schematic_parity": [],
                    }
                    atomic_write_json(opts["drc"], drc_report)
                    drc_summary = summarize_drc_report(drc_report)

        duration_s = time.monotonic() - t0
        if result is not None:
            status = "COMPLETED" if result.converged else ("CANCELLED" if result.cancelled else "PARTIAL")
        elif pcb_board_stats is not None:
            if pcb_board_stats["cancelled"]:
                status = "CANCELLED"
            elif pcb_board_stats["converged"] and (drc_summary is None or drc_summary.get("clean", True)):
                status = "COMPLETED"
            else:
                status = "PARTIAL"
        else:
            status = "COMPLETED"

        manifest = _result_manifest(
            status=status,
            duration_s=duration_s,
            output_written=output_written,
            output_path=out_path_str,
            result=result,
            drc_summary=drc_summary,
        )
        if pcb_board_stats is not None:
            manifest["board_statistics"] = pcb_board_stats
        if opts["result_json"]:
            atomic_write_json(opts["result_json"], manifest)
        if ndjson:
            _emit_ndjson({"type": "result", **manifest})

        if not output_written:
            return 1
        if opts["strict_exit"]:
            if drc_summary is not None:
                v_cnt = int(drc_summary.get("violation_count", 0))
                u_cnt = int(drc_summary.get("unconnected_count", 0))
                p_cnt = int(drc_summary.get("schematic_parity_count", 0))
            elif result is not None:
                v_cnt = result.remaining_conflicts
                u_cnt = len(result.unrouted_net_failures)
                p_cnt = 0
            elif pcb_board_stats is not None:
                v_cnt = int(pcb_board_stats["remaining_conflicts"])
                u_cnt = int(pcb_board_stats["unrouted_connections"])
                p_cnt = 0
            else:
                v_cnt = u_cnt = p_cnt = 0
            if v_cnt > 0 or u_cnt > 0 or p_cnt > 0:
                return 2
        return 0

    except Exception as exc:
        duration_s = time.monotonic() - t0
        manifest = _result_manifest(
            status="FAILED",
            duration_s=duration_s,
            output_written=output_written,
            output_path=out_path_str,
            result=result,
            drc_summary=drc_summary,
            message=str(exc),
        )
        if opts["result_json"]:
            try:
                atomic_write_json(opts["result_json"], manifest)
            except OSError:
                pass
        if ndjson:
            _emit_ndjson({"type": "error", "message": str(exc)})
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        if in_main_thread and prev_sigint is not None:
            signal.signal(signal.SIGINT, prev_sigint)


if __name__ == "__main__":
    raise SystemExit(main())
