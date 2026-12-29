"""Zero-dependency bidirectional UTF-8 NDJSON stdio daemon (Freerouting Daemon Protocol v1)."""
from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, IO, Optional

from slime.compat._board_builder import (
    call_route_inmem,
    make_internal_drc_report,
    summarize_drc_report,
)
from slime.compat.specctra import dsn_to_extracted_board, load_dsn, write_ses
from slime.compat.srj import result_to_srj_traces, srj_to_extracted_board
from slime.config import MAX_WIRE_FRAME_BYTES, VERSION
from slime.route.config import InMemRouteResult, RouteConfig

PROTOCOL_VERSION = 1
CAPABILITIES = [
    "route",
    "drc",
    "soft_cancel",
    "hard_cancel",
    "checkpoints",
    "routing_scope",
    "ses",
    "srj",
    "schema",
]


def _decode_inline_blob(blob: Any, *, binary: bool = False) -> bytes | str:
    if isinstance(blob, str):
        return blob.encode("utf-8") if binary else blob
    if not isinstance(blob, dict):
        raise ValueError("Inline payload must be a string or object with content_utf8/content_base64")
    if "content_utf8" in blob and blob["content_utf8"] is not None:
        txt = str(blob["content_utf8"])
        return txt.encode("utf-8") if binary else txt
    if "content_base64" in blob and blob["content_base64"] is not None:
        raw = base64.b64decode(blob["content_base64"])
        return raw if binary else raw.decode("utf-8", errors="replace")
    raise ValueError("Inline payload object must contain content_utf8 or content_base64")


def _configure_stderr_logging() -> None:
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root.addHandler(handler)
    root.setLevel(logging.INFO)


class StdioDaemon:
    """Thread-safe NDJSON stdio worker supporting cooperative cancel and streaming progress/checkpoints."""

    def __init__(
        self,
        stdin: IO[str],
        stdout: IO[str],
        *,
        route_fn: Optional[Callable[..., InMemRouteResult]] = None,
        max_frame_bytes: int = MAX_WIRE_FRAME_BYTES,
    ) -> None:
        self._stdin = stdin
        self._stdout = stdout
        self._route_fn = route_fn or call_route_inmem
        self._max_frame_bytes = int(max_frame_bytes)
        self._write_lock = threading.Lock()
        self._job_lock = threading.Lock()
        self._active_cancel: Optional[threading.Event] = None
        self._active_hard_cancel = False
        self._active_thread: Optional[threading.Thread] = None
        self._active_id: Optional[Any] = None
        self._paused = False

    def _send(self, frame: Dict[str, Any]) -> None:
        line = json.dumps(frame, separators=(",", ":"), allow_nan=False) + "\n"
        encoded_len = len(line.encode("utf-8"))
        if encoded_len > self._max_frame_bytes:
            line = json.dumps(
                {
                    "type": "error",
                    "id": frame.get("id"),
                    "error": f"Response frame size {encoded_len} exceeds max_frame_bytes={self._max_frame_bytes}",
                },
                separators=(",", ":"),
            ) + "\n"
        with self._write_lock:
            self._stdout.write(line)
            self._stdout.flush()

    def _build_ready_frame(self) -> Dict[str, Any]:
        return {
            "type": "ready",
            "protocol_version": PROTOCOL_VERSION,
            "slime_version": VERSION,
            "freerouting_version": VERSION,
            "transport": "stdio",
            "capabilities": list(CAPABILITIES),
        }

    def _build_schema_frame(self, req_id: Any) -> Dict[str, Any]:
        return {
            "type": "schema",
            "id": req_id,
            "protocol_version": PROTOCOL_VERSION,
            "capabilities": list(CAPABILITIES),
            "route_config_schema": RouteConfig.to_json_schema(),
            "commands": [
                "ping",
                "get_schema",
                "route",
                "drc",
                "pause",
                "resume",
                "soft_cancel",
                "hard_cancel",
                "shutdown",
            ],
        }

    def _apply_scope(self, cfg: RouteConfig, scope: Any) -> RouteConfig:
        if not isinstance(scope, dict):
            return cfg
        data = cfg.to_dict()
        if scope.get("include_net_names"):
            data["include_nets"] = list(scope["include_net_names"])
        if scope.get("ignore_net_names"):
            data["ignore_nets"] = list(set(data.get("ignore_nets") or []) | set(scope["ignore_net_names"]))
        if scope.get("lock_unscoped_traces"):
            data["lock_existing_copper"] = True
        return RouteConfig.from_dict(data)

    def _execute_route(self, req: Dict[str, Any], cancel_event: threading.Event) -> None:
        req_id = req.get("id")
        options = req.get("options") if isinstance(req.get("options"), dict) else {}
        emit_progress = bool(options.get("emit_progress", True))
        emit_checkpoints = bool(options.get("emit_checkpoints", True))
        run_drc = bool(options.get("run_drc", False))
        out_fmt = str(options.get("output_format") or "auto").lower()

        raw_settings = req.get("settings") or req.get("router_settings")
        cfg = RouteConfig.from_dict(raw_settings) if isinstance(raw_settings, dict) else RouteConfig()
        cfg = self._apply_scope(cfg, req.get("routing_scope"))

        t0 = time.monotonic()
        try:
            dsn = None
            srj = None
            sidecar_paths = []
            with tempfile.TemporaryDirectory(prefix="slime-daemon-") as tmpdir:
                tmp = Path(tmpdir)
                if req.get("rules") is not None:
                    rp = tmp / "input.rules"
                    rp.write_text(str(_decode_inline_blob(req["rules"], binary=False)), encoding="utf-8")
                    sidecar_paths.append(rp)
                if req.get("kicad_design_rules") is not None:
                    dp = tmp / "input.kicad_dru"
                    dp.write_text(str(_decode_inline_blob(req["kicad_design_rules"], binary=False)), encoding="utf-8")
                    sidecar_paths.append(dp)
                if req.get("kicad_project") is not None:
                    pp = tmp / "input.kicad_pro"
                    pp.write_text(str(_decode_inline_blob(req["kicad_project"], binary=False)), encoding="utf-8")
                    sidecar_paths.append(pp)

                if req.get("design") is not None:
                    dsn_text = str(_decode_inline_blob(req["design"], binary=False))
                    dsn = load_dsn(dsn_text, sidecars=sidecar_paths)
                    eb = dsn_to_extracted_board(dsn, cfg)
                elif req.get("srj") is not None:
                    raw_srj = req["srj"]
                    if isinstance(raw_srj, dict) and ("bounds" in raw_srj or "connections" in raw_srj):
                        srj = raw_srj
                    else:
                        srj = json.loads(str(_decode_inline_blob(raw_srj, binary=False)))
                    eb = srj_to_extracted_board(srj, cfg)
                elif req.get("kicad_board") is not None:
                    kb_bytes = _decode_inline_blob(req["kicad_board"], binary=True)
                    bp = tmp / "input.kicad_pcb"
                    bp.write_bytes(kb_bytes if isinstance(kb_bytes, bytes) else kb_bytes.encode("utf-8"))
                    from slime.route.extract import extract_board

                    eb = extract_board(bp, step_um=cfg.step_um)
                else:
                    raise ValueError("route request requires one of: design, srj, or kicad_board")

                def on_progress(ev: Dict[str, Any]) -> None:
                    if emit_progress:
                        self._send({"type": "progress", "id": req_id, **ev})
                    if emit_checkpoints and ev.get("checkpoint"):
                        self._send({"type": "checkpoint", "id": req_id, **ev})

                result = self._route_fn(eb, cfg, on_progress=on_progress, cancel_event=cancel_event)

            with self._job_lock:
                hard_cancelled = self._active_hard_cancel

            outputs: Dict[str, Any] = {}
            if not hard_cancelled and out_fmt != "none":
                if dsn is not None and out_fmt in ("auto", "ses", "both"):
                    outputs["ses_utf8"] = write_ses(dsn, result)
                if (srj is not None and out_fmt in ("auto", "srj", "both")) or out_fmt == "srj":
                    traces = result_to_srj_traces(result)
                    outputs["srj_traces"] = traces
                    if srj is not None:
                        out_srj = dict(srj)
                        out_srj["traces"] = traces
                        outputs["simple_route_json"] = out_srj

            drc_report = None
            drc_summary = None
            if run_drc and not hard_cancelled:
                drc_report = make_internal_drc_report(eb, result, source_name=dsn.name if dsn else "board")
                drc_summary = summarize_drc_report(drc_report)

            if hard_cancelled:
                status = "cancelled"
            elif result.cancelled:
                status = "cancelled"
            elif result.converged and not result.unrouted_net_failures:
                status = "completed"
            else:
                status = "incomplete"

            self._send(
                {
                    "type": "result",
                    "id": req_id,
                    "status": status,
                    "duration_seconds": round(time.monotonic() - t0, 4),
                    "outputs": outputs,
                    "drc": drc_report,
                    "drc_summary": drc_summary,
                    "statistics": {
                        "converged": result.converged,
                        "cancelled": result.cancelled or hard_cancelled,
                        "iterations": result.iterations,
                        "remaining_conflicts": result.remaining_conflicts,
                        "track_count": 0 if hard_cancelled else len(result.tracks),
                        "via_count": 0 if hard_cancelled else len(result.vias),
                        "unrouted_net_failures": [f.to_dict() for f in result.unrouted_net_failures],
                    },
                }
            )
        except Exception as exc:
            self._send(
                {
                    "type": "result",
                    "id": req_id,
                    "status": "failed",
                    "duration_seconds": round(time.monotonic() - t0, 4),
                    "error": str(exc),
                    "outputs": {},
                }
            )
        finally:
            with self._job_lock:
                self._active_cancel = None
                self._active_hard_cancel = False
                self._active_thread = None
                self._active_id = None

    def _execute_drc(self, req: Dict[str, Any]) -> None:
        req_id = req.get("id")
        try:
            if req.get("design") is not None:
                dsn = load_dsn(str(_decode_inline_blob(req["design"], binary=False)))
                eb = dsn_to_extracted_board(dsn)
                empty_res = InMemRouteResult(
                    tracks=[],
                    vias=[],
                    route_layers=list(eb.route_layers),
                    via_od_mm=eb.via_od_um / 1000.0,
                    via_drill_mm=eb.via_drill_um / 1000.0,
                    converged=True,
                    cancelled=False,
                    iterations=0,
                    remaining_conflicts=0,
                )
                drc = make_internal_drc_report(eb, empty_res, source_name=dsn.name)
            elif req.get("srj") is not None:
                raw_srj = req["srj"]
                srj = raw_srj if isinstance(raw_srj, dict) else json.loads(str(_decode_inline_blob(raw_srj, binary=False)))
                eb = srj_to_extracted_board(srj)
                empty_res = InMemRouteResult(
                    tracks=[],
                    vias=[],
                    route_layers=list(eb.route_layers),
                    via_od_mm=eb.via_od_um / 1000.0,
                    via_drill_mm=eb.via_drill_um / 1000.0,
                    converged=True,
                    cancelled=False,
                    iterations=0,
                    remaining_conflicts=0,
                )
                drc = make_internal_drc_report(eb, empty_res, source_name="inline.srj.json")
            else:
                raise ValueError("drc request requires design or srj payload")
            self._send({"type": "drc_result", "id": req_id, "drc": drc, "summary": summarize_drc_report(drc)})
        except Exception as exc:
            self._send({"type": "error", "id": req_id, "error": str(exc)})

    def run(self) -> int:
        self._send(self._build_ready_frame())
        while True:
            raw_line = self._stdin.readline()
            if not raw_line:
                break
            if len(raw_line.encode("utf-8")) > self._max_frame_bytes:
                self._send({"type": "error", "error": f"Request frame exceeds max_frame_bytes={self._max_frame_bytes}"})
                continue
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as exc:
                self._send({"type": "error", "error": f"Invalid JSON frame: {exc}"})
                continue
            if not isinstance(req, dict):
                self._send({"type": "error", "error": "Frame must be a JSON object"})
                continue

            cmd = str(req.get("type") or req.get("cmd") or "").lower()
            req_id = req.get("id")

            if cmd == "ping":
                self._send({"type": "pong", "id": req_id, "timestamp": time.time()})
            elif cmd == "get_schema":
                self._send(self._build_schema_frame(req_id))
            elif cmd == "pause":
                self._paused = True
                self._send({"type": "ack", "id": req_id, "command": "pause", "paused": True})
            elif cmd == "resume":
                self._paused = False
                self._send({"type": "ack", "id": req_id, "command": "resume", "paused": False})
            elif cmd in ("soft_cancel", "hard_cancel"):
                with self._job_lock:
                    if self._active_cancel is not None:
                        if cmd == "hard_cancel":
                            self._active_hard_cancel = True
                        self._active_cancel.set()
                        active_id = self._active_id
                    else:
                        active_id = None
                self._send({"type": "ack", "id": req_id, "command": cmd, "target_id": active_id})
            elif cmd == "drc":
                self._execute_drc(req)
            elif cmd == "route":
                with self._job_lock:
                    if self._active_thread is not None and self._active_thread.is_alive():
                        self._send({"type": "error", "id": req_id, "error": "A route job is already active"})
                        continue
                    ev = threading.Event()
                    self._active_cancel = ev
                    self._active_hard_cancel = False
                    self._active_id = req_id
                    t = threading.Thread(target=self._execute_route, args=(req, ev), daemon=True)
                    self._active_thread = t
                    t.start()
            elif cmd == "shutdown":
                with self._job_lock:
                    if self._active_cancel is not None:
                        self._active_cancel.set()
                    t = self._active_thread
                if t is not None and t.is_alive():
                    t.join(timeout=2.0)
                self._send({"type": "shutdown_ack", "id": req_id})
                break
            else:
                self._send({"type": "error", "id": req_id, "error": f"Unknown daemon command: {cmd!r}"})
        return 0


def run_stdio_daemon(
    *,
    route_fn: Optional[Callable[..., InMemRouteResult]] = None,
    max_frame_bytes: int = MAX_WIRE_FRAME_BYTES,
) -> int:
    """Run the bidirectional NDJSON stdio daemon (redirecting logs to stderr)."""
    _configure_stderr_logging()
    daemon = StdioDaemon(sys.stdin, sys.stdout, route_fn=route_fn, max_frame_bytes=max_frame_bytes)
    return daemon.run()


if __name__ == "__main__":
    raise SystemExit(run_stdio_daemon())
