"""Zero-dependency bidirectional UTF-8 NDJSON stdio daemon (Freerouting Daemon Protocol v1)."""
from __future__ import annotations

import base64
import inspect
import io
import json
import logging
import math
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, IO, Optional, Tuple

from slime.compat._board_builder import (
    call_route_inmem,
    make_internal_drc_report,
    stitch_gnd_vias,
    summarize_drc_report,
)
from slime.compat.specctra import (
    apply_sidecar_texts,
    dsn_existing_copper_result,
    dsn_to_extracted_board,
    parse_dsn_text,
    resolve_dsn_route_config,
    write_ses,
)
from slime.compat.srj import (
    merge_retained_srj_traces,
    resolve_srj_route_config,
    result_to_srj_traces,
    srj_to_extracted_board,
    srj_traces_to_inmem_result,
)
from slime.config import MAX_WIRE_FRAME_BYTES, VERSION
from slime.route.config import InMemRouteResult, RouteConfig

PROTOCOL_VERSION = 1
CAPABILITIES = [
    "route",
    "drc",
    "soft_cancel",
    "hard_cancel",
    "routing_scope",
    "ses",
    "srj",
    "schema",
]

_READ_CHUNK_CHARS = 65536


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {token!r}")


def _validate_req_id(req_id: Any) -> Tuple[bool, Any]:
    """Validate JSON request id is None, str, int (not bool), or finite float."""
    if req_id is None:
        return True, None
    if isinstance(req_id, bool):
        return False, None
    if isinstance(req_id, (str, int)):
        return True, req_id
    if isinstance(req_id, float):
        if math.isfinite(req_id):
            return True, req_id
        return False, None
    return False, None


def _decode_inline_blob(blob: Any, *, binary: bool = False) -> bytes | str:
    if isinstance(blob, str):
        return blob.encode("utf-8") if binary else blob
    if not isinstance(blob, dict):
        raise ValueError("Inline payload must be a string or object with content_utf8/content_base64")
    if "content_utf8" in blob and blob["content_utf8"] is not None:
        txt = str(blob["content_utf8"])
        return txt.encode("utf-8") if binary else txt
    if "content_base64" in blob and blob["content_base64"] is not None:
        compact = re.sub(r"\s+", "", str(blob["content_base64"]))
        raw = base64.b64decode(compact, validate=True)
        return raw if binary else raw.decode("utf-8", errors="replace")
    raise ValueError("Inline payload object must contain content_utf8 or content_base64")


def _readline_supports_limit(stream: Any) -> bool:
    """Return True when `stream.readline(limit)` accepts a max-character limit parameter."""
    fn = getattr(stream, "readline", None)
    if fn is None:
        return False
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        # Built-in C methods (e.g. TextIOWrapper.readline, StringIO.readline) accept a limit arg.
        return True
    params = list(sig.parameters.values())
    return any(
        p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
        for p in params
    )


def _configure_stderr_logging() -> None:
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root.addHandler(handler)
    root.setLevel(logging.INFO)


class StdioDaemon:
    """Thread-safe NDJSON stdio worker supporting cooperative cancel and streaming progress."""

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
        self._max_frame_bytes = max(256, int(max_frame_bytes))
        raw_buf = getattr(stdin, "buffer", None) if isinstance(stdin, io.TextIOWrapper) else None
        self._bin_stdin: Optional[IO[bytes]] = raw_buf if (raw_buf is not None and callable(getattr(raw_buf, "readline", None))) else None
        self._bounded_readline = _readline_supports_limit(self._bin_stdin if self._bin_stdin is not None else stdin)
        self._write_lock = threading.Lock()
        self._job_lock = threading.Lock()
        self._active_cancel: Optional[threading.Event] = None
        self._active_hard_cancel: Optional[threading.Event] = None
        self._active_thread: Optional[threading.Thread] = None
        self._active_id: Optional[Any] = None
        self._not_paused = threading.Event()
        self._not_paused.set()

    def _read_bounded_line(self) -> Tuple[Optional[str], bool, Optional[str]]:
        """Read one line enforcing `self._max_frame_bytes` incrementally and guarding UTF-8 decode per frame.

        Returns `(line, oversized, decode_error)` where `line is None` signals EOF.
        """
        if self._bin_stdin is not None:
            buf = bytearray()
            oversized = False
            while True:
                if oversized:
                    chunk = self._bin_stdin.readline(_READ_CHUNK_CHARS)
                    if not chunk or chunk.endswith(b"\n"):
                        return "", True, None
                    continue
                rem_bytes = self._max_frame_bytes - len(buf) + 1
                chunk_cap = min(_READ_CHUNK_CHARS, max(1, rem_bytes))
                chunk = self._bin_stdin.readline(chunk_cap)
                if not chunk:
                    if not buf:
                        return None, False, None
                    break
                buf.extend(chunk)
                if len(buf) > self._max_frame_bytes:
                    buf.clear()
                    oversized = True
                    if chunk.endswith(b"\n"):
                        return "", True, None
                    continue
                if chunk.endswith(b"\n"):
                    break
            try:
                return bytes(buf).decode("utf-8"), False, None
            except UnicodeDecodeError as exc:
                return "", False, f"Invalid UTF-8 frame: {exc}"

        if not self._bounded_readline:
            try:
                raw_line = self._stdin.readline()
            except UnicodeDecodeError as exc:
                return "", False, f"Invalid UTF-8 frame: {exc}"
            if not raw_line:
                return None, False, None
            if isinstance(raw_line, bytes):
                if len(raw_line) > self._max_frame_bytes:
                    return "", True, None
                try:
                    return raw_line.decode("utf-8"), False, None
                except UnicodeDecodeError as exc:
                    return "", False, f"Invalid UTF-8 frame: {exc}"
            if len(raw_line.encode("utf-8")) > self._max_frame_bytes:
                return "", True, None
            return raw_line, False, None

        parts: list[str] = []
        total_bytes = 0
        oversized = False
        while True:
            if oversized:
                # Drain and discard the remainder of an oversized line in bounded chunks.
                try:
                    chunk = self._stdin.readline(_READ_CHUNK_CHARS)
                except UnicodeDecodeError:
                    return "", True, None
                if not chunk or (isinstance(chunk, bytes) and chunk.endswith(b"\n")) or (isinstance(chunk, str) and chunk.endswith("\n")):
                    return "", True, None
                continue
            rem_bytes = self._max_frame_bytes - total_bytes + 1
            chunk_cap = min(_READ_CHUNK_CHARS, max(1, rem_bytes))
            try:
                chunk = self._stdin.readline(chunk_cap)
            except UnicodeDecodeError as exc:
                return "", False, f"Invalid UTF-8 frame: {exc}"
            if not chunk:
                if not parts:
                    return None, False, None
                return "".join(parts), False, None
            if isinstance(chunk, bytes):
                try:
                    chunk = chunk.decode("utf-8")
                except UnicodeDecodeError as exc:
                    return "", False, f"Invalid UTF-8 frame: {exc}"
            total_bytes += len(chunk.encode("utf-8"))
            if total_bytes > self._max_frame_bytes:
                parts.clear()
                oversized = True
                if chunk.endswith("\n"):
                    return "", True, None
                continue
            parts.append(chunk)
            if chunk.endswith("\n"):
                return "".join(parts), False, None

    def _serialize_bounded_error(self, req_id: Any, message: str) -> str:
        ok_id, safe_id = _validate_req_id(req_id)
        candidates = []
        if ok_id and safe_id is not None:
            candidates.append({"type": "error", "id": safe_id, "error": message})
            candidates.append({"type": "error", "id": safe_id, "error": "Response exceeds max_frame_bytes"})
        candidates.append({"type": "error", "error": message})
        candidates.append({"type": "error", "error": "Response exceeds max_frame_bytes"})
        candidates.append({"type": "error"})
        for payload in candidates:
            line = json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n"
            if len(line.encode("utf-8")) <= self._max_frame_bytes:
                return line
        return '{"type":"error"}\n'

    def _send(self, frame: Dict[str, Any]) -> None:
        try:
            line = json.dumps(frame, separators=(",", ":"), allow_nan=False) + "\n"
        except (TypeError, ValueError) as exc:
            line = self._serialize_bounded_error(frame.get("id"), f"Failed to serialize response: {exc}")
        encoded_len = len(line.encode("utf-8"))
        if encoded_len > self._max_frame_bytes:
            line = self._serialize_bounded_error(
                frame.get("id"),
                f"Response frame size {encoded_len} exceeds max_frame_bytes={self._max_frame_bytes}",
            )
        with self._write_lock:
            try:
                self._stdout.write(line)
                self._stdout.flush()
            except (BrokenPipeError, ValueError, OSError):
                pass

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
        if scope is None:
            return cfg
        if not isinstance(scope, dict):
            raise ValueError("routing_scope must be a JSON object")
        data = cfg.to_dict()
        if "include_net_names" in scope and scope["include_net_names"] is not None:
            inc = scope["include_net_names"]
            if not isinstance(inc, list) or not all(isinstance(x, str) for x in inc):
                raise ValueError("routing_scope.include_net_names must be a list of strings")
            if inc:
                data["include_nets"] = list(inc)
        if "ignore_net_names" in scope and scope["ignore_net_names"] is not None:
            ign = scope["ignore_net_names"]
            if not isinstance(ign, list) or not all(isinstance(x, str) for x in ign):
                raise ValueError("routing_scope.ignore_net_names must be a list of strings")
            if ign:
                data["ignore_nets"] = list(set(data.get("ignore_nets") or []) | set(ign))
        if "lock_unscoped_traces" in scope and scope["lock_unscoped_traces"] is not None:
            if not isinstance(scope["lock_unscoped_traces"], bool):
                raise ValueError("routing_scope.lock_unscoped_traces must be a boolean")
            if scope["lock_unscoped_traces"]:
                data["lock_existing_copper"] = True
        return RouteConfig.from_dict(data)

    def _execute_route(
        self,
        req: Dict[str, Any],
        cancel_event: threading.Event,
        hard_cancel_event: threading.Event,
    ) -> None:
        req_id = req.get("id")
        t0 = time.monotonic()
        try:
            raw_options = req.get("options")
            if raw_options is not None and not isinstance(raw_options, dict):
                raise ValueError("options must be a JSON object")
            options: Dict[str, Any] = raw_options if isinstance(raw_options, dict) else {}
            emit_progress = bool(options.get("emit_progress", True))
            emit_checkpoints = bool(options.get("emit_checkpoints", True))
            run_drc = bool(options.get("run_drc", False))
            stitch_gnd = bool(options.get("stitch_gnd", False))
            flip_y = bool(options.get("flip_y", True))
            out_fmt = str(options.get("output_format") or "auto").lower()

            raw_settings = req.get("settings")
            if raw_settings is None:
                raw_settings = req.get("router_settings")
            if raw_settings is not None and not isinstance(raw_settings, dict):
                raise ValueError("settings must be a JSON object")
            cfg = RouteConfig.from_dict(raw_settings) if isinstance(raw_settings, dict) else RouteConfig()
            cfg = self._apply_scope(cfg, req.get("routing_scope"))

            dsn = None
            srj = None
            from_kicad_board = False

            rules_text = str(_decode_inline_blob(req["rules"], binary=False)) if req.get("rules") is not None else None
            dru_text = (
                str(_decode_inline_blob(req["kicad_design_rules"], binary=False))
                if req.get("kicad_design_rules") is not None
                else None
            )
            pro_text = (
                str(_decode_inline_blob(req["kicad_project"], binary=False))
                if req.get("kicad_project") is not None
                else None
            )

            eff_cfg = cfg
            if req.get("design") is not None:
                dsn_text = str(_decode_inline_blob(req["design"], binary=False))
                dsn = parse_dsn_text(dsn_text, flip_y=flip_y)
                apply_sidecar_texts(dsn, kicad_pro_text=pro_text, kicad_dru_text=dru_text, rules_text=rules_text)
                eff_cfg = resolve_dsn_route_config(dsn, cfg)
                eb = dsn_to_extracted_board(dsn, eff_cfg)
            elif req.get("srj") is not None:
                raw_srj = req["srj"]
                if isinstance(raw_srj, dict) and ("bounds" in raw_srj or "connections" in raw_srj):
                    srj = raw_srj
                else:
                    srj = json.loads(
                        str(_decode_inline_blob(raw_srj, binary=False)),
                        parse_constant=_reject_non_finite_constant,
                    )
                eff_cfg = resolve_srj_route_config(srj, cfg)
                eb = srj_to_extracted_board(srj, eff_cfg)
            elif req.get("kicad_board") is not None:
                from_kicad_board = True
                kb_bytes = _decode_inline_blob(req["kicad_board"], binary=True)
                with tempfile.TemporaryDirectory(prefix="slime-daemon-") as tmpdir:
                    bp = Path(tmpdir) / "input.kicad_pcb"
                    bp.write_bytes(kb_bytes if isinstance(kb_bytes, bytes) else kb_bytes.encode("utf-8"))
                    from slime.route.extract import extract_board

                    eb = extract_board(bp, step_um=eff_cfg.step_um)
            else:
                raise ValueError("route request requires one of: design, srj, or kicad_board")

            def on_progress(ev: Dict[str, Any]) -> None:
                while not self._not_paused.is_set() and not cancel_event.is_set():
                    self._not_paused.wait(timeout=0.1)
                if emit_progress:
                    self._send({"type": "progress", "id": req_id, **ev})
                if emit_checkpoints and ev.get("checkpoint"):
                    self._send({"type": "checkpoint", "id": req_id, **ev})

            result = self._route_fn(eb, eff_cfg, on_progress=on_progress, cancel_event=cancel_event)

            hard_cancelled = hard_cancel_event.is_set()
            if stitch_gnd and not hard_cancelled and not result.cancelled:
                stitched = stitch_gnd_vias(eb, result)
                if stitched:
                    result.vias.extend(stitched)

            outputs: Dict[str, Any] = {}
            out_srj_for_drc: Optional[Dict[str, Any]] = None
            if not hard_cancelled and out_fmt != "none":
                if dsn is not None and out_fmt in ("auto", "ses", "both"):
                    outputs["ses_utf8"] = write_ses(dsn, result, flip_y=flip_y)
                if (srj is not None and out_fmt in ("auto", "srj", "both")) or out_fmt == "srj":
                    new_traces = result_to_srj_traces(result)
                    traces = (
                        merge_retained_srj_traces(
                            srj,
                            new_traces,
                            lock_existing_copper=bool(eff_cfg.lock_existing_copper),
                        )
                        if srj is not None
                        else new_traces
                    )
                    outputs["srj_traces"] = traces
                    if srj is not None:
                        out_srj = dict(srj)
                        out_srj["traces"] = traces
                        outputs["simple_route_json"] = out_srj
                        out_srj_for_drc = out_srj
                if (from_kicad_board and out_fmt in ("auto", "json")) or out_fmt == "json":
                    outputs["tracks"] = [
                        {
                            "net": net,
                            "layer": result.route_layers[li] if li < len(result.route_layers) else f"L{li}",
                            "width_mm": w_mm,
                            "start_mm": list(p0),
                            "end_mm": list(p1),
                        }
                        for net, li, w_mm, p0, p1 in result.tracks
                    ]
                    outputs["vias"] = [{"net": net, "x_mm": vx, "y_mm": vy} for net, vx, vy in result.vias]

            drc_report = None
            drc_summary = None
            if run_drc and not hard_cancelled:
                drc_res = result
                if out_srj_for_drc is not None:
                    drc_res = srj_traces_to_inmem_result(out_srj_for_drc, eb)
                    drc_res.unrouted_net_failures = list(result.unrouted_net_failures)
                drc_report = make_internal_drc_report(eb, drc_res, source_name=dsn.name if dsn else "board")
                drc_summary = summarize_drc_report(drc_report)

            # Atomically sample hard_cancel_event and clear active state right before publishing output
            # so an acknowledged hard_cancel NEVER coexists with published copper output.
            with self._job_lock:
                hard_cancelled = hard_cancel_event.is_set()
                if hard_cancelled:
                    outputs = {}
                    drc_report = None
                    drc_summary = None

                if hard_cancelled or result.cancelled:
                    status = "cancelled"
                elif result.converged and not result.unrouted_net_failures:
                    status = "completed"
                else:
                    status = "incomplete"

                if self._active_cancel is cancel_event:
                    self._active_cancel = None
                    self._active_hard_cancel = None
                    self._active_thread = None
                    self._active_id = None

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
                            "converged": False if hard_cancelled else result.converged,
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
            with self._job_lock:
                hard_cancelled = hard_cancel_event.is_set()
                if self._active_cancel is cancel_event:
                    self._active_cancel = None
                    self._active_hard_cancel = None
                    self._active_thread = None
                    self._active_id = None
                if hard_cancelled:
                    self._send(
                        {
                            "type": "result",
                            "id": req_id,
                            "status": "cancelled",
                            "duration_seconds": round(time.monotonic() - t0, 4),
                            "outputs": {},
                            "drc": None,
                            "drc_summary": None,
                            "statistics": {
                                "converged": False,
                                "cancelled": True,
                                "iterations": 0,
                                "remaining_conflicts": 0,
                                "track_count": 0,
                                "via_count": 0,
                                "unrouted_net_failures": [],
                            },
                        }
                    )
                else:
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
                if self._active_cancel is cancel_event:
                    self._active_cancel = None
                    self._active_hard_cancel = None
                    self._active_thread = None
                    self._active_id = None

    def _execute_drc(self, req: Dict[str, Any]) -> None:
        req_id = req.get("id")
        try:
            rules_text = str(_decode_inline_blob(req["rules"], binary=False)) if req.get("rules") is not None else None
            dru_text = (
                str(_decode_inline_blob(req["kicad_design_rules"], binary=False))
                if req.get("kicad_design_rules") is not None
                else None
            )
            pro_text = (
                str(_decode_inline_blob(req["kicad_project"], binary=False))
                if req.get("kicad_project") is not None
                else None
            )
            if req.get("design") is not None:
                dsn = parse_dsn_text(str(_decode_inline_blob(req["design"], binary=False)))
                apply_sidecar_texts(dsn, kicad_pro_text=pro_text, kicad_dru_text=dru_text, rules_text=rules_text)
                eb = dsn_to_extracted_board(dsn)
                existing_res = dsn_existing_copper_result(dsn, eb)
                drc = make_internal_drc_report(eb, existing_res, source_name=dsn.name)
                if not existing_res.tracks and not existing_res.vias:
                    drc["checked_copper"] = False
                    drc["status"] = "unrouted" if drc.get("unconnected_items") else "unsupported"
            elif req.get("srj") is not None:
                raw_srj = req["srj"]
                srj = (
                    raw_srj
                    if isinstance(raw_srj, dict)
                    else json.loads(
                        str(_decode_inline_blob(raw_srj, binary=False)),
                        parse_constant=_reject_non_finite_constant,
                    )
                )
                eb = srj_to_extracted_board(srj)
                existing_res = srj_traces_to_inmem_result(srj, eb)
                drc = make_internal_drc_report(eb, existing_res, source_name="inline.srj.json")
                if not existing_res.tracks and not existing_res.vias:
                    drc["checked_copper"] = False
                    drc["status"] = "unrouted" if drc.get("unconnected_items") else "unsupported"
            elif req.get("kicad_board") is not None:
                kb_bytes = _decode_inline_blob(req["kicad_board"], binary=True)
                with tempfile.TemporaryDirectory(prefix="slime-daemon-drc-") as tmpdir:
                    tmp = Path(tmpdir)
                    bp = tmp / "input.kicad_pcb"
                    bp.write_bytes(kb_bytes if isinstance(kb_bytes, bytes) else kb_bytes.encode("utf-8"))
                    from slime._kicad import run_kicad_drc

                    drc = run_kicad_drc(bp, tmp / "drc.json", refill_zones=False, readonly_verify=True)
            else:
                raise ValueError("drc request requires design, srj, or kicad_board payload")
            summary = summarize_drc_report(drc)
            frame: Dict[str, Any] = {"type": "drc_result", "id": req_id, "drc": drc, "summary": summary}
            if "status" in drc:
                frame["status"] = drc["status"]
            self._send(frame)
        except Exception as exc:
            self._send({"type": "error", "id": req_id, "error": str(exc)})

    def _stop_active_job(self, *, timeout_s: float = 5.0) -> None:
        self._not_paused.set()
        with self._job_lock:
            if self._active_cancel is not None:
                self._active_cancel.set()
            t = self._active_thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout_s)

    def run(self) -> int:
        self._send(self._build_ready_frame())
        try:
            while True:
                raw_line, oversized, decode_err = self._read_bounded_line()
                if raw_line is None:
                    break
                if oversized:
                    self._send({"type": "error", "error": f"Request frame exceeds max_frame_bytes={self._max_frame_bytes}"})
                    continue
                if decode_err is not None:
                    self._send({"type": "error", "error": decode_err})
                    continue
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    req = json.loads(line, parse_constant=_reject_non_finite_constant)
                except (json.JSONDecodeError, RecursionError, ValueError) as exc:
                    self._send({"type": "error", "error": f"Invalid JSON frame: {exc}"})
                    continue
                if not isinstance(req, dict):
                    self._send({"type": "error", "error": "Frame must be a JSON object"})
                    continue

                ok_id, req_id = _validate_req_id(req.get("id"))
                if not ok_id:
                    self._send({"type": "error", "error": "Request id must be a string, integer, finite number, or null"})
                    continue

                cmd = str(req.get("type") or req.get("cmd") or "").lower()

                if cmd == "ping":
                    self._send({"type": "pong", "id": req_id, "timestamp": time.time()})
                elif cmd == "get_schema":
                    self._send(self._build_schema_frame(req_id))
                elif cmd == "pause":
                    self._not_paused.clear()
                    self._send({"type": "ack", "id": req_id, "command": "pause", "paused": True})
                elif cmd == "resume":
                    self._not_paused.set()
                    self._send({"type": "ack", "id": req_id, "command": "resume", "paused": False})
                elif cmd in ("soft_cancel", "hard_cancel"):
                    self._not_paused.set()
                    with self._job_lock:
                        if self._active_cancel is not None:
                            if cmd == "hard_cancel" and self._active_hard_cancel is not None:
                                self._active_hard_cancel.set()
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
                        hard_ev = threading.Event()
                        self._active_cancel = ev
                        self._active_hard_cancel = hard_ev
                        self._active_id = req_id
                        t = threading.Thread(target=self._execute_route, args=(req, ev, hard_ev), daemon=True)
                        self._active_thread = t
                        t.start()
                elif cmd == "shutdown":
                    self._stop_active_job(timeout_s=5.0)
                    self._send({"type": "shutdown_ack", "id": req_id})
                    break
                else:
                    self._send({"type": "error", "id": req_id, "error": f"Unknown daemon command: {cmd!r}"})
        finally:
            self._stop_active_job(timeout_s=2.0)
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
