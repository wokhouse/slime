"""Stdlib `ThreadingHTTPServer` implementing Freerouting REST v1, `tscircuit` SRJ HTTP, and MCP JSON-RPC."""
from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass, field
import datetime
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence
from urllib.parse import parse_qs, urlparse
import uuid
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from slime.compat._board_builder import (
    call_route_inmem,
    make_internal_drc_report,
    summarize_drc_report,
)
from slime.compat.specctra import dsn_to_extracted_board, load_dsn, write_ses
from slime.compat.srj import result_to_srj_traces, srj_to_extracted_board
from slime.config import MAX_WIRE_FRAME_BYTES, VERSION
from slime.route.config import InMemRouteResult, RouteConfig


def _now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _system_status(session_count: int) -> Dict[str, Any]:
    mem_total = 0
    mem_avail = 0
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                mem_total = int(line.split()[1]) * 1024
            elif line.startswith("MemAvailable:"):
                mem_avail = int(line.split()[1]) * 1024
    except OSError:
        pass
    cpu_load = 0.0
    try:
        cpu_load = round(os.getloadavg()[0], 3)
    except (OSError, AttributeError):
        pass
    return {
        "status": "OK",
        "version": VERSION,
        "cpu_load": cpu_load,
        "ram_used": max(0, mem_total - mem_avail),
        "ram_available": mem_avail,
        "storage_available": 0,
        "session_count": session_count,
    }


def build_openapi_spec(base_url: str = "http://127.0.0.1:37864") -> Dict[str, Any]:
    """Return a public OpenAPI 3.0.3 document covering Freerouting v1, SRJ, and MCP endpoints."""
    return {
        "openapi": "3.0.3",
        "info": {
            "title": "Slime Autorouter Compatibility API",
            "version": VERSION,
            "description": "Drop-in Freerouting REST v1, tscircuit SimpleRouteJson HTTP, and MCP JSON-RPC API.",
        },
        "servers": [{"url": base_url}],
        "paths": {
            "/v1/system/status": {"get": {"summary": "System health & capacity"}},
            "/v1/system/environment": {"get": {"summary": "Runtime environment metadata"}},
            "/v1/sessions/create": {"post": {"summary": "Create a routing session"}},
            "/v1/sessions/list": {"get": {"summary": "List sessions"}},
            "/v1/sessions/{sessionId}": {"get": {"summary": "Inspect session"}},
            "/v1/jobs/enqueue": {"post": {"summary": "Enqueue a routing job"}},
            "/v1/jobs/list/{sessionId}": {"get": {"summary": "List jobs for a session"}},
            "/v1/jobs/{jobId}": {"get": {"summary": "Get job status & metadata"}},
            "/v1/jobs/{jobId}/settings": {"post": {"summary": "Update job router settings"}},
            "/v1/jobs/{jobId}/input": {"post": {"summary": "Upload base64 DSN input"}},
            "/v1/jobs/{jobId}/rules": {"post": {"summary": "Upload base64 .rules sidecar"}},
            "/v1/jobs/{jobId}/kicad": {"post": {"summary": "Upload base64 KiCad sidecar (.kicad_dru/.kicad_pro/.kicad_pcb)"}},
            "/v1/jobs/{jobId}/start": {"put": {"summary": "Start a queued job"}},
            "/v1/jobs/{jobId}/cancel": {"put": {"summary": "Cancel a job (retains partial output)"}},
            "/v1/jobs/{jobId}/output": {"get": {"summary": "Download routed SES output payload"}},
            "/v1/jobs/{jobId}/output/stream": {"get": {"summary": "SSE stream for job output"}},
            "/v1/jobs/{jobId}/logs": {"get": {"summary": "Get job log entries"}},
            "/v1/jobs/{jobId}/drc": {"get": {"summary": "Get KiCad DRC v1 JSON report"}},
            "/v1/jobs/{jobId}/drc/summary": {"get": {"summary": "Get compact DRC summary"}},
            "/v1/autoroute": {"post": {"summary": "Synchronous composite DSN->SES autoroute"}},
            "/autorouting/solve": {"post": {"summary": "Synchronous tscircuit SimpleRouteJson solver"}},
            "/autorouting/jobs/create": {"post": {"summary": "Create async tscircuit routing job"}},
            "/autorouting/jobs/get": {"get": {"summary": "Poll async tscircuit job"}},
            "/autorouting/jobs/cancel": {"post": {"summary": "Cancel async tscircuit job"}},
            "/autorouting/jobs/get_output": {"get": {"summary": "Fetch async tscircuit job traces"}},
            "/v1/mcp": {"post": {"summary": "MCP JSON-RPC endpoint"}},
            "/.well-known/agent.json": {"get": {"summary": "A2A Agent Card"}},
        },
    }


def _agent_card(base_url: str) -> Dict[str, Any]:
    return {
        "name": "slime",
        "description": "Biomimetic Physarum PCB floorplanner & multi-layer autorouter",
        "url": base_url,
        "version": VERSION,
        "capabilities": {"streaming": True, "mcp": True, "freerouting_v1": True, "tscircuit_srj": True},
        "skills": [
            {"id": "slime_route", "name": "Autoroute PCB", "description": "Route DSN or SimpleRouteJson boards"},
            {"id": "slime_place", "name": "Floorplan PCB", "description": "Place KiCad boards via Slime"},
            {"id": "slime_drc", "name": "Run DRC", "description": "Produce KiCad DRC v1 JSON report"},
            {"id": "slime_status", "name": "Status", "description": "Report server health and active jobs"},
        ],
    }


_MCP_TOOLS = [
    {
        "name": "slime_route",
        "description": "Autoroute a Specctra DSN or tscircuit SimpleRouteJson board.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "dsn": {"type": "string", "description": "Inline Specctra DSN text"},
                "srj": {"type": "object", "description": "Inline tscircuit SimpleRouteJson object"},
                "settings": {"type": "object", "description": "Optional RouteConfig overrides"},
            },
        },
    },
    {
        "name": "slime_place",
        "description": "Place a KiCad board (requires local pcbnew/slime placement engine).",
        "inputSchema": {
            "type": "object",
            "properties": {"board_path": {"type": "string"}, "out_dir": {"type": "string"}},
            "required": ["board_path", "out_dir"],
        },
    },
    {
        "name": "slime_drc",
        "description": "Run internal offline DRC v1 check against a DSN or SRJ payload.",
        "inputSchema": {
            "type": "object",
            "properties": {"dsn": {"type": "string"}, "srj": {"type": "object"}},
        },
    },
    {
        "name": "slime_status",
        "description": "Return slime server health, version, and session/job counts.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


@dataclass
class _Session:
    id: str
    user_id: str = "local"
    host: str = "slime"
    created_at: str = field(default_factory=_now_iso)
    logs: List[str] = field(default_factory=list)


@dataclass
class _Job:
    id: str
    session_id: str
    name: str
    priority: str = "NORMAL"
    state: str = "QUEUED"  # QUEUED | READY_TO_START | RUNNING | COMPLETED | CANCELLED | FAILED
    stage: str = "IDLE"
    created_at: str = field(default_factory=_now_iso)
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    settings: Dict[str, Any] = field(default_factory=dict)
    input_filename: str = "board.dsn"
    input_bytes: Optional[bytes] = None
    rules_bytes: Optional[bytes] = None
    kicad_sidecars: Dict[str, bytes] = field(default_factory=dict)
    srj_input: Optional[Dict[str, Any]] = None
    output_bytes: Optional[bytes] = None
    output_filename: str = "board.ses"
    output_format: str = "SES"
    output_srj_traces: Optional[List[Dict[str, Any]]] = None
    statistics: Dict[str, Any] = field(default_factory=dict)
    drc: Optional[Dict[str, Any]] = None
    logs: List[str] = field(default_factory=list)
    error: Optional[str] = None
    cancel_event: threading.Event = field(default_factory=threading.Event)

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "session_id": self.session_id,
            "name": self.name,
            "priority": self.priority,
            "state": self.state,
            "stage": self.stage,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "input": self.input_filename,
            "router_settings": dict(self.settings),
            "statistics": dict(self.statistics),
            "error": self.error,
        }


class JobStore:
    """Thread-safe in-memory store for Freerouting v1 sessions/jobs and tscircuit SRJ jobs."""

    def __init__(self, route_fn: Optional[Callable[..., InMemRouteResult]] = None) -> None:
        self._lock = threading.Lock()
        self._sessions: Dict[str, _Session] = {}
        self._jobs: Dict[str, _Job] = {}
        self._route_fn = route_fn or call_route_inmem

    def session_count(self) -> int:
        with self._lock:
            return len(self._sessions)

    def job_count(self) -> int:
        with self._lock:
            return len(self._jobs)

    def create_session(self, host: str = "slime") -> _Session:
        with self._lock:
            sid = str(uuid.uuid4())
            sess = _Session(id=sid, host=host)
            self._sessions[sid] = sess
            return sess

    def list_sessions(self) -> List[str]:
        with self._lock:
            return list(self._sessions.keys())

    def get_session(self, sid: str) -> Optional[_Session]:
        with self._lock:
            return self._sessions.get(sid)

    def enqueue_job(
        self,
        session_id: str,
        name: str = "job",
        priority: str = "NORMAL",
        *,
        srj_input: Optional[Dict[str, Any]] = None,
    ) -> _Job:
        with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = _Session(id=session_id)
            jid = str(uuid.uuid4())
            job = _Job(id=jid, session_id=session_id, name=name, priority=priority, srj_input=srj_input)
            self._jobs[jid] = job
            return job

    def get_job(self, jid: str) -> Optional[_Job]:
        with self._lock:
            return self._jobs.get(jid)

    def list_jobs(self, session_id: str) -> List[_Job]:
        with self._lock:
            if session_id == "all":
                return list(self._jobs.values())
            return [j for j in self._jobs.values() if j.session_id == session_id]

    def _run_job_worker(self, job: _Job) -> None:
        t0 = time.monotonic()
        with self._lock:
            job.state = "RUNNING"
            job.stage = "ROUTING"
            job.started_at = _now_iso()
            job.logs.append(f"[{job.started_at}] job started")

        try:
            cfg = _settings_to_route_config(job.settings)
            if job.srj_input is not None:
                eb = srj_to_extracted_board(job.srj_input, cfg)
                result = self._route_fn(eb, cfg, cancel_event=job.cancel_event)
                traces = result_to_srj_traces(result)
                out_payload = {"output_simple_route_json": {**job.srj_input, "traces": traces}, "output_traces": traces}
                out_bytes = json.dumps(out_payload).encode("utf-8")
                drc = make_internal_drc_report(eb, result, source_name=job.name)
                with self._lock:
                    job.output_srj_traces = traces
                    job.output_bytes = out_bytes
                    job.output_filename = f"{Path(job.name).stem}.routed.json"
                    job.output_format = "SRJ"
                    job.drc = drc
                    job.statistics = {
                        "duration_seconds": round(time.monotonic() - t0, 4),
                        "track_count": len(result.tracks),
                        "via_count": len(result.vias),
                        "iterations": result.iterations,
                        "remaining_conflicts": result.remaining_conflicts,
                        "unrouted_connections": len(result.unrouted_net_failures),
                        "unrouted_net_failures": [f.to_dict() for f in result.unrouted_net_failures],
                        "converged": result.converged,
                        "cancelled": result.cancelled,
                    }
                    job.state = "CANCELLED" if (job.cancel_event.is_set() or result.cancelled) else "COMPLETED"
                    job.stage = "DONE"
                    job.finished_at = _now_iso()
                    job.logs.append(f"[{job.finished_at}] job {job.state.lower()}")
                return

            if not job.input_bytes:
                raise ValueError("No input design uploaded for job")

            with tempfile.TemporaryDirectory(prefix="slime-http-") as tmpdir:
                tmp = Path(tmpdir)
                sidecars: List[Path] = []
                if job.rules_bytes:
                    rp = tmp / "board.rules"
                    rp.write_bytes(job.rules_bytes)
                    sidecars.append(rp)
                for fname, raw in job.kicad_sidecars.items():
                    sp = tmp / Path(fname).name
                    sp.write_bytes(raw)
                    sidecars.append(sp)
                dsn_text = job.input_bytes.decode("utf-8", errors="replace")
                dsn = load_dsn(dsn_text, sidecars=sidecars)
                eb = dsn_to_extracted_board(dsn, cfg)
                result = self._route_fn(eb, cfg, cancel_event=job.cancel_event)
                ses_text = write_ses(dsn, result)
                drc = make_internal_drc_report(eb, result, source_name=job.input_filename)

            with self._lock:
                job.output_bytes = ses_text.encode("utf-8")
                job.output_filename = Path(job.input_filename).with_suffix(".ses").name
                job.output_format = "SES"
                job.drc = drc
                job.statistics = {
                    "duration_seconds": round(time.monotonic() - t0, 4),
                    "track_count": len(result.tracks),
                    "via_count": len(result.vias),
                    "iterations": result.iterations,
                    "remaining_conflicts": result.remaining_conflicts,
                    "unrouted_connections": len(result.unrouted_net_failures),
                    "unrouted_net_failures": [f.to_dict() for f in result.unrouted_net_failures],
                    "converged": result.converged,
                    "cancelled": result.cancelled,
                }
                job.state = "CANCELLED" if (job.cancel_event.is_set() or result.cancelled) else "COMPLETED"
                job.stage = "DONE"
                job.finished_at = _now_iso()
                job.logs.append(f"[{job.finished_at}] job {job.state.lower()}")

        except Exception as exc:
            with self._lock:
                job.state = "FAILED"
                job.stage = "ERROR"
                job.error = str(exc)
                job.finished_at = _now_iso()
                job.logs.append(f"[{job.finished_at}] error: {exc}")

    def start_job(self, jid: str) -> Optional[_Job]:
        with self._lock:
            job = self._jobs.get(jid)
            if job is None:
                return None
            if job.state == "RUNNING":
                return job
            job.state = "READY_TO_START"
            job.cancel_event.clear()
        t = threading.Thread(target=self._run_job_worker, args=(job,), daemon=True)
        t.start()
        return job

    def cancel_job(self, jid: str) -> Optional[_Job]:
        with self._lock:
            job = self._jobs.get(jid)
            if job is None:
                return None
            job.cancel_event.set()
            if job.state in ("QUEUED", "READY_TO_START"):
                job.state = "CANCELLED"
                job.finished_at = _now_iso()
            return job


def _settings_to_route_config(raw: Any) -> RouteConfig:
    if not isinstance(raw, dict) or not raw:
        return RouteConfig()
    # Accept both native RouteConfig keys and nested Freerouting RouterSettings JSON
    overrides: Dict[str, Any] = {}
    if "autorouter" in raw and isinstance(raw["autorouter"], dict):
        ar = raw["autorouter"]
        if ar.get("max_passes") is not None:
            overrides["max_iters"] = int(ar["max_passes"])
        if ar.get("ignore_net_classes"):
            overrides["ignore_net_classes"] = list(ar["ignore_net_classes"])
        if ar.get("item_order_seed") is not None:
            overrides["seed"] = int(ar["item_order_seed"])
    if "scoring" in raw and isinstance(raw["scoring"], dict):
        sc = raw["scoring"]
        if sc.get("via_costs") is not None:
            overrides["via_cost"] = float(sc["via_costs"])
    valid_keys = {k for k in RouteConfig.to_json_schema()["properties"].keys()}
    for k, v in raw.items():
        if k in valid_keys:
            overrides[k] = v
    return RouteConfig.from_dict(overrides)


def make_http_server(
    host: str = "127.0.0.1",
    port: int = 37864,
    *,
    compat: str = "all",
    no_auth: bool = True,
    api_key: Optional[str] = None,
    route_fn: Optional[Callable[..., InMemRouteResult]] = None,
    max_body_bytes: int = MAX_WIRE_FRAME_BYTES,
) -> ThreadingHTTPServer:
    """Create (without blocking) a configured `ThreadingHTTPServer` instance."""
    if compat not in ("all", "freerouting", "tscircuit"):
        raise ValueError(f"Unsupported compat mode: {compat!r}")
    store = JobStore(route_fn=route_fn)
    allow_fr = compat in ("all", "freerouting")
    allow_srj = compat in ("all", "tscircuit")

    class SlimeCompatHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            sys.stderr.write(f"[slime-http] {self.address_string()} - {format % args}\n")

        def _base_url(self) -> str:
            h = self.headers.get("Host") or f"{host}:{self.server.server_address[1]}"
            return f"http://{h}"

        def _send_json(self, code: int, payload: Any) -> None:
            body = json.dumps(payload, allow_nan=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def _send_empty(self, code: int) -> None:
            self.send_response(code)
            self.send_header("Content-Length", "0")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()

        def _read_json(self) -> Optional[Dict[str, Any]]:
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                return {}
            try:
                length = int(raw_len)
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length"})
                return None
            if length < 0 or length > max_body_bytes:
                self._send_json(413, {"error": f"Request body exceeds {max_body_bytes} bytes"})
                return None
            data = self.rfile.read(length) if length > 0 else b"{}"
            try:
                obj = json.loads(data.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": f"Invalid JSON body: {exc}"})
                return None
            if not isinstance(obj, dict):
                self._send_json(400, {"error": "JSON body must be an object"})
                return None
            return obj

        def _check_auth(self, path: str) -> bool:
            if no_auth or not api_key:
                return True
            if (
                path.startswith("/v1/system/")
                or path.startswith("/openapi/")
                or path == "/.well-known/agent.json"
            ):
                return True
            auth = self.headers.get("Authorization", "")
            if auth == f"Bearer {api_key}":
                return True
            self._send_json(401, {"error": "Unauthorized"})
            return False

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, Freerouting-Profile-ID, Freerouting-Environment-Host")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            if not self._check_auth(path):
                return

            if path == "/.well-known/agent.json":
                self._send_json(200, _agent_card(self._base_url()))
                return
            if path == "/openapi/openapi.json":
                self._send_json(200, build_openapi_spec(self._base_url()))
                return

            if allow_fr:
                if path == "/v1/system/status":
                    self._send_json(200, _system_status(store.session_count()))
                    return
                if path == "/v1/system/environment":
                    self._send_json(
                        200,
                        {
                            "slime_version": VERSION,
                            "freerouting_compat": True,
                            "python": sys.version.split()[0],
                            "platform": sys.platform,
                        },
                    )
                    return
                if path == "/v1/sessions/list":
                    self._send_json(200, store.list_sessions())
                    return
                m = re.fullmatch(r"/v1/sessions/([^/]+)", path)
                if m:
                    sess = store.get_session(m.group(1))
                    if not sess:
                        self._send_json(404, {"error": "Session not found"})
                        return
                    self._send_json(200, {"id": sess.id, "user_id": sess.user_id, "host": sess.host, "created_at": sess.created_at})
                    return
                m = re.fullmatch(r"/v1/jobs/list/([^/]+)", path)
                if m:
                    jobs = store.list_jobs(m.group(1))
                    self._send_json(200, [j.to_public_dict() for j in jobs])
                    return
                m = re.fullmatch(r"/v1/jobs/([^/]+)", path)
                if m:
                    job = store.get_job(m.group(1))
                    if not job:
                        self._send_json(404, {"error": "Job not found"})
                        return
                    self._send_json(200, job.to_public_dict())
                    return
                m = re.fullmatch(r"/v1/jobs/([^/]+)/output", path)
                if m:
                    job = store.get_job(m.group(1))
                    if not job:
                        self._send_json(404, {"error": "Job not found"})
                        return
                    if job.output_bytes is None:
                        if job.state in ("FAILED", "CANCELLED"):
                            self._send_json(400, {"error": job.error or f"Job {job.state}"})
                        else:
                            self._send_empty(204)
                        return
                    raw = job.output_bytes
                    payload = {
                        "job_id": job.id,
                        "data": base64.b64encode(raw).decode("ascii"),
                        "size": len(raw),
                        "crc32": zlib.crc32(raw) & 0xFFFFFFFF,
                        "format": job.output_format,
                        "statistics": dict(job.statistics),
                        "filename": job.output_filename,
                        "path": job.output_filename,
                    }
                    code = 202 if job.state == "RUNNING" else 200
                    self._send_json(code, payload)
                    return
                m = re.fullmatch(r"/v1/jobs/([^/]+)/output/stream", path)
                if m:
                    job = store.get_job(m.group(1))
                    if not job:
                        self._send_json(404, {"error": "Job not found"})
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for _ in range(120):
                        if job.output_bytes is not None:
                            raw = job.output_bytes
                            ev = {
                                "job_id": job.id,
                                "data": base64.b64encode(raw).decode("ascii"),
                                "size": len(raw),
                                "crc32": zlib.crc32(raw) & 0xFFFFFFFF,
                                "format": job.output_format,
                                "state": job.state,
                            }
                            self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        if job.state in ("COMPLETED", "CANCELLED", "FAILED"):
                            break
                        time.sleep(0.25)
                    return
                m = re.fullmatch(r"/v1/jobs/([^/]+)/logs", path)
                if m:
                    job = store.get_job(m.group(1))
                    if not job:
                        self._send_json(404, {"error": "Job not found"})
                        return
                    self._send_json(200, list(job.logs))
                    return
                m = re.fullmatch(r"/v1/jobs/([^/]+)/drc", path)
                if m:
                    job = store.get_job(m.group(1))
                    if not job or job.drc is None:
                        self._send_json(404, {"error": "DRC report not available"})
                        return
                    if qs.get("compact", [""])[0].lower() == "true":
                        self._send_json(200, summarize_drc_report(job.drc))
                    else:
                        self._send_json(200, job.drc)
                    return
                m = re.fullmatch(r"/v1/jobs/([^/]+)/drc/summary", path)
                if m:
                    job = store.get_job(m.group(1))
                    if not job or job.drc is None:
                        self._send_json(404, {"error": "DRC report not available"})
                        return
                    self._send_json(200, summarize_drc_report(job.drc))
                    return

            if allow_srj:
                if path == "/autorouting/jobs/get":
                    jid = qs.get("autorouting_job_id", [""])[0]
                    job = store.get_job(jid)
                    if not job:
                        self._send_json(404, {"error": {"message": "Job not found"}})
                        return
                    self._send_json(
                        200,
                        {
                            "autorouting_job": {
                                "autorouting_job_id": job.id,
                                "is_running": job.state in ("READY_TO_START", "RUNNING"),
                                "is_finished": job.state in ("COMPLETED", "CANCELLED", "FAILED"),
                                "has_error": job.state == "FAILED",
                                "error_message": job.error,
                            }
                        },
                    )
                    return
                if path == "/autorouting/jobs/get_output":
                    jid = qs.get("autorouting_job_id", [""])[0]
                    job = store.get_job(jid)
                    if not job:
                        self._send_json(404, {"error": {"message": "Job not found"}})
                        return
                    self._send_json(
                        200,
                        {"autorouting_job_output": {"output_pcb_traces": job.output_srj_traces or []}},
                    )
                    return

            self._send_json(404, {"error": f"Unknown path: {path}"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            if not self._check_auth(path):
                return
            body = self._read_json()
            if body is None:
                return

            if path == "/v1/mcp":
                self._handle_mcp(body)
                return

            if allow_fr:
                if path == "/v1/sessions/create":
                    host_name = str(body.get("host") or self.headers.get("Freerouting-Environment-Host") or "slime")
                    sess = store.create_session(host=host_name)
                    self._send_json(200, {"id": sess.id, "user_id": sess.user_id, "host": sess.host})
                    return
                if path == "/v1/jobs/enqueue":
                    sid = str(body.get("session_id") or "")
                    if not sid:
                        sid = store.create_session().id
                    job = store.enqueue_job(sid, str(body.get("name") or "board"), str(body.get("priority") or "NORMAL"))
                    self._send_json(200, job.to_public_dict())
                    return
                m = re.fullmatch(r"/v1/jobs/([^/]+)/settings", path)
                if m:
                    job = store.get_job(m.group(1))
                    if not job:
                        self._send_json(404, {"error": "Job not found"})
                        return
                    if job.state != "QUEUED":
                        self._send_json(400, {"error": "Job settings can only be updated while QUEUED"})
                        return
                    job.settings.update(body)
                    self._send_json(200, job.to_public_dict())
                    return
                m = re.fullmatch(r"/v1/jobs/([^/]+)/(input|rules|kicad)", path)
                if m:
                    jid, slot = m.group(1), m.group(2)
                    job = store.get_job(jid)
                    if not job:
                        self._send_json(404, {"error": "Job not found"})
                        return
                    try:
                        raw = base64.b64decode(body.get("data", ""), validate=False)
                    except Exception as exc:
                        self._send_json(400, {"error": f"Invalid base64 data: {exc}"})
                        return
                    fname = str(body.get("filename") or f"board.{slot}")
                    if slot == "input":
                        job.input_filename = fname
                        job.input_bytes = raw
                    elif slot == "rules":
                        job.rules_bytes = raw
                    else:
                        job.kicad_sidecars[fname] = raw
                    self._send_json(200, {"job_id": job.id, "filename": fname, "size": len(raw)})
                    return
                if path == "/v1/autoroute":
                    self._handle_sync_autoroute(body)
                    return

            if allow_srj:
                if path == "/autorouting/solve":
                    srj = body.get("input_simple_route_json")
                    if not isinstance(srj, dict):
                        self._send_json(400, {"error": {"message": "input_simple_route_json object required"}})
                        return
                    try:
                        cfg = _settings_to_route_config(body.get("settings") or {})
                        eb = srj_to_extracted_board(srj, cfg)
                        result = store._route_fn(eb, cfg)
                        traces = result_to_srj_traces(result)
                        out_srj = dict(srj)
                        out_srj["traces"] = traces
                        self._send_json(
                            200,
                            {
                                "autorouting_result": {
                                    "output_simple_route_json": out_srj,
                                    "output_traces": traces,
                                }
                            },
                        )
                    except Exception as exc:
                        self._send_json(500, {"error": {"message": str(exc)}})
                    return
                if path == "/autorouting/jobs/create":
                    srj = body.get("input_simple_route_json")
                    if not isinstance(srj, dict):
                        self._send_json(400, {"error": {"message": "input_simple_route_json object required"}})
                        return
                    sess = store.create_session(host="tscircuit")
                    job = store.enqueue_job(sess.id, str(body.get("display_name") or "srj"), srj_input=srj)
                    if body.get("autostart", True):
                        store.start_job(job.id)
                    self._send_json(
                        200,
                        {"autorouting_job": {"autorouting_job_id": job.id, "is_running": job.state != "QUEUED"}},
                    )
                    return
                if path == "/autorouting/jobs/cancel":
                    jid = str(body.get("autorouting_job_id") or "")
                    job = store.cancel_job(jid)
                    if not job:
                        self._send_json(404, {"error": {"message": "Job not found"}})
                        return
                    self._send_json(200, {"autorouting_job": {"autorouting_job_id": job.id, "is_cancelled": True}})
                    return

            self._send_json(404, {"error": f"Unknown path: {path}"})

        def do_PUT(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            if not self._check_auth(path):
                return
            if allow_fr:
                m = re.fullmatch(r"/v1/jobs/([^/]+)/start", path)
                if m:
                    job = store.start_job(m.group(1))
                    if not job:
                        self._send_json(404, {"error": "Job not found"})
                        return
                    self._send_json(200, job.to_public_dict())
                    return
                m = re.fullmatch(r"/v1/jobs/([^/]+)/cancel", path)
                if m:
                    job = store.cancel_job(m.group(1))
                    if not job:
                        self._send_json(404, {"error": "Job not found"})
                        return
                    self._send_json(200, job.to_public_dict())
                    return
            self._send_json(404, {"error": f"Unknown path: {path}"})

        def _handle_sync_autoroute(self, body: Dict[str, Any]) -> None:
            t0 = time.monotonic()
            file_content = body.get("file_content")
            if not isinstance(file_content, str) or not file_content.strip():
                self._send_json(400, {"error": "file_content (Specctra DSN text) is required"})
                return
            try:
                cfg = _settings_to_route_config(body.get("router_settings") or {})
                with tempfile.TemporaryDirectory(prefix="slime-sync-") as tmpdir:
                    sidecars: List[Path] = []
                    if isinstance(body.get("rules_content"), str) and body["rules_content"].strip():
                        rp = Path(tmpdir) / "board.rules"
                        rp.write_text(body["rules_content"], encoding="utf-8")
                        sidecars.append(rp)
                    dsn = load_dsn(file_content, sidecars=sidecars)
                    eb = dsn_to_extracted_board(dsn, cfg)
                    result = store._route_fn(eb, cfg)
                    ses_text = write_ses(dsn, result)
                    drc = make_internal_drc_report(eb, result, source_name=dsn.name)
                    drc_sum = summarize_drc_report(drc)
                sess = store.create_session(host="autoroute")
                job = store.enqueue_job(sess.id, dsn.name)
                req_formats = {str(x).upper() for x in (body.get("output_formats") or ["SES"])}
                outputs: Dict[str, Any] = {}
                if "SES" in req_formats:
                    outputs["SES"] = ses_text
                if "DRC_JSON" in req_formats:
                    outputs["DRC_JSON"] = drc
                if "DRC_SUMMARY" in req_formats:
                    outputs["DRC_SUMMARY"] = drc_sum
                self._send_json(
                    200,
                    {
                        "job_id": job.id,
                        "session_id": sess.id,
                        "status": "COMPLETED" if result.converged else "PARTIAL",
                        "duration_seconds": round(time.monotonic() - t0, 4),
                        "unrouted_connections": len(result.unrouted_net_failures),
                        "clearance_violations": drc_sum["violation_count"],
                        "outputs": outputs,
                        "drc_summary": drc_sum,
                        "unrouted_net_failures": [f.to_dict() for f in result.unrouted_net_failures],
                        "message": "routed by slime",
                    },
                )
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

        def _handle_mcp(self, body: Dict[str, Any]) -> None:
            rpc_id = body.get("id")
            method = str(body.get("method") or "")
            raw_params = body.get("params")
            params: Dict[str, Any] = raw_params if isinstance(raw_params, dict) else {}

            def _ok(result_obj: Any) -> None:
                self._send_json(200, {"jsonrpc": "2.0", "id": rpc_id, "result": result_obj})

            def _err(code: int, message: str) -> None:
                self._send_json(200, {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": code, "message": message}})

            if method == "initialize":
                _ok(
                    {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "slime", "version": VERSION},
                    }
                )
                return
            if method == "tools/list":
                _ok({"tools": _MCP_TOOLS})
                return
            if method == "tools/call":
                name = str(params.get("name") or "")
                raw_args = params.get("arguments")
                args: Dict[str, Any] = raw_args if isinstance(raw_args, dict) else {}
                try:
                    if name == "slime_status":
                        res = {**_system_status(store.session_count()), "job_count": store.job_count()}
                    elif name == "slime_route":
                        cfg = _settings_to_route_config(args.get("settings") or {})
                        if args.get("dsn"):
                            dsn = load_dsn(str(args["dsn"]))
                            eb = dsn_to_extracted_board(dsn, cfg)
                            rr = store._route_fn(eb, cfg)
                            res = {"ses": write_ses(dsn, rr), "converged": rr.converged, "tracks": len(rr.tracks), "vias": len(rr.vias)}
                        elif args.get("srj"):
                            eb = srj_to_extracted_board(args["srj"], cfg)
                            rr = store._route_fn(eb, cfg)
                            res = {"output_traces": result_to_srj_traces(rr), "converged": rr.converged}
                        else:
                            raise ValueError("slime_route requires `dsn` or `srj`")
                    elif name == "slime_drc":
                        if args.get("dsn"):
                            dsn = load_dsn(str(args["dsn"]))
                            eb = dsn_to_extracted_board(dsn)
                        elif args.get("srj"):
                            eb = srj_to_extracted_board(args["srj"])
                        else:
                            raise ValueError("slime_drc requires `dsn` or `srj`")
                        empty = InMemRouteResult([], [], list(eb.route_layers), eb.via_od_um / 1000.0, eb.via_drill_um / 1000.0, True, False, 0, 0)
                        res = make_internal_drc_report(eb, empty)
                    elif name == "slime_place":
                        from slime.pipeline import plan_board

                        art = plan_board(args["board_path"], out_dir=args["out_dir"])
                        res = {
                            "ok": bool(art.report.get("ok", False)) if isinstance(art.report, dict) else False,
                            "out_dir": str(args["out_dir"]),
                        }
                    else:
                        _err(-32601, f"Unknown tool: {name}")
                        return
                    _ok({"content": [{"type": "text", "text": json.dumps(res)}]})
                except Exception as exc:
                    _ok({"content": [{"type": "text", "text": json.dumps({"error": str(exc)})}], "isError": True})
                return

            _err(-32601, f"Unsupported MCP method: {method}")

    return ThreadingHTTPServer((host, port), SlimeCompatHandler)


def serve(
    host: str = "127.0.0.1",
    port: int = 37864,
    *,
    compat: str = "all",
    no_auth: bool = True,
    api_key: Optional[str] = None,
) -> None:
    """Start the blocking HTTP compatibility server."""
    srv = make_http_server(host=host, port=port, compat=compat, no_auth=no_auth, api_key=api_key)
    print(f"slime HTTP server v{VERSION} listening on http://{host}:{port} (compat={compat})", file=sys.stderr)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="slime-serve", description="Slime HTTP compatibility server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=37864, help="Bind port (default: 37864)")
    parser.add_argument("--compat", choices=("all", "freerouting", "tscircuit"), default="all")
    parser.add_argument("--no-auth", action="store_true", default=False, help="Disable Bearer token auth")
    parser.add_argument("--api-key", default=os.environ.get("SLIME_API_KEY"), help="Optional Bearer API key")
    args = parser.parse_args(argv)
    serve(host=args.host, port=args.port, compat=args.compat, no_auth=args.no_auth or not args.api_key, api_key=args.api_key)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
