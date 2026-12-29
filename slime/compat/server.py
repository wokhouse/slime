"""Stdlib `ThreadingHTTPServer` implementing Freerouting REST v1, `tscircuit` SRJ HTTP, and MCP JSON-RPC."""
from __future__ import annotations

import argparse
import base64
from collections import OrderedDict
from dataclasses import dataclass, field
import datetime
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import parse_qs, urlparse
import uuid
import zlib

from slime.compat._board_builder import (
    call_route_inmem,
    make_internal_drc_report,
    stitch_gnd_vias,
    summarize_drc_report,
)
from slime.compat.specctra import dsn_to_extracted_board, load_dsn, write_ses
from slime.compat.srj import result_to_srj_traces, srj_to_extracted_board
from slime.config import MAX_WIRE_FRAME_BYTES, VERSION
from slime.route.config import InMemRouteResult, RouteConfig

DEFAULT_MAX_SESSIONS = 256
DEFAULT_MAX_JOBS = 256
DEFAULT_MAX_STORE_BYTES = 256 * 1024 * 1024
DEFAULT_MAX_CONCURRENT_JOBS = 4
_TERMINAL_STATES = frozenset({"COMPLETED", "CANCELLED", "FAILED"})
_ACTIVE_STATES = frozenset({"READY_TO_START", "RUNNING"})
_SAFE_HOST_RE = re.compile(r"^[A-Za-z0-9.\-:\[\]]+$")


def _now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _sanitize_filename(raw: Any, fallback: str) -> str:
    name = Path(str(raw or "")).name.strip()
    if not name or name in (".", "..") or any(ord(ch) < 32 for ch in name):
        return fallback
    return name


def _decode_base64_strict(raw: Any) -> bytes:
    if not isinstance(raw, str):
        raise ValueError("base64 payload must be a string")
    compact = re.sub(r"\s+", "", raw)
    return base64.b64decode(compact, validate=True)


def _system_status(session_count: int, active_jobs: int = 0) -> Dict[str, Any]:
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
        "active_jobs": active_jobs,
    }


def _op(
    summary: str,
    *,
    path_params: Sequence[str] = (),
    query_params: Sequence[str] = (),
    has_body: bool = False,
    responses: Optional[Dict[str, str]] = None,
    public: bool = False,
) -> Dict[str, Any]:
    op: Dict[str, Any] = {"summary": summary}
    params: List[Dict[str, Any]] = []
    for name in path_params:
        params.append({"name": name, "in": "path", "required": True, "schema": {"type": "string"}})
    for name in query_params:
        params.append({"name": name, "in": "query", "required": False, "schema": {"type": "string"}})
    if params:
        op["parameters"] = params
    if has_body:
        op["requestBody"] = {
            "required": True,
            "content": {"application/json": {"schema": {"type": "object"}}},
        }
    resp_map = responses or {"200": "Success"}
    op["responses"] = {code: {"description": desc} for code, desc in resp_map.items()}
    if public:
        op["security"] = []
    return op


def build_openapi_spec(base_url: str = "http://127.0.0.1:37864") -> Dict[str, Any]:
    """Return a valid OpenAPI 3.0.3 document covering Freerouting v1, SRJ, and MCP endpoints."""
    return {
        "openapi": "3.0.3",
        "info": {
            "title": "Slime Autorouter Compatibility API",
            "version": VERSION,
            "description": "Drop-in Freerouting REST v1, tscircuit SimpleRouteJson HTTP, and MCP JSON-RPC API.",
        },
        "servers": [{"url": base_url}],
        "components": {
            "securitySchemes": {
                "bearerAuth": {
                    "type": "http",
                    "scheme": "bearer",
                }
            }
        },
        "security": [{"bearerAuth": []}],
        "paths": {
            "/v1/system/status": {"get": _op("System health & capacity", public=True)},
            "/v1/system/environment": {"get": _op("Runtime environment metadata", public=True)},
            "/v1/sessions/create": {"post": _op("Create a routing session", has_body=True)},
            "/v1/sessions/list": {"get": _op("List sessions")},
            "/v1/sessions/{sessionId}": {
                "get": _op("Inspect session", path_params=("sessionId",), responses={"200": "Session", "404": "Not found"})
            },
            "/v1/jobs/enqueue": {"post": _op("Enqueue a routing job", has_body=True)},
            "/v1/jobs/list/{sessionId}": {"get": _op("List jobs for a session", path_params=("sessionId",))},
            "/v1/jobs/{jobId}": {
                "get": _op("Get job status & metadata", path_params=("jobId",), responses={"200": "Job", "404": "Not found"})
            },
            "/v1/jobs/{jobId}/settings": {
                "post": _op(
                    "Update job router settings",
                    path_params=("jobId",),
                    has_body=True,
                    responses={"200": "Updated", "400": "Job not QUEUED", "404": "Not found"},
                )
            },
            "/v1/jobs/{jobId}/input": {
                "post": _op(
                    "Upload base64 DSN input",
                    path_params=("jobId",),
                    has_body=True,
                    responses={"200": "Uploaded", "400": "Invalid payload", "404": "Not found"},
                )
            },
            "/v1/jobs/{jobId}/rules": {
                "post": _op(
                    "Upload base64 .rules sidecar",
                    path_params=("jobId",),
                    has_body=True,
                    responses={"200": "Uploaded", "400": "Invalid payload", "404": "Not found"},
                )
            },
            "/v1/jobs/{jobId}/kicad": {
                "post": _op(
                    "Upload base64 KiCad sidecar (.kicad_dru/.kicad_pro/.kicad_pcb)",
                    path_params=("jobId",),
                    has_body=True,
                    responses={"200": "Uploaded", "400": "Invalid payload", "404": "Not found"},
                )
            },
            "/v1/jobs/{jobId}/start": {
                "put": _op("Start a queued job", path_params=("jobId",), responses={"200": "Started", "404": "Not found"})
            },
            "/v1/jobs/{jobId}/cancel": {
                "put": _op(
                    "Cancel a job (retains partial output)",
                    path_params=("jobId",),
                    responses={"200": "Cancelled", "404": "Not found"},
                )
            },
            "/v1/jobs/{jobId}/output": {
                "get": _op(
                    "Download routed SES/SRJ output payload",
                    path_params=("jobId",),
                    responses={"200": "Final output", "202": "Partial output", "204": "Pending", "404": "Not found"},
                )
            },
            "/v1/jobs/{jobId}/output/stream": {
                "get": _op(
                    "SSE stream for job output and status updates",
                    path_params=("jobId",),
                    responses={"200": "text/event-stream", "404": "Not found"},
                )
            },
            "/v1/jobs/{jobId}/logs": {
                "get": _op("Get job log entries", path_params=("jobId",), responses={"200": "Logs", "404": "Not found"})
            },
            "/v1/jobs/{jobId}/drc": {
                "get": _op(
                    "Get KiCad DRC v1 JSON report",
                    path_params=("jobId",),
                    query_params=("compact",),
                    responses={"200": "DRC report", "404": "Not available"},
                )
            },
            "/v1/jobs/{jobId}/drc/summary": {
                "get": _op(
                    "Get compact DRC summary",
                    path_params=("jobId",),
                    responses={"200": "DRC summary", "404": "Not available"},
                )
            },
            "/v1/autoroute": {"post": _op("Synchronous composite DSN->SES autoroute", has_body=True)},
            "/autorouting/solve": {"post": _op("Synchronous tscircuit SimpleRouteJson solver", has_body=True)},
            "/autorouting/jobs/create": {"post": _op("Create async tscircuit routing job", has_body=True)},
            "/autorouting/jobs/get": {
                "get": _op("Poll async tscircuit job", query_params=("autorouting_job_id",), responses={"200": "Job", "404": "Not found"})
            },
            "/autorouting/jobs/cancel": {"post": _op("Cancel async tscircuit job", has_body=True)},
            "/autorouting/jobs/get_output": {
                "get": _op(
                    "Fetch async tscircuit job traces",
                    query_params=("autorouting_job_id",),
                    responses={"200": "Traces", "404": "Not found"},
                )
            },
            "/v1/mcp": {"post": _op("MCP JSON-RPC endpoint", has_body=True)},
            "/.well-known/agent.json": {"get": _op("A2A Agent Card", public=True)},
            "/openapi/openapi.json": {"get": _op("OpenAPI 3.0.3 specification", public=True)},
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
            {"id": "slime_route", "name": "Autoroute PCB", "description": "Route DSN, SimpleRouteJson, or KiCad boards"},
            {"id": "slime_place", "name": "Floorplan PCB", "description": "Place KiCad boards via Slime"},
            {"id": "slime_build", "name": "End-to-End PCB Build", "description": "Place, route, self-heal, and DRC a KiCad board"},
            {"id": "slime_drc", "name": "Run DRC", "description": "Produce KiCad DRC v1 JSON report"},
            {"id": "slime_audit", "name": "Audit Routed PCB", "description": "Audit DRC, connectivity, and octilinear geometry"},
            {"id": "slime_status", "name": "Status", "description": "Report server health and active jobs"},
        ],
    }


_MCP_TOOLS = [
    {
        "name": "slime_route",
        "description": "Autoroute a Specctra DSN, tscircuit SimpleRouteJson, or local KiCad `.kicad_pcb` board.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "dsn": {"type": "string", "description": "Inline Specctra DSN text"},
                "rules": {"type": "string", "description": "Optional inline Specctra .rules text"},
                "kicad_pro": {"type": "string", "description": "Optional inline .kicad_pro JSON text"},
                "kicad_dru": {"type": "string", "description": "Optional inline .kicad_dru text"},
                "srj": {"type": "object", "description": "Inline tscircuit SimpleRouteJson object"},
                "board_path": {"type": "string", "description": "Optional local .kicad_pcb path"},
                "out_dir": {"type": "string", "description": "Output directory when routing board_path"},
                "stitch_gnd": {"type": "boolean", "description": "Optional post-route GND stitching vias"},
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
        "name": "slime_build",
        "description": "Hands-off end-to-end KiCad board completion (auto floorplan -> route -> self-heal -> silk -> DRC -> audit).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "board_path": {"type": "string", "description": "Input .kicad_pcb path"},
                "out_dir": {"type": "string", "description": "Output directory"},
                "place": {"type": "string", "enum": ["auto", "on", "off"], "description": "Placement mode (default: auto)"},
                "skip_place": {"type": "boolean", "description": "Alias for place='off'"},
                "silk": {"type": "boolean", "description": "Author automated horizontal silkscreen + Pin-1 dots (default: true)"},
                "settings": {"type": "object", "description": "Optional RouteConfig overrides"},
            },
            "required": ["board_path", "out_dir"],
        },
    },
    {
        "name": "slime_drc",
        "description": "Run DRC v1 check against a DSN, SRJ payload, or local `.kicad_pcb` file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "dsn": {"type": "string"},
                "srj": {"type": "object"},
                "board_path": {"type": "string"},
            },
        },
    },
    {
        "name": "slime_audit",
        "description": "Audit a routed `.kicad_pcb` (DRC summary, octilinearity, return-path locality, ground continuity, DFM).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "board_path": {"type": "string", "description": "Routed .kicad_pcb path"},
                "run_drc": {"type": "boolean", "description": "Run kicad-cli DRC during audit (default: true)"},
            },
            "required": ["board_path"],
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
    rev: int = 0

    def approx_bytes(self) -> int:
        total = len(self.input_bytes or b"") + len(self.rules_bytes or b"") + len(self.output_bytes or b"")
        for raw in self.kicad_sidecars.values():
            total += len(raw)
        return total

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
    """Thread-safe bounded LRU in-memory store for Freerouting v1 sessions/jobs and tscircuit SRJ jobs."""

    def __init__(
        self,
        route_fn: Optional[Callable[..., InMemRouteResult]] = None,
        *,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        max_jobs: int = DEFAULT_MAX_JOBS,
        max_store_bytes: int = DEFAULT_MAX_STORE_BYTES,
        max_concurrent_jobs: int = DEFAULT_MAX_CONCURRENT_JOBS,
    ) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._sessions: "OrderedDict[str, _Session]" = OrderedDict()
        self._jobs: "OrderedDict[str, _Job]" = OrderedDict()
        self._route_fn = route_fn or call_route_inmem
        self._max_sessions = max(1, int(max_sessions))
        self._max_jobs = max(1, int(max_jobs))
        self._max_store_bytes = max(1024 * 1024, int(max_store_bytes))
        self._worker_sem = threading.Semaphore(max(1, int(max_concurrent_jobs)))

    def _evict_locked(self) -> None:
        # Evict oldest non-active jobs first when over count or byte budget.
        total_bytes = sum(j.approx_bytes() for j in self._jobs.values())
        if len(self._jobs) > self._max_jobs or total_bytes > self._max_store_bytes:
            candidates = [jid for jid, j in self._jobs.items() if j.state not in _ACTIVE_STATES]
            for jid in candidates:
                if len(self._jobs) <= self._max_jobs and total_bytes <= self._max_store_bytes:
                    break
                evicted = self._jobs.pop(jid, None)
                if evicted is not None:
                    total_bytes -= evicted.approx_bytes()

        if len(self._sessions) > self._max_sessions:
            active_sids = {j.session_id for j in self._jobs.values() if j.state in _ACTIVE_STATES}
            for sid in list(self._sessions.keys()):
                if len(self._sessions) <= self._max_sessions:
                    break
                if sid not in active_sids:
                    self._sessions.pop(sid, None)

    def session_count(self) -> int:
        with self._lock:
            return len(self._sessions)

    def job_count(self) -> int:
        with self._lock:
            return len(self._jobs)

    def active_job_count(self) -> int:
        with self._lock:
            return sum(1 for j in self._jobs.values() if j.state in _ACTIVE_STATES)

    def create_session(self, host: str = "slime") -> _Session:
        with self._lock:
            sid = str(uuid.uuid4())
            sess = _Session(id=sid, host=host)
            self._sessions[sid] = sess
            self._evict_locked()
            return sess

    def list_sessions(self) -> List[str]:
        with self._lock:
            return list(self._sessions.keys())

    def get_session_snapshot(self, sid: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            sess = self._sessions.get(sid)
            if sess is None:
                return None
            self._sessions.move_to_end(sid)
            return {"id": sess.id, "user_id": sess.user_id, "host": sess.host, "created_at": sess.created_at}

    def enqueue_job(
        self,
        session_id: str,
        name: str = "job",
        priority: str = "NORMAL",
        *,
        srj_input: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = _Session(id=session_id)
            else:
                self._sessions.move_to_end(session_id)
            jid = str(uuid.uuid4())
            job = _Job(id=jid, session_id=session_id, name=name, priority=priority, srj_input=srj_input)
            self._jobs[jid] = job
            self._evict_locked()
            return job.to_public_dict()

    def record_sync_job(
        self,
        session_id: str,
        name: str,
        *,
        status: str,
        output_bytes: bytes,
        output_filename: str,
        output_format: str,
        drc: Optional[Dict[str, Any]],
        statistics: Dict[str, Any],
    ) -> str:
        with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = _Session(id=session_id)
            jid = str(uuid.uuid4())
            now = _now_iso()
            job = _Job(
                id=jid,
                session_id=session_id,
                name=name,
                state="COMPLETED" if status == "COMPLETED" else "CANCELLED",
                stage="DONE",
                started_at=now,
                finished_at=now,
                output_bytes=output_bytes,
                output_filename=output_filename,
                output_format=output_format,
                drc=drc,
                statistics=dict(statistics),
                logs=[f"[{now}] synchronous autoroute {status.lower()}"],
                rev=1,
            )
            self._jobs[jid] = job
            self._evict_locked()
            return jid

    def snapshot_job(self, jid: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(jid)
            if job is None:
                return None
            self._jobs.move_to_end(jid)
            return job.to_public_dict()

    def list_job_snapshots(self, session_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            if session_id == "all":
                return [j.to_public_dict() for j in self._jobs.values()]
            return [j.to_public_dict() for j in self._jobs.values() if j.session_id == session_id]

    def update_job_settings(self, jid: str, updates: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        with self._lock:
            job = self._jobs.get(jid)
            if job is None:
                return None, "Job not found"
            if job.state != "QUEUED":
                return None, "Job settings can only be updated while QUEUED"
            job.settings.update(updates)
            job.rev += 1
            self._jobs.move_to_end(jid)
            self._cond.notify_all()
            return job.to_public_dict(), None

    def attach_job_upload(
        self,
        jid: str,
        slot: str,
        filename: str,
        raw: bytes,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        with self._lock:
            job = self._jobs.get(jid)
            if job is None:
                return None, "Job not found"
            if job.state != "QUEUED":
                return None, f"Cannot upload {slot} while job state is {job.state}"
            clean_name = _sanitize_filename(filename, f"board.{slot}")
            if slot == "input":
                job.input_filename = clean_name
                job.input_bytes = raw
            elif slot == "rules":
                job.rules_bytes = raw
            else:
                job.kicad_sidecars[clean_name] = raw
            job.rev += 1
            self._jobs.move_to_end(jid)
            self._evict_locked()
            self._cond.notify_all()
            return {"job_id": job.id, "filename": clean_name, "size": len(raw)}, None

    def get_job_output_snapshot(self, jid: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(jid)
            if job is None:
                return None
            self._jobs.move_to_end(jid)
            return {
                "id": job.id,
                "state": job.state,
                "stage": job.stage,
                "error": job.error,
                "output_bytes": job.output_bytes,
                "output_format": job.output_format,
                "output_filename": job.output_filename,
                "output_srj_traces": list(job.output_srj_traces) if job.output_srj_traces is not None else None,
                "statistics": dict(job.statistics),
                "rev": job.rev,
            }

    def wait_job_update(self, jid: str, last_rev: int, timeout_s: float = 1.0) -> Optional[Dict[str, Any]]:
        with self._cond:
            job = self._jobs.get(jid)
            if job is None:
                return None
            if job.rev == last_rev and job.state not in _TERMINAL_STATES:
                self._cond.wait(timeout=timeout_s)
                job = self._jobs.get(jid)
                if job is None:
                    return None
            return {
                "id": job.id,
                "state": job.state,
                "stage": job.stage,
                "error": job.error,
                "output_bytes": job.output_bytes,
                "output_format": job.output_format,
                "output_filename": job.output_filename,
                "statistics": dict(job.statistics),
                "rev": job.rev,
            }

    def get_job_logs(self, jid: str) -> Optional[List[str]]:
        with self._lock:
            job = self._jobs.get(jid)
            if job is None:
                return None
            return list(job.logs)

    def get_job_drc(self, jid: str) -> Tuple[bool, Optional[Dict[str, Any]]]:
        with self._lock:
            job = self._jobs.get(jid)
            if job is None:
                return False, None
            return True, (dict(job.drc) if job.drc is not None else None)

    def _run_job_worker(self, jid: str) -> None:
        with self._worker_sem:
            t0 = time.monotonic()
            with self._lock:
                job = self._jobs.get(jid)
                if job is None or job.state == "CANCELLED" or job.cancel_event.is_set():
                    if job is not None and job.state != "CANCELLED":
                        job.state = "CANCELLED"
                        job.stage = "DONE"
                        job.finished_at = _now_iso()
                        job.rev += 1
                        self._cond.notify_all()
                    return
                job.state = "RUNNING"
                job.stage = "ROUTING"
                job.started_at = _now_iso()
                job.logs.append(f"[{job.started_at}] job started")
                job.rev += 1
                self._cond.notify_all()
                # Snapshot immutable inputs under lock before heavy work
                settings_copy = dict(job.settings)
                srj_copy = dict(job.srj_input) if job.srj_input is not None else None
                input_bytes = job.input_bytes
                input_filename = job.input_filename
                rules_bytes = job.rules_bytes
                kicad_sidecars = dict(job.kicad_sidecars)
                job_name = job.name
                cancel_event = job.cancel_event

            try:
                cfg = _settings_to_route_config(settings_copy)
                stitch = bool(settings_copy.get("stitch_gnd", False))

                if srj_copy is not None:
                    eb = srj_to_extracted_board(srj_copy, cfg)
                    result = self._route_fn(eb, cfg, cancel_event=cancel_event)
                    traces = result_to_srj_traces(result)
                    out_payload = {"output_simple_route_json": {**srj_copy, "traces": traces}, "output_traces": traces}
                    out_bytes = json.dumps(out_payload, allow_nan=False).encode("utf-8")
                    drc = make_internal_drc_report(eb, result, source_name=job_name)
                    with self._lock:
                        cur_job = self._jobs.get(jid)
                        if cur_job is None:
                            return
                        cur_job.output_srj_traces = traces
                        cur_job.output_bytes = out_bytes
                        cur_job.output_filename = f"{Path(job_name).stem}.routed.json"
                        cur_job.output_format = "SRJ"
                        cur_job.drc = drc
                        cur_job.statistics = {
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
                        cur_job.state = "CANCELLED" if (cancel_event.is_set() or result.cancelled) else "COMPLETED"
                        cur_job.stage = "DONE"
                        cur_job.finished_at = _now_iso()
                        cur_job.logs.append(f"[{cur_job.finished_at}] job {cur_job.state.lower()}")
                        cur_job.rev += 1
                        self._evict_locked()
                        self._cond.notify_all()
                    return

                if not input_bytes:
                    raise ValueError("No input design uploaded for job")

                with tempfile.TemporaryDirectory(prefix="slime-http-") as tmpdir:
                    tmp = Path(tmpdir)
                    sidecars: List[Path] = []
                    if rules_bytes:
                        rp = tmp / "board.rules"
                        rp.write_bytes(rules_bytes)
                        sidecars.append(rp)
                    for fname, raw in kicad_sidecars.items():
                        sp = tmp / _sanitize_filename(fname, "sidecar.dat")
                        sp.write_bytes(raw)
                        sidecars.append(sp)
                    dsn_text = input_bytes.decode("utf-8", errors="replace")
                    dsn = load_dsn(dsn_text, sidecars=sidecars)
                    eb = dsn_to_extracted_board(dsn, cfg)
                    result = self._route_fn(eb, cfg, cancel_event=cancel_event)
                    if stitch and not result.cancelled:
                        stitched = stitch_gnd_vias(eb, result)
                        if stitched:
                            result.vias.extend(stitched)
                    ses_text = write_ses(dsn, result)
                    drc = make_internal_drc_report(eb, result, source_name=input_filename)

                with self._lock:
                    cur_job = self._jobs.get(jid)
                    if cur_job is None:
                        return
                    cur_job.output_bytes = ses_text.encode("utf-8")
                    cur_job.output_filename = Path(input_filename).with_suffix(".ses").name
                    cur_job.output_format = "SES"
                    cur_job.drc = drc
                    cur_job.statistics = {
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
                    cur_job.state = "CANCELLED" if (cancel_event.is_set() or result.cancelled) else "COMPLETED"
                    cur_job.stage = "DONE"
                    cur_job.finished_at = _now_iso()
                    cur_job.logs.append(f"[{cur_job.finished_at}] job {cur_job.state.lower()}")
                    cur_job.rev += 1
                    self._evict_locked()
                    self._cond.notify_all()

            except Exception as exc:
                with self._lock:
                    cur_job = self._jobs.get(jid)
                    if cur_job is None:
                        return
                    cur_job.state = "FAILED"
                    cur_job.stage = "ERROR"
                    cur_job.error = str(exc)
                    cur_job.finished_at = _now_iso()
                    cur_job.logs.append(f"[{cur_job.finished_at}] error: {exc}")
                    cur_job.rev += 1
                    self._cond.notify_all()

    def start_job(self, jid: str) -> Optional[Dict[str, Any]]:
        should_spawn = False
        with self._lock:
            job = self._jobs.get(jid)
            if job is None:
                return None
            if job.state in _ACTIVE_STATES or job.state in _TERMINAL_STATES:
                return job.to_public_dict()
            job.state = "READY_TO_START"
            job.cancel_event.clear()
            job.rev += 1
            self._jobs.move_to_end(jid)
            self._cond.notify_all()
            snap = job.to_public_dict()
            should_spawn = True
        if should_spawn:
            t = threading.Thread(target=self._run_job_worker, args=(jid,), daemon=True)
            t.start()
        return snap

    def cancel_job(self, jid: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(jid)
            if job is None:
                return None
            job.cancel_event.set()
            if job.state in ("QUEUED", "READY_TO_START"):
                job.state = "CANCELLED"
                job.stage = "DONE"
                job.finished_at = _now_iso()
                job.logs.append(f"[{job.finished_at}] job cancelled before start")
            job.rev += 1
            self._cond.notify_all()
            return job.to_public_dict()


def _settings_to_route_config(raw: Any) -> RouteConfig:
    if not isinstance(raw, dict) or not raw:
        return RouteConfig()
    # Accept both native RouteConfig keys and nested Freerouting RouterSettings JSON
    overrides: Dict[str, Any] = {}
    if "autorouter" in raw and isinstance(raw["autorouter"], dict):
        ar = raw["autorouter"]
        if ar.get("max_passes") is not None:
            mp = int(ar["max_passes"])
            overrides["max_iters"] = 250 if mp == 0 else max(1, mp)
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


class _SlimeThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 64


def make_http_server(
    host: str = "127.0.0.1",
    port: int = 37864,
    *,
    compat: str = "all",
    no_auth: bool = True,
    api_key: Optional[str] = None,
    route_fn: Optional[Callable[..., InMemRouteResult]] = None,
    max_body_bytes: int = MAX_WIRE_FRAME_BYTES,
    max_jobs: int = DEFAULT_MAX_JOBS,
    max_sessions: int = DEFAULT_MAX_SESSIONS,
    max_store_bytes: int = DEFAULT_MAX_STORE_BYTES,
    max_concurrent_jobs: int = DEFAULT_MAX_CONCURRENT_JOBS,
) -> ThreadingHTTPServer:
    """Create (without blocking) a configured `ThreadingHTTPServer` instance."""
    if compat not in ("all", "freerouting", "tscircuit"):
        raise ValueError(f"Unsupported compat mode: {compat!r}")
    store = JobStore(
        route_fn=route_fn,
        max_sessions=max_sessions,
        max_jobs=max_jobs,
        max_store_bytes=max_store_bytes,
        max_concurrent_jobs=max_concurrent_jobs,
    )
    allow_fr = compat in ("all", "freerouting")
    allow_srj = compat in ("all", "tscircuit")

    class SlimeCompatHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 30.0

        def log_message(self, format: str, *args: Any) -> None:
            sys.stderr.write(f"[slime-http] {self.address_string()} - {format % args}\n")

        def _base_url(self) -> str:
            raw_host = (self.headers.get("Host") or "").strip()
            if raw_host and _SAFE_HOST_RE.match(raw_host):
                return f"http://{raw_host}"
            srv_port = getattr(self.server, "server_port", port)
            return f"http://{host}:{srv_port}"

        def _send_json(self, code: int, payload: Any, *, close: bool = False) -> None:
            body = json.dumps(payload, allow_nan=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            if close:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, OSError):
                self.close_connection = True

        def _send_empty(self, code: int, *, close: bool = False) -> None:
            self.send_response(code)
            self.send_header("Content-Length", "0")
            self.send_header("Access-Control-Allow-Origin", "*")
            if close:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()

        def _read_chunked_body(self) -> Optional[bytes]:
            buf = bytearray()
            while True:
                size_line = self.rfile.readline(1024)
                if not size_line or not size_line.endswith(b"\n"):
                    self._send_json(400, {"error": "Malformed chunked encoding header"}, close=True)
                    return None
                chunk_hdr = size_line.split(b";", 1)[0].strip()
                try:
                    chunk_len = int(chunk_hdr, 16)
                except ValueError:
                    self._send_json(400, {"error": "Invalid chunk size"}, close=True)
                    return None
                if chunk_len < 0:
                    self._send_json(400, {"error": "Negative chunk size"}, close=True)
                    return None
                if chunk_len == 0:
                    # Drain optional trailers until blank line
                    for _ in range(64):
                        tr = self.rfile.readline(4096)
                        if not tr or tr in (b"\r\n", b"\n"):
                            break
                    return bytes(buf)
                if len(buf) + chunk_len > max_body_bytes:
                    self._send_json(413, {"error": f"Request body exceeds {max_body_bytes} bytes"}, close=True)
                    return None
                remaining = chunk_len
                while remaining > 0:
                    chunk = self.rfile.read(min(remaining, 65536))
                    if not chunk:
                        self._send_json(400, {"error": "Unexpected EOF in chunked body"}, close=True)
                        return None
                    buf.extend(chunk)
                    remaining -= len(chunk)
                crlf = self.rfile.read(2)
                if crlf != b"\r\n":
                    self._send_json(400, {"error": "Missing CRLF after chunk payload"}, close=True)
                    return None

        def _read_body_bytes(self) -> Optional[bytes]:
            te_headers = [h.strip().lower() for h in self.headers.get_all("Transfer-Encoding", []) if h.strip()]
            cl_headers = [h.strip() for h in self.headers.get_all("Content-Length", []) if h.strip()]
            if te_headers and cl_headers:
                self._send_json(400, {"error": "Cannot combine Transfer-Encoding and Content-Length"}, close=True)
                return None
            if te_headers:
                if any("chunked" in te for te in te_headers):
                    return self._read_chunked_body()
                self._send_json(501, {"error": f"Unsupported Transfer-Encoding: {te_headers[0]!r}"}, close=True)
                return None
            if not cl_headers:
                return b""
            if len(set(cl_headers)) > 1:
                self._send_json(400, {"error": "Conflicting Content-Length headers"}, close=True)
                return None
            try:
                length = int(cl_headers[0])
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length"}, close=True)
                return None
            if length < 0:
                self._send_json(400, {"error": "Negative Content-Length"}, close=True)
                return None
            if length > max_body_bytes:
                self._send_json(413, {"error": f"Request body exceeds {max_body_bytes} bytes"}, close=True)
                return None
            if length == 0:
                return b""
            buf = bytearray()
            remaining = length
            while remaining > 0:
                part = self.rfile.read(min(remaining, 65536))
                if not part:
                    self._send_json(400, {"error": "Truncated request body"}, close=True)
                    return None
                buf.extend(part)
                remaining -= len(part)
            return bytes(buf)

        def _read_json(self) -> Optional[Dict[str, Any]]:
            raw = self._read_body_bytes()
            if raw is None:
                return None
            if not raw.strip():
                return {}
            try:
                obj = json.loads(raw.decode("utf-8"))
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
            expected = f"Bearer {api_key}"
            if hmac.compare_digest(auth.encode("utf-8"), expected.encode("utf-8")):
                return True
            self._send_json(401, {"error": "Unauthorized"})
            return False

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, OPTIONS")
            self.send_header(
                "Access-Control-Allow-Headers",
                "Content-Type, Authorization, Freerouting-Profile-ID, Freerouting-Environment-Host",
            )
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
                    self._send_json(200, _system_status(store.session_count(), store.active_job_count()))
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
                    sess = store.get_session_snapshot(m.group(1))
                    if not sess:
                        self._send_json(404, {"error": "Session not found"})
                        return
                    self._send_json(200, sess)
                    return
                m = re.fullmatch(r"/v1/jobs/list/([^/]+)", path)
                if m:
                    self._send_json(200, store.list_job_snapshots(m.group(1)))
                    return
                m = re.fullmatch(r"/v1/jobs/([^/]+)", path)
                if m:
                    snap = store.snapshot_job(m.group(1))
                    if not snap:
                        self._send_json(404, {"error": "Job not found"})
                        return
                    self._send_json(200, snap)
                    return
                m = re.fullmatch(r"/v1/jobs/([^/]+)/output", path)
                if m:
                    snap = store.get_job_output_snapshot(m.group(1))
                    if not snap:
                        self._send_json(404, {"error": "Job not found"})
                        return
                    raw = snap["output_bytes"]
                    if raw is None:
                        if snap["state"] in ("FAILED", "CANCELLED"):
                            self._send_json(400, {"error": snap["error"] or f"Job {snap['state']}"})
                        else:
                            self._send_empty(204)
                        return
                    payload = {
                        "job_id": snap["id"],
                        "data": base64.b64encode(raw).decode("ascii"),
                        "size": len(raw),
                        "crc32": zlib.crc32(raw) & 0xFFFFFFFF,
                        "format": snap["output_format"],
                        "statistics": snap["statistics"],
                        "filename": snap["output_filename"],
                        "path": snap["output_filename"],
                    }
                    code = 202 if snap["state"] == "RUNNING" else 200
                    self._send_json(code, payload)
                    return
                m = re.fullmatch(r"/v1/jobs/([^/]+)/output/stream", path)
                if m:
                    jid = m.group(1)
                    snap = store.get_job_output_snapshot(jid)
                    if not snap:
                        self._send_json(404, {"error": "Job not found"})
                        return
                    self.close_connection = True
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Accel-Buffering", "no")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    last_emitted_rev = -1
                    last_ping = time.monotonic()
                    deadline = time.monotonic() + 300.0
                    try:
                        while time.monotonic() < deadline:
                            if snap is None:
                                break
                            if snap["rev"] != last_emitted_rev:
                                last_emitted_rev = snap["rev"]
                                raw = snap["output_bytes"]
                                if raw is not None or snap["state"] in _TERMINAL_STATES:
                                    ev: Dict[str, Any] = {
                                        "job_id": snap["id"],
                                        "state": snap["state"],
                                        "stage": snap["stage"],
                                        "format": snap["output_format"],
                                        "error": snap["error"],
                                    }
                                    if raw is not None:
                                        ev["data"] = base64.b64encode(raw).decode("ascii")
                                        ev["size"] = len(raw)
                                        ev["crc32"] = zlib.crc32(raw) & 0xFFFFFFFF
                                    self.wfile.write(f"data: {json.dumps(ev, allow_nan=False)}\n\n".encode("utf-8"))
                                    self.wfile.flush()
                                    last_ping = time.monotonic()
                                    if snap["state"] in _TERMINAL_STATES:
                                        break
                            now_t = time.monotonic()
                            if now_t - last_ping >= 10.0:
                                self.wfile.write(b": keepalive\n\n")
                                self.wfile.flush()
                                last_ping = now_t
                            snap = store.wait_job_update(jid, last_emitted_rev, timeout_s=1.0)
                    except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
                        pass
                    return
                m = re.fullmatch(r"/v1/jobs/([^/]+)/logs", path)
                if m:
                    logs = store.get_job_logs(m.group(1))
                    if logs is None:
                        self._send_json(404, {"error": "Job not found"})
                        return
                    self._send_json(200, logs)
                    return
                m = re.fullmatch(r"/v1/jobs/([^/]+)/drc", path)
                if m:
                    found, drc = store.get_job_drc(m.group(1))
                    if not found or drc is None:
                        self._send_json(404, {"error": "DRC report not available"})
                        return
                    if qs.get("compact", [""])[0].lower() == "true":
                        self._send_json(200, summarize_drc_report(drc))
                    else:
                        self._send_json(200, drc)
                    return
                m = re.fullmatch(r"/v1/jobs/([^/]+)/drc/summary", path)
                if m:
                    found, drc = store.get_job_drc(m.group(1))
                    if not found or drc is None:
                        self._send_json(404, {"error": "DRC report not available"})
                        return
                    self._send_json(200, summarize_drc_report(drc))
                    return

            if allow_srj:
                if path == "/autorouting/jobs/get":
                    jid = qs.get("autorouting_job_id", [""])[0]
                    snap = store.snapshot_job(jid)
                    if not snap:
                        self._send_json(404, {"error": {"message": "Job not found"}})
                        return
                    self._send_json(
                        200,
                        {
                            "autorouting_job": {
                                "autorouting_job_id": snap["id"],
                                "is_running": snap["state"] in _ACTIVE_STATES,
                                "is_finished": snap["state"] in _TERMINAL_STATES,
                                "has_error": snap["state"] == "FAILED",
                                "error_message": snap["error"],
                            }
                        },
                    )
                    return
                if path == "/autorouting/jobs/get_output":
                    jid = qs.get("autorouting_job_id", [""])[0]
                    snap = store.get_job_output_snapshot(jid)
                    if not snap:
                        self._send_json(404, {"error": {"message": "Job not found"}})
                        return
                    self._send_json(
                        200,
                        {"autorouting_job_output": {"output_pcb_traces": snap["output_srj_traces"] or []}},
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
                    self._send_json(200, job)
                    return
                m = re.fullmatch(r"/v1/jobs/([^/]+)/settings", path)
                if m:
                    snap, err = store.update_job_settings(m.group(1), body)
                    if err:
                        self._send_json(404 if err == "Job not found" else 400, {"error": err})
                        return
                    self._send_json(200, snap)
                    return
                m = re.fullmatch(r"/v1/jobs/([^/]+)/(input|rules|kicad)", path)
                if m:
                    jid, slot = m.group(1), m.group(2)
                    try:
                        raw = _decode_base64_strict(body.get("data", ""))
                    except Exception as exc:
                        self._send_json(400, {"error": f"Invalid base64 data: {exc}"})
                        return
                    fname = str(body.get("filename") or f"board.{slot}")
                    res, err = store.attach_job_upload(jid, slot, fname, raw)
                    if err:
                        self._send_json(404 if err == "Job not found" else 400, {"error": err})
                        return
                    self._send_json(200, res)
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
                    job_snap = store.enqueue_job(sess.id, str(body.get("display_name") or "srj"), srj_input=srj)
                    jid = job_snap["id"]
                    if body.get("autostart", True):
                        started = store.start_job(jid)
                        if started is not None:
                            job_snap = started
                    self._send_json(
                        200,
                        {"autorouting_job": {"autorouting_job_id": jid, "is_running": job_snap["state"] != "QUEUED"}},
                    )
                    return
                if path == "/autorouting/jobs/cancel":
                    jid = str(body.get("autorouting_job_id") or "")
                    snap = store.cancel_job(jid)
                    if not snap:
                        self._send_json(404, {"error": {"message": "Job not found"}})
                        return
                    self._send_json(200, {"autorouting_job": {"autorouting_job_id": snap["id"], "is_cancelled": True}})
                    return

            self._send_json(404, {"error": f"Unknown path: {path}"})

        def do_PUT(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            if not self._check_auth(path):
                return
            # Drain any optional PUT body so HTTP/1.1 keep-alive stays aligned.
            if self._read_body_bytes() is None:
                return
            if allow_fr:
                m = re.fullmatch(r"/v1/jobs/([^/]+)/start", path)
                if m:
                    snap = store.start_job(m.group(1))
                    if not snap:
                        self._send_json(404, {"error": "Job not found"})
                        return
                    self._send_json(200, snap)
                    return
                m = re.fullmatch(r"/v1/jobs/([^/]+)/cancel", path)
                if m:
                    snap = store.cancel_job(m.group(1))
                    if not snap:
                        self._send_json(404, {"error": "Job not found"})
                        return
                    self._send_json(200, snap)
                    return
            self._send_json(404, {"error": f"Unknown path: {path}"})

        def _handle_sync_autoroute(self, body: Dict[str, Any]) -> None:
            t0 = time.monotonic()
            file_content = body.get("file_content")
            if not isinstance(file_content, str) or not file_content.strip():
                self._send_json(400, {"error": "file_content (Specctra DSN text) is required"})
                return
            try:
                raw_settings = body.get("router_settings") or {}
                cfg = _settings_to_route_config(raw_settings)
                stitch = bool(body.get("stitch_gnd") or (isinstance(raw_settings, dict) and raw_settings.get("stitch_gnd")))
                with tempfile.TemporaryDirectory(prefix="slime-sync-") as tmpdir:
                    sidecars: List[Path] = []
                    for key, fname in (
                        ("rules_content", "board.rules"),
                        ("kicad_pro_content", "board.kicad_pro"),
                        ("kicad_dru_content", "board.kicad_dru"),
                        ("kicad_pcb_content", "board.kicad_pcb"),
                    ):
                        val = body.get(key)
                        if isinstance(val, str) and val.strip():
                            sp = Path(tmpdir) / fname
                            sp.write_text(val, encoding="utf-8")
                            sidecars.append(sp)
                    dsn = load_dsn(file_content, sidecars=sidecars)
                    eb = dsn_to_extracted_board(dsn, cfg)
                    result = store._route_fn(eb, cfg)
                    if stitch and not result.cancelled:
                        stitched = stitch_gnd_vias(eb, result)
                        if stitched:
                            result.vias.extend(stitched)
                    ses_text = write_ses(dsn, result)
                    drc = make_internal_drc_report(eb, result, source_name=dsn.name)
                    drc_sum = summarize_drc_report(drc)
                duration_s = round(time.monotonic() - t0, 4)
                status = "COMPLETED" if result.converged else "PARTIAL"
                sess = store.create_session(host="autoroute")
                jid = store.record_sync_job(
                    sess.id,
                    dsn.name,
                    status=status,
                    output_bytes=ses_text.encode("utf-8"),
                    output_filename=f"{Path(dsn.name).stem}.ses",
                    output_format="SES",
                    drc=drc,
                    statistics={
                        "duration_seconds": duration_s,
                        "track_count": len(result.tracks),
                        "via_count": len(result.vias),
                        "iterations": result.iterations,
                        "remaining_conflicts": result.remaining_conflicts,
                        "unrouted_connections": len(result.unrouted_net_failures),
                        "converged": result.converged,
                    },
                )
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
                        "job_id": jid,
                        "session_id": sess.id,
                        "status": status,
                        "duration_seconds": duration_s,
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

            if method == "notifications/initialized":
                self._send_empty(204)
                return
            if method == "ping":
                _ok({})
                return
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
                        res: Any = {
                            **_system_status(store.session_count(), store.active_job_count()),
                            "job_count": store.job_count(),
                        }
                    elif name == "slime_route":
                        cfg = _settings_to_route_config(args.get("settings") or {})
                        if args.get("dsn"):
                            with tempfile.TemporaryDirectory(prefix="slime-mcp-") as tmpdir:
                                sidecars: List[Path] = []
                                for k_arg, fname in (
                                    ("rules", "board.rules"),
                                    ("kicad_pro", "board.kicad_pro"),
                                    ("kicad_dru", "board.kicad_dru"),
                                ):
                                    if isinstance(args.get(k_arg), str) and args[k_arg].strip():
                                        sp = Path(tmpdir) / fname
                                        sp.write_text(args[k_arg], encoding="utf-8")
                                        sidecars.append(sp)
                                dsn = load_dsn(str(args["dsn"]), sidecars=sidecars)
                                eb = dsn_to_extracted_board(dsn, cfg)
                                rr = store._route_fn(eb, cfg)
                                if args.get("stitch_gnd") and not rr.cancelled:
                                    stitched = stitch_gnd_vias(eb, rr)
                                    if stitched:
                                        rr.vias.extend(stitched)
                                res = {
                                    "ses": write_ses(dsn, rr),
                                    "converged": rr.converged,
                                    "tracks": len(rr.tracks),
                                    "vias": len(rr.vias),
                                }
                        elif args.get("srj"):
                            eb = srj_to_extracted_board(args["srj"], cfg)
                            rr = store._route_fn(eb, cfg)
                            res = {"output_traces": result_to_srj_traces(rr), "converged": rr.converged}
                        elif args.get("board_path"):
                            from slime.route.solver import route_board

                            out_dir = Path(args.get("out_dir") or Path(args["board_path"]).parent / "slime-route-out")
                            res = route_board(Path(args["board_path"]), out_dir, cfg=cfg)
                        else:
                            raise ValueError("slime_route requires `dsn`, `srj`, or `board_path`")
                    elif name == "slime_drc":
                        if args.get("dsn"):
                            dsn = load_dsn(str(args["dsn"]))
                            eb = dsn_to_extracted_board(dsn)
                            empty = InMemRouteResult([], [], list(eb.route_layers), eb.via_od_um / 1000.0, eb.via_drill_um / 1000.0, True, False, 0, 0)
                            res = make_internal_drc_report(eb, empty)
                        elif args.get("srj"):
                            eb = srj_to_extracted_board(args["srj"])
                            empty = InMemRouteResult([], [], list(eb.route_layers), eb.via_od_um / 1000.0, eb.via_drill_um / 1000.0, True, False, 0, 0)
                            res = make_internal_drc_report(eb, empty)
                        elif args.get("board_path"):
                            from slime._kicad import run_kicad_drc

                            with tempfile.TemporaryDirectory(prefix="slime-mcp-drc-") as td:
                                res = run_kicad_drc(
                                    Path(args["board_path"]),
                                    Path(td) / "drc.json",
                                    refill_zones=False,
                                    readonly_verify=True,
                                )
                        else:
                            raise ValueError("slime_drc requires `dsn`, `srj`, or `board_path`")
                    elif name == "slime_place":
                        from slime.pipeline import plan_board

                        art = plan_board(args["board_path"], out_dir=args["out_dir"])
                        res = {
                            "ok": bool(art.report.get("ok", False)) if isinstance(art.report, dict) else False,
                            "out_dir": str(args["out_dir"]),
                            "placed_pcb": str(art.placed_pcb) if art.placed_pcb else None,
                        }
                    elif name == "slime_build":
                        cfg = _settings_to_route_config(args.get("settings") or {})
                        bp = Path(args["board_path"])
                        out_dir = Path(args["out_dir"])
                        place_mode = "off" if args.get("skip_place") else str(args.get("place") or "auto")
                        silk_on = bool(args.get("silk", True))
                        build_fn = None
                        for mod_name in ("slime.build", "slime.pipeline"):
                            try:
                                mod = __import__(mod_name, fromlist=["build_board"])
                                cand = getattr(mod, "build_board", None)
                                if callable(cand):
                                    build_fn = cand
                                    break
                            except ImportError:
                                continue
                        if callable(build_fn):
                            built = build_fn(bp, out_dir, place=place_mode, route_cfg=cfg, silk=silk_on)
                            res = built.to_dict() if hasattr(built, "to_dict") else (built if isinstance(built, dict) else {"out_dir": str(out_dir)})
                        else:
                            from slime.route.solver import route_board

                            route_input = bp
                            place_ok: Optional[bool] = None
                            if place_mode != "off":
                                from slime.pipeline import plan_board

                                art = plan_board(bp, out_dir=out_dir / "plan")
                                place_ok = bool(art.report.get("ok", False)) if isinstance(art.report, dict) else False
                                if art.placed_pcb:
                                    route_input = Path(art.placed_pcb)
                            summary = route_board(route_input, out_dir / "route", cfg=cfg)
                            res = {"place_ok": place_ok, "route": summary, "out_dir": str(out_dir)}
                    elif name == "slime_audit":
                        bp = Path(args["board_path"])
                        run_drc_flag = bool(args.get("run_drc", True))
                        audit_fn = None
                        for mod_name in ("slime.audit", "slime.route.audit"):
                            try:
                                mod = __import__(mod_name, fromlist=["audit_board"])
                                cand = getattr(mod, "audit_board", None)
                                if callable(cand):
                                    audit_fn = cand
                                    break
                            except ImportError:
                                continue
                        if callable(audit_fn):
                            res = audit_fn(bp, run_drc=run_drc_flag)
                        else:
                            from slime._kicad import run_kicad_drc

                            with tempfile.TemporaryDirectory(prefix="slime-mcp-audit-") as td:
                                drc = run_kicad_drc(
                                    bp,
                                    Path(td) / "drc.json",
                                    refill_zones=False,
                                    save_board=False,
                                    readonly_verify=True,
                                )
                            res = {"board": str(bp), "drc_summary": summarize_drc_report(drc), "drc": drc}
                    else:
                        _err(-32601, f"Unknown tool: {name}")
                        return
                    _ok({"content": [{"type": "text", "text": json.dumps(res, allow_nan=False)}]})
                except Exception as exc:
                    _ok({"content": [{"type": "text", "text": json.dumps({"error": str(exc)})}], "isError": True})
                return

            _err(-32601, f"Unsupported MCP method: {method}")

    return _SlimeThreadingHTTPServer((host, port), SlimeCompatHandler)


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
