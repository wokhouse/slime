"""Stdlib `ThreadingHTTPServer` implementing Freerouting REST v1, `tscircuit` SRJ HTTP, and MCP JSON-RPC."""
from __future__ import annotations

import argparse
import base64
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import contextlib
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
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple
from urllib.parse import parse_qs, urlparse
import uuid
import zlib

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

DEFAULT_MAX_SESSIONS = 256
DEFAULT_MAX_JOBS = 256
DEFAULT_MAX_STORE_BYTES = 256 * 1024 * 1024
DEFAULT_MAX_CONCURRENT_JOBS = 4
_MAX_JOB_SETTINGS_BYTES = 64 * 1024
_MAX_TRAILER_LINES = 64
_TERMINAL_STATES = frozenset({"COMPLETED", "PARTIAL", "CANCELLED", "FAILED"})
_ACTIVE_STATES = frozenset({"READY_TO_START", "RUNNING"})
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_UNTRUSTED_INFRA_KEYS = frozenset({"physarum_remote", "remote_url"})
_SAFE_HOST_RE = re.compile(r"^[A-Za-z0-9.\-:\[\]]+$")
_STRICT_CL_RE = re.compile(r"^[0-9]+$")
_STRICT_CHUNK_LINE_RE = re.compile(rb"^[0-9a-fA-F]+(?:;[^\r\n]*)?\r\n$")
_CLOSE_ERROR_CODES = frozenset({400, 401, 403, 405, 413, 501})


class StoreCapacityError(RuntimeError):
    """Raised when JobStore admission limits (jobs, bytes, or workers) are exhausted."""

    def __init__(self, message: str, *, status_code: int = 429) -> None:
        super().__init__(message)
        self.status_code = int(status_code)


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


def _json_byte_size(obj: Any) -> int:
    if obj is None:
        return 0
    return len(json.dumps(obj, separators=(",", ":"), allow_nan=False).encode("utf-8"))


def _classify_route_state(result: InMemRouteResult, *, cancel_requested: bool = False) -> str:
    """Single canonical outcome mapping across sync/async/Freerouting/SRJ surfaces."""
    if cancel_requested or result.cancelled:
        return "CANCELLED"
    if result.converged and not result.unrouted_net_failures:
        return "COMPLETED"
    return "PARTIAL"


def _resolve_auth_policy(
    host: str,
    no_auth: Optional[bool],
    api_key: Optional[str],
) -> Tuple[bool, Optional[str]]:
    """Resolve one fail-closed authentication policy `(auth_enabled, resolved_api_key)`.

    Rules:
    - Non-empty `api_key` enforces auth; combining it with `no_auth=True` raises `ValueError`.
    - `no_auth=False` (or omitted `None`) without a non-empty `api_key` fails closed with `ValueError`.
    - Non-loopback hosts ALWAYS require a non-empty `api_key` (never allow unauthenticated network binds).
    """
    if api_key is not None and not isinstance(api_key, str):
        raise ValueError("api_key must be a string or None")
    norm_key = api_key.strip() if isinstance(api_key, str) else ""
    host_norm = str(host or "").strip().lower().strip("[]")
    is_loopback = host_norm in _LOOPBACK_HOSTS

    if norm_key:
        if no_auth is True:
            raise ValueError("Conflicting auth options: cannot pass both non-empty api_key and no_auth=True")
        return True, norm_key

    if not is_loopback:
        raise ValueError(
            f"Refusing to bind non-loopback host {host!r} without an api_key; "
            "provide api_key / SLIME_API_KEY or bind a loopback host."
        )
    if no_auth is True:
        return False, None
    raise ValueError(
        "Authentication is required unless no_auth=True is explicitly specified on loopback; "
        "set api_key / SLIME_API_KEY or pass no_auth=True."
    )


def _is_loopback_origin(origin: str) -> bool:
    try:
        parsed = urlparse(origin)
    except ValueError:
        return False
    if parsed.scheme != "http":
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if parsed.path not in ("", "/") or parsed.params or parsed.query or parsed.fragment:
        return False
    host = (parsed.hostname or "").lower()
    return host in _LOOPBACK_HOSTS


def _resolve_within(raw_path: Any, workspace_root: Path, *, must_exist: bool = False) -> Path:
    """Resolve `raw_path` and verify it remains strictly inside `workspace_root`."""
    if not isinstance(raw_path, (str, Path)):
        raise ValueError("Local path must be a string")
    raw_str = str(raw_path).strip()
    if not raw_str or "\x00" in raw_str:
        raise ValueError("Local path must be non-empty and contain no NUL bytes")
    cand = Path(raw_str)
    if not cand.is_absolute():
        cand = workspace_root / cand
    if cand.is_symlink():
        raise PermissionError(f"Refusing symlink path: {raw_path!r}")
    resolved = cand.resolve()
    root_resolved = workspace_root.resolve()
    if not resolved.is_relative_to(root_resolved):
        raise PermissionError(f"Path {raw_path!r} escapes configured workspace_root")
    if must_exist and not resolved.is_file():
        raise FileNotFoundError(f"Input file not found inside workspace_root: {raw_path!r}")
    return resolved


def _strip_untrusted_settings(raw: Any) -> Dict[str, Any]:
    """Return a clean settings dict with server-controlled infrastructure keys removed."""
    if not isinstance(raw, dict):
        return {}
    cleaned: Dict[str, Any] = {}
    for k, v in raw.items():
        if k in _UNTRUSTED_INFRA_KEYS:
            continue
        if isinstance(v, dict):
            cleaned[k] = {sk: sv for sk, sv in v.items() if sk not in _UNTRUSTED_INFRA_KEYS}
        else:
            cleaned[k] = v
    return cleaned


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
            "/autorouting/jobs/start": {"post": _op("Start a queued async tscircuit routing job", has_body=True)},
            "/autorouting/jobs/get": {
                "get": _op("Poll async tscircuit job", query_params=("autorouting_job_id",), responses={"200": "Job", "404": "Not found"})
            },
            "/autorouting/jobs/cancel": {"post": _op("Cancel async tscircuit job", has_body=True)},
            "/autorouting/jobs/get_output": {
                "get": _op(
                    "Fetch async tscircuit job traces",
                    query_params=("autorouting_job_id",),
                    responses={"200": "Traces", "202": "Pending", "404": "Not found"},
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
        "description": "Autoroute a Specctra DSN, tscircuit SimpleRouteJson, or confined local KiCad `.kicad_pcb` board.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "dsn": {"type": "string", "description": "Inline Specctra DSN text"},
                "rules": {"type": "string", "description": "Optional inline Specctra .rules text"},
                "kicad_pro": {"type": "string", "description": "Optional inline .kicad_pro JSON text"},
                "kicad_dru": {"type": "string", "description": "Optional inline .kicad_dru text"},
                "srj": {"type": "object", "description": "Inline tscircuit SimpleRouteJson object"},
                "board_path": {"type": "string", "description": "Optional local .kicad_pcb path (requires allow_local_paths)"},
                "out_dir": {"type": "string", "description": "Output directory when routing board_path"},
                "stitch_gnd": {"type": "boolean", "description": "Optional post-route GND stitching vias"},
                "settings": {"type": "object", "description": "Optional RouteConfig overrides"},
            },
        },
    },
    {
        "name": "slime_place",
        "description": "Place a KiCad board inside the configured workspace_root (requires allow_local_paths).",
        "inputSchema": {
            "type": "object",
            "properties": {"board_path": {"type": "string"}, "out_dir": {"type": "string"}},
            "required": ["board_path", "out_dir"],
        },
    },
    {
        "name": "slime_build",
        "description": "Hands-off end-to-end KiCad board completion inside workspace_root (requires allow_local_paths).",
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
        "description": "Run DRC v1 check against an inline DSN/SRJ payload or confined local `.kicad_pcb` file.",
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
        "description": "Audit a routed `.kicad_pcb` inside workspace_root (requires allow_local_paths).",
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
    state: str = "QUEUED"  # QUEUED | READY_TO_START | RUNNING | COMPLETED | PARTIAL | CANCELLED | FAILED
    stage: str = "IDLE"
    created_at: str = field(default_factory=_now_iso)
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    settings: Dict[str, Any] = field(default_factory=dict)
    settings_bytes: int = 0
    input_filename: str = "board.dsn"
    input_bytes: Optional[bytes] = None
    rules_bytes: Optional[bytes] = None
    kicad_sidecars: Dict[str, bytes] = field(default_factory=dict)
    srj_input: Optional[Dict[str, Any]] = None
    srj_input_bytes: int = 0
    output_bytes: Optional[bytes] = None
    output_filename: str = "board.ses"
    output_format: str = "SES"
    output_srj_traces: Optional[List[Dict[str, Any]]] = None
    output_traces_bytes: int = 0
    statistics: Dict[str, Any] = field(default_factory=dict)
    drc: Optional[Dict[str, Any]] = None
    drc_bytes: int = 0
    logs: List[str] = field(default_factory=list)
    error: Optional[str] = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    rev: int = 0

    def approx_bytes(self) -> int:
        total = (
            len(self.input_bytes or b"")
            + len(self.rules_bytes or b"")
            + len(self.output_bytes or b"")
            + self.srj_input_bytes
            + self.settings_bytes
            + self.output_traces_bytes
            + self.drc_bytes
        )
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
        self._max_store_bytes = max(4096, int(max_store_bytes))
        workers = max(1, int(max_concurrent_jobs))
        self._worker_sem = threading.Semaphore(workers)
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="slime-worker")
        self._active_sync_jobs = 0

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    @contextlib.contextmanager
    def worker_slot(self, *, timeout_s: float = 30.0) -> Iterator[None]:
        """Acquire a shared bounded worker slot used by BOTH sync and async solves."""
        acquired = self._worker_sem.acquire(timeout=timeout_s)
        if not acquired:
            raise StoreCapacityError("All routing worker slots are busy")
        with self._lock:
            self._active_sync_jobs += 1
        try:
            yield
        finally:
            with self._lock:
                self._active_sync_jobs = max(0, self._active_sync_jobs - 1)
            self._worker_sem.release()

    def _total_bytes_locked(self) -> int:
        return sum(j.approx_bytes() for j in self._jobs.values())

    def _evict_locked(
        self,
        *,
        protect_jid: Optional[str] = None,
        protect_sid: Optional[str] = None,
        reserve_jobs: int = 0,
        reserve_bytes: int = 0,
    ) -> None:
        # Evict oldest terminal jobs first, then oldest idle QUEUED jobs, NEVER active or protected jobs.
        target_jobs = max(0, self._max_jobs - reserve_jobs)
        target_bytes = max(0, self._max_store_bytes - reserve_bytes)
        total_bytes = self._total_bytes_locked()
        if len(self._jobs) > target_jobs or total_bytes > target_bytes:
            terminal_cands = [
                jid for jid, j in self._jobs.items() if j.state in _TERMINAL_STATES and jid != protect_jid
            ]
            queued_cands = [
                jid
                for jid, j in self._jobs.items()
                if j.state not in _ACTIVE_STATES and j.state not in _TERMINAL_STATES and jid != protect_jid
            ]
            for jid in terminal_cands + queued_cands:
                if len(self._jobs) <= target_jobs and total_bytes <= target_bytes:
                    break
                evicted = self._jobs.pop(jid, None)
                if evicted is not None:
                    total_bytes -= evicted.approx_bytes()

        if len(self._sessions) > self._max_sessions:
            active_sids = {j.session_id for j in self._jobs.values() if j.state in _ACTIVE_STATES}
            if protect_sid:
                active_sids.add(protect_sid)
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
            return sum(1 for j in self._jobs.values() if j.state in _ACTIVE_STATES) + self._active_sync_jobs

    def create_session(self, host: str = "slime") -> _Session:
        with self._lock:
            sid = str(uuid.uuid4())
            sess = _Session(id=sid, host=host)
            self._sessions[sid] = sess
            self._evict_locked(protect_sid=sid)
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
        settings: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        clean_settings = _strip_untrusted_settings(settings) if settings else {}
        settings_bytes = _json_byte_size(clean_settings) if clean_settings else 0
        if settings_bytes > _MAX_JOB_SETTINGS_BYTES:
            raise ValueError(f"Job settings size {settings_bytes} exceeds limit {_MAX_JOB_SETTINGS_BYTES} bytes")
        if clean_settings:
            _settings_to_route_config(clean_settings)
        srj_bytes = _json_byte_size(srj_input) if srj_input is not None else 0
        new_bytes = settings_bytes + srj_bytes

        with self._lock:
            if new_bytes > self._max_store_bytes:
                raise StoreCapacityError(
                    f"Job payload size ({new_bytes} bytes) exceeds max_store_bytes ({self._max_store_bytes} bytes)"
                )
            self._evict_locked(protect_sid=session_id, reserve_jobs=1, reserve_bytes=new_bytes)
            if len(self._jobs) >= self._max_jobs:
                raise StoreCapacityError(
                    f"Job store at capacity ({len(self._jobs)}/{self._max_jobs} active jobs); retry later"
                )
            if self._total_bytes_locked() + new_bytes > self._max_store_bytes:
                raise StoreCapacityError("Job store byte budget exhausted by active jobs; retry later")

            if session_id not in self._sessions:
                self._sessions[session_id] = _Session(id=session_id)
            else:
                self._sessions.move_to_end(session_id)
            jid = str(uuid.uuid4())
            job = _Job(
                id=jid,
                session_id=session_id,
                name=name,
                priority=priority,
                settings=clean_settings,
                settings_bytes=settings_bytes,
                srj_input=srj_input,
                srj_input_bytes=srj_bytes,
            )
            self._jobs[jid] = job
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
        norm_status = status if status in _TERMINAL_STATES else "PARTIAL"
        drc_bytes = _json_byte_size(drc) if drc is not None else 0
        new_bytes = len(output_bytes) + drc_bytes
        with self._lock:
            if new_bytes > self._max_store_bytes:
                raise StoreCapacityError(
                    f"Sync job output size ({new_bytes} bytes) exceeds max_store_bytes ({self._max_store_bytes} bytes)",
                    status_code=507,
                )
            self._evict_locked(protect_sid=session_id, reserve_jobs=1, reserve_bytes=new_bytes)
            if len(self._jobs) >= self._max_jobs:
                raise StoreCapacityError(
                    f"Job store at capacity ({len(self._jobs)}/{self._max_jobs} active jobs); retry later",
                    status_code=429,
                )
            if self._total_bytes_locked() + new_bytes > self._max_store_bytes:
                raise StoreCapacityError(
                    f"Job store byte budget exhausted ({self._total_bytes_locked() + new_bytes} > {self._max_store_bytes} bytes)",
                    status_code=507,
                )
            if session_id not in self._sessions:
                self._sessions[session_id] = _Session(id=session_id)
            else:
                self._sessions.move_to_end(session_id)
            jid = str(uuid.uuid4())
            now = _now_iso()
            job = _Job(
                id=jid,
                session_id=session_id,
                name=name,
                state=norm_status,
                stage="DONE",
                started_at=now,
                finished_at=now,
                output_bytes=output_bytes,
                output_filename=output_filename,
                output_format=output_format,
                drc=drc,
                drc_bytes=drc_bytes,
                statistics=dict(statistics),
                logs=[f"[{now}] synchronous autoroute {norm_status.lower()}"],
                rev=1,
            )
            self._jobs[jid] = job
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
        clean_updates = _strip_untrusted_settings(updates)
        with self._lock:
            job = self._jobs.get(jid)
            if job is None:
                return None, "Job not found"
            if job.state != "QUEUED":
                return None, "Job settings can only be updated while QUEUED"
            merged = {**job.settings, **clean_updates}
            new_s_bytes = _json_byte_size(merged)
            if new_s_bytes > _MAX_JOB_SETTINGS_BYTES:
                return None, f"Job settings exceed limit {_MAX_JOB_SETTINGS_BYTES} bytes"
            try:
                _settings_to_route_config(merged)
            except Exception as exc:
                return None, f"Invalid router settings: {exc}"
            delta = max(0, new_s_bytes - job.settings_bytes)
            if delta > 0:
                self._evict_locked(protect_jid=jid, protect_sid=job.session_id, reserve_bytes=delta)
                if self._total_bytes_locked() + delta > self._max_store_bytes:
                    raise StoreCapacityError("Job store byte budget exhausted; retry later")
            job.settings = merged
            job.settings_bytes = new_s_bytes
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
                prev_len = len(job.input_bytes or b"")
            elif slot == "rules":
                prev_len = len(job.rules_bytes or b"")
            else:
                prev_len = len(job.kicad_sidecars.get(clean_name, b""))
            delta = len(raw) - prev_len
            if delta > 0:
                self._evict_locked(protect_jid=jid, protect_sid=job.session_id, reserve_bytes=delta)
                if self._total_bytes_locked() + delta > self._max_store_bytes:
                    raise StoreCapacityError(
                        f"Upload ({len(raw)} bytes) exceeds remaining store budget (max_store_bytes={self._max_store_bytes})"
                    )
            if slot == "input":
                job.input_filename = clean_name
                job.input_bytes = raw
            elif slot == "rules":
                job.rules_bytes = raw
            else:
                job.kicad_sidecars[clean_name] = raw
            job.rev += 1
            self._jobs.move_to_end(jid)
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

            def _on_progress(ev: Dict[str, Any]) -> None:
                with self._lock:
                    cur = self._jobs.get(jid)
                    if cur is None or cur.state in _TERMINAL_STATES:
                        return
                    if ev.get("stage"):
                        cur.stage = str(ev["stage"]).upper()
                    if "iter" in ev:
                        cur.statistics["iterations"] = ev["iter"]
                    if "conflicts" in ev:
                        cur.statistics["remaining_conflicts"] = ev["conflicts"]
                    cur.rev += 1
                    self._cond.notify_all()

            try:
                cfg = _settings_to_route_config(settings_copy)
                stitch = bool(settings_copy.get("stitch_gnd", False))

                if srj_copy is not None:
                    eff_cfg = resolve_srj_route_config(srj_copy, cfg)
                    eb = srj_to_extracted_board(srj_copy, eff_cfg)
                    result = self._route_fn(eb, eff_cfg, on_progress=_on_progress, cancel_event=cancel_event)
                    traces = merge_retained_srj_traces(
                        srj_copy,
                        result_to_srj_traces(result),
                        lock_existing_copper=bool(eff_cfg.lock_existing_copper),
                    )
                    out_srj = {**srj_copy, "traces": traces}
                    out_payload = {"output_simple_route_json": out_srj, "output_traces": traces}
                    out_bytes = json.dumps(out_payload, allow_nan=False).encode("utf-8")
                    traces_bytes = _json_byte_size(traces)
                    drc_res = srj_traces_to_inmem_result(out_srj, eb)
                    drc_res.unrouted_net_failures = list(result.unrouted_net_failures)
                    drc = make_internal_drc_report(eb, drc_res, source_name=job_name)
                    drc_bytes = _json_byte_size(drc)
                    with self._lock:
                        cur_job = self._jobs.get(jid)
                        if cur_job is None:
                            return
                        cancel_now = bool(result.cancelled or cur_job.cancel_event.is_set())
                        final_state = _classify_route_state(result, cancel_requested=cancel_now)
                        prev_out = len(cur_job.output_bytes or b"") + cur_job.output_traces_bytes + cur_job.drc_bytes
                        new_out = len(out_bytes) + traces_bytes + drc_bytes
                        delta = max(0, new_out - prev_out)
                        self._evict_locked(protect_jid=jid, protect_sid=cur_job.session_id, reserve_bytes=delta)
                        if self._total_bytes_locked() + delta > self._max_store_bytes:
                            cur_job.output_srj_traces = None
                            cur_job.output_traces_bytes = 0
                            cur_job.output_bytes = None
                            cur_job.drc = None
                            cur_job.drc_bytes = 0
                            if cancel_now:
                                cur_job.state = "CANCELLED"
                                cur_job.stage = "DONE"
                                cur_job.error = None
                            else:
                                cur_job.state = "FAILED"
                                cur_job.stage = "ERROR"
                                cur_job.error = (
                                    f"Job output exceeds max_store_bytes "
                                    f"({self._total_bytes_locked() + delta} > {self._max_store_bytes} bytes)"
                                )
                            cur_job.finished_at = _now_iso()
                            cur_job.logs.append(f"[{cur_job.finished_at}] {cur_job.error or 'job cancelled'}")
                            cur_job.rev += 1
                            self._cond.notify_all()
                            return
                        cur_job.output_srj_traces = traces
                        cur_job.output_traces_bytes = traces_bytes
                        cur_job.output_bytes = out_bytes
                        cur_job.output_filename = f"{Path(job_name).stem}.routed.json"
                        cur_job.output_format = "SRJ"
                        cur_job.drc = drc
                        cur_job.drc_bytes = drc_bytes
                        cur_job.statistics = {
                            "duration_seconds": round(time.monotonic() - t0, 4),
                            "track_count": len(result.tracks),
                            "via_count": len(result.vias),
                            "iterations": result.iterations,
                            "remaining_conflicts": result.remaining_conflicts,
                            "unrouted_connections": len(result.unrouted_net_failures),
                            "unrouted_net_failures": [f.to_dict() for f in result.unrouted_net_failures],
                            "converged": result.converged,
                            "cancelled": cancel_now,
                        }
                        cur_job.state = final_state
                        cur_job.stage = "DONE"
                        cur_job.finished_at = _now_iso()
                        cur_job.logs.append(f"[{cur_job.finished_at}] job {cur_job.state.lower()}")
                        cur_job.rev += 1
                        self._cond.notify_all()
                    return

                if not input_bytes:
                    raise ValueError("No input design uploaded for job")

                dsn_text = input_bytes.decode("utf-8", errors="replace")
                dsn = parse_dsn_text(dsn_text)
                pro_txt: Optional[str] = None
                pcb_txt: Optional[str] = None
                dru_txt: Optional[str] = None
                rules_txt = rules_bytes.decode("utf-8", errors="replace") if rules_bytes else None
                for fname, raw in kicad_sidecars.items():
                    suf = Path(fname).suffix.lower()
                    decoded = raw.decode("utf-8", errors="replace")
                    if suf == ".kicad_pro":
                        pro_txt = decoded
                    elif suf == ".kicad_pcb":
                        pcb_txt = decoded
                    elif suf == ".kicad_dru":
                        dru_txt = decoded
                    elif suf == ".rules" and rules_txt is None:
                        rules_txt = decoded
                apply_sidecar_texts(
                    dsn,
                    kicad_pro_text=pro_txt,
                    kicad_pcb_text=pcb_txt,
                    kicad_dru_text=dru_txt,
                    rules_text=rules_txt,
                )
                eff_cfg = resolve_dsn_route_config(dsn, cfg)
                eb = dsn_to_extracted_board(dsn, eff_cfg)
                result = self._route_fn(eb, eff_cfg, on_progress=_on_progress, cancel_event=cancel_event)
                if stitch and not result.cancelled and not cancel_event.is_set():
                    stitched = stitch_gnd_vias(eb, result)
                    if stitched:
                        result.vias.extend(stitched)
                ses_text = write_ses(dsn, result)
                ses_bytes = ses_text.encode("utf-8")
                drc = make_internal_drc_report(eb, result, source_name=input_filename)
                drc_bytes = _json_byte_size(drc)

                with self._lock:
                    cur_job = self._jobs.get(jid)
                    if cur_job is None:
                        return
                    cancel_now = bool(result.cancelled or cur_job.cancel_event.is_set())
                    final_state = _classify_route_state(result, cancel_requested=cancel_now)
                    prev_out = len(cur_job.output_bytes or b"") + cur_job.drc_bytes
                    new_out = len(ses_bytes) + drc_bytes
                    delta = max(0, new_out - prev_out)
                    self._evict_locked(protect_jid=jid, protect_sid=cur_job.session_id, reserve_bytes=delta)
                    if self._total_bytes_locked() + delta > self._max_store_bytes:
                        cur_job.output_bytes = None
                        cur_job.drc = None
                        cur_job.drc_bytes = 0
                        if cancel_now:
                            cur_job.state = "CANCELLED"
                            cur_job.stage = "DONE"
                            cur_job.error = None
                        else:
                            cur_job.state = "FAILED"
                            cur_job.stage = "ERROR"
                            cur_job.error = (
                                f"Job output exceeds max_store_bytes "
                                f"({self._total_bytes_locked() + delta} > {self._max_store_bytes} bytes)"
                            )
                        cur_job.finished_at = _now_iso()
                        cur_job.logs.append(f"[{cur_job.finished_at}] {cur_job.error or 'job cancelled'}")
                        cur_job.rev += 1
                        self._cond.notify_all()
                        return
                    cur_job.output_bytes = ses_bytes
                    cur_job.output_filename = Path(input_filename).with_suffix(".ses").name
                    cur_job.output_format = "SES"
                    cur_job.drc = drc
                    cur_job.drc_bytes = drc_bytes
                    cur_job.statistics = {
                        "duration_seconds": round(time.monotonic() - t0, 4),
                        "track_count": len(result.tracks),
                        "via_count": len(result.vias),
                        "iterations": result.iterations,
                        "remaining_conflicts": result.remaining_conflicts,
                        "unrouted_connections": len(result.unrouted_net_failures),
                        "unrouted_net_failures": [f.to_dict() for f in result.unrouted_net_failures],
                        "converged": result.converged,
                        "cancelled": cancel_now,
                    }
                    cur_job.state = final_state
                    cur_job.stage = "DONE"
                    cur_job.finished_at = _now_iso()
                    cur_job.logs.append(f"[{cur_job.finished_at}] job {cur_job.state.lower()}")
                    cur_job.rev += 1
                    self._cond.notify_all()

            except Exception as exc:
                with self._lock:
                    cur_job = self._jobs.get(jid)
                    if cur_job is None:
                        return
                    if cur_job.cancel_event.is_set():
                        cur_job.state = "CANCELLED"
                        cur_job.stage = "DONE"
                        cur_job.error = None
                        cur_job.finished_at = _now_iso()
                        cur_job.logs.append(f"[{cur_job.finished_at}] job cancelled")
                    else:
                        cur_job.state = "FAILED"
                        cur_job.stage = "ERROR"
                        cur_job.error = str(exc)
                        cur_job.finished_at = _now_iso()
                        cur_job.logs.append(f"[{cur_job.finished_at}] error: {exc}")
                    cur_job.rev += 1
                    self._cond.notify_all()

    def start_job(self, jid: str) -> Optional[Dict[str, Any]]:
        should_submit = False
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
            should_submit = True
        if should_submit:
            self._executor.submit(self._run_job_worker, jid)
        return snap

    def cancel_job(self, jid: str) -> Tuple[Optional[Dict[str, Any]], bool]:
        """Cancel an active/queued job. Returns `(snapshot, was_cancelled)` (`False` if already finished)."""
        with self._lock:
            job = self._jobs.get(jid)
            if job is None:
                return None, False
            if job.state in _TERMINAL_STATES:
                return job.to_public_dict(), False
            job.cancel_event.set()
            if job.state in ("QUEUED", "READY_TO_START"):
                job.state = "CANCELLED"
                job.stage = "DONE"
                job.finished_at = _now_iso()
                job.logs.append(f"[{job.finished_at}] job cancelled before start")
            job.rev += 1
            self._cond.notify_all()
            return job.to_public_dict(), True


def _settings_to_route_config(raw: Any) -> RouteConfig:
    if not isinstance(raw, dict) or not raw:
        return RouteConfig()
    # Accept both native RouteConfig keys and nested Freerouting RouterSettings JSON;
    # ALWAYS strip server-controlled infrastructure keys (`physarum_remote`, `remote_url`).
    clean_raw = _strip_untrusted_settings(raw)
    overrides: Dict[str, Any] = {}
    if "autorouter" in clean_raw and isinstance(clean_raw["autorouter"], dict):
        ar = clean_raw["autorouter"]
        if ar.get("max_passes") is not None:
            mp = int(ar["max_passes"])
            overrides["max_iters"] = 250 if mp == 0 else max(1, mp)
        if ar.get("ignore_net_classes"):
            overrides["ignore_net_classes"] = list(ar["ignore_net_classes"])
        if ar.get("item_order_seed") is not None:
            overrides["seed"] = int(ar["item_order_seed"])
    if "scoring" in clean_raw and isinstance(clean_raw["scoring"], dict):
        sc = clean_raw["scoring"]
        if sc.get("via_costs") is not None:
            overrides["via_cost"] = float(sc["via_costs"])
    valid_keys = {k for k in RouteConfig.to_json_schema()["properties"].keys()} - _UNTRUSTED_INFRA_KEYS
    for k, v in clean_raw.items():
        if k in valid_keys:
            overrides[k] = v
    overrides.pop("physarum_remote", None)
    cfg = RouteConfig.from_dict(overrides)
    cfg.physarum_remote = None
    return cfg


class _SlimeThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 64

    def __init__(self, server_address: Tuple[str, int], handler_cls: type, store: JobStore) -> None:
        self._slime_store = store
        super().__init__(server_address, handler_cls)

    def server_close(self) -> None:
        try:
            self._slime_store.close()
        finally:
            super().server_close()


def make_http_server(
    host: str = "127.0.0.1",
    port: int = 37864,
    *,
    compat: str = "all",
    no_auth: Optional[bool] = None,
    api_key: Optional[str] = None,
    route_fn: Optional[Callable[..., InMemRouteResult]] = None,
    max_body_bytes: int = MAX_WIRE_FRAME_BYTES,
    max_jobs: int = DEFAULT_MAX_JOBS,
    max_sessions: int = DEFAULT_MAX_SESSIONS,
    max_store_bytes: int = DEFAULT_MAX_STORE_BYTES,
    max_concurrent_jobs: int = DEFAULT_MAX_CONCURRENT_JOBS,
    allow_local_paths: bool = False,
    workspace_root: Optional[Path] = None,
    cors_origins: Optional[Sequence[str]] = None,
) -> ThreadingHTTPServer:
    """Create (without blocking) a configured `ThreadingHTTPServer` instance."""
    if compat not in ("all", "freerouting", "tscircuit"):
        raise ValueError(f"Unsupported compat mode: {compat!r}")

    auth_enabled, resolved_api_key = _resolve_auth_policy(host, no_auth, api_key)

    resolved_workspace: Optional[Path] = None
    if allow_local_paths:
        if not auth_enabled:
            raise ValueError(
                "allow_local_paths=True requires authentication (api_key / SLIME_API_KEY); "
                "cannot combine allow_local_paths=True with no_auth=True"
            )
        if workspace_root is None:
            raise ValueError("allow_local_paths=True requires an explicit workspace_root directory")
        ws = Path(workspace_root).resolve()
        if not ws.is_dir():
            raise ValueError(f"workspace_root does not exist or is not a directory: {workspace_root}")
        resolved_workspace = ws

    explicit_cors: Set[str] = {str(o).strip() for o in (cors_origins or ()) if str(o).strip()}
    if "*" in explicit_cors and auth_enabled:
        raise ValueError("Wildcard CORS '*' is forbidden when authentication is enabled")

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

        def send_error(self, code: int, message: Optional[str] = None, explain: Optional[str] = None) -> None:
            self.close_connection = True
            super().send_error(code, message, explain)

        def _base_url(self) -> str:
            raw_host = (self.headers.get("Host") or "").strip()
            if raw_host and _SAFE_HOST_RE.match(raw_host):
                return f"http://{raw_host}"
            srv_port = getattr(self.server, "server_port", port)
            return f"http://{host}:{srv_port}"

        def _allowed_cors_origin(self) -> Optional[str]:
            origin = (self.headers.get("Origin") or "").strip()
            if not origin:
                return None
            if origin in explicit_cors or _is_loopback_origin(origin):
                return origin
            return None

        def _write_cors_headers(self) -> None:
            allowed = self._allowed_cors_origin()
            if allowed is not None:
                self.send_header("Access-Control-Allow-Origin", allowed)
                self.send_header("Vary", "Origin")

        def _send_json(self, code: int, payload: Any, *, close: bool = False) -> None:
            body = json.dumps(payload, allow_nan=False).encode("utf-8")
            should_close = close or (code in _CLOSE_ERROR_CODES)
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self._write_cors_headers()
            if should_close:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, OSError):
                self.close_connection = True

        def _send_empty(self, code: int, *, close: bool = False) -> None:
            should_close = close or (code in _CLOSE_ERROR_CODES)
            self.send_response(code)
            self.send_header("Content-Length", "0")
            self._write_cors_headers()
            if should_close:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()

        def _validate_request_framing(self) -> Optional[Tuple[str, int]]:
            """Centrally validate HTTP/1.1 Transfer-Encoding and Content-Length BEFORE dispatch."""
            raw_te = self.headers.get_all("Transfer-Encoding") or []
            raw_cl = self.headers.get_all("Content-Length") or []
            if raw_te and raw_cl:
                self._send_json(400, {"error": "Cannot combine Transfer-Encoding and Content-Length"}, close=True)
                return None
            if raw_te:
                te_tokens = [tok.strip().lower() for hdr in raw_te for tok in hdr.split(",")]
                if te_tokens != ["chunked"]:
                    code = 400 if (not te_tokens or any(not t for t in te_tokens)) else 501
                    self._send_json(code, {"error": f"Unsupported Transfer-Encoding: {raw_te!r}"}, close=True)
                    return None
                return ("chunked", -1)
            if raw_cl:
                if len(raw_cl) > 1:
                    self._send_json(400, {"error": "Multiple Content-Length headers rejected"}, close=True)
                    return None
                cl_str = raw_cl[0].strip()
                if len(cl_str) > 16 or not _STRICT_CL_RE.match(cl_str):
                    self._send_json(400, {"error": "Invalid Content-Length header"}, close=True)
                    return None
                length = int(cl_str)
                if length > max_body_bytes:
                    self._send_json(413, {"error": f"Request body exceeds {max_body_bytes} bytes"}, close=True)
                    return None
                return ("cl", length)
            return ("none", 0)

        def _read_chunked_body(self) -> Optional[bytes]:
            buf = bytearray()
            while True:
                size_line = self.rfile.readline(1025)
                if not size_line or len(size_line) > 1024 or not _STRICT_CHUNK_LINE_RE.match(size_line):
                    self._send_json(400, {"error": "Malformed chunked encoding header"}, close=True)
                    return None
                chunk_hdr = size_line[:-2].split(b";", 1)[0]
                if len(chunk_hdr) > 16:
                    self._send_json(400, {"error": "Chunked size header too long"}, close=True)
                    return None
                chunk_len = int(chunk_hdr, 16)
                if chunk_len == 0:
                    terminated = False
                    for _ in range(_MAX_TRAILER_LINES + 1):
                        tr = self.rfile.readline(4097)
                        if not tr or len(tr) > 4096 or not tr.endswith(b"\r\n"):
                            self._send_json(400, {"error": "Malformed chunked trailer"}, close=True)
                            return None
                        if tr == b"\r\n":
                            terminated = True
                            break
                        if b":" not in tr[:-2] or tr[:1] in (b" ", b"\t", b":"):
                            self._send_json(400, {"error": "Malformed chunked trailer header"}, close=True)
                            return None
                    if not terminated:
                        self._send_json(400, {"error": "Chunked trailers exceeded limit without blank terminator"}, close=True)
                        return None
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

        def _read_body_bytes(self, framing: Tuple[str, int]) -> Optional[bytes]:
            mode, length = framing
            if mode == "chunked":
                return self._read_chunked_body()
            if mode == "none" or length == 0:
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

        def _read_json(self, framing: Tuple[str, int]) -> Optional[Dict[str, Any]]:
            raw = self._read_body_bytes(framing)
            if raw is None:
                return None
            if not raw.strip():
                return {}
            try:
                obj = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
                self._send_json(400, {"error": f"Invalid JSON body: {exc}"}, close=True)
                return None
            if not isinstance(obj, dict):
                self._send_json(400, {"error": "JSON body must be an object"}, close=True)
                return None
            return obj

        def _check_auth(self, path: str) -> bool:
            if not auth_enabled:
                return True
            if (
                path.startswith("/v1/system/")
                or path.startswith("/openapi/")
                or path == "/.well-known/agent.json"
            ):
                return True
            auth = self.headers.get("Authorization", "")
            expected = f"Bearer {resolved_api_key}"
            if hmac.compare_digest(auth.encode("utf-8"), expected.encode("utf-8")):
                return True
            # Close persistent connection so any unread request body cannot desync HTTP/1.1 framing.
            self._send_json(401, {"error": "Unauthorized"}, close=True)
            return False

        def _check_origin_for_mutation(self) -> bool:
            """In no_auth=True mode, reject state-changing requests carrying a non-loopback Origin."""
            if auth_enabled:
                return True
            raw_origin = (self.headers.get("Origin") or "").strip()
            if not raw_origin:
                return True
            if _is_loopback_origin(raw_origin):
                return True
            self._send_json(403, {"error": "Cross-origin state-changing request forbidden in no_auth mode"}, close=True)
            return False

        def _require_local_path(self, raw_path: Any, *, label: str, must_exist: bool = False) -> Path:
            if not auth_enabled or not allow_local_paths or resolved_workspace is None:
                raise PermissionError(
                    f"Local filesystem access ({label}) is disabled; start server with authentication, "
                    "allow_local_paths=True, and workspace_root"
                )
            return _resolve_within(raw_path, resolved_workspace, must_exist=must_exist)

        def do_DELETE(self) -> None:
            if not self._check_origin_for_mutation():
                return
            self._send_json(405, {"error": "Method Not Allowed"}, close=True)

        def do_PATCH(self) -> None:
            self._send_json(405, {"error": "Method Not Allowed"}, close=True)

        def do_HEAD(self) -> None:
            self._send_empty(405, close=True)

        def do_OPTIONS(self) -> None:
            framing = self._validate_request_framing()
            if framing is None:
                return
            has_unread_body = framing[0] == "chunked" or framing[1] > 0
            raw_origin = (self.headers.get("Origin") or "").strip()
            if raw_origin and self._allowed_cors_origin() is None:
                self._send_json(403, {"error": "Origin not allowed"}, close=True)
                return
            self.send_response(204)
            self._write_cors_headers()
            self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, OPTIONS")
            self.send_header(
                "Access-Control-Allow-Headers",
                "Content-Type, Authorization, Freerouting-Profile-ID, Freerouting-Environment-Host",
            )
            self.send_header("Content-Length", "0")
            if has_unread_body:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()

        def do_GET(self) -> None:
            framing = self._validate_request_framing()
            if framing is None:
                return
            has_unread_body = framing[0] == "chunked" or framing[1] > 0
            if has_unread_body:
                self.close_connection = True

            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            if not self._check_auth(path):
                return

            if path == "/.well-known/agent.json":
                self._send_json(200, _agent_card(self._base_url()), close=has_unread_body)
                return
            if path == "/openapi/openapi.json":
                self._send_json(200, build_openapi_spec(self._base_url()), close=has_unread_body)
                return

            if allow_fr:
                if path == "/v1/system/status":
                    self._send_json(200, _system_status(store.session_count(), store.active_job_count()), close=has_unread_body)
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
                        close=has_unread_body,
                    )
                    return
                if path == "/v1/sessions/list":
                    self._send_json(200, store.list_sessions(), close=has_unread_body)
                    return
                m = re.fullmatch(r"/v1/sessions/([^/]+)", path)
                if m:
                    sess = store.get_session_snapshot(m.group(1))
                    if not sess:
                        self._send_json(404, {"error": "Session not found"}, close=has_unread_body)
                        return
                    self._send_json(200, sess, close=has_unread_body)
                    return
                m = re.fullmatch(r"/v1/jobs/list/([^/]+)", path)
                if m:
                    self._send_json(200, store.list_job_snapshots(m.group(1)), close=has_unread_body)
                    return
                m = re.fullmatch(r"/v1/jobs/([^/]+)", path)
                if m:
                    snap = store.snapshot_job(m.group(1))
                    if not snap:
                        self._send_json(404, {"error": "Job not found"}, close=has_unread_body)
                        return
                    self._send_json(200, snap, close=has_unread_body)
                    return
                m = re.fullmatch(r"/v1/jobs/([^/]+)/output", path)
                if m:
                    snap = store.get_job_output_snapshot(m.group(1))
                    if not snap:
                        self._send_json(404, {"error": "Job not found"}, close=has_unread_body)
                        return
                    raw = snap["output_bytes"]
                    if raw is None:
                        if snap["state"] in ("FAILED", "CANCELLED"):
                            self._send_json(400, {"error": snap["error"] or f"Job {snap['state']}"}, close=True)
                        else:
                            self._send_empty(204, close=has_unread_body)
                        return
                    payload = {
                        "job_id": snap["id"],
                        "state": snap["state"],
                        "partial": snap["state"] == "PARTIAL",
                        "data": base64.b64encode(raw).decode("ascii"),
                        "size": len(raw),
                        "crc32": zlib.crc32(raw) & 0xFFFFFFFF,
                        "format": snap["output_format"],
                        "statistics": snap["statistics"],
                        "filename": snap["output_filename"],
                        "path": snap["output_filename"],
                    }
                    code = 202 if snap["state"] == "RUNNING" else 200
                    self._send_json(code, payload, close=has_unread_body)
                    return
                m = re.fullmatch(r"/v1/jobs/([^/]+)/output/stream", path)
                if m:
                    jid = m.group(1)
                    snap = store.get_job_output_snapshot(jid)
                    if not snap:
                        self._send_json(404, {"error": "Job not found"}, close=has_unread_body)
                        return
                    self.close_connection = True
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Accel-Buffering", "no")
                    self._write_cors_headers()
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
                                ev: Dict[str, Any] = {
                                    "job_id": snap["id"],
                                    "state": snap["state"],
                                    "stage": snap["stage"],
                                    "rev": snap["rev"],
                                    "format": snap["output_format"],
                                    "statistics": snap["statistics"],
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
                        self._send_json(404, {"error": "Job not found"}, close=has_unread_body)
                        return
                    self._send_json(200, logs, close=has_unread_body)
                    return
                m = re.fullmatch(r"/v1/jobs/([^/]+)/drc", path)
                if m:
                    found, drc = store.get_job_drc(m.group(1))
                    if not found or drc is None:
                        self._send_json(404, {"error": "DRC report not available"}, close=has_unread_body)
                        return
                    if qs.get("compact", [""])[0].lower() == "true":
                        self._send_json(200, summarize_drc_report(drc), close=has_unread_body)
                    else:
                        self._send_json(200, drc, close=has_unread_body)
                    return
                m = re.fullmatch(r"/v1/jobs/([^/]+)/drc/summary", path)
                if m:
                    found, drc = store.get_job_drc(m.group(1))
                    if not found or drc is None:
                        self._send_json(404, {"error": "DRC report not available"}, close=has_unread_body)
                        return
                    self._send_json(200, summarize_drc_report(drc), close=has_unread_body)
                    return

            if allow_srj:
                if path == "/autorouting/jobs/get":
                    jid = qs.get("autorouting_job_id", [""])[0]
                    snap = store.snapshot_job(jid)
                    if not snap:
                        self._send_json(404, {"error": {"message": "Job not found"}}, close=has_unread_body)
                        return
                    state = snap["state"]
                    is_partial = state == "PARTIAL"
                    is_cancelled = state == "CANCELLED"
                    has_error = state in ("FAILED", "PARTIAL")
                    err_msg = snap["error"] or ("Routing did not fully converge (partial result)" if is_partial else None)
                    self._send_json(
                        200,
                        {
                            "autorouting_job": {
                                "autorouting_job_id": snap["id"],
                                "state": state,
                                "is_running": state in _ACTIVE_STATES,
                                "is_finished": state in _TERMINAL_STATES,
                                "is_partial": is_partial,
                                "is_cancelled": is_cancelled,
                                "has_error": has_error,
                                "error_message": err_msg,
                            }
                        },
                        close=has_unread_body,
                    )
                    return
                if path == "/autorouting/jobs/get_output":
                    jid = qs.get("autorouting_job_id", [""])[0]
                    snap = store.get_job_output_snapshot(jid)
                    if not snap:
                        self._send_json(404, {"error": {"message": "Job not found"}}, close=has_unread_body)
                        return
                    state = snap["state"]
                    is_finished = state in _TERMINAL_STATES
                    code = 200 if is_finished else 202
                    self._send_json(
                        code,
                        {
                            "autorouting_job_output": {
                                "output_pcb_traces": snap["output_srj_traces"] or [],
                                "state": state,
                                "is_finished": is_finished,
                                "is_partial": state == "PARTIAL",
                                "is_cancelled": state == "CANCELLED",
                            }
                        },
                        close=has_unread_body,
                    )
                    return

            self._send_json(404, {"error": f"Unknown path: {path}"}, close=has_unread_body)

        def do_POST(self) -> None:
            framing = self._validate_request_framing()
            if framing is None:
                return
            if not self._check_origin_for_mutation():
                return
            parsed = urlparse(self.path)
            path = parsed.path
            if not self._check_auth(path):
                return
            body = self._read_json(framing)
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
                    try:
                        job = store.enqueue_job(
                            sid,
                            str(body.get("name") or "board"),
                            str(body.get("priority") or "NORMAL"),
                            settings=body.get("router_settings") if isinstance(body.get("router_settings"), dict) else None,
                        )
                    except StoreCapacityError as exc:
                        self._send_json(429, {"error": str(exc)})
                        return
                    except ValueError as exc:
                        self._send_json(400, {"error": str(exc)}, close=True)
                        return
                    self._send_json(200, job)
                    return
                m = re.fullmatch(r"/v1/jobs/([^/]+)/settings", path)
                if m:
                    try:
                        snap, err = store.update_job_settings(m.group(1), body)
                    except StoreCapacityError as exc:
                        self._send_json(429, {"error": str(exc)})
                        return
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
                    try:
                        res, err = store.attach_job_upload(jid, slot, fname, raw)
                    except StoreCapacityError as exc:
                        self._send_json(429, {"error": str(exc)})
                        return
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
                        raw_settings = body.get("settings") or body.get("router_settings") or {}
                        cfg = _settings_to_route_config(raw_settings)
                        eff_cfg = resolve_srj_route_config(srj, cfg)
                        with store.worker_slot():
                            eb = srj_to_extracted_board(srj, eff_cfg)
                            result = store._route_fn(eb, eff_cfg)
                        traces = merge_retained_srj_traces(
                            srj,
                            result_to_srj_traces(result),
                            lock_existing_copper=bool(eff_cfg.lock_existing_copper),
                        )
                        out_srj = dict(srj)
                        out_srj["traces"] = traces
                        status = _classify_route_state(result)
                        self._send_json(
                            200,
                            {
                                "autorouting_result": {
                                    "output_simple_route_json": out_srj,
                                    "output_traces": traces,
                                    "status": status,
                                    "converged": bool(result.converged),
                                    "is_partial": status == "PARTIAL",
                                    "unrouted_net_failures": [f.to_dict() for f in result.unrouted_net_failures],
                                }
                            },
                        )
                    except StoreCapacityError as exc:
                        self._send_json(503, {"error": {"message": str(exc)}})
                    except ValueError as exc:
                        self._send_json(400, {"error": {"message": str(exc)}})
                    except Exception as exc:
                        self._send_json(500, {"error": {"message": str(exc)}})
                    return
                if path == "/autorouting/jobs/create":
                    srj = body.get("input_simple_route_json")
                    if not isinstance(srj, dict):
                        self._send_json(400, {"error": {"message": "input_simple_route_json object required"}})
                        return
                    raw_settings = body.get("settings") if body.get("settings") is not None else body.get("router_settings")
                    if raw_settings is not None and not isinstance(raw_settings, dict):
                        self._send_json(400, {"error": {"message": "settings must be a JSON object"}})
                        return
                    sess = store.create_session(host="tscircuit")
                    try:
                        job_snap = store.enqueue_job(
                            sess.id,
                            str(body.get("display_name") or "srj"),
                            srj_input=srj,
                            settings=raw_settings,
                        )
                    except StoreCapacityError as exc:
                        self._send_json(429, {"error": {"message": str(exc)}})
                        return
                    except ValueError as exc:
                        self._send_json(400, {"error": {"message": str(exc)}})
                        return
                    jid = job_snap["id"]
                    if body.get("autostart", True):
                        started = store.start_job(jid)
                        if started is not None:
                            job_snap = started
                    self._send_json(
                        200,
                        {
                            "autorouting_job": {
                                "autorouting_job_id": jid,
                                "state": job_snap["state"],
                                "is_running": job_snap["state"] in _ACTIVE_STATES,
                            }
                        },
                    )
                    return
                if path == "/autorouting/jobs/start":
                    jid = str(body.get("autorouting_job_id") or "")
                    snap = store.start_job(jid)
                    if not snap:
                        self._send_json(404, {"error": {"message": "Job not found"}})
                        return
                    self._send_json(
                        200,
                        {
                            "autorouting_job": {
                                "autorouting_job_id": snap["id"],
                                "state": snap["state"],
                                "is_running": snap["state"] in _ACTIVE_STATES,
                            }
                        },
                    )
                    return
                if path == "/autorouting/jobs/cancel":
                    jid = str(body.get("autorouting_job_id") or "")
                    snap, was_cancelled = store.cancel_job(jid)
                    if not snap:
                        self._send_json(404, {"error": {"message": "Job not found"}})
                        return
                    self._send_json(
                        200,
                        {
                            "autorouting_job": {
                                "autorouting_job_id": snap["id"],
                                "state": snap["state"],
                                "is_cancelled": bool(was_cancelled),
                            }
                        },
                    )
                    return

            self._send_json(404, {"error": f"Unknown path: {path}"})

        def do_PUT(self) -> None:
            framing = self._validate_request_framing()
            if framing is None:
                return
            if not self._check_origin_for_mutation():
                return
            parsed = urlparse(self.path)
            path = parsed.path
            if not self._check_auth(path):
                return
            # Drain any optional PUT body so HTTP/1.1 keep-alive stays aligned.
            if self._read_body_bytes(framing) is None:
                return
            if allow_fr or allow_srj:
                m = re.fullmatch(r"/v1/jobs/([^/]+)/start", path)
                if m and allow_fr:
                    snap = store.start_job(m.group(1))
                    if not snap:
                        self._send_json(404, {"error": "Job not found"})
                        return
                    self._send_json(200, snap)
                    return
                m = re.fullmatch(r"/v1/jobs/([^/]+)/cancel", path)
                if m and allow_fr:
                    snap, _was_cancelled = store.cancel_job(m.group(1))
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
                dsn = parse_dsn_text(file_content)
                apply_sidecar_texts(
                    dsn,
                    kicad_pro_text=body.get("kicad_pro_content") if isinstance(body.get("kicad_pro_content"), str) else None,
                    kicad_pcb_text=body.get("kicad_pcb_content") if isinstance(body.get("kicad_pcb_content"), str) else None,
                    kicad_dru_text=body.get("kicad_dru_content") if isinstance(body.get("kicad_dru_content"), str) else None,
                    rules_text=body.get("rules_content") if isinstance(body.get("rules_content"), str) else None,
                )
                eff_cfg = resolve_dsn_route_config(dsn, cfg)
                with store.worker_slot():
                    eb = dsn_to_extracted_board(dsn, eff_cfg)
                    result = store._route_fn(eb, eff_cfg)
                    if stitch and not result.cancelled:
                        stitched = stitch_gnd_vias(eb, result)
                        if stitched:
                            result.vias.extend(stitched)
                    ses_text = write_ses(dsn, result)
                    drc = make_internal_drc_report(eb, result, source_name=dsn.name)
                    drc_sum = summarize_drc_report(drc)
                duration_s = round(time.monotonic() - t0, 4)
                status = _classify_route_state(result)
                sid = str(uuid.uuid4())
                jid = store.record_sync_job(
                    sid,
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
                        "session_id": sid,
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
            except StoreCapacityError as exc:
                self._send_json(exc.status_code, {"error": str(exc)})
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

        def _handle_mcp(self, body: Dict[str, Any]) -> None:
            def _rpc_err(err_id: Any, code: int, message: str) -> None:
                self._send_json(200, {"jsonrpc": "2.0", "id": err_id, "error": {"code": code, "message": message}})

            if body.get("jsonrpc") != "2.0":
                _rpc_err(None, -32600, "Invalid Request: 'jsonrpc' must be '2.0'")
                return
            raw_method = body.get("method")
            if not isinstance(raw_method, str) or not raw_method.strip():
                _rpc_err(None, -32600, "Invalid Request: 'method' must be a non-empty string")
                return
            method = raw_method

            is_notification = "id" not in body
            rpc_id: Any = None
            if not is_notification:
                rpc_id = body["id"]
                if rpc_id is not None and (isinstance(rpc_id, bool) or not isinstance(rpc_id, (str, int))):
                    _rpc_err(None, -32600, "Invalid Request: 'id' must be a string, integer, or null")
                    return

            raw_params = body.get("params")
            if raw_params is not None and not isinstance(raw_params, dict):
                if is_notification:
                    self._send_empty(204)
                else:
                    _rpc_err(rpc_id, -32602, "Invalid params: 'params' must be an object")
                return
            params: Dict[str, Any] = raw_params if isinstance(raw_params, dict) else {}

            if is_notification:
                # Per JSON-RPC 2.0 specification, notifications MUST NOT receive a JSON-RPC reply body.
                self._send_empty(204)
                return

            def _ok(result_obj: Any) -> None:
                self._send_json(200, {"jsonrpc": "2.0", "id": rpc_id, "result": result_obj})

            def _err(code: int, message: str) -> None:
                _rpc_err(rpc_id, code, message)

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
                if raw_args is not None and not isinstance(raw_args, dict):
                    _err(-32602, "Invalid params: tool arguments must be an object")
                    return
                args: Dict[str, Any] = raw_args if isinstance(raw_args, dict) else {}
                try:
                    if name == "slime_status":
                        res: Any = {
                            **_system_status(store.session_count(), store.active_job_count()),
                            "job_count": store.job_count(),
                        }
                    elif name == "slime_route":
                        if args.get("board_path") is not None or args.get("out_dir") is not None:
                            if not args.get("board_path"):
                                raise ValueError("slime_route requires `board_path` when `out_dir` is specified")
                            bp = self._require_local_path(args["board_path"], label="board_path", must_exist=True)
                            raw_out = args.get("out_dir") or (bp.parent / "slime-route-out")
                            out_dir = self._require_local_path(raw_out, label="out_dir", must_exist=False)
                            if resolved_workspace is not None and out_dir == resolved_workspace:
                                raise PermissionError("out_dir must be a subdirectory inside workspace_root")
                            cfg = _settings_to_route_config(args.get("settings") or {})
                            from slime.route.solver import route_board

                            with store.worker_slot():
                                res = route_board(bp, out_dir, cfg=cfg)
                        elif args.get("dsn"):
                            cfg = _settings_to_route_config(args.get("settings") or {})
                            dsn = parse_dsn_text(str(args["dsn"]))
                            apply_sidecar_texts(
                                dsn,
                                kicad_pro_text=args.get("kicad_pro") if isinstance(args.get("kicad_pro"), str) else None,
                                kicad_dru_text=args.get("kicad_dru") if isinstance(args.get("kicad_dru"), str) else None,
                                rules_text=args.get("rules") if isinstance(args.get("rules"), str) else None,
                            )
                            eff_cfg = resolve_dsn_route_config(dsn, cfg)
                            with store.worker_slot():
                                eb = dsn_to_extracted_board(dsn, eff_cfg)
                                rr = store._route_fn(eb, eff_cfg)
                                if args.get("stitch_gnd") and not rr.cancelled:
                                    stitched = stitch_gnd_vias(eb, rr)
                                    if stitched:
                                        rr.vias.extend(stitched)
                            res = {
                                "ses": write_ses(dsn, rr),
                                "status": _classify_route_state(rr),
                                "converged": rr.converged,
                                "tracks": len(rr.tracks),
                                "vias": len(rr.vias),
                            }
                        elif args.get("srj"):
                            cfg = _settings_to_route_config(args.get("settings") or {})
                            eff_cfg = resolve_srj_route_config(args["srj"], cfg)
                            with store.worker_slot():
                                eb = srj_to_extracted_board(args["srj"], eff_cfg)
                                rr = store._route_fn(eb, eff_cfg)
                            res = {
                                "output_traces": merge_retained_srj_traces(
                                    args["srj"],
                                    result_to_srj_traces(rr),
                                    lock_existing_copper=bool(eff_cfg.lock_existing_copper),
                                ),
                                "status": _classify_route_state(rr),
                                "converged": rr.converged,
                            }
                        else:
                            raise ValueError("slime_route requires `dsn`, `srj`, or `board_path`")
                    elif name == "slime_drc":
                        if args.get("board_path") is not None:
                            bp = self._require_local_path(args["board_path"], label="board_path", must_exist=True)
                            from slime._kicad import run_kicad_drc

                            with tempfile.TemporaryDirectory(prefix="slime-mcp-drc-") as td:
                                res = run_kicad_drc(
                                    bp,
                                    Path(td) / "drc.json",
                                    refill_zones=False,
                                    readonly_verify=True,
                                )
                        elif args.get("dsn"):
                            dsn = parse_dsn_text(str(args["dsn"]))
                            eb = dsn_to_extracted_board(dsn)
                            existing = dsn_existing_copper_result(dsn, eb)
                            res = make_internal_drc_report(eb, existing, source_name=dsn.name)
                            if not existing.tracks and not existing.vias:
                                res["checked_copper"] = False
                                res["status"] = "unrouted" if res.get("unconnected_items") else "unsupported"
                            res["summary"] = summarize_drc_report(res)
                        elif args.get("srj"):
                            eb = srj_to_extracted_board(args["srj"])
                            existing = srj_traces_to_inmem_result(args["srj"], eb)
                            res = make_internal_drc_report(eb, existing, source_name="inline.srj.json")
                            if not existing.tracks and not existing.vias:
                                res["checked_copper"] = False
                                res["status"] = "unrouted" if res.get("unconnected_items") else "unsupported"
                            res["summary"] = summarize_drc_report(res)
                        else:
                            raise ValueError("slime_drc requires `dsn`, `srj`, or `board_path`")
                    elif name == "slime_place":
                        if "board_path" not in args or "out_dir" not in args:
                            raise ValueError("slime_place requires `board_path` and `out_dir`")
                        bp = self._require_local_path(args["board_path"], label="board_path", must_exist=True)
                        out_dir = self._require_local_path(args["out_dir"], label="out_dir", must_exist=False)
                        if resolved_workspace is not None and out_dir == resolved_workspace:
                            raise PermissionError("out_dir must be a subdirectory inside workspace_root")
                        from slime.pipeline import plan_board

                        with store.worker_slot():
                            art = plan_board(bp, out_dir=out_dir)
                        res = {
                            "ok": bool(art.report.get("ok", False)) if isinstance(art.report, dict) else False,
                            "out_dir": str(out_dir),
                            "placed_pcb": str(art.placed_pcb) if art.placed_pcb else None,
                        }
                    elif name == "slime_build":
                        if "board_path" not in args or "out_dir" not in args:
                            raise ValueError("slime_build requires `board_path` and `out_dir`")
                        bp = self._require_local_path(args["board_path"], label="board_path", must_exist=True)
                        out_dir = self._require_local_path(args["out_dir"], label="out_dir", must_exist=False)
                        if resolved_workspace is not None and out_dir == resolved_workspace:
                            raise PermissionError("out_dir must be a subdirectory inside workspace_root")
                        cfg = _settings_to_route_config(args.get("settings") or {})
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
                        with store.worker_slot():
                            if callable(build_fn):
                                built = build_fn(bp, out_dir, place=place_mode, route_cfg=cfg, silk=silk_on)
                                res = (
                                    built.to_dict()
                                    if hasattr(built, "to_dict")
                                    else (built if isinstance(built, dict) else {"out_dir": str(out_dir)})
                                )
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
                        if "board_path" not in args:
                            raise ValueError("slime_audit requires `board_path`")
                        bp = self._require_local_path(args["board_path"], label="board_path", must_exist=True)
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

    return _SlimeThreadingHTTPServer((host, port), SlimeCompatHandler, store)


def serve(
    host: str = "127.0.0.1",
    port: int = 37864,
    *,
    compat: str = "all",
    no_auth: Optional[bool] = None,
    api_key: Optional[str] = None,
    allow_local_paths: bool = False,
    workspace_root: Optional[Path] = None,
    cors_origins: Optional[Sequence[str]] = None,
) -> None:
    """Start the blocking HTTP compatibility server."""
    srv = make_http_server(
        host=host,
        port=port,
        compat=compat,
        no_auth=no_auth,
        api_key=api_key,
        allow_local_paths=allow_local_paths,
        workspace_root=workspace_root,
        cors_origins=cors_origins,
    )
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
    parser.add_argument("--no-auth", action="store_true", default=False, help="Explicitly disable Bearer token auth (loopback only)")
    parser.add_argument("--api-key", default=None, help="Bearer API key (or set SLIME_API_KEY)")
    parser.add_argument("--allow-local-paths", action="store_true", default=False, help="Enable confined local filesystem paths on MCP tools")
    parser.add_argument("--workspace-root", type=Path, default=None, help="Workspace directory confining local MCP paths")
    parser.add_argument("--cors-origin", action="append", default=[], help="Allowed CORS Origin (repeatable)")
    args = parser.parse_args(argv)
    effective_key = args.api_key if args.api_key is not None else (None if args.no_auth else os.environ.get("SLIME_API_KEY"))
    try:
        serve(
            host=args.host,
            port=args.port,
            compat=args.compat,
            no_auth=args.no_auth,
            api_key=effective_key,
            allow_local_paths=args.allow_local_paths,
            workspace_root=args.workspace_root,
            cors_origins=args.cors_origin,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
