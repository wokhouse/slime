"""Thin pure-IPC KiCad 9/10/11 plugin entrypoint for slime (zero SWIG `pcbnew` import)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

NM_PER_MM = 1_000_000
DEFAULT_TIMEOUT_S = 600.0

_SEXPR_OUTSIDE_RE = re.compile(r'[()";]')
_SEXPR_STR_RE = re.compile(r'["\\]')
_WS_RE = re.compile(r"\s+")
_ATOM_RE = re.compile(r'[^\s()"]+')


def _resolve_slime_cli(explicit: Optional[str] = None) -> List[str]:
    """Locate a local `slime` CLI command (`--cli`, `SLIME_CLI`, PATH, or `python -m slime`)."""
    raw = (explicit or os.environ.get("SLIME_CLI", "")).strip()
    if raw:
        return [raw]
    for cand in ("slime", "slime-freerouting"):
        found = shutil.which(cand)
        if found:
            return [found]
    return [sys.executable, "-B", "-m", "slime"]


def _connect_kicad() -> Tuple[Any, Optional[str]]:
    """Connect to the running KiCad IPC API server using `KICAD_API_SOCKET` / `KICAD_API_TOKEN`."""
    try:
        from kipy import KiCad
    except ImportError:
        return (
            None,
            "kicad-python (`kipy`) is not installed in this plugin environment. "
            "Install `kicad-python>=0.3.0` from requirements.txt.",
        )

    socket_path = os.environ.get("KICAD_API_SOCKET", "").strip()
    token = os.environ.get("KICAD_API_TOKEN", "").strip()
    if not socket_path:
        return (
            None,
            "KICAD_API_SOCKET is not set. Enable KiCad IPC API in "
            "Preferences -> Plugins -> Enable KiCad API and launch this action from KiCad.",
        )

    try:
        kwargs: Dict[str, Any] = {"socket_path": socket_path}
        if token:
            kwargs["token"] = token
        kicad = KiCad(**kwargs)
        kicad.ping()
        return kicad, None
    except Exception as exc:
        return (
            None,
            f"Failed to connect to KiCad IPC API at {socket_path}: {exc}. "
            "Verify Preferences -> Plugins -> Enable KiCad API is enabled.",
        )


def _board_file_path(board: Any) -> Optional[Path]:
    """Best-effort resolution of the active `.kicad_pcb` path from a `kipy.board.Board`."""
    try:
        proj = board.get_project()
        proj_dir = Path(proj.path)
        name = str(board.name)
        cand = proj_dir / name if name.endswith(".kicad_pcb") else proj_dir / f"{name}.kicad_pcb"
        if cand.is_file():
            return cand
        pcbs = sorted(proj_dir.glob("*.kicad_pcb"))
        if len(pcbs) == 1:
            return pcbs[0]
    except Exception:
        pass
    return None


def _run_daemon_route(
    cli_cmd: List[str],
    srj_or_dsn_payload: Dict[str, Any],
    timeout_s: float = 300.0,
) -> Dict[str, Any]:
    """Send a single `route` request over `--cli.daemon=stdio` / `slime daemon` NDJSON protocol v1."""
    exe_name = Path(cli_cmd[-1]).name.lower() if cli_cmd else ""
    if exe_name == "slime" or (len(cli_cmd) >= 2 and cli_cmd[-2:] == ["-m", "slime"]):
        cmd = [*cli_cmd, "daemon"]
    else:
        cmd = [*cli_cmd, "--cli.daemon=stdio"]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    if proc.stdin is None or proc.stdout is None:
        proc.kill()
        raise RuntimeError("Failed to open stdio pipes for slime daemon")
    try:
        ready_line = proc.stdout.readline()
        if not ready_line:
            raise RuntimeError("slime daemon closed stdout before sending ready frame")
        req = {"id": "kicad-ipc-1", "type": "route", **srj_or_dsn_payload}
        proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()

        result_frame: Optional[Dict[str, Any]] = None
        while True:
            line = proc.stdout.readline()
            if not line:
                break
            frame = json.loads(line)
            if frame.get("type") == "progress":
                stage = frame.get("stage", "route")
                it = frame.get("iter", "")
                conf = frame.get("conflicts", "")
                print(f"slime-kicad-ipc: [{stage}] iter={it} conflicts={conf}", file=sys.stderr, flush=True)
            elif frame.get("type") == "result" and frame.get("id") == "kicad-ipc-1":
                result_frame = frame
                break
        proc.stdin.write(json.dumps({"id": "kicad-ipc-bye", "type": "shutdown"}) + "\n")
        proc.stdin.flush()
        proc.wait(timeout=min(10.0, timeout_s))
        if result_frame is None:
            raise RuntimeError("slime daemon exited without returning a result frame")
        return result_frame
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()


# --- Zero-dependency quote- and paren-aware S-expression helpers (no slime/pcbnew import) ---


def _skip_str(text: str, pos: int) -> int:
    n = len(text)
    while pos < n:
        m = _SEXPR_STR_RE.search(text, pos)
        if m is None:
            return n
        if text[m.start()] == "\\":
            pos = m.end() + 1
        else:
            return m.end()
    return n


def _iter_root_blocks(text: str, wanted_heads: frozenset[str]) -> List[Tuple[str, str]]:
    """Return `(head, block_str)` for top-level children of `(kicad_pcb ...)` whose head is in `wanted_heads`."""
    n = len(text)
    pos = text.find("(")
    if pos < 0:
        return []
    pos += 1
    m_ws = _WS_RE.match(text, pos)
    if m_ws:
        pos = m_ws.end()
    m_root = _ATOM_RE.match(text, pos)
    if m_root:
        pos = m_root.end()

    out: List[Tuple[str, str]] = []
    depth = 1
    child_start = -1
    child_head = ""

    while pos < n:
        m = _SEXPR_OUTSIDE_RE.search(text, pos)
        if m is None:
            break
        idx = m.start()
        ch = text[idx]
        if ch == '"':
            pos = _skip_str(text, idx + 1)
            continue
        if ch == ";":
            if idx == 0 or text[idx - 1].isspace():
                nl = text.find("\n", idx + 1)
                pos = n if nl < 0 else nl + 1
            else:
                pos = idx + 1
            continue
        if ch == "(":
            depth += 1
            if depth == 2:
                child_start = idx
                j = idx + 1
                m_ws2 = _WS_RE.match(text, j)
                if m_ws2:
                    j = m_ws2.end()
                m_hd = _ATOM_RE.match(text, j)
                child_head = m_hd.group(0) if m_hd else ""
            pos = idx + 1
            continue
        # ch == ")"
        if depth == 2 and child_start >= 0:
            if child_head in wanted_heads:
                out.append((child_head, text[child_start : idx + 1]))
            child_start = -1
            child_head = ""
        depth -= 1
        if depth <= 0:
            break
        pos = idx + 1
    return out


def _parse_block(block: str) -> List[Any]:
    """Parse one small balanced KiCad S-expression block into nested lists/strings."""
    n = len(block)
    i = 0
    stack: List[List[Any]] = []
    roots: List[Any] = []
    while i < n:
        m_ws = _WS_RE.match(block, i)
        if m_ws:
            i = m_ws.end()
            if i >= n:
                break
        ch = block[i]
        if ch == "(":
            lst: List[Any] = []
            (stack[-1] if stack else roots).append(lst)
            stack.append(lst)
            i += 1
        elif ch == ")":
            if stack:
                stack.pop()
            i += 1
        elif ch == '"':
            i += 1
            buf: List[str] = []
            while i < n:
                c = block[i]
                if c == "\\" and i + 1 < n:
                    buf.append(block[i + 1])
                    i += 2
                    continue
                if c == '"':
                    i += 1
                    break
                buf.append(c)
                i += 1
            (stack[-1] if stack else roots).append("".join(buf))
        else:
            m_a = _ATOM_RE.match(block, i)
            if m_a is None:
                i += 1
                continue
            (stack[-1] if stack else roots).append(m_a.group(0))
            i = m_a.end()
    return roots[0] if roots and isinstance(roots[0], list) else []


def _subform(node: List[Any], head: str) -> Optional[List[Any]]:
    for child in node[1:]:
        if isinstance(child, list) and child and child[0] == head:
            return child
    return None


def _parse_routed_copper_sexpr(
    text: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Quote- and order-safe extraction of `(segment ...)`, `(arc ...)`, and `(via ...)` from `.kicad_pcb`."""
    code_to_net: Dict[str, str] = {}
    segs: List[Dict[str, Any]] = []
    arcs: List[Dict[str, Any]] = []
    vias: List[Dict[str, Any]] = []

    blocks = _iter_root_blocks(text, frozenset({"net", "segment", "arc", "via"}))
    for head, blk in blocks:
        if head == "net":
            node = _parse_block(blk)
            if len(node) >= 3 and isinstance(node[1], str) and isinstance(node[2], str):
                code_to_net[node[1]] = node[2]

    def _net_token(node: List[Any]) -> str:
        nf = _subform(node, "net")
        if not nf or len(nf) < 2:
            return ""
        raw = str(nf[1])
        return code_to_net.get(raw, raw)

    for head, blk in blocks:
        if head == "segment":
            node = _parse_block(blk)
            st = _subform(node, "start")
            en = _subform(node, "end")
            wi = _subform(node, "width")
            la = _subform(node, "layer")
            if not (st and en and wi and la and len(st) >= 3 and len(en) >= 3 and len(wi) >= 2 and len(la) >= 2):
                continue
            segs.append(
                {
                    "start_mm": (float(st[1]), float(st[2])),
                    "end_mm": (float(en[1]), float(en[2])),
                    "width_mm": float(wi[1]),
                    "layer": str(la[1]),
                    "net": _net_token(node),
                }
            )
        elif head == "arc":
            node = _parse_block(blk)
            st = _subform(node, "start")
            md = _subform(node, "mid")
            en = _subform(node, "end")
            wi = _subform(node, "width")
            la = _subform(node, "layer")
            if not (
                st and md and en and wi and la
                and len(st) >= 3 and len(md) >= 3 and len(en) >= 3 and len(wi) >= 2 and len(la) >= 2
            ):
                continue
            arcs.append(
                {
                    "start_mm": (float(st[1]), float(st[2])),
                    "mid_mm": (float(md[1]), float(md[2])),
                    "end_mm": (float(en[1]), float(en[2])),
                    "width_mm": float(wi[1]),
                    "layer": str(la[1]),
                    "net": _net_token(node),
                }
            )
        elif head == "via":
            node = _parse_block(blk)
            at = _subform(node, "at")
            sz = _subform(node, "size")
            dr = _subform(node, "drill")
            ls = _subform(node, "layers")
            if not (at and sz and dr and len(at) >= 3 and len(sz) >= 2 and len(dr) >= 2):
                continue
            vias.append(
                {
                    "xy_mm": (float(at[1]), float(at[2])),
                    "size_mm": float(sz[1]),
                    "drill_mm": float(dr[1]),
                    "layers": [str(x) for x in ls[1:]] if ls and len(ls) >= 2 else ["F.Cu", "B.Cu"],
                    "net": _net_token(node),
                }
            )
    return segs, arcs, vias


def _parse_routed_segments_vias_sexpr(text: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Backward-compatible `(segments, vias)` extractor wrapper."""
    segs, _arcs, vias = _parse_routed_copper_sexpr(text)
    return segs, vias


def _resolve_ipc_layer(board: Any, layer_name: str) -> Any:
    """Resolve a KiCad copper layer name (`F.Cu`, `In1.Cu`, `B.Cu`) to a `kipy` layer ID."""
    if hasattr(board, "layer_id_from_name"):
        try:
            return board.layer_id_from_name(layer_name)
        except Exception:
            pass
    try:
        from kipy.proto.board import board_types_pb2

        enum_name = "BL_" + layer_name.replace(".", "_")
        if hasattr(board_types_pb2.BoardLayer, enum_name):
            return getattr(board_types_pb2.BoardLayer, enum_name)
    except Exception:
        pass
    return None


def _build_copper_items(
    board: Any,
    segs: List[Dict[str, Any]],
    arcs: List[Dict[str, Any]],
    vias: List[Dict[str, Any]],
) -> List[Any]:
    from kipy import board_types
    from kipy.board_types import Track, Via
    from kipy.geometry import Vector2

    nets_by_name: Dict[str, Any] = {}
    nets_by_code: Dict[str, Any] = {}
    for net in board.get_nets():
        nets_by_name[net.name] = net
        nets_by_code[str(net.code)] = net

    def _resolve_net(raw_net: str) -> Any:
        if raw_net in nets_by_name:
            return nets_by_name[raw_net]
        return nets_by_code.get(raw_net)

    items: List[Any] = []
    for s in segs:
        tr = Track()
        tr.start = Vector2.from_xy(round(s["start_mm"][0] * NM_PER_MM), round(s["start_mm"][1] * NM_PER_MM))
        tr.end = Vector2.from_xy(round(s["end_mm"][0] * NM_PER_MM), round(s["end_mm"][1] * NM_PER_MM))
        tr.width = round(s["width_mm"] * NM_PER_MM)
        net_obj = _resolve_net(str(s.get("net", "")))
        if net_obj is not None:
            tr.net = net_obj
        lid = _resolve_ipc_layer(board, str(s["layer"]))
        if lid is not None:
            tr.layer = lid
        items.append(tr)

    arc_cls = getattr(board_types, "ArcTrack", None)
    if arc_cls is not None:
        for a in arcs:
            arc = arc_cls()
            arc.start = Vector2.from_xy(round(a["start_mm"][0] * NM_PER_MM), round(a["start_mm"][1] * NM_PER_MM))
            arc.mid = Vector2.from_xy(round(a["mid_mm"][0] * NM_PER_MM), round(a["mid_mm"][1] * NM_PER_MM))
            arc.end = Vector2.from_xy(round(a["end_mm"][0] * NM_PER_MM), round(a["end_mm"][1] * NM_PER_MM))
            arc.width = round(a["width_mm"] * NM_PER_MM)
            net_obj = _resolve_net(str(a.get("net", "")))
            if net_obj is not None:
                arc.net = net_obj
            lid = _resolve_ipc_layer(board, str(a["layer"]))
            if lid is not None:
                arc.layer = lid
            items.append(arc)

    for v in vias:
        via = Via()
        via.position = Vector2.from_xy(round(v["xy_mm"][0] * NM_PER_MM), round(v["xy_mm"][1] * NM_PER_MM))
        via.diameter = round(v["size_mm"] * NM_PER_MM)
        via.drill_diameter = round(v["drill_mm"] * NM_PER_MM)
        net_obj = _resolve_net(str(v.get("net", "")))
        if net_obj is not None:
            via.net = net_obj
        items.append(via)

    return items


def _collect_existing_unlocked_copper(board: Any) -> List[Any]:
    removable: List[Any] = []
    for getter_name in ("get_tracks", "get_vias"):
        getter = getattr(board, getter_name, None)
        if not callable(getter):
            continue
        try:
            for item in getter():
                if not getattr(item, "locked", False):
                    removable.append(item)
        except Exception:
            continue
    return removable


def _apply_route_commit(
    board: Any,
    segs: List[Dict[str, Any]],
    vias: List[Dict[str, Any]],
    *,
    arcs: Optional[List[Dict[str, Any]]] = None,
    replace_existing: bool = True,
    refill_zones: bool = True,
) -> int:
    """Create routed tracks/arcs/vias inside a single atomic `begin_commit` / `push_commit` block."""
    items = _build_copper_items(board, segs, list(arcs or ()), vias)
    if not items:
        return 0

    existing = _collect_existing_unlocked_copper(board) if replace_existing else []
    commit = board.begin_commit()
    try:
        if existing and hasattr(board, "remove_items"):
            board.remove_items(existing)
        board.create_items(items)
        board.push_commit(commit, "Slime autoroute")
    except Exception:
        board.drop_commit(commit)
        raise

    if refill_zones and hasattr(board, "refill_zones"):
        try:
            board.refill_zones()
        except Exception as exc:
            print(f"slime-kicad-ipc: note: zone refill skipped ({exc})", file=sys.stderr)
    return len(items)


def _prepare_place_updates(board: Any, poses: Dict[str, Any]) -> List[Any]:
    from kipy.geometry import Angle, Vector2

    updated: List[Any] = []
    for fp in board.get_footprints():
        ref = getattr(fp.reference_field.text, "value", "") if hasattr(fp, "reference_field") else ""
        if not ref or ref not in poses:
            continue
        p = poses[ref]
        if isinstance(p, dict):
            if "x_nm" in p and "y_nm" in p:
                x_nm = int(p["x_nm"])
                y_nm = int(p["y_nm"])
            else:
                x_nm = round(float(p.get("x_mm", p.get("x", 0.0))) * NM_PER_MM)
                y_nm = round(float(p.get("y_mm", p.get("y", 0.0))) * NM_PER_MM)
            deg = float(p.get("ang_deg", p.get("deg", p.get("angle_deg", 0.0))))
        elif isinstance(p, (list, tuple)) and len(p) >= 3:
            x_nm = round(float(p[0]) * NM_PER_MM)
            y_nm = round(float(p[1]) * NM_PER_MM)
            deg = float(p[2])
        else:
            continue
        fp.position = Vector2.from_xy(x_nm, y_nm)
        if hasattr(Angle, "from_degrees"):
            fp.orientation = Angle.from_degrees(deg)
        updated.append(fp)
    return updated


def _apply_place_commit(board: Any, poses: Dict[str, Any]) -> int:
    """Update footprint poses inside a single atomic `begin_commit` / `push_commit` block."""
    updated = _prepare_place_updates(board, poses)
    if not updated:
        return 0

    commit = board.begin_commit()
    try:
        board.update_items(updated)
        board.push_commit(commit, "Slime floorplan")
    except Exception:
        board.drop_commit(commit)
        raise
    return len(updated)


def _apply_build_commit(
    board: Any,
    poses: Dict[str, Any],
    segs: List[Dict[str, Any]],
    arcs: List[Dict[str, Any]],
    vias: List[Dict[str, Any]],
    *,
    replace_existing: bool = True,
    refill_zones: bool = True,
) -> Tuple[int, int]:
    """Apply both floorplan poses AND routed copper inside ONE atomic KiCad undo commit."""
    fp_updates = _prepare_place_updates(board, poses)
    copper_items = _build_copper_items(board, segs, arcs, vias)
    if not fp_updates and not copper_items:
        return (0, 0)

    existing = _collect_existing_unlocked_copper(board) if (replace_existing and copper_items) else []
    commit = board.begin_commit()
    try:
        if fp_updates:
            board.update_items(fp_updates)
        if existing and hasattr(board, "remove_items"):
            board.remove_items(existing)
        if copper_items:
            board.create_items(copper_items)
        board.push_commit(commit, "Slime place & route")
    except Exception:
        board.drop_commit(commit)
        raise

    if refill_zones and copper_items and hasattr(board, "refill_zones"):
        try:
            board.refill_zones()
        except Exception as exc:
            print(f"slime-kicad-ipc: note: zone refill skipped ({exc})", file=sys.stderr)
    return (len(fp_updates), len(copper_items))


def _parse_json_stdout(raw: str) -> Dict[str, Any]:
    txt = (raw or "").strip()
    if not txt:
        return {}
    try:
        obj = json.loads(txt)
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        return {}


def _format_route_report(summary: Dict[str, Any], applied: int) -> str:
    drc = summary.get("drc") if isinstance(summary.get("drc"), dict) else {}
    timing = summary.get("timing_seconds") if isinstance(summary.get("timing_seconds"), dict) else {}
    parts = [f"applied {applied} routed item(s) in one undo commit"]
    if drc and not drc.get("drc_skipped"):
        parts.append(
            f"DRC: {drc.get('violations', 0)} viol, {drc.get('unconnected', 0)} open, "
            f"{drc.get('schematic_parity', 0)} parity"
        )
    if "total" in timing:
        parts.append(f"wall={timing['total']}s")
    return "slime-kicad-ipc: " + " | ".join(parts) + "."


def _run_subprocess(cmd: List[str], *, timeout_s: float) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except FileNotFoundError as exc:
        raise RuntimeError(f"Slime CLI not found: {cmd[0]!r}. Install `slime-pcb` or pass `--cli`.") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Slime command timed out after {timeout_s:.0f}s.") from exc


def run_action(
    action: str,
    *,
    cli_override: Optional[str] = None,
    step_um: Optional[int] = None,
    keep_existing: bool = False,
    self_heal: bool = True,
    heal_thermals: bool = True,
    fast: bool = False,
    silk: bool = False,
    refill_zones: bool = True,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> int:
    """Execute `route`, `place`, or `build` against the active KiCad board over pure IPC."""
    kicad, err = _connect_kicad()
    if kicad is None:
        print(f"slime-kicad-ipc: {err}", file=sys.stderr)
        return 1

    board = kicad.get_board()
    if board is None:
        print("slime-kicad-ipc: No active PCB open in KiCad.", file=sys.stderr)
        return 1

    board_path = _board_file_path(board)
    if board_path is None:
        print("slime-kicad-ipc: Save the PCB to disk before running Slime.", file=sys.stderr)
        return 1

    cli_cmd = _resolve_slime_cli(cli_override)

    def _build_route_cmd(in_pcb: Path, out_dir: Path) -> List[str]:
        cmd = [*cli_cmd, "route", str(in_pcb), "-o", str(out_dir), "--json"]
        if step_um is not None:
            cmd.extend(["--step-um", str(step_um)])
        if keep_existing:
            cmd.append("--keep-existing-tracks")
        if not self_heal:
            cmd.append("--no-self-heal")
        if not heal_thermals:
            cmd.append("--no-heal-thermals")
        if fast:
            cmd.append("--fast")
        return cmd

    try:
        with tempfile.TemporaryDirectory(prefix="slime-kicad-ipc-") as tmpdir:
            tmp = Path(tmpdir)
            if action == "route":
                out_dir = tmp / "route"
                print(f"slime-kicad-ipc: routing {board_path.name}...", file=sys.stderr, flush=True)
                proc = _run_subprocess(_build_route_cmd(board_path, out_dir), timeout_s=timeout_s)
                if proc.returncode not in (0, 2):
                    print(f"slime-kicad-ipc: route failed ({proc.returncode}): {proc.stderr or proc.stdout}", file=sys.stderr)
                    return 1
                routed_files = sorted(out_dir.glob("*.routed.kicad_pcb")) or sorted(out_dir.rglob("*.kicad_pcb"))
                if not routed_files:
                    print("slime-kicad-ipc: slime produced no routed .kicad_pcb output.", file=sys.stderr)
                    return 1
                segs, arcs, vias = _parse_routed_copper_sexpr(routed_files[0].read_text(encoding="utf-8", errors="replace"))
                applied = _apply_route_commit(
                    board,
                    segs,
                    vias,
                    arcs=arcs,
                    replace_existing=not keep_existing,
                    refill_zones=refill_zones,
                )
                summary = _parse_json_stdout(proc.stdout)
                print(_format_route_report(summary, applied))
                return 0

            if action == "place":
                out_dir = tmp / "plan"
                print(f"slime-kicad-ipc: floorplanning {board_path.name}...", file=sys.stderr, flush=True)
                cmd = [*cli_cmd, "plan", str(board_path), "-o", str(out_dir), "--json"]
                proc = _run_subprocess(cmd, timeout_s=timeout_s)
                if proc.returncode not in (0, 2):
                    print(f"slime-kicad-ipc: plan failed ({proc.returncode}): {proc.stderr or proc.stdout}", file=sys.stderr)
                    return 1
                poses_path = out_dir / "poses.json"
                if not poses_path.is_file():
                    print("slime-kicad-ipc: slime produced no poses.json output.", file=sys.stderr)
                    return 1
                poses = json.loads(poses_path.read_text(encoding="utf-8"))
                applied = _apply_place_commit(board, poses)
                print(f"slime-kicad-ipc: updated {applied} footprint pose(s) in one undo commit.")
                return 0

            if action == "build":
                build_dir = tmp / "build"
                build_cmd = [*cli_cmd, "build", str(board_path), "-o", str(build_dir), "--place", "auto", "--json"]
                if step_um is not None:
                    build_cmd.extend(["--step-um", str(step_um)])
                if not silk:
                    build_cmd.append("--no-silk")
                if fast:
                    build_cmd.append("--fast")
                print(f"slime-kicad-ipc: running hands-off build for {board_path.name}...", file=sys.stderr, flush=True)
                b_proc = _run_subprocess(build_cmd, timeout_s=timeout_s)
                if b_proc.returncode in (0, 2):
                    summary = _parse_json_stdout(b_proc.stdout)
                    poses_cands = sorted(build_dir.rglob("poses.json"))
                    poses = json.loads(poses_cands[0].read_text(encoding="utf-8")) if poses_cands else {}
                    final_pcb: Optional[Path] = None
                    if isinstance(summary.get("final_pcb"), str) and Path(summary["final_pcb"]).is_file():
                        final_pcb = Path(summary["final_pcb"])
                    if final_pcb is None:
                        pcbs = sorted(build_dir.glob("*.kicad_pcb")) or sorted(build_dir.rglob("*.routed.kicad_pcb"))
                        final_pcb = pcbs[0] if pcbs else None
                    if final_pcb is None:
                        print("slime-kicad-ipc: slime build produced no final .kicad_pcb output.", file=sys.stderr)
                        return 1
                    segs, arcs, vias = _parse_routed_copper_sexpr(final_pcb.read_text(encoding="utf-8", errors="replace"))
                    fp_cnt, cu_cnt = _apply_build_commit(
                        board,
                        poses,
                        segs,
                        arcs,
                        vias,
                        replace_existing=not keep_existing,
                        refill_zones=refill_zones,
                    )
                    raw_route_sum = summary.get("route_summary")
                    route_sum: Dict[str, Any] = raw_route_sum if isinstance(raw_route_sum, dict) else summary
                    print(
                        f"slime-kicad-ipc: updated {fp_cnt} footprint(s) and applied {cu_cnt} routed item(s) "
                        f"in one undo commit | {_format_route_report(route_sum, cu_cnt).split(': ', 1)[1]}"
                    )
                    return 0

                # Fallback when talking to an older `slime` CLI without the `build` subcommand
                plan_dir = tmp / "plan"
                route_dir = tmp / "route"
                print(f"slime-kicad-ipc: [1/2] floorplanning {board_path.name}...", file=sys.stderr, flush=True)
                p_proc = _run_subprocess([*cli_cmd, "plan", str(board_path), "-o", str(plan_dir), "--json"], timeout_s=timeout_s)
                if p_proc.returncode not in (0, 2):
                    print(f"slime-kicad-ipc: plan failed ({p_proc.returncode}): {p_proc.stderr or p_proc.stdout}", file=sys.stderr)
                    return 1
                poses_path = plan_dir / "poses.json"
                placed_pcbs = sorted(plan_dir.glob("*.placed.kicad_pcb")) or sorted(plan_dir.glob("*.kicad_pcb"))
                if not poses_path.is_file() or not placed_pcbs:
                    print("slime-kicad-ipc: slime plan did not emit placed board & poses.json.", file=sys.stderr)
                    return 1
                poses = json.loads(poses_path.read_text(encoding="utf-8"))

                print(f"slime-kicad-ipc: [2/2] routing {placed_pcbs[0].name}...", file=sys.stderr, flush=True)
                r_proc = _run_subprocess(_build_route_cmd(placed_pcbs[0], route_dir), timeout_s=timeout_s)
                if r_proc.returncode not in (0, 2):
                    print(f"slime-kicad-ipc: route failed ({r_proc.returncode}): {r_proc.stderr or r_proc.stdout}", file=sys.stderr)
                    return 1
                routed_files = sorted(route_dir.glob("*.routed.kicad_pcb")) or sorted(route_dir.rglob("*.kicad_pcb"))
                if not routed_files:
                    print("slime-kicad-ipc: slime produced no routed .kicad_pcb output.", file=sys.stderr)
                    return 1
                segs, arcs, vias = _parse_routed_copper_sexpr(routed_files[0].read_text(encoding="utf-8", errors="replace"))
                fp_cnt, cu_cnt = _apply_build_commit(
                    board,
                    poses,
                    segs,
                    arcs,
                    vias,
                    replace_existing=not keep_existing,
                    refill_zones=refill_zones,
                )
                summary = _parse_json_stdout(r_proc.stdout)
                print(
                    f"slime-kicad-ipc: updated {fp_cnt} footprint(s) and applied {cu_cnt} routed item(s) "
                    f"in one undo commit | {_format_route_report(summary, cu_cnt).split(': ', 1)[1]}"
                )
                return 0
    except Exception as exc:
        print(f"slime-kicad-ipc: error: {exc}", file=sys.stderr)
        return 1

    print(f"slime-kicad-ipc: unsupported action {action!r}", file=sys.stderr)
    return 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="slime-kicad-ipc",
        description="KiCad 9/10/11 pure-IPC plugin entrypoint for slime.",
    )
    parser.add_argument("--action", choices=("route", "place", "build"), required=True, help="Plugin action to execute.")
    parser.add_argument("--cli", default=None, help="Optional explicit path to slime CLI executable.")
    parser.add_argument("--step-um", type=int, default=None, help="Optional routing grid pitch override (microns).")
    parser.add_argument("--keep-existing", action="store_true", help="Keep pre-existing unlocked copper tracks/vias.")
    parser.add_argument("--no-self-heal", action="store_true", help="Disable post-DRC copper pour island self-healing.")
    parser.add_argument("--no-heal-thermals", action="store_true", help="Disable starved-thermal SMD pad healing.")
    parser.add_argument("--fast", action="store_true", help="Single DRC zone refill (faster interactive runs).")
    parser.add_argument("--silk", action="store_true", help="Enable automated silkscreen authoring during build.")
    parser.add_argument("--no-refill-zones", action="store_true", help="Skip automatic KiCad IPC zone refill after commit.")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="Subprocess timeout in seconds.")
    args = parser.parse_args(argv)
    return run_action(
        args.action,
        cli_override=args.cli,
        step_um=args.step_um,
        keep_existing=args.keep_existing,
        self_heal=not args.no_self_heal,
        heal_thermals=not args.no_heal_thermals,
        fast=args.fast,
        silk=args.silk,
        refill_zones=not args.no_refill_zones,
        timeout_s=args.timeout,
    )


if __name__ == "__main__":
    raise SystemExit(main())
