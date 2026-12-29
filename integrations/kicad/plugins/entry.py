"""Thin pure-IPC KiCad 9/10/11 plugin entrypoint for slime (zero SWIG `pcbnew` import)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

NM_PER_MM = 1_000_000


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


def _run_daemon_route(cli_cmd: List[str], srj_or_dsn_payload: Dict[str, Any], timeout_s: float = 300.0) -> Dict[str, Any]:
    """Send a single `route` request over `--cli.daemon=stdio` NDJSON protocol v1."""
    cmd = [*cli_cmd, "--cli.daemon=stdio"] if cli_cmd[-1] != "slime" else [shutil.which("slime-freerouting") or cli_cmd[0], "--cli.daemon=stdio"]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    assert proc.stdin is not None and proc.stdout is not None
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
            if frame.get("type") == "result" and frame.get("id") == "kicad-ipc-1":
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


def _parse_routed_segments_vias_sexpr(text: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Minimal quote-safe extraction of `(segment ...)` and `(via ...)` from a routed `.kicad_pcb`."""
    import re

    segs: List[Dict[str, Any]] = []
    vias: List[Dict[str, Any]] = []
    seg_re = re.compile(
        r"\(segment\b.*?\(start\s+([\-0-9.eE]+)\s+([\-0-9.eE]+)\).*?"
        r"\(end\s+([\-0-9.eE]+)\s+([\-0-9.eE]+)\).*?"
        r"\(width\s+([\-0-9.eE]+)\).*?\(layer\s+\"?([^\"\)\s]+)\"?\)"
        r"(?:.*?\(net\s+\"?([^\"\)\s]+)\"?\))?.*?\)",
        re.DOTALL,
    )
    via_re = re.compile(
        r"\(via\b.*?\(at\s+([\-0-9.eE]+)\s+([\-0-9.eE]+)\).*?"
        r"\(size\s+([\-0-9.eE]+)\).*?\(drill\s+([\-0-9.eE]+)\)"
        r"(?:.*?\(net\s+\"?([^\"\)\s]+)\"?\))?.*?\)",
        re.DOTALL,
    )
    for m in seg_re.finditer(text):
        segs.append(
            {
                "start_mm": (float(m.group(1)), float(m.group(2))),
                "end_mm": (float(m.group(3)), float(m.group(4))),
                "width_mm": float(m.group(5)),
                "layer": m.group(6),
                "net": m.group(7) or "",
            }
        )
    for m in via_re.finditer(text):
        vias.append(
            {
                "xy_mm": (float(m.group(1)), float(m.group(2))),
                "size_mm": float(m.group(3)),
                "drill_mm": float(m.group(4)),
                "net": m.group(5) or "",
            }
        )
    return segs, vias


def _apply_route_commit(board: Any, segs: List[Dict[str, Any]], vias: List[Dict[str, Any]]) -> int:
    """Create routed tracks and vias inside a single atomic `begin_commit` / `push_commit` block."""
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
        if hasattr(board, "layer_id_from_name"):
            tr.layer = board.layer_id_from_name(s["layer"])
        items.append(tr)

    for v in vias:
        via = Via()
        via.position = Vector2.from_xy(round(v["xy_mm"][0] * NM_PER_MM), round(v["xy_mm"][1] * NM_PER_MM))
        via.diameter = round(v["size_mm"] * NM_PER_MM)
        via.drill_diameter = round(v["drill_mm"] * NM_PER_MM)
        net_obj = _resolve_net(str(v.get("net", "")))
        if net_obj is not None:
            via.net = net_obj
        items.append(via)

    if not items:
        return 0

    commit = board.begin_commit()
    try:
        board.create_items(items)
        board.push_commit(commit, "Slime autoroute")
    except Exception:
        board.drop_commit(commit)
        raise
    return len(items)


def _apply_place_commit(board: Any, poses: Dict[str, Any]) -> int:
    """Update footprint poses inside a single atomic `begin_commit` / `push_commit` block."""
    from kipy.geometry import Angle, Vector2

    updated: List[Any] = []
    for fp in board.get_footprints():
        ref = getattr(fp.reference_field.text, "value", "") if hasattr(fp, "reference_field") else ""
        if not ref or ref not in poses:
            continue
        p = poses[ref]
        if isinstance(p, dict):
            x_mm = float(p.get("x_mm", p.get("x", 0.0)))
            y_mm = float(p.get("y_mm", p.get("y", 0.0)))
            deg = float(p.get("deg", p.get("angle_deg", 0.0)))
        elif isinstance(p, (list, tuple)) and len(p) >= 3:
            x_mm, y_mm, deg = float(p[0]), float(p[1]), float(p[2])
        else:
            continue
        fp.position = Vector2.from_xy(round(x_mm * NM_PER_MM), round(y_mm * NM_PER_MM))
        if hasattr(Angle, "from_degrees"):
            fp.orientation = Angle.from_degrees(deg)
        updated.append(fp)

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


def run_action(action: str, *, cli_override: Optional[str] = None) -> int:
    """Execute `route` or `place` against the active KiCad board over pure IPC."""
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
    with tempfile.TemporaryDirectory(prefix="slime-kicad-ipc-") as tmpdir:
        out_dir = Path(tmpdir) / "out"
        if action == "route":
            cmd = [*cli_cmd, "route", str(board_path), "-o", str(out_dir), "--json"]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode not in (0, 2):
                print(f"slime-kicad-ipc: route failed ({proc.returncode}): {proc.stderr or proc.stdout}", file=sys.stderr)
                return 1
            routed_files = sorted(out_dir.glob("*.routed.kicad_pcb")) or sorted(out_dir.rglob("*.kicad_pcb"))
            if not routed_files:
                print("slime-kicad-ipc: slime produced no routed .kicad_pcb output.", file=sys.stderr)
                return 1
            segs, vias = _parse_routed_segments_vias_sexpr(routed_files[0].read_text(encoding="utf-8", errors="replace"))
            applied = _apply_route_commit(board, segs, vias)
            print(f"slime-kicad-ipc: applied {applied} routed item(s) in one undo commit.")
            return 0

        if action == "place":
            cmd = [*cli_cmd, "plan", str(board_path), "-o", str(out_dir), "--json"]
            proc = subprocess.run(cmd, capture_output=True, text=True)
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

    print(f"slime-kicad-ipc: unsupported action {action!r}", file=sys.stderr)
    return 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="slime-kicad-ipc", description="KiCad 9/10/11 pure-IPC plugin entrypoint for slime.")
    parser.add_argument("--action", choices=("route", "place"), required=True, help="Plugin action to execute.")
    parser.add_argument("--cli", default=None, help="Optional explicit path to slime CLI executable.")
    args = parser.parse_args(argv)
    return run_action(args.action, cli_override=args.cli)


if __name__ == "__main__":
    raise SystemExit(main())
