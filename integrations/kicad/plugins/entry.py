"""Thin pure-IPC KiCad 9/10/11 plugin entrypoint for slime (zero SWIG `pcbnew` import)."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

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
        sig = inspect.signature(KiCad.__init__)
        params = sig.parameters
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        kwargs: Dict[str, Any] = {}
        if "socket_path" in params or accepts_var_kw:
            kwargs["socket_path"] = socket_path
        if token:
            if "kicad_token" in params:
                kwargs["kicad_token"] = token
            elif "token" in params or accepts_var_kw:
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
    """Resolve the exact on-disk `.kicad_pcb` path for `board` (never falls back to another PCB)."""
    try:
        proj = board.get_project()
        proj_dir = Path(proj.path).resolve()
        name = str(getattr(board, "name", "") or "").strip()
        if not name or "/" in name or "\\" in name or ".." in Path(name).parts:
            return None
        fname = name if name.endswith(".kicad_pcb") else f"{name}.kicad_pcb"
        cand = proj_dir / fname
        if cand.is_symlink() or not cand.is_file():
            return None
        resolved = cand.resolve()
        if resolved.parent != proj_dir:
            return None
        return resolved
    except Exception:
        return None


def _item_uuid_str(item: Any) -> str:
    raw_id = getattr(item, "id", None)
    if raw_id is None:
        return ""
    val = getattr(raw_id, "value", None)
    if isinstance(val, str) and val.strip():
        return val.strip()
    if isinstance(raw_id, str) and raw_id.strip():
        return raw_id.strip()
    return ""


def _vec_xy_nm(vec: Any) -> Tuple[int, int]:
    if vec is None:
        return (0, 0)
    return (int(getattr(vec, "x", 0)), int(getattr(vec, "y", 0)))


def _item_net_name(item: Any) -> str:
    net = getattr(item, "net", None)
    if net is None:
        return ""
    return str(getattr(net, "name", "") or "")


def _live_board_fingerprint(board: Any) -> Tuple[Any, ...]:
    """Capture a deterministic fingerprint of live board geometry to detect concurrent edits during solve."""
    fp_rows: List[Tuple[Any, ...]] = []
    get_fps = getattr(board, "get_footprints", None)
    if callable(get_fps):
        for fp in get_fps():
            ref = getattr(fp.reference_field.text, "value", "") if hasattr(fp, "reference_field") else ""
            px, py = _vec_xy_nm(getattr(fp, "position", None))
            ori = getattr(fp, "orientation", None)
            deg = round(float(getattr(ori, "degrees", 0.0)), 4) if ori is not None else 0.0
            fp_rows.append((str(ref), px, py, deg))
        fp_rows.sort()

    tr_rows: List[Tuple[Any, ...]] = []
    get_trs = getattr(board, "get_tracks", None)
    if callable(get_trs):
        for tr in get_trs():
            sx, sy = _vec_xy_nm(getattr(tr, "start", None))
            ex, ey = _vec_xy_nm(getattr(tr, "end", None))
            mid = getattr(tr, "mid", None)
            mx, my = _vec_xy_nm(mid) if mid is not None else (None, None)
            tr_rows.append(
                (
                    _item_uuid_str(tr),
                    int(getattr(tr, "layer", 0)),
                    int(getattr(tr, "width", 0)),
                    sx,
                    sy,
                    mx,
                    my,
                    ex,
                    ey,
                    _item_net_name(tr),
                    bool(getattr(tr, "locked", False)),
                )
            )
        tr_rows.sort()

    via_rows: List[Tuple[Any, ...]] = []
    get_vias = getattr(board, "get_vias", None)
    if callable(get_vias):
        for v in get_vias():
            vx, vy = _vec_xy_nm(getattr(v, "position", None))
            ps = getattr(v, "padstack", None)
            dr = getattr(ps, "drill", None) if ps is not None else None
            sl = int(getattr(dr, "start_layer", 0)) if dr is not None else 0
            el = int(getattr(dr, "end_layer", 0)) if dr is not None else 0
            via_rows.append(
                (
                    _item_uuid_str(v),
                    vx,
                    vy,
                    int(getattr(v, "diameter", 0)),
                    int(getattr(v, "drill_diameter", 0)),
                    sl,
                    el,
                    _item_net_name(v),
                    bool(getattr(v, "locked", False)),
                )
            )
        via_rows.sort()

    doc_digest = ""
    get_str = getattr(board, "get_as_string", None)
    if callable(get_str):
        try:
            raw_doc = get_str()
            if isinstance(raw_doc, str) and raw_doc:
                doc_digest = hashlib.sha256(raw_doc.encode("utf-8")).hexdigest()
        except Exception:
            doc_digest = ""

    return (tuple(fp_rows), tuple(tr_rows), tuple(via_rows), doc_digest)


def _norm_deg(deg: float) -> float:
    v = round(float(deg) % 360.0, 3)
    return 0.0 if v == 360.0 or v == 0.0 else v


def _sidecar_digests(board_path: Path) -> Dict[str, Optional[str]]:
    digests: Dict[str, Optional[str]] = {}
    for ext in (".kicad_pro", ".kicad_dru"):
        cand = board_path.with_suffix(ext)
        if cand.is_file() and not cand.is_symlink():
            digests[ext] = hashlib.sha256(cand.read_bytes()).hexdigest()
        else:
            digests[ext] = None
    return digests


def _verify_board_unchanged(
    board: Any,
    board_path: Path,
    pre_sha256: str,
    pre_live_fp: Tuple[Any, ...],
    pre_sidecars: Optional[Dict[str, Optional[str]]] = None,
) -> None:
    if not board_path.is_file():
        raise RuntimeError(f"Board file {board_path} disappeared during solve; aborting commit.")
    post_sha256 = hashlib.sha256(board_path.read_bytes()).hexdigest()
    if post_sha256 != pre_sha256:
        raise RuntimeError(
            f"Board file {board_path.name} changed on disk during solve; aborting commit to preserve edits."
        )
    if pre_sidecars is not None and _sidecar_digests(board_path) != pre_sidecars:
        raise RuntimeError(
            f"Project/rule sidecar for {board_path.name} changed on disk during solve; aborting commit."
        )
    post_live_fp = _live_board_fingerprint(board)
    if post_live_fp != pre_live_fp:
        raise RuntimeError(
            f"Live KiCad board {board_path.name} was modified during solve; aborting commit to preserve edits."
        )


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


def _extract_uuid(node: List[Any]) -> str:
    uf = _subform(node, "uuid") or _subform(node, "tstamp")
    if uf and len(uf) >= 2:
        return str(uf[1]).strip()
    return ""


def _extract_locked(node: List[Any]) -> bool:
    for child in node[1:]:
        if isinstance(child, str) and child == "locked":
            return True
        if isinstance(child, list) and child and child[0] == "locked":
            return len(child) == 1 or str(child[1]).lower() not in ("no", "false", "0")
    return False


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
        if raw in code_to_net:
            return code_to_net[raw]
        return "" if raw == "0" else raw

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
                    "uuid": _extract_uuid(node),
                    "locked": _extract_locked(node),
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
                    "uuid": _extract_uuid(node),
                    "locked": _extract_locked(node),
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
                    "uuid": _extract_uuid(node),
                    "locked": _extract_locked(node),
                }
            )
    return segs, arcs, vias


def _parse_routed_segments_vias_sexpr(text: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Backward-compatible `(segments, vias)` extractor wrapper."""
    segs, _arcs, vias = _parse_routed_copper_sexpr(text)
    return segs, vias


def _parse_footprints_sexpr(text: str) -> List[Dict[str, Any]]:
    """Extract top-level `(footprint ...)` / `(module ...)` references, poses, and layers from `.kicad_pcb`."""
    fps: List[Dict[str, Any]] = []
    for _head, blk in _iter_root_blocks(text, frozenset({"footprint", "module"})):
        node = _parse_block(blk)
        if not node:
            continue
        ref = ""
        for child in node[1:]:
            if isinstance(child, list) and len(child) >= 3 and child[0] == "property" and str(child[1]) == "Reference":
                ref = str(child[2])
                break
        if not ref:
            for child in node[1:]:
                if (
                    isinstance(child, list)
                    and len(child) >= 3
                    and child[0] == "fp_text"
                    and str(child[1]).lower() == "reference"
                ):
                    ref = str(child[2])
                    break
        at = _subform(node, "at")
        if not at or len(at) < 3:
            continue
        px = float(at[1])
        py = float(at[2])
        deg = float(at[3]) if len(at) >= 4 else 0.0
        la = _subform(node, "layer")
        layer_name = str(la[1]) if (la and len(la) >= 2) else ""
        fps.append(
            {
                "ref": ref,
                "xy_mm": (px, py),
                "deg": deg,
                "layer": layer_name,
            }
        )
    return fps


def _board_has_locked_copper(board: Any) -> bool:
    """Return True if the live KiCad board contains any locked track, arc, or via."""
    for getter_name in ("get_tracks", "get_vias"):
        getter = getattr(board, getter_name, None)
        if not callable(getter):
            continue
        for item in getter():
            if bool(getattr(item, "locked", False)):
                return True
    return False


def _verify_live_matches_disk(board: Any, disk_text: str) -> None:
    """Verify live KiCad board copper + footprints match the saved disk `.kicad_pcb` before solving."""
    get_fps = getattr(board, "get_footprints", None)
    get_tracks = getattr(board, "get_tracks", None)
    get_vias = getattr(board, "get_vias", None)
    if not (callable(get_fps) and callable(get_tracks) and callable(get_vias)):
        raise RuntimeError(
            "Board has unsaved changes; save in KiCad before running slime "
            "(live IPC board does not expose footprints/tracks/vias for sync verification)"
        )

    live_fps_objs = list(get_fps())
    disk_fps_raw = _parse_footprints_sexpr(disk_text)
    include_fp_layer = (
        bool(live_fps_objs)
        and all(_is_valid_ipc_layer_id(getattr(fp, "layer", None)) for fp in live_fps_objs)
        and all(bool(dfp.get("layer")) for dfp in disk_fps_raw)
    )

    live_fps: Counter[Tuple[Any, ...]] = Counter()
    for fp in live_fps_objs:
        ref = getattr(fp.reference_field.text, "value", "") if hasattr(fp, "reference_field") else ""
        px, py = _vec_xy_nm(getattr(fp, "position", None))
        ori = getattr(fp, "orientation", None)
        deg = _norm_deg(float(getattr(ori, "degrees", 0.0))) if ori is not None else 0.0
        if include_fp_layer:
            live_fps[(str(ref), px, py, deg, int(getattr(fp, "layer", 0)))] += 1
        else:
            live_fps[(str(ref), px, py, deg)] += 1

    disk_fps: Counter[Tuple[Any, ...]] = Counter()
    for dfp in disk_fps_raw:
        px = round(dfp["xy_mm"][0] * NM_PER_MM)
        py = round(dfp["xy_mm"][1] * NM_PER_MM)
        deg = _norm_deg(dfp["deg"])
        if include_fp_layer:
            lid = int(_resolve_ipc_layer(board, str(dfp["layer"])))
            disk_fps[(str(dfp["ref"]), px, py, deg, lid)] += 1
        else:
            disk_fps[(str(dfp["ref"]), px, py, deg)] += 1

    if live_fps != disk_fps:
        raise RuntimeError(
            "Board has unsaved changes; save in KiCad before running slime "
            "(live footprints differ from saved .kicad_pcb)."
        )

    disk_segs, disk_arcs, disk_vias = _parse_routed_copper_sexpr(disk_text)

    live_tracks: Counter[Tuple[Any, ...]] = Counter()
    for tr in get_tracks():
        lid = int(getattr(tr, "layer", 0))
        w_nm = int(getattr(tr, "width", 0))
        s_nm = _vec_xy_nm(getattr(tr, "start", None))
        e_nm = _vec_xy_nm(getattr(tr, "end", None))
        net_nm = _item_net_name(tr)
        locked = bool(getattr(tr, "locked", False))
        mid = getattr(tr, "mid", None)
        if mid is not None:
            m_nm = _vec_xy_nm(mid)
            live_tracks[(_arc_geom_key(lid, w_nm, s_nm, m_nm, e_nm, net_nm), locked)] += 1
        else:
            live_tracks[(_seg_geom_key(lid, w_nm, s_nm, e_nm, net_nm), locked)] += 1

    disk_tracks: Counter[Tuple[Any, ...]] = Counter()
    for s in disk_segs:
        lid = int(_resolve_ipc_layer(board, str(s["layer"])))
        w_nm = round(s["width_mm"] * NM_PER_MM)
        p0_nm = (round(s["start_mm"][0] * NM_PER_MM), round(s["start_mm"][1] * NM_PER_MM))
        p1_nm = (round(s["end_mm"][0] * NM_PER_MM), round(s["end_mm"][1] * NM_PER_MM))
        net_nm = str(s.get("net", ""))
        locked = bool(s.get("locked", False))
        disk_tracks[(_seg_geom_key(lid, w_nm, p0_nm, p1_nm, net_nm), locked)] += 1
    for a in disk_arcs:
        lid = int(_resolve_ipc_layer(board, str(a["layer"])))
        w_nm = round(a["width_mm"] * NM_PER_MM)
        s_nm = (round(a["start_mm"][0] * NM_PER_MM), round(a["start_mm"][1] * NM_PER_MM))
        m_nm = (round(a["mid_mm"][0] * NM_PER_MM), round(a["mid_mm"][1] * NM_PER_MM))
        e_nm = (round(a["end_mm"][0] * NM_PER_MM), round(a["end_mm"][1] * NM_PER_MM))
        net_nm = str(a.get("net", ""))
        locked = bool(a.get("locked", False))
        disk_tracks[(_arc_geom_key(lid, w_nm, s_nm, m_nm, e_nm, net_nm), locked)] += 1

    if live_tracks != disk_tracks:
        raise RuntimeError(
            "Board has unsaved changes; save in KiCad before running slime "
            "(live tracks/arcs differ from saved .kicad_pcb)."
        )

    live_via_objs = list(get_vias())
    live_via_spans: List[Optional[Tuple[int, int]]] = []
    for v in live_via_objs:
        ps = getattr(v, "padstack", None)
        dr = getattr(ps, "drill", None) if ps is not None else None
        sl = int(getattr(dr, "start_layer", 0)) if dr is not None else 0
        el = int(getattr(dr, "end_layer", 0)) if dr is not None else 0
        if _is_valid_ipc_layer_id(sl) and _is_valid_ipc_layer_id(el):
            live_via_spans.append((min(sl, el), max(sl, el)))
        else:
            live_via_spans.append(None)
    include_via_span = bool(live_via_objs) and all(sp is not None for sp in live_via_spans)

    live_vias: Counter[Tuple[Any, ...]] = Counter()
    for v, sp in zip(live_via_objs, live_via_spans):
        pos_nm = _vec_xy_nm(getattr(v, "position", None))
        d_nm = int(getattr(v, "diameter", 0))
        dr_nm = int(getattr(v, "drill_diameter", 0))
        net_nm = _item_net_name(v)
        locked = bool(getattr(v, "locked", False))
        live_vias[(_via_geom_key(pos_nm, d_nm, dr_nm, net_nm), sp if include_via_span else None, locked)] += 1

    disk_vias_counter: Counter[Tuple[Any, ...]] = Counter()
    for v in disk_vias:
        pos_nm = (round(v["xy_mm"][0] * NM_PER_MM), round(v["xy_mm"][1] * NM_PER_MM))
        d_nm = round(v["size_mm"] * NM_PER_MM)
        dr_nm = round(v["drill_mm"] * NM_PER_MM)
        net_nm = str(v.get("net", ""))
        locked = bool(v.get("locked", False))
        sp_disk: Optional[Tuple[int, int]] = None
        if include_via_span:
            layers = [str(x) for x in (v.get("layers") or ["F.Cu", "B.Cu"])]
            if len(layers) == 2:
                sl = int(_resolve_ipc_layer(board, layers[0]))
                el = int(_resolve_ipc_layer(board, layers[1]))
                sp_disk = (min(sl, el), max(sl, el))
        disk_vias_counter[(_via_geom_key(pos_nm, d_nm, dr_nm, net_nm), sp_disk, locked)] += 1

    if live_vias != disk_vias_counter:
        raise RuntimeError(
            "Board has unsaved changes; save in KiCad before running slime "
            "(live vias differ from saved .kicad_pcb)."
        )

    # Also check live zones / rule-area keepouts against saved disk `(zone ...)` blocks
    get_zones = getattr(board, "get_zones", None)
    if callable(get_zones):
        disk_net_by_code: Dict[str, str] = {}
        for _nh, nblk in _iter_root_blocks(disk_text, frozenset({"net"})):
            nnode = _parse_block(nblk)
            if nnode and len(nnode) >= 3:
                disk_net_by_code[str(nnode[1])] = str(nnode[2])

        live_zones: Counter[Tuple[Any, ...]] = Counter()
        for z in get_zones():
            raw_is_ko = getattr(z, "is_rule_area", None)
            if callable(raw_is_ko):
                is_ko = bool(raw_is_ko())
            elif raw_is_ko is not None:
                is_ko = bool(raw_is_ko)
            else:
                is_ko = bool(
                    getattr(z, "keepout", None) is not None
                    or getattr(z, "rule_area_settings", None) is not None
                )
            ko_perms: Tuple[bool, bool, bool, bool, bool] = (False, False, False, False, False)
            if is_ko:
                proto = getattr(z, "proto", None)
                ras = getattr(proto, "rule_area_settings", None) if proto is not None else None
                if ras is None:
                    ras = getattr(z, "rule_area_settings", None)
                if ras is not None:
                    ko_perms = (
                        bool(getattr(ras, "keepout_tracks", False)),
                        bool(getattr(ras, "keepout_vias", False)),
                        bool(getattr(ras, "keepout_pads", False)),
                        bool(getattr(ras, "keepout_copper", False)),
                        bool(getattr(ras, "keepout_footprints", False)),
                    )
            z_net = _item_net_name(z) if not is_ko else ""
            raw_layers = getattr(z, "layers", None) or ()
            z_layers = tuple(sorted(int(x) for x in raw_layers if _is_valid_ipc_layer_id(x)))
            pts_nm: List[Tuple[int, int]] = []
            outline = getattr(z, "outline", None)
            if outline is not None:
                poly_line = getattr(outline, "outline", outline)
                raw_nodes = getattr(poly_line, "nodes", None)
                if raw_nodes is not None:
                    for nd in raw_nodes:
                        pt_obj = getattr(nd, "point", nd)
                        pts_nm.append(_vec_xy_nm(pt_obj))
                else:
                    raw_pts = getattr(poly_line, "points", None)
                    if raw_pts is not None:
                        pts_nm = [_vec_xy_nm(p) for p in raw_pts]
            live_zones[(is_ko, ko_perms, z_net, z_layers, tuple(pts_nm))] += 1

        disk_zones: Counter[Tuple[Any, ...]] = Counter()
        for _zh, zblk in _iter_root_blocks(disk_text, frozenset({"zone"})):
            znode = _parse_block(zblk)
            if not znode:
                continue
            is_ko = False
            ko_tracks = ko_vias = ko_pads = ko_copper = ko_fps = False
            z_net = ""
            z_net_name = ""
            z_layer_names: List[str] = []
            z_pts_nm: List[Tuple[int, int]] = []
            for ch in znode[1:]:
                if not isinstance(ch, list) or not ch:
                    continue
                tag = str(ch[0])
                if tag == "keepout":
                    is_ko = True
                    for kch in ch[1:]:
                        if isinstance(kch, list) and len(kch) >= 2:
                            kkey = str(kch[0]).lower()
                            kval = str(kch[1]).lower() == "not_allowed"
                            if kkey == "tracks":
                                ko_tracks = kval
                            elif kkey == "vias":
                                ko_vias = kval
                            elif kkey == "pads":
                                ko_pads = kval
                            elif kkey in ("copperpour", "copper"):
                                ko_copper = kval
                            elif kkey == "footprints":
                                ko_fps = kval
                elif tag == "net_name" and len(ch) >= 2:
                    z_net_name = str(ch[1])
                elif tag == "net" and len(ch) >= 2:
                    raw_n = str(ch[1])
                    z_net = disk_net_by_code.get(raw_n, raw_n)
                elif tag == "layer" and len(ch) >= 2:
                    z_layer_names.append(str(ch[1]))
                elif tag == "layers":
                    z_layer_names.extend(str(x) for x in ch[1:])
                elif tag == "polygon":
                    for pch in ch[1:]:
                        if isinstance(pch, list) and pch and str(pch[0]) == "pts":
                            for pt in pch[1:]:
                                if isinstance(pt, list) and len(pt) >= 3 and str(pt[0]) == "xy":
                                    z_pts_nm.append((round(float(pt[1]) * NM_PER_MM), round(float(pt[2]) * NM_PER_MM)))
            eff_net = "" if is_ko else (z_net_name or z_net)
            eff_perms = (ko_tracks, ko_vias, ko_pads, ko_copper, ko_fps) if is_ko else (False, False, False, False, False)
            z_layers = tuple(sorted(int(_resolve_ipc_layer(board, ln)) for ln in z_layer_names if ln))
            disk_zones[(is_ko, eff_perms, eff_net, z_layers, tuple(z_pts_nm))] += 1

        if live_zones != disk_zones:
            raise RuntimeError(
                "Board has unsaved changes; save in KiCad before running slime "
                "(live zones/keepouts differ from saved .kicad_pcb)."
            )


def _is_valid_ipc_layer_id(lid: Any) -> bool:
    if lid is None:
        return False
    try:
        from kipy.proto.board import board_types_pb2

        invalid = {
            getattr(board_types_pb2.BoardLayer, name, None)
            for name in ("BL_UNKNOWN", "BL_UNDEFINED", "BL_UNSELECTED")
        }
        if lid in invalid:
            return False
    except Exception:
        pass
    if isinstance(lid, int) and lid <= 0:
        return False
    return True


def _resolve_ipc_layer(board: Any, layer_name: str) -> Any:
    """Strictly resolve a KiCad copper layer name (`F.Cu`, `In1.Cu`, `B.Cu`) to a valid `kipy` layer ID."""
    for method_name in ("get_layer_by_name", "layer_id_from_name"):
        fn = getattr(board, method_name, None)
        if callable(fn):
            try:
                lid = fn(layer_name)
                if _is_valid_ipc_layer_id(lid):
                    return lid
            except Exception:
                pass
    try:
        from kipy.proto.board import board_types_pb2

        enum_name = "BL_" + layer_name.replace(".", "_")
        if hasattr(board_types_pb2.BoardLayer, enum_name):
            lid = getattr(board_types_pb2.BoardLayer, enum_name)
            if _is_valid_ipc_layer_id(lid):
                return lid
    except Exception:
        pass
    raise ValueError(f"Unresolved KiCad IPC layer name: {layer_name!r}")


def _seg_geom_key(layer_id: Any, width_nm: int, p0_nm: Tuple[int, int], p1_nm: Tuple[int, int], net_name: str) -> Tuple[Any, ...]:
    a, b = (p0_nm, p1_nm) if p0_nm <= p1_nm else (p1_nm, p0_nm)
    return ("seg", int(layer_id), int(width_nm), a, b, net_name)


def _arc_geom_key(
    layer_id: Any,
    width_nm: int,
    start_nm: Tuple[int, int],
    mid_nm: Tuple[int, int],
    end_nm: Tuple[int, int],
    net_name: str,
) -> Tuple[Any, ...]:
    a, b = (start_nm, end_nm) if start_nm <= end_nm else (end_nm, start_nm)
    return ("arc", int(layer_id), int(width_nm), a, mid_nm, b, net_name)


def _via_geom_key(pos_nm: Tuple[int, int], diam_nm: int, drill_nm: int, net_name: str) -> Tuple[Any, ...]:
    return ("via", pos_nm, int(diam_nm), int(drill_nm), net_name)


def _collect_retained_copper_keys(
    board: Any,
    *,
    replace_existing: bool,
) -> Tuple[Set[str], Counter[Tuple[Any, ...]]]:
    """Return `(retained_uuids, retained_geom_counter)` for existing copper that will stay on the live board."""
    uuids: Set[str] = set()
    geoms: Counter[Tuple[Any, ...]] = Counter()

    get_tracks = getattr(board, "get_tracks", None)
    if callable(get_tracks):
        try:
            for item in get_tracks():
                is_retained = (not replace_existing) or bool(getattr(item, "locked", False))
                if not is_retained:
                    continue
                uid = _item_uuid_str(item)
                if uid:
                    uuids.add(uid)
                lid = getattr(item, "layer", 0)
                w_nm = int(getattr(item, "width", 0))
                s_nm = _vec_xy_nm(getattr(item, "start", None))
                e_nm = _vec_xy_nm(getattr(item, "end", None))
                net_nm = _item_net_name(item)
                if hasattr(item, "mid") and getattr(item, "mid", None) is not None:
                    m_nm = _vec_xy_nm(item.mid)
                    geoms[_arc_geom_key(lid, w_nm, s_nm, m_nm, e_nm, net_nm)] += 1
                else:
                    geoms[_seg_geom_key(lid, w_nm, s_nm, e_nm, net_nm)] += 1
        except Exception:
            pass

    get_vias = getattr(board, "get_vias", None)
    if callable(get_vias):
        try:
            for item in get_vias():
                is_retained = (not replace_existing) or bool(getattr(item, "locked", False))
                if not is_retained:
                    continue
                uid = _item_uuid_str(item)
                if uid:
                    uuids.add(uid)
                pos_nm = _vec_xy_nm(getattr(item, "position", None))
                d_nm = int(getattr(item, "diameter", 0))
                dr_nm = int(getattr(item, "drill_diameter", 0))
                geoms[_via_geom_key(pos_nm, d_nm, dr_nm, _item_net_name(item))] += 1
        except Exception:
            pass

    return uuids, geoms


def _build_copper_items(
    board: Any,
    segs: List[Dict[str, Any]],
    arcs: List[Dict[str, Any]],
    vias: List[Dict[str, Any]],
    *,
    replace_existing: bool = True,
) -> List[Any]:
    from kipy import board_types
    from kipy.board_types import Track, Via
    from kipy.geometry import Vector2

    nets_by_name: Dict[str, Any] = {}
    nets_by_code: Dict[str, Any] = {}
    for net in board.get_nets():
        nets_by_name[net.name] = net
        nets_by_code[str(net.code)] = net

    def _resolve_net_strict(raw_net: str, item_desc: str) -> Any:
        if not raw_net:
            return None
        if raw_net in nets_by_name:
            return nets_by_name[raw_net]
        if raw_net in nets_by_code:
            return nets_by_code[raw_net]
        raise ValueError(f"Unresolved net {raw_net!r} for {item_desc} on live KiCad board")

    retained_uuids, retained_geoms = _collect_retained_copper_keys(board, replace_existing=replace_existing)

    def _is_retained_duplicate(uid: str, gkey: Tuple[Any, ...]) -> bool:
        if uid and uid in retained_uuids:
            if retained_geoms.get(gkey, 0) > 0:
                retained_geoms[gkey] -= 1
            return True
        if retained_geoms.get(gkey, 0) > 0:
            retained_geoms[gkey] -= 1
            return True
        return False

    items: List[Any] = []
    for s in segs:
        lid = _resolve_ipc_layer(board, str(s["layer"]))
        raw_net = str(s.get("net", ""))
        net_obj = _resolve_net_strict(raw_net, f"segment on {s['layer']}")
        net_name = str(getattr(net_obj, "name", raw_net)) if net_obj is not None else ""
        p0_nm = (round(s["start_mm"][0] * NM_PER_MM), round(s["start_mm"][1] * NM_PER_MM))
        p1_nm = (round(s["end_mm"][0] * NM_PER_MM), round(s["end_mm"][1] * NM_PER_MM))
        w_nm = round(s["width_mm"] * NM_PER_MM)
        if _is_retained_duplicate(str(s.get("uuid", "")), _seg_geom_key(lid, w_nm, p0_nm, p1_nm, net_name)):
            continue
        tr = Track()
        tr.start = Vector2.from_xy(p0_nm[0], p0_nm[1])
        tr.end = Vector2.from_xy(p1_nm[0], p1_nm[1])
        tr.width = w_nm
        tr.layer = lid
        if net_obj is not None:
            tr.net = net_obj
        if s.get("locked") and hasattr(tr, "locked"):
            tr.locked = True
        items.append(tr)

    if arcs:
        arc_cls = getattr(board_types, "ArcTrack", None)
        if arc_cls is None:
            raise RuntimeError("Installed kicad-python does not expose ArcTrack; refusing partial copper writeback")
        for a in arcs:
            lid = _resolve_ipc_layer(board, str(a["layer"]))
            raw_net = str(a.get("net", ""))
            net_obj = _resolve_net_strict(raw_net, f"arc on {a['layer']}")
            net_name = str(getattr(net_obj, "name", raw_net)) if net_obj is not None else ""
            s_nm = (round(a["start_mm"][0] * NM_PER_MM), round(a["start_mm"][1] * NM_PER_MM))
            m_nm = (round(a["mid_mm"][0] * NM_PER_MM), round(a["mid_mm"][1] * NM_PER_MM))
            e_nm = (round(a["end_mm"][0] * NM_PER_MM), round(a["end_mm"][1] * NM_PER_MM))
            w_nm = round(a["width_mm"] * NM_PER_MM)
            if _is_retained_duplicate(str(a.get("uuid", "")), _arc_geom_key(lid, w_nm, s_nm, m_nm, e_nm, net_name)):
                continue
            arc = arc_cls()
            arc.start = Vector2.from_xy(s_nm[0], s_nm[1])
            arc.mid = Vector2.from_xy(m_nm[0], m_nm[1])
            arc.end = Vector2.from_xy(e_nm[0], e_nm[1])
            arc.width = w_nm
            arc.layer = lid
            if net_obj is not None:
                arc.net = net_obj
            if a.get("locked") and hasattr(arc, "locked"):
                arc.locked = True
            items.append(arc)

    via_type_enum = None
    try:
        from kipy.proto.board import board_types_pb2

        via_type_enum = board_types_pb2.ViaType
    except Exception:
        via_type_enum = None

    for v in vias:
        raw_net = str(v.get("net", ""))
        net_obj = _resolve_net_strict(raw_net, f"via at {v.get('xy_mm')}")
        net_name = str(getattr(net_obj, "name", raw_net)) if net_obj is not None else ""
        layers = [str(x) for x in (v.get("layers") or ["F.Cu", "B.Cu"])]
        if len(layers) != 2:
            raise ValueError(f"Via must specify exactly 2 span layers, got {layers!r}")
        start_lid = _resolve_ipc_layer(board, layers[0])
        end_lid = _resolve_ipc_layer(board, layers[1])

        pos_nm = (round(v["xy_mm"][0] * NM_PER_MM), round(v["xy_mm"][1] * NM_PER_MM))
        d_nm = round(v["size_mm"] * NM_PER_MM)
        dr_nm = round(v["drill_mm"] * NM_PER_MM)
        if _is_retained_duplicate(str(v.get("uuid", "")), _via_geom_key(pos_nm, d_nm, dr_nm, net_name)):
            continue

        via = Via()
        via.position = Vector2.from_xy(pos_nm[0], pos_nm[1])
        via.diameter = d_nm
        via.drill_diameter = dr_nm
        if net_obj is not None:
            via.net = net_obj

        is_through = {layers[0], layers[1]} == {"F.Cu", "B.Cu"}
        if not is_through:
            blind_val = getattr(via_type_enum, "VT_BLIND_BURIED", None) if via_type_enum is not None else None
            if blind_val is None or not hasattr(via, "padstack") or not hasattr(via.padstack, "drill"):
                raise ValueError(
                    f"Unsupported blind/buried via span {layers!r} in installed kicad-python SDK"
                )
            via.type = blind_val
            via.padstack.drill.start_layer = start_lid
            via.padstack.drill.end_layer = end_lid
            if via.padstack.drill.start_layer != start_lid or via.padstack.drill.end_layer != end_lid:
                raise ValueError(f"Failed to preserve blind/buried via layer span {layers!r}")

        if v.get("locked") and hasattr(via, "locked"):
            via.locked = True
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
    # Validate and build ALL copper items BEFORE removing existing copper or beginning a commit.
    items = _build_copper_items(
        board,
        segs,
        list(arcs or ()),
        vias,
        replace_existing=replace_existing,
    )
    existing = _collect_existing_unlocked_copper(board) if replace_existing else []
    if not items and not existing:
        return 0

    commit = board.begin_commit()
    try:
        if existing and hasattr(board, "remove_items"):
            board.remove_items(existing)
        if items:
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
    copper_items = _build_copper_items(
        board,
        segs,
        arcs,
        vias,
        replace_existing=replace_existing,
    )
    existing = _collect_existing_unlocked_copper(board) if (replace_existing and (copper_items or segs or vias)) else []
    if not fp_updates and not copper_items and not existing:
        return (0, 0)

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

    if refill_zones and (copper_items or existing) and hasattr(board, "refill_zones"):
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


def _resolve_artifact_inside(raw_path: Any, base_dir: Path) -> Optional[Path]:
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    cand = Path(raw_path)
    if not cand.is_absolute():
        cand = base_dir / cand
    if cand.is_symlink() or not cand.is_file():
        return None
    resolved = cand.resolve()
    if not resolved.is_relative_to(base_dir.resolve()):
        return None
    return resolved


def _route_report_ok(summary: Dict[str, Any]) -> Tuple[bool, str]:
    if not isinstance(summary, dict) or not summary:
        return False, "slime route did not emit a structured JSON summary"
    if summary.get("ok") is False:
        return False, "slime route reported ok=False"
    if summary.get("cancelled") is True:
        return False, "slime route was cancelled"
    drc = summary.get("drc")
    if not isinstance(drc, dict):
        return False, "slime route summary missing verified DRC receipt"
    if drc.get("drc_skipped") is not False:
        return False, "slime route DRC was skipped or unverified"
    raw_v = drc.get("violations")
    raw_u = drc.get("unconnected")
    raw_p = drc.get("schematic_parity")
    if (
        isinstance(raw_v, bool)
        or not isinstance(raw_v, int)
        or isinstance(raw_u, bool)
        or not isinstance(raw_u, int)
        or isinstance(raw_p, bool)
        or not isinstance(raw_p, int)
    ):
        return False, "slime route DRC receipt missing verified integer counts"
    if raw_v != 0 or raw_u != 0 or raw_p != 0:
        return False, f"slime route DRC not clean (violations={raw_v}, unconnected={raw_u}, parity={raw_p})"
    return True, ""


def _verify_drc_artifact_hash(summary: Dict[str, Any], pcb_path: Path) -> Tuple[bool, str]:
    drc = summary.get("drc")
    if not isinstance(drc, dict):
        return False, "verified DRC receipt missing from route summary"
    expected = drc.get("pcb_sha256")
    if not isinstance(expected, str) or not expected.strip():
        return False, "verified DRC receipt missing pcb_sha256"
    actual = hashlib.sha256(pcb_path.read_bytes()).hexdigest()
    if actual != expected.strip():
        return False, f"verified DRC receipt pcb_sha256 does not match {pcb_path.name}"
    return True, ""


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
    heal_thermals: bool = False,
    fast: bool = False,
    silk: bool = False,
    refill_zones: bool = True,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> int:
    """Execute `route`, `place`, or `build` against the active KiCad board over pure IPC."""
    if silk:
        print(
            "slime-kicad-ipc: --silk is not supported over KiCad IPC writeback yet (run `slime silk` via CLI).",
            file=sys.stderr,
        )
        return 1
    if heal_thermals:
        print(
            "slime-kicad-ipc: thermal pad overrides cannot be written back over KiCad IPC; "
            "run without --heal-thermals or use `slime route` directly.",
            file=sys.stderr,
        )
        return 1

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
        print(
            "slime-kicad-ipc: Could not match active PCB to an exact saved .kicad_pcb file on disk; "
            "save the PCB before running Slime.",
            file=sys.stderr,
        )
        return 1

    disk_bytes = board_path.read_bytes()
    pre_sha256 = hashlib.sha256(disk_bytes).hexdigest()
    pre_sidecars = _sidecar_digests(board_path)
    try:
        _verify_live_matches_disk(board, disk_bytes.decode("utf-8", errors="replace"))
    except Exception as exc:
        print(f"slime-kicad-ipc: {exc}", file=sys.stderr)
        return 1

    has_locked_copper = _board_has_locked_copper(board)
    effective_keep_existing = bool(keep_existing or has_locked_copper)
    pre_live_fp = _live_board_fingerprint(board)
    cli_cmd = _resolve_slime_cli(cli_override)

    def _build_route_cmd(in_pcb: Path, out_dir: Path) -> List[str]:
        # Always pass --no-heal-thermals so CLI DRC validates the exact copper IPC can commit.
        cmd = [*cli_cmd, "route", str(in_pcb), "-o", str(out_dir), "--no-heal-thermals", "--json"]
        if step_um is not None:
            cmd.extend(["--step-um", str(step_um)])
        if effective_keep_existing:
            cmd.append("--keep-existing-tracks")
        if not self_heal:
            cmd.append("--no-self-heal")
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
                summary = _parse_json_stdout(proc.stdout)
                if proc.returncode != 0:
                    print(
                        f"slime-kicad-ipc: route did not succeed (exit {proc.returncode}); refusing commit. "
                        f"{proc.stderr or proc.stdout}",
                        file=sys.stderr,
                    )
                    return 1
                ok, reason = _route_report_ok(summary)
                if not ok:
                    print(f"slime-kicad-ipc: refusing commit: {reason}.", file=sys.stderr)
                    return 1
                routed_pcb = _resolve_artifact_inside(summary.get("routed_pcb"), out_dir)
                if routed_pcb is None:
                    print("slime-kicad-ipc: slime produced no verified routed .kicad_pcb artifact.", file=sys.stderr)
                    return 1
                hash_ok, hash_reason = _verify_drc_artifact_hash(summary, routed_pcb)
                if not hash_ok:
                    print(f"slime-kicad-ipc: refusing commit: {hash_reason}.", file=sys.stderr)
                    return 1
                segs, arcs, vias = _parse_routed_copper_sexpr(routed_pcb.read_text(encoding="utf-8", errors="replace"))
                _verify_board_unchanged(board, board_path, pre_sha256, pre_live_fp, pre_sidecars)
                applied = _apply_route_commit(
                    board,
                    segs,
                    vias,
                    arcs=arcs,
                    replace_existing=not effective_keep_existing,
                    refill_zones=refill_zones,
                )
                print(_format_route_report(summary, applied))
                return 0

            if action == "place":
                out_dir = tmp / "plan"
                print(f"slime-kicad-ipc: floorplanning {board_path.name}...", file=sys.stderr, flush=True)
                cmd = [*cli_cmd, "plan", str(board_path), "-o", str(out_dir), "--json"]
                proc = _run_subprocess(cmd, timeout_s=timeout_s)
                summary = _parse_json_stdout(proc.stdout)
                if proc.returncode != 0 or summary.get("ok") is not True:
                    print(
                        f"slime-kicad-ipc: plan did not pass verification (exit {proc.returncode}, ok={summary.get('ok')}); "
                        f"refusing commit. {proc.stderr or proc.stdout}",
                        file=sys.stderr,
                    )
                    return 1
                poses_path = _resolve_artifact_inside(str(out_dir / "poses.json"), out_dir)
                if poses_path is None:
                    print("slime-kicad-ipc: slime produced no poses.json output.", file=sys.stderr)
                    return 1
                poses = json.loads(poses_path.read_text(encoding="utf-8"))
                _verify_board_unchanged(board, board_path, pre_sha256, pre_live_fp, pre_sidecars)
                applied = _apply_place_commit(board, poses)
                print(f"slime-kicad-ipc: updated {applied} footprint pose(s) in one undo commit.")
                return 0

            if action == "build":
                build_dir = tmp / "build"
                # Always disable silk & thermal healing so CLI DRC certifies the exact IPC-writable diff.
                build_cmd = [
                    *cli_cmd,
                    "build",
                    str(board_path),
                    "-o",
                    str(build_dir),
                    "--place",
                    "auto",
                    "--no-silk",
                    "--no-heal-thermals",
                    "--json",
                ]
                if step_um is not None:
                    build_cmd.extend(["--step-um", str(step_um)])
                if effective_keep_existing:
                    build_cmd.append("--keep-existing-tracks")
                if not self_heal:
                    build_cmd.append("--no-self-heal")
                if fast:
                    build_cmd.append("--fast")
                print(f"slime-kicad-ipc: running hands-off build for {board_path.name}...", file=sys.stderr, flush=True)
                b_proc = _run_subprocess(build_cmd, timeout_s=timeout_s)
                summary = _parse_json_stdout(b_proc.stdout)
                if b_proc.returncode != 0 or summary.get("ok") is not True:
                    print(
                        f"slime-kicad-ipc: build did not pass verification (exit {b_proc.returncode}, ok={summary.get('ok')}); "
                        f"refusing commit. {b_proc.stderr or b_proc.stdout}",
                        file=sys.stderr,
                    )
                    return 1
                ok, reason = _route_report_ok(summary)
                if not ok:
                    print(f"slime-kicad-ipc: refusing commit: {reason}.", file=sys.stderr)
                    return 1
                final_pcb = _resolve_artifact_inside(summary.get("final_pcb"), build_dir)
                if final_pcb is None:
                    print("slime-kicad-ipc: slime build produced no verified final_pcb artifact.", file=sys.stderr)
                    return 1
                hash_ok, hash_reason = _verify_drc_artifact_hash(summary, final_pcb)
                if not hash_ok:
                    print(f"slime-kicad-ipc: refusing commit: {hash_reason}.", file=sys.stderr)
                    return 1
                placement_info = summary.get("placement")
                placement_action = (
                    str(placement_info.get("action") or "")
                    if isinstance(placement_info, dict)
                    else str(summary.get("placement_action") or "")
                )
                if placement_action == "failed":
                    print("slime-kicad-ipc: build placement failed; refusing commit.", file=sys.stderr)
                    return 1
                poses: Dict[str, Any] = {}
                if placement_action == "ran":
                    raw_poses_path = (
                        placement_info.get("poses_json")
                        if isinstance(placement_info, dict) and placement_info.get("poses_json")
                        else str(build_dir / "place" / "poses.json")
                    )
                    poses_path = _resolve_artifact_inside(raw_poses_path, build_dir)
                    if poses_path is None:
                        print(
                            "slime-kicad-ipc: build ran placement but produced no verified poses.json; refusing commit.",
                            file=sys.stderr,
                        )
                        return 1
                    parsed_poses = json.loads(poses_path.read_text(encoding="utf-8"))
                    if not isinstance(parsed_poses, dict) or not parsed_poses:
                        print(
                            "slime-kicad-ipc: build placement poses.json is empty or invalid; refusing commit.",
                            file=sys.stderr,
                        )
                        return 1
                    poses = parsed_poses
                segs, arcs, vias = _parse_routed_copper_sexpr(final_pcb.read_text(encoding="utf-8", errors="replace"))
                _verify_board_unchanged(board, board_path, pre_sha256, pre_live_fp, pre_sidecars)
                fp_cnt, cu_cnt = _apply_build_commit(
                    board,
                    poses,
                    segs,
                    arcs,
                    vias,
                    replace_existing=not effective_keep_existing,
                    refill_zones=refill_zones,
                )
                raw_route_sum = summary.get("route") or summary.get("route_summary")
                route_sum: Dict[str, Any] = raw_route_sum if isinstance(raw_route_sum, dict) else summary
                print(
                    f"slime-kicad-ipc: updated {fp_cnt} footprint(s) and applied {cu_cnt} routed item(s) "
                    f"in one undo commit | {_format_route_report(route_sum, cu_cnt).split(': ', 1)[1]}"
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
    parser.add_argument(
        "--no-heal-thermals",
        action="store_true",
        default=True,
        help="Disable starved-thermal SMD pad healing (default on for IPC writeback parity).",
    )
    parser.add_argument("--fast", action="store_true", help="Single DRC zone refill (faster interactive runs).")
    parser.add_argument("--silk", action="store_true", help="Unsupported in IPC mode (rejected cleanly).")
    parser.add_argument("--no-refill-zones", action="store_true", help="Skip automatic KiCad IPC zone refill after commit.")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="Subprocess timeout in seconds.")
    args = parser.parse_args(argv)
    return run_action(
        args.action,
        cli_override=args.cli,
        step_um=args.step_um,
        keep_existing=args.keep_existing,
        self_heal=not args.no_self_heal,
        heal_thermals=False,
        fast=args.fast,
        silk=args.silk,
        refill_zones=not args.no_refill_zones,
        timeout_s=args.timeout,
    )


if __name__ == "__main__":
    raise SystemExit(main())
