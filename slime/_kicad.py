"""Centralized lazy KiCad SWIG `pcbnew`, `kicad-cli`, geometry, and S-expression helpers."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any

import shapely as sh
from shapely import Polygon, union_all

from slime.config import NM, resolve_kicad_cli
from slime.io_utils import _assert_no_symlink_components, atomic_write_bytes

_SEXPR_OUTSIDE_RE = re.compile(r'[()";]')
_SEXPR_STR_RE = re.compile(r'["\\]')
_ATOM_END_RE = re.compile(r'[\s()"]')


def quote_kicad_sexpr_str(value: str) -> str:
    """Return a KiCad S-expression double-quoted string with exact backslash escaping."""
    escaped = (
        str(value)
        .replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\r", "\\r")
        .replace("\n", "\\n")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


def pcbnew():
    """Lazily import KiCad's `pcbnew` module and apply the SWIG iterator shim once."""
    import pcbnew as k

    if hasattr(k, "SwigPyIterator") and not hasattr(k.SwigPyIterator, "next"):
        k.SwigPyIterator.next = k.SwigPyIterator.__next__
    return k


def shape_poly_set_to_shapely(
    poly_set: Any,
    *,
    unit: str = "nm",
    fix_invalid: bool = False,
    allow_empty: bool = False,
):
    """Convert a KiCad `SHAPE_POLY_SET` to a Shapely geometry preserving all interior holes.

    `unit="nm"` preserves exact integer nanometre coordinates (raises on invalid/empty unless
    `fix_invalid` / `allow_empty` are set). `unit="mm"` converts to millimetres.
    """
    scale = 1.0 if unit == "nm" else (1.0 / NM)
    if unit not in ("nm", "mm"):
        raise ValueError(f"unit must be 'nm' or 'mm', got {unit!r}")

    def _ring(chain: Any) -> list[tuple[float, float]]:
        if unit == "nm":
            return [(chain.CPoint(i).x, chain.CPoint(i).y) for i in range(chain.PointCount())]
        return [
            (chain.CPoint(i).x * scale, chain.CPoint(i).y * scale)
            for i in range(chain.PointCount())
        ]

    polys: list[Polygon] = []
    for idx in range(poly_set.OutlineCount()):
        ext = _ring(poly_set.Outline(idx))
        if len(ext) < 3:
            if allow_empty or fix_invalid:
                continue
            raise ValueError("invalid or empty contour")
        holes = []
        for h_idx in range(poly_set.HoleCount(idx)):
            hr = _ring(poly_set.Hole(idx, h_idx))
            if len(hr) >= 3:
                holes.append(hr)
        poly = Polygon(ext, holes)
        if not poly.is_valid:
            if fix_invalid:
                poly = poly.buffer(0)
            else:
                raise ValueError("invalid or empty contour")
        if poly.is_empty or not poly.area:
            if allow_empty or fix_invalid:
                continue
            raise ValueError("invalid or empty contour")
        polys.append(poly)

    if not polys:
        if allow_empty:
            return sh.GeometryCollection()
        raise ValueError("geometry required")
    return polys[0] if len(polys) == 1 else union_all(polys)


def run_kicad_drc(
    pcb_path: str | Path,
    out_json: str | Path,
    *,
    refill_zones: bool = True,
    save_board: bool = False,
    schematic_parity: bool = True,
    all_track_errors: bool = True,
    timeout_s: float = 120.0,
    readonly_verify: bool = False,
    fast_connectivity_only: bool = False,
) -> dict[str, Any]:
    """Run `kicad-cli pcb drc` with isolated config/temp dirs and return parsed JSON.

    When `readonly_verify=True` (requires `save_board=False`), hashes `pcb_path` before and
    after invoking `kicad-cli` and raises `RuntimeError` if the board file was modified.
    When `fast_connectivity_only=True` (requires `save_board=False`), strips non-connectivity
    rule severities in a temp `.kicad_pro` copy to speed up intermediate pour-repair checks.
    """
    pcb = Path(pcb_path)
    if not pcb.is_file():
        raise FileNotFoundError(f"Board file not found: {pcb}")
    if timeout_s <= 0:
        raise ValueError(f"timeout_s must be positive, got {timeout_s!r}")
    if readonly_verify and save_board:
        raise ValueError("readonly_verify=True cannot be combined with save_board=True")
    if fast_connectivity_only and save_board:
        raise ValueError("fast_connectivity_only=True cannot be combined with save_board=True")

    out = Path(out_json)
    _assert_no_symlink_components(out)
    if out.is_dir():
        raise IsADirectoryError(f"DRC output path is a directory: {out}")

    pcb_resolved = pcb.resolve(strict=True)
    out_resolved = out.resolve()
    if pcb_resolved == out_resolved:
        raise ValueError(f"DRC output path ({out}) must not alias input board ({pcb})")
    if out.exists():
        try:
            if os.path.samefile(pcb_resolved, out):
                raise ValueError(f"DRC output path ({out}) aliases input board ({pcb}) via hard link")
        except OSError:
            pass

    before_sha256 = hashlib.sha256(pcb.read_bytes()).digest() if readonly_verify else None

    cli = resolve_kicad_cli()

    with tempfile.TemporaryDirectory(prefix="slime-kicad-") as tmp:
        tmp_path = Path(tmp)
        report_dir = tmp_path / "drc-out"
        report_dir.mkdir(mode=0o700)
        tmp_report = report_dir / "drc-report.json"

        target_pcb = pcb
        if fast_connectivity_only:
            import shutil

            work_pcb = tmp_path / pcb.name
            shutil.copy2(pcb, work_pcb)
            for sfx in (".kicad_pro", ".kicad_dru"):
                sidecar = pcb.with_suffix(sfx)
                if sidecar.is_file():
                    shutil.copy2(sidecar, work_pcb.with_suffix(sfx))
            pro_file = work_pcb.with_suffix(".kicad_pro")
            if pro_file.is_file():
                pro_data = json.loads(pro_file.read_text(encoding="utf-8"))
                sev = pro_data.setdefault("board", {}).setdefault("design_settings", {}).setdefault("rule_severities", {})
                for key_s in list(sev.keys()):
                    if key_s != "unconnected_items":
                        sev[key_s] = "ignore"
                sev["unconnected_items"] = "error"
                pro_file.write_text(json.dumps(pro_data, indent=2), encoding="utf-8")
            target_pcb = work_pcb

        cmd = [
            str(cli),
            "pcb",
            "drc",
            "--severity-all",
            "--format",
            "json",
            "-o",
            str(tmp_report),
        ]
        if all_track_errors:
            cmd.append("--all-track-errors")
        if schematic_parity:
            cmd.append("--schematic-parity")
        if refill_zones:
            cmd.append("--refill-zones")
        if save_board:
            cmd.append("--save-board")
        cmd.append(str(target_pcb))

        env = dict(os.environ)
        env["KICAD_CONFIG_HOME"] = str(tmp_path)
        env["TMPDIR"] = str(tmp_path)
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env=env,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(f"kicad-cli not found at {cli}") from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"kicad-cli pcb drc timed out after {timeout_s}s") from exc
        except OSError as exc:
            raise RuntimeError(f"Failed to launch kicad-cli at {cli}: {exc}") from exc

        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"kicad-cli pcb drc failed (exit {proc.returncode}): {err}")
        if tmp_report.is_symlink() or not tmp_report.is_file():
            raise RuntimeError(f"kicad-cli pcb drc succeeded without writing a fresh report for {pcb.name}")
        if before_sha256 is not None:
            after_sha256 = hashlib.sha256(pcb.read_bytes()).digest()
            if after_sha256 != before_sha256:
                raise RuntimeError(f"kicad-cli pcb drc unexpectedly modified read-only board {pcb}")

        try:
            raw_bytes = tmp_report.read_bytes()
            parsed = json.loads(raw_bytes.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"kicad-cli pcb drc wrote unreadable JSON for {pcb.name}: {exc}") from exc
        if not isinstance(parsed, dict):
            raise RuntimeError(f"kicad-cli pcb drc output for {pcb.name} is not a JSON object")
        for req_key in ("violations", "unconnected_items", "schematic_parity"):
            if req_key not in parsed or not isinstance(parsed[req_key], list):
                raise RuntimeError(
                    f"kicad-cli pcb drc output for {pcb.name} is missing list-typed {req_key!r}"
                )
        src_field = parsed.get("source")
        if src_field is not None:
            if not isinstance(src_field, str) or Path(src_field).name != pcb.name:
                raise RuntimeError(
                    f"kicad-cli pcb drc report source {src_field!r} does not match board {pcb.name!r}"
                )

    atomic_write_bytes(out, raw_bytes)
    return parsed


# --- Quote- & paren-aware KiCad S-expression utilities ---


def _skip_string_literal(text: str, pos: int) -> int:
    """Advance `pos` (just after an opening `\"`) to the index right after the matching closing `\"`."""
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


def _extract_head_token(text: str, open_idx: int, limit: int) -> str:
    """Extract the unquoted or quoted head token immediately following `(` at `open_idx`."""
    j = open_idx + 1
    while j < limit and text[j].isspace():
        j += 1
    if j >= limit:
        return ""
    if text[j] == '"':
        end_q = _skip_string_literal(text, j + 1)
        return text[j + 1 : max(j + 1, end_q - 1)]
    m = _ATOM_END_RE.search(text, j, limit)
    k = m.start() if m is not None else limit
    return text[j:k]


def _find_root_open_paren(text: str) -> int:
    """Find the opening `(` of the root S-expression form, skipping whitespace and `;` comments."""
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch == "(":
            return i
        if ch == ";":
            nl = text.find("\n", i + 1)
            i = n if nl < 0 else nl + 1
            continue
        i += 1
    return -1


def iter_top_level_sexpr_spans(text: str) -> list[tuple[str, int, int]]:
    """Return `(head_token, start_idx, end_idx)` for direct children of the root `(kicad_pcb ...)` form.

    Handles quoted strings with backslash escapes, `;` line comments, and arbitrary whitespace/CRLF.
    """
    n = len(text)
    root_open = _find_root_open_paren(text)
    if root_open < 0:
        return []
    pos = root_open + 1

    # Skip root head atom (e.g. kicad_pcb)
    while pos < n and text[pos].isspace():
        pos += 1
    if pos < n and text[pos] == '"':
        pos = _skip_string_literal(text, pos + 1)
    else:
        m_atom = _ATOM_END_RE.search(text, pos)
        pos = m_atom.start() if m_atom is not None else n

    spans: list[tuple[str, int, int]] = []
    depth = 1
    child_start = -1

    while pos < n:
        m = _SEXPR_OUTSIDE_RE.search(text, pos)
        if m is None:
            break
        idx = m.start()
        ch = text[idx]
        if ch == '"':
            pos = _skip_string_literal(text, idx + 1)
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
            pos = idx + 1
            continue
        # ch == ")"
        if depth == 2 and child_start >= 0:
            end = idx + 1
            spans.append((_extract_head_token(text, child_start, end), child_start, end))
            child_start = -1
        depth -= 1
        if depth <= 0:
            break
        pos = idx + 1

    return spans


def _strip_subforms(block: str, drop_heads: frozenset[str]) -> str:
    """Remove direct child S-expression subforms whose head token is in `drop_heads`."""
    n = len(block)
    if not block.startswith("("):
        return block
    out: list[str] = []
    last = 0
    pos = 1
    depth = 1
    child_start = -1

    while pos < n:
        m = _SEXPR_OUTSIDE_RE.search(block, pos)
        if m is None:
            break
        idx = m.start()
        ch = block[idx]
        if ch == '"':
            pos = _skip_string_literal(block, idx + 1)
            continue
        if ch == ";":
            if idx == 0 or block[idx - 1].isspace():
                nl = block.find("\n", idx + 1)
                pos = n if nl < 0 else nl + 1
            else:
                pos = idx + 1
            continue
        if ch == "(":
            depth += 1
            if depth == 2:
                child_start = idx
            pos = idx + 1
            continue
        # ch == ")"
        if depth == 2 and child_start >= 0:
            end = idx + 1
            head = _extract_head_token(block, child_start, end)
            if head in drop_heads:
                cut_start = child_start
                while cut_start > last and block[cut_start - 1] in " \t":
                    cut_start -= 1
                if cut_start > last and block[cut_start - 1] == "\n":
                    cut_start -= 1
                    if cut_start > last and block[cut_start - 1] == "\r":
                        cut_start -= 1
                out.append(block[last:cut_start])
                last = end
            child_start = -1
        depth -= 1
        if depth <= 0:
            break
        pos = idx + 1

    out.append(block[last:])
    return "".join(out)


def _has_direct_child(block: str, head_name: str) -> bool:
    """Return True if S-expression `block` has a direct child form `(head_name ...)`."""
    n = len(block)
    pos = 1
    depth = 1
    while pos < n:
        m = _SEXPR_OUTSIDE_RE.search(block, pos)
        if m is None:
            break
        idx = m.start()
        ch = block[idx]
        if ch == '"':
            pos = _skip_string_literal(block, idx + 1)
            continue
        if ch == ";":
            if idx == 0 or block[idx - 1].isspace():
                nl = block.find("\n", idx + 1)
                pos = n if nl < 0 else nl + 1
            else:
                pos = idx + 1
            continue
        if ch == "(":
            depth += 1
            if depth == 2 and _extract_head_token(block, idx, n) == head_name:
                return True
            pos = idx + 1
            continue
        # ch == ")"
        depth -= 1
        if depth <= 0:
            break
        pos = idx + 1
    return False


def strip_kicad_copper_sexpr(text: str) -> str:
    """Remove top-level `(segment ...)`, `(via ...)`, and `(arc ...)` forms cleanly."""
    drop = frozenset({"segment", "via", "arc"})
    spans = iter_top_level_sexpr_spans(text)
    out: list[str] = []
    last = 0
    for head, start, end in spans:
        if head in drop:
            cut = start
            while cut > last and text[cut - 1] in " \t":
                cut -= 1
            if cut > last and text[cut - 1] == "\n":
                cut -= 1
                if cut > last and text[cut - 1] == "\r":
                    cut -= 1
            out.append(text[last:cut])
            last = end
    out.append(text[last:])
    return "".join(out)


def extract_kicad_zones_sexpr(
    text: str,
    *,
    include_keepouts: bool = False,
    strip_filled: bool = True,
) -> list[str]:
    """Extract top-level `(zone ...)` S-expression blocks safely (respecting quotes/keepouts)."""
    zones: list[str] = []
    for head, start, end in iter_top_level_sexpr_spans(text):
        if head != "zone":
            continue
        blk = text[start:end]
        if not include_keepouts and _has_direct_child(blk, "keepout"):
            continue
        if strip_filled:
            blk = _strip_subforms(blk, frozenset({"filled_polygon", "fill_segments"}))
        zones.append(blk)
    return zones


def append_kicad_zones_sexpr(text: str, zone_blocks: list[str]) -> str:
    """Insert `(zone ...)` blocks immediately before the root `(kicad_pcb ...)` closing paren."""
    if not zone_blocks:
        return text
    n = len(text)
    root_open = _find_root_open_paren(text)
    if root_open < 0:
        raise ValueError("Not a valid KiCad S-expression file (missing root '(')")

    pos = root_open
    depth = 0
    root_end = -1
    while pos < n:
        m = _SEXPR_OUTSIDE_RE.search(text, pos)
        if m is None:
            break
        idx = m.start()
        ch = text[idx]
        if ch == '"':
            pos = _skip_string_literal(text, idx + 1)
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
        else:
            depth -= 1
            if depth == 0:
                root_end = idx
                break
        pos = idx + 1
    if root_end < 0:
        raise ValueError("Unbalanced parentheses in KiCad S-expression file")

    indented = "\n".join(f"\t{blk.strip()}" for blk in zone_blocks)
    prefix = text[:root_end].rstrip()
    suffix = text[root_end:]
    return f"{prefix}\n{indented}\n{suffix}"
