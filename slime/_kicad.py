"""Centralized lazy KiCad SWIG `pcbnew`, `kicad-cli`, geometry, and S-expression helpers."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any

import shapely as sh
from shapely import Polygon, union_all

from slime.config import NM, resolve_kicad_cli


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
) -> dict[str, Any]:
    """Run `kicad-cli pcb drc` with isolated config/temp dirs and return parsed JSON."""
    pcb = Path(pcb_path)
    out = Path(out_json)
    out.parent.mkdir(parents=True, exist_ok=True)

    cli = resolve_kicad_cli()
    cmd = [
        str(cli),
        "pcb",
        "drc",
        "--severity-all",
        "--format",
        "json",
        "-o",
        str(out),
    ]
    if all_track_errors:
        cmd.append("--all-track-errors")
    if schematic_parity:
        cmd.append("--schematic-parity")
    if refill_zones:
        cmd.append("--refill-zones")
    if save_board:
        cmd.append("--save-board")
    cmd.append(str(pcb))

    with tempfile.TemporaryDirectory(prefix="slime-kicad-") as tmp:
        env = dict(os.environ)
        env["KICAD_CONFIG_HOME"] = tmp
        env["TMPDIR"] = tmp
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

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"kicad-cli pcb drc failed (exit {proc.returncode}): {err}")
    if not out.is_file():
        raise RuntimeError(f"kicad-cli pcb drc succeeded without writing {out}")
    return json.loads(out.read_text(encoding="utf-8"))


# --- Quote- & paren-aware KiCad S-expression utilities ---


def iter_top_level_sexpr_spans(text: str) -> list[tuple[str, int, int]]:
    """Return `(head_token, start_idx, end_idx)` for direct children of the root `(kicad_pcb ...)` form.

    Handles quoted strings with backslash escapes and arbitrary whitespace/indentation/CRLF.
    """
    n = len(text)
    i = 0
    # Find opening '(' of root form
    while i < n and text[i] != "(":
        i += 1
    if i >= n:
        return []
    i += 1  # step inside root

    # Skip root head atom (e.g. kicad_pcb)
    while i < n and text[i].isspace():
        i += 1
    while i < n and not text[i].isspace() and text[i] not in "()":
        i += 1

    spans: list[tuple[str, int, int]] = []
    in_str = False
    escaped = False
    depth = 1
    child_start = -1

    while i < n:
        ch = text[i]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            i += 1
            continue

        if ch == '"':
            in_str = True
            i += 1
            continue

        if ch == "(":
            depth += 1
            if depth == 2:
                child_start = i
            i += 1
            continue

        if ch == ")":
            if depth == 2 and child_start >= 0:
                end = i + 1
                # Extract head token right after '('
                j = child_start + 1
                while j < end and text[j].isspace():
                    j += 1
                k = j
                while k < end and not text[k].isspace() and text[k] not in "()":
                    k += 1
                spans.append((text[j:k], child_start, end))
                child_start = -1
            depth -= 1
            if depth <= 0:
                break
            i += 1
            continue

        i += 1

    return spans


def _strip_subforms(block: str, drop_heads: frozenset[str]) -> str:
    """Remove direct child S-expression subforms whose head token is in `drop_heads`."""
    n = len(block)
    if not block.startswith("("):
        return block
    out: list[str] = []
    last = 0
    i = 1
    in_str = False
    escaped = False
    depth = 1
    child_start = -1

    while i < n:
        ch = block[i]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == "(":
            depth += 1
            if depth == 2:
                child_start = i
            i += 1
            continue
        if ch == ")":
            if depth == 2 and child_start >= 0:
                end = i + 1
                j = child_start + 1
                while j < end and block[j].isspace():
                    j += 1
                k = j
                while k < end and not block[k].isspace() and block[k] not in "()":
                    k += 1
                head = block[j:k]
                if head in drop_heads:
                    # Also trim leading spaces/tabs on the same line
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
            i += 1
            continue
        i += 1

    out.append(block[last:])
    return "".join(out)


def _has_direct_child(block: str, head_name: str) -> bool:
    """Return True if S-expression `block` has a direct child form `(head_name ...)`."""
    n = len(block)
    i = 1
    in_str = False
    escaped = False
    depth = 1
    while i < n:
        ch = block[i]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == "(":
            depth += 1
            if depth == 2:
                j = i + 1
                while j < n and block[j].isspace():
                    j += 1
                k = j
                while k < n and not block[k].isspace() and block[k] not in "()":
                    k += 1
                if block[j:k] == head_name:
                    return True
            i += 1
            continue
        if ch == ")":
            depth -= 1
            if depth <= 0:
                break
            i += 1
            continue
        i += 1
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
    # Find the exact closing ')' of the root form, ignoring trailing comments/whitespace
    n = len(text)
    i = 0
    while i < n and text[i] != "(":
        i += 1
    if i >= n:
        raise ValueError("Not a valid KiCad S-expression file (missing root '(')")

    in_str = False
    escaped = False
    depth = 0
    root_end = -1
    while i < n:
        ch = text[i]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                root_end = i
                break
        i += 1
    if root_end < 0:
        raise ValueError("Unbalanced parentheses in KiCad S-expression file")

    indented = "\n".join(f"\t{blk.strip()}" for blk in zone_blocks)
    prefix = text[:root_end].rstrip()
    suffix = text[root_end:]
    return f"{prefix}\n{indented}\n{suffix}"
