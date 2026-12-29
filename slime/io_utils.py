"""Atomic file writes, safe directory replacement, and KiCad sidecar copying."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any

_BOARD_SIDECAR_EXTS = (".kicad_pro", ".kicad_dru")
_SCHEMATIC_SIDECAR_EXTS = (".kicad_sch",)
_FAB_SIDECAR_EXTS = (".fab.json",)
_LIB_TABLE_FILES = ("fp-lib-table", "sym-lib-table")
_LIB_URI_RE = re.compile(r'\(\s*uri\s+(?:"((?:\\.|[^"\\])*)"|([^\s()]+))\s*\)')


def _fsync_dir_best_effort(directory: Path) -> None:
    if not hasattr(os, "O_RDONLY"):
        return
    try:
        dfd = os.open(str(directory), os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError:
        pass


def atomic_write_bytes(path: str | Path, data: bytes) -> Path:
    """Atomically write raw bytes to `path` via same-directory tempfile + `os.replace`."""
    dst = Path(path)
    if dst.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink target atomically: {dst}")
    if dst.is_dir():
        raise IsADirectoryError(f"Cannot write file over directory: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    preserve_mode: int | None = None
    try:
        if dst.exists():
            preserve_mode = dst.stat().st_mode & 0o777
    except OSError:
        preserve_mode = None
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if preserve_mode is not None:
            os.chmod(tmp, preserve_mode)
        os.replace(tmp, dst)
        _fsync_dir_best_effort(dst.parent)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return dst


def atomic_write_text(path: str | Path, text: str, encoding: str = "utf-8") -> Path:
    """Atomically write UTF-8 text to `path`."""
    return atomic_write_bytes(path, text.encode(encoding))


def atomic_write_json(
    path: str | Path,
    obj: Any,
    *,
    indent: int = 2,
    sort_keys: bool = False,
) -> Path:
    """Atomically write strict JSON (`allow_nan=False`) with trailing newline."""
    payload = json.dumps(obj, indent=indent, sort_keys=sort_keys, allow_nan=False) + "\n"
    return atomic_write_text(path, payload)


def _candidate_source_stems(stem: str) -> list[str]:
    stems = [stem]
    cur = stem
    while True:
        changed = False
        for suf in (".placed", ".routed"):
            if cur.endswith(suf):
                cur = cur[: -len(suf)]
                if cur and cur not in stems:
                    stems.append(cur)
                changed = True
                break
        if not changed:
            break
    return stems


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _copy_lib_table_and_local_libs(src_tbl: Path, dst_tbl: Path, base_dir: Path, dst_root: Path) -> None:
    """Copy `fp-lib-table` / `sym-lib-table` and materialize project-local relative library URIs."""
    try:
        tbl_text = src_tbl.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        shutil.copy2(src_tbl, dst_tbl)
        return

    base_resolved = base_dir.resolve()
    dst_resolved = dst_root.resolve()
    rewritten = tbl_text
    copied_any_uri = False

    def _replace_uri(match: re.Match[str]) -> str:
        nonlocal copied_any_uri
        quoted = match.group(1) is not None
        raw_uri = match.group(1) if quoted else (match.group(2) or "")
        unescaped = raw_uri.replace('\\"', '"').replace("\\\\", "\\") if quoted else raw_uri
        if not unescaped:
            return match.group(0)

        rel_part: str | None = None
        has_kiprjmod = False
        if unescaped.startswith("${KIPRJMOD}/") or unescaped.startswith("${KIPRJMOD}\\"):
            rel_part = unescaped[len("${KIPRJMOD}/") :]
            has_kiprjmod = True
        elif "${" not in unescaped and not Path(unescaped).is_absolute() and "://" not in unescaped:
            rel_part = unescaped

        if rel_part is None:
            return match.group(0)

        cand = (base_dir / rel_part).resolve()
        if not cand.exists():
            return match.group(0)

        if _is_within(cand, base_resolved):
            rel_clean = cand.relative_to(base_resolved)
            dst_target = (dst_root / rel_clean).resolve()
            # Prevent self-recursion if dst_root sits inside a copied library directory.
            if cand != dst_target and not _is_within(dst_resolved, cand):
                if cand.is_dir():
                    if not dst_target.exists():
                        dst_target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copytree(cand, dst_target, symlinks=False)
                elif cand.is_file():
                    if not dst_target.exists():
                        dst_target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(cand, dst_target)
                copied_any_uri = True
            return match.group(0)

        # Relative URI points outside base_dir (e.g. `${KIPRJMOD}/../shared/Foo.pretty`):
        # pin to resolved absolute path in the copied table so kicad-cli still resolves it.
        if has_kiprjmod or rel_part.startswith(".."):
            abs_escaped = str(cand).replace("\\", "\\\\").replace('"', '\\"')
            return f'(uri "{abs_escaped}")'
        return match.group(0)

    rewritten = _LIB_URI_RE.sub(_replace_uri, tbl_text)
    if rewritten != tbl_text:
        atomic_write_text(dst_tbl, rewritten)
    else:
        shutil.copy2(src_tbl, dst_tbl)

    # Fallback: also copy direct top-level *.pretty / *.kicad_sym named in the table (legacy behavior).
    if not copied_any_uri:
        if src_tbl.name == "fp-lib-table":
            for pretty_dir in base_dir.glob("*.pretty"):
                if pretty_dir.is_dir() and (pretty_dir.name in tbl_text or "${KIPRJMOD}" in tbl_text):
                    dst_pretty = dst_root / pretty_dir.name
                    p_res = pretty_dir.resolve()
                    if not dst_pretty.exists() and p_res != dst_pretty.resolve() and not _is_within(dst_resolved, p_res):
                        shutil.copytree(pretty_dir, dst_pretty, symlinks=False)
        elif src_tbl.name == "sym-lib-table":
            for sym_file in base_dir.glob("*.kicad_sym"):
                if sym_file.is_file() and (sym_file.name in tbl_text or "${KIPRJMOD}" in tbl_text):
                    dst_sym = dst_root / sym_file.name
                    if not dst_sym.exists() and sym_file.resolve() != dst_sym.resolve():
                        shutil.copy2(sym_file, dst_sym)


def copy_kicad_sidecars(
    src_pcb: str | Path,
    dst_dir: str | Path,
    *,
    dst_stem: str | None = None,
    source_dir: str | Path | None = None,
    copy_pcb: bool = True,
    include_schematic: bool = False,
    include_fab: bool = False,
    include_shapes: bool = False,
) -> Path:
    """Safely copy a `.kicad_pcb` and its matching project sidecars into `dst_dir`.

    Never copies unrelated sibling files from `src_pcb.parent` (preventing runaway
    `shutil.copytree` on `/tmp` or shared working directories).
    """
    src = Path(src_pcb).resolve(strict=True)
    if not src.is_file():
        raise ValueError(f"Expected a .kicad_pcb file, got {src}")
    dst_root = Path(dst_dir)
    if dst_root.is_symlink():
        raise ValueError(f"Refusing to write sidecars into symlink directory: {dst_root}")
    dst_root.mkdir(parents=True, exist_ok=True)

    target_stem = dst_stem or src.stem
    dst_pcb = dst_root / f"{target_stem}.kicad_pcb"
    if copy_pcb:
        if dst_pcb.is_symlink():
            raise ValueError(f"Refusing to overwrite symlink board file: {dst_pcb}")
        if dst_pcb.resolve() == src:
            raise ValueError(f"Refusing to overwrite input board in place: {src}")
        shutil.copy2(src, dst_pcb)

    search_dirs: list[Path] = [src.parent]
    if source_dir is not None:
        sdir = Path(source_dir).resolve()
        if sdir.is_dir() and sdir not in search_dirs:
            search_dirs.append(sdir)

    exts = list(_BOARD_SIDECAR_EXTS)
    if include_schematic:
        exts.extend(_SCHEMATIC_SIDECAR_EXTS)
    if include_fab:
        exts.extend(_FAB_SIDECAR_EXTS)

    candidate_stems = _candidate_source_stems(src.stem)
    for ext in exts:
        dst_sidecar = dst_root / f"{target_stem}{ext}"
        if dst_sidecar.exists():
            continue
        copied = False
        for base_dir in search_dirs:
            for cand in candidate_stems:
                src_sidecar = base_dir / f"{cand}{ext}"
                if src_sidecar.is_file():
                    if src_sidecar.resolve() != dst_sidecar.resolve():
                        shutil.copy2(src_sidecar, dst_sidecar)
                    copied = True
                    break
            if copied:
                break

    for tbl in _LIB_TABLE_FILES:
        dst_tbl = dst_root / tbl
        if dst_tbl.exists():
            continue
        for base_dir in search_dirs:
            src_tbl = base_dir / tbl
            if src_tbl.is_file() and src_tbl.resolve() != dst_tbl.resolve():
                _copy_lib_table_and_local_libs(src_tbl, dst_tbl, base_dir, dst_root)
                break

    if include_shapes:
        dst_shapes = dst_root / "Shapes"
        dst_resolved = dst_root.resolve()
        if not dst_shapes.exists():
            for base_dir in search_dirs:
                src_shapes = base_dir / "Shapes"
                if src_shapes.is_dir():
                    s_res = src_shapes.resolve()
                    if s_res != dst_shapes.resolve() and not _is_within(dst_resolved, s_res):
                        shutil.copytree(src_shapes, dst_shapes, symlinks=False)
                        break

    return dst_pcb


def replace_dir_atomically(staged: Path, dest: Path) -> None:
    """Replace `dest` with `staged`, refusing symlinks and rolling back on failure."""
    staged_path = Path(staged)
    if staged_path.is_symlink() or not staged_path.is_dir():
        raise ValueError(f"Staged source must be a real directory (not a symlink): {staged_path}")
    dest_path = Path(dest)
    if dest_path.is_symlink():
        raise ValueError(f"Refusing to replace symlink output directory: {dest_path}")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if not dest_path.exists():
        staged_path.rename(dest_path)
        return
    if not dest_path.is_dir():
        raise ValueError(f"Output path exists and is not a directory: {dest_path}")

    backup = Path(tempfile.mkdtemp(prefix=f".{dest_path.name}.bak-", dir=str(dest_path.parent)))
    backup.rmdir()
    dest_path.rename(backup)
    try:
        staged_path.rename(dest_path)
    except BaseException:
        if not dest_path.exists() and backup.exists():
            backup.rename(dest_path)
        raise
    shutil.rmtree(backup, ignore_errors=True)
