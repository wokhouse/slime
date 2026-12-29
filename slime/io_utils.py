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
    _assert_no_symlink_components(dst)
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


def _ignore_symlinks(directory: str, entries: list[str]) -> set[str]:
    """`shutil.copytree` ignore callback that skips every symlink without dereferencing."""
    base = Path(directory)
    return {name for name in entries if (base / name).is_symlink()}


def _assert_no_symlink_components(path: str | Path, root: str | Path | None = None) -> Path:
    """Refuse symlinks (including dangling links) along `path` up to `root` or the parent chain.

    When `root` is provided, also validates lexical and resolved containment inside `root`.
    """
    raw = Path(path)
    if "\x00" in str(raw):
        raise ValueError(f"Path contains NUL byte: {raw!r}")
    # Check raw target directly first so dangling symlinks are caught before resolution.
    if raw.is_symlink():
        raise ValueError(f"Refusing symlink path: {raw}")

    abs_path = Path(os.path.abspath(str(raw)))
    if root is not None:
        raw_root = Path(root)
        if "\x00" in str(raw_root):
            raise ValueError(f"Root path contains NUL byte: {raw_root!r}")
        if raw_root.is_symlink():
            raise ValueError(f"Refusing symlink root directory: {raw_root}")
        abs_root = Path(os.path.abspath(str(raw_root)))
        if not _is_within(abs_path, abs_root):
            raise ValueError(f"Path {raw} escapes destination root {raw_root}")
        # Check raw path's un-normalized intermediate components when under raw_root
        cur = abs_root
        if cur.is_symlink():
            raise ValueError(f"Refusing symlink component: {cur}")
        for part in abs_path.relative_to(abs_root).parts:
            cur = cur / part
            if cur.is_symlink():
                raise ValueError(f"Refusing symlink component: {cur}")
        resolved_root = abs_root.resolve()
        resolved_path = abs_path.resolve()
        if not _is_within(resolved_path, resolved_root):
            raise ValueError(f"Resolved path {resolved_path} escapes root {resolved_root}")
        return abs_path

    # No root supplied: inspect every component from filesystem root to abs_path
    cur = Path(abs_path.anchor) if abs_path.anchor else Path(".")
    for part in abs_path.parts[1:] if abs_path.anchor else abs_path.parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"Refusing symlink component: {cur}")
    # Also inspect raw components prior to `..` collapse (e.g. `link/../file`)
    cur_raw = Path(raw.anchor) if raw.is_absolute() else Path.cwd()
    raw_parts = raw.parts[1:] if raw.is_absolute() else raw.parts
    for part in raw_parts:
        if part in ("", "."):
            continue
        if part == "..":
            cur_raw = cur_raw.parent
            continue
        cur_raw = cur_raw / part
        if cur_raw.is_symlink():
            raise ValueError(f"Refusing symlink component: {cur_raw}")
    return abs_path


def _validate_filename_stem(stem: str) -> str:
    """Validate that `stem` is a single nonempty filename component without separators or traversal."""
    if not isinstance(stem, str) or not stem or not stem.strip():
        raise ValueError(f"Destination stem must be a non-empty filename string, got {stem!r}")
    if "\x00" in stem or "/" in stem or "\\" in stem:
        raise ValueError(f"Destination stem must not contain path separators or NUL: {stem!r}")
    if stem in (".", ".."):
        raise ValueError(f"Destination stem must not be '.' or '..': {stem!r}")
    p = Path(stem)
    if p.name != stem or p.is_absolute() or p.anchor or ".." in p.parts:
        raise ValueError(f"Invalid destination filename stem: {stem!r}")
    return stem


def assert_safe_output_dir(
    src_path: str | Path,
    out_dir: str | Path,
    *,
    allow_same_parent_subdir: bool = True,
) -> tuple[Path, Path]:
    """Validate `out_dir` does not alias, contain, or (for dir inputs) nest inside `src_path`.

    Also refuses symlink components along `out_dir`. Returns `(resolved_src, resolved_out_dir)`.
    """
    src = Path(src_path).resolve(strict=True)
    raw_out = Path(out_dir)
    _assert_no_symlink_components(raw_out)
    out = raw_out.resolve()

    if src == out:
        raise ValueError(f"Output directory ({out}) must not be the input path ({src})")
    if _is_within(src, out):
        raise ValueError(f"Output directory ({out}) must not contain the input ({src})")
    if src.is_dir():
        if _is_within(out, src):
            raise ValueError(f"Output directory ({out}) must not reside inside input directory ({src})")
    elif not allow_same_parent_subdir and _is_within(out, src.parent):
        raise ValueError(f"Output directory ({out}) must not reside inside input directory ({src.parent})")
    return src, out


def copy_project_dir_safely(src_dir: str | Path, dst_dir: str | Path) -> Path:
    """Copy a KiCad project directory into `dst_dir` without recursion or symlink dereferencing."""
    src_res, dst_res = assert_safe_output_dir(src_dir, dst_dir)
    if not src_res.is_dir():
        raise ValueError(f"Expected a directory to copy, got {src_res}")
    dst_path = Path(dst_dir)
    _assert_no_symlink_components(dst_path)
    shutil.copytree(src_res, dst_res, symlinks=False, ignore=_ignore_symlinks)
    return dst_res


def _atomic_copy_file(src: Path, dst: Path, *, dst_root: Path | None = None) -> Path:
    """Atomically copy file `src` to `dst` after verifying `dst` has no symlink components."""
    _assert_no_symlink_components(dst, root=dst_root)
    if dst.is_dir():
        raise IsADirectoryError(f"Cannot overwrite directory with file: {dst}")
    if dst.exists():
        try:
            if os.path.samefile(src, dst):
                raise ValueError(f"Refusing to overwrite source file in place: {src}")
        except OSError:
            pass
    return atomic_write_bytes(dst, src.read_bytes())


def _copy_dir_no_symlinks_atomically(
    src_dir: Path,
    dst_dir: Path,
    *,
    dst_root: Path,
    refresh: bool = True,
) -> None:
    """Copy directory `src_dir` to `dst_dir` skipping all symlinks, replacing atomically."""
    _assert_no_symlink_components(dst_dir, root=dst_root)
    src_res = src_dir.resolve()
    dst_res = dst_dir.resolve()
    root_res = dst_root.resolve()
    if dst_res == root_res or not _is_within(dst_res, root_res):
        raise ValueError(f"Destination directory {dst_dir} must resolve strictly inside {dst_root}")
    if src_res == dst_res or _is_within(dst_res, src_res) or _is_within(src_res, dst_res):
        raise ValueError(f"Refusing overlapping directory copy between {src_dir} and {dst_dir}")
    if dst_dir.exists() and not refresh:
        return
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_parent = Path(tempfile.mkdtemp(prefix=f".{dst_dir.name}.stage-", dir=str(dst_dir.parent)))
    staged = stage_parent / dst_dir.name
    try:
        shutil.copytree(src_res, staged, symlinks=False, ignore=_ignore_symlinks)
        replace_dir_atomically(staged, dst_dir)
    finally:
        if stage_parent.exists():
            shutil.rmtree(stage_parent, ignore_errors=True)


def _is_allowed_kicad_lib_artifact(path: Path) -> bool:
    """Only allow real KiCad library directories (`*.pretty`) or symbol files (`*.kicad_sym`)."""
    if path.is_dir():
        return path.name.endswith(".pretty")
    if path.is_file():
        return path.name.endswith(".kicad_sym")
    return False


def _copy_lib_table_and_local_libs(
    src_tbl: Path,
    dst_tbl: Path,
    base_dir: Path,
    dst_root: Path,
    *,
    refresh_sidecars: bool = True,
) -> None:
    """Copy `fp-lib-table` / `sym-lib-table` and materialize project-local relative library URIs."""
    base_resolved = base_dir.resolve()
    dst_resolved = dst_root.resolve()
    if src_tbl.is_symlink() and not _is_within(src_tbl.resolve(), base_resolved):
        raise ValueError(f"Refusing symlinked library table outside source directory: {src_tbl}")
    _assert_no_symlink_components(dst_tbl, root=dst_root)

    try:
        tbl_text = src_tbl.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        _atomic_copy_file(src_tbl, dst_tbl, dst_root=dst_root)
        return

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

        cand_raw = base_dir / rel_part
        cand = cand_raw.resolve()
        if not cand.exists():
            return match.group(0)

        if _is_within(cand, base_resolved) and cand != base_resolved:
            if not _is_allowed_kicad_lib_artifact(cand):
                return match.group(0)
            rel_clean = cand.relative_to(base_resolved)
            dst_target = dst_root / rel_clean
            _assert_no_symlink_components(dst_target, root=dst_root)
            dst_target_res = dst_target.resolve()
            if dst_target_res == dst_resolved or not _is_within(dst_target_res, dst_resolved):
                raise ValueError(f"Library target {dst_target} escapes destination root {dst_root}")
            # Prevent self-recursion if dst_root sits inside a copied library directory.
            if (
                cand != dst_target_res
                and not _is_within(dst_resolved, cand)
                and not _is_within(cand, dst_resolved)
            ):
                if cand.is_dir():
                    _copy_dir_no_symlinks_atomically(
                        cand, dst_target, dst_root=dst_root, refresh=refresh_sidecars
                    )
                elif cand.is_file():
                    if refresh_sidecars or not dst_target.exists():
                        dst_target.parent.mkdir(parents=True, exist_ok=True)
                        _atomic_copy_file(cand, dst_target, dst_root=dst_root)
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
        _atomic_copy_file(src_tbl, dst_tbl, dst_root=dst_root)

    # Fallback: also copy direct top-level *.pretty / *.kicad_sym named in the table (legacy behavior).
    if not copied_any_uri:
        if src_tbl.name == "fp-lib-table":
            for pretty_dir in base_dir.glob("*.pretty"):
                if pretty_dir.is_symlink():
                    continue
                if pretty_dir.is_dir() and (pretty_dir.name in tbl_text or "${KIPRJMOD}" in tbl_text):
                    dst_pretty = dst_root / pretty_dir.name
                    p_res = pretty_dir.resolve()
                    if (
                        _is_within(p_res, base_resolved)
                        and p_res != dst_pretty.resolve()
                        and not _is_within(dst_resolved, p_res)
                        and not _is_within(p_res, dst_resolved)
                    ):
                        _copy_dir_no_symlinks_atomically(
                            pretty_dir, dst_pretty, dst_root=dst_root, refresh=refresh_sidecars
                        )
        elif src_tbl.name == "sym-lib-table":
            for sym_file in base_dir.glob("*.kicad_sym"):
                if sym_file.is_symlink():
                    continue
                if sym_file.is_file() and (sym_file.name in tbl_text or "${KIPRJMOD}" in tbl_text):
                    dst_sym = dst_root / sym_file.name
                    s_res = sym_file.resolve()
                    if _is_within(s_res, base_resolved) and s_res != dst_sym.resolve():
                        if refresh_sidecars or not dst_sym.exists():
                            _atomic_copy_file(sym_file, dst_sym, dst_root=dst_root)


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
    refresh_sidecars: bool = True,
) -> Path:
    """Safely copy a `.kicad_pcb` and its matching project sidecars into `dst_dir`.

    Never copies unrelated sibling files from `src_pcb.parent` (preventing runaway
    `shutil.copytree` on `/tmp` or shared working directories). Refreshes managed
    project/rule sidecars atomically by default so reused destinations never retain
    stale `.kicad_pro` or `.kicad_dru` rules.
    """
    src = Path(src_pcb).resolve(strict=True)
    if not src.is_file():
        raise ValueError(f"Expected a .kicad_pcb file, got {src}")
    target_stem = _validate_filename_stem(src.stem if dst_stem is None else dst_stem)

    dst_root = Path(dst_dir)
    _assert_no_symlink_components(dst_root)
    dst_resolved = dst_root.resolve()
    if src == dst_resolved or _is_within(src, dst_resolved):
        raise ValueError(f"Destination directory ({dst_resolved}) must not contain source board ({src})")
    if source_dir is not None:
        sdir_check = Path(source_dir).resolve()
        if sdir_check.is_dir() and _is_within(sdir_check, dst_resolved) and sdir_check != dst_resolved:
            raise ValueError(f"Destination directory ({dst_resolved}) must not contain source_dir ({sdir_check})")

    exts = list(_BOARD_SIDECAR_EXTS)
    if include_schematic:
        exts.extend(_SCHEMATIC_SIDECAR_EXTS)
    if include_fab:
        exts.extend(_FAB_SIDECAR_EXTS)

    # Pre-validate destination target paths against symlinks (including dangling links) before writing.
    dst_pcb = dst_root / f"{target_stem}.kicad_pcb"
    if copy_pcb:
        _assert_no_symlink_components(dst_pcb, root=dst_root)
        if dst_pcb.resolve() == src or (dst_pcb.exists() and os.path.samefile(src, dst_pcb)):
            raise ValueError(f"Refusing to overwrite input board in place: {src}")
    for ext in exts:
        _assert_no_symlink_components(dst_root / f"{target_stem}{ext}", root=dst_root)
    for tbl in _LIB_TABLE_FILES:
        _assert_no_symlink_components(dst_root / tbl, root=dst_root)
    if include_shapes:
        _assert_no_symlink_components(dst_root / "Shapes", root=dst_root)

    dst_root.mkdir(parents=True, exist_ok=True)
    if copy_pcb:
        _atomic_copy_file(src, dst_pcb, dst_root=dst_root)

    search_dirs: list[Path] = [src.parent]
    if source_dir is not None:
        sdir = Path(source_dir).resolve()
        if sdir.is_dir() and sdir not in search_dirs:
            search_dirs.append(sdir)

    candidate_stems = _candidate_source_stems(src.stem)
    for ext in exts:
        dst_sidecar = dst_root / f"{target_stem}{ext}"
        _assert_no_symlink_components(dst_sidecar, root=dst_root)
        if dst_sidecar.exists() and not refresh_sidecars:
            continue
        copied = False
        for base_dir in search_dirs:
            base_resolved = base_dir.resolve()
            for cand in candidate_stems:
                src_sidecar = base_dir / f"{cand}{ext}"
                if src_sidecar.is_symlink():
                    if not _is_within(src_sidecar.resolve(), base_resolved):
                        raise ValueError(
                            f"Refusing symlinked sidecar pointing outside source directory: {src_sidecar}"
                        )
                if src_sidecar.is_file():
                    if src_sidecar.resolve() != dst_sidecar.resolve():
                        _atomic_copy_file(src_sidecar, dst_sidecar, dst_root=dst_root)
                    copied = True
                    break
            if copied:
                break
        if not copied and refresh_sidecars and dst_sidecar.is_file():
            dst_sidecar.unlink()

    for tbl in _LIB_TABLE_FILES:
        dst_tbl = dst_root / tbl
        _assert_no_symlink_components(dst_tbl, root=dst_root)
        if dst_tbl.exists() and not refresh_sidecars:
            continue
        copied_tbl = False
        for base_dir in search_dirs:
            base_resolved = base_dir.resolve()
            src_tbl = base_dir / tbl
            if src_tbl.is_symlink() and not _is_within(src_tbl.resolve(), base_resolved):
                raise ValueError(
                    f"Refusing symlinked library table pointing outside source directory: {src_tbl}"
                )
            if src_tbl.is_file() and src_tbl.resolve() != dst_tbl.resolve():
                _copy_lib_table_and_local_libs(
                    src_tbl, dst_tbl, base_dir, dst_root, refresh_sidecars=refresh_sidecars
                )
                copied_tbl = True
                break
        if not copied_tbl and refresh_sidecars and dst_tbl.is_file():
            dst_tbl.unlink()

    if include_shapes:
        dst_shapes = dst_root / "Shapes"
        _assert_no_symlink_components(dst_shapes, root=dst_root)
        if refresh_sidecars or not dst_shapes.exists():
            for base_dir in search_dirs:
                base_resolved = base_dir.resolve()
                src_shapes = base_dir / "Shapes"
                if src_shapes.is_symlink():
                    if not _is_within(src_shapes.resolve(), base_resolved):
                        raise ValueError(
                            f"Refusing symlinked Shapes directory pointing outside source directory: {src_shapes}"
                        )
                if src_shapes.is_dir():
                    s_res = src_shapes.resolve()
                    if (
                        s_res != dst_shapes.resolve()
                        and not _is_within(dst_resolved, s_res)
                        and not _is_within(s_res, dst_resolved)
                    ):
                        _copy_dir_no_symlinks_atomically(
                            src_shapes, dst_shapes, dst_root=dst_root, refresh=refresh_sidecars
                        )
                        break

    return dst_pcb


def replace_dir_atomically(staged: Path, dest: Path) -> None:
    """Replace `dest` with `staged`, refusing symlinks and rolling back on failure."""
    staged_path = Path(staged)
    _assert_no_symlink_components(staged_path)
    if not staged_path.is_dir():
        raise ValueError(f"Staged source must be a real directory (not a symlink): {staged_path}")
    dest_path = Path(dest)
    _assert_no_symlink_components(dest_path)
    staged_res = staged_path.resolve()
    dest_res = dest_path.resolve()
    if staged_res == dest_res or _is_within(staged_res, dest_res) or _is_within(dest_res, staged_res):
        raise ValueError(f"Refusing overlapping atomic directory replacement: {staged_path} -> {dest_path}")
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
