"""Atomic file writes, safe directory replacement, and KiCad sidecar copying."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

_BOARD_SIDECAR_EXTS = (".kicad_pro", ".kicad_dru")
_SCHEMATIC_SIDECAR_EXTS = (".kicad_sch",)
_FAB_SIDECAR_EXTS = (".fab.json",)
_LIB_TABLE_FILES = ("fp-lib-table", "sym-lib-table")


def atomic_write_bytes(path: str | Path, data: bytes) -> Path:
    """Atomically write raw bytes to `path` via same-directory tempfile + `os.replace`."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dst)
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
    if stem.endswith(".placed"):
        stems.append(stem[: -len(".placed")])
    if stem.endswith(".routed"):
        stems.append(stem[: -len(".routed")])
    return stems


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
    dst_root.mkdir(parents=True, exist_ok=True)

    target_stem = dst_stem or src.stem
    dst_pcb = dst_root / f"{target_stem}.kicad_pcb"
    if copy_pcb:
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
                shutil.copy2(src_tbl, dst_tbl)
                # Copy any project-local footprint/symbol libraries referenced via ${KIPRJMOD}
                try:
                    tbl_text = src_tbl.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    tbl_text = ""
                if tbl == "fp-lib-table":
                    for pretty_dir in base_dir.glob("*.pretty"):
                        if pretty_dir.is_dir() and (pretty_dir.name in tbl_text or "${KIPRJMOD}" in tbl_text):
                            dst_pretty = dst_root / pretty_dir.name
                            if not dst_pretty.exists() and pretty_dir.resolve() != dst_pretty.resolve():
                                shutil.copytree(pretty_dir, dst_pretty)
                elif tbl == "sym-lib-table":
                    for sym_file in base_dir.glob("*.kicad_sym"):
                        if sym_file.is_file() and (sym_file.name in tbl_text or "${KIPRJMOD}" in tbl_text):
                            dst_sym = dst_root / sym_file.name
                            if not dst_sym.exists() and sym_file.resolve() != dst_sym.resolve():
                                shutil.copy2(sym_file, dst_sym)
                break

    if include_shapes:
        dst_shapes = dst_root / "Shapes"
        if not dst_shapes.exists():
            for base_dir in search_dirs:
                src_shapes = base_dir / "Shapes"
                if src_shapes.is_dir() and src_shapes.resolve() != dst_shapes.resolve():
                    shutil.copytree(src_shapes, dst_shapes)
                    break

    return dst_pcb


def replace_dir_atomically(staged: Path, dest: Path) -> None:
    """Replace `dest` with `staged`, refusing symlinks and rolling back on failure."""
    dest_path = Path(dest)
    if dest_path.is_symlink():
        raise ValueError(f"Refusing to replace symlink output directory: {dest_path}")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if not dest_path.exists():
        staged.rename(dest_path)
        return
    if not dest_path.is_dir():
        raise ValueError(f"Output path exists and is not a directory: {dest_path}")

    backup = Path(tempfile.mkdtemp(prefix=f".{dest_path.name}.bak-", dir=str(dest_path.parent)))
    backup.rmdir()
    dest_path.rename(backup)
    try:
        staged.rename(dest_path)
    except BaseException:
        if not dest_path.exists() and backup.exists():
            backup.rename(dest_path)
        raise
    shutil.rmtree(backup, ignore_errors=True)
