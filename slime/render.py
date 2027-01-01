"""Optional Blender/Cycles 3D PCB catalog renderer (local or SSH-networked GPU worker).

Prepares any unrouted or routed KiCad `.kicad_pcb` in a bwrap sandbox using a SexyRendr
geometry bundle, then dispatches GPU rendering via an external catalog launcher
(configured via `SLIME_CATALOG_LAUNCHER`, default `~/bin/pcb-catalog`). That launcher can
invoke local Blender/Cycles directly or forward the prepared scene over SSH to a GPU box.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

from slime.config import resolve_render_paths
from slime.io_utils import (
    _ignore_symlinks,
    _is_within,
    assert_safe_output_dir,
    atomic_write_json,
    copy_kicad_sidecars,
    replace_dir_atomically,
)

HOME = Path.home()
_INITIAL_PATHS = resolve_render_paths()
SEXYRENDR_BUNDLE = _INITIAL_PATHS.sexyrendr_bundle
CATALOG_LAUNCHER = _INITIAL_PATHS.catalog_launcher
CATALOG_ASSETS = _INITIAL_PATHS.catalog_assets
SEXYRENDR_TRANSPORT = _INITIAL_PATHS.render_transport
KICAD_CLI = _INITIAL_PATHS.kicad_cli

_REQUIRED_OUTPUTS = ("preview.png", "catalog.png", "catalog.blend")
_EXTRA_MODEL_DIRS = ("3dmodels", "models", "packages3d")

# Same gr_circle bounding-box fix as cad-and-pcb-rendering/scripts/prepare_sexyrendr.py;
# transparent no-op when Edge.Cuts has no gr_circle nodes.
_CIRCLE_SHIM = """from math import hypot
from pathlib import Path
import runpy
import sys

cli = Path(sys.argv.pop(1))
sys.path.insert(0, str(cli.parent))
from kicad_mcp import pcb, sexpr

_orig = pcb.board_bbox

def _include_circles(ast):
    straight = _orig(ast)
    x, y = ([straight[0], straight[2]], [straight[1], straight[3]]) if straight else ([], [])
    for node in sexpr.find(ast, 'gr_circle'):
        if sexpr.scalar(node, 'layer') != 'Edge.Cuts':
            continue
        cx, cy = map(float, sexpr.first(node, 'center')[1:3])
        rx, ry = map(float, sexpr.first(node, 'end')[1:3])
        r = hypot(rx - cx, ry - cy)
        if r <= 0:
            raise ValueError('Edge.Cuts circle has no radius')
        x.extend((cx - r, cx + r))
        y.extend((cy - r, cy + r))
    return [round(v, 3) for v in (min(x), min(y), max(x), max(y))] if x else None

pcb.board_bbox = _include_circles
runpy.run_path(str(cli), run_name='__main__')
"""


@dataclass
class RenderArtifacts:
    render_dir: Path
    preview_png: Path
    catalog_png: Path
    catalog_blend: Path
    manifest_json: Path
    quarter: bool
    samples: int
    shadows: bool
    board_size_mm: list[float]
    standins: list[str]
    runtime_s: float
    optix_line: str
    preset_sha256: dict[str, Any]

    def to_summary(self) -> dict[str, Any]:
        return {
            "render_dir": str(self.render_dir),
            "preview_png": str(self.preview_png),
            "catalog_png": str(self.catalog_png),
            "catalog_blend": str(self.catalog_blend),
            "manifest_json": str(self.manifest_json),
            "quarter": self.quarter,
            "samples": self.samples,
            "shadows": self.shadows,
            "board_size_mm": self.board_size_mm,
            "standins": self.standins,
            "runtime_s": self.runtime_s,
            "optix_line": self.optix_line,
        }


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def preset_fingerprint(home: Path | None = None) -> dict[str, Any]:
    """Hash the live pcb-catalog launcher, transport dependency, and installed assets."""
    if home is not None:
        launcher = home / "bin/pcb-catalog"
        transport = home / "bin/sexyrendr-pair"
        assets_dir = home / ".local/share/pcb-catalog"
    else:
        paths = resolve_render_paths()
        launcher = paths.catalog_launcher
        transport = paths.render_transport
        assets_dir = paths.catalog_assets
    if not launcher.is_file():
        raise FileNotFoundError(f"missing catalog launcher: {launcher}")
    if not assets_dir.is_dir():
        raise FileNotFoundError(f"missing catalog assets: {assets_dir}")
    assets = {
        str(p.relative_to(assets_dir)): _sha256(p)
        for p in sorted(assets_dir.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith(".")
    }
    return {
        "launcher": _sha256(launcher),
        "transport": _sha256(transport) if transport.is_file() else None,
        "assets": assets,
    }


def _copy_sidecars(pcb_path: Path, project_dir: Path, source_dir: Path | None) -> None:
    copy_kicad_sidecars(
        pcb_path,
        project_dir,
        source_dir=source_dir,
        copy_pcb=False,
        include_fab=True,
        include_shapes=True,
    )
    search_dirs = [pcb_path.parent]
    if source_dir is not None and Path(source_dir).resolve() != pcb_path.parent.resolve():
        search_dirs.append(Path(source_dir))
    for model_dir_name in _EXTRA_MODEL_DIRS:
        dst_dir = project_dir / model_dir_name
        if dst_dir.exists():
            continue
        for sdir in search_dirs:
            sdir_res = sdir.resolve()
            cand = sdir / model_dir_name
            if cand.is_symlink() and not _is_within(cand.resolve(), sdir_res):
                continue
            if cand.is_dir():
                cand_res = cand.resolve()
                if not _is_within(project_dir.resolve(), cand_res):
                    shutil.copytree(cand_res, dst_dir, symlinks=False, ignore=_ignore_symlinks)
                    break


# Backward-compatible alias (used by slime/test_render.py)
_replace_dir_atomically = replace_dir_atomically


def _validate_fab_options(fab_options: Mapping[str, str] | None) -> dict[str, str] | None:
    if fab_options is None:
        return None
    if not isinstance(fab_options, Mapping):
        raise ValueError("fab_options must be a mapping of string keys to string values")
    cleaned: dict[str, str] = {}
    for k, v in fab_options.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise ValueError(f"fab_options entries must be str->str, got {k!r}: {v!r}")
        cleaned[k] = v
    return cleaned


def render_kicad_catalog(
    pcb_path: str | Path,
    out_dir: str | Path,
    *,
    source_dir: str | Path | None = None,
    quarter: bool = True,
    samples: int = 112,
    shadows: bool = False,
    fab_options: dict[str, str] | None = None,
    allow_standins: bool = False,
    timeout_s: float = 300.0,
) -> RenderArtifacts:
    """Prepare a KiCad board with SexyRendr and render a 3D catalog via the configured GPU launcher."""
    if type(samples) is not int or not 1 <= samples <= 256:
        raise ValueError(f"samples must be an int in 1..256, got {samples!r}")
    if (
        isinstance(timeout_s, bool)
        or not isinstance(timeout_s, (int, float))
        or not math.isfinite(timeout_s)
        or timeout_s <= 0
    ):
        raise ValueError(f"timeout_s must be a positive finite number, got {timeout_s!r}")
    clean_fab = _validate_fab_options(fab_options)

    pcb = Path(pcb_path).resolve(strict=True)
    if not pcb.is_file() or pcb.suffix != ".kicad_pcb":
        raise ValueError(f"expected a .kicad_pcb file, got {pcb}")

    _, dest = assert_safe_output_dir(pcb, out_dir)
    if source_dir is not None:
        sdir_resolved = Path(source_dir).resolve()
        if sdir_resolved == dest or _is_within(sdir_resolved, dest):
            raise ValueError(f"Output directory ({dest}) must not contain source_dir ({sdir_resolved})")

    paths = resolve_render_paths()
    bwrap_bin = shutil.which("bwrap")
    if not bwrap_bin:
        raise FileNotFoundError("missing bwrap sandbox executable in PATH")
    if not paths.catalog_launcher.is_file():
        raise FileNotFoundError(f"missing catalog launcher: {paths.catalog_launcher}")
    if not paths.sexyrendr_bundle.is_dir():
        raise FileNotFoundError(f"missing SexyRendr bundle: {paths.sexyrendr_bundle}")
    if not paths.kicad_cli.is_file():
        raise FileNotFoundError(f"missing kicad-cli: {paths.kicad_cli}")

    dest.parent.mkdir(parents=True, exist_ok=True)
    board_sha_before = _sha256(pcb)
    preset_before = preset_fingerprint()
    t0 = time.monotonic()
    deadline = t0 + float(timeout_s)

    def _remaining_timeout(stage: str) -> float:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError(f"render timed out after {timeout_s}s before {stage}")
        return rem

    scratch_root = Path(os.environ.get("TMPDIR") or str(dest.parent))
    scratch_root.mkdir(parents=True, exist_ok=True)

    kicad_cli_resolved = paths.kicad_cli.resolve()
    kicad_cli_parent = str(kicad_cli_resolved.parent)
    extra_binds: list[str] = []
    box_path = "/usr/bin:/bin"
    if not kicad_cli_parent.startswith("/usr/") and kicad_cli_parent != "/usr":
        extra_binds.extend(["--ro-bind", kicad_cli_parent, kicad_cli_parent])
        box_path = f"{kicad_cli_parent}:{box_path}"

    with tempfile.TemporaryDirectory(prefix="slime-sexyrendr-", dir=scratch_root) as tmp_str:
        work = Path(tmp_str).resolve()
        (work / "home").mkdir(mode=0o700)
        (work / "run").mkdir(mode=0o700)
        proj = work / "project"
        proj.mkdir(mode=0o700)

        staged_pcb = proj / pcb.name
        shutil.copy2(pcb, staged_pcb)
        _copy_sidecars(pcb, proj, Path(source_dir) if source_dir is not None else None)
        if clean_fab is not None:
            atomic_write_json(
                proj / f"{pcb.stem}.fab.json",
                {"kind": "pcb", "source": pcb.name, "options": clean_fab},
                indent=2,
            )

        shim_path = work / "prep_shim.py"
        shim_path.write_text(_CIRCLE_SHIM, encoding="utf-8")

        box = [
            bwrap_bin,
            "--unshare-user",
            "--unshare-net",
            "--die-with-parent",
            "--clearenv",
            "--ro-bind", "/usr", "/usr",
            "--symlink", "usr/lib", "/lib",
            "--symlink", "usr/lib64", "/lib64",
            "--symlink", "usr/bin", "/bin",
            "--dev", "/dev",
            "--proc", "/proc",
            *extra_binds,
            "--ro-bind", str(paths.sexyrendr_bundle), str(paths.sexyrendr_bundle),
            "--bind", str(work), str(work),
            "--chdir", str(proj),
            "--setenv", "PATH", box_path,
            "--setenv", "HOME", str(work / "home"),
            "--setenv", "TMPDIR", str(work / "run"),
            "--setenv", "XDG_RUNTIME_DIR", str(work / "run"),
            "--setenv", "KICAD_CONFIG_HOME", str(work / "home/config"),
            "--",
        ]

        # Initialize KiCad private config serially before SexyRendr starts concurrent GLB exports.
        init_proc = subprocess.run(
            [*box, str(kicad_cli_resolved), "pcb", "export", "glb", "--board-only", "--force",
             "-o", str(work / "native-board.glb"), str(staged_pcb)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=_remaining_timeout("kicad-cli glb init"),
        )
        if init_proc.returncode != 0:
            raise RuntimeError(f"kicad-cli glb init failed: {init_proc.stderr.strip() or init_proc.stdout.strip()}")

        prep_proc = subprocess.run(
            [*box, str(paths.sexyrendr_bundle / "python/bin/python"), "-IB", str(shim_path),
             str(paths.sexyrendr_bundle / "sexcrandr-py/cli.py"),
             "prepare", "--pcb", str(staged_pcb), "--kicad-cli", str(kicad_cli_resolved), "--force"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=_remaining_timeout("SexyRendr prepare"),
        )
        if prep_proc.returncode != 0:
            raise RuntimeError(f"SexyRendr prepare failed: {prep_proc.stderr.strip() or prep_proc.stdout.strip()}")

        try:
            scene_info = json.loads(prep_proc.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"SexyRendr prepare emitted non-JSON output: {prep_proc.stdout[:400]!r}") from exc
        if not isinstance(scene_info, dict) or not isinstance(scene_info.get("scene_json"), str):
            raise RuntimeError(f"SexyRendr prepare emitted unexpected JSON payload: {prep_proc.stdout[:400]!r}")

        scene_json = Path(scene_info["scene_json"]).resolve()
        try:
            scene_json.relative_to(work)
        except ValueError as exc:
            raise RuntimeError(f"SexyRendr scene_json escaped scratch directory: {scene_json}") from exc
        if not scene_json.is_file():
            raise FileNotFoundError(f"SexyRendr scene.json missing: {scene_json}")

        standins_raw = scene_info.get("standins")
        if isinstance(standins_raw, dict):
            standins = [str(x) for x in standins_raw.get("generated_refs", [])]
        elif isinstance(standins_raw, list):
            standins = [str(x) for x in standins_raw]
        else:
            standins = []

        if standins and not allow_standins:
            sample = ", ".join(standins[:12])
            suffix = f" (+{len(standins) - 12} more)" if len(standins) > 12 else ""
            raise RuntimeError(
                f"Refusing to render {len(standins)} placeholder stand-in 3D model(s): {sample}{suffix}. "
                "Embed real STEP models on fitted footprints (or mark bare/DNP parts dnp), "
                "or pass allow_standins=True / --allow-standins to override."
            )

        # Stage final catalog output on dest's filesystem so final rename is atomic.
        stage_dir = Path(tempfile.mkdtemp(prefix=".render-stage-", dir=dest.parent))
        staged_out = stage_dir / "rendered"
        try:
            cmd = [
                sys.executable,
                "-IB",
                str(paths.catalog_launcher),
                str(scene_json),
                str(staged_out),
                "--samples", str(samples),
                "--quarter" if quarter else "--no-quarter",
                "--shadows" if shadows else "--no-shadows",
                *(["--allow-standins"] if allow_standins else []),
            ]
            cat_proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=_remaining_timeout("catalog renderer"),
            )
            combined_log = "\n".join(filter(None, (cat_proc.stdout, cat_proc.stderr)))
            if cat_proc.returncode != 0:
                raise RuntimeError(f"catalog renderer failed (exit {cat_proc.returncode}): {combined_log.strip()}")

            optix_lines = [
                line.strip() for line in combined_log.splitlines()
                if "GPU ONLY:" in line and any(tag in line for tag in ("OPTIX", "CUDA", "HIP", "METAL"))
            ]
            if not optix_lines:
                raise RuntimeError(f"catalog renderer did not report a GPU rendering receipt: {combined_log.strip()}")

            if _sha256(pcb) != board_sha_before:
                raise RuntimeError("input .kicad_pcb changed during render")
            if preset_fingerprint() != preset_before:
                raise RuntimeError("installed pcb-catalog preset changed during render")

            missing = [fname for fname in _REQUIRED_OUTPUTS if not (staged_out / fname).is_file()]
            if missing:
                raise RuntimeError(f"catalog renderer did not produce required outputs: {missing}")

            board_size = [float(v) for v in scene_info.get("board_size_mm", [])]
            runtime_s = round(time.monotonic() - t0, 3)

            output_hashes = {}
            for fname in (*_REQUIRED_OUTPUTS, "quarter-credit.txt"):
                fpath = staged_out / fname
                if fpath.is_file():
                    output_hashes[fname] = _sha256(fpath)

            work_s = str(work)
            stage_s = str(stage_dir)
            redacted_log = [
                line.replace(work_s, "<work>").replace(stage_s, "<stage>")
                for line in combined_log.splitlines()
            ]

            manifest = {
                "board_path": str(pcb),
                "board_sha256": board_sha_before,
                "board_size_mm": board_size,
                "layer_count": scene_info.get("layer_count"),
                "component_count": scene_info.get("component_count"),
                "standins": standins,
                "quarter": quarter,
                "samples": samples,
                "shadows": shadows,
                "runtime_s": runtime_s,
                "optix_line": optix_lines[0],
                "preset": preset_before,
                "outputs_sha256": output_hashes,
                "log": redacted_log,
            }
            atomic_write_json(staged_out / "render_manifest.json", manifest, indent=2, sort_keys=True)
            replace_dir_atomically(staged_out, dest)
        finally:
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)

    return RenderArtifacts(
        render_dir=dest,
        preview_png=dest / "preview.png",
        catalog_png=dest / "catalog.png",
        catalog_blend=dest / "catalog.blend",
        manifest_json=dest / "render_manifest.json",
        quarter=quarter,
        samples=samples,
        shadows=shadows,
        board_size_mm=board_size,
        standins=standins,
        runtime_s=runtime_s,
        optix_line=optix_lines[0],
        preset_sha256=preset_before,
    )
