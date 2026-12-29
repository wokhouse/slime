"""Optional Blender/Cycles 3D PCB catalog renderer (local or SSH-networked GPU worker).

Prepares any unrouted or routed KiCad `.kicad_pcb` in a bwrap sandbox using a SexyRendr
geometry bundle, then dispatches GPU rendering via an external catalog launcher
(configured via `SLIME_CATALOG_LAUNCHER`, default `~/bin/pcb-catalog`). That launcher can
invoke local Blender/Cycles directly or forward the prepared scene over SSH to a GPU box.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any

HOME = Path.home()
SEXYRENDR_BUNDLE = Path(os.environ.get("SLIME_SEXYRENDR_BUNDLE", str(HOME / ".local/opt/sexyrendr/d3b939c7a0df6132d9e352b83efc8b8d751e4260")))
CATALOG_LAUNCHER = Path(os.environ.get("SLIME_CATALOG_LAUNCHER", str(HOME / "bin/pcb-catalog")))
CATALOG_ASSETS = Path(os.environ.get("SLIME_CATALOG_ASSETS", str(HOME / ".local/share/pcb-catalog")))
SEXYRENDR_TRANSPORT = Path(os.environ.get("SLIME_RENDER_TRANSPORT", str(HOME / "bin/sexyrendr-pair")))
KICAD_CLI = Path(os.environ.get("KICAD_CLI", shutil.which("kicad-cli") or "/usr/bin/kicad-cli"))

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


def preset_fingerprint(home: Path = HOME) -> dict[str, Any]:
    """Hash the live pcb-catalog launcher, transport dependency, and installed assets."""
    launcher = home / "bin/pcb-catalog"
    transport = home / "bin/sexyrendr-pair"
    assets_dir = home / ".local/share/pcb-catalog"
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
    stem = pcb_path.stem
    search_dirs = [pcb_path.parent]
    if source_dir is not None and Path(source_dir).resolve() != pcb_path.parent.resolve():
        search_dirs.append(Path(source_dir))

    for suffix in (".kicad_pro", ".kicad_dru", ".fab.json"):
        dst = project_dir / f"{stem}{suffix}"
        if dst.exists():
            continue
        for sdir in search_dirs:
            direct = sdir / f"{stem}{suffix}"
            if direct.is_file():
                shutil.copy2(direct, dst)
                break
            # If pcb_path was named "<orig>.placed.kicad_pcb", check "<orig><suffix>" too
            if stem.endswith(".placed"):
                orig = sdir / f"{stem[:-7]}{suffix}"
                if orig.is_file():
                    shutil.copy2(orig, dst)
                    break

    for model_dir_name in ("Shapes", "3dmodels", "models", "packages3d"):
        dst_dir = project_dir / model_dir_name
        if dst_dir.exists():
            continue
        for sdir in search_dirs:
            cand = sdir / model_dir_name
            if cand.is_dir():
                shutil.copytree(cand, dst_dir, symlinks=False)
                break


def _replace_dir_atomically(staged: Path, dest: Path) -> None:
    """Atomically install staged render dir at dest without losing an existing good render on failure."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    backup: Path | None = None
    if dest.exists() or dest.is_symlink():
        backup = dest.parent / f".{dest.name}.old-{os.getpid()}-{int(time.time() * 1000)}"
        dest.rename(backup)
    try:
        staged.rename(dest)
    except Exception:
        if backup is not None and backup.exists() and not dest.exists():
            backup.rename(dest)
        raise
    else:
        if backup is not None and backup.exists():
            shutil.rmtree(backup, ignore_errors=True)


def render_kicad_catalog(
    pcb_path: str | Path,
    out_dir: str | Path,
    *,
    source_dir: str | Path | None = None,
    quarter: bool = True,
    samples: int = 112,
    shadows: bool = False,
    fab_options: dict[str, str] | None = None,
    timeout_s: float = 300.0,
) -> RenderArtifacts:
    """Prepare a KiCad board with SexyRendr and render a 3D catalog via the configured GPU launcher."""
    if not 1 <= samples <= 256:
        raise ValueError(f"samples must be 1..256, got {samples}")
    pcb = Path(pcb_path).resolve(strict=True)
    if pcb.suffix != ".kicad_pcb":
        raise ValueError(f"expected a .kicad_pcb file, got {pcb}")
    if not SEXYRENDR_BUNDLE.is_dir():
        raise FileNotFoundError(f"missing SexyRendr bundle: {SEXYRENDR_BUNDLE}")
    if not KICAD_CLI.is_file():
        raise FileNotFoundError(f"missing kicad-cli: {KICAD_CLI}")

    dest = Path(out_dir).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    board_sha_before = _sha256(pcb)
    preset_before = preset_fingerprint()
    t0 = time.monotonic()

    scratch_root = Path(os.environ.get("TMPDIR") or str(dest.parent))
    scratch_root.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="rf-sexyrendr-", dir=scratch_root) as tmp_str:
        work = Path(tmp_str)
        (work / "home").mkdir(mode=0o700)
        (work / "run").mkdir(mode=0o700)
        proj = work / "project"
        proj.mkdir(mode=0o700)

        staged_pcb = proj / pcb.name
        shutil.copy2(pcb, staged_pcb)
        _copy_sidecars(pcb, proj, Path(source_dir) if source_dir is not None else None)
        if fab_options is not None:
            (proj / f"{pcb.stem}.fab.json").write_text(
                json.dumps({"kind": "pcb", "source": pcb.name, "options": dict(fab_options)}, indent=2) + "\n",
                encoding="utf-8",
            )

        shim_path = work / "prep_shim.py"
        shim_path.write_text(_CIRCLE_SHIM, encoding="utf-8")

        box = [
            "bwrap",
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
            "--ro-bind", str(SEXYRENDR_BUNDLE), str(SEXYRENDR_BUNDLE),
            "--bind", str(work), str(work),
            "--chdir", str(proj),
            "--setenv", "PATH", "/usr/bin:/bin",
            "--setenv", "HOME", str(work / "home"),
            "--setenv", "TMPDIR", str(work / "run"),
            "--setenv", "XDG_RUNTIME_DIR", str(work / "run"),
            "--setenv", "KICAD_CONFIG_HOME", str(work / "home/config"),
            "--",
        ]

        # Initialize KiCad private config serially before SexyRendr starts concurrent GLB exports.
        init_proc = subprocess.run(
            [*box, str(KICAD_CLI), "pcb", "export", "glb", "--board-only", "--force",
             "-o", str(work / "native-board.glb"), str(staged_pcb)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
        )
        if init_proc.returncode != 0:
            raise RuntimeError(f"kicad-cli glb init failed: {init_proc.stderr.strip() or init_proc.stdout.strip()}")

        prep_proc = subprocess.run(
            [*box, str(SEXYRENDR_BUNDLE / "python/bin/python"), "-IB", str(shim_path),
             str(SEXYRENDR_BUNDLE / "sexcrandr-py/cli.py"),
             "prepare", "--pcb", str(staged_pcb), "--kicad-cli", str(KICAD_CLI), "--force"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
        )
        if prep_proc.returncode != 0:
            raise RuntimeError(f"SexyRendr prepare failed: {prep_proc.stderr.strip() or prep_proc.stdout.strip()}")

        try:
            scene_info = json.loads(prep_proc.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"SexyRendr prepare emitted non-JSON output: {prep_proc.stdout[:400]!r}") from exc

        scene_json = Path(scene_info["scene_json"])
        if not scene_json.is_file():
            raise FileNotFoundError(f"SexyRendr scene.json missing: {scene_json}")

        # Stage final catalog output on dest's filesystem so final rename is atomic.
        stage_dir = Path(tempfile.mkdtemp(prefix=".render-stage-", dir=dest.parent))
        staged_out = stage_dir / "rendered"
        try:
            cmd = [
                "/usr/bin/python3",
                "-IB",
                str(CATALOG_LAUNCHER),
                str(scene_json),
                str(staged_out),
                "--samples", str(samples),
                "--quarter" if quarter else "--no-quarter",
                "--shadows" if shadows else "--no-shadows",
            ]
            cat_proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout_s,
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

            standins_raw = scene_info.get("standins")
            if isinstance(standins_raw, dict):
                standins = list(standins_raw.get("generated_refs", []))
            elif isinstance(standins_raw, list):
                standins = [str(x) for x in standins_raw]
            else:
                standins = []

            board_size = [float(v) for v in scene_info.get("board_size_mm", [])]
            runtime_s = round(time.monotonic() - t0, 3)

            output_hashes = {}
            for fname in ("preview.png", "catalog.png", "catalog.blend", "quarter-credit.txt"):
                fpath = staged_out / fname
                if fpath.is_file():
                    output_hashes[fname] = _sha256(fpath)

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
                "log": [line for line in combined_log.splitlines() if str(work) not in line and str(stage_dir) not in line],
            }
            (staged_out / "render_manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            _replace_dir_atomically(staged_out, dest)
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
