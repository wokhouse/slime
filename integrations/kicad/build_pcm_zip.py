"""Build and validate a KiCad PCM v2 compliant ZIP package for the slime pure-IPC plugin."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Dict, List, Optional, Sequence
import zipfile

PCM_SCHEMA_V2 = "https://go.kicad.org/pcm/schemas/v2"
API_SCHEMA_V1 = "https://go.kicad.org/api/schemas/v1"
FORBIDDEN_ARCHIVE_VERSION_FIELDS = frozenset(
    {"download_url", "download_sha256", "download_size", "install_size"}
)
PLUGIN_ID_RE = re.compile(r"^[a-zA-Z][-_a-zA-Z0-9.]{0,98}[a-zA-Z0-9]$")
VERSION_RE = re.compile(r"^\d{1,4}(\.\d{1,4}(\.\d{1,6})?)?$")
_HEAVY_PLUGIN_DEPS = frozenset({"pcbnew", "numpy", "scipy", "shapely"})


def validate_metadata_v2(meta: Dict[str, Any]) -> List[str]:
    """Validate PCM v2 `metadata.json` invariants for a ZIP archive root manifest."""
    errors: List[str] = []
    if meta.get("$schema") != PCM_SCHEMA_V2:
        errors.append(f"metadata.json $schema must be {PCM_SCHEMA_V2!r}")
    for key in ("name", "description", "description_full", "identifier", "type", "author", "license", "resources", "versions"):
        if key not in meta:
            errors.append(f"metadata.json missing required key: {key!r}")
    if meta.get("type") not in ("plugin", "library", "colortheme"):
        errors.append(f"metadata.json invalid type: {meta.get('type')!r}")
    author = meta.get("author")
    if not isinstance(author, dict) or not str(author.get("name", "")).strip():
        errors.append("metadata.json author must be an object with non-empty 'name'")
    resources = meta.get("resources")
    if not isinstance(resources, dict) or not resources:
        errors.append("metadata.json resources must be a non-empty object")
    ident = str(meta.get("identifier", ""))
    if not PLUGIN_ID_RE.match(ident):
        errors.append(f"metadata.json invalid identifier: {ident!r}")
    versions = meta.get("versions")
    if not isinstance(versions, list) or len(versions) != 1:
        errors.append("metadata.json inside PCM ZIP must contain exactly ONE entry in versions[]")
    else:
        v0 = versions[0]
        if not isinstance(v0, dict):
            errors.append("metadata.json versions[0] must be an object")
        else:
            for fk in sorted(FORBIDDEN_ARCHIVE_VERSION_FIELDS & set(v0.keys())):
                errors.append(f"metadata.json versions[0] must NOT include archive-external field {fk!r}")
            ver = str(v0.get("version", ""))
            if not VERSION_RE.match(ver):
                errors.append(f"metadata.json invalid version format: {ver!r}")
            if v0.get("status") not in ("stable", "testing", "development", "deprecated"):
                errors.append(f"metadata.json invalid status: {v0.get('status')!r}")
            if not v0.get("kicad_version"):
                errors.append("metadata.json versions[0] missing kicad_version")
            if v0.get("runtime") != "ipc":
                errors.append(f"metadata.json versions[0].runtime must be 'ipc', got {v0.get('runtime')!r}")
    return errors


def validate_plugin_v1(plugin: Dict[str, Any], plugins_dir: Path, expected_id: Optional[str] = None) -> List[str]:
    """Validate KiCad API v1 `plugins/plugin.json` invariants."""
    errors: List[str] = []
    if plugin.get("$schema") != API_SCHEMA_V1:
        errors.append(f"plugin.json $schema must be {API_SCHEMA_V1!r}")
    for key in ("identifier", "name", "description", "runtime", "actions"):
        if key not in plugin:
            errors.append(f"plugin.json missing required key: {key!r}")
    ident = str(plugin.get("identifier", ""))
    if not PLUGIN_ID_RE.match(ident):
        errors.append(f"plugin.json invalid identifier: {ident!r}")
    if expected_id and ident != expected_id:
        errors.append(f"plugin.json identifier {ident!r} does not match metadata.json {expected_id!r}")
    rt = plugin.get("runtime")
    if not isinstance(rt, dict) or rt.get("type") not in ("python", "exec"):
        errors.append("plugin.json runtime.type must be 'python' or 'exec'")
    elif rt.get("type") == "python":
        req_path = plugins_dir / "requirements.txt"
        if req_path.is_file():
            for line in req_path.read_text(encoding="utf-8", errors="replace").splitlines():
                pkg = re.split(r"[<>=!~;\s\[]", line.strip(), maxsplit=1)[0].lower()
                if pkg in _HEAVY_PLUGIN_DEPS:
                    errors.append(
                        f"plugins/requirements.txt must keep KiCad plugin venv thin (found heavy dep {pkg!r})"
                    )
    actions = plugin.get("actions")
    if not isinstance(actions, list) or not actions:
        errors.append("plugin.json actions must be a non-empty list")
    else:
        valid_scopes = {"pcb", "schematic", "footprint", "symbol", "project_manager", "footprint_wizard"}
        seen_action_ids: set[str] = set()
        for idx, act in enumerate(actions):
            if not isinstance(act, dict):
                errors.append(f"plugin.json actions[{idx}] must be an object")
                continue
            for ak in ("identifier", "name", "description", "entrypoint"):
                if not act.get(ak):
                    errors.append(f"plugin.json actions[{idx}] missing required key {ak!r}")
            aid = str(act.get("identifier", ""))
            if aid in seen_action_ids:
                errors.append(f"plugin.json duplicate action identifier: {aid!r}")
            elif aid:
                seen_action_ids.add(aid)
            ep = act.get("entrypoint")
            if ep and not (plugins_dir / str(ep)).is_file():
                errors.append(f"plugin.json actions[{idx}] entrypoint not found: {ep!r}")
            for icon_key in ("icons-light", "icons-dark"):
                icons = act.get(icon_key)
                if icons is not None:
                    if not isinstance(icons, list) or not all(isinstance(x, str) for x in icons):
                        errors.append(f"plugin.json actions[{idx}].{icon_key} must be a list of file paths")
                    else:
                        for icon_rel in icons:
                            if not (plugins_dir / icon_rel).is_file():
                                errors.append(f"plugin.json actions[{idx}].{icon_key} asset not found: {icon_rel!r}")
            raw_args = act.get("args")
            if raw_args is not None and (not isinstance(raw_args, list) or not all(isinstance(a, str) for a in raw_args)):
                errors.append(f"plugin.json actions[{idx}].args must be a list of strings")
            for sc in act.get("scopes") or ():
                if sc not in valid_scopes:
                    errors.append(f"plugin.json actions[{idx}] invalid scope: {sc!r}")
    return errors


def build_pcm_zip(pkg_root: Path, out_zip: Optional[Path] = None) -> Path:
    """Validate manifests & assets and atomically write a PCM v2 compliant ZIP archive."""
    meta_path = pkg_root / "metadata.json"
    plugins_dir = pkg_root / "plugins"
    plugin_path = plugins_dir / "plugin.json"

    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing {meta_path}")
    if not plugin_path.is_file():
        raise FileNotFoundError(f"Missing {plugin_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    plugin = json.loads(plugin_path.read_text(encoding="utf-8"))

    errors = validate_metadata_v2(meta) + validate_plugin_v1(plugin, plugins_dir, expected_id=meta.get("identifier"))
    resources_dir = pkg_root / "resources"
    icon_candidates = (
        sorted(p for p in resources_dir.rglob("*") if p.is_file() and p.suffix.lower() in (".png", ".svg"))
        if resources_dir.is_dir()
        else []
    )
    if not icon_candidates:
        errors.append("PCM package missing required icon asset under resources/ (*.png or *.svg)")
    if errors:
        raise ValueError("PCM package validation failed:\n- " + "\n- ".join(errors))

    ver = str(meta["versions"][0]["version"])
    dest = (out_zip or (pkg_root / "dist" / f"slime-kicad-ipc-{ver}.zip")).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(meta_path, arcname="metadata.json")
            for fp in sorted(resources_dir.rglob("*")):
                if fp.is_file() and "__pycache__" not in fp.parts:
                    zf.write(fp, arcname=str(Path("resources") / fp.relative_to(resources_dir)))
            for fp in sorted(plugins_dir.rglob("*")):
                if fp.is_file() and "__pycache__" not in fp.parts and fp.suffix != ".pyc":
                    arc = Path("plugins") / fp.relative_to(plugins_dir)
                    zf.write(fp, arcname=str(arc))

        # Re-open and validate archive layout has NO extra <identifier>/ wrapper under plugins/ and has valid icon.
        with zipfile.ZipFile(tmp_path, "r") as zf:
            names = set(zf.namelist())
            if "metadata.json" not in names:
                raise RuntimeError("Archive missing root metadata.json")
            if "plugins/plugin.json" not in names:
                raise RuntimeError("Archive missing plugins/plugin.json (check wrapper nesting)")
            bad_prefix = f"plugins/{meta['identifier']}/"
            if any(n.startswith(bad_prefix) for n in names):
                raise RuntimeError(f"Forbidden wrapper prefix {bad_prefix!r} found")
            icon_names = sorted(
                n for n in names if n.startswith("resources/") and n.lower().endswith((".png", ".svg"))
            )
            if not icon_names:
                raise RuntimeError("Archive missing required resources/*.png or resources/*.svg icon")
            raw_icon = zf.read(icon_names[0])
            if icon_names[0].lower().endswith(".png") and not raw_icon.startswith(b"\x89PNG\r\n\x1a\n"):
                raise RuntimeError(f"Invalid PNG header in {icon_names[0]}")
            if icon_names[0].lower().endswith(".svg") and b"<svg" not in raw_icon:
                raise RuntimeError(f"Invalid SVG payload in {icon_names[0]}")

        os.replace(tmp_path, dest)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return dest


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build and validate the KiCad PCM v2 ZIP package for slime.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent, help="integrations/kicad directory")
    parser.add_argument("--out", type=Path, default=None, help="Output ZIP path")
    args = parser.parse_args(argv)
    out = build_pcm_zip(args.root.resolve(), args.out.resolve() if args.out else None)
    print(f"Built PCM v2 archive: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
