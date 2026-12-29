"""Build and validate a KiCad PCM v2 compliant ZIP package for the slime pure-IPC plugin."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence
import zipfile

PCM_SCHEMA_V2 = "https://go.kicad.org/pcm/schemas/v2"
API_SCHEMA_V1 = "https://go.kicad.org/api/schemas/v1"
FORBIDDEN_ARCHIVE_VERSION_FIELDS = frozenset(
    {"download_url", "download_sha256", "download_size", "install_size"}
)
PLUGIN_ID_RE = re.compile(r"^[a-zA-Z][-_a-zA-Z0-9.]{0,98}[a-zA-Z0-9]$")
VERSION_RE = re.compile(r"^\d{1,4}(\.\d{1,4}(\.\d{1,6})?)?$")


def validate_metadata_v2(meta: Dict[str, Any]) -> List[str]:
    """Validate PCM v2 `metadata.json` invariants for a ZIP archive root manifest."""
    errors: List[str] = []
    if meta.get("$schema") != PCM_SCHEMA_V2:
        errors.append(f"metadata.json $schema must be {PCM_SCHEMA_V2!r}")
    for key in ("name", "description", "description_full", "identifier", "type", "author", "license", "resources", "versions"):
        if key not in meta:
            errors.append(f"metadata.json missing required key: {key!r}")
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
    actions = plugin.get("actions")
    if not isinstance(actions, list) or not actions:
        errors.append("plugin.json actions must be a non-empty list")
    else:
        valid_scopes = {"pcb", "schematic", "footprint", "symbol", "project_manager", "footprint_wizard"}
        for idx, act in enumerate(actions):
            if not isinstance(act, dict):
                errors.append(f"plugin.json actions[{idx}] must be an object")
                continue
            for ak in ("identifier", "name", "description", "entrypoint"):
                if not act.get(ak):
                    errors.append(f"plugin.json actions[{idx}] missing required key {ak!r}")
            ep = act.get("entrypoint")
            if ep and not (plugins_dir / str(ep)).is_file():
                errors.append(f"plugin.json actions[{idx}] entrypoint not found: {ep!r}")
            for sc in act.get("scopes") or ():
                if sc not in valid_scopes:
                    errors.append(f"plugin.json actions[{idx}] invalid scope: {sc!r}")
    return errors


def build_pcm_zip(pkg_root: Path, out_zip: Optional[Path] = None) -> Path:
    """Validate manifests and write a PCM v2 compliant ZIP archive (no extra `<identifier>/` wrapper)."""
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
    if errors:
        raise ValueError("PCM package validation failed:\n- " + "\n- ".join(errors))

    ver = str(meta["versions"][0]["version"])
    dest = out_zip or (pkg_root / "dist" / f"slime-kicad-ipc-{ver}.zip")
    dest.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(meta_path, arcname="metadata.json")
        resources_dir = pkg_root / "resources"
        if resources_dir.is_dir():
            for fp in sorted(resources_dir.rglob("*")):
                if fp.is_file() and "__pycache__" not in fp.parts:
                    zf.write(fp, arcname=str(Path("resources") / fp.relative_to(resources_dir)))
        for fp in sorted(plugins_dir.rglob("*")):
            if fp.is_file() and "__pycache__" not in fp.parts and fp.suffix != ".pyc":
                arc = Path("plugins") / fp.relative_to(plugins_dir)
                zf.write(fp, arcname=str(arc))

    # Re-open and validate archive layout has NO extra <identifier>/ wrapper under plugins/
    with zipfile.ZipFile(dest, "r") as zf:
        names = set(zf.namelist())
        if "metadata.json" not in names:
            raise RuntimeError("Archive missing root metadata.json")
        if "plugins/plugin.json" not in names:
            raise RuntimeError("Archive missing plugins/plugin.json (check wrapper nesting)")
        bad_prefix = f"plugins/{meta['identifier']}/"
        if any(n.startswith(bad_prefix) for n in names):
            raise RuntimeError(f"Forbidden wrapper prefix {bad_prefix!r} found")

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
