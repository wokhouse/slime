"""Centralized configuration, physical constants, and path/env resolvers for slime."""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any
import warnings

VERSION = "0.2.0"

# Canonical units and KiCad integer limits
NM = 1_000_000
KICAD_MAX_NM = 2_147_483_647
MAX_WIRE_FRAME_BYTES = 64 * 1024 * 1024

# Shared placement & routing defaults
DEFAULT_GRID_NM = 250_000
DEFAULT_GAP_NM = 250_000
DEFAULT_COPPER_GAP_NM = 150_000
DEFAULT_EDGE_INSET_NM = 500_000
DEFAULT_ALIGN_TOL_NM = 100_000
DEFAULT_AVENUE_NM = 650_000
DEFAULT_DETOUR_GRID_MM = 0.20
DEFAULT_VIA_MM = 2.8
DEFAULT_VIA_COST = 24.0
DEFAULT_TURN_COST = 0.55
DEFAULT_STEP_UM = 80
DEFAULT_MAX_ITERS = 75
DEFAULT_SEED = 31
DEFAULT_PHYSARUM_PITCH_MM = 0.85
DEFAULT_PHYSARUM_ITERS = 14
# Default multi-commodity Physarum exponent (Lonardi, Facca, Putti & De Bacco, PRR 2021):
# beta_eff = 3 - 2/gamma. gamma < 1 (beta_eff < 1) puts unrelated commodities in the strictly
# convex congested-transport regime (unique minimum, dispersing non-fascicle nets), while
# multi-lane buses stay bundled via fascicle super-commodity encoding.
DEFAULT_PHYSARUM_GAMMA = 0.92

# Network & remote offload defaults
DEFAULT_REMOTE = ""
DEFAULT_CONNECT_TIMEOUT_S = 0.5
DEFAULT_SOLVE_TIMEOUT_S = 30.0


@dataclass(frozen=True)
class ClearanceMargins:
    """Single source of truth for geometric safety cushions (mm) across routing stages."""

    raster_cushion_mm: float = 0.007
    stub_probe_cushion_mm: float = 0.010
    widen_cushion_mm: float = 0.008
    straighten_cushion_mm: float = 0.008
    repair_cushion_mm: float = 0.010
    via_grazing_tol_mm: float = 0.005


DEFAULT_MARGINS = ClearanceMargins()


@dataclass(frozen=True)
class PhysarumConstants:
    """Shared Physarum 2-layer / L-layer physics constants (kept in lockstep with slime/cpp/slime_proto.h)."""

    diag_len_factor: float = 1.41421356 * 1.06
    edge_cap: float = 0.75
    via_cap: float = 0.55
    via_resist_gate: float = 2.5
    pin_eps: float = 1e-5
    conductance_min: float = 1e-3
    conductance_max: float = 6.0
    saturation_k: float = 0.55
    norm_pct_total: float = 98.5
    norm_pct_net: float = 99.0
    via_len_mm: float = DEFAULT_VIA_MM
    max_grid_dim: int = 512
    max_commodities: int = 512
    max_iters: int = 200
    max_layers: int = 16
    max_via_types: int = 8
    plane_cut_alpha: float = 0.35
    via_lat_coupling: float = 0.25
    lat_via_coupling: float = 0.50
    microvia_stack_penalty: float = 1.0
    fp16_bbox_eps: float = 1e-4


PHYSARUM = PhysarumConstants()


@dataclass(frozen=True)
class RenderOptions:
    """Typed options for optional Blender/Cycles catalog renders."""

    quarter: bool = True
    samples: int = 112
    shadows: bool = False
    fab_options: dict[str, str] | None = None


@dataclass(frozen=True)
class RenderPaths:
    """Resolved paths for optional 3D catalog rendering."""

    sexyrendr_bundle: Path
    catalog_launcher: Path
    catalog_assets: Path
    render_transport: Path
    kicad_cli: Path


_warned_legacy_remote = False


def resolve_remote_url(explicit: str | None = None) -> str:
    """Resolve optional remote slime_server host:port from explicit arg or env.

    Returns an empty string when running locally (`explicit in ("", "local")` or unset).
    Supports legacy `PCB_SOLVER_REMOTE` with a one-time deprecation warning.
    """
    global _warned_legacy_remote
    if explicit is not None:
        cleaned = str(explicit).strip()
        return "" if cleaned.lower() in ("", "local") else cleaned

    env_val = os.environ.get("SLIME_SOLVER_REMOTE")
    if env_val is not None:
        cleaned = env_val.strip()
        return "" if cleaned.lower() in ("", "local") else cleaned

    legacy = os.environ.get("PCB_SOLVER_REMOTE")
    if legacy is not None:
        if not _warned_legacy_remote:
            _warned_legacy_remote = True
            warnings.warn(
                "PCB_SOLVER_REMOTE is deprecated; use SLIME_SOLVER_REMOTE instead.",
                DeprecationWarning,
                stacklevel=2,
            )
        cleaned = legacy.strip()
        return "" if cleaned.lower() in ("", "local") else cleaned

    return DEFAULT_REMOTE


def resolve_kicad_cli() -> Path:
    """Resolve the `kicad-cli` executable honoring `KICAD_CLI` env override."""
    env = os.environ.get("KICAD_CLI", "").strip()
    if env:
        return Path(env)
    found = shutil.which("kicad-cli")
    if found:
        return Path(found)
    if sys.platform == "darwin":
        mac_cand = Path("/Applications/KiCad/KiCad.app/Contents/MacOS/kicad-cli")
        if mac_cand.is_file():
            return mac_cand
    return Path("/usr/bin/kicad-cli")


def _shared_lib_ext() -> str:
    if sys.platform == "darwin":
        return ".dylib"
    if sys.platform == "win32":
        return ".dll"
    return ".so"


def user_config_dir() -> Path:
    """Return per-user writable config directory (`$XDG_CONFIG_HOME/slime`)."""
    base = os.environ.get("XDG_CONFIG_HOME", "").strip()
    root = Path(base) if base else (Path.home() / ".config")
    return root / "slime"


def user_cache_dir() -> Path:
    """Return per-user writable cache directory (`$XDG_CACHE_HOME/slime`)."""
    base = os.environ.get("XDG_CACHE_HOME", "").strip()
    root = Path(base) if base else (Path.home() / ".cache")
    return root / "slime"


def resolve_slime_lib() -> Path:
    """Resolve path to native `libslime.so` (honors `SLIME_LIB` env override)."""
    env = os.environ.get("SLIME_LIB", "").strip()
    if env:
        return Path(env)
    pkg = Path(__file__).resolve().parent
    in_pkg = pkg / "cpp" / f"libslime{_shared_lib_ext()}"
    if in_pkg.exists():
        return in_pkg
    cached = user_cache_dir() / f"libslime{_shared_lib_ext()}"
    if cached.exists():
        return cached
    return in_pkg


def resolve_route_lib() -> Path:
    """Resolve path to native `libslime_route.so` (honors `SLIME_ROUTE_LIB` env override)."""
    env = os.environ.get("SLIME_ROUTE_LIB", "").strip()
    if env:
        return Path(env)
    pkg = Path(__file__).resolve().parent
    in_pkg = pkg / "route" / f"libslime_route{_shared_lib_ext()}"
    if in_pkg.exists():
        return in_pkg
    if os.access(in_pkg.parent, os.W_OK):
        return in_pkg
    return user_cache_dir() / f"libslime_route{_shared_lib_ext()}"


def resolve_render_paths() -> RenderPaths:
    """Dynamically resolve optional 3D render tool paths from environment variables."""
    home = Path.home()
    return RenderPaths(
        sexyrendr_bundle=Path(
            os.environ.get(
                "SLIME_SEXYRENDR_BUNDLE",
                str(home / ".local/opt/sexyrendr/d3b939c7a0df6132d9e352b83efc8b8d751e4260"),
            )
        ),
        catalog_launcher=Path(
            os.environ.get("SLIME_CATALOG_LAUNCHER", str(home / "bin/pcb-catalog"))
        ),
        catalog_assets=Path(
            os.environ.get("SLIME_CATALOG_ASSETS", str(home / ".local/share/pcb-catalog"))
        ),
        render_transport=Path(
            os.environ.get("SLIME_RENDER_TRANSPORT", str(home / "bin/sexyrendr-pair"))
        ),
        kicad_cli=resolve_kicad_cli(),
    )


def validate_kicad_nm(value: int | float, label: str = "coordinate") -> int:
    """Validate and coerce a nanometre coordinate to KiCad's signed int32 range."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} must be finite, got {value!r}")
        value = round(value)
    if abs(value) > KICAD_MAX_NM:
        raise ValueError(f"{label}={value} exceeds KiCad int32 limit (+/-{KICAD_MAX_NM} nm)")
    return int(value)


def branch_refs(spec: Any, branch_id: str) -> set[str]:
    """Return component references associated with a placement branch identifier.

    Handles both `slime_prep.cpp` auto IDs (`auto:<net_id>:<part_a>:<part_b>` in SL01
    insertion order) and user-supplied net/branch names.
    """
    match = re.fullmatch(r"auto:\d+:(\d+):(\d+)", branch_id)
    if match:
        refs = tuple(spec.parts)
        return {refs[i] for i in map(int, match.groups()) if i < len(refs)}
    for net in spec.nets:
        if branch_id == net.name:
            return {r for r, _ in net.pins}
    return spec.parts.keys() & set(re.split(r"[.:,>/\s-]+", branch_id))
