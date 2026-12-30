"""IPC-2221/2152 trace & via ampacity rules and `<board>.physics.json` sidecar loader."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class PhysicsSpec:
    net_currents_a: Dict[str, float] = field(default_factory=dict)
    exposed_pads: Tuple[str, ...] = ()
    rf_nets: Tuple[str, ...] = ()
    fast_nets: Tuple[str, ...] = ()
    max_dt_c: float = 20.0
    copper_oz: float = 1.0


def load_physics_spec(pcb_path: str | Path) -> PhysicsSpec:
    """Load optional `<board>.physics.json` sidecar next to a KiCad board."""
    p = Path(pcb_path)
    sidecar = p.with_suffix(".physics.json")
    if not sidecar.is_file():
        return PhysicsSpec()
    raw = json.loads(sidecar.read_text(encoding="utf-8"))
    return PhysicsSpec(
        net_currents_a={str(k): float(v) for k, v in raw.get("net_currents_a", {}).items()},
        exposed_pads=tuple(str(x) for x in raw.get("exposed_pads", ())),
        rf_nets=tuple(str(x) for x in raw.get("rf_nets", ())),
        fast_nets=tuple(str(x) for x in raw.get("fast_nets", ())),
        max_dt_c=float(raw.get("max_dt_c", 20.0)),
        copper_oz=float(raw.get("copper_oz", 1.0)),
    )


def ipc2221_min_width_mm(
    amps: float,
    *,
    delta_t_c: float = 20.0,
    copper_oz: float = 1.0,
    internal: bool = False,
    derate: float = 1.2,
) -> float:
    """Compute minimum copper trace width (mm) per IPC-2221 with safety derating."""
    if amps <= 0.0:
        return 0.0
    k = 0.024 if internal else 0.048
    i_eff = float(amps) * max(1.0, float(derate))
    # I = k * dT^0.44 * A_mil2^0.725  => A_mil2 = (I / (k * dT^0.44))^(1/0.725)
    area_mil2 = (i_eff / (k * (max(1.0, delta_t_c) ** 0.44))) ** (1.0 / 0.725)
    thickness_mil = 1.37 * max(0.25, float(copper_oz))
    width_mil = area_mil2 / thickness_mil
    return round(width_mil * 0.0254, 4)


def ipc2221_via_max_current_a(
    drill_mm: float = 0.30,
    *,
    plating_um: float = 20.0,
    delta_t_c: float = 20.0,
) -> float:
    """Maximum DC current (A) for a plated through-via barrel per IPC-2221 internal curve."""
    d_mm = max(0.05, float(drill_mm))
    t_mm = max(0.005, float(plating_um) / 1000.0)
    # Cross-section area of cylindrical plating in mm^2 -> convert to mil^2
    area_mm2 = 3.141592653589793 * ((0.5 * d_mm + t_mm) ** 2 - (0.5 * d_mm) ** 2)
    area_mil2 = area_mm2 / (0.0254 * 0.0254)
    return round(0.024 * (max(1.0, delta_t_c) ** 0.44) * (area_mil2 ** 0.725), 3)


def recommended_via_count(
    amps: float,
    *,
    drill_mm: float = 0.30,
    plating_um: float = 20.0,
    delta_t_c: float = 20.0,
) -> int:
    if amps <= 0.0:
        return 1
    cap = max(0.1, ipc2221_via_max_current_a(drill_mm, plating_um=plating_um, delta_t_c=delta_t_c))
    import math
    return max(1, math.ceil((amps * 1.25) / cap))
