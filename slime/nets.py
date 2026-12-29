"""Centralized net and component-role classification helpers for slime."""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

_GROUND_EXACT = frozenset({"GND", "AGND", "DGND", "PGND", "GNDA", "GNDD", "GNDP", "VSS", "AVSS", "DVSS", "EARTH", "CHASSIS"})
_GROUND_PREFIX_RE = re.compile(r"^(?:[ADP]?GND|VSS)(?:[_-].+)?$", re.IGNORECASE)

_POWER_RE = re.compile(
    r"(?:^|[_-])(?:VBUS|VBAT|VDD\w*|VCC\w*|VIN\w*|VSYS\w*|V33|V5|3V3|5V|1V8|2V5|1V2|3\.3V|5\.0V|1\.8V|PWR\w*|SYS_3V3|CTRL_3V3)(?:$|[_-])",
    re.IGNORECASE,
)

# Careful word/token-delimited RF & clock patterns applied only to signal_basename()
# (avoids false positives on sheet names like /RF_STAGE/I2C_SDA or names like RFID_EN/RFU/ANT_SEL/OSCAR).
_RF_CLOCK_RE = re.compile(
    r"(?:^|[_-])(?:"
    r"(?:RF|ANT)(?:$|_?(?:IN|OUT|TX|RX|SIG|FEED|MATCH|ANT|P|N|\d+)(?:$|[_-]))"
    r"|XTAL\d*(?:$|[_-])"
    r"|OSC(?:$|_?(?:IN|OUT|\d+)(?:$|[_-]))"
    r"|CLK_?32K(?:$|[_-])"
    r"|(?:M|B|LR)CLK(?:$|[_-])"
    r")",
    re.IGNORECASE,
)

_CRITICAL_RE = re.compile(
    r"(?:^|[_-])(?:SW\d*|LX\d*|BST\d*|BOOT\d*|ANT(?:_?(?:IN|OUT|FEED|MATCH|\d+))?|RF(?:_?(?:IN|OUT|TX|RX|SIG|ANT|\d+))?|XTAL\d*|OSC(?:_?(?:IN|OUT|\d+))?|USB_?D[PM+-]?|D[PM]|USB_?[PN])(?:$|[_-])",
    re.IGNORECASE,
)

_BUS_RE = re.compile(
    r"(?:^|[_-])(?:VBUS|VBAT|VDD\w*|VCC\w*|3V3|5V|V33|I2S\w*|SPI\w*|I2C\w*|SDA\d*|SCL\d*|CLK\w*|MCLK|BCLK|LRCLK|SCK|MOSI|MISO|CS\d*|HP_\w*|DAC\w*|AMP\w*|UART\w*|TXD?\d*|RXD?\d*)(?:$|[_-])|[_-][PN]$",
    re.IGNORECASE,
)

_FAST_SIGNAL_RE = re.compile(
    r"(?:^|[_-])(?:CLK\w*|MCLK|BCLK|LRCLK|SCK|SCLK|SPI\w*|I2S\w*|I2C\w*|SDA\d*|SCL\d*|USB\w*|DP|DM|RF\w*|ANT\w*|XTAL\w*|OSC\w*|SW\d*|LX\d*|TX\d*|RX\d*)(?:$|[_-])|[_-][PN]$",
    re.IGNORECASE,
)

_REF_PREFIX_RE = re.compile(r"^([A-Za-z]+)")
_MOUNTING_PREFIXES = frozenset({"H", "MH", "TP", "FID", "MP", "NT"})
_CONNECTOR_PREFIXES = frozenset({"J", "P", "CON", "CONN", "USB", "SW", "BTN", "BT", "CN", "X"})
_IC_PREFIXES = frozenset({"U", "IC", "Q", "VR", "PMIC", "MCU", "MPU", "REG", "LDO", "AMP", "DAC", "ADC"})
_PASSIVE_PREFIXES = frozenset({"R", "C", "L", "FB", "RN", "D", "LED", "Y", "F", "RTH"})


_NET_AUTO_RE = re.compile(r"^Net-\([^)]+-([^)]+)\)$")


def signal_basename(name: str) -> str:
    """Strip KiCad hierarchical sheet prefixes (`/sheet/sub/SIG` -> `SIG`) and `Net-(REF-PIN)` wrappers."""
    raw = (name or "").strip()
    if not raw:
        return ""
    if "/" in raw:
        tail = raw.rsplit("/", 1)[-1].strip()
        if tail:
            raw = tail
    m = _NET_AUTO_RE.match(raw)
    if m:
        return m.group(1).strip()
    return raw


def is_ground_net(name: str) -> bool:
    """Return True if `name` is a ground/return net (handles `/GND`, `AGND`, `PGND`, etc.)."""
    base = signal_basename(name)
    if not base:
        return False
    up = base.upper()
    return up in _GROUND_EXACT or bool(_GROUND_PREFIX_RE.match(up))


def is_power_net(name: str) -> bool:
    """Return True if `name` is a power rail (non-ground)."""
    if is_ground_net(name):
        return False
    base = signal_basename(name)
    return bool(base and _POWER_RE.search(base))


def is_rf_or_clock_net(name: str) -> bool:
    """Return True for RF, antenna, crystal, or high-speed clock signals (token-safe)."""
    base = signal_basename(name)
    if not base or is_ground_net(base):
        return False
    return bool(_RF_CLOCK_RE.search(base))


def is_fast_signal_net(name: str) -> bool:
    """Return True for timing/SI-sensitive nets (clocks, buses, RF, switching nodes)."""
    base = signal_basename(name)
    if not base or is_ground_net(base):
        return False
    return bool(_FAST_SIGNAL_RE.search(base))


def classify_net_tier(
    name: str,
    pins: Sequence[tuple[str, str]],
    parts: Mapping[str, Any],
) -> tuple[int, float]:
    """Return `(tier, weight)` for a placement net using unified heuristics."""
    base = signal_basename(name)
    if is_ground_net(base):
        return 3, 1.0
    if _CRITICAL_RE.search(base):
        return 1, 16.0

    # Local 2-3 pin IC-to-passive loop (decoupling, feedback, bootstrap, crystal load)
    if 2 <= len(pins) <= 3:
        effective_roles = []
        for r, _ in pins:
            part = parts.get(r)
            role = getattr(part, "role", "") if part is not None else ""
            if not role or role == "part":
                role = classify_part_role(r)
            effective_roles.append(role)
        has_ic = any(role == "ic" for role in effective_roles)
        has_passive = any(role == "passive" for role in effective_roles)
        if has_ic and has_passive:
            return 1, 16.0

    if _BUS_RE.search(base):
        return 2, 10.0
    return 3, 4.0


def classify_part_role(ref: str, pad_count: int = 0) -> str:
    """Classify a KiCad reference designator by exact alphabetic prefix (no substring collisions)."""
    clean = (ref or "").strip()
    if clean.startswith("OPP_"):
        clean = clean[4:]
    m = _REF_PREFIX_RE.match(clean)
    prefix = m.group(1).upper() if m else ""
    if prefix in _MOUNTING_PREFIXES:
        return "mounting"
    if prefix in _CONNECTOR_PREFIXES:
        return "connector"
    if prefix in _IC_PREFIXES or pad_count >= 5:
        return "ic"
    if prefix in _PASSIVE_PREFIXES:
        return "passive"
    return "part"
