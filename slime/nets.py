"""Centralized net and component-role classification helpers for slime."""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

_GROUND_EXACT = frozenset(
    {
        "GND",
        "AGND",
        "DGND",
        "PGND",
        "SGND",
        "FGND",
        "GNDA",
        "GNDD",
        "GNDP",
        "GNDREF",
        "GNDPWR",
        "VSS",
        "AVSS",
        "DVSS",
        "PVSS",
        "EARTH",
        "CHASSIS",
    }
)
_GROUND_PREFIX_RE = re.compile(r"^(?:[ADPSF]?GND\d*|GND[ADPS]?\d*|[ADP]?VSS\d*)(?:[_-].+)?$", re.IGNORECASE)

_POWER_RE = re.compile(
    r"(?:^|[_+-])(?:"
    r"VBUS\w*|VBAT\w*|BATT\w*|[ADP]?VDD\w*|IOVDD\w*|[ADP]?VCC\w*|VIN\w*|VOUT\w*|VREG\w*|VSYS\w*|VREF\w*"
    r"|V33|V3V3|V5V?|V1V8|3V3\w*|5V0?|1V8\w*|2V5\w*|1V2\w*|3V0|12V|24V|9V"
    r"|3\.3V|5\.0V|1\.8V|2\.5V|1\.2V|PWR\w*|SYS_3V3|CTRL_3V3"
    r")(?:$|[_+-])",
    re.IGNORECASE,
)

# Careful word/token-delimited RF & clock patterns applied only to signal_basename()
# (avoids false positives on sheet names like /RF_STAGE/I2C_SDA or names like RFID_EN/RFU/ANT_SEL/OSCAR).
_RF_CLOCK_RE = re.compile(
    r"(?:^|[_-])(?:"
    r"(?:RF|ANT)(?:$|_?(?:IN|OUT|TX|RX|SIG|FEED|MATCH|ANT|P|N|\d+)(?:$|[_-]))"
    r"|XTAL\d*(?:$|[_-])"
    r"|OSC(?:$|_?(?:IN|OUT|\d+)(?:$|[_-]))"
    r"|(?:HSE|LSE)_?(?:IN|OUT)(?:$|[_-])"
    r"|CLK_?(?:32K|24M|25M|26M|40M|48M)(?:$|[_-])"
    r"|(?:M|B|LR|REF)CLK(?:$|[_-])"
    r")",
    re.IGNORECASE,
)

_CRITICAL_RE = re.compile(
    r"(?:^|[_-])(?:"
    r"SW\d*|LX\d*|BST\d*|BOOT\d*"
    r"|ANT(?:_?(?:IN|OUT|FEED|MATCH|\d+))?"
    r"|RF(?:_?(?:IN|OUT|TX|RX|SIG|ANT|\d+))?"
    r"|XTAL\d*|OSC(?:_?(?:IN|OUT|\d+))?"
    r"|USB_?D[PMN+-]?|D[PMN]|D[+-]|USB_?[PN]"
    r")(?:$|[_-])",
    re.IGNORECASE,
)

_BUS_RE = re.compile(
    r"(?:^|[_-])(?:"
    r"VBUS|VBAT|[ADP]?VDD\w*|[ADP]?VCC\w*|3V3|5V|V33"
    r"|I2S\w*|SPI\w*|I2C\w*|SDA\d*|SCL\d*|CLK\w*|MCLK|BCLK|LRCLK|SCK|MOSI|MISO|CS\d*"
    r"|HP_\w*|DAC\w*|AMP\w*|UART\w*|TXD?\d*|RXD?\d*|CAN\d*[_-]?[HL]"
    r")(?:$|[_-])|[_-][PN]$|[A-Za-z0-9][+-]$",
    re.IGNORECASE,
)

_FAST_SIGNAL_RE = re.compile(
    r"(?:^|[_-])(?:"
    r"CLK\w*|MCLK|BCLK|LRCLK|SCK|SCLK|SPI\w*|I2S\w*|I2C\w*|SDA\d*|SCL\d*"
    r"|USB\w*|D[PMN]|D[+-]|RF\w*|ANT\w*|XTAL\w*|OSC\w*|SW\d*|LX\d*|TX\d*|RX\d*|LVDS\w*|MIPI\w*|ETH\w*|HDMI\w*"
    r")(?:$|[_-])|[_-][PN]$|[A-Za-z0-9][+-]$",
    re.IGNORECASE,
)

_DIFF_SIGN_RE = re.compile(r"^(.+?)([+-])$")
_DIFF_PN_RE = re.compile(r"^(.+?)[_-]([PN])$", re.IGNORECASE)
_DIFF_TC_RE = re.compile(r"^(.+?)[_-]([TC])$", re.IGNORECASE)
_DIFF_DPDM_RE = re.compile(r"^((?:.*[_-])?)(D)([PMN])$", re.IGNORECASE)
_DIFF_CAN_RE = re.compile(r"^((?:.*[_-])?CAN\d*)[_-]?([HL])$", re.IGNORECASE)
_NON_DIFF_STEM_RE = re.compile(
    r"(?:^|[_-])(?:VSENSE|ISENSE|CSENSE|SENSE|XTAL|OSC|XIN|XOUT|VREF|REF|VBAT|BATT|BAT|VIN|VLED|VBUS|FB|SHUNT|LED|SPK|MIC|BEEP|PIEZO)(?:$|[_-])"
    r"|^(?:V|PWR|BAT|BATT|REF|XTAL|OSC|FB|LED)$",
    re.IGNORECASE,
)
_HS_DIFF_STEM_RE = re.compile(
    r"(?:USB|MIPI|CSI|DSI|DPHY|HDMI|TMDS|PCIE|PET|PER|LVDS|ETH|MDI|DDR|DQS|CK|CLK|GMSL|SERDES|SATA|SGMII|GPDI|FPD|REFCLK|TX|RX|DP\d|DATA)",
    re.IGNORECASE,
)

_REF_PREFIX_RE = re.compile(r"^([A-Za-z]+)")
_MOUNTING_PREFIXES = frozenset({"H", "MH", "TP", "FID", "MP", "NT"})
_CONNECTOR_PREFIXES = frozenset({"J", "P", "CON", "CONN", "USB", "SW", "BTN", "BT", "CN", "X"})
_IC_PREFIXES = frozenset({"U", "IC", "Q", "VR", "PMIC", "MCU", "MPU", "REG", "LDO", "AMP", "DAC", "ADC"})
_PASSIVE_PREFIXES = frozenset({"R", "C", "L", "FB", "RN", "D", "LED", "Y", "F", "RTH"})


_NET_AUTO_RE = re.compile(r"^Net-\([^-()]+-(.+)\)$")
_OVERBAR_RE = re.compile(r"^~\{(.+)\}$")


def ref_prefix(ref: str) -> str:
    """Return uppercase alphabetic reference designator prefix (`'C102'` -> `'C'`, `'FB3'` -> `'FB'`)."""
    m = _REF_PREFIX_RE.match((ref or "").strip())
    return m.group(1).upper() if m else ""


def signal_basename(name: str) -> str:
    """Strip KiCad hierarchical sheet prefixes (`/sheet/sub/SIG` -> `SIG`), `Net-(REF-PIN)`, `{slash}` lists, and `~{...}`."""
    raw = (name or "").strip()
    if not raw:
        return ""
    if "/" in raw:
        tail = raw.rsplit("/", 1)[-1].strip()
        if tail:
            raw = tail
    m = _NET_AUTO_RE.match(raw)
    if m:
        raw = m.group(1).strip()
    if "{slash}" in raw:
        tail_s = raw.rsplit("{slash}", 1)[-1].strip()
        if tail_s:
            raw = tail_s
    mo = _OVERBAR_RE.match(raw)
    if mo:
        raw = mo.group(1).strip()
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


def diff_pair_key(name: str, *, allow_non_hs_stems: bool = False) -> tuple[str, str, str] | None:
    """Return `(base_name, polarity, suffix_style)` if `name` matches a KiCad diff-pair suffix.

    Preserves `suffix_style` (`sign`, `pn`, `tc`, `dpdm`, `can`) so `CLK+` never cross-pairs with `CLK_N`,
    and rejects known non-differential stems (`VSENSE`, `XTAL`, `REFP/N`, `VBAT`, etc.) unless opted out.
    """
    base = signal_basename(name)
    if not base or is_ground_net(base) or is_power_net(base):
        return None
    m = _DIFF_SIGN_RE.match(base)
    if m:
        stem = m.group(1).rstrip("_-")
        if stem and (allow_non_hs_stems or not _NON_DIFF_STEM_RE.search(stem)):
            return (stem.upper(), m.group(2), "sign")
    m = _DIFF_PN_RE.match(base)
    if m:
        stem = m.group(1).rstrip("_-")
        if stem and (allow_non_hs_stems or not _NON_DIFF_STEM_RE.search(stem)):
            return (stem.upper(), "+" if m.group(2).upper() == "P" else "-", "pn")
    m = _DIFF_TC_RE.match(base)
    if m:
        stem = m.group(1).rstrip("_-")
        if stem and (allow_non_hs_stems or not _NON_DIFF_STEM_RE.search(stem)):
            return (stem.upper(), "+" if m.group(2).upper() == "T" else "-", "tc")
    m = _DIFF_DPDM_RE.match(base)
    if m:
        stem = f"{m.group(1)}{m.group(2)}".rstrip("_-")
        if stem and (allow_non_hs_stems or not _NON_DIFF_STEM_RE.search(stem)):
            return (stem.upper(), "+" if m.group(3).upper() == "P" else "-", "dpdm")
    m = _DIFF_CAN_RE.match(base)
    if m:
        return (m.group(1).upper(), "+" if m.group(2).upper() == "H" else "-", "can")
    return None


def diff_pair_base(name: str) -> tuple[str, str] | None:
    """Return `(base_name, polarity)` (`'+'` or `'-'`) if `name` has KiCad differential-pair naming."""
    parsed = diff_pair_key(name)
    return None if parsed is None else (parsed[0], parsed[1])


def is_high_speed_diff_stem(base_or_net: str) -> bool:
    """Return True if a differential pair stem belongs to a high-speed protocol family (USB/MIPI/HDMI/PCIe/LVDS/DDR/Eth)."""
    base = signal_basename(base_or_net)
    return bool(base and _HS_DIFF_STEM_RE.search(base))


def is_diff_pair_net(name: str) -> bool:
    """Return True if `name` matches a KiCad differential-pair polarity suffix (`+/-`, `_P/_N`, `_T/_C`, `DP/DM`, `CAN_H/L`)."""
    return diff_pair_key(name) is not None


def find_diff_pairs(net_names: Sequence[str], *, allow_non_hs_stems: bool = False) -> list[tuple[str, str]]:
    """Pair complementary `(+ , -)` differential nets within the same sheet prefix and suffix style."""
    buckets: dict[tuple[str, str, str], dict[str, str]] = {}
    for raw in net_names:
        parsed = diff_pair_key(raw, allow_non_hs_stems=allow_non_hs_stems)
        if parsed is None:
            continue
        base, pol, style = parsed
        sheet = raw.rsplit("/", 1)[0] if "/" in raw else ""
        key = (sheet, style, base)
        buckets.setdefault(key, {}).setdefault(pol, raw)
    pairs: list[tuple[str, str]] = []
    for _key, pols in sorted(buckets.items()):
        if "+" in pols and "-" in pols:
            pairs.append((pols["+"], pols["-"]))
    return pairs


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
