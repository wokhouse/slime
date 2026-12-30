"""Shared synthetic board fixtures for slime unit tests."""
from __future__ import annotations

import shapely as sh

from slime.model import NM, BoardSpec, NetSpec, PadSpec, PartSpec


def rect(cx_mm: float, cy_mm: float, w_mm: float, h_mm: float) -> sh.Polygon:
    return sh.box(
        round((cx_mm - w_mm / 2) * NM),
        round((cy_mm - h_mm / 2) * NM),
        round((cx_mm + w_mm / 2) * NM),
        round((cy_mm + h_mm / 2) * NM),
    )


def make_two_onion_board() -> BoardSpec:
    """Synthetic 36x24 mm board with 2 major IC nuclei (U1, U2), Shell-1 bypass caps,
    Shell-2 bridge coupling caps between U1 and U2, and a fixed connector J1 at left."""
    board = sh.box(0, 0, 36 * NM, 24 * NM)
    allowed = board.buffer(-0.5 * NM, join_style="mitre")
    parts = {}
    parts["J1"] = PartSpec(
        "J1", "F", True, False, 3 * NM, 12 * NM, 0.0, rect(3, 12, 3.0, 6.0),
        [PadSpec("1", "IN_SIG", round(4.2 * NM), 12 * NM, rect(4.2, 12, 0.6, 0.6))], False, "conn",
    )
    parts["U1"] = PartSpec(
        "U1", "F", False, True, 12 * NM, 12 * NM, 0.0, rect(12, 12, 5.0, 5.0),
        [
            PadSpec("1", "IN_SIG", round(9.8 * NM), 12 * NM, rect(9.8, 12, 0.5, 0.5)),
            PadSpec("2", "U1_V", 12 * NM, round(9.8 * NM), rect(12, 9.8, 0.5, 0.5)),
            PadSpec("3", "U1_OUT", round(14.2 * NM), 12 * NM, rect(14.2, 12, 0.5, 0.5)),
            PadSpec("4", "GND", 12 * NM, round(14.2 * NM), rect(12, 14.2, 0.5, 0.5)),
        ], False, "ic1",
    )
    parts["U2"] = PartSpec(
        "U2", "F", False, True, 26 * NM, 12 * NM, 0.0, rect(26, 12, 5.0, 5.0),
        [
            PadSpec("1", "U2_IN", round(23.8 * NM), 12 * NM, rect(23.8, 12, 0.5, 0.5)),
            PadSpec("2", "U2_V", 26 * NM, round(9.8 * NM), rect(26, 9.8, 0.5, 0.5)),
            PadSpec("3", "U2_OUT", round(28.2 * NM), 12 * NM, rect(28.2, 12, 0.5, 0.5)),
            PadSpec("4", "GND", 26 * NM, round(14.2 * NM), rect(26, 14.2, 0.5, 0.5)),
        ], False, "ic2",
    )

    def add_2p(ref, x, y, n1, n2):
        parts[ref] = PartSpec(
            ref, "F", False, True, round(x * NM), round(y * NM), 0.0, rect(x, y, 1.8, 1.0),
            [PadSpec("1", n1, round((x - 0.6) * NM), round(y * NM), rect(x - 0.6, y, 0.5, 0.7)),
             PadSpec("2", n2, round((x + 0.6) * NM), round(y * NM), rect(x + 0.6, y, 0.5, 0.7))],
            True, "passive",
        )

    add_2p("C1", 6, 4, "U1_V", "GND")
    add_2p("C2", 9, 4, "U1_V", "GND")
    add_2p("C3", 25, 4, "U2_V", "GND")
    add_2p("C4", 28, 4, "U2_V", "GND")
    add_2p("R_BR", 18, 20, "U1_OUT", "MID")
    add_2p("C_BR", 21, 20, "MID", "U2_IN")
    add_2p("R_LOAD", 32, 20, "U2_OUT", "GND")

    nets = [
        NetSpec("IN_SIG", 2, 6.0, [("J1", "1"), ("U1", "1")]),
        NetSpec("U1_V", 1, 18.0, [("U1", "2"), ("C1", "1"), ("C2", "1")]),
        NetSpec("U2_V", 1, 18.0, [("U2", "2"), ("C3", "1"), ("C4", "1")]),
        NetSpec("U1_OUT", 2, 8.0, [("U1", "3"), ("R_BR", "1")]),
        NetSpec("MID", 2, 8.0, [("R_BR", "2"), ("C_BR", "1")]),
        NetSpec("U2_IN", 2, 8.0, [("C_BR", "2"), ("U2", "1")]),
        NetSpec("U2_OUT", 2, 6.0, [("U2", "3"), ("R_LOAD", "1")]),
    ]
    return BoardSpec("two_onion", "F", board, allowed, parts, [], nets, round(0.08 * NM), round(0.11 * NM))
