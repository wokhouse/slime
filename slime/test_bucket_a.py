"""Unit tests for Bucket A pure-physics mechanisms (A1 grid crop, A2 3D 2-face selection, A3 SE bus matching)."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

import shapely as sh

from slime.config import NM
from slime.kicad_io import _opp_array_via_escape_obstacles
from slime.model import BoardSpec, NetSpec, ObstacleSpec, PadSpec, PartSpec
from slime.pipeline import _select_under_courtyard_opposite_face
from slime.route.elastic import discover_single_ended_match_groups


def _rect_nm(x0_mm: float, y0_mm: float, x1_mm: float, y1_mm: float):
    return sh.box(x0_mm * NM, y0_mm * NM, x1_mm * NM, y1_mm * NM)


def _pad(num: str, net: str, x_mm: float, y_mm: float, r_mm: float = 0.2) -> PadSpec:
    return PadSpec(num, net, round(x_mm * NM), round(y_mm * NM), _rect_nm(x_mm - r_mm, y_mm - r_mm, x_mm + r_mm, y_mm + r_mm))


class BucketAPhysicsTests(unittest.TestCase):
    def test_3d_under_courtyard_flips_interior_smd_bga_not_perimeter_or_tht(self) -> None:
        # 10x10 mm fixed BGA U1 centered at (20, 20) mm with an interior SMD ball at (20, 20) (depth=5.0 mm)
        # and a perimeter SMD pad at (15.3, 20) (depth=0.3 mm), plus a fixed THT connector J1 with an
        # interior PTH pin at (40, 20) (depth=4.0 mm) — only C1 (interior SMD ball) should flip!
        u1 = PartSpec(
            ref="U1", face="F", fixed=True, can_rotate=False,
            x0_nm=20 * NM, y0_nm=20 * NM, ang0_deg=0.0,
            court0=_rect_nm(15, 15, 25, 25),
            pads=[
                _pad("D4", "+1V2", 20.0, 20.0),
                _pad("A1", "SIG_EDGE", 15.3, 20.0),
                _pad("E5", "GND", 21.0, 20.0),
            ],
            is_two_pin=False, role="ic",
        )
        j1 = PartSpec(
            ref="J1", face="F", fixed=True, can_rotate=False,
            x0_nm=40 * NM, y0_nm=20 * NM, ang0_deg=0.0,
            court0=_rect_nm(35, 15, 45, 25),
            pads=[_pad("1", "THT_SIG", 40.0, 20.0, 0.5)],
            is_two_pin=False, role="connector",
        )

        def _cap(ref: str, net_a: str, x_mm: float) -> PartSpec:
            return PartSpec(
                ref=ref, face="F", fixed=False, can_rotate=True,
                x0_nm=round(x_mm * NM), y0_nm=5 * NM, ang0_deg=0.0,
                court0=_rect_nm(x_mm - 0.8, 4.5, x_mm + 0.8, 5.5),
                pads=[
                    _pad("1", net_a, x_mm - 0.4, 5.0),
                    _pad("2", "GND", x_mm + 0.4, 5.0),
                ],
                is_two_pin=True, role="passive",
            )

        c_bga = _cap("C1", "+1V2", 10.0)
        c_edge = _cap("C2", "SIG_EDGE", 14.0)
        c_tht = _cap("C3", "THT_SIG", 18.0)

        edge = _rect_nm(0, 0, 60, 40)
        spec = BoardSpec(
            name="test_bga_3d", face="F", edge_poly=edge, allowed_poly=edge,
            parts={"U1": u1, "J1": j1, "C1": c_bga, "C2": c_edge, "C3": c_tht},
            obstacles=[ObstacleSpec("drill:J1:1", "F", _rect_nm(39.5, 19.5, 40.5, 20.5), 150_000, "drill")],
            nets=[
                NetSpec("+1V2", 2, 1.0, [("U1", "D4"), ("C1", "1")]),
                NetSpec("SIG_EDGE", 3, 1.0, [("U1", "A1"), ("C2", "1")]),
                NetSpec("THT_SIG", 3, 1.0, [("J1", "1"), ("C3", "1")]),
                NetSpec("GND", 2, 1.0, [("U1", "E5"), ("C1", "2"), ("C2", "2"), ("C3", "2")]),
            ],
            gap_nm=250_000, copper_gap_nm=150_000,
        )
        flipped = _select_under_courtyard_opposite_face(spec)
        self.assertEqual(flipped, ["C1"])

    def test_lpddr4_channel_and_dmi_byte_lane_discovery(self) -> None:
        nets = [f"DQ0{i}_A" for i in range(8)] + ["DMI_0A", "GND", "+1V1"]
        eb = SimpleNamespace(
            net_ids={n: i + 1 for i, n in enumerate(nets)},
            net_pads={n: ["U3.1", "J9.1"] for n in nets},
        )
        groups = discover_single_ended_match_groups(eb)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0].group_id, "se_sdram_byte_DQ_B0_A")
        self.assertEqual(len(groups[0].nets), 9)
        self.assertIn("DMI_0A", groups[0].nets)

    def test_opp_array_via_escape_reserves_interior_balls_only(self) -> None:
        # 5x5 BGA at 0.80 mm pitch -> 9 interior connected balls (rows 1..3, cols 1..3), 16 perimeter balls
        pads = []
        for r in range(5):
            for c in range(5):
                pads.append(_pad(f"P{r}_{c}", "+1V2", 10.0 + c * 0.8, 10.0 + r * 0.8, 0.18))
        edge = _rect_nm(0, 0, 30, 30)
        obs = _opp_array_via_escape_obstacles("U30", pads, "B", edge)
        self.assertEqual(len(obs), 9)
        self.assertTrue(all(o.kind == "via_escape" and o.face == "B" for o in obs))


if __name__ == "__main__":
    unittest.main()
