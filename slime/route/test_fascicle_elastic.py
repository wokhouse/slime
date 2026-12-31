"""Unit tests for Paradigm 4 Slice 2 (Vascular-Fascicle Physarum) & Slice 3 (Elastic LP + Rounded-Arc Squigglies)."""
from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from slime.route.diffpairs import PairHop, classify_bus_protocol, group_fascicles
from slime.route.elastic import (
    arc_length_mm,
    build_coupled_arc_wave,
    effective_net_length_mm,
    legalize_fascicle_corridor,
    tune_fascicle_bus_lengths,
)
from slime.route.physarum import PhysarumGuide, infer_board_net_currents
from slime.route.test_diffpairs import _board, _pad


class TestFascicleAndElastic(unittest.TestCase):
    def test_protocol_match_group_gate(self) -> None:
        self.assertEqual(classify_bus_protocol(["CAM1_CSI_D0_P", "CAM1_CSI_D0_N"])[:2], ("mipi", True))
        self.assertEqual(classify_bus_protocol(["LVDS_CLK_P", "LVDS_CLK_N"])[:2], ("lvds", True))
        self.assertEqual(classify_bus_protocol(["DDR_DQS0_t", "DDR_DQS0_c"])[:2], ("ddr", True))
        # Embedded-clock serial links MUST NOT get inter-pair squigglies!
        self.assertEqual(classify_bus_protocol(["PCIE_TX0_P", "PCIE_TX0_N"])[:2], ("serial", False))
        self.assertEqual(classify_bus_protocol(["TRD0_P", "TRD0_N"])[:2], ("serial", False))
        self.assertEqual(classify_bus_protocol(["USB_D+", "USB_D-"])[:2], ("serial", False))

    def test_fascicle_grouping_and_physarum_super_commodity_slot_bias(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pads = {
                "J1.1": _pad("J1.1", "J1", "1", "CSI_D0_P", 1, 5.0, 10.0),
                "J1.2": _pad("J1.2", "J1", "2", "CSI_D0_N", 2, 5.0, 10.4),
                "J1.3": _pad("J1.3", "J1", "3", "CSI_D1_P", 3, 5.0, 12.0),
                "J1.4": _pad("J1.4", "J1", "4", "CSI_D1_N", 4, 5.0, 12.4),
                "U1.1": _pad("U1.1", "U1", "1", "CSI_D0_P", 1, 30.0, 10.0),
                "U1.2": _pad("U1.2", "U1", "2", "CSI_D0_N", 2, 30.0, 10.4),
                "U1.3": _pad("U1.3", "U1", "3", "CSI_D1_P", 3, 30.0, 12.0),
                "U1.4": _pad("U1.4", "U1", "4", "CSI_D1_N", 4, 30.0, 12.4),
            }
            eb = _board(
                Path(td),
                pads,
                {"CSI_D0_P": 1, "CSI_D0_N": 2, "CSI_D1_P": 3, "CSI_D1_N": 4},
                {
                    "CSI_D0_P": ["J1.1", "U1.1"], "CSI_D0_N": ["J1.2", "U1.2"],
                    "CSI_D1_P": ["J1.3", "U1.3"], "CSI_D1_N": ["J1.4", "U1.4"],
                },
            )
            h0 = PairHop("dp0", "CSI_D0_P|CSI_D0_N", "CSI_D0_P", "CSI_D0_N", "J1.1", "J1.2", "U1.1", "U1.2", 0.15, 0.15, 0.20, 450, "high_speed", "test")
            h1 = PairHop("dp1", "CSI_D1_P|CSI_D1_N", "CSI_D1_P", "CSI_D1_N", "J1.3", "J1.4", "U1.3", "U1.4", 0.15, 0.15, 0.20, 450, "high_speed", "test")
            fascs = group_fascicles(eb, [h1, h0])  # scrambled input order
            self.assertEqual(len(fascs), 1)
            f = fascs[0]
            self.assertTrue(f.inter_match)
            self.assertEqual(f.protocol_family, "mipi")
            self.assertEqual(len(f.hops), 2)

            # Super-commodity collapses 4 nets (2 pairs) into ONE balanced Kirchhoff commodity!
            cur = infer_board_net_currents(eb, diff_pair_hops=[h0, h1], fascicles=fascs)
            self.assertIn(f.fascicle_id, cur)
            self.assertEqual(len(cur), 1)
            self.assertAlmostEqual(sum(v for _, v in cur[f.fascicle_id]), 0.0, places=9)

            # Verify slot bias shifts the arterial peak laterally for lane 0 vs lane 1!
            nx, ny = 40, 30
            vein = np.zeros((3, ny, nx), dtype=np.float32)
            vein[0, 15, :] = 1.0
            guide = PhysarumGuide(
                x0_mm=0.0, y0_mm=0.0, pitch_mm=1.0, nx=nx, ny=ny, n_layers=3,
                total_vein=vein, net_flow={f.fascicle_id: vein}, runtime_ms=1.0, n_nodes=100, backend="scipy",
            )
            b0 = guide.build_fascicle_slot_bias(eb, f.fascicle_id, 0, 2, 2.0, (0.0, 1.0)).reshape(3, eb.H, eb.W)
            b1 = guide.build_fascicle_slot_bias(eb, f.fascicle_id, 1, 2, 2.0, (0.0, 1.0)).reshape(3, eb.H, eb.W)
            # Lane 0 trough sits lower in y (~14 mm) while Lane 1 trough sits higher in y (~16 mm)
            y0_min = int(np.argmin(b0[0, :, 200]))
            y1_min = int(np.argmin(b1[0, :, 200]))
            self.assertLess(y0_min, y1_min)

    def test_alternating_coupled_arc_wave_exact_zero_pn_skew(self) -> None:
        # 2 alternating coupled rounded 90-deg arc waves (+1 then -1) must cancel P/N arc length to 0.000 mm!
        tr1, ar1, c1, ex1 = build_coupled_arc_wave(
            (5.0, 15.0), 1.0, 0.0, 0.0, 1.0,
            side=1.0, amp_mm=1.20, r_mid_mm=0.35, half_off_mm=0.15,
            p_net="P", n_net="N", lay_idx=0, width_mm=0.15,
        )
        tr2, ar2, _c2, ex2 = build_coupled_arc_wave(
            c1, 1.0, 0.0, 0.0, 1.0,
            side=-1.0, amp_mm=1.20, r_mid_mm=0.35, half_off_mm=0.15,
            p_net="P", n_net="N", lay_idx=0, width_mm=0.15,
        )
        lp = effective_net_length_mm("P", tr1 + tr2, ar1 + ar2, [])
        ln = effective_net_length_mm("N", tr1 + tr2, ar1 + ar2, [])
        self.assertAlmostEqual(lp, ln, places=4)
        self.assertGreater(ex1 + ex2, 1.5)
        self.assertAlmostEqual(arc_length_mm((0.0, 0.0), (math.sqrt(0.5), 1.0 - math.sqrt(0.5)), (1.0, 1.0)), math.pi * 0.5, places=4)

    def test_elastic_corridor_lp_and_protocol_gated_bus_squigglies(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pads = {
                "J1.1": _pad("J1.1", "J1", "1", "CSI_D0_P", 1, 4.0, 10.15),
                "J1.2": _pad("J1.2", "J1", "2", "CSI_D0_N", 2, 4.0, 9.85),
                "J1.3": _pad("J1.3", "J1", "3", "CSI_D1_P", 3, 4.0, 11.15),
                "J1.4": _pad("J1.4", "J1", "4", "CSI_D1_N", 4, 4.0, 10.85),
                "U1.1": _pad("U1.1", "U1", "1", "CSI_D0_P", 1, 24.0, 10.15),
                "U1.2": _pad("U1.2", "U1", "2", "CSI_D0_N", 2, 24.0, 9.85),
                "U1.3": _pad("U1.3", "U1", "3", "CSI_D1_P", 3, 28.0, 11.15),
                "U1.4": _pad("U1.4", "U1", "4", "CSI_D1_N", 4, 28.0, 10.85),
            }
            eb = _board(
                Path(td),
                pads,
                {"CSI_D0_P": 1, "CSI_D0_N": 2, "CSI_D1_P": 3, "CSI_D1_N": 4},
                {
                    "CSI_D0_P": ["J1.1", "U1.1"], "CSI_D0_N": ["J1.2", "U1.2"],
                    "CSI_D1_P": ["J1.3", "U1.3"], "CSI_D1_N": ["J1.4", "U1.4"],
                },
            )
            h0 = PairHop("dp0", "CSI_D0_P|CSI_D0_N", "CSI_D0_P", "CSI_D0_N", "J1.1", "J1.2", "U1.1", "U1.2", 0.15, 0.15, 0.20, 450, "high_speed", "test")
            h1 = PairHop("dp1", "CSI_D1_P|CSI_D1_N", "CSI_D1_P", "CSI_D1_N", "J1.3", "J1.4", "U1.3", "U1.4", 0.15, 0.15, 0.20, 450, "high_speed", "test")
            fascs = group_fascicles(eb, [h0, h1])
            # D0 is 20 mm, D1 is 24 mm (4 mm spread!), spaced 1.0 mm apart
            tracks = [
                ("CSI_D0_P", 0, 0.15, (4.0, 10.15), (24.0, 10.15)),
                ("CSI_D0_N", 0, 0.15, (4.0, 9.85), (24.0, 9.85)),
                ("CSI_D1_P", 0, 0.15, (4.0, 11.15), (28.0, 11.15)),
                ("CSI_D1_N", 0, 0.15, (4.0, 10.85), (28.0, 10.85)),
            ]
            # 1. Elastic HiGHS corridor LP with REAL ExactViaChecker (regression test for self-collision fix!)
            from slime.route.components import ExactViaChecker
            real_checker = ExactViaChecker.from_copper(eb, tracks, [])
            shifted, el_st = legalize_fascicle_corridor(eb, fascs, tracks, [], exact_checker=real_checker)
            self.assertGreaterEqual(el_st["lanes_shifted"], 1)

            # 2. Protocol-gated bus matching emits concentric rounded-arc squigglies on shorter lane D0
            tuned_tr, tuned_ar, bus_st = tune_fascicle_bus_lengths(eb, fascs, tracks, [], [])
            self.assertGreaterEqual(bus_st["waves_added"], 2)
            self.assertGreater(len(tuned_ar), 0)
            l0_p = effective_net_length_mm("CSI_D0_P", tuned_tr, tuned_ar, [])
            l0_n = effective_net_length_mm("CSI_D0_N", tuned_tr, tuned_ar, [])
            l1_p = effective_net_length_mm("CSI_D1_P", tuned_tr, tuned_ar, [])
            self.assertAlmostEqual(l0_p, l0_n, places=3)  # exact coupled balance!
            self.assertLess(abs(l1_p - l0_p), 0.5)        # 4.0 mm spread collapsed!

    def test_organ_capsule_all_layer_resist_and_murray_taper_and_se_bus_match(self) -> None:
        import shapely as sh
        from slime.route.elastic import discover_single_ended_match_groups, tune_single_ended_bus_lengths
        from slime.route.physarum import LAYER_PLANE_DEDICATED, _apply_organ_capsule_resist
        from slime.route.widen import _compute_murray_branch_scales

        # 1. Organ capsule applies graded resistance ramp on BOTH outer AND inner signal layers (not 1.0!)
        resist = np.ones((4, 30, 40), dtype=np.float32)
        hull = sh.box(10.0, 10.0, 20.0, 20.0)
        _apply_organ_capsule_resist(resist, 0.0, 0.0, 1.0, 40, 30, 4, [("U1", False, hull)], layer_roles=[0, LAYER_PLANE_DEDICATED, 0, 0])
        self.assertGreater(float(resist[0, 15, 15]), 3.5)   # outer mounting face
        self.assertEqual(float(resist[1, 15, 15]), 1.0)     # dedicated plane untouched
        self.assertGreater(float(resist[2, 15, 15]), 2.2)   # inner signal layer ramped (no under-tunneling!)
        self.assertLess(float(resist[2, 10, 15]), float(resist[2, 15, 15]))  # perimeter rim < center core!

        # 2. Single-ended SDRAM byte-lane auto-discovery + rounded-arc bus matching + Murray's-Law tapering
        with tempfile.TemporaryDirectory() as td:
            pads = {}
            net_ids = {}
            net_pads = {}
            tracks = []
            for bit in range(4):
                nm = f"/SODIMM/D0.D{bit}"
                nid = bit + 1
                y = 6.0 + bit * 3.0
                x_end = 26.0 if bit == 3 else 20.0
                pads[f"J1.{bit+1}"] = _pad(f"J1.{bit+1}", "J1", str(bit + 1), nm, nid, 4.0, y)
                pads[f"U1.{bit+1}"] = _pad(f"U1.{bit+1}", "U1", str(bit + 1), nm, nid, x_end, y)
                net_ids[nm] = nid
                net_pads[nm] = [f"J1.{bit+1}", f"U1.{bit+1}"]
                tracks.append((nm, 0, 0.15, (4.0, y), (x_end, y)))
            # Add a 4-load power tree for Murray's-Law tapering check
            pads["J2.1"] = _pad("J2.1", "J2", "1", "+5V", 10, 4.0, 24.0)
            pads["U2.1"] = _pad("U2.1", "U2", "1", "+5V", 10, 16.0, 24.0)
            pads["U3.1"] = _pad("U3.1", "U3", "1", "+5V", 10, 24.0, 22.0)
            pads["U4.1"] = _pad("U4.1", "U4", "1", "+5V", 10, 24.0, 26.0)
            net_ids["+5V"] = 10
            net_pads["+5V"] = ["J2.1", "U2.1", "U3.1", "U4.1"]
            pwr_tracks = [
                ("+5V", 0, 0.20, (4.0, 24.0), (16.0, 24.0)),   # trunk carrying 3 loads
                ("+5V", 0, 0.20, (16.0, 24.0), (24.0, 22.0)),  # leaf carrying 1 load
                ("+5V", 0, 0.20, (16.0, 24.0), (24.0, 26.0)),  # leaf carrying 1 load
            ]
            eb = _board(Path(td), pads, net_ids, net_pads)

            groups = discover_single_ended_match_groups(eb)
            self.assertEqual(len(groups), 1)
            self.assertEqual(groups[0].family, "sdram_byte")
            se_tr, se_ar, se_st = tune_single_ended_bus_lengths(eb, groups, tracks, [], [])
            self.assertGreaterEqual(se_st["se_waves_added"], 3)
            self.assertGreater(len(se_ar), 0)

            scales = _compute_murray_branch_scales(eb, pwr_tracks, [], {"+5V"})
            self.assertAlmostEqual(scales[0], 1.0, places=3)   # full-width trunk
            self.assertLess(scales[1], 0.80)                   # tapered leaf stem!
            self.assertLess(scales[2], 0.80)


if __name__ == "__main__":
    unittest.main()
