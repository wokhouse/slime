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

    def test_organ_capsule_all_layer_resist_and_se_bus_match_and_ot_convex_dispersion(self) -> None:
        import shapely as sh
        from slime.route.elastic import discover_single_ended_match_groups, tune_single_ended_bus_lengths
        from slime.route.physarum import (
            LAYER_PLANE_DEDICATED,
            _apply_organ_capsule_resist,
            _solve_physarum_scipy,
            build_slime_plan,
        )

        # 1. Organ capsule applies graded resistance ramp on BOTH outer AND inner signal layers (not 1.0!)
        resist = np.ones((4, 30, 40), dtype=np.float32)
        hull = sh.box(10.0, 10.0, 20.0, 20.0)
        _apply_organ_capsule_resist(resist, 0.0, 0.0, 1.0, 40, 30, 4, [("U1", False, hull)], layer_roles=[0, LAYER_PLANE_DEDICATED, 0, 0])
        self.assertGreater(float(resist[0, 15, 15]), 3.5)   # outer mounting face
        self.assertEqual(float(resist[1, 15, 15]), 1.0)     # dedicated plane untouched
        self.assertGreater(float(resist[2, 15, 15]), 2.2)   # inner signal layer ramped (no under-tunneling!)
        self.assertLess(float(resist[2, 10, 15]), float(resist[2, 15, 15]))  # perimeter rim < center core!

        # 2. Numerical OT verification (Lonardi/Facca 2021): convex gamma=0.80 disperses 2 commodities
        # more broadly than concave gamma=1.30 on a shared grid (higher active-cell support / lower concentration)
        nx_t, ny_t = 16, 12
        valid_t = np.ones((2, ny_t, nx_t), dtype=np.uint8)
        resist_t = np.ones((2, ny_t, nx_t), dtype=np.float32)
        resist_t[1] = 1.4
        src_t = np.zeros((2, 2, ny_t, nx_t), dtype=np.float32)
        src_t[0, 0, 4, 2] = 0.20; src_t[0, 0, 4, 13] = -0.20
        src_t[1, 0, 7, 2] = 0.20; src_t[1, 0, 7, 13] = -0.20
        _tot_cvx, flw_cvx, _ = _solve_physarum_scipy(nx_t, ny_t, 2, 1.0, 14, 0.80, 0.45, 2.0, valid_t, resist_t, src_t)
        _tot_cnc, flw_cnc, _ = _solve_physarum_scipy(nx_t, ny_t, 2, 1.0, 14, 1.30, 0.45, 2.0, valid_t, resist_t, src_t)
        # Convex OT disperses flux over wider support than concave branching
        self.assertGreater(float((flw_cvx[0, 0] > 0.15).sum()), float((flw_cnc[0, 0] > 0.15).sum()))

        # 3. Single-ended SDRAM byte-lane auto-discovery + rounded-arc bus matching + SlimePlan flux width tapering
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
            eb = _board(Path(td), pads, net_ids, net_pads)

            groups = discover_single_ended_match_groups(eb)
            self.assertEqual(len(groups), 1)
            self.assertEqual(groups[0].family, "sdram_byte")
            se_tr, se_ar, se_st = tune_single_ended_bus_lengths(eb, groups, tracks, [], [])
            self.assertGreaterEqual(se_st["se_waves_added"], 3)
            self.assertGreater(len(se_ar), 0)

            # Verify SlimePlan.flow_width_scale tapers trunk (1.0) > leaf (< 0.80) directly from Physarum flux!
            f_pwr = np.zeros((3, 30, 40), dtype=np.float32)
            f_pwr[0, 24, 4:16] = 1.0   # main trunk
            f_pwr[0, 22, 16:25] = 0.30  # leaf branch
            g_p = PhysarumGuide(0.0, 0.0, 1.0, 40, 30, 3, f_pwr, {"+5V": f_pwr}, 1.0, 100, backend="scipy")
            sp_p = build_slime_plan(eb, g_p)
            sc_trunk = sp_p.flow_width_scale("+5V", 0, 10.0, 24.5)
            sc_leaf = sp_p.flow_width_scale("+5V", 0, 20.0, 22.5)
            self.assertIsNotNone(sc_trunk)
            self.assertIsNotNone(sc_leaf)
            assert sc_trunk is not None and sc_leaf is not None
            self.assertAlmostEqual(sc_trunk, 1.0, places=2)
            self.assertLess(sc_leaf, 0.75)

    def test_slime_plan_windowed_corridor_and_disjoint_fascicle_layers(self) -> None:
        from slime.route.kernel import KernelHandle
        from slime.route.physarum import build_slime_plan

        with tempfile.TemporaryDirectory() as td:
            pads = {
                "J1.1": _pad("J1.1", "J1", "1", "DSI_D0_P", 1, 5.0, 10.0),
                "J1.2": _pad("J1.2", "J1", "2", "DSI_D0_N", 2, 5.0, 10.4),
                "J1.3": _pad("J1.3", "J1", "3", "DSI_D1_P", 3, 5.0, 11.4),
                "J1.4": _pad("J1.4", "J1", "4", "DSI_D1_N", 4, 5.0, 11.8),
                "U1.1": _pad("U1.1", "U1", "1", "DSI_D0_P", 1, 18.0, 10.0),
                "U1.2": _pad("U1.2", "U1", "2", "DSI_D0_N", 2, 18.0, 10.4),
                "U1.3": _pad("U1.3", "U1", "3", "DSI_D1_P", 3, 18.0, 11.4),
                "U1.4": _pad("U1.4", "U1", "4", "DSI_D1_N", 4, 18.0, 11.8),
                "U1.5": _pad("U1.5", "U1", "5", "LVDS_D0_P", 5, 22.0, 10.0),
                "U1.6": _pad("U1.6", "U1", "6", "LVDS_D0_N", 6, 22.0, 10.4),
                "U1.7": _pad("U1.7", "U1", "7", "LVDS_D1_P", 7, 22.0, 11.4),
                "U1.8": _pad("U1.8", "U1", "8", "LVDS_D1_N", 8, 22.0, 11.8),
                "J2.1": _pad("J2.1", "J2", "1", "LVDS_D0_P", 5, 35.0, 10.0),
                "J2.2": _pad("J2.2", "J2", "2", "LVDS_D0_N", 6, 35.0, 10.4),
                "J2.3": _pad("J2.3", "J2", "3", "LVDS_D1_P", 7, 35.0, 11.4),
                "J2.4": _pad("J2.4", "J2", "4", "LVDS_D1_N", 8, 35.0, 11.8),
            }
            net_ids = {f"DSI_D{i}_{s}": 1 + 2 * i + (0 if s == "P" else 1) for i in (0, 1) for s in ("P", "N")}
            net_ids.update({f"LVDS_D{i}_{s}": 5 + 2 * i + (0 if s == "P" else 1) for i in (0, 1) for s in ("P", "N")})
            net_pads = {
                "DSI_D0_P": ["J1.1", "U1.1"], "DSI_D0_N": ["J1.2", "U1.2"],
                "DSI_D1_P": ["J1.3", "U1.3"], "DSI_D1_N": ["J1.4", "U1.4"],
                "LVDS_D0_P": ["U1.5", "J2.1"], "LVDS_D0_N": ["U1.6", "J2.2"],
                "LVDS_D1_P": ["U1.7", "J2.3"], "LVDS_D1_N": ["U1.8", "J2.4"],
            }
            eb = _board(Path(td), pads, net_ids, net_pads)
            hops = [
                PairHop("d0", "DSI_D0_P|DSI_D0_N", "DSI_D0_P", "DSI_D0_N", "J1.1", "J1.2", "U1.1", "U1.2", 0.15, 0.15, 0.20, 450, "high_speed", "test"),
                PairHop("d1", "DSI_D1_P|DSI_D1_N", "DSI_D1_P", "DSI_D1_N", "J1.3", "J1.4", "U1.3", "U1.4", 0.15, 0.15, 0.20, 450, "high_speed", "test"),
                PairHop("l0", "LVDS_D0_P|LVDS_D0_N", "LVDS_D0_P", "LVDS_D0_N", "U1.5", "U1.6", "J2.1", "J2.2", 0.15, 0.15, 0.20, 450, "high_speed", "test"),
                PairHop("l1", "LVDS_D1_P|LVDS_D1_N", "LVDS_D1_P", "LVDS_D1_N", "U1.7", "U1.8", "J2.3", "J2.4", 0.15, 0.15, 0.20, 450, "high_speed", "test"),
            ]
            fascs = group_fascicles(eb, hops)
            self.assertEqual(len(fascs), 2)

            nx, ny = 40, 30
            f0 = np.zeros((3, ny, nx), dtype=np.float32)
            f0[1, 10:12, 5:19] = 1.0
            f1 = np.zeros((3, ny, nx), dtype=np.float32)
            f1[1, 10:12, 22:36] = 1.0
            cap = np.ones((3, ny, nx), dtype=np.float32)
            cap[:, 9:13, 18:22] = 3.5  # organ capsule across ALL layers
            guide = PhysarumGuide(
                x0_mm=0.0, y0_mm=0.0, pitch_mm=1.0, nx=nx, ny=ny, n_layers=3,
                total_vein=np.maximum(f0, f1),
                net_flow={fascs[0].fascicle_id: f0, fascs[1].fascicle_id: f1, "DSI_D0_P": f0, "LVDS_D0_P": f1},
                runtime_ms=1.0, n_nodes=100, backend="scipy", capsule_resist=cap,
            )
            plan = build_slime_plan(eb, guide, fascicles=fascs)
            # Disjoint layer assignment gives the two competing fascicles distinct preferred transit layers!
            masks = [sp.preferred_layer_mask for sp in plan.fascicles.values()]
            self.assertNotEqual(masks[0], masks[1])
            # Windowed bias propagates capsule_resist into fine A* AND stays compact (< full board)
            corr = plan.corridors["DSI_D0_P"]
            wb = corr.tight_bbox_cells
            w_arr = plan.windowed_cost_bias(eb, "DSI_D0_P", wb)
            w_mask = plan.windowed_corridor_mask(eb, "DSI_D0_P", wb)
            self.assertEqual(w_arr.size, 3 * (wb[2] - wb[0] + 1) * (wb[3] - wb[1] + 1))
            self.assertLess(w_arr.size, 3 * eb.W * eb.H)
            self.assertIsNotNone(w_mask)
            # Flux-derived power width scale directly from SlimePlan
            sc = plan.flow_width_scale("DSI_D0_P", 1, 10.0, 10.5)
            self.assertIsNotNone(sc)
            assert sc is not None
            self.assertAlmostEqual(sc, 1.0, places=2)
            # Verify windowed C rt_route_branch_win runs cleanly inside tight bbox + soft corr_mask!
            with KernelHandle(eb.W, eb.H, 3, eb.step_um, eb.clearance_um, eb.width_um, eb.via_od_um, 150, eb.static, via_drill_um=eb.via_drill_um, hole_to_hole_um=eb.hole_to_hole_um) as kh:
                st = 100 * eb.W + 50
                tg = 100 * eb.W + 180
                p, w = kh.route_branch(
                    1, np.array([st], dtype=np.int32), tg, 0, 0, 7, 1.0, [0.0, 0.05, 0.1], 1.2, 12.0,
                    np.empty(0, dtype=np.int32), phys_cost=w_arr, bbox=wb, corr_mask=w_mask, corr_outside_pen=1.65,
                )
                self.assertGreater(len(p), 50)
                self.assertEqual(int(p[0]), tg)
                self.assertEqual(int(p[-1]), st)


if __name__ == "__main__":
    unittest.main()
