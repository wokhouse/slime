"""Unit tests for Milestone 1 differential-pair discovery, ribbon splitting, phase tuning, and Ribbon-Physarum."""
from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import shapely as sh

from slime.nets import diff_pair_key, find_diff_pairs, is_high_speed_diff_stem, signal_basename
from slime.route.diffpairs import (
    PairHop,
    discover_diff_pairs,
    poses_to_pair_copper,
    route_diff_pair_poses,
    tune_diff_pair_skew,
)
from slime.route.extract import ExtractedBoard, PadInfo
from slime.route.physarum import infer_board_net_currents
from slime.route.straighten import audit_octilinear_angles


def _pad(key: str, ref: str, num: str, net: str, nid: int, x: float, y: float, layers=(0,)) -> PadInfo:
    return PadInfo(
        key=key,
        ref=ref,
        num=num,
        net=net,
        net_id=nid,
        xy_mm=(x, y),
        layers=list(layers),
        is_pth=False,
        cu_polys={li: sh.box(x - 0.12, y - 0.12, x + 0.12, y + 0.12) for li in layers},
        drill_poly=None,
        clearance_mm=0.125,
    )


def _board(tmp_dir: Path, pads: dict[str, PadInfo], net_ids: dict[str, int], net_pads: dict[str, list[str]]) -> ExtractedBoard:
    return ExtractedBoard(
        pcb_path=tmp_dir / "dp.kicad_pcb",
        copper_count=4,
        route_layers=["F.Cu", "In2.Cu", "B.Cu"],
        route_layer_ids=[0, 2, 31],
        plane_nets={"GND": ["In1.Cu"]},
        pour_nets={"GND"},
        pour_layers={"GND": {"F.Cu", "B.Cu"}},
        pour_polys={},
        step_um=100,
        clearance_um=125,
        width_um=[120, 210, 300, 450, 700],
        via_od_um=400,
        via_drill_um=200,
        hole_clr_um=200,
        hole_to_hole_um=250,
        edge_clr_um=300,
        board_poly=sh.box(0.0, 0.0, 40.0, 30.0),
        x0_mm=0.0,
        y0_mm=0.0,
        W=400,
        H=300,
        static=np.zeros((6, 3, 300, 400), dtype=np.int16),
        pads=pads,
        net_ids=net_ids,
        id_to_net={v: k for k, v in net_ids.items()},
        net_pads=net_pads,
        pin_nodes={k: (0, []) for k in pads},
        pin_node_fallbacks=[],
        keep_tracks={0: [], 1: [], 2: []},
        keep_vias=[],
        holes=[],
        via_exclude_extra=[],
    )


class TestDiffPairs(unittest.TestCase):
    def test_nets_suffix_isolation_slash_and_denylist(self) -> None:
        self.assertEqual(signal_basename("Net-(U12-GPIO19{slash}U1RTS{slash}USB_D-)"), "USB_D-")
        pairs = find_diff_pairs([
            "CLK+", "CLK_N",
            "DDR_CK_t", "DDR_CK_c",
            "Net-(U12-GPIO20{slash}USB_D+)", "Net-(U12-GPIO19{slash}USB_D-)",
            "VSENSE_P", "VSENSE_N",
            "XTAL_P", "XTAL_N",
            "REFP", "REFN",
            "VBAT+", "VBAT-",
        ])
        self.assertIn(("DDR_CK_t", "DDR_CK_c"), pairs)
        self.assertIn(("Net-(U12-GPIO20{slash}USB_D+)", "Net-(U12-GPIO19{slash}USB_D-)"), pairs)
        flat = {n for pair in pairs for n in pair}
        self.assertNotIn("CLK+", flat)
        self.assertNotIn("VSENSE_P", flat)
        self.assertNotIn("XTAL_P", flat)
        self.assertNotIn("VBAT+", flat)
        self.assertIsNone(diff_pair_key("VSENSE_P"))
        self.assertTrue(is_high_speed_diff_stem("MIPI_CSI0_D0_P"))
        self.assertFalse(is_high_speed_diff_stem("RS485+"))

    def test_discover_rejects_cross_cap_and_clamps_stale_width(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pads = {
                "U1.1": _pad("U1.1", "U1", "1", "USB_D+", 1, 5.0, 10.0),
                "U1.2": _pad("U1.2", "U1", "2", "USB_D-", 2, 5.0, 10.5),
                "J1.1": _pad("J1.1", "J1", "1", "USB_D+", 1, 25.0, 10.0),
                "J1.2": _pad("J1.2", "J1", "2", "USB_D-", 2, 25.0, 10.5),
                # Charge pump capacitor bridging CP+/CP- directly
                "C9.1": _pad("C9.1", "C9", "1", "CP+", 3, 10.0, 20.0),
                "C9.2": _pad("C9.2", "C9", "2", "CP-", 4, 10.5, 20.0),
                "U2.1": _pad("U2.1", "U2", "1", "CP+", 3, 20.0, 20.0),
                "U2.2": _pad("U2.2", "U2", "2", "CP-", 4, 20.5, 20.0),
            }
            eb = _board(
                Path(td),
                pads,
                {"USB_D+": 1, "USB_D-": 2, "CP+": 3, "CP-": 4},
                {"USB_D+": ["U1.1", "J1.1"], "USB_D-": ["U1.2", "J1.2"], "CP+": ["C9.1", "U2.1"], "CP-": ["C9.2", "U2.2"]},
            )
            eb.net_classes = {"USB_D+": {"USB_90"}, "USB_D-": {"USB_90"}}
            # Stale oversized 0.90 mm width on 0.50 mm pitch must be clamped safely!
            res = discover_diff_pairs(eb, pro_class_specs={"USB_90": {"diff_pair_width": 0.90, "diff_pair_gap": 0.15}})
            self.assertEqual(len(res.hops), 1)
            self.assertEqual(res.hops[0].p_net, "USB_D+")
            self.assertLessEqual(res.hops[0].width_mm, 0.35)
            rej = [d for d in res.decisions if d["status"] == "rejected"]
            self.assertTrue(any("cross_capacitor:C9" in d["reason"] for d in rej))

    def test_pair_pose_c_kernel_native_ktwist_and_multipad_trunk(self) -> None:
        from slime.route.kernel import KernelHandle

        with tempfile.TemporaryDirectory() as td:
            # Start: P above N (y=15.20 vs 14.80 on F.Cu); End: flipped P below N (y=14.80 vs 15.20 on In2.Cu)
            # Plus an extra 3rd ESD tap pad on MIPI_P/MIPI_N to verify multi-pad trunk routing (no multi_pad_tap drop!)
            pads = {
                "U1.1": _pad("U1.1", "U1", "1", "MIPI_P", 1, 4.0, 15.20, layers=(0,)),
                "U1.2": _pad("U1.2", "U1", "2", "MIPI_N", 2, 4.0, 14.80, layers=(0,)),
                "J1.1": _pad("J1.1", "J1", "1", "MIPI_P", 1, 30.0, 14.80, layers=(1,)),
                "J1.2": _pad("J1.2", "J1", "2", "MIPI_N", 2, 30.0, 15.20, layers=(1,)),
                "D1.1": _pad("D1.1", "D1", "1", "MIPI_P", 1, 18.0, 22.0, layers=(0,)),
                "D1.2": _pad("D1.2", "D1", "2", "MIPI_N", 2, 18.5, 22.0, layers=(0,)),
            }
            eb = _board(
                Path(td),
                pads,
                {"MIPI_P": 1, "MIPI_N": 2},
                {"MIPI_P": ["U1.1", "J1.1", "D1.1"], "MIPI_N": ["U1.2", "J1.2", "D1.2"]},
            )
            hop = PairHop(
                hop_id="dp_0", pair_id="MIPI_P|MIPI_N", p_net="MIPI_P", n_net="MIPI_N",
                p_pad_a="U1.1", n_pad_a="U1.2", p_pad_b="J1.1", n_pad_b="J1.2",
                width_mm=0.15, gap_mm=0.15, via_gap_mm=0.20, ribbon_w_um=450,
                priority="high_speed", source="test",
            )
            # 1. Verify C kernel directly solves native kTwist across layers with 0 non-oct segments
            with KernelHandle(eb.W, eb.H, 3, eb.step_um, eb.clearance_um, eb.width_um, eb.via_od_um, 150, eb.static, via_drill_um=eb.via_drill_um, hole_to_hole_um=eb.hole_to_hole_um) as kh:
                poses = kh.route_pair_pose(
                    1, 2, 1, 150, 350,
                    starts=[(0, 50, 150, 0, 0)],
                    targets=[(1, 290, 150, 0, 1)],
                    layer_mask=7, present=1.0, layer_costs=[0.0, 0.05, 0.1], via_cost=12.0,
                )
            self.assertIsNotNone(poses)
            assert poses is not None
            self.assertIn(5, poses[:, 5].tolist())  # native DP_MOVE_TWIST!
            dec = poses_to_pair_copper(eb, hop, poses, 0.35)
            self.assertIsNotNone(dec)
            assert dec is not None
            tracks, vias, _, _ = dec
            self.assertEqual(len(vias), 2)
            non_oct, _ = audit_octilinear_angles(tracks)
            self.assertEqual(non_oct, 0)

            # 2. Verify full route_diff_pair_poses routes clean 2-pin trunk via C pose kernel + kTwist
            eb2 = _board(
                Path(td),
                {k: v for k, v in pads.items() if not k.startswith("D1.")},
                {"MIPI_P": 1, "MIPI_N": 2},
                {"MIPI_P": ["U1.1", "J1.1"], "MIPI_N": ["U1.2", "J1.2"]},
            )
            tr, vi, comp, part, coupled_hops, logs = route_diff_pair_poses(
                eb2, [hop], lcosts=[0.0, 0.05, 0.1], via_cost=14.0,
            )
            self.assertEqual(len(coupled_hops), 1)
            self.assertEqual(comp, {"MIPI_P", "MIPI_N"})
            self.assertEqual(part, set())
            self.assertGreater(len(tr), 4)
            self.assertEqual(len(vi), 2)
            self.assertEqual(logs[0]["status"], "coupled_direct")

    def test_tune_diff_pair_skew_reduces_skew_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pads = {
                "U1.1": _pad("U1.1", "U1", "1", "DP", 1, 4.0, 15.2),
                "U1.2": _pad("U1.2", "U1", "2", "DN", 2, 4.0, 14.8),
                "J1.1": _pad("J1.1", "J1", "1", "DP", 1, 24.0, 15.2),
                "J1.2": _pad("J1.2", "J1", "2", "DN", 2, 24.0, 14.8),
            }
            eb = _board(Path(td), pads, {"DP": 1, "DN": 2}, {"DP": ["U1.1", "J1.1"], "DN": ["U1.2", "J1.2"]})
            hop = PairHop(
                hop_id="dp_0", pair_id="DP|DN", p_net="DP", n_net="DN",
                p_pad_a="U1.1", n_pad_a="U1.2", p_pad_b="J1.1", n_pad_b="J1.2",
                width_mm=0.15, gap_mm=0.15, via_gap_mm=0.20, ribbon_w_um=450,
                priority="high_speed", source="test", skew_max_mm=0.10,
            )
            # DN is 0.45 mm shorter than DP
            tracks = [
                ("DP", 0, 0.15, (4.0, 15.2), (24.45, 15.2)),
                ("DN", 0, 0.15, (4.0, 14.8), (24.0, 14.8)),
            ]
            tuned, stats = tune_diff_pair_skew(eb, [hop], tracks, [])
            self.assertGreaterEqual(stats["bumps_added"], 1)
            lp = sum(math.hypot(v[0] - u[0], v[1] - u[1]) for nn, _, _, u, v in tuned if nn == "DP")
            ln = sum(math.hypot(v[0] - u[0], v[1] - u[1]) for nn, _, _, u, v in tuned if nn == "DN")
            self.assertLess(abs(lp - ln), 0.15)
            non_oct, _ = audit_octilinear_angles(tuned)
            self.assertEqual(non_oct, 0)

    def test_ribbon_physarum_collapses_pair_to_one_commodity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pads = {
                "U1.1": _pad("U1.1", "U1", "1", "DP", 1, 5.0, 10.0),
                "U1.2": _pad("U1.2", "U1", "2", "DN", 2, 5.0, 10.5),
                "J1.1": _pad("J1.1", "J1", "1", "DP", 1, 25.0, 10.0),
                "J1.2": _pad("J1.2", "J1", "2", "DN", 2, 25.0, 10.5),
                "U1.3": _pad("U1.3", "U1", "3", "SIG", 3, 5.0, 15.0),
                "J1.3": _pad("J1.3", "J1", "3", "SIG", 3, 25.0, 15.0),
            }
            eb = _board(
                Path(td),
                pads,
                {"DP": 1, "DN": 2, "SIG": 3},
                {"DP": ["U1.1", "J1.1"], "DN": ["U1.2", "J1.2"], "SIG": ["U1.3", "J1.3"]},
            )
            hop = PairHop(
                hop_id="dp_0", pair_id="DP|DN", p_net="DP", n_net="DN",
                p_pad_a="U1.1", n_pad_a="U1.2", p_pad_b="J1.1", n_pad_b="J1.2",
                width_mm=0.15, gap_mm=0.15, via_gap_mm=0.20, ribbon_w_um=450,
                priority="high_speed", source="test",
            )
            cur = infer_board_net_currents(eb, diff_pair_hops=[hop])
            self.assertIn("DP|DN", cur)
            self.assertNotIn("DP", cur)
            self.assertNotIn("DN", cur)
            self.assertIn("SIG", cur)
            self.assertAlmostEqual(sum(v for _, v in cur["DP|DN"]), 0.0, places=9)


if __name__ == "__main__":
    unittest.main()
