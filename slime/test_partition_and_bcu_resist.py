"""Unit tests for symmetric B.Cu IC body resistance and the 2-sided onion-cell F/B partitioner."""
from __future__ import annotations

from pathlib import Path
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import shapely as sh

from slime.model import (
    NM,
    BoardSpec,
    NetSpec,
    ObstacleSpec,
    PadSpec,
    PartSpec,
    Pose,
)
from slime.partition import (
    partition_board_spec,
)
from slime.route.extract import ExtractedBoard, PadInfo
from slime.route.physarum import (
    ViaTypeSpec,
    VIA_KIND_THROUGH,
    build_stackup_layer_specs,
    solve_physarum_2layer,
    solve_physarum_for_board_spec,
    solve_physarum_nlayer,
)


def _make_rect_part(
    ref: str,
    x_mm: float,
    y_mm: float,
    w_mm: float,
    h_mm: float,
    *,
    face: str = "F",
    fixed: bool = False,
    role: str = "ic",
    n_pads: int = 2,
    pad_nets: dict[str, str] | None = None,
) -> PartSpec:
    cx = int(x_mm * NM)
    cy = int(y_mm * NM)
    hw = w_mm * 0.5 * NM
    hh = h_mm * 0.5 * NM
    # PartSpec.court0 and PadSpec.(x0_nm, y0_nm, poly0) are in native board coordinates.
    court = sh.box(cx - hw, cy - hh, cx + hw, cy + hh)
    pads = []
    for i in range(n_pads):
        num = str(i + 1)
        net = (pad_nets or {}).get(num, "")
        px = cx + int((-hw * 0.6) + (hw * 1.2 * (i / max(1, n_pads - 1)))) if n_pads > 1 else cx
        pads.append(PadSpec(num=num, net=net, x0_nm=px, y0_nm=cy, poly0=sh.box(px - 1e5, cy - 1e5, px + 1e5, cy + 1e5)))
    return PartSpec(
        ref=ref,
        face=face,
        fixed=fixed,
        can_rotate=not fixed,
        x0_nm=cx,
        y0_nm=cy,
        ang0_deg=0.0,
        court0=court,
        pads=pads,
        is_two_pin=(n_pads == 2),
        role=role,
        fab0=court,
    )


def _make_simple_eb(route_layers: list[str], pad_layer_idx: int) -> ExtractedBoard:
    board_poly = sh.box(0.0, 0.0, 20.0, 14.0)
    pads = {
        "U1.1": PadInfo(
            key="U1.1", ref="U1", num="1", net="SIG1", net_id=1,
            xy_mm=(2.0, 7.0), layers=[pad_layer_idx], cu_polys={pad_layer_idx: sh.Point(2.0, 7.0).buffer(0.2)},
            drill_poly=None, is_pth=False, clearance_mm=0.15,
        ),
        "U2.1": PadInfo(
            key="U2.1", ref="U2", num="1", net="SIG1", net_id=1,
            xy_mm=(18.0, 7.0), layers=[pad_layer_idx], cu_polys={pad_layer_idx: sh.Point(18.0, 7.0).buffer(0.2)},
            drill_poly=None, is_pth=False, clearance_mm=0.15,
        ),
    }
    static = np.zeros((1, len(route_layers), 14, 20), dtype=np.int16)
    return ExtractedBoard(
        pcb_path=Path("/tmp/sym_bcu_test.kicad_pcb"),
        copper_count=len(route_layers),
        route_layers=route_layers,
        route_layer_ids=[i for i in range(len(route_layers))],
        plane_nets={},
        pour_nets=set(),
        board_poly=board_poly,
        step_um=1000,
        x0_mm=0.0,
        y0_mm=0.0,
        W=20,
        H=14,
        width_um=[200],
        clearance_um=150,
        via_od_um=400,
        via_drill_um=200,
        hole_clr_um=200,
        hole_to_hole_um=250,
        edge_clr_um=250,
        net_ids={"SIG1": 1},
        id_to_net={1: "SIG1"},
        pads=pads,
        net_pads={"SIG1": ["U1.1", "U2.1"]},
        static=static,
        holes=[],
        keep_tracks={},
        keep_vias=[],
        via_exclude_extra=[],
        pin_nodes={"U1.1": (0, []), "U2.1": (0, [])},
        all_copper_layers=list(route_layers),
        all_copper_layer_ids=[i for i in range(len(route_layers))],
    )


class SymmetricBackBodyResistTests(unittest.TestCase):
    def test_2layer_sets_resist_on_back_body_and_steers_around(self) -> None:
        eb = _make_simple_eb(["F.Cu", "B.Cu"], pad_layer_idx=1)
        body = sh.box(7.0, 4.0, 13.0, 10.0)
        captured: dict[str, np.ndarray] = {}

        from slime.route import physarum as ph_mod

        real_scipy = ph_mod._solve_physarum_scipy

        def _spy(*args, **kwargs):
            # arg 9 is resist
            captured["resist"] = np.array(args[9], copy=True)
            return real_scipy(*args, **kwargs)

        with patch.object(ph_mod, "_solve_physarum_scipy", side_effect=_spy):
            g_no_body = solve_physarum_2layer(eb, pitch_mm=1.0, n_iters=6, remote_url="local")
        self.assertIn("resist", captured)
        self.assertAlmostEqual(float(captured["resist"][1, 7, 10]), 1.28, places=4)

        with patch.object(ph_mod, "_solve_physarum_scipy", side_effect=_spy):
            g_back_body = solve_physarum_2layer(
                eb, fp_bodies_back=[body], pitch_mm=1.0, n_iters=6, remote_url="local"
            )
        r = captured["resist"]
        # Under B.Cu IC body, resist[1] == 3.2 and resist[0] remains 1.0
        self.assertAlmostEqual(float(r[1, 7, 10]), 3.2, places=4)
        self.assertAlmostEqual(float(r[0, 7, 10]), 1.0, places=4)
        # Outside B.Cu IC body, resist[1] stays baseline 1.28
        self.assertAlmostEqual(float(r[1, 2, 2]), 1.28, places=4)
        # Flow on B.Cu directly under the body must drop vs no-body baseline
        f_no = float(g_no_body.net_flow["SIG1"][1, 5:9, 8:12].mean())
        f_with = float(g_back_body.net_flow["SIG1"][1, 5:9, 8:12].mean())
        self.assertLess(f_with, f_no, f"expected B.Cu body resist to deflect flow: {f_with:.4f} vs {f_no:.4f}")

    def test_2layer_clears_back_body_at_back_pad_cell(self) -> None:
        eb = _make_simple_eb(["F.Cu", "B.Cu"], pad_layer_idx=1)
        # Cover pad U1.1 (2, 7) with a B.Cu body box
        body = sh.box(1.0, 5.0, 6.0, 9.0)
        captured: dict[str, np.ndarray] = {}
        from slime.route import physarum as ph_mod

        real_scipy = ph_mod._solve_physarum_scipy

        def _spy(*args, **kwargs):
            captured["resist"] = np.array(args[9], copy=True)
            return real_scipy(*args, **kwargs)

        with patch.object(ph_mod, "_solve_physarum_scipy", side_effect=_spy):
            solve_physarum_2layer(eb, fp_bodies_back=[body], pitch_mm=1.0, n_iters=2, remote_url="local")
        r = captured["resist"]
        # Pad U1.1 is at (2.0, 7.0); round(7.0 - 0.5) = 6 (banker's rounding) -> cell (iy=6, ix=2) is cleared back to 1.28.
        # Neighbor cell (iy=7, ix=4) inside the body stays 3.2.
        self.assertAlmostEqual(float(r[1, 6, 2]), 1.28, places=4)
        self.assertAlmostEqual(float(r[1, 7, 4]), 3.2, places=4)

    def test_nlayer_sets_symmetric_resist_on_front_and_back_bodies(self) -> None:
        eb = _make_simple_eb(["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"], pad_layer_idx=3)
        ls = build_stackup_layer_specs(["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"])
        vs = [ViaTypeSpec(VIA_KIND_THROUGH, 0, 3, via_len_mm=1.2, cap=0.8, cost_mul=1.0)]
        f_body = sh.box(4.0, 4.0, 7.0, 10.0)
        b_body = sh.box(12.0, 4.0, 15.0, 10.0)

        captured: dict[str, np.ndarray] = {}
        from slime.route import physarum as ph_mod

        real_nl = ph_mod._solve_physarum_nlayer_scipy

        def _spy(*args, **kwargs):
            captured["resist"] = np.array(args[9], copy=True)
            return real_nl(*args, **kwargs)

        with patch.object(ph_mod, "_solve_physarum_nlayer_scipy", side_effect=_spy):
            g = solve_physarum_nlayer(
                eb,
                layer_specs=ls,
                via_specs=vs,
                fp_bodies=[f_body],
                fp_bodies_back=[b_body],
                pitch_mm=1.0,
                n_iters=4,
                remote_url="local",
            )
        r = captured["resist"]
        self.assertEqual(r.shape[0], 4)
        self.assertAlmostEqual(float(r[0, 7, 5]), 3.2, places=4)
        self.assertAlmostEqual(float(r[3, 7, 5]), 1.0, places=4)
        self.assertAlmostEqual(float(r[3, 7, 13]), 3.2, places=4)
        self.assertAlmostEqual(float(r[0, 7, 13]), 1.0, places=4)
        # Inner layers unaffected
        self.assertAlmostEqual(float(r[1, 7, 5]), 1.0, places=4)
        self.assertAlmostEqual(float(r[2, 7, 13]), 1.0, places=4)
        self.assertIn("SIG1", g.net_flow)

    def test_board_spec_physarum_applies_bcu_body_resist_to_layer_1(self) -> None:
        edge = sh.box(0.0, 0.0, 20.0 * NM, 14.0 * NM)
        parts = {
            "U1": _make_rect_part("U1", 6.0, 7.0, 4.0, 4.0, face="F", n_pads=8, pad_nets={"1": "S1"}),
            "U2": _make_rect_part("U2", 14.0, 7.0, 4.0, 4.0, face="B", n_pads=8, pad_nets={"1": "S1"}),
            "J1": _make_rect_part("J1", 2.0, 7.0, 2.0, 3.0, face="F", fixed=True, role="connector", n_pads=6, pad_nets={"1": "S1"}),
        }
        spec = BoardSpec(
            name="bcu_spec_test",
            face="F",
            edge_poly=edge,
            allowed_poly=edge,
            parts=parts,
            obstacles=[],
            nets=[NetSpec("S1", 2, 2.0, [("J1", "1"), ("U1", "1"), ("U2", "1")])],
            gap_nm=250_000,
            copper_gap_nm=200_000,
        )
        poses = {r: Pose(p.x0_nm, p.y0_nm, p.ang0_deg) for r, p in parts.items()}
        captured: dict[str, np.ndarray] = {}
        from slime.route import physarum as ph_mod

        real_scipy = ph_mod._solve_physarum_scipy

        def _spy(*args, **kwargs):
            captured["resist"] = np.array(args[9], copy=True)
            return real_scipy(*args, **kwargs)

        with patch.object(ph_mod, "_solve_physarum_scipy", side_effect=_spy):
            solve_physarum_for_board_spec(spec, poses, pitch_mm=1.0, n_iters=2, remote_url="local")

        r = captured["resist"]
        # Grid has 1.5 mm margin around [0..20, 0..14] -> bx0=-1.5, by0=-1.5, pitch=1.0
        # U1 center (6, 7) -> ix=7, iy=8; U2 center (14, 7) -> ix=15, iy=8; J1 center (2, 7) -> ix=3, iy=8
        self.assertAlmostEqual(float(r[0, 8, 7]), 3.2, places=4)
        self.assertAlmostEqual(float(r[1, 8, 7]), 1.28, places=4)
        self.assertAlmostEqual(float(r[1, 8, 15]), 3.2, places=4)
        self.assertAlmostEqual(float(r[0, 8, 15]), 1.0, places=4)
        # J* connector stays unpenalized on both layers
        self.assertAlmostEqual(float(r[0, 8, 3]), 1.0, places=4)
        self.assertAlmostEqual(float(r[1, 8, 3]), 1.28, places=4)


class OnionPartitionerTests(unittest.TestCase):
    def _make_two_cell_board(self, *, board_w_mm: float = 20.0, board_h_mm: float = 12.0) -> BoardSpec:
        edge = sh.box(0.0, 0.0, board_w_mm * NM, board_h_mm * NM)
        # Two major IC cells with wide-rail (>20 pin) decoupling caps + one front connector + one back display anchor
        parts = {
            "J1": _make_rect_part("J1", 2.0, 6.0, 2.0, 4.0, face="F", fixed=True, role="connector", n_pads=4, pad_nets={"1": "SIG_F", "2": "GND"}),
            "DISP1": _make_rect_part("DISP1", 18.0, 6.0, 2.0, 4.0, face="B", fixed=False, role="ic", n_pads=4, pad_nets={"1": "SIG_B", "2": "GND"}),
            "U1": _make_rect_part("U1", 6.0, 6.0, 8.0, 8.0, face="F", role="ic", n_pads=8, pad_nets={"1": "SIG_F", "2": "V33", "3": "GND", "4": "LINK"}),
            "C1": _make_rect_part("C1", 6.2, 2.0, 2.0, 1.5, face="F", role="passive", n_pads=2, pad_nets={"1": "V33", "2": "GND"}),
            "U2": _make_rect_part("U2", 14.0, 6.0, 8.0, 8.0, face="F", role="ic", n_pads=8, pad_nets={"1": "SIG_B", "2": "V33", "3": "GND", "4": "LINK"}),
            "C2": _make_rect_part("C2", 13.8, 2.0, 2.0, 1.5, face="F", role="passive", n_pads=2, pad_nets={"1": "V33", "2": "GND"}),
        }
        # Dummy extra pins on V33 so it exceeds 20 pins (skipped by peel_circuit_web, caught by find_decoupling_assignments)
        v33_pins = [("U1", "2"), ("C1", "1"), ("U2", "2"), ("C2", "1")] + [(f"DUM{i}", "1") for i in range(20)]
        nets = [
            NetSpec("SIG_F", 2, 4.0, [("J1", "1"), ("U1", "1")]),
            NetSpec("SIG_B", 2, 4.0, [("DISP1", "1"), ("U2", "1")]),
            NetSpec("LINK", 3, 0.5, [("U1", "4"), ("U2", "4")]),
            NetSpec("V33", 1, 5.0, v33_pins),
            NetSpec("GND", 1, 1.0, [("J1", "2"), ("DISP1", "2"), ("U1", "3"), ("C1", "2"), ("U2", "3"), ("C2", "2")]),
        ]
        return BoardSpec(
            name="two_cell_fb",
            face="F",
            edge_poly=edge,
            allowed_poly=edge,
            parts=parts,
            obstacles=[],
            nets=nets,
            gap_nm=250_000,
            copper_gap_nm=200_000,
        )

    def test_keeps_ic_and_bypass_caps_together_and_respects_area_cap(self) -> None:
        spec = self._make_two_cell_board()
        # Total board = 240 mm^2; free per face = 232 mm^2; packing_ratio=0.40 => cap = 92.8 mm^2 per face
        # Each cell (IC 64 + cap 3 = 67 mm^2) fits on one face, but BOTH (134 mm^2) exceed 92.8 mm^2!
        res = partition_board_spec(spec, packing_ratio=0.40, anchor_weight=1.0)
        self.assertTrue(res.feasible)
        self.assertEqual(res.method, "exact")
        # Anchors pinned to their native faces (J1=F, DISP1=B)
        self.assertEqual(res.fixed_anchors.get("J1"), "F")
        self.assertEqual(res.fixed_anchors.get("DISP1"), "B")
        self.assertEqual(res.assignments["J1"], "F")
        self.assertEqual(res.assignments["DISP1"], "B")
        # Each IC stays with its own bypass cap on the SAME face
        self.assertEqual(res.assignments["U1"], res.assignments["C1"])
        self.assertEqual(res.assignments["U2"], res.assignments["C2"])
        # U1 goes to F (near J1), U2 flips to B (near DISP1)
        self.assertEqual(res.assignments["U1"], "F")
        self.assertEqual(res.assignments["U2"], "B")
        # Strictly within area cap on both faces
        self.assertLessEqual(res.used_area_mm2["F"], res.capacity_area_mm2["F"] + 1e-6)
        self.assertLessEqual(res.used_area_mm2["B"], res.capacity_area_mm2["B"] + 1e-6)

    def test_greedy_local_swap_path_respects_cap(self) -> None:
        spec = self._make_two_cell_board()
        res = partition_board_spec(spec, packing_ratio=0.40, exact_threshold=0)
        self.assertEqual(res.method, "greedy_local_swap")
        self.assertTrue(res.feasible)
        self.assertEqual(res.assignments["U1"], res.assignments["C1"])
        self.assertEqual(res.assignments["U2"], res.assignments["C2"])
        self.assertEqual(res.assignments["U1"], "F")
        self.assertEqual(res.assignments["U2"], "B")

    def test_rule_keepout_reduces_free_area_and_pushes_cell_to_back(self) -> None:
        spec = self._make_two_cell_board(board_w_mm=24.0, board_h_mm=14.0)
        # Block most of F face with a rule area so only B can hold both cells
        huge_f_rule = ObstacleSpec("rf_block", "F", sh.box(4.0 * NM, 0.0, 22.0 * NM, 14.0 * NM), 0, "rule")
        spec_with_rule = BoardSpec(
            name=spec.name,
            face=spec.face,
            edge_poly=spec.edge_poly,
            allowed_poly=spec.allowed_poly,
            parts=spec.parts,
            obstacles=[huge_f_rule],
            nets=spec.nets,
            gap_nm=spec.gap_nm,
            copper_gap_nm=spec.copper_gap_nm,
        )
        res = partition_board_spec(spec_with_rule, packing_ratio=0.72, anchor_weight=0.1)
        self.assertLess(res.free_area_mm2["F"], res.free_area_mm2["B"])
        self.assertTrue(res.feasible)
        self.assertEqual(res.assignments["U1"], "B")
        self.assertEqual(res.assignments["U2"], "B")

    def test_apply_face_partition_flips_only_changed_parts(self) -> None:
        try:
            import pcbnew  # noqa: F401
        except ImportError:
            self.skipTest("pcbnew not available")
        from slime.partition import apply_face_partition_to_kicad

        raw_pcb = os.environ.get("SLIME_TEST_PCB", "")
        if not raw_pcb:
            self.skipTest("SLIME_TEST_PCB not set")
        src = Path(raw_pcb)
        if not src.is_file():
            self.skipTest("SLIME_TEST_PCB file not present")
        with TemporaryDirectory() as tmp:
            dst = Path(tmp) / "flipped.kicad_pcb"
            # Flip only U4 (F -> B); keep U8 (B -> B) untouched
            apply_face_partition_to_kicad(src, dst, {"U4": "B", "U8": "B"}, copy_project_files=False)
            b = pcbnew.LoadBoard(str(dst))
            try:
                by_ref = {fp.GetReference(): fp for fp in b.GetFootprints()}
                self.assertTrue(by_ref["U4"].IsFlipped())
                self.assertTrue(by_ref["U8"].IsFlipped())
                self.assertFalse(by_ref["U1"].IsFlipped())
            finally:
                del b


if __name__ == "__main__":
    unittest.main()
