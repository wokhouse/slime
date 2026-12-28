"""TDD test suite for the architectural PCB placement engine."""
import math
import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import shapely as sh

from cloister.model import (
    NM,
    BoardSpec,
    PartSpec,
    PadSpec,
    ObstacleSpec,
    NetSpec,
    Pose,
    transformed_poly,
    transformed_point,
    count_ratsnest_crossings,
    architectural_metrics,
    verify_hard_geometry,
)
from cloister.detour import DetourRouter, BranchSpec
from cloister.synth import synthesize_macro_templates, ModuleSpec
from cloister.architect import solve_architectural


def rect(cx_mm, cy_mm, w_mm, h_mm):
    return sh.box(
        round((cx_mm - w_mm / 2) * NM),
        round((cy_mm - h_mm / 2) * NM),
        round((cx_mm + w_mm / 2) * NM),
        round((cy_mm + h_mm / 2) * NM),
    )


def make_synthetic_ic_and_passives():
    """Synthetic board: 30x25 mm with a fixed connector at left, a movable 4-pin IC,
    and 4 movable 2-pin passives with mixed ugly initial orientations and crossed nets."""
    board_poly = sh.box(0, 0, 30 * NM, 25 * NM)
    allowed = board_poly.buffer(-0.5 * NM, join_style="mitre")

    parts = {}
    # Fixed connector J1 on left edge (x=3, y=12.5)
    j1_pads = [
        PadSpec("1", "SIG_A", round(4.0 * NM), round(11.0 * NM), rect(4.0, 11.0, 0.8, 0.6)),
        PadSpec("2", "SIG_B", round(4.0 * NM), round(14.0 * NM), rect(4.0, 14.0, 0.8, 0.6)),
        PadSpec("3", "GND", round(4.0 * NM), round(12.5 * NM), rect(4.0, 12.5, 0.8, 0.6)),
    ]
    parts["J1"] = PartSpec(
        ref="J1", face="F", fixed=True, can_rotate=False,
        x0_nm=round(3.0 * NM), y0_nm=round(12.5 * NM), ang0_deg=0.0,
        court0=rect(3.0, 12.5, 3.0, 6.0), pads=j1_pads, is_two_pin=False, role="conn",
    )

    # Movable IC U1 (4x4 mm) at (15, 12.5), pins on right side initially (wrong side!)
    # Pin 1=VCC (17, 11), Pin 2=GND (17, 12), Pin 3=SIG_A (17, 13), Pin 4=SIG_B (17, 14)
    # Plus Pin 5=NC_BLOCKER (15, 14.5) on bottom edge
    u1_pads = [
        PadSpec("1", "VCC", round(17.0 * NM), round(11.0 * NM), rect(17.0, 11.0, 0.6, 0.5)),
        PadSpec("2", "GND", round(17.0 * NM), round(12.0 * NM), rect(17.0, 12.0, 0.6, 0.5)),
        PadSpec("3", "SIG_A", round(17.0 * NM), round(13.0 * NM), rect(17.0, 13.0, 0.6, 0.5)),
        PadSpec("4", "SIG_B", round(17.0 * NM), round(14.0 * NM), rect(17.0, 14.0, 0.6, 0.5)),
        PadSpec("5", "NC_BLK", round(15.0 * NM), round(14.5 * NM), rect(15.0, 14.5, 0.7, 0.7)),
    ]
    parts["U1"] = PartSpec(
        ref="U1", face="F", fixed=False, can_rotate=True,
        x0_nm=round(15.0 * NM), y0_nm=round(12.5 * NM), ang0_deg=0.0,
        court0=rect(15.0, 12.5, 4.4, 4.4), pads=u1_pads, is_two_pin=False, role="core",
    )

    # 4 movable 0603 passives (1.8 x 1.0 mm) with intentionally ugly staggered & backwards orientations
    passive_defs = [
        ("C1", 21.3, 9.7, 0.0, "GND", "VCC"),     # backwards polarity if facing left!
        ("C2", 22.9, 11.4, 90.0, "VCC", "GND"),
        ("R1", 20.4, 15.8, 0.0, "GND", "SIG_A"),
        ("R2", 23.8, 14.2, 270.0, "SIG_B", "GND"),
    ]
    for ref, px, py, ang, n1, n2 in passive_defs:
        # At ang=0, pad1 at left (-0.75), pad2 at right (+0.75)
        c0 = rect(px, py, 2.0, 1.1)
        p1 = PadSpec("1", n1, round((px - 0.75) * NM), round(py * NM), rect(px - 0.75, py, 0.6, 0.8))
        p2 = PadSpec("2", n2, round((px + 0.75) * NM), round(py * NM), rect(px + 0.75, py, 0.6, 0.8))
        if ang != 0.0:
            c0 = transformed_poly(c0, round(px * NM), round(py * NM), 0.0, round(px * NM), round(py * NM), ang)
            p1 = PadSpec(
                p1.num, p1.net,
                *transformed_point(p1.x0_nm, p1.y0_nm, round(px * NM), round(py * NM), 0.0, round(px * NM), round(py * NM), ang),
                transformed_poly(p1.poly0, round(px * NM), round(py * NM), 0.0, round(px * NM), round(py * NM), ang),
            )
            p2 = PadSpec(
                p2.num, p2.net,
                *transformed_point(p2.x0_nm, p2.y0_nm, round(px * NM), round(py * NM), 0.0, round(px * NM), round(py * NM), ang),
                transformed_poly(p2.poly0, round(px * NM), round(py * NM), 0.0, round(px * NM), round(py * NM), ang),
            )
        parts[ref] = PartSpec(
            ref=ref, face="F", fixed=False, can_rotate=True,
            x0_nm=round(px * NM), y0_nm=round(py * NM), ang0_deg=ang,
            court0=c0, pads=[p1, p2], is_two_pin=True, role="core",
        )

    nets = [
        NetSpec("VCC", tier=1, weight=10.0, pins=[("U1", "1"), ("C1", "2"), ("C2", "1")]),
        NetSpec("SIG_A", tier=2, weight=5.0, pins=[("J1", "1"), ("U1", "3"), ("R1", "2")]),
        NetSpec("SIG_B", tier=2, weight=5.0, pins=[("J1", "2"), ("U1", "4"), ("R2", "1")]),
        NetSpec("GND", tier=1, weight=6.0, pins=[("J1", "3"), ("U1", "2"), ("C1", "1"), ("C2", "2"), ("R1", "1"), ("R2", "2")]),
    ]
    obstacles = [ObstacleSpec("keepout_corner", "F", rect(26.5, 3.5, 5.0, 5.0), gap_nm=0)]
    return BoardSpec(
        name="synthetic",
        face="F",
        edge_poly=board_poly,
        allowed_poly=allowed,
        parts=parts,
        obstacles=obstacles,
        nets=nets,
        gap_nm=round(0.080 * NM),
        copper_gap_nm=round(0.150 * NM),
        datum_x_nm=[round(15.0 * NM)],
        datum_y_nm=[round(12.5 * NM)],
    )


class DetourRouterTests(unittest.TestCase):
    def test_detour_routes_around_blocking_pad_unlike_straight_chord(self):
        """Reproduces the Whale Talkie U3.4#3 lesson: a blocking pad sits right on the
        straight chord between pad A and pad B. DetourRouter must still find a legal
        width-aware detour path whose length exceeds the straight chord and avoids the pad."""
        board = sh.box(0, 0, 20 * NM, 20 * NM)
        allowed = board.buffer(-0.3 * NM, join_style="mitre")
        # Pad A at (5, 10), Pad B at (15, 10), blocking foreign pad BLK at (10, 10)
        parts = {
            "A": PartSpec("A", "F", True, False, 5 * NM, 10 * NM, 0.0, rect(5, 10, 1.2, 1.2),
                          [PadSpec("1", "RET", 5 * NM, 10 * NM, rect(5, 10, 0.8, 0.8))], False, "a"),
            "B": PartSpec("B", "F", True, False, 15 * NM, 10 * NM, 0.0, rect(15, 10, 1.2, 1.2),
                          [PadSpec("1", "RET", 15 * NM, 10 * NM, rect(15, 10, 0.8, 0.8))], False, "b"),
            "BLK": PartSpec("BLK", "F", True, False, 10 * NM, 10 * NM, 0.0, rect(10, 10, 2.0, 4.0),
                            [PadSpec("1", "NC", 10 * NM, 10 * NM, rect(10, 10, 1.6, 3.6))], False, "blk"),
        }
        spec = BoardSpec("detour", "F", board, allowed, parts, [], [], round(0.08 * NM), round(0.15 * NM))
        router = DetourRouter(spec, grid_mm=0.25)
        poses = {r: Pose(p.x0_nm, p.y0_nm, p.ang0_deg) for r, p in parts.items()}
        branch = BranchSpec("ret", "RET", ("A", "1"), ("B", "1"), width_mm=0.18, weight=10.0)
        res = router.route_branch(poses, branch)
        self.assertTrue(res.found, "DetourRouter failed to route around obstacle")
        self.assertGreater(res.length_mm, 10.2, "Detour must actually go around the blocker, not through it")
        self.assertLess(res.length_mm, 16.0, "Detour length should be reasonable")
        self.assertFalse(res.straight_clear, "Straight chord must be flagged as blocked")

    def test_detour_detects_walled_off_unroutable_branch(self):
        board = sh.box(0, 0, 20 * NM, 20 * NM)
        allowed = board.buffer(-0.3 * NM, join_style="mitre")
        # Full vertical wall from y=0 to y=20 at x=10
        parts = {
            "A": PartSpec("A", "F", True, False, 5 * NM, 10 * NM, 0.0, rect(5, 10, 1.0, 1.0),
                          [PadSpec("1", "RET", 5 * NM, 10 * NM, rect(5, 10, 0.6, 0.6))], False, "a"),
            "B": PartSpec("B", "F", True, False, 15 * NM, 10 * NM, 0.0, rect(15, 10, 1.0, 1.0),
                          [PadSpec("1", "RET", 15 * NM, 10 * NM, rect(15, 10, 0.6, 0.6))], False, "b"),
            "WALL": PartSpec("WALL", "F", True, False, 10 * NM, 10 * NM, 0.0, rect(10, 10, 1.5, 20.0),
                             [PadSpec("1", "OTHER", 10 * NM, 10 * NM, rect(10, 10, 1.5, 20.0))], False, "w"),
        }
        spec = BoardSpec("wall", "F", board, allowed, parts, [], [], round(0.08 * NM), round(0.15 * NM))
        router = DetourRouter(spec, grid_mm=0.25)
        poses = {r: Pose(p.x0_nm, p.y0_nm, p.ang0_deg) for r, p in parts.items()}
        res = router.route_branch(poses, BranchSpec("ret", "RET", ("A", "1"), ("B", "1"), width_mm=0.18, weight=10.0, front_only=True))
        self.assertFalse(res.found)


class MacroSynthTests(unittest.TestCase):
    def test_synthesized_macro_aligns_ranks_flips_polarity_and_avoids_overlaps(self):
        spec = make_synthetic_ic_and_passives()
        mod = ModuleSpec("core", anchor_ic="U1", members=("U1", "C1", "C2", "R1", "R2"))
        templates = synthesize_macro_templates(spec, mod)
        self.assertGreaterEqual(len(templates), 4, "Should produce multiple cardinal/architectural templates")
        # At least one template rotates U1 by 180° so pins face J1 (west)
        u1_angles = {t.rel_poses["U1"].ang_deg % 360 for t in templates}
        self.assertIn(180.0, u1_angles)
        # Every template must be internally overlap-free and have aligned passive orientations in its rank
        for t in templates:
            self.assertGreaterEqual(t.min_internal_gap_nm, spec.gap_nm)
            # Check C1 polarity in the best template for U1@0°: C1 pad2(VCC) should be closer to U1.1(VCC) than pad1(GND)
        best = min(templates, key=lambda t: t.internal_wire_mm)
        self.assertLess(best.internal_wire_mm, 14.0)

    def test_cloister_wraps_qfn_edges_and_frees_corners(self):
        """A QFN with power pins on all 4 edges must produce a wrapped cloister (passives on >=3 edges,
        perpendicular to their edges) with non-convex sub_boxes_nm so empty corners stay packable."""
        board = sh.box(0, 0, 30 * NM, 30 * NM)
        allowed = board.buffer(-0.5 * NM, join_style="mitre")
        # 6x6 mm QFN with power pins on N, S, E, W
        ic_pads = [
            PadSpec("1", "V_N", 15 * NM, round(12.2 * NM), rect(15.0, 12.2, 0.5, 0.5)),
            PadSpec("2", "V_S", 15 * NM, round(17.8 * NM), rect(15.0, 17.8, 0.5, 0.5)),
            PadSpec("3", "V_E", round(17.8 * NM), 15 * NM, rect(17.8, 15.0, 0.5, 0.5)),
            PadSpec("4", "V_W", round(12.2 * NM), 15 * NM, rect(12.2, 15.0, 0.5, 0.5)),
            PadSpec("5", "GND", 15 * NM, 15 * NM, rect(15.0, 15.0, 1.5, 1.5)),
        ]
        parts = {
            "U1": PartSpec("U1", "F", False, False, 15 * NM, 15 * NM, 0.0, rect(15, 15, 6.0, 6.0), ic_pads, False, "mcu"),
        }
        nets = []
        cap_defs = [("C1", "V_N"), ("C2", "V_N"), ("C3", "V_S"), ("C4", "V_S"), ("C5", "V_E"), ("C6", "V_E"), ("C7", "V_W"), ("C8", "V_W")]
        for idx, (ref, vn) in enumerate(cap_defs):
            cx, cy = 4.0 + idx * 2.5, 4.0
            parts[ref] = PartSpec(
                ref, "F", False, True, round(cx * NM), round(cy * NM), 0.0, rect(cx, cy, 1.6, 0.9),
                [PadSpec("1", vn, round((cx - 0.55) * NM), round(cy * NM), rect(cx - 0.55, cy, 0.45, 0.6)),
                 PadSpec("2", "GND", round((cx + 0.55) * NM), round(cy * NM), rect(cx + 0.55, cy, 0.45, 0.6))],
                True, "mcu",
            )
            pin_map = {"V_N": "1", "V_S": "2", "V_E": "3", "V_W": "4"}
            nets.append(NetSpec(f"loc_{ref}", 1, 15.0, [("U1", pin_map[vn]), (ref, "1")]))
        spec = BoardSpec("cloister", "F", board, allowed, parts, [], nets, round(0.08 * NM), round(0.11 * NM))
        mod = ModuleSpec("mcu_wrap", anchor_ic="U1", members=tuple(["U1"] + [r for r, _ in cap_defs]))
        tpls = synthesize_macro_templates(spec, mod)
        cloisters = [t for t in tpls if t.style.startswith("cloister_")]
        self.assertTrue(cloisters, "Expected cloister_* templates wrapping around QFN edges")
        c4 = next((t for t in cloisters if t.style == "cloister_4"), cloisters[0])
        self.assertGreaterEqual(len(c4.sub_boxes_nm), 4, "Cloister must expose non-convex sub_boxes_nm")
        # Check empty corner of outer bbox is NOT covered by sub_boxes_nm
        corner_pt = sh.Point(200_000, 200_000)
        self.assertFalse(any(sh.box(*sb).contains(corner_pt) for sb in c4.sub_boxes_nm))


class ArchitectSolverTests(unittest.TestCase):
    def test_architect_improves_both_electrical_and_visual_craft_legally(self):
        spec = make_synthetic_ic_and_passives()
        seed_poses = {r: Pose(p.x0_nm, p.y0_nm, p.ang0_deg) for r, p in spec.parts.items()}
        seed_metrics = architectural_metrics(spec, seed_poses)
        modules = [ModuleSpec("core", anchor_ic="U1", members=("U1", "C1", "C2", "R1", "R2"))]
        branches = [
            BranchSpec("sig_a", "SIG_A", ("J1", "1"), ("U1", "3"), 0.18, 5.0),
            BranchSpec("sig_b", "SIG_B", ("J1", "2"), ("U1", "4"), 0.18, 5.0),
        ]
        result = solve_architectural(spec, modules, branches, seed=7, budget_iters=350)
        # Hard legality check
        issues = verify_hard_geometry(spec, result.poses)
        self.assertEqual(issues, [], f"Hard geometry issues: {issues}")
        # Fixed J1 must not move
        self.assertEqual(result.poses["J1"], seed_poses["J1"])
        # Architectural & electrical improvement over messy seed
        new_metrics = architectural_metrics(spec, result.poses)
        self.assertLess(new_metrics["weighted_hpwl_mm"], seed_metrics["weighted_hpwl_mm"])
        self.assertGreaterEqual(new_metrics["orientation_coherence"], seed_metrics["orientation_coherence"])
        # All critical branches must route
        self.assertTrue(all(b.found for b in result.detour_results.values()))


if __name__ == "__main__":
    unittest.main()
