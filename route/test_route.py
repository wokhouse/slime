"""TDD test suite for the reusable C-accelerated negotiated PCB router (`route`)."""
import ctypes as ct
import unittest
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from route.solver import KernelHandle, simplify_collinear_tracks


class KernelTests(unittest.TestCase):
    def test_kernel_routes_around_obstacle_and_necks_down_through_narrow_gap(self):
        """A wide (450 um) power trace must use 450 um in open space and automatically
        neck down to 210 um through a narrow choke point without failing."""
        W, H, L = 80, 50, 2
        step_um = 100
        # 3 track widths (160, 210, 450 um) + via (400 um)
        widths = [160, 210, 450]
        # Static grid shape: (n_widths + 1, L, H, W) int16; 0=free, -1=wall, >0=net_id owner
        static = np.zeros((len(widths) + 1, L, H, W), dtype=np.int16)
        # Put a vertical wall at x=40 across all widths EXCEPT a narrow slot around y=25
        # that is open for width 1 (210 um) but blocked for width 2 (450 um)!
        static[:, :, :, 40] = -1
        static[0, 0, 24:27, 40] = 0
        static[1, 0, 24:27, 40] = 0
        # Borders blocked
        static[:, :, 0, :] = -1
        static[:, :, H - 1, :] = -1
        static[:, :, :, 0] = -1
        static[:, :, :, W - 1] = -1

        kh = KernelHandle(W, H, L, step_um, 150, widths, via_od_um=400, via_clearance_um=150, static=static)
        try:
            start = np.array([25 * W + 10], dtype=np.int32)
            goal = 25 * W + 70
            path, w_out = kh.route_branch(
                net_id=1, starts=start, target=goal,
                base_w=1, wide_w=2, layer_mask=0b01,  # front only
                present=1e5, layer_costs=[0.0, 0.3], hf=1.15, via_cost=30.0,
                own_vias=np.empty(0, dtype=np.int32),
            )
            self.assertGreater(len(path), 50, "Path should connect across the narrow slot")
            self.assertEqual(path[0], goal)
            self.assertEqual(path[-1], int(start[0]))
            # Must use wide (2) in open space AND neck down to base (1) inside the choke!
            self.assertIn(2, w_out.tolist())
            self.assertIn(1, w_out.tolist())
        finally:
            kh.close()

    def test_negotiated_crossing_resolves_with_via_on_2L(self):
        """Two crossing nets on a 2-layer grid must resolve to 0 conflicts by dropping a via."""
        W, H, L = 60, 60, 2
        widths = [160]
        static = np.zeros((2, L, H, W), dtype=np.int16)
        static[:, :, 0, :] = -1; static[:, :, H - 1, :] = -1
        static[:, :, :, 0] = -1; static[:, :, :, W - 1] = -1
        kh = KernelHandle(W, H, L, 100, 150, widths, via_od_um=400, via_clearance_um=150, static=static)
        try:
            # Net 1: horizontal wall-to-wall (1,30) -> (58,30) on F.Cu so Net 2 MUST use layer 1!
            p1, w1 = kh.route_branch(1, np.array([30 * W + 1], np.int32), 30 * W + 58, 0, 0, 0b11, 10.0, [0.0, 0.3], 1.15, 25.0, np.empty(0, np.int32))
            self.assertGreater(len(p1), 0)
            kh.paint(p1, w1, +1)
            # Net 2: vertical (30,10) -> (30,50) strictly conflict-free -> must hop to layer 1!
            p2, w2 = kh.route_branch(2, np.array([10 * W + 30], np.int32), 50 * W + 30, 0, 0, 0b11, 1e5, [0.0, 0.3], 1.15, 25.0, np.empty(0, np.int32))
            self.assertGreater(len(p2), 0)
            self.assertEqual(kh.conflicts(p2, w2, 0.0), 0)
            # Verify layer 1 was actually used
            self.assertTrue(any(int(node) >= W * H for node in p2))
        finally:
            kh.close()

    def test_plane_drop_finds_nearest_legal_via_escaping_blocked_pad_halo(self):
        """A plane-connected pad whose direct via site is blocked must route a short stub to a legal via."""
        W, H, L = 50, 50, 4
        widths = [160]
        static = np.zeros((2, L, H, W), dtype=np.int16)
        static[:, :, 0, :] = -1; static[:, :, H - 1, :] = -1
        static[:, :, :, 0] = -1; static[:, :, :, W - 1] = -1
        # Block via landing directly over pad (25, 25) and immediate +/-2 cells
        static[1, 0, 23:28, 23:28] = -1
        kh = KernelHandle(W, H, L, 100, 110, widths, via_od_um=450, via_clearance_um=110, static=static)
        try:
            start_node = 25 * W + 25  # layer 0
            path, w_out, dropped_via = kh.route_plane_drop(
                net_id=1, start=start_node, base_w=0, present=1e5,
                layer_costs=[0.0, 0.2, 0.2, 0.1], via_cost=20.0,
                own_vias=np.empty(0, np.int32), target_mask=None,
            )
            self.assertTrue(dropped_via >= 0)
            self.assertGreater(len(path), 3)
            self.assertEqual(path[-1], start_node)
        finally:
            kh.close()

    def test_collinear_simplification_preserves_vias_and_width_transitions(self):
        # 3 collinear segments with a width step at (2,0) and a via at (1,0)
        segs = [
            ("V33", 0, 0.45, (0.0, 0.0), (1.0, 0.0)),
            ("V33", 0, 0.45, (1.0, 0.0), (2.0, 0.0)),
            ("V33", 0, 0.25, (2.0, 0.0), (3.0, 0.0)),
            ("V33", 0, 0.25, (3.0, 0.0), (4.0, 0.0)),
        ]
        vias = [("V33", 1.0, 0.0)]
        merged = simplify_collinear_tracks(segs, vias)
        # (0->1) and (1->2) must NOT merge across the via at (1,0); (2->3) and (3->4) MUST merge into (2->4)!
        self.assertEqual(len(merged), 3)
        self.assertEqual(merged[2][3:], ((2.0, 0.0), (4.0, 0.0)))


if __name__ == "__main__":
    unittest.main()
