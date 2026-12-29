"""TDD test suite for the reusable C-accelerated negotiated PCB router (`route`)."""
import ctypes as ct
import unittest
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slime.route.solver import KernelHandle, simplify_collinear_tracks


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

    def test_physarum_cost_bias_steers_kernel_along_vein_corridor(self):
        """Passing a low-cost Physarum tunnel along y=12 must steer a trace away from the straight y=25 chord."""
        W, H, L = 60, 50, 1
        static = np.zeros((2, L, H, W), dtype=np.int16)
        static[:, :, 0, :] = -1; static[:, :, H - 1, :] = -1
        static[:, :, :, 0] = -1; static[:, :, :, W - 1] = -1
        kh = KernelHandle(W, H, L, 100, 150, [160], via_od_um=400, via_clearance_um=150, static=static)
        try:
            # High resistance across the straight middle band (y=20..30), cheap tunnel along y=10..16
            bias = np.full((L, H, W), 1.6, dtype=np.float32)
            bias[0, 10:17, 5:55] = 0.55
            bias[0, 20:31, 15:45] = 2.8
            path, _ = kh.route_branch(
                1, np.array([25 * W + 8], np.int32), 25 * W + 52, 0, 0, 0b1,
                1e5, [0.0], 1.0, 25.0, np.empty(0, np.int32), turn_cost=0.4, phys_cost=bias.ravel(),
            )
            self.assertGreater(len(path), 30)
            ys = [int(p) // W for p in path]
            self.assertLess(min(ys), 18, "Trace should bend into the low-cost Physarum corridor")
        finally:
            kh.close()

    def test_octilinear_enforcer_and_jog_straightener(self):
        """Off-grid pad stubs miter to pure 0/45/90 and mid-line jogs push cleanly to one end."""
        import shapely as sh
        from slime.route.extract import ExtractedBoard, PadInfo
        from slime.route.straighten import (
            audit_octilinear_angles,
            enforce_octilinear_tracks,
            straighten_octilinear_chains,
        )

        board = sh.box(0.0, 0.0, 30.0, 20.0)
        p_a = PadInfo("U1.1", "U1", "1", "SIG", 1, (2.0, 10.0), [0], {0: sh.Point(2.0, 10.0).buffer(0.2)}, None, False, 0.15)
        p_b = PadInfo("U2.1", "U2", "1", "SIG", 1, (22.0, 12.0), [0], {0: sh.Point(22.0, 12.0).buffer(0.2)}, None, False, 0.15)
        eb = ExtractedBoard(
            pcb_path=Path("/tmp/fake.kicad_pcb"), copper_count=2, route_layers=["F.Cu", "B.Cu"],
            route_layer_ids=[0, 2], plane_nets={}, pour_nets=set(), board_poly=board,
            step_um=100, x0_mm=0.0, y0_mm=0.0, W=300, H=200, width_um=[160], clearance_um=150,
            via_od_um=450, via_drill_um=200, hole_clr_um=200, hole_to_hole_um=250, edge_clr_um=300,
            net_ids={"SIG": 1}, id_to_net={1: "SIG"}, pads={"U1.1": p_a, "U2.1": p_b},
            net_pads={"SIG": ["U1.1", "U2.1"]}, static=np.zeros((2, 2, 200, 300), np.int16),
            holes=[], keep_tracks={}, keep_vias=[], via_exclude_extra=[], pin_nodes={},
        )
        # 1. Off-grid arbitrary-angle stub -> pure 0/45/90
        mitered, n_conv = enforce_octilinear_tracks(eb, [("SIG", 0, 0.16, (2.0, 10.0), (2.07, 10.02))])
        self.assertEqual(n_conv, 1)
        non_oct, max_err = audit_octilinear_angles(mitered)
        self.assertEqual(non_oct, 0)
        self.assertLess(max_err, 0.01)

        # 2. Mid-line break (H -> 45 -> H) collapses to 2-segment single endpoint miter!
        jogged = [
            ("SIG", 0, 0.16, (2.0, 10.0), (11.0, 10.0)),
            ("SIG", 0, 0.16, (11.0, 10.0), (13.0, 12.0)),
            ("SIG", 0, 0.16, (13.0, 12.0), (22.0, 12.0)),
        ]
        straight, stats = straighten_octilinear_chains(eb, jogged, [])
        self.assertEqual(len(straight), 2, f"Expected 2-seg endpoint miter, got {straight}")
        self.assertGreaterEqual(stats["shortcuts"], 1)
        non_oct2, _ = audit_octilinear_angles(straight)
        self.assertEqual(non_oct2, 0)

    def test_physarum_ph01_codec_roundtrip(self):
        from slime.route.physarum import decode_physarum_response, encode_physarum_request
        import struct

        nx, ny, nl, K = 8, 6, 2, 3
        valid = np.ones((nl, ny, nx), dtype=np.uint8)
        resist = np.ones((nl, ny, nx), dtype=np.float32)
        sources = np.zeros((K, nl, ny, nx), dtype=np.float32)
        sources[0, 0, 1, 1] = 1.0; sources[0, 0, 4, 6] = -1.0
        req = encode_physarum_request(nx, ny, nl, 1.0, 10, 1.24, 0.45, 2.8, valid, resist, sources)
        self.assertEqual(req[:4], b"PH01")
        fake_tot = np.linspace(0, 1, nl * ny * nx, dtype=np.float32)
        fake_flw = np.linspace(0, 1, K * nl * ny * nx, dtype=np.float32)
        raw = struct.pack("<4sIf", b"PHR1", 0, 1.25) + fake_tot.tobytes() + fake_flw.tobytes()
        tot, flw, ms = decode_physarum_response(raw, nx, ny, nl, K)
        self.assertAlmostEqual(ms, 1.25, places=3)
        self.assertEqual(tot.shape, (nl, ny, nx))
        self.assertEqual(flw.shape, (K, nl, ny, nx))


if __name__ == "__main__":
    unittest.main()
