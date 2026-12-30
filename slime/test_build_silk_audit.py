"""Regression tests for hands-off `slime build`, `slime silk`, `slime audit`, auto-config, and Neon upgrades."""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import shapely as sh

from slime.compat.specctra import dsn_to_extracted_board, load_dsn
from slime.config import NM
from slime.model import BoardSpec, NetSpec, ObstacleSpec, PadSpec, PartSpec, Pose, verify_hard_geometry
from slime.nets import diff_pair_base, find_diff_pairs, is_diff_pair_net, is_power_net, signal_basename
from slime.overrides import BoardOverrides, apply_overrides
from slime.plugins import load_plugin
from slime.route.config import RouteConfig
from slime.route.extract import pick_step_um_for_pitch
from slime.spatial import clip_keepout_to_board, detect_circle_center_nm, find_decoupling_assignments


class NeonUpgradesUnitTests(unittest.TestCase):
    def test_pick_step_um_for_pitch_exact_divisors(self) -> None:
        self.assertEqual(pick_step_um_for_pitch(400), 80)
        self.assertEqual(pick_step_um_for_pitch(500), 100)
        self.assertEqual(pick_step_um_for_pitch(650), 65)
        self.assertEqual(pick_step_um_for_pitch(0), 80)

    def test_nets_diff_pairs_and_kicad_power_rails(self) -> None:
        self.assertEqual(signal_basename("Net-(U1-USB_D-)"), "USB_D-")
        self.assertEqual(signal_basename("~{RESET}"), "RESET")
        for pwr in ("+3V3", "+5V", "+3.3V", "-5V", "AVDD", "IOVDD", "VBUS"):
            self.assertTrue(is_power_net(pwr), f"expected power rail for {pwr!r}")
        self.assertTrue(is_diff_pair_net("USB_DP"))
        self.assertIsNotNone(diff_pair_base("USB_DP"))
        self.assertIsNotNone(diff_pair_base("USB_DN"))
        pairs = find_diff_pairs(["USB_DP", "USB_DN", "I2S_P", "I2S_N", "GND"])
        self.assertIn(("USB_DP", "USB_DN"), pairs)
        self.assertIn(("I2S_P", "I2S_N"), pairs)

    def test_circular_detection_radial_rim_angles_and_antenna_clip(self) -> None:
        circle = sh.Point(50 * NM, 50 * NM).buffer(25 * NM, quad_segs=64)
        cen = detect_circle_center_nm(circle)
        self.assertIsNotNone(cen)
        assert cen is not None
        self.assertLess(abs(cen[0] - 50 * NM), 200_000)
        self.assertLess(abs(cen[1] - 50 * NM), 200_000)

        overshoot = sh.box(70 * NM, 45 * NM, 85 * NM, 55 * NM)
        clipped = clip_keepout_to_board(overshoot, circle)
        self.assertFalse(clipped.is_empty)
        self.assertLessEqual(clipped.bounds[2], 75 * NM + 5_000)

        # Verify radial_rim expands unconstrained rotatable parts' allowed_angles so verify_hard_geometry passes
        from slime.engine import SlimeConfig
        from slime.test_fixtures import make_two_onion_board

        spec = make_two_onion_board()
        changed, cfg, _ = apply_overrides(
            spec, SlimeConfig(angle_mode="radial_rim"), BoardOverrides()
        )
        self.assertEqual(cfg.angle_mode, "radial_rim")
        c1 = changed.parts["C1"]
        self.assertIn(45.0, c1.allowed_angles)
        self.assertIn(15.0, c1.allowed_angles)
        poses = {r: Pose(p.x0_nm, p.y0_nm, p.ang0_deg) for r, p in changed.parts.items()}
        poses["C1"] = Pose(c1.x0_nm, c1.y0_nm, 45.0)
        self.assertEqual(verify_hard_geometry(changed, poses), [])

    def test_bypass_loop_guard_and_decoupling_assignments(self) -> None:
        ic = PartSpec(
            ref="U1",
            face="F",
            x0_nm=10 * NM,
            y0_nm=10 * NM,
            ang0_deg=0.0,
            court0=sh.box(8 * NM, 8 * NM, 12 * NM, 12 * NM),
            fab0=sh.box(8 * NM, 8 * NM, 12 * NM, 12 * NM),
            pads=[
                PadSpec("1", "V33", 8 * NM, 9 * NM, sh.box(7800_000, 8800_000, 8200_000, 9200_000)),
                PadSpec("2", "GND", 8 * NM, 11 * NM, sh.box(7800_000, 10800_000, 8200_000, 11200_000)),
                PadSpec("3", "SDA", 12 * NM, 9 * NM, sh.box(11800_000, 8800_000, 12200_000, 9200_000)),
                PadSpec("4", "SCL", 12 * NM, 11 * NM, sh.box(11800_000, 10800_000, 12200_000, 11200_000)),
            ],
            fixed=True,
            can_rotate=False,
            role="ic",
            is_two_pin=False,
        )
        c1 = PartSpec(
            ref="C1",
            face="F",
            x0_nm=25 * NM,
            y0_nm=10 * NM,
            ang0_deg=0.0,
            court0=sh.box(24 * NM, 9_500_000, 26 * NM, 10_500_000),
            fab0=sh.box(24 * NM, 9_500_000, 26 * NM, 10_500_000),
            pads=[
                PadSpec("1", "V33", 24_400_000, 10 * NM, sh.box(24200_000, 9800_000, 24600_000, 10200_000)),
                PadSpec("2", "GND", 25_600_000, 10 * NM, sh.box(25400_000, 9800_000, 25800_000, 10200_000)),
            ],
            fixed=False,
            can_rotate=True,
            role="passive",
            is_two_pin=True,
        )
        spec = BoardSpec(
            name="decouple",
            face="F",
            edge_poly=sh.box(0, 0, 35 * NM, 20 * NM),
            allowed_poly=sh.box(1 * NM, 1 * NM, 34 * NM, 19 * NM),
            gap_nm=200_000,
            copper_gap_nm=150_000,
            parts={"U1": ic, "C1": c1},
            nets=[
                NetSpec("V33", 2, 10.0, [("U1", "1"), ("C1", "1")]),
                NetSpec("GND", 3, 1.0, [("U1", "2"), ("C1", "2")]),
            ],
            obstacles=[ObstacleSpec("ant", "F", sh.box(32 * NM, 1 * NM, 40 * NM, 19 * NM), 0, "antenna")],
        )
        assigns = find_decoupling_assignments(spec)
        self.assertIn("C1", assigns)
        self.assertEqual(assigns["C1"].parent_ref, "U1")
        hook = load_plugin("bypass_loop_guard")
        self.assertEqual(hook.name, "bypass_loop_guard")

    def test_back_side_mirrored_footprint_in_specctra(self) -> None:
        dsn_text = """\
(pcb "back_mirror_test"
  (parser (string_quote ") (space_in_quoted_tokens on))
  (resolution um 10)
  (unit um)
  (structure
    (layer F.Cu (type signal) (property (index 0)))
    (layer B.Cu (type signal) (property (index 1)))
    (boundary (path pcb 0 0 0 20000 0 20000 -15000 0 -15000 0 0))
    (via "Via[0-1]_600:300_um")
    (rule (width 200) (clearance 150))
  )
  (placement
    (component "ASYM"
      (place U_BACK 10000 -7500 back 0)
    )
  )
  (library
    (image "ASYM"
      (pin "Rect_800x400" 1 2000 0)
      (pin "Rect_800x400" 2 -2000 0)
    )
    (padstack "Rect_800x400"
      (shape (rect F.Cu -400 -200 400 200))
      (attach off)
    )
    (padstack "Via[0-1]_600:300_um"
      (shape (circle F.Cu 600))
      (shape (circle B.Cu 600))
      (attach off)
    )
  )
  (network
    (net N1 (pins U_BACK-1 U_BACK-2))
  )
  (wiring)
)
"""
        dsn = load_dsn(dsn_text)
        eb = dsn_to_extracted_board(dsn, RouteConfig(step_um=100, use_physarum=False))
        p1 = eb.pads["U_BACK.1"]
        p2 = eb.pads["U_BACK.2"]
        # Back-side footprint must mirror F.Cu -> B.Cu (layer index 1) and mirror local X (+2 -> -2)
        self.assertEqual(p1.layers, [1])
        self.assertEqual(p2.layers, [1])
        self.assertAlmostEqual(p1.xy_mm[0], 8.0, places=3)
        self.assertAlmostEqual(p2.xy_mm[0], 12.0, places=3)

    def test_synthetic_end_to_end_build_silk_and_audit(self) -> None:
        try:
            from slime._kicad import pcbnew
            from slime.config import resolve_kicad_cli

            k = pcbnew()
            if not resolve_kicad_cli().exists():
                self.skipTest("kicad-cli not installed")
        except ImportError:
            self.skipTest("pcbnew not available")

        from slime import __main__ as slime_cli
        from slime.audit import audit_board
        from slime.build import build_board
        from slime.silk import author_silkscreen

        with tempfile.TemporaryDirectory(prefix="slime-build-e2e-") as td:
            root = Path(td)
            b = k.CreateEmptyBoard()
            pts = [(0, 0), (24_000_000, 0), (24_000_000, 16_000_000), (0, 16_000_000)]
            for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
                seg = k.PCB_SHAPE(b)
                seg.SetShape(k.SHAPE_T_SEGMENT)
                seg.SetLayer(k.Edge_Cuts)
                seg.SetStart(k.VECTOR2I(x0, y0))
                seg.SetEnd(k.VECTOR2I(x1, y1))
                seg.SetWidth(100_000)
                b.Add(seg)

            n_v33 = k.NETINFO_ITEM(b, "V33", 1)
            n_gnd = k.NETINFO_ITEM(b, "GND", 2)
            b.Add(n_v33)
            b.Add(n_gnd)

            for ref, x_mm, y_mm in (("U1", 6.0, 8.0), ("C1", 18.0, 8.0)):
                fp = k.FOOTPRINT(b)
                fp.SetReference(ref)
                fp.SetPosition(k.VECTOR2I(int(x_mm * 1e6), int(y_mm * 1e6)))
                for idx, (dx, net) in enumerate(((-1.0, n_v33), (1.0, n_gnd)), 1):
                    pad = k.PAD(fp)
                    pad.SetNumber(str(idx))
                    pad.SetAttribute(k.PAD_ATTRIB_SMD)
                    pad.SetShape(k.PAD_SHAPE_RECT)
                    pad.SetSize(k.VECTOR2I(800_000, 800_000))
                    pad.SetLayerSet(pad.SMDMask())
                    pad.SetPosition(k.VECTOR2I(int((x_mm + dx) * 1e6), int(y_mm * 1e6)))
                    pad.SetNet(net)
                    fp.Add(pad)
                b.Add(fp)

            pcb_in = root / "mini.kicad_pcb"
            self.assertTrue(k.SaveBoard(str(pcb_in), b, True))
            del b

            out_dir = root / "out"
            art = build_board(
                pcb_in,
                out_dir,
                place="off",
                route_cfg=RouteConfig(step_um=100, max_iters=30, use_physarum=False, auto_retry_seeds=1),
                silk=True,
                verify_double_refill=True,
            )
            self.assertTrue(art.ok, f"build_board failed: {art.report}")
            self.assertEqual(art.report["drc"]["violations"], 0)
            self.assertEqual(art.report["drc"]["unconnected"], 0)
            self.assertEqual(art.report["silk"]["nonzero_angle_count"], 0)
            self.assertEqual(art.report["silk"]["silk_drc_violations"], 0)
            self.assertEqual(art.report["audit"]["non_oct_segments"], 0)

            # Verify standalone `slime audit --json` emits pure JSON
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = slime_cli.main(["audit", str(art.final_pcb), "--json"])
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["non_oct_segments"], 0)

            # Verify standalone `author_silkscreen` idempotency
            silk2 = author_silkscreen(art.final_pcb, root / "silk2", run_drc=True)
            self.assertEqual(silk2["silk_drc_violations"], 0)
            self.assertEqual(silk2["nonzero_angle_count"], 0)
            aud2 = audit_board(art.final_pcb, run_drc=False)
            self.assertGreater(aud2["track_segments"], 0)


if __name__ == "__main__":
    unittest.main()
