"""KiCad 10 and local Slime integration. All board writes go to private copies."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import shapely as sh

try:
    import pcbnew as k
except ImportError:
    k = None

from slime import kicad_io as io
from slime import overrides as ov
from slime import engine as rf
from slime.model import (
    NM,
    Pose,
    architectural_metrics,
    part_court_at,
    part_fab_at,
    part_pads_at,
    verify_hard_geometry,
)
from slime.test_fixtures import make_two_onion_board

LOCAL = rf.SlimeConfig(seeds=(7,), num_threads=1, remote_url="local", verify=True, enable_cg_alns=False)
CONTROL = Path(__file__).resolve().parents[1] / "private/results/control/order.kicad_pcb"


def setUpModule():
    # Repeated pcbnew.LoadBoard calls emit a wx debug line per image codec.
    if k:
        import wx

        unittest.addModuleCleanup(wx.Log.SetLogLevel, wx.Log.GetLogLevel())
        wx.Log.SetLogLevel(wx.LOG_Info)


def originals(spec):
    return {r: Pose(p.x0_nm, p.y0_nm, p.ang0_deg) for r, p in spec.parts.items()}


class ScratchTest(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))


class PoseTests(ScratchTest):
    def test_lossless_pose_json_and_mm_fallback(self):
        poses = {"R1": Pose(-12_345_671, 2_000_000_001, -32.125)}
        path = self.work / "out" / "poses.json"
        self.assertEqual(io.save_poses_json(path, poses), path)
        data = json.loads(path.read_text())
        self.assertEqual(
            data["R1"],
            {
                "x_nm": -12_345_671,
                "y_nm": 2_000_000_001,
                "x_mm": -12.345671,
                "y_mm": 2000.000001,
                "ang_deg": -32.125,
            },
        )
        data["R1"]["x_mm"] = 1
        data["C1"] = {"x_mm": 1.0000016, "y_mm": -2.0000006, "ang_deg": 270}
        path.write_text(json.dumps(data))
        self.assertEqual(io.load_poses_json(path), {**poses, "C1": Pose(1_000_002, -2_000_001, 270)})


@unittest.skipUnless(k and CONTROL.is_file(), "needs KiCad and the private control board")
class ControlTests(ScratchTest):
    def setUp(self):
        super().setUp()
        self.src = Path(shutil.copyfile(CONTROL, self.work / CONTROL.name))
        self.addCleanup(self.assert_source_unchanged)

    def assert_source_unchanged(self):
        self.assertEqual(self.src.read_bytes(), CONTROL.read_bytes())

    def test_load_both_faces_and_lock_options(self):
        board = io.load_kicad_board(self.src)
        self.assertEqual((board.name, board.face), ("order", "F"))
        self.assertEqual(board.edge_poly.bounds, (30 * NM, 30 * NM, 60 * NM, 40 * NM))
        self.assertEqual(board.allowed_poly.bounds, (30.5 * NM, 30.5 * NM, 59.5 * NM, 39.5 * NM))
        self.assertEqual((board.gap_nm, board.copper_gap_nm), (250_000, 150_000))
        self.assertEqual(
            {r: p.fixed for r, p in board.parts.items()}, {"J1": True, "J2": True, "C1": False, "C2": False}
        )
        # KiCad's GetCourtyard returns the cached 1.99 mm square, not the 2 mm drawing.
        self.assertEqual(board.parts["C1"].court0.area, 1_990_000**2)
        self.assertEqual(board.parts["C1"].pads[0].poly0.area, NM**2)
        self.assertEqual(
            {n.name: set(n.pins) for n in board.nets},
            {"RIGHT": {("J2", "1"), ("C1", "1")}, "LEFT": {("J1", "1"), ("C2", "1")}},
        )
        self.assertEqual(verify_hard_geometry(board, originals(board)), [])
        back = io.load_kicad_board(self.src, "B")
        self.assertEqual(originals(back), {"D1": Pose(33 * NM, 35 * NM, 180)})
        self.assertTrue(back.parts["D1"].fixed)
        for locked, connectors in [(False, True), (True, False), (False, False)]:
            b = io.load_kicad_board(self.src, fix_locked=locked, fix_connectors=connectors, edge_inset_mm=20)
            self.assertEqual(b.parts["J1"].fixed, locked or connectors)
            self.assertTrue(b.edge_poly.equals(b.allowed_poly))
        with self.assertRaises(ValueError):
            io.load_kicad_board(self.src, "X")

    def test_export_non_grid_nm_and_sidecars(self):
        for ext in (".kicad_pro", ".kicad_dru"):
            self.src.with_suffix(ext).write_text("{}\n")
        dst = self.work / "project" / "order.placed.kicad_pcb"
        before = io.load_kicad_board(self.src)
        target = originals(before)
        target["C1"] = Pose(41_123_457, 35_765_439, 90.0)
        target["C2"] = Pose(47_765_433, 35_000_001, 270.0)
        self.assertEqual(io.apply_poses_to_kicad(self.src, dst, {**target, "OPP_D1": Pose(0, 0, 0)}), dst)
        self.assert_reloaded(dst, before, target)
        self.assertEqual(originals(io.load_kicad_board(dst, "B")), {"D1": Pose(33 * NM, 35 * NM, 180)})
        for ext in (".kicad_pro", ".kicad_dru"):
            self.assertEqual(dst.with_suffix(ext).read_text(), "{}\n")
        other = self.work / "other" / "new.kicad_pcb"
        io.apply_poses_to_kicad(self.src, other, {}, copy_project_files=False)
        self.assertEqual(list(other.parent.iterdir()), [other])

    def assert_reloaded(self, path, spec, target):
        actual = io.load_kicad_board(path, spec.face)
        self.assertEqual(set(actual.parts), set(target))
        for ref, q in target.items():
            p = actual.parts[ref]
            self.assertLessEqual(abs(q.x_nm - p.x0_nm), 1, ref)
            self.assertLessEqual(abs(q.y_nm - p.y0_nm), 1, ref)
            self.assertAlmostEqual(q.ang_deg % 360, p.ang0_deg % 360, places=6, msg=ref)
        self.assertEqual(verify_hard_geometry(spec, originals(actual)), [])
        self.assertEqual(verify_hard_geometry(actual, originals(actual)), [])

    @unittest.skipUnless(rf._LIBRARY.is_file(), "needs local libslime.so")
    def test_local_portfolio_manual_edits_and_dirty_repair(self):
        spec = io.load_kicad_board(self.src)
        cold = rf.solve_slime_portfolio(spec, LOCAL)
        self.assertEqual(cold.backend, "local")
        self.assertTrue(ov.diagnose_result(spec, cold)["ok"], cold.hard_error)
        self.assertEqual(verify_hard_geometry(spec, cold.poses), [])
        self.assertNotEqual(cold.poses, originals(spec))
        poses = io.load_poses_json(io.save_poses_json(self.work / "poses.json", cold.poses))
        self.assertEqual(poses, cold.poses)
        out = self.work / "out" / "cold.kicad_pcb"
        self.assert_reloaded(io.apply_poses_to_kicad(self.src, out, poses), spec, poses)

        # A user move pins C1; only C2 may leave its (deliberately illegal) start.
        poses["C2"] = Pose(-NM, -NM, 0.0)
        pin = ov.BoardOverrides(pin_poses={"C1": [43.000001, 34.555999, 90]}, dirty_parts=["C2"])
        edited, cfg, warm = ov.apply_overrides(spec, LOCAL, pin, warm_poses=poses)
        self.assertEqual(warm["C1"], Pose(43_000_001, 34_555_999, 90.0))
        self.assertTrue(edited.parts["C1"].fixed)
        inc = rf.solve_slime_incremental(edited, warm, cfg.dirty_parts, cfg)
        self.assertTrue(inc.hard_ok, inc.hard_error)
        self.assertEqual(verify_hard_geometry(edited, inc.poses), [])
        self.assertEqual({r for r in warm if inc.poses[r] != warm[r]}, {"C2"})
        out = out.with_name("pinned.kicad_pcb")
        self.assert_reloaded(io.apply_poses_to_kicad(self.src, out, inc.poses), spec, inc.poses)

        nudge = ov.BoardOverrides(nudge_mm={"C1": [-0.125, 0.000002, 180]}, dirty_parts=["C1"])
        edited, cfg, warm = ov.apply_overrides(spec, LOCAL, nudge, warm_poses=inc.poses)
        self.assertEqual(warm["C1"], Pose(42_875_001, 34_556_001, 270.0))
        nudged = rf.solve_slime_incremental(edited, config=cfg)
        self.assertTrue(nudged.hard_ok, nudged.hard_error)
        self.assertEqual(nudged.poses, warm)
        self.assertEqual(verify_hard_geometry(edited, nudged.poses), [])
        out = out.with_name("nudged.kicad_pcb")
        self.assert_reloaded(io.apply_poses_to_kicad(self.src, out, nudged.poses), spec, nudged.poses)

    def test_export_refuses_aliases_and_unknown_parts(self):
        link = self.work / "link.kicad_pcb"
        link.symlink_to(self.src)
        hard = self.work / "hard.kicad_pcb"
        hard.hardlink_to(self.src)
        for path in (self.src, link, hard):
            with self.subTest(path=path), self.assertRaises(ValueError):
                io.apply_poses_to_kicad(self.src, path, {"C1": Pose(1, 2, 3)})
        dst = self.work / "existing.kicad_pcb"
        dst.write_bytes(b"keep")
        with self.assertRaisesRegex(ValueError, "C777"):
            io.apply_poses_to_kicad(self.src, dst, {"C777": Pose(1, 2, 3)})
        self.assertEqual(dst.read_bytes(), b"keep")


def pt(x, y):
    return k.VECTOR2I(round(x * NM), round(y * NM))


def rectangle(parent, layer, x0, y0, x1, y1):
    shape = k.PCB_SHAPE(parent, k.SHAPE_T_RECT)
    shape.SetLayer(layer)
    shape.SetWidth(50_000)
    shape.SetStart(pt(x0, y0))
    shape.SetEnd(pt(x1, y1))
    parent.Add(shape)


@unittest.skipUnless(k, "needs KiCad 10 pcbnew")
class SyntheticKiCadTests(ScratchTest):
    def setUp(self):
        super().setUp()
        self.src = self.work / "synth.kicad_pcb"
        self.b = k.BOARD()
        self.b.SetCopperLayerCount(2)
        self.nets = {}
        rectangle(self.b, k.Edge_Cuts, 0, 0, 48, 26)
        rectangle(self.b, k.Edge_Cuts, 40, 20, 44, 23)

    def part(self, ref, x, y, nets=("",), *, back=False, drill=False, court=True, fab=False):
        f = k.FOOTPRINT(self.b)
        f.SetReference(ref)
        f.SetPosition(pt(x, y))
        if court:
            rectangle(f, k.F_CrtYd, x - 1, y - 1, x + len(nets), y + 1)
        if fab:
            rectangle(f, k.F_Fab, x - 0.9, y - 0.75, x + len(nets) - 0.1, y + 0.75)
        for i, name in enumerate(nets):
            d = k.PAD(f)
            d.SetNumber(str(i + 1))
            d.SetPosition(pt(x + i, y))
            d.SetShape(k.PAD_SHAPE_RECT)
            d.SetSize(pt(0.8, 0.7))
            d.SetLayerSet(k.PAD.PTHMask() if drill else k.PAD.SMDMask())
            d.SetAttribute(k.PAD_ATTRIB_PTH if drill else k.PAD_ATTRIB_SMD)
            if drill:
                d.SetDrillSize(pt(0.4, 0.4))
            if name:
                if name not in self.nets:
                    self.nets[name] = k.NETINFO_ITEM(self.b, name)
                    self.b.Add(self.nets[name])
                d.SetNet(self.nets[name])
            f.Add(d)
        self.b.Add(f)
        if back:
            f.Flip(f.GetPosition(), k.FLIP_DIRECTION_LEFT_RIGHT)
        return f

    def write(self):
        self.assertTrue(k.SaveBoard(str(self.src), self.b, True))
        return self.src

    def test_holes_fallback_fab_and_opposite_anchors(self):
        self.part("U1", 12, 12, ("/SPI_CLK", "GND", "BIAS"), court=False, fab=True)
        self.part("C1", 5, 5, ("BIAS", "GND"), court=False)
        self.part("U2", 12, 12, ("GND", "VBAT", "/SPI_CLK"), back=True)
        self.part("C2", 28, 11, ("VBAT", "GND"), back=True)
        board = io.load_kicad_board(self.write())
        self.assertEqual(set(board.parts), {"U1", "C1", "OPP_U2"})
        self.assertEqual(len(board.edge_poly.interiors), 1)
        self.assertFalse(board.allowed_poly.covers(sh.Point(39.75 * NM, 21 * NM)))
        u = board.parts["U1"]
        self.assertTrue(u.fab0.covers(sh.Point(12 * NM, 12 * NM)))
        self.assertTrue(u.court0.covers(u.fab0))
        for p in [u, board.parts["C1"]]:
            for d in p.pads:
                self.assertTrue(p.court0.covers(d.poly0))
        opp = board.parts["OPP_U2"]
        self.assertEqual(opp.face, "B")
        self.assertTrue(opp.fixed and opp.court0.is_empty)
        self.assertTrue(all(d.poly0.is_empty for d in opp.pads))
        self.assertEqual(board.obstacles, [])
        self.assertEqual(verify_hard_geometry(board, originals(board)), [])
        nets = {n.name: n for n in board.nets}
        self.assertIn(("OPP_U2", "3"), nets["/SPI_CLK"].pins)
        no_anchors = io.load_kicad_board(self.src, include_opposite_anchors=False)
        self.assertEqual(set(no_anchors.parts), {"U1", "C1"})
        back = io.load_kicad_board(self.src, "B")
        self.assertEqual(set(back.parts), {"U2", "OPP_U1", "C2"})
        self.assertEqual(verify_hard_geometry(back, originals(back)), [])

    @unittest.skipUnless(rf._LIBRARY.is_file(), "needs local libslime.so")
    def test_opposite_anchors_solver_and_back_face_export(self):
        self.part("U1", 10, 10, ("/SPI_CLK", "GND", "VCC"), court=False, fab=True)
        self.part("U2", 12, 12, ("GND", "VCC", "/SPI_CLK"), back=True)
        self.part("C2", 28, 11, ("VCC", "GND"), back=True, court=False)
        back = io.load_kicad_board(self.write(), face="B")
        solve = rf.solve_slime_portfolio(back, LOCAL)
        self.assertTrue(solve.hard_ok, solve.hard_error)
        self.assertEqual(verify_hard_geometry(back, solve.poses), [])
        self.assertEqual(solve.poses["OPP_U1"], originals(back)["OPP_U1"])
        self.assertNotIn("OPP_U1", ov.diagnose_result(back, solve)["suggested_dirty_parts"])
        target = {**originals(back), "U2": Pose(15_666_667, 10_999_999, 270.0)}
        dst = self.work / "back.kicad_pcb"
        io.apply_poses_to_kicad(self.src, dst, target)
        reloaded = io.load_kicad_board(dst, "B")
        self.assertEqual(verify_hard_geometry(back, originals(reloaded)), [])
        self.assertEqual(originals(reloaded)["OPP_U1"], target["OPP_U1"])
        for ref, pose in target.items():
            p = reloaded.parts[ref]
            self.assertLessEqual(max(abs(p.x0_nm - pose.x_nm), abs(p.y0_nm - pose.y_nm)), 1)
            self.assertEqual(p.ang0_deg % 360, pose.ang_deg % 360)
            for (d, x, y, _), actual in zip(part_pads_at(back.parts[ref], pose), p.pads, strict=True):
                self.assertEqual((d.num, x, y), (actual.num, actual.x0_nm, actual.y0_nm))

    def test_infer_net_tiers_and_weights(self):
        tier1 = (
            "Net-(U4-SW1)",
            "LX",
            "BST",
            "BOOT",
            "ANT",
            "/radio/RF_OUT",
            "XTAL1",
            "OSC_IN",
            "USB_D+",
            "DP",
            "DM",
        )
        tier2 = (
            "VBUS",
            "VBAT",
            "VDD",
            "VCC",
            "3V3",
            "5V",
            "I2S",
            "SPI",
            "I2C",
            "SDA",
            "SCL",
            "CLK",
            "MCLK",
            "BCLK",
            "HP_L",
            "DAC",
            "AMP",
            "DATA_P",
            "DATA_N",
        )
        tier3 = ("SWDIO", "OUT", "COUNT")
        for i, nets in enumerate((tier1, tier2, tier3)):
            self.part(f"R{i}", 3, 3 + i * 5, nets)
            self.part(f"R{i + 3}", 25, 3 + i * 5, nets)
        self.part("U1", 3, 18, ("/analog/BIAS", "VREF", "GND", "COUNT"))
        self.part("L1", 10, 18, ("/analog/BIAS", "COUNT"))
        self.part("C1", 16, 18, ("VREF", "GND"))
        self.part("C2", 22, 18, ("VREF", "GND"))
        spec = io.load_kicad_board(self.write())
        self.assertEqual(
            {n.name: (n.tier, n.weight) for n in spec.nets},
            {
                **dict.fromkeys((*tier1, "/analog/BIAS", "VREF"), (1, 16.0)),
                **dict.fromkeys(tier2, (2, 10.0)),
                **dict.fromkeys(tier3, (3, 4.0)),
                "GND": (3, 1.0),
            },
        )

    def test_locks_rule_areas_and_fixed_drills(self):
        for i, ref in enumerate(("J1", "P1", "CON1", "USB1", "SW1", "BTN1", "H1", "MH1", "TP1", "FID1")):
            self.part(ref, 3 + i * 4, 3, drill=ref == "H1")
        self.part("R1", 3, 12, drill=True)
        self.part("R2", 7, 12, drill=True, back=True)
        r3 = self.part("R3", 11, 12)
        # KiCad 10.0.6 does not serialize an individual pad lock.
        self.assertFalse(io._locked(r3))
        r3.Pads()[0].SetLocked(True)
        self.assertTrue(io._locked(r3))
        r3.SetLocked(True)
        group = k.PCB_GROUP(self.b)
        group.SetName("group")
        self.b.Add(group)
        group.AddItem(self.part("R4", 15, 12))
        for i, layer in enumerate((k.F_Cu, k.B_Cu, k.F_Cu, k.F_Cu)):
            z = k.ZONE(self.b)
            z.SetLayer(layer)
            z.SetIsRuleArea(True)
            z.SetDoNotAllowPads(i == 0)
            z.SetDoNotAllowFootprints(i in (1, 2))
            x = 22 + i * 4
            z.AddPolygon(k.VECTOR_VECTOR2I([pt(x, 10), pt(x + 2, 10), pt(x + 2, 12), pt(x, 12)]))
            self.b.Add(z)
        board = io.load_kicad_board(self.write())
        self.assertEqual([r for r, p in board.parts.items() if not p.fixed], ["R1"])
        self.assertEqual(sorted(o.kind for o in board.obstacles), ["drill", "drill", "rule", "rule"])
        for kind, xs in (("drill", [7, 27]), ("rule", [23, 31])):
            self.assertEqual(
                sorted(round(o.poly.centroid.x / NM) for o in board.obstacles if o.kind == kind), xs
            )
        self.assertEqual(verify_hard_geometry(board, originals(board)), [])
        unlocked = io.load_kicad_board(self.src, fix_locked=False, fix_connectors=False, fix_mounting=False)
        self.assertFalse(any(p.fixed for p in unlocked.parts.values()))
        self.assertEqual(sorted(o.kind for o in unlocked.obstacles), ["drill", "rule", "rule"])

    def test_unfix_and_pin_do_not_leave_stale_drills(self):
        self.part("H1", 12, 10, drill=True)
        self.part("J1", 20, 4, drill=True)
        self.part("H2", 33, 15, drill=True, back=True)
        spec = io.load_kicad_board(self.write())
        opts = ov.BoardOverrides(unfix_parts=["H1"], pin_poses={"J1": [25.0, 10.0, 180.0]})
        board, _, _ = ov.apply_overrides(spec, LOCAL, opts)
        self.assertEqual(len(spec.obstacles), 3)
        self.assertEqual(sorted(round(ob.poly.centroid.x / NM) for ob in board.obstacles), [25, 33])
        self.assertEqual(verify_hard_geometry(board, originals(board)), [])

    def test_refuse_routed_without_opt_in(self):
        self.part("R1", 5, 5)
        track = k.PCB_TRACK(self.b)
        track.SetStart(pt(1, 2))
        track.SetEnd(pt(2, 3))
        track.SetWidth(150_000)
        self.b.Add(track)
        with self.assertRaisesRegex(ValueError, "routed"):
            io.load_kicad_board(self.write())
        self.assertIn("R1", io.load_kicad_board(self.src, allow_routed=True).parts)


class OverrideTests(ScratchTest):
    def test_override_round_trip_and_no_shared_state(self):
        opts = ov.BoardOverrides.from_dict(
            {
                "dirty_parts": ["C1"],
                "pin_poses": {"U1": [11.0, 12.0, 90.0]},
                "hooks": ["test.py"],
                "solver": {"seeds": [3], "angle_mode": "octilinear"},
                "disable_default_hooks": True,
            }
        )
        data = opts.to_dict()
        data["pin_poses"]["U1"][1] = 100
        self.assertEqual(opts.pin_poses["U1"][1], 12.0)
        self.assertEqual(ov.BoardOverrides().dirty_parts, [])
        path = self.work / "more" / "overrides.json"
        opts.save(path)
        self.assertEqual(json.loads(path.read_text()), opts.to_dict())
        self.assertEqual(ov.BoardOverrides.load(path), opts)
        with self.assertRaisesRegex(ValueError, "pin_pose"):
            ov.BoardOverrides.from_dict({"pin_pose": {}})

    def test_pin_and_nudge_rebase_fab_court_and_copper(self):
        spec = make_two_onion_board()
        c1 = spec.parts["C1"]
        spec.parts["C1"] = replace(c1, fab0=c1.court0.buffer(-100_000))
        warm = originals(spec)
        warm["C2"] = Pose(9_012_345, 5_123_456, 90.0)
        before = dict(warm)
        opts = ov.BoardOverrides(
            pin_poses={"C1": [5.321321, 4.0, 90.0]}, nudge_mm={"C2": [-0.25, 0.000001, 90.0]}
        )
        changed, config, updated = ov.apply_overrides(spec, LOCAL, opts, warm_poses=warm)
        self.assertEqual(warm, before)
        self.assertEqual(updated["C1"], Pose(5_321_321, 4 * NM, 90.0))
        self.assertEqual(updated["C2"], Pose(8_762_345, 5_123_457, 180.0))
        self.assertIsNot(updated, warm)
        self.assertIsNot(config, LOCAL)
        for ref in ("C1", "C2"):
            old, new, pose = spec.parts[ref], changed.parts[ref], updated[ref]
            self.assertFalse(old.fixed)
            self.assertTrue(new.fixed and not new.can_rotate)
            self.assertEqual(originals(changed)[ref], pose)
            self.assertTrue(part_court_at(old, pose).equals(new.court0))
            if old.fab0 is not None:
                self.assertTrue(part_fab_at(old, pose).equals(new.fab0))
            for (_, x, y, poly), d in zip(part_pads_at(old, pose), new.pads, strict=True):
                self.assertEqual((d.x0_nm, d.y0_nm), (x, y))
                self.assertTrue(poly.equals(d.poly0))
        self.assertEqual(verify_hard_geometry(changed, updated), [])
        cold, _, no_warm = ov.apply_overrides(spec, LOCAL, opts)
        self.assertIsNone(no_warm)
        self.assertEqual(originals(cold)["C2"], Pose(8_750_000, 4_000_001, 90.0))

    def test_constraints_and_solver_knobs_are_independent(self):
        spec = make_two_onion_board()
        opts = ov.BoardOverrides(
            fix_parts=["R_LOAD"],
            unfix_parts=["J1"],
            allowed_angles={"C1": [90.0, 270.0]},
            explicit_nuclei=["U1", "U2"],
            rigid_couples=[["C3", "C4"]],
            net_weights={"IN_SIG": 19.5},
            net_tiers={"IN_SIG": 1},
            dirty_parts=["C1"],
            extra_keepouts=[
                {
                    "id": "foils",
                    "x0_mm": 1.0,
                    "y0_mm": 1.0,
                    "x1_mm": 2.0,
                    "y1_mm": 3.0,
                    "gap_mm": 0.125,
                    "kind": "service",
                }
            ],
            solver={
                "seeds": [7, 8],
                "angle_mode": "cardinal",
                "alns_budget_ms": 10.0,
                "porosity_strength": 0.5,
                "detour_grid_mm": 0.15,
                "remote_url": "local",
            },
        )
        warm = originals(spec)
        changed, config, updated = ov.apply_overrides(spec, rf.SlimeConfig(), opts, warm_poses=warm)
        self.assertTrue(changed.parts["R_LOAD"].fixed)
        self.assertFalse(changed.parts["J1"].fixed)
        self.assertTrue(changed.parts["J1"].can_rotate)
        self.assertEqual(changed.parts["C1"].allowed_angles, (90.0, 270.0))
        self.assertEqual(tuple(config.explicit_nuclei), ("U1", "U2"))
        self.assertEqual(tuple(map(tuple, config.explicit_couples)), (("C3", "C4"),))
        self.assertEqual(list(config.dirty_parts), ["C1"])
        self.assertEqual(updated, warm)
        self.assertEqual((changed.nets[0].weight, changed.nets[0].tier), (19.5, 1))
        (ob,) = changed.obstacles
        self.assertEqual((ob.id, ob.face, ob.gap_nm, ob.kind), ("foils", "F", 125_000, "service"))
        self.assertEqual(ob.poly.bounds, (NM, NM, 2 * NM, 3 * NM))
        self.assertEqual(list(config.seeds), [7, 8])
        for key, value in opts.solver.items():
            if key != "seeds":
                self.assertEqual(getattr(config, key), value)
        # Warm pose keeps C1 at native 0.0 deg while overrides restrict C1 to [90, 270]
        self.assertEqual(verify_hard_geometry(changed, updated), ["forbidden_angle:C1:0.0"])
        c1_pose = updated["C1"]
        legal = dict(updated)
        legal["C1"] = Pose(c1_pose.x_nm, c1_pose.y_nm, 90.0)
        self.assertEqual(verify_hard_geometry(changed, legal), [])
        changed.nets[0].pins.clear()
        changed.parts["U2"].pads.clear()
        self.assertEqual(spec, make_two_onion_board())

    def test_reject_unknown_and_invalid_constraints(self):
        spec = make_two_onion_board()
        for bad in (
            {"fix_parts": ["BAD"]},
            {"nudge_mm": {"C1": [1, 2]}},
            {"allowed_angles": {"U1": []}},
            {"net_weights": {"BAD": 3}},
            {"net_tiers": {"IN_SIG": 4}},
            {"solver": {"bad_field": 5}},
            {"extra_keepouts": [{"id": "bad", "x0_mm": 1, "x1_mm": 1, "y0_mm": 0, "y1_mm": 2}]},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ov.apply_overrides(spec, LOCAL, ov.BoardOverrides(**bad))


@unittest.skipUnless(rf._LIBRARY.is_file(), "needs local libslime.so")
class LocalSolverTests(ScratchTest):
    def test_incremental_freezes_clean_parts_and_repairs_rigid_partner(self):
        spec = make_two_onion_board()
        warm = originals(spec)
        clean_pose = Pose(25_000_013, 4_000_071, 180.0)
        warm["C3"] = clean_pose
        for ref in ("J1", "C1", "C2", "R_LOAD"):
            warm[ref] = Pose(-NM, -NM, 0.0)
        opts = ov.BoardOverrides(
            rigid_couples=[["C1", "C2"]],
            dirty_parts=["C1", "J1", "R_LOAD"],
            allowed_angles={"R_LOAD": [90.0]},
        )
        board, config, updated = ov.apply_overrides(spec, LOCAL, opts, warm_poses=warm)
        result = rf.solve_slime_incremental(board, config=config)
        self.assertTrue(result.hard_ok, result.hard_error)
        self.assertEqual(verify_hard_geometry(board, result.poses), [])
        self.assertEqual(result.poses["J1"], originals(spec)["J1"])
        self.assertEqual({r for r in updated if updated[r] != result.poses[r]}, {"C1", "C2", "R_LOAD"})
        self.assertEqual(result.poses["C3"], clean_pose)
        self.assertEqual(result.poses["R_LOAD"].ang_deg, 90.0)
        self.assertEqual(result.poses["C2"].x_nm - result.poses["C1"].x_nm, 3 * NM)
        self.assertEqual(result.poses["C2"].y_nm, result.poses["C1"].y_nm)

    def test_diagnostics_sort_endpoints_margins_and_starter_replay(self):
        spec = make_two_onion_board()
        res = rf.solve_slime_portfolio(spec, LOCAL)
        self.assertTrue(res.hard_ok, res.hard_error)
        self.assertEqual(verify_hard_geometry(spec, res.poses), [])
        report = ov.diagnose_result(spec, res)
        self.assertTrue(report["ok"])
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        self.assertEqual(report["summary"]["weighted_hpwl_mm"], res.metrics["weighted_hpwl_mm"])
        self.assertEqual(report["summary"]["stage_timings_ms"], res.timings)
        self.assertEqual(len(report["tight_clearances"]), 5)
        self.assertEqual(len(report["trouble_branches"]), 5)
        self.assertNotIn("J1", report["suggested_dirty_parts"])
        starter = ov.BoardOverrides.from_dict(report["starter_overrides"])
        self.assertEqual(starter.dirty_parts, report["suggested_dirty_parts"])
        self.assertEqual(starter.to_dict(), report["starter_overrides"])
        self.assertTrue(starter.dirty_parts)
        board, config, updated = ov.apply_overrides(spec, LOCAL, starter, warm_poses=res.poses)
        replay = rf.solve_slime_incremental(board, config=config)
        self.assertTrue(replay.hard_ok, replay.hard_error)
        self.assertEqual(verify_hard_geometry(board, replay.poses), [])
        for r in board.parts.keys() - set(config.dirty_parts):
            self.assertEqual(updated[r], replay.poses[r])

        # Use real branch IDs (SL01 insertion indices, not alphabetical order).
        branches = res.detour_results
        worst = replace(branches["auto:6:2:9"], found=False, detour_ratio=float("inf"))
        two = replace(branches["auto:0:1:0"], detour_ratio=2.0, via_count=2)
        one = replace(branches["auto:1:1:3"], detour_ratio=2.0, via_count=1)
        short = replace(branches["auto:1:1:4"], detour_ratio=1.0, via_count=7)
        trouble = replace(res.route_summary, results=[short, one, worst, two], unroutable_count=1)
        report = ov.diagnose_result(spec, replace(res, route_summary=trouble), top_k=3)
        self.assertFalse(report["ok"])
        self.assertEqual(
            [r["branch_id"] for r in report["trouble_branches"]], [r.branch_id for r in (worst, two, one)]
        )
        self.assertTrue({"U2", "R_LOAD", "U1", "C1"}.issubset(report["suggested_dirty_parts"]))
        json.dumps(report, allow_nan=False)
        for changed in (
            replace(res, hard_ok=False),
            replace(res, route_summary=replace(res.route_summary, overlap_cells=1)),
        ):
            self.assertFalse(ov.diagnose_result(spec, changed)["ok"])

    def test_report_missing_pose_is_still_json(self):
        spec = make_two_onion_board()
        result = rf.solve_slime_portfolio(spec, replace(LOCAL, compute_metrics=False))
        del result.poses["C1"]
        result.hard_ok = False
        result.hard_error = "reference set mismatch"
        report = ov.diagnose_result(spec, result)
        self.assertFalse(report["ok"])
        self.assertIsNone(report["summary"]["weighted_hpwl_mm"])
        self.assertEqual(report["summary"]["hard_error"], result.hard_error)
        json.dumps(report, allow_nan=False)

    def test_margins_use_result_geometry_and_native_exceptions(self):
        spec = make_two_onion_board()
        poses = originals(spec)
        # Two native neighboring caps have a relaxed requirement; a moved part does not.
        spec.fixed_pair_exceptions[("C1", "C2")] = 10_000
        p = spec.parts["C2"]
        q = Pose(7_900_000, p.y0_nm, 0.0)
        spec.parts["C2"] = ov._pin(p, q)
        poses["C2"] = q
        result = rf.solve_slime_incremental(spec, poses, [], replace(LOCAL, compute_metrics=False))
        self.assertTrue(result.hard_ok, result.hard_error)
        report = ov.diagnose_result(spec, result, top_k=1)
        self.assertEqual(
            report["tight_clearances"],
            [{"ref_a": "C1", "ref_b": "C2", "gap_mm": 0.10, "required_mm": 0.01, "margin_mm": 0.09}],
        )
        self.assertEqual(
            report["summary"]["weighted_hpwl_mm"], architectural_metrics(spec, poses)["weighted_hpwl_mm"]
        )
        result.poses["C1"] = replace(poses["C1"], x_nm=6_090_000)
        (row,) = ov.diagnose_result(spec, result, top_k=1)["tight_clearances"]
        self.assertEqual((row["gap_mm"], row["required_mm"], row["margin_mm"]), (0.01, 0.08, -0.07))
        self.assertEqual(ov.diagnose_result(spec, result, top_k=0)["suggested_dirty_parts"], [])
