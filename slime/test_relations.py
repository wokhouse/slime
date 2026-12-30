"""Unit tests for the typed Pin-Relation IR (`slime.relations`) and relation-driven packer (`slime.relation_pack`)."""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import shapely as sh

from slime.config import NM
from slime.engine import SlimeConfig
from slime.model import (
    BoardSpec,
    NetSpec,
    PadSpec,
    PartSpec,
    verify_hard_geometry,
)
from slime.pipeline import plan_board
from slime.relation_pack import RelationPackMetadata, solve_pin_relations
from slime.relations import PinRelationGraph, extract_pin_relations
from slime.schematic import load_schematic_graph


def _rect(cx_mm: float, cy_mm: float, w_mm: float, h_mm: float) -> sh.Polygon:
    return sh.box(
        round((cx_mm - w_mm / 2.0) * NM),
        round((cy_mm - h_mm / 2.0) * NM),
        round((cx_mm + w_mm / 2.0) * NM),
        round((cy_mm + h_mm / 2.0) * NM),
    )


def _two_pin(ref: str, cx: float, cy: float, n1: str, n2: str) -> PartSpec:
    return PartSpec(
        ref=ref,
        face="F",
        fixed=False,
        can_rotate=True,
        x0_nm=round(cx * NM),
        y0_nm=round(cy * NM),
        ang0_deg=0.0,
        court0=_rect(cx, cy, 1.8, 1.0),
        pads=[
            PadSpec("1", n1, round((cx - 0.55) * NM), round(cy * NM), _rect(cx - 0.55, cy, 0.5, 0.6)),
            PadSpec("2", n2, round((cx + 0.55) * NM), round(cy * NM), _rect(cx + 0.55, cy, 0.5, 0.6)),
        ],
        is_two_pin=True,
        role="passive",
        allowed_angles=(0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0),
    )


def _make_rich_circuit_and_sch(tmp_dir: Path):
    """Board exercising flying_cap, hot_loop, esd_guard, rc_snubber, resistor_ladder, decouples, series_inline, bus_bundle, power_stage."""
    board = sh.box(0, 0, 44 * NM, 32 * NM)
    allowed = board.buffer(-0.6 * NM, join_style="mitre")

    parts = {
        "J1": PartSpec(
            "J1", "F", True, False, 3 * NM, 16 * NM, 0.0, _rect(3, 16, 2.8, 7.0),
            [
                PadSpec("1", "VBUS", round(4.0 * NM), round(13.5 * NM), _rect(4.0, 13.5, 0.7, 0.6)),
                PadSpec("2", "TIP", round(4.0 * NM), round(15.5 * NM), _rect(4.0, 15.5, 0.7, 0.6)),
                PadSpec("3", "RING", round(4.0 * NM), round(17.5 * NM), _rect(4.0, 17.5, 0.7, 0.6)),
                PadSpec("4", "GND", round(4.0 * NM), round(19.0 * NM), _rect(4.0, 19.0, 0.7, 0.6)),
            ],
            False, "connector",
        ),
        "U1": PartSpec(
            "U1", "F", True, False, 38 * NM, 16 * NM, 0.0, _rect(38, 16, 5.0, 7.0),
            [
                PadSpec("1", "V33", round(36.0 * NM), round(13.5 * NM), _rect(36.0, 13.5, 0.6, 0.5)),
                PadSpec("2", "BCLK", round(36.0 * NM), round(15.0 * NM), _rect(36.0, 15.0, 0.6, 0.5)),
                PadSpec("3", "LRCLK", round(36.0 * NM), round(16.5 * NM), _rect(36.0, 16.5, 0.6, 0.5)),
                PadSpec("4", "TX_DRV", round(36.0 * NM), round(18.0 * NM), _rect(36.0, 18.0, 0.6, 0.5)),
                PadSpec("5", "GND", round(36.0 * NM), round(19.2 * NM), _rect(36.0, 19.2, 0.6, 0.5)),
            ],
            False, "ic",
        ),
        "U2": PartSpec(
            "U2", "F", False, True, 20 * NM, 8 * NM, 0.0, _rect(20, 8, 3.4, 3.0),
            [
                PadSpec("1", "VBUS", round(18.8 * NM), round(7.2 * NM), _rect(18.8, 7.2, 0.6, 0.5)),
                PadSpec("2", "GND", round(18.8 * NM), round(8.8 * NM), _rect(18.8, 8.8, 0.6, 0.5)),
                PadSpec("3", "V33", round(21.2 * NM), round(8.0 * NM), _rect(21.2, 8.0, 0.6, 0.5)),
                PadSpec("4", "FB_TAP", round(21.2 * NM), round(7.0 * NM), _rect(21.2, 7.0, 0.5, 0.4)),
            ],
            False, "ic",
        ),
        "U5": PartSpec(
            "U5", "F", False, True, 22 * NM, 22 * NM, 0.0, _rect(22, 22, 5.0, 5.0),
            [
                PadSpec("1", "V33", round(20.0 * NM), round(20.0 * NM), _rect(20.0, 20.0, 0.5, 0.5)),
                PadSpec("2", "CPCA", round(20.0 * NM), round(21.5 * NM), _rect(20.0, 21.5, 0.5, 0.5)),
                PadSpec("3", "CPCB", round(20.0 * NM), round(23.0 * NM), _rect(20.0, 23.0, 0.5, 0.5)),
                PadSpec("4", "VMID", round(20.0 * NM), round(24.0 * NM), _rect(20.0, 24.0, 0.5, 0.5)),
                PadSpec("5", "BCLK", round(24.0 * NM), round(20.0 * NM), _rect(24.0, 20.0, 0.5, 0.5)),
                PadSpec("6", "LRCLK", round(24.0 * NM), round(21.5 * NM), _rect(24.0, 21.5, 0.5, 0.5)),
                PadSpec("7", "RX_IN", round(24.0 * NM), round(23.0 * NM), _rect(24.0, 23.0, 0.5, 0.5)),
                PadSpec("8", "TIP", round(21.5 * NM), round(24.0 * NM), _rect(21.5, 24.0, 0.5, 0.5)),
                PadSpec("9", "RING", round(23.0 * NM), round(24.0 * NM), _rect(23.0, 24.0, 0.5, 0.5)),
                PadSpec("10", "GND", round(22.0 * NM), round(22.0 * NM), _rect(22.0, 22.0, 0.8, 0.8)),
            ],
            False, "ic",
        ),
        # 3-pin TVS ESD clamp on TIP/RING
        "D4": PartSpec(
            "D4", "F", False, True, 28 * NM, 8 * NM, 0.0, _rect(28, 8, 2.4, 2.0),
            [
                PadSpec("1", "TIP", round(27.2 * NM), round(7.4 * NM), _rect(27.2, 7.4, 0.5, 0.5)),
                PadSpec("2", "RING", round(27.2 * NM), round(8.6 * NM), _rect(27.2, 8.6, 0.5, 0.5)),
                PadSpec("3", "GND", round(28.8 * NM), round(8.0 * NM), _rect(28.8, 8.0, 0.5, 0.5)),
            ],
            False, "diode",
        ),
        # Flying cap across U5.2/U5.3
        "C16": _two_pin("C16", 12.0, 6.0, "CPCA", "CPCB"),
        # Hot-loop bias cap on U5.4
        "C19": _two_pin("C19", 12.0, 10.0, "VMID", "GND"),
        # Shared-rail V33 decoupling caps (intentionally native-placed near wrong ICs!)
        "C1": _two_pin("C1", 10.0, 25.0, "V33", "GND"),
        "C11": _two_pin("C11", 34.0, 6.0, "V33", "GND"),
        # RC Zobel snubber on TIP -> C21 -> ZL -> R43 -> GND
        "C21": _two_pin("C21", 30.0, 25.0, "TIP", "ZL"),
        "R43": _two_pin("R43", 30.0, 28.0, "ZL", "GND"),
        # Feedback resistor ladder on U2.4: V33 -> R31 -> FB_TAP -> R32 -> GND
        "R31": _two_pin("R31", 14.0, 25.0, "V33", "FB_TAP"),
        "R32": _two_pin("R32", 14.0, 28.0, "FB_TAP", "GND"),
        # Series inline damping resistor U1.4(output) --[R7]--> U5.7(input)
        "R7": _two_pin("R7", 10.0, 16.0, "TX_DRV", "RX_IN"),
    }

    nets = [
        NetSpec("VBUS", 2, 6.0, [("J1", "1"), ("U2", "1")]),
        NetSpec("V33", 2, 8.0, [("U2", "3"), ("U1", "1"), ("U5", "1"), ("C1", "1"), ("C11", "1"), ("R31", "1")]),
        NetSpec("GND", 1, 6.0, [("J1", "4"), ("U1", "5"), ("U2", "2"), ("U5", "10"), ("D4", "3"), ("C19", "2"), ("C1", "2"), ("C11", "2"), ("R43", "2"), ("R32", "2")]),
        NetSpec("CPCA", 1, 14.0, [("U5", "2"), ("C16", "1")]),
        NetSpec("CPCB", 1, 14.0, [("U5", "3"), ("C16", "2")]),
        NetSpec("VMID", 1, 10.0, [("U5", "4"), ("C19", "1")]),
        NetSpec("BCLK", 2, 8.0, [("U1", "2"), ("U5", "5")]),
        NetSpec("LRCLK", 2, 8.0, [("U1", "3"), ("U5", "6")]),
        NetSpec("TX_DRV", 2, 6.0, [("U1", "4"), ("R7", "1")]),
        NetSpec("RX_IN", 2, 6.0, [("R7", "2"), ("U5", "7")]),
        NetSpec("TIP", 2, 8.0, [("J1", "2"), ("D4", "1"), ("U5", "8"), ("C21", "1")]),
        NetSpec("RING", 2, 8.0, [("J1", "3"), ("D4", "2"), ("U5", "9")]),
        NetSpec("ZL", 3, 4.0, [("C21", "2"), ("R43", "1")]),
        NetSpec("FB_TAP", 1, 10.0, [("U2", "4"), ("R31", "2"), ("R32", "1")]),
    ]

    spec = BoardSpec(
        name="rich_rel",
        face="F",
        edge_poly=board,
        allowed_poly=allowed,
        parts=parts,
        obstacles=[],
        nets=nets,
        gap_nm=round(0.25 * NM),
        copper_gap_nm=round(0.15 * NM),
    )

    sch = tmp_dir / "rich.kicad_sch"
    sch.write_text(
        """(kicad_sch (version 20260101)
  (uuid "33333333-3333-3333-3333-333333333333")
  (lib_symbols
    (symbol "L:U1"
      (symbol "U1_1_1"
        (pin power_in line (at 0 0 0) (length 1) (name "V33") (number "1"))
        (pin output line (at 0 2.54 0) (length 1) (name "TX_DRV") (number "4"))
      )
    )
    (symbol "L:U2"
      (symbol "U2_1_1"
        (pin power_in line (at 0 0 0) (length 1) (name "VBUS") (number "1"))
        (pin power_out line (at 0 2.54 0) (length 1) (name "V33") (number "3"))
      )
    )
    (symbol "L:U5"
      (symbol "U5_1_1"
        (pin power_in line (at 0 0 0) (length 1) (name "V33") (number "1"))
        (pin input line (at 0 2.54 0) (length 1) (name "RX_IN") (number "7"))
      )
    )
  )
  (symbol (lib_id "L:U1") (at 50 50 0) (unit 1) (property "Reference" "U1") (property "Value" "MCU"))
  (symbol (lib_id "L:C") (at 85 50 0) (unit 1) (property "Reference" "C1") (property "Value" "100n"))
  (symbol (lib_id "L:U2") (at 50 130 0) (unit 1) (property "Reference" "U2") (property "Value" "LDO"))
  (symbol (lib_id "L:U5") (at 50 220 0) (unit 1) (property "Reference" "U5") (property "Value" "CODEC"))
  (symbol (lib_id "L:C") (at 85 220 0) (unit 1) (property "Reference" "C11") (property "Value" "100n"))
  (symbol (lib_id "L:D") (at 120 220 0) (unit 1) (property "Reference" "D4") (property "Value" "PESD5V0S2BT"))
)
""",
        encoding="utf-8",
    )
    return spec, sch


class PinRelationIRTests(unittest.TestCase):
    def test_headless_import_and_type_hints(self):
        code = (
            "import sys, typing\n"
            "sys.modules['pcbnew'] = None\n"
            "sys.modules['PIL'] = None\n"
            "import slime.relations as rel\n"
            "import slime.relation_pack as rp\n"
            "for fn in (rel.extract_pin_relations, rp.solve_pin_relations):\n"
            "    typing.get_type_hints(fn)\n"
            "print('OK')\n"
        )
        proc = subprocess.run([sys.executable, "-B", "-c", code], cwd=str(ROOT), capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("OK", proc.stdout)

    def test_extracts_all_typed_pin_relations_and_schematic_decoupling(self):
        with TemporaryDirectory() as td:
            spec, sch = _make_rich_circuit_and_sch(Path(td))
            graph = load_schematic_graph(sch)
            ir = extract_pin_relations(spec, graph)
            self.assertIsInstance(ir, PinRelationGraph)

            counts = ir.to_dict()["relation_counts"]
            for expected_kind in (
                "flying_cap",
                "hot_loop",
                "esd_guard",
                "rc_snubber",
                "resistor_ladder",
                "decouples",
                "series_inline",
                "diff_pair",
                "bus_bundle",
                "power_stage",
            ):
                self.assertGreaterEqual(counts.get(expected_kind, 0), 1, f"missing {expected_kind} in {counts}")

            # Schematic row binding must override wrong native PCB coordinates
            self.assertEqual(ir.decoupling_owners.get("C1"), "U1")
            self.assertEqual(ir.decoupling_owners.get("C11"), "U5")
            # Flying cap must reference U5.2 and U5.3
            fly = ir.relations_by_kind("flying_cap")[0]
            self.assertIn("C16", fly.parts)
            self.assertEqual({p.to_str() for p in fly.src_pins}, {"U5.2", "U5.3"})
            # Series inline R7 must recognize U1.4 (output) as driver with bias=0.25
            ser = [r for r in ir.relations_by_kind("series_inline") if "R7" in r.parts][0]
            self.assertEqual(ser.src_pins[0].to_str(), "U1.4")
            self.assertAlmostEqual(ser.meta["driver_bias"], 0.25)

    def test_relation_pack_places_legally_without_voronoi_and_hugs_relations(self):
        with TemporaryDirectory() as td:
            spec, sch = _make_rich_circuit_and_sch(Path(td))
            graph = load_schematic_graph(sch)
            ir = extract_pin_relations(spec, graph)
            cfg = SlimeConfig(seeds=(42, 7), angle_mode="octilinear", alns_budget_ms=60.0, physarum_feedback_epochs=0)

            for mode in ("relations", "hybrid"):
                res, meta = solve_pin_relations(spec, ir, cfg, mode=mode)
                self.assertIsInstance(meta, RelationPackMetadata)
                self.assertTrue(res.hard_ok, f"{mode}: {res.hard_error}")
                self.assertEqual(verify_hard_geometry(spec, res.poses), [])
                self.assertEqual(res.voronoi_centers_mm, {})
                self.assertEqual(res.voronoi_weights_mm2, {})

                # Flying cap C16 must stay tight to U5
                d_fly = math.hypot(res.poses["C16"].x_nm - res.poses["U5"].x_nm, res.poses["C16"].y_nm - res.poses["U5"].y_nm) / NM
                self.assertLess(d_fly, 6.0, f"{mode}: C16 too far from U5 ({d_fly:.2f} mm)")
                # ESD clamp D4 must sit closer to connector J1 than to U1
                d_esd_j1 = math.hypot(res.poses["D4"].x_nm - res.poses["J1"].x_nm, res.poses["D4"].y_nm - res.poses["J1"].y_nm) / NM
                self.assertLess(d_esd_j1, 8.0, f"{mode}: D4 too far from J1 ({d_esd_j1:.2f} mm)")
                # Schematic decoupling caps C1->U1 and C11->U5 must hug their true schematic owners
                d_c1_u1 = math.hypot(res.poses["C1"].x_nm - res.poses["U1"].x_nm, res.poses["C1"].y_nm - res.poses["U1"].y_nm) / NM
                d_c11_u5 = math.hypot(res.poses["C11"].x_nm - res.poses["U5"].x_nm, res.poses["C11"].y_nm - res.poses["U5"].y_nm) / NM
                self.assertLess(d_c1_u1, 6.5, f"{mode}: C1 too far from U1 ({d_c1_u1:.2f} mm)")
                self.assertLess(d_c11_u5, 6.5, f"{mode}: C11 too far from U5 ({d_c11_u5:.2f} mm)")

    def test_reused_subsheet_instances_and_rot_then_mirror_wires(self):
        """Reused child schematic resolves separate refdes per instance AND rotated+mirrored pin wires."""
        with TemporaryDirectory() as td:
            d = Path(td)
            root = d / "top.kicad_sch"
            child = d / "amp.kicad_sch"
            root.write_text(
                """(kicad_sch (version 20260101)
  (uuid "00000000-0000-0000-0000-000000000001")
  (sheet (at 20 20) (size 30 20)
    (uuid "00000000-0000-0000-0000-0000000000aa")
    (property "Sheetname" "ChA")
    (property "Sheetfile" "amp.kicad_sch"))
  (sheet (at 70 20) (size 30 20)
    (uuid "00000000-0000-0000-0000-0000000000bb")
    (property "Sheetname" "ChB")
    (property "Sheetfile" "amp.kicad_sch"))
)
""",
                encoding="utf-8",
            )
            child.write_text(
                """(kicad_sch (version 20260101)
  (uuid "00000000-0000-0000-0000-000000000099")
  (lib_symbols
    (symbol "L:Asym"
      (symbol "Asym_1_1"
        (pin input line (at 2.54 5.08 0) (length 2.54) (name "A") (number "1"))
        (pin output line (at -2.54 0 180) (length 2.54) (name "B") (number "2"))
      )
    )
    (symbol "L:R"
      (symbol "R_1_1"
        (pin passive line (at 0 2.54 270) (length 1.27) (name "~") (number "1"))
        (pin passive line (at 0 -2.54 90) (length 1.27) (name "~") (number "2"))
      )
    )
  )
  (symbol (lib_id "L:Asym") (at 50 50 90) (mirror x) (unit 1)
    (property "Reference" "U201") (property "Value" "AMP")
    (instances
      (project "top"
        (path "/00000000-0000-0000-0000-000000000001/00000000-0000-0000-0000-0000000000aa" (reference "U201") (unit 1))
        (path "/00000000-0000-0000-0000-000000000001/00000000-0000-0000-0000-0000000000bb" (reference "U301") (unit 1))
      )
    )
  )
  (symbol (lib_id "L:R") (at 35 55.08 0) (unit 1)
    (property "Reference" "R201") (property "Value" "10k")
    (instances
      (project "top"
        (path "/00000000-0000-0000-0000-000000000001/00000000-0000-0000-0000-0000000000aa" (reference "R201") (unit 1))
        (path "/00000000-0000-0000-0000-000000000001/00000000-0000-0000-0000-0000000000bb" (reference "R301") (unit 1))
      )
    )
  )
  (wire (pts (xy 35 52.54) (xy 44.92 52.54)))
)
""",
                encoding="utf-8",
            )
            graph = load_schematic_graph(root)
            self.assertEqual(len(graph.sheets), 3)
            self.assertEqual(graph.symbols["U201"].sheet_name, "ChA")
            self.assertEqual(graph.symbols["U301"].sheet_name, "ChB")
            edge_pairs = {(a, b) for a, b, _, _ in graph.wire_edges} | {(b, a) for a, b, _, _ in graph.wire_edges}
            self.assertIn(("U201", "R201"), edge_pairs)
            self.assertIn(("U301", "R301"), edge_pairs)
            self.assertNotIn(("U201", "R301"), edge_pairs)

    def test_plan_board_cpp_sl02_and_relations_py_integration(self):
        from slime import engine

        with TemporaryDirectory() as td:
            d = Path(td)
            spec, sch = _make_rich_circuit_and_sch(d)
            graph = load_schematic_graph(sch)
            ir = extract_pin_relations(spec, graph)
            hints = ir.to_engine_hints()
            cfg = SlimeConfig(seeds=(42, 7), angle_mode="octilinear", alns_budget_ms=40.0, physarum_feedback_epochs=0)
            req = engine.encode_board_request(spec, SlimeConfig(seeds=(42,), relation_hints=hints), mode=0)
            self.assertTrue(req.startswith(b"SL02"))

            # Pure-Python fallback mode always works even without libslime.so
            art_py = plan_board(
                spec,
                out_dir=d / "out_py",
                disable_default_hooks=True,
                config=cfg,
                placer="relations_py",
                schematic=sch,
            )
            self.assertTrue(art_py.result.hard_ok, art_py.result.hard_error)
            self.assertEqual(art_py.report["mode"], "relations_py")
            self.assertIn("pin_relations", art_py.report)

            # Native C++20 SL02 mode (when libslime.so is built)
            if engine._LIBRARY.is_file():
                art_cpp = plan_board(
                    spec,
                    out_dir=d / "out_cpp",
                    disable_default_hooks=True,
                    config=cfg,
                    placer="cpp",
                    schematic=sch,
                )
                self.assertTrue(art_cpp.result.hard_ok, art_cpp.result.hard_error)
                self.assertEqual(art_cpp.report["mode"], "portfolio")
                self.assertEqual(art_cpp.report["pin_relations"]["mode"], "cpp_sl02")
                self.assertEqual(verify_hard_geometry(spec, art_cpp.result.poses), [])
                # Schematic SL02 hints must pull C1 to U1 and C11 to U5 despite swapped native coords
                d_c1 = math.hypot(
                    art_cpp.result.poses["C1"].x_nm - art_cpp.result.poses["U1"].x_nm,
                    art_cpp.result.poses["C1"].y_nm - art_cpp.result.poses["U1"].y_nm,
                ) / NM
                d_c11 = math.hypot(
                    art_cpp.result.poses["C11"].x_nm - art_cpp.result.poses["U5"].x_nm,
                    art_cpp.result.poses["C11"].y_nm - art_cpp.result.poses["U5"].y_nm,
                ) / NM
                self.assertLess(d_c1, 6.5, f"C++ SL02: C1 drifted from U1 ({d_c1:.2f} mm)")
                self.assertLess(d_c11, 6.5, f"C++ SL02: C11 drifted from U5 ({d_c11:.2f} mm)")

            with self.assertRaises(ValueError):
                plan_board(spec, disable_default_hooks=True, placer="bogus")


if __name__ == "__main__":
    unittest.main()
