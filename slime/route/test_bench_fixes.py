"""Regression tests for Zap25 benchmark default-behavior & DRC parity fixes."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import shapely as sh

from slime.route.config import RouteConfig
from slime.route.extract import ExtractedBoard
from slime.route.physarum import MAX_PHYSARUM_ELEMENTS, solve_physarum_nlayer
from slime.route.solver import auto_configure_board
from slime.route.widen import widen_tracks_continuous
from slime.sexpr_io import parse_kicad_dru


def _make_eb(tmp_dir: Path, **overrides) -> ExtractedBoard:
    board_poly = sh.box(0.0, 0.0, 40.0, 40.0)
    defaults = dict(
        pcb_path=tmp_dir / "board.kicad_pcb",
        copper_count=4,
        route_layers=["F.Cu", "In2.Cu", "In3.Cu", "B.Cu"],
        route_layer_ids=[0, 2, 3, 31],
        plane_nets={"GND": ["In1.Cu"], "/PoE_5V": ["In3.Cu"], "/CM5_5V": ["In3.Cu"]},
        pour_nets={"GND", "/CM5_3V3", "/PoE_5V", "/CM5_5V"},
        pour_layers={"GND": {"F.Cu", "B.Cu"}, "/CM5_3V3": {"In2.Cu"}},
        pour_polys={},
        step_um=100,
        clearance_um=125,
        width_um=[120, 210, 300, 450, 700],
        via_od_um=400,
        via_drill_um=200,
        hole_clr_um=250,
        hole_to_hole_um=250,
        edge_clr_um=300,
        board_poly=board_poly,
        x0_mm=0.0,
        y0_mm=0.0,
        W=400,
        H=400,
        static=np.zeros((6, 4, 400, 400), dtype=np.int16),
        pads={},
        net_ids={"GND": 1, "/PoE_5V": 2, "/CM5_5V": 3, "/CM5_3V3": 4, "/SD_PWR_ON": 5, "/PCIe_PWR_EN": 6},
        id_to_net={1: "GND", 2: "/PoE_5V", 3: "/CM5_5V", 4: "/CM5_3V3", 5: "/SD_PWR_ON", 6: "/PCIe_PWR_EN"},
        net_pads={
            "GND": ["U1.1", "U2.1"],
            "/PoE_5V": ["U1.2", "U2.2"],
            "/CM5_5V": ["U1.3", "U2.3"],
            "/CM5_3V3": ["U1.4", "U2.4"],
            "/SD_PWR_ON": ["U1.5", "U2.5"],
            "/PCIe_PWR_EN": ["U1.6", "U2.6"],
        },
        pin_nodes={},
        pin_node_fallbacks=[],
        keep_tracks={},
        keep_vias=[],
        holes=[],
        via_exclude_extra=[],
    )
    defaults.update(overrides)
    return ExtractedBoard(**defaults)


class TestBenchFixes(unittest.TestCase):
    def test_parse_kicad_dru_scoped_netclass_widths(self) -> None:
        dru_text = (
            '(version 1)\n'
            '(rule "55Ohm-se_ADDR_outer"\n'
            '  (layer outer)\n'
            '  (condition "A.NetClass == \'55Ohm-se_ADDR\'")\n'
            '  (constraint track_width (min 0.18mm) (max 0.18mm)))\n'
            '(rule "55Ohm-se_ADDR_inner"\n'
            '  (layer inner)\n'
            '  (condition "A.NetClass == \'55Ohm-se_ADDR\'")\n'
            '  (constraint track_width (min 0.102mm) (max 0.102mm)))\n'
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "board.kicad_dru"
            p.write_text(dru_text, encoding="utf-8")
            s = parse_kicad_dru(p)
        self.assertEqual(
            s.netclass_min_widths_um,
            (("55Ohm-se_ADDR", "outer", 180), ("55Ohm-se_ADDR", "inner", 102)),
        )
        from slime.sexpr_io import resolve_scoped_layer_width_bounds
        bounds = resolve_scoped_layer_width_bounds(s, {"/WE": {"55Ohm-se_ADDR"}})
        self.assertEqual(bounds[("/WE", False)], (180, 180))
        self.assertEqual(bounds[("/WE", True)], (102, 102))

    def test_resolve_scoped_layer_width_bounds_min_only_does_not_cap_max(self) -> None:
        from slime.sexpr_io import DruRulesSummary, resolve_scoped_layer_width_bounds
        dru = DruRulesSummary(netclass_width_rules_um=(("PWR", "outer", 250, 0),))
        bounds = resolve_scoped_layer_width_bounds(dru, {"VBUS": {"PWR"}})
        self.assertEqual(bounds[("VBUS", False)], (250, 0))

    def test_effective_via_clearance_single_source_parity(self) -> None:
        from slime.route.extract import effective_via_clearance_mm, effective_via_clearance_um
        with tempfile.TemporaryDirectory() as td:
            eb = _make_eb(Path(td), clearance_um=125, hole_clr_um=250, via_od_um=400, via_drill_um=200)
            self.assertEqual(effective_via_clearance_um(eb), 150)
            self.assertAlmostEqual(effective_via_clearance_mm(eb), 0.150, places=6)

    def test_auto_configure_widens_poured_and_split_plane_power_skips_ctrl(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eb = _make_eb(Path(td))
            cfg = auto_configure_board(eb, RouteConfig(auto_config=True))
            self.assertNotIn("GND", cfg.target_widths_mm)
            self.assertNotIn("/SD_PWR_ON", cfg.target_widths_mm)
            self.assertNotIn("/PCIe_PWR_EN", cfg.target_widths_mm)
            self.assertGreaterEqual(cfg.target_widths_mm["/PoE_5V"], 0.70)
            self.assertGreaterEqual(cfg.target_widths_mm["/CM5_5V"], 0.70)
            self.assertGreaterEqual(cfg.target_widths_mm["/CM5_3V3"], 0.45)

    def test_auto_configure_reads_non_default_kicad_pro_netclass_width(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            (tdir / "board.kicad_pro").write_text(
                '{"net_settings":{"classes":['
                '{"name":"Default","track_width":0.15},'
                '{"name":"HEAVY","track_width":0.85}'
                ']}}',
                encoding="utf-8",
            )
            eb = _make_eb(
                tdir,
                net_ids={"/RAIL": 2},
                id_to_net={2: "/RAIL"},
                net_pads={"/RAIL": ["U1.1", "U2.1"]},
                net_classes={"/RAIL": {"HEAVY"}},
                plane_nets={},
                pour_nets=set(),
                pour_layers={},
            )
            cfg = auto_configure_board(eb, RouteConfig(auto_config=True))
            self.assertAlmostEqual(cfg.target_widths_mm["/RAIL"], 0.85, places=3)

    def test_widen_respects_via_hole_clearance(self) -> None:
        # via_od=0.40, via_drill=0.20, clr=0.125, hole_clr=0.250
        # Foreign via at y=20.47 from track y=20.00 -> center dist = 0.47 mm
        # Allowed track half-width <= 0.47 - (0.20/2 + 0.250) = 0.12 mm -> width <= 0.24 mm (NOT 0.29 mm from od/2+clr!)
        with tempfile.TemporaryDirectory() as td:
            eb = _make_eb(
                Path(td),
                step_um=100,
                clearance_um=125,
                via_od_um=400,
                via_drill_um=200,
                hole_clr_um=250,
            )
            tracks = [("/PoE_5V", 0, 0.12, (5.0, 20.0), (15.0, 20.0))]
            vias = [("GND", 10.0, 20.47)]
            out_tr, _ = widen_tracks_continuous(eb, tracks, vias, {"/PoE_5V": 1.0})
            w_out = out_tr[0][2]
            # Verify hole clearance against drill radius (0.10) + track half-width >= 0.250
            hole_gap = 0.47 - 0.10 - w_out / 2.0
            self.assertGreaterEqual(hole_gap, 0.250 - 1e-6)

    def test_physarum_nlayer_auto_coarsens_past_element_cap(self) -> None:
        # Verify the while-loop coarsens pitch cleanly without raising MAX_PHYSARUM_ELEMENTS
        from slime.route.extract import PadInfo
        with tempfile.TemporaryDirectory() as td:
            fake_currents = {f"N{i}": [("p1", 1.0), ("p2", -1.0)] for i in range(60)}
            eb_pads = {
                "p1": PadInfo(key="p1", ref="U1", num="1", net="N0", net_id=1, xy_mm=(10.0, 10.0), layers=[0], is_pth=False, cu_polys={}, drill_poly=None, clearance_mm=0.125),
                "p2": PadInfo(key="p2", ref="U2", num="1", net="N0", net_id=1, xy_mm=(110.0, 110.0), layers=[0], is_pth=False, cu_polys={}, drill_poly=None, clearance_mm=0.125),
            }
            eb = _make_eb(
                Path(td),
                board_poly=sh.box(0.0, 0.0, 120.0, 120.0),
                pads=eb_pads,
            )
            guide = solve_physarum_nlayer(
                eb,
                rule_keepouts=[],
                fp_bodies=[],
                fp_bodies_back=[],
                pitch_mm=0.05,
                n_iters=1,
                net_currents=fake_currents,
                remote_url="",
            )
            self.assertLessEqual(len(fake_currents) * guide.n_layers * guide.ny * guide.nx, MAX_PHYSARUM_ELEMENTS)


if __name__ == "__main__":
    unittest.main()
