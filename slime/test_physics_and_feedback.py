"""Tests for slime.sexpr_io, slime.physics surrogates, RF guard, and closed-loop Physarum feedback."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import shapely as sh

from slime.engine import SlimeConfig
from slime.model import NetSpec, Pose
from slime.pipeline import plan_board
from slime.physics import (
    audit_return_paths,
    build_return_path_cost_bias,
    estimate_board_loop_inductance,
    ipc2221_min_width_mm,
    ipc2221_via_max_current_a,
    rosa_grover_self_nh,
    snapshot_board_integrity,
    verify_board_integrity,
)
from slime.plugins import HookContext, rf_keepout_guard
from slime.route.physarum import solve_physarum_for_board_spec
from slime.sexpr_io import clone_non_keepout_zones_sexpr, parse_kicad_dru
from slime.test_fixtures import make_two_onion_board


class SexprAndDruTests(unittest.TestCase):
    def test_parse_kicad_dru_units_comments_and_severity(self):
        dru_txt = """
        # (rule ignored_comment (constraint hole_clearance (min 9.9mm)))
        (version 1)
        (rule "ignored_rule"
          (severity ignore)
          (constraint clearance (min 5.0mm)))
        (rule "general_hole"
          (constraint hole_clearance (min 10mil)))
        (rule "slot_only"
          (condition "A.Type == 'Slot'")
          (constraint hole_clearance (min 0.45mm)))
        (rule "hv_edge"
          (constraint edge_clearance (min 350um)))
        """
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.kicad_dru"
            p.write_text(dru_txt, encoding="utf-8")
            res = parse_kicad_dru(p)
        self.assertEqual(res.hole_clearance_um, 254)
        self.assertEqual(res.slot_hole_clearance_um, 450)
        self.assertEqual(res.clearance_um, 0)
        self.assertEqual(res.edge_clearance_um, 350)

    def test_clone_non_keepout_zones_skips_keepouts(self):
        src = '(kicad_pcb (zone (net 1) (net_name "GND")) (zone (keepout (tracks not_allowed))))'
        dst = '(kicad_pcb (footprint "R1"))'
        merged = clone_non_keepout_zones_sexpr(src, dst)
        self.assertIn('(net_name "GND")', merged)
        self.assertNotIn('keepout', merged)


class PhysicsSurrogateTests(unittest.TestCase):
    def test_inductance_ampacity_and_integrity(self):
        spec = make_two_onion_board()
        poses = {r: Pose(p.x0_nm, p.y0_nm, p.ang0_deg) for r, p in spec.parts.items()}
        ind = estimate_board_loop_inductance(spec, poses)
        self.assertGreater(ind["loop_inductance_nh"], 0.0)
        self.assertGreater(rosa_grover_self_nh(10.0, 0.25, 0.035), 0.0)
        self.assertGreater(ipc2221_min_width_mm(5.0), 1.5)
        self.assertLess(ipc2221_via_max_current_a(0.30), 2.0)
        digest = snapshot_board_integrity(spec)
        self.assertTrue(verify_board_integrity(digest, spec))

    def test_return_path_bias_and_audit(self):
        plane = sh.box(0.0, 0.0, 20.0, 20.0).difference(sh.box(8.0, 0.0, 10.0, 20.0))
        bias = build_return_path_cost_bias(20, 20, 2, 0.0, 0.0, 1.0, {0: plane})
        self.assertGreater(float(bias[0, 10, 8]), 1.5)
        self.assertEqual(float(bias[0, 10, 4]), 1.0)
        audit = audit_return_paths(
            tracks=[("CLK", 0, 0.2, (2.0, 5.0), (15.0, 5.0))],
            vias=[("CLK", 15.0, 5.0)],
            ref_plane_polys_by_layer={0: plane},
            fast_nets={"CLK"},
            return_via_coords=[(2.0, 5.0)],
        )
        self.assertFalse(audit["ok"])
        self.assertEqual(len(audit["split_crossings"]), 1)
        self.assertEqual(len(audit["missing_return_vias"]), 1)

    def test_route_inmem_fast_clock_net_with_gnd_pour_and_physarum(self):
        import numpy as np
        from slime.compat._board_builder import (
            NeutralBoardSpec,
            NeutralPadSpec,
            build_extracted_board,
        )
        from slime.route.config import RouteConfig
        from slime.route.solver import route_inmem

        board_poly = sh.box(0.0, 0.0, 16.0, 12.0)

        def _pad(ref: str, num: str, net: str, x: float, y: float) -> NeutralPadSpec:
            return NeutralPadSpec(
                key=f"{ref}.{num}",
                ref=ref,
                num=num,
                net=net,
                xy_mm=(x, y),
                layer_names=["F.Cu"],
                cu_polys_by_layer={"F.Cu": sh.box(x - 0.3, y - 0.3, x + 0.3, y + 0.3)},
            )

        nb = NeutralBoardSpec(
            source_path=Path("clk_return_test.kicad_pcb"),
            board_poly=board_poly,
            layer_names=["F.Cu", "B.Cu"],
            pads=[
                _pad("U1", "1", "BCLK", 3.0, 5.0),
                _pad("U1", "2", "GND", 3.0, 7.0),
                _pad("U2", "1", "BCLK", 13.0, 5.0),
                _pad("U2", "2", "GND", 13.0, 7.0),
            ],
            pour_nets={"GND"},
            pour_geoms={"GND": [("B.Cu", board_poly)]},
        )
        cfg = RouteConfig(
            step_um=200,
            max_iters=15,
            use_physarum=True,
            physarum_remote="local",
            physarum_pitch_mm=1.0,
            physarum_iters=4,
            auto_config=False,
            run_drc=False,
        )
        eb = build_extracted_board(nb, cfg)
        res = route_inmem(eb, cfg)
        self.assertTrue(res.converged)
        self.assertTrue(any(seg[0] == "BCLK" for seg in res.tracks))
        self.assertTrue(np.isfinite(sum(seg[2] for seg in res.tracks)))

    def test_rf_guard_excludes_control_false_positives(self):
        spec = make_two_onion_board()
        nets = [
            NetSpec("ANT_5G", 2, 5.0, [("U1", "1"), ("J1", "1")]),
            NetSpec("ANT_SEL", 2, 5.0, [("U1", "2"), ("C1", "1")]),
            NetSpec("/RADIO/RF_EN", 2, 5.0, [("U1", "3"), ("C2", "1")]),
        ]
        spec = replace(spec, nets=nets)
        ctx = HookContext(None, None, None)
        out_spec, _ = rf_keepout_guard.pre_condition(spec, SlimeConfig(), ctx)
        tiers = {n.name: n.tier for n in out_spec.nets}
        self.assertEqual(tiers["ANT_5G"], 1)
        self.assertEqual(tiers["ANT_SEL"], 2)
        self.assertEqual(tiers["/RADIO/RF_EN"], 2)


class ClosedLoopPhysarumTests(unittest.TestCase):
    def test_physarum_for_board_spec_and_plan_feedback(self):
        spec = make_two_onion_board()
        poses = {r: Pose(p.x0_nm, p.y0_nm, p.ang0_deg) for r, p in spec.parts.items()}
        guide, cong = solve_physarum_for_board_spec(spec, poses, remote_url="local")
        self.assertEqual(guide.backend, "scipy")
        self.assertGreater(len(guide.net_flow), 0)
        self.assertIn("R_BR", cong)

        cfg = SlimeConfig(seeds=(7,), num_threads=1, remote_url="local", enable_cg_alns=False, physarum_feedback_epochs=1)
        plan = plan_board(spec, config=cfg, verify=True)
        self.assertTrue(plan.result.hard_ok, plan.result.hard_error)
        self.assertIn("loop_inductance_nh", plan.result.metrics)


if __name__ == "__main__":
    unittest.main()
