"""Comprehensive hermetic regression suite for P0/P1 hardening across Slime."""
from __future__ import annotations

import argparse
import io
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import shapely as sh

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slime import __main__ as slime_cli
from slime._kicad import (
    append_kicad_zones_sexpr,
    extract_kicad_zones_sexpr,
    strip_kicad_copper_sexpr,
)
from slime.config import KICAD_MAX_NM, NM, VERSION
from slime.detour import BranchSpec, DetourRouter
from slime.engine import (
    BranchRouteResult,
    NegotiatedSummary,
    RemoteSolverClient,
    SlimeConfig,
    SlimeResult,
    encode_board_request,
    solve_slime,
)
from slime.io_utils import (
    atomic_write_json,
    copy_kicad_sidecars,
    replace_dir_atomically,
)
from slime.model import (
    BoardSpec,
    MovingRuleSpec,
    NetSpec,
    ObstacleSpec,
    PadSpec,
    PartSpec,
    Pose,
    count_ratsnest_crossings,
    verify_hard_geometry,
)
from slime.nets import (
    classify_net_tier,
    classify_part_role,
    is_ground_net,
    is_rf_or_clock_net,
    signal_basename,
)
from slime.onion import (
    _solve_placement_physarum_1layer,
    peel_circuit_web,
    solve_onion_skin,
)
from slime.overrides import BoardOverrides, apply_overrides
from slime import plugins as plugin_mod
from slime.plugins import bus_corridor_polish
from slime.route import __main__ as route_cli
from slime.route.config import (
    RouteConfig,
    UnroutedNetFailure,
    add_route_cli_args,
    route_config_from_args,
)
from slime.route.extract import ExtractedBoard, PadInfo
from slime.route.kernel import KernelHandle
from slime.route import physarum as physarum_mod
from slime.route.physarum import (
    decode_physarum_response,
    encode_physarum_request,
    solve_physarum_2layer,
)
from slime.route.solver import route_inmem
from slime.route.straighten import (
    _is_octilinear,
    audit_octilinear_angles,
    enforce_octilinear_tracks,
    straighten_octilinear_chains,
)
from slime.synth import ModuleSpec, synthesize_macro_templates


def _rect_part(
    ref: str,
    x_mm: float,
    y_mm: float,
    w_mm: float = 2.0,
    h_mm: float = 1.0,
    *,
    ang: float = 0.0,
    fixed: bool = False,
    can_rotate: bool = True,
    role: str = "passive",
    pads: list[tuple[str, str, float, float, float, float]] | None = None,
    allowed_angles: tuple[float, ...] = (0.0, 90.0, 180.0, 270.0),
    is_two_pin: bool | None = None,
) -> PartSpec:
    x0 = round(x_mm * NM)
    y0 = round(y_mm * NM)
    hw = round(w_mm * NM / 2)
    hh = round(h_mm * NM / 2)
    court = sh.box(x0 - hw, y0 - hh, x0 + hw, y0 + hh)
    fab = sh.box(x0 - hw * 0.85, y0 - hh * 0.85, x0 + hw * 0.85, y0 + hh * 0.85)
    pad_specs: list[PadSpec] = []
    if pads is None:
        dx = hw * 0.65
        pads = [
            ("1", "SIG1", -dx / NM, 0.0, 0.35, 0.35),
            ("2", "GND", dx / NM, 0.0, 0.35, 0.35),
        ]
    for idx, (num, net, px_off, py_off, pw, ph) in enumerate(pads):
        px = x0 + round(px_off * NM)
        py = y0 + round(py_off * NM)
        pp = sh.box(
            px - round(pw * NM / 2),
            py - round(ph * NM / 2),
            px + round(pw * NM / 2),
            py + round(ph * NM / 2),
        )
        pad_specs.append(PadSpec(num=num, net=net, x0_nm=px, y0_nm=py, poly0=pp, index=idx))
    two_pin = (len(pad_specs) == 2) if is_two_pin is None else is_two_pin
    return PartSpec(
        ref=ref,
        face="F",
        fixed=fixed,
        can_rotate=can_rotate,
        x0_nm=x0,
        y0_nm=y0,
        ang0_deg=ang,
        court0=court,
        pads=pad_specs,
        is_two_pin=two_pin,
        role=role,
        fab0=fab,
        allowed_angles=allowed_angles,
    )


def _simple_board(
    parts: dict[str, PartSpec],
    nets: list[NetSpec] | None = None,
    obstacles: list[ObstacleSpec] | None = None,
    moving_rules: list[MovingRuleSpec] | None = None,
    *,
    w_mm: float = 30.0,
    h_mm: float = 20.0,
    gap_nm: int = 250_000,
    copper_gap_nm: int = 150_000,
) -> BoardSpec:
    edge = sh.box(0, 0, round(w_mm * NM), round(h_mm * NM))
    allowed = edge.buffer(-500_000)
    return BoardSpec(
        name="hardening_test",
        face="F",
        edge_poly=edge,
        allowed_poly=allowed,
        parts=parts,
        obstacles=list(obstacles or []),
        nets=list(nets or []),
        gap_nm=gap_nm,
        copper_gap_nm=copper_gap_nm,
        moving_rules=list(moving_rules or []),
    )


def _make_dummy_eb(
    *,
    w_mm: float = 10.0,
    h_mm: float = 8.0,
    step_um: int = 200,
    route_layers: list[str] | None = None,
    board_poly: sh.Geometry | None = None,
    pads: dict[str, PadInfo] | None = None,
    net_ids: dict[str, int] | None = None,
    pin_nodes: dict[str, tuple[int, list[tuple[float, float]]]] | None = None,
    holes: list[sh.Geometry] | None = None,
    slot_holes: list[sh.Geometry] | None = None,
    slot_clr_mm: float = 0.0,
    pin_node_fallbacks: list[str] | None = None,
    width_um: list[int] | None = None,
    static: np.ndarray | None = None,
) -> ExtractedBoard:
    rl = list(route_layers or ["F.Cu", "B.Cu"])
    L = len(rl)
    ws = list(width_um or [160])
    K = len(ws)
    step_mm = step_um / 1000.0
    W = int(round(w_mm / step_mm)) + 1
    H = int(round(h_mm / step_mm)) + 1
    poly = board_poly if board_poly is not None else sh.box(0.0, 0.0, w_mm, h_mm)
    pad_map = dict(pads or {})
    nids = dict(net_ids or {})
    net_pads: dict[str, list[str]] = {}
    for pk, pi in pad_map.items():
        if pi.net:
            net_pads.setdefault(pi.net, []).append(pk)
            if pi.net not in nids:
                nids[pi.net] = len(nids) + 1
    id_to_net = {v: k for k, v in nids.items()}
    st = static if static is not None else np.zeros((K + 1, L, H, W), dtype=np.int16)
    return ExtractedBoard(
        pcb_path=Path("/nonexistent/hardening.kicad_pcb"),
        copper_count=L,
        route_layers=rl,
        route_layer_ids=list(range(L)),
        plane_nets={},
        pour_nets=set(),
        board_poly=poly,
        step_um=step_um,
        x0_mm=0.0,
        y0_mm=0.0,
        W=W,
        H=H,
        width_um=ws,
        clearance_um=150,
        via_od_um=400,
        via_drill_um=200,
        hole_clr_um=180,
        hole_to_hole_um=220,
        edge_clr_um=250,
        net_ids=nids,
        id_to_net=id_to_net,
        pads=pad_map,
        net_pads=net_pads,
        static=st,
        holes=list(holes or []),
        keep_tracks={i: [] for i in range(L)},
        keep_vias=[],
        via_exclude_extra=[],
        pin_nodes=dict(pin_nodes or {}),
        slot_holes=list(slot_holes or []),
        slot_clr_mm=slot_clr_mm,
        pin_node_fallbacks=list(pin_node_fallbacks or []),
    )


def _dummy_slime_result(worst_detour: float = 1.0) -> SlimeResult:
    br = BranchRouteResult(
        branch_id="b0",
        found=True,
        length_mm=1.0,
        straight_mm=1.0,
        straight_clear=True,
        detour_ratio=worst_detour,
        path_mm=[],
        via_count=0,
        congestion_cost=0.0,
    )
    return SlimeResult(
        poses={},
        owner1={},
        shell={},
        is_bridge={},
        voronoi_centers_mm={},
        voronoi_weights_mm2={},
        route_summary=NegotiatedSummary(
            unroutable_count=0,
            total_vias=0,
            worst_detour_ratio=worst_detour,
            mean_detour_ratio=worst_detour,
            overlap_cells=0,
            runtime_ms=1.0,
            results=[br],
        ),
        total_wl_mm=1.0,
        tier1_wl_mm=1.0,
        crossings=0,
        hard_ok=True,
        hard_error="",
        seed_used=1,
        alns_accepted=0,
        runtime_ms=1.0,
        timings={},
        metrics={},
    )


class LazyImportIsolationTests(unittest.TestCase):
    def test_imports_succeed_without_pcbnew_pil_fieldplace(self) -> None:
        script = "\n".join(
            [
                "import sys",
                "for mod in ('pcbnew', 'PIL', 'PIL.Image', 'fieldplace'):",
                "    sys.modules[mod] = None",
                "import slime",
                "import slime.route",
                "import slime.compat",
                "from slime.route.config import RouteConfig",
                "assert slime.__version__ == '0.2.0', slime.__version__",
                "schema = RouteConfig.to_json_schema()",
                "assert isinstance(schema, dict) and 'properties' in schema",
                "assert schema['additionalProperties'] is False",
            ]
        )
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = str(ROOT)
        proc = subprocess.run(
            [sys.executable, "-B", "-c", script],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}")


class NetsCentralizationTests(unittest.TestCase):
    def test_signal_basename_unwraps_hierarchy_and_net_auto_name(self) -> None:
        self.assertEqual(signal_basename("/sheet/sub/SIG"), "SIG")
        self.assertEqual(signal_basename("Net-(U4-SW1)"), "SW1")
        self.assertEqual(signal_basename("/power/Net-(U4-SW1)"), "SW1")
        self.assertEqual(signal_basename("PLAIN_NET"), "PLAIN_NET")
        self.assertEqual(signal_basename(""), "")

    def test_is_ground_net(self) -> None:
        for name in ("GND", "/GND", "AGND", "DGND", "PGND", "VSS", "gnd", "/sub/AGND_1"):
            self.assertTrue(is_ground_net(name), f"expected ground for {name!r}")
        for name in ("V33", "SIGNAL", "SDA", ""):
            self.assertFalse(is_ground_net(name), f"expected non-ground for {name!r}")

    def test_is_rf_or_clock_net_token_safe(self) -> None:
        for pos in ("ANT_IN", "RF_OUT", "XTAL1", "/rf/RF_OUT", "Net-(U1-XTAL1)", "ANT", "GPS_ANT", "RF"):
            self.assertTrue(is_rf_or_clock_net(pos), f"expected RF/clock for {pos!r}")
        for neg in ("/RF_STAGE/I2C_SDA", "RFID_EN", "RFU", "ANT_SEL", "RF_EN", "OSCAR"):
            self.assertFalse(is_rf_or_clock_net(neg), f"unexpected RF/clock match for {neg!r}")

    def test_classify_part_role(self) -> None:
        self.assertEqual(classify_part_role("PMIC1"), "ic")
        self.assertEqual(classify_part_role("PMIC1", pad_count=8), "ic")
        self.assertEqual(classify_part_role("HP1"), "part")
        for mref in ("MH1", "H1", "TP1"):
            self.assertEqual(classify_part_role(mref), "mounting", mref)
        for cref in ("J1", "USB1"):
            self.assertEqual(classify_part_role(cref), "connector", cref)

    def test_classify_net_tier_no_double_role_on_high_pin_r_part(self) -> None:
        # A resistor network R1 already promoted to role="ic" (e.g. >=5 pads) must NOT
        # simultaneously count as "passive" to self-promote an ordinary 2-pin net to tier 1.
        parts = {
            "R1": SimpleNamespace(role="ic"),
            "J1": SimpleNamespace(role="connector"),
            "C1": SimpleNamespace(role="passive"),
        }
        tier_self, _ = classify_net_tier("ORDINARY_NET", [("R1", "1"), ("R1", "2")], parts)
        self.assertEqual(tier_self, 3)
        tier_conn, _ = classify_net_tier("ORDINARY_NET", [("R1", "1"), ("J1", "1")], parts)
        self.assertEqual(tier_conn, 3)
        tier_pair, weight_pair = classify_net_tier("ORDINARY_NET", [("R1", "1"), ("C1", "1")], parts)
        self.assertEqual((tier_pair, weight_pair), (1, 16.0))


class IoUtilsTests(unittest.TestCase):
    def test_atomic_write_json_rejects_nan_and_cleans_tmp(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "bad.json"
            with self.assertRaises(ValueError):
                atomic_write_json(out, {"val": float("nan")})
            self.assertFalse(out.exists())
            self.assertEqual(list(Path(td).iterdir()), [])

    def test_copy_kicad_sidecars_only_matching_and_refuses_inplace(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src_dir = Path(td) / "src"
            dst_dir = Path(td) / "dst"
            src_dir.mkdir()
            pcb = src_dir / "board.kicad_pcb"
            pcb.write_text("(kicad_pcb)\n", encoding="utf-8")
            (src_dir / "board.kicad_pro").write_text("{}\n", encoding="utf-8")
            (src_dir / "board.kicad_dru").write_text("(version 1)\n", encoding="utf-8")
            # Unrelated sibling files that must NEVER be copied
            (src_dir / "huge_unrelated.bin").write_bytes(b"X" * 4096)
            (src_dir / "other.kicad_pro").write_text("{}\n", encoding="utf-8")

            copied = copy_kicad_sidecars(pcb, dst_dir)
            self.assertEqual(copied, dst_dir / "board.kicad_pcb")
            names = sorted(p.name for p in dst_dir.iterdir())
            self.assertEqual(names, ["board.kicad_dru", "board.kicad_pcb", "board.kicad_pro"])

            with self.assertRaises(ValueError):
                copy_kicad_sidecars(pcb, src_dir)

    def test_replace_dir_atomically_rejects_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            real_dir = Path(td) / "real"
            staged = Path(td) / "staged"
            link_dir = Path(td) / "link"
            real_dir.mkdir()
            staged.mkdir()
            (staged / "a.txt").write_text("ok", encoding="utf-8")
            link_dir.symlink_to(real_dir)
            with self.assertRaises(ValueError):
                replace_dir_atomically(staged, link_dir)
            self.assertTrue(staged.exists())
            self.assertTrue(link_dir.is_symlink())


class KicadSexprTests(unittest.TestCase):
    def test_strip_kicad_copper_sexpr_crlf_and_spaces(self) -> None:
        src = (
            "(kicad_pcb\r\n"
            "    (version 20240108)\r\n"
            "    (segment (start 0 0) (end 1 1) (width 0.2) (layer \"F.Cu\") (net 1))\r\n"
            "    (via (at 1 1) (size 0.4) (drill 0.2) (layers \"F.Cu\" \"B.Cu\") (net 1))\r\n"
            "    (arc (start 0 0) (mid 1 1) (end 2 0) (width 0.2) (layer \"F.Cu\") (net 1))\r\n"
            "    (footprint \"R_0402\")\r\n"
            ")\r\n"
        )
        stripped = strip_kicad_copper_sexpr(src)
        self.assertNotIn("(segment", stripped)
        self.assertNotIn("(via", stripped)
        self.assertNotIn("(arc", stripped)
        self.assertIn("(version 20240108)", stripped)
        self.assertIn('(footprint "R_0402")', stripped)

    def test_extract_and_append_kicad_zones_sexpr(self) -> None:
        src = (
            '(kicad_pcb\n'
            '  (version 20240108)\n'
            '  (zone\n'
            '    (net 1)\n'
            '    (net_name "weird (keepout net")\n'
            '    (layer "F.Cu")\n'
            '    (polygon (pts (xy 0 0) (xy 5 0) (xy 5 5) (xy 0 5)))\n'
            '    (filled_polygon (layer "F.Cu") (pts (xy 0 0) (xy 5 0) (xy 5 5)))\n'
            '  )\n'
            '  (zone\n'
            '    (net 0)\n'
            '    (layer "F.Cu")\n'
            '    (keepout (tracks not_allowed) (vias not_allowed))\n'
            '    (polygon (pts (xy 1 1) (xy 2 1) (xy 2 2) (xy 1 2)))\n'
            '  )\n'
            ') ; trailing comment with ) paren\n'
        )
        zones = extract_kicad_zones_sexpr(src, include_keepouts=False, strip_filled=True)
        self.assertEqual(len(zones), 1)
        self.assertIn('weird (keepout net', zones[0])
        self.assertNotIn("(filled_polygon", zones[0])

        target = '(kicad_pcb\n  (version 20240108)\n) ; keep trailing ) comment\n'
        merged = append_kicad_zones_sexpr(target, zones)
        zone_idx = merged.index("(zone")
        comment_idx = merged.index("; keep trailing ) comment")
        close_idx = merged.rfind(")", 0, comment_idx)
        self.assertLess(zone_idx, close_idx)
        self.assertLess(close_idx, comment_idx)
        self.assertEqual(merged.count("(zone"), 1)


class PlacementHardeningTests(unittest.TestCase):
    def test_synth_default_gap_produces_non_native_and_no_double_buffer(self) -> None:
        # Place U1 away from origin to also verify moving-rule translation into IC-local frame.
        ic = _rect_part(
            "U1",
            12.0,
            8.0,
            4.0,
            4.0,
            role="ic",
            is_two_pin=False,
            pads=[
                ("1", "N1", -1.8, -1.0, 0.4, 0.4),
                ("2", "N2", 1.8, -1.0, 0.4, 0.4),
                ("3", "N3", 0.0, 1.8, 0.4, 0.4),
                ("4", "GND", 0.0, -1.8, 0.4, 0.4),
            ],
        )
        c1 = _rect_part("C1", 17.0, 8.0, 1.6, 0.8, pads=[("1", "N1", -0.5, 0.0, 0.3, 0.3), ("2", "GND", 0.5, 0.0, 0.3, 0.3)])
        c2 = _rect_part("C2", 20.0, 8.0, 1.6, 0.8, pads=[("1", "N2", -0.5, 0.0, 0.3, 0.3), ("2", "GND", 0.5, 0.0, 0.3, 0.3)])
        c3 = _rect_part("C3", 17.0, 11.0, 1.6, 0.8, pads=[("1", "N3", -0.5, 0.0, 0.3, 0.3), ("2", "GND", 0.5, 0.0, 0.3, 0.3)])
        nets = [
            NetSpec("N1", 1, 16.0, [("U1", "1"), ("C1", "1")]),
            NetSpec("N2", 1, 16.0, [("U1", "2"), ("C2", "1")]),
            NetSpec("N3", 1, 16.0, [("U1", "3"), ("C3", "1")]),
            NetSpec("GND", 3, 1.0, [("U1", "4"), ("C1", "2"), ("C2", "2"), ("C3", "2")]),
        ]
        # Attach a moving rule protruding 0.5 mm past U1's East edge (at x=14.0..14.5 mm) with gap_nm=600_000.
        mr = MovingRuleSpec(
            id="rule_u1_e",
            owners=("U1",),
            poly0=sh.box(14_000_000, 6_500_000, 14_500_000, 9_500_000),
            gap_nm=600_000,
        )
        spec = _simple_board({"U1": ic, "C1": c1, "C2": c2, "C3": c3}, nets=nets, moving_rules=[mr], gap_nm=250_000)
        mod = ModuleSpec(id="M1", anchor_ic="U1", members=("U1", "C1", "C2", "C3"))
        tpls = synthesize_macro_templates(spec, mod)
        non_native = [t for t in tpls if t.style != "native"]
        self.assertGreater(len(non_native), 0, "default gap_nm=250_000 must emit non-native templates")

        # Verify moving rule gap is respected without double-buffering (1*gap_nm <= d < 2*gap_nm).
        e_gaps: list[float] = []
        for t in non_native:
            u_pose = t.rel_poses["U1"]
            dx = u_pose.x_nm - ic.x0_nm
            dy = u_pose.y_nm - ic.y0_nm
            mp = sh.affinity.translate(mr.poly0, dx, dy)
            for ref in ("C1", "C2", "C3"):
                d = mp.distance(t.rel_courts[ref])
                self.assertGreaterEqual(d, mr.gap_nm - 1)
                if t.style.startswith("slime_"):
                    e_gaps.append(d)
        self.assertTrue(e_gaps)
        self.assertLess(min(e_gaps), 2 * mr.gap_nm, "moving rule must not be double-buffered")

    def test_verify_hard_geometry_rejects_angle_and_missing_owner(self) -> None:
        p1 = _rect_part("R1", 5.0, 5.0, allowed_angles=(0.0, 180.0))
        spec = _simple_board({"R1": p1})
        issues_ang = verify_hard_geometry(spec, {"R1": Pose(p1.x0_nm, p1.y0_nm, 90.0)})
        self.assertTrue(any(i.startswith("forbidden_angle:R1:") for i in issues_ang), issues_ang)

        spec_empty_owner = _simple_board(
            {"R1": p1},
            moving_rules=[MovingRuleSpec("mr0", (), sh.box(1_000_000, 1_000_000, 2_000_000, 2_000_000), 100_000)],
        )
        issues_empty = verify_hard_geometry(spec_empty_owner, {"R1": Pose(p1.x0_nm, p1.y0_nm, 0.0)})
        self.assertIn("moving_rule_missing_owner:mr0", issues_empty)

        spec_bad_owner = _simple_board(
            {"R1": p1},
            moving_rules=[MovingRuleSpec("mr1", ("NOPE",), sh.box(1_000_000, 1_000_000, 2_000_000, 2_000_000), 100_000)],
        )
        issues_bad = verify_hard_geometry(spec_bad_owner, {"R1": Pose(p1.x0_nm, p1.y0_nm, 0.0)})
        self.assertTrue(any(i.startswith("moving_rule_missing_owner:mr1:NOPE") for i in issues_bad), issues_bad)

    def test_count_ratsnest_crossings_exact_over_120mm(self) -> None:
        # Place two nets with large coordinates (> 120 mm) where float64 loses precision on products > 2^53.
        base = 120_000_000
        span = 100_000_000
        p_a1 = _rect_part("A1", 0, 0, pads=[("1", "N1", 0, 0, 0.1, 0.1)])
        p_a2 = _rect_part("A2", 0, 0, pads=[("1", "N1", 0, 0, 0.1, 0.1)])
        p_b1 = _rect_part("B1", 0, 0, pads=[("1", "N2", 0, 0, 0.1, 0.1)])
        p_b2 = _rect_part("B2", 0, 0, pads=[("1", "N2", 0, 0, 0.1, 0.1)])
        nets = [
            NetSpec("N1", 3, 1.0, [("A1", "1"), ("A2", "1")]),
            NetSpec("N2", 3, 1.0, [("B1", "1"), ("B2", "1")]),
        ]
        spec = _simple_board({"A1": p_a1, "A2": p_a2, "B1": p_b1, "B2": p_b2}, nets=nets, w_mm=300, h_mm=300)
        # Segment N1: (base, base) -> (base + span, base + span) [diagonal y = x]
        # Segment N2 passes through (base + 50_000_000, base + 50_000_000 + 1) -> NOT collinear, crosses if opposite endpoints straddle
        poses_cross = {
            "A1": Pose(base, base, 0.0),
            "A2": Pose(base + span, base + span, 0.0),
            "B1": Pose(base + span // 2, base + span // 2 + 1, 0.0),
            "B2": Pose(base + span // 2 + 1, base + span // 2, 0.0),
        }
        self.assertEqual(count_ratsnest_crossings(spec, poses_cross), 1)
        # Shift B2 by +1 nm in y so both endpoints lie strictly above y=x -> 0 crossings
        poses_no_cross = dict(poses_cross)
        poses_no_cross["B2"] = Pose(base + span // 2 + 1, base + span // 2 + 2, 0.0)
        self.assertEqual(count_ratsnest_crossings(spec, poses_no_cross), 0)

    def test_onion_empty_nuclei_and_physarum_cutouts_disconnected(self) -> None:
        # Only 2-pin movable passives -> all_nuclei is empty.
        r1 = _rect_part("R1", 5.0, 5.0, pads=[("1", "S1", -0.5, 0, 0.3, 0.3), ("2", "GND", 0.5, 0, 0.3, 0.3)])
        r2 = _rect_part("R2", 12.0, 5.0, pads=[("1", "S1", -0.5, 0, 0.3, 0.3), ("2", "GND", 0.5, 0, 0.3, 0.3)])
        nets = [
            NetSpec("S1", 3, 2.0, [("R1", "1"), ("R2", "1")]),
            NetSpec("GND", 3, 1.0, [("R1", "2"), ("R2", "2")]),
        ]
        spec = _simple_board({"R1": r1, "R2": r2}, nets=nets, w_mm=20.0, h_mm=12.0)
        web = peel_circuit_web(spec)
        self.assertEqual(web.all_nuclei, [])
        res = solve_onion_skin(spec, use_physarum=False)
        self.assertEqual(set(res.poses.keys()), {"R1", "R2"})

        # Board with a central hole/cutout AND a completely bisecting obstacle island split.
        left_island = sh.box(0, 0, 6_000_000, 10_000_000)
        right_island = sh.box(10_000_000, 0, 16_000_000, 10_000_000)
        edge_mp = sh.MultiPolygon([left_island, right_island])
        p_l1 = _rect_part("L1", 2.0, 3.0, pads=[("1", "S_L", 0, 0, 0.3, 0.3)])
        p_l2 = _rect_part("L2", 4.0, 7.0, pads=[("1", "S_L", 0, 0, 0.3, 0.3)])
        p_r1 = _rect_part("R1", 12.0, 3.0, pads=[("1", "S_R", 0, 0, 0.3, 0.3)])
        p_r2 = _rect_part("R2", 14.0, 7.0, pads=[("1", "S_R", 0, 0, 0.3, 0.3)])
        cut_obs = ObstacleSpec("hole_l", "F", sh.box(1_500_000, 4_500_000, 4_500_000, 5_500_000), 100_000, "drill")
        disc_spec = BoardSpec(
            name="disc",
            face="F",
            edge_poly=edge_mp,
            allowed_poly=edge_mp,
            parts={"L1": p_l1, "L2": p_l2, "R1": p_r1, "R2": p_r2},
            obstacles=[cut_obs],
            nets=[
                NetSpec("S_L", 2, 4.0, [("L1", "1"), ("L2", "1")]),
                NetSpec("S_R", 2, 4.0, [("R1", "1"), ("R2", "1")]),
            ],
            gap_nm=250_000,
            copper_gap_nm=150_000,
        )
        poses = {r: Pose(p.x0_nm, p.y0_nm, 0.0) for r, p in disc_spec.parts.items()}
        pad_lookup = {(r, pd.num): pd for r, p in disc_spec.parts.items() for pd in p.pads}
        out = _solve_placement_physarum_1layer(disc_spec, poses, {}, pad_lookup, pitch_mm=1.0, n_iters=6)
        assert out is not None
        vein, x0_p, y0_p, pitch_mm = out
        self.assertTrue(np.isfinite(vein).all())
        # Gap between islands (x=8mm) and cutout center (3, 5mm) must have zero vein.
        ix_gap = int((8.0 - x0_p) / pitch_mm)
        iy_mid = int((5.0 - y0_p) / pitch_mm)
        self.assertEqual(float(vein[iy_mid, ix_gap]), 0.0)
        ix_cut = int((3.0 - x0_p) / pitch_mm)
        self.assertEqual(float(vein[iy_mid, ix_cut]), 0.0)

    def test_detour_obstacles_diagonal_corner_and_validation(self) -> None:
        p1 = _rect_part("U1", 3.0, 5.0, w_mm=0.8, h_mm=0.8, pads=[("1", "SIG", 0, 0, 0.2, 0.2)])
        p2 = _rect_part("U2", 7.0, 5.0, w_mm=0.8, h_mm=0.8, pads=[("1", "SIG", 0, 0, 0.2, 0.2)])
        ob_rule = ObstacleSpec("k_rule", "F", sh.box(4_600_000, 4_000_000, 5_400_000, 6_000_000), 200_000, "rule")
        ob_svc = ObstacleSpec("k_svc", "F", sh.box(4_600_000, 1_500_000, 5_400_000, 3_000_000), 200_000, "service")
        spec = _simple_board({"U1": p1, "U2": p2}, obstacles=[ob_rule, ob_svc], w_mm=10.0, h_mm=10.0)

        with self.assertRaises(ValueError):
            DetourRouter(spec, grid_mm=0.0)
        with self.assertRaises(ValueError):
            DetourRouter(spec, grid_mm=-0.2)

        router = DetourRouter(spec, grid_mm=0.5)
        poses = {r: Pose(p.x0_nm, p.y0_nm, 0.0) for r, p in spec.parts.items()}
        ix_rule, iy_rule = router._xy_to_ij(5_000_000, 5_000_000)
        ix_svc, iy_svc = router._xy_to_ij(5_000_000, 2_250_000)
        self.assertTrue(router.static_blocked[iy_rule, ix_rule])
        self.assertTrue(router.static_blocked[iy_svc, ix_svc])

        br = BranchSpec("b1", "SIG", ("U1", "1"), ("U2", "1"), width_mm=0.2, front_only=True)
        with self.assertRaises(ValueError):
            router.route_branch(poses, br, window_margin_mm=-1.0)

        # Diagonal corner-cutting check: two obstacles touch diagonally at a pinch corner.
        # Build a tiny grid where start=(0,0) and goal=(1,1) are blocked diagonally by (1,0) and (0,1).
        p_s = _rect_part("S", 1.0, 1.0, w_mm=0.2, h_mm=0.2, pads=[("1", "SIG", 0, 0, 0.1, 0.1)])
        p_g = _rect_part("G", 2.0, 2.0, w_mm=0.2, h_mm=0.2, pads=[("1", "SIG", 0, 0, 0.1, 0.1)])
        spec_d = _simple_board({"S": p_s, "G": p_g}, w_mm=4.0, h_mm=4.0)
        dr = DetourRouter(spec_d, grid_mm=1.0)
        dr.static_blocked[:, :] = True
        si, sj = dr._xy_to_ij(p_s.x0_nm, p_s.y0_nm)
        gi, gj = dr._xy_to_ij(p_g.x0_nm, p_g.y0_nm)
        dr.static_blocked[sj, si] = False
        dr.static_blocked[gj, gi] = False
        res_d = dr.route_branch(
            {"S": Pose(p_s.x0_nm, p_s.y0_nm, 0.0), "G": Pose(p_g.x0_nm, p_g.y0_nm, 0.0)},
            BranchSpec("diag", "SIG", ("S", "1"), ("G", "1"), width_mm=0.1, front_only=True),
            window_margin_mm=1.0,
        )
        self.assertFalse(res_d.found, "diagonal step must not cut between two corner-touching obstacles")

    def test_overrides_unfix_pth_drill_promotion_and_validation(self) -> None:
        j1 = _rect_part("J1", 5.0, 5.0, fixed=True, can_rotate=False, role="connector")
        drill = ObstacleSpec("drill:J1:0", "F", sh.Point(5_000_000, 5_000_000).buffer(500_000), 200_000, "drill")
        spec = _simple_board({"J1": j1}, obstacles=[drill])
        cfg = SlimeConfig()

        board, _, _ = apply_overrides(spec, cfg, BoardOverrides(unfix_parts=["J1"]))
        self.assertFalse(board.parts["J1"].fixed)
        self.assertFalse(any(ob.id == "drill:J1:0" for ob in board.obstacles))
        promoted = [mr for mr in board.moving_rules if mr.id == "drill:J1:0"]
        self.assertEqual(len(promoted), 1)
        self.assertEqual(promoted[0].owners, ("J1",))
        self.assertFalse(promoted[0].keep_angle_fixed)

        # Reject coords exceeding KICAD_MAX_NM
        too_big_mm = (KICAD_MAX_NM + 10_000) / NM
        with self.assertRaises(ValueError):
            apply_overrides(spec, cfg, BoardOverrides(pin_poses={"J1": [too_big_mm, 5.0, 0.0]}))

        # Reject unfix_parts overlapping pin_poses / nudge_mm
        with self.assertRaises(ValueError):
            apply_overrides(spec, cfg, BoardOverrides(unfix_parts=["J1"], pin_poses={"J1": [5.0, 5.0, 0.0]}))
        with self.assertRaises(ValueError):
            apply_overrides(spec, cfg, BoardOverrides(unfix_parts=["J1"], nudge_mm={"J1": [1.0, 0.0, 0.0]}))

        # Reject string "42" or bool seeds
        with self.assertRaises(ValueError):
            apply_overrides(spec, cfg, BoardOverrides(solver={"seeds": "42"}))
        with self.assertRaises(ValueError):
            apply_overrides(spec, cfg, BoardOverrides(solver={"seeds": [True]}))

    def test_engine_rejects_bad_params_and_surfaces_decode_value_error(self) -> None:
        p1 = _rect_part("R1", 5.0, 5.0)
        spec = _simple_board({"R1": p1})
        for bad_cfg in (
            SlimeConfig(seeds=(True,)),
            SlimeConfig(seeds=(1.5,)),
            SlimeConfig(alns_budget_ms=-1.0),
            SlimeConfig(porosity_strength=float("nan")),
            SlimeConfig(detour_grid_mm=-0.1),
            SlimeConfig(pathfinder_iters=-1),
        ):
            with self.assertRaises(ValueError, msg=f"expected ValueError for {bad_cfg}"):
                encode_board_request(spec, bad_cfg)

        # Malformed remote decode must raise ValueError directly instead of triggering fallback/cooldown.
        class _BadClient:
            remote_url = "127.0.0.1:9999"
            is_connected = True

            def health(self) -> str:
                return "OK:1:1"

            def solve_binary(self, req: bytes) -> bytes:
                return b"BAD!"

            def close(self) -> None:
                pass

        with self.assertRaises(ValueError):
            solve_slime(spec, client=_BadClient())

    def test_plugins_ast_list_duplicate_name_and_nan_rank_key(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td) / "plugs"
            ext_dir = Path(td) / "ext"
            pdir.mkdir()
            ext_dir.mkdir()
            marker = Path(td) / "should_not_exist"
            (pdir / "safe_meta.py").write_text(
                f'"""Top doc."""\n'
                f'DESCRIPTION = "AST description"\n'
                f'from pathlib import Path\n'
                f'Path({str(marker)!r}).write_text("boom")\n'
                f'def rank_key(spec, result):\n'
                f'    return None\n',
                encoding="utf-8",
            )
            with mock.patch.object(plugin_mod, "_PLUGIN_DIR", pdir):
                rows = plugin_mod.list_plugins()
            self.assertFalse(marker.exists(), "list_plugins() must not execute module code")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["description"], "AST description")

            # Duplicate NAME collision outside _PLUGIN_DIR must raise ValueError.
            f1 = ext_dir / "one.py"
            f2 = ext_dir / "two.py"
            body = 'NAME = "colliding"\ndef rank_key(spec, result):\n    return None\n'
            f1.write_text(body, encoding="utf-8")
            f2.write_text(body, encoding="utf-8")
            with self.assertRaises(ValueError):
                plugin_mod.load_active_plugins([str(f1), str(f2)], include_defaults=False)

        # bus_corridor_polish.rank_key handles NaN without raising.
        key_nan = bus_corridor_polish.rank_key(None, _dummy_slime_result(float("nan")))
        key_ok = bus_corridor_polish.rank_key(None, _dummy_slime_result(1.2))
        self.assertTrue(math.isinf(key_nan[-1]) and key_nan[-1] > 0)
        self.assertLess(key_ok, key_nan)


class RoutingHardeningTests(unittest.TestCase):
    def test_kernel_handle_context_manager_and_validation(self) -> None:
        W, H, L = 12, 10, 2
        static = np.zeros((2, L, H, W), dtype=np.int16)
        with KernelHandle(W, H, L, 100, 150, [160], 400, 150, static) as kh:
            self.assertEqual(kh.available(1, 0).size, L * H * W)
            with self.assertRaises(ValueError):
                kh.paint(np.array([0, 1], np.int32), np.array([0], np.int32), +1)
            with self.assertRaises(ValueError):
                kh.conflicts(np.array([0], np.int32), np.array([2], np.int32), 0.0)
            with self.assertRaises(ValueError):
                kh.available(1, 2)
        with self.assertRaises(RuntimeError):
            kh.clear_history()

        with self.assertRaises(ValueError):
            KernelHandle(W, H, L, -100, 150, [160], 400, 150, static)
        with self.assertRaises(ValueError):
            KernelHandle(4, 4, 32, 100, 150, [160], 400, 150, np.zeros((2, 32, 4, 4), dtype=np.int16))
        with self.assertRaises(ValueError):
            KernelHandle(W, H, L, 100, 150, [160], 400, 150, np.zeros((1, L, H, W), dtype=np.int16))
        # Boundary: L=31 is accepted
        with KernelHandle(4, 4, 31, 100, 150, [160], 400, 150, np.zeros((2, 31, 4, 4), dtype=np.int16)) as kh31:
            self.assertEqual(kh31.L, 31)

    def test_physarum_disconnected_islands_codec_and_fallback_reason(self) -> None:
        island_a = sh.box(0.0, 0.0, 5.0, 5.0)
        island_b = sh.box(9.0, 0.0, 14.0, 5.0)
        poly = sh.MultiPolygon([island_a, island_b])
        pads = {
            "U1.1": PadInfo("U1.1", "U1", "1", "NET_A", 1, (1.0, 2.5), [0], {0: sh.Point(1.0, 2.5).buffer(0.2)}, None, False, 0.15),
            "U2.1": PadInfo("U2.1", "U2", "1", "NET_A", 1, (4.0, 2.5), [0], {0: sh.Point(4.0, 2.5).buffer(0.2)}, None, False, 0.15),
            "U3.1": PadInfo("U3.1", "U3", "1", "NET_B", 2, (10.0, 2.5), [0], {0: sh.Point(10.0, 2.5).buffer(0.2)}, None, False, 0.15),
            "U4.1": PadInfo("U4.1", "U4", "1", "NET_B", 2, (13.0, 2.5), [0], {0: sh.Point(13.0, 2.5).buffer(0.2)}, None, False, 0.15),
        }
        eb = _make_dummy_eb(
            w_mm=14.0,
            h_mm=5.0,
            step_um=250,
            board_poly=poly,
            pads=pads,
            pin_nodes={k: (0, []) for k in pads},
        )
        guide = solve_physarum_2layer(eb, pitch_mm=1.0, n_iters=6, remote_url="local")
        self.assertEqual(guide.backend, "scipy")
        self.assertIsNone(guide.fallback_reason)
        self.assertTrue(np.isfinite(guide.total_vein).all())
        self.assertIn("NET_A", guide.net_flow)
        self.assertIn("NET_B", guide.net_flow)

        # encode_physarum_request validations
        v = np.ones((2, 4, 4), dtype=np.uint8)
        r = np.ones((2, 4, 4), dtype=np.float32)
        s = np.zeros((1, 2, 4, 4), dtype=np.float32)
        with self.assertRaises(ValueError):
            encode_physarum_request(0, 4, 2, 1.0, 4, 1.2, 0.45, 2.8, v, r, s)
        with self.assertRaises(ValueError):
            encode_physarum_request(4, 4, 3, 1.0, 4, 1.2, 0.45, 2.8, v, r, s)
        r_nan = r.copy()
        r_nan[0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            encode_physarum_request(4, 4, 2, 1.0, 4, 1.2, 0.45, 2.8, v, r_nan, s)
        with mock.patch.object(physarum_mod, "MAX_WIRE_FRAME_BYTES", 64):
            with self.assertRaises(ValueError):
                encode_physarum_request(4, 4, 2, 1.0, 4, 1.2, 0.45, 2.8, v, r, s)

        # decode_physarum_response rejects negative dims and malformed payload
        with self.assertRaises(ValueError):
            decode_physarum_response(struct.pack("<4sIf", b"PHR1", 0, 1.0), -4, 4, 2, 1)
        with self.assertRaises(ValueError):
            decode_physarum_response(struct.pack("<4sIf", b"BAD!", 0, 1.0), 4, 4, 2, 1)

        # Unreachable remote records fallback_reason instead of swallowing silently
        def _boom(*args, **kwargs):
            raise ConnectionRefusedError("mock unreachable")

        with mock.patch.object(RemoteSolverClient, "physarum_binary", _boom):
            with mock.patch.object(RemoteSolverClient, "__enter__", lambda self: self):
                with mock.patch.object(RemoteSolverClient, "__exit__", lambda self, *exc: None):
                    g_fb = solve_physarum_2layer(eb, pitch_mm=1.0, n_iters=4, remote_url="127.0.0.1:1")
        self.assertEqual(g_fb.backend, "scipy")
        assert g_fb.fallback_reason is not None
        self.assertIn("ConnectionRefusedError", g_fb.fallback_reason)

    def test_straighten_short_non_octilinear_donor_protect_and_in1_slot_holes(self) -> None:
        # Short non-octilinear segment (dx=0.00011, dy=0.0002) must be flagged and mitered.
        seg = ("SIG", 0, 0.16, (2.0, 2.0), (2.00011, 2.0002))
        self.assertFalse(_is_octilinear(0.00011, 0.0002))
        non_oct, max_err = audit_octilinear_angles([seg])
        self.assertEqual(non_oct, 1)
        self.assertGreater(max_err, 10.0)

        eb = _make_dummy_eb(w_mm=12.0, h_mm=10.0)
        mitered, converted = enforce_octilinear_tracks(eb, [seg])
        self.assertEqual(converted, 1)
        self.assertEqual(audit_octilinear_angles(mitered)[0], 0)

        # Donor net protection in straighten_octilinear_chains
        stair = [
            ("DONOR", 0, 0.16, (2.0, 2.0), (4.0, 2.0)),
            ("DONOR", 0, 0.16, (4.0, 2.0), (4.0, 4.0)),
            ("DONOR", 0, 0.16, (4.0, 4.0), (6.0, 4.0)),
            ("FREE", 0, 0.16, (2.0, 7.0), (4.0, 7.0)),
            ("FREE", 0, 0.16, (4.0, 7.0), (4.0, 9.0)),
            ("FREE", 0, 0.16, (4.0, 9.0), (6.0, 9.0)),
        ]
        out_tr, _ = straighten_octilinear_chains(eb, stair, [], preseed_donor_nets=("DONOR",))
        donor_out = [t for t in out_tr if t[0] == "DONOR"]
        free_out = [t for t in out_tr if t[0] == "FREE"]
        self.assertEqual(donor_out, [t for t in stair if t[0] == "DONOR"])
        self.assertLess(len(free_out), 3)

        # slot_holes enforced on In1.Cu when slot_clr_mm > hole_clr_um / 1000
        slot = sh.box(3.6, 2.4, 4.4, 3.8)
        eb_in = _make_dummy_eb(
            w_mm=10.0,
            h_mm=8.0,
            route_layers=["F.Cu", "In1.Cu"],
            slot_holes=[slot],
            slot_clr_mm=0.60,
        )
        # U-detour wraps around the slot on both F.Cu (layer 0) and In1.Cu (layer 1).
        # The straight shortcut (2,2)->(6,2) passes 0.40 mm from the slot, which is legal
        # on F.Cu (no In*.Cu slot clearance) but violates slot_clr_mm (0.60 mm) on In1.Cu.
        chain_f = [
            ("SIG_F", 0, 0.16, (2.0, 2.0), (2.0, 5.0)),
            ("SIG_F", 0, 0.16, (2.0, 5.0), (6.0, 5.0)),
            ("SIG_F", 0, 0.16, (6.0, 5.0), (6.0, 2.0)),
        ]
        chain_in = [
            ("SIG_IN", 1, 0.16, (2.0, 2.0), (2.0, 5.0)),
            ("SIG_IN", 1, 0.16, (2.0, 5.0), (6.0, 5.0)),
            ("SIG_IN", 1, 0.16, (6.0, 5.0), (6.0, 2.0)),
        ]
        out_slot, _ = straighten_octilinear_chains(eb_in, chain_f + chain_in, [])
        f_segs = [t for t in out_slot if t[0] == "SIG_F"]
        in_segs = [t for t in out_slot if t[0] == "SIG_IN"]
        self.assertEqual(len(f_segs), 1, "F.Cu must ignore In*.Cu-only slot clearance")
        self.assertEqual(len(in_segs), len(chain_in), "In1.Cu must enforce slot_holes clearance")

    def test_route_inmem_filters_progress_cancel_immutability_and_failures(self) -> None:
        step_um = 200
        step_mm = step_um / 1000.0
        W = int(round(10.0 / step_mm)) + 1
        pads = {
            "U1.1": PadInfo("U1.1", "U1", "1", "KEEP", 1, (2.0, 2.0), [0], {0: sh.Point(2.0, 2.0).buffer(0.1)}, None, False, 0.15),
            "U2.1": PadInfo("U2.1", "U2", "1", "KEEP", 1, (8.0, 2.0), [0], {0: sh.Point(8.0, 2.0).buffer(0.1)}, None, False, 0.15),
            "U1.2": PadInfo("U1.2", "U1", "2", "SKIP", 2, (2.0, 5.0), [0], {0: sh.Point(2.0, 5.0).buffer(0.1)}, None, False, 0.15),
            "U2.2": PadInfo("U2.2", "U2", "2", "SKIP", 2, (8.0, 5.0), [0], {0: sh.Point(8.0, 5.0).buffer(0.1)}, None, False, 0.15),
        }
        pin_nodes = {
            "U1.1": (10 * W + 10, []),
            "U2.1": (10 * W + 40, []),
            "U1.2": (25 * W + 10, []),
            "U2.2": (25 * W + 40, []),
        }
        eb = _make_dummy_eb(
            w_mm=10.0,
            h_mm=8.0,
            step_um=step_um,
            pads=pads,
            pin_nodes=pin_nodes,
            pin_node_fallbacks=["U1.1"],
        )

        # ignore_nets + on_progress + non-mutation of cfg.via_cost
        events: list[dict] = []
        cfg = RouteConfig(use_physarum=False, ignore_nets=["SKIP"], via_cost=24.0, max_iters=30)
        res = route_inmem(eb, cfg, on_progress=events.append)
        self.assertTrue(res.converged)
        self.assertEqual(cfg.via_cost, 24.0)
        self.assertTrue(any(e.get("stage") == "negotiate" for e in events))
        self.assertEqual({t[0] for t in res.tracks}, {"KEEP"})
        self.assertTrue(any(isinstance(f, UnroutedNetFailure) and f.failure_type == "pin_escape_fallback" for f in res.unrouted_net_failures))

        # include_nets
        cfg_inc = RouteConfig(use_physarum=False, include_nets=["KEEP"], via_cost=24.0)
        res_inc = route_inmem(eb, cfg_inc)
        self.assertEqual({t[0] for t in res_inc.tracks}, {"KEEP"})

        # Cooperative cancellation
        ev = threading.Event()
        ev.set()
        res_cancel = route_inmem(eb, RouteConfig(use_physarum=False), cancel_event=ev)
        self.assertTrue(res_cancel.cancelled)
        self.assertFalse(res_cancel.converged)
        self.assertTrue(
            any(f.category == "INTERRUPTED" and f.failure_type == "cancelled" for f in res_cancel.unrouted_net_failures)
        )


class CliAndConfigParityTests(unittest.TestCase):
    def test_route_config_from_json_rejects_unknown_keys(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "cfg.json"
            cfg_path.write_text(json.dumps({"via_cost": 18.0, "unknown_flag": True}), encoding="utf-8")
            with self.assertRaises(ValueError):
                RouteConfig.from_json(cfg_path)

    def test_cli_version_print_schema_and_default_parity(self) -> None:
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            with self.assertRaises(SystemExit) as cm:
                slime_cli.main(["--version"])
        self.assertEqual(cm.exception.code, 0)
        self.assertEqual(buf.getvalue().strip(), f"slime {VERSION}")
        self.assertEqual(VERSION, "0.2.0")

        buf_s = io.StringIO()
        with mock.patch("sys.stdout", buf_s):
            rc = slime_cli.main(["route", "--print-schema"])
        self.assertEqual(rc, 0)
        schema = json.loads(buf_s.getvalue())
        self.assertEqual(schema["title"], "SlimeRouteConfig")
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(schema["properties"]["via_cost"]["default"], 24.0)

        # Default RouteConfig parity between `slime route` and `slime.route run`
        p1 = argparse.ArgumentParser()
        add_route_cli_args(p1)
        args1 = p1.parse_args([])
        cfg1 = route_config_from_args(args1)

        p2 = argparse.ArgumentParser()
        add_route_cli_args(p2)
        args2 = p2.parse_args([])
        cfg2 = route_config_from_args(args2)
        self.assertEqual(cfg1.via_cost, 24.0)
        self.assertEqual(cfg1.to_dict(), cfg2.to_dict())
        self.assertEqual(cfg1.to_dict(), RouteConfig().to_dict())

        # Smoke-check route_cli parser shares the exact same defaults via mock route_board
        captured: dict = {}

        def _fake_route(inp, out, donor_pcb=None, cfg=None):
            captured["cfg"] = cfg
            return {"drc": {"violations": 0, "unconnected": 0, "schematic_parity": 0}}

        with mock.patch.object(route_cli, "route_board", _fake_route):
            rc_r = route_cli.main(["run", "in.kicad_pcb", "-o", "out_dir"])
        self.assertEqual(rc_r, 0)
        self.assertEqual(captured["cfg"].via_cost, 24.0)
        self.assertEqual(captured["cfg"].to_dict(), RouteConfig().to_dict())

    def test_components_unpacks_multipolygon_islands_and_segment_ok_blocks_crossings(self) -> None:
        from slime.route.components import ExactViaChecker, build_copper_components
        from slime.route.extract import ExtractedBoard

        board_poly = sh.box(0.0, 0.0, 20.0, 10.0)
        eb = ExtractedBoard(
            pcb_path=Path("fake.kicad_pcb"),
            copper_count=2,
            route_layers=["F.Cu", "B.Cu"],
            route_layer_ids=[0, 2],
            plane_nets={},
            pour_nets={"GND"},
            board_poly=board_poly,
            step_um=100,
            x0_mm=0.0,
            y0_mm=0.0,
            W=200,
            H=100,
            width_um=[160],
            clearance_um=150,
            via_od_um=400,
            via_drill_um=200,
            hole_clr_um=200,
            hole_to_hole_um=250,
            edge_clr_um=300,
            net_ids={"GND": 1, "SIG": 2},
            id_to_net={1: "GND", 2: "SIG"},
            pads={},
            net_pads={"GND": [], "SIG": []},
            static=np.zeros((2, 2, 100, 200), dtype=np.int16),
            holes=[],
            keep_tracks={},
            keep_vias=[],
            via_exclude_extra=[],
            pin_nodes={},
        )

        # Fake zone returning TWO disconnected islands inside one MultiPolygon
        class _FakeLayerSet:
            def Seq(self):
                return [0]

        class _FakeZone:
            def GetIsRuleArea(self):
                return False

            def GetNetname(self):
                return "GND"

            def GetLayerSet(self):
                return _FakeLayerSet()

            def GetFilledPolysList(self, _lid):
                return "MULTIPOLY"

        class _FakeBoard:
            def Zones(self):
                return [_FakeZone()]

            def GetTracks(self):
                return []

        two_islands = sh.MultiPolygon([sh.box(1.0, 1.0, 4.0, 4.0), sh.box(12.0, 1.0, 16.0, 4.0)])
        with mock.patch("slime.route.components.pcbnew", return_value=mock.MagicMock(PCB_TRACE_T=1, PCB_VIA_T=2)), mock.patch(
            "slime.route.components.shape_poly_set_to_shapely", return_value=two_islands
        ):
            items, comps = build_copper_components(_FakeBoard(), eb, "GND", vias=[])
        self.assertEqual(len(items), 2, "MultiPolygon islands must unpack into distinct items")
        self.assertEqual(len(comps), 2, "Disconnected islands must stay distinct Union-Find components")

        # Verify ExactViaChecker.segment_ok rejects a foreign track crossing on same layer but allows other layer
        with mock.patch("slime.route.components.pcbnew", return_value=mock.MagicMock(PCB_TRACE_T=1, PCB_VIA_T=2)):
            checker = ExactViaChecker(_FakeBoard(), eb)
        checker.add_segment("SIG", (5.0, 2.0), (5.0, 8.0), 0.16, layer_ridx=1)
        self.assertFalse(checker.segment_ok("GND", 1, (3.0, 5.0), (7.0, 5.0), 0.16))
        self.assertTrue(checker.segment_ok("GND", 0, (3.0, 5.0), (7.0, 5.0), 0.16))

    def test_copy_kicad_sidecars_copies_local_pretty_libs_without_unrelated_siblings(self) -> None:
        from slime.io_utils import copy_kicad_sidecars

        with tempfile.TemporaryDirectory(prefix="slime-pretty-") as td:
            root = Path(td)
            src_dir = root / "src"
            dst_dir = root / "dst"
            src_dir.mkdir()
            pcb = src_dir / "board.kicad_pcb"
            pcb.write_text("(kicad_pcb)\n")
            (src_dir / "fp-lib-table").write_text('(fp_lib_table (lib (name "Local")(uri "${KIPRJMOD}/Local.pretty")))\n')
            pretty = src_dir / "Local.pretty"
            pretty.mkdir()
            (pretty / "R.kicad_mod").write_text("(footprint R)\n")
            (src_dir / "unrelated_big.bin").write_bytes(b"X" * 64)

            copy_kicad_sidecars(pcb, dst_dir)
            self.assertTrue((dst_dir / "Local.pretty" / "R.kicad_mod").is_file())
            self.assertFalse((dst_dir / "unrelated_big.bin").exists())

    def test_self_heal_config_local_bfs_and_blocking_candidates(self) -> None:
        from slime.route.components import (
            ExactViaChecker,
            find_blocking_candidates_for_island,
            local_fine_bridge,
        )
        from slime.route.extract import ExtractedBoard, PadInfo

        cfg = RouteConfig()
        self.assertTrue(cfg.self_heal)
        self.assertTrue(cfg.heal_starved_thermals)

        board_poly = sh.box(0.0, 0.0, 20.0, 12.0)
        p_sig1 = PadInfo("U1.1", "U1", "1", "SIG1", 2, (2.0, 6.0), [0], {0: sh.Point(2.0, 6.0).buffer(0.2)}, None, False, 0.15)
        p_sig2 = PadInfo("U2.1", "U2", "1", "SIG1", 2, (18.0, 6.0), [0], {0: sh.Point(18.0, 6.0).buffer(0.2)}, None, False, 0.15)
        eb = ExtractedBoard(
            pcb_path=Path("fake.kicad_pcb"),
            copper_count=2,
            route_layers=["F.Cu", "B.Cu"],
            route_layer_ids=[0, 2],
            plane_nets={},
            pour_nets={"GND"},
            board_poly=board_poly,
            step_um=100,
            x0_mm=0.0,
            y0_mm=0.0,
            W=200,
            H=120,
            width_um=[160],
            clearance_um=150,
            via_od_um=400,
            via_drill_um=200,
            hole_clr_um=200,
            hole_to_hole_um=250,
            edge_clr_um=300,
            net_ids={"GND": 1, "SIG1": 2},
            id_to_net={1: "GND", 2: "SIG1"},
            pads={"U1.1": p_sig1, "U2.1": p_sig2},
            net_pads={"GND": [], "SIG1": ["U1.1", "U2.1"]},
            static=np.zeros((2, 2, 120, 200), dtype=np.int16),
            holes=[],
            keep_tracks={},
            keep_vias=[],
            via_exclude_extra=[],
            pin_nodes={},
        )
        # Disconnected F.Cu island at (5..7, 4..8) over B.Cu main plane, blocked by SIG1 on B.Cu
        sub_geom = sh.box(5.0, 4.0, 7.0, 8.0)
        main_by_layer = {0: sh.box(11.0, 2.0, 17.0, 10.0), 1: sh.box(1.0, 1.0, 19.0, 11.0)}
        blocking_tracks = [
            ("SIG1", 1, 0.16, (5.5, 1.5), (5.5, 10.5)),
            ("SIG1", 1, 0.16, (6.0, 1.5), (6.0, 10.5)),
            ("SIG1", 1, 0.16, (6.5, 1.5), (6.5, 10.5)),
        ]
        cands = find_blocking_candidates_for_island(
            "GND", sub_geom, [0], main_by_layer, eb, blocking_tracks, [], max_results=3
        )
        self.assertTrue(cands, "expected at least one blocking-net candidate")
        self.assertTrue(any(b == ["SIG1"] or b == [] for _, _, b in cands))

        # Local 60 um 2-layer octilinear BFS bridges an F.Cu island to F.Cu MAIN around a partial barrier
        sub_isl = sh.box(4.0, 5.0, 6.0, 7.0)
        main_isl = sh.box(9.0, 3.0, 15.0, 9.0)
        checker = ExactViaChecker.from_copper(eb, [("SIG1", 0, 0.16, (7.5, 4.0), (7.5, 7.5))], [])
        emitted_segs: list = []
        emitted_vias: list = []
        ok_bfs = local_fine_bridge(
            eb,
            "GND",
            sub_isl,
            [0],
            {0: main_isl},
            checker,
            lambda la, u, v, w: emitted_segs.append((la, u, v, w)),
            lambda vx, vy: emitted_vias.append((vx, vy)),
            half_w=6.0,
            step=0.06,
        )
        self.assertTrue(ok_bfs)
        self.assertGreater(len(emitted_segs), 0)


if __name__ == "__main__":
    unittest.main()
