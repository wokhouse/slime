"""Regression tests locking in all P0/P1 fixes from Astra Review 1 & 2 and Release Gate 1 & 2."""
from __future__ import annotations

import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from slime.compat._board_builder import make_internal_drc_report, summarize_drc_report
from slime.compat.daemon import StdioDaemon
from slime.compat.server import JobStore, StoreCapacityError, make_http_server
from slime.compat.specctra import load_dsn, parse_dsn_text, parse_sexpr, route_dsn_to_ses, write_ses
from slime.compat.srj import result_to_srj_traces, route_srj, srj_to_extracted_board, srj_traces_to_inmem_result
from slime.io_utils import assert_safe_output_dir, copy_kicad_sidecars
from slime.route.config import InMemRouteResult, RouteConfig, route_succeeded
from slime.route.kernel import KernelHandle
from slime.route.physarum import encode_physarum_request


class ReviewBlockersRegressionTests(unittest.TestCase):
    def test_io_utils_dst_stem_containment_dangling_symlink_and_refresh(self) -> None:
        with tempfile.TemporaryDirectory(prefix="slime-io-sec-") as td:
            root = Path(td)
            src = root / "src"
            dst = root / "dst"
            outside = root / "outside.txt"
            src.mkdir()
            dst.mkdir()
            pcb = src / "mini.kicad_pcb"
            pro = src / "mini.kicad_pro"
            pcb.write_text("(kicad_pcb)\n", encoding="utf-8")
            pro.write_text('{"min_clearance": 0.15}\n', encoding="utf-8")

            # Reject path-traversing dst_stem
            with self.assertRaises(ValueError):
                copy_kicad_sidecars(pcb, dst, dst_stem="../escape")

            # Reject dangling destination symlink
            dangling = dst / "mini.kicad_pro"
            dangling.symlink_to(outside)
            with self.assertRaises(ValueError):
                copy_kicad_sidecars(pcb, dst)
            self.assertFalse(outside.exists())
            dangling.unlink()

            # Reject source inside output dir
            out_proj = dst / "project"
            out_proj.mkdir()
            nested_pcb = out_proj / "mini.kicad_pcb"
            nested_pcb.write_text("(kicad_pcb)\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                assert_safe_output_dir(nested_pcb, dst)

            # Refresh managed sidecar when source .kicad_pro updates
            copy_kicad_sidecars(pcb, dst)
            self.assertIn("0.15", (dst / "mini.kicad_pro").read_text(encoding="utf-8"))
            pro.write_text('{"min_clearance": 0.35}\n', encoding="utf-8")
            copy_kicad_sidecars(pcb, dst)
            self.assertIn("0.35", (dst / "mini.kicad_pro").read_text(encoding="utf-8"))

    def test_route_config_strict_types_and_route_succeeded_no_drc(self) -> None:
        with self.assertRaises(ValueError):
            RouteConfig.from_dict({"ignore_nets": "GND"})
        with self.assertRaises(ValueError):
            RouteConfig.from_dict({"run_drc": "false"})
        with self.assertRaises(ValueError):
            RouteConfig.from_dict({"direct_returns": [("r1", "U1.1", "C1.1")]})

        # Skipped DRC with unconverged grid must NEVER pass
        self.assertFalse(
            route_succeeded(
                {
                    "grid_solved_clean": False,
                    "cancelled": False,
                    "unrouted_net_failures": [{"net_name": "N1"}],
                    "drc": {"drc_skipped": True, "violations": 0, "unconnected": 0, "schematic_parity": 0},
                }
            )
        )
        self.assertTrue(
            route_succeeded(
                {
                    "grid_solved_clean": True,
                    "cancelled": False,
                    "unrouted_net_failures": [],
                    "drc": {"drc_skipped": True, "violations": 0, "unconnected": 0, "schematic_parity": 0},
                }
            )
        )

    def test_kernel_validation_pre_narrowing_and_sign_bounds(self) -> None:
        static = np.zeros((2, 1, 8, 8), dtype=np.int16)
        static[0, 0, 0, 0] = -1
        with KernelHandle(8, 8, 1, 100, 150, [160], 400, 150, static) as kh:
            # Must reject net <= 0 so hard wall (-1) is never treated as own net
            with self.assertRaises(ValueError):
                kh.available(-1, 0)
            # Must reject int64 overflow alias (2**32 + 5 -> 5 if blindly cast to int32)
            with self.assertRaises(ValueError):
                kh.paint(np.array([2**32 + 5], dtype=np.int64), np.array([0], dtype=np.int32), 1)
            # Must reject sign outside {-1, 1}
            with self.assertRaises(ValueError):
                kh.paint(np.array([5], dtype=np.int32), np.array([0], dtype=np.int32), 2)

    def test_physarum_ph01_validation_matches_cuda(self) -> None:
        v_ok = np.ones((1, 2, 2), dtype=np.uint8)
        r_ok = np.ones((1, 2, 2), dtype=np.float32)
        s_ok = np.zeros((1, 1, 2, 2), dtype=np.float32)
        s_ok[0, 0, 0, 0] = 0.5
        s_ok[0, 0, 1, 1] = -0.5

        with self.assertRaises(ValueError):
            encode_physarum_request(1, 2, 1, 1.0, 4, 1.2, 0.4, 2.8, np.ones((1, 2, 1), np.uint8), np.ones((1, 2, 1), np.float32), np.zeros((1, 1, 2, 1), np.float32))
        with self.assertRaises(ValueError):
            encode_physarum_request(2, 2, 1, 1.0, 4, 5.0, 0.4, 2.8, v_ok, r_ok, s_ok)
        r_zero = r_ok.copy()
        r_zero[0, 0, 0] = 0.0
        with self.assertRaises(ValueError):
            encode_physarum_request(2, 2, 1, 1.0, 4, 1.2, 0.4, 2.8, v_ok, r_zero, s_ok)

    def test_server_auth_fail_closed_and_parse_dsn_text_inline_only(self) -> None:
        # Missing key with no_auth=False MUST fail closed
        with self.assertRaises(ValueError):
            make_http_server(host="127.0.0.1", port=0, no_auth=False, api_key=None)
        # Conflicting no_auth=True + api_key MUST fail closed
        with self.assertRaises(ValueError):
            make_http_server(host="127.0.0.1", port=0, no_auth=True, api_key="k1")
        # Non-loopback without key MUST fail closed
        with self.assertRaises(ValueError):
            make_http_server(host="0.0.0.0", port=0, no_auth=True, api_key=None)
        # parse_dsn_text must NEVER open a file path
        with self.assertRaises(ValueError):
            parse_dsn_text("/etc/hosts")

    def test_srj_connectivity_ordering_and_disconnected_gnd_pour(self) -> None:
        # B6: top (1,1)->(5,1) + via (5,1) + bottom (5,1)->(9,1) must emit ordered walk with via in the middle
        res = InMemRouteResult(
            tracks=[
                ("N1", 0, 0.2, (1.0, 1.0), (5.0, 1.0)),
                ("N1", 1, 0.2, (5.0, 1.0), (9.0, 1.0)),
            ],
            vias=[("N1", 5.0, 1.0)],
            route_layers=["F.Cu", "B.Cu"],
            via_od_mm=0.6,
            via_drill_mm=0.3,
            converged=True,
            cancelled=False,
            iterations=1,
            remaining_conflicts=0,
        )
        traces = result_to_srj_traces(res)
        self.assertEqual(len(traces), 1)
        route = traces[0]["route"]
        via_idxs = [i for i, e in enumerate(route) if e.get("route_type") == "via"]
        self.assertEqual(len(via_idxs), 1)
        self.assertGreater(via_idxs[0], 0)
        self.assertLess(via_idxs[0], len(route) - 1)

        # B13: small disconnected bottom GND pour MUST NOT suppress routing top GND terminals
        srj = {
            "layerCount": 2,
            "minTraceWidth": 0.2,
            "minViaDiameter": 0.6,
            "minViaHoleDiameter": 0.3,
            "bounds": {"minX": 0.0, "maxX": 18.0, "minY": 0.0, "maxY": 12.0},
            "obstacles": [
                {
                    "type": "rect",
                    "layers": ["bottom"],
                    "center": {"x": 9.0, "y": 6.0},
                    "width": 1.0,
                    "height": 1.0,
                    "connectedTo": ["GND"],
                    "isCopperPour": True,
                }
            ],
            "connections": [
                {
                    "name": "GND",
                    "pointsToConnect": [
                        {"x": 3.0, "y": 6.0, "layer": "top"},
                        {"x": 15.0, "y": 6.0, "layer": "top"},
                    ],
                }
            ],
        }
        srj_out = route_srj(srj, RouteConfig(step_um=200, max_iters=20, use_physarum=False, auto_config=False))
        self.assertTrue(srj_out["stats"]["converged"])
        self.assertGreater(srj_out["stats"]["track_count"], 0)
        self.assertGreater(len(srj_out["output_traces"]), 0)

    def test_specctra_hard_minima_and_class_widths_propagate(self) -> None:
        from slime.test_compat import SAMPLE_DSN

        with tempfile.TemporaryDirectory(prefix="slime-dsn-min-") as td:
            root = Path(td)
            dsn_p = root / "b.dsn"
            pro_p = root / "b.kicad_pro"
            dsn_p.write_text(SAMPLE_DSN.replace("(width 2500)", "(width 6000)"), encoding="utf-8")
            pro_p.write_text(
                json.dumps(
                    {
                        "board": {
                            "design_settings": {
                                "rules": {
                                    "min_track_width": 0.30,
                                    "min_via_diameter": 0.70,
                                }
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            dsn = load_dsn(f"{dsn_p}+{pro_p}")
            self.assertGreaterEqual(dsn.default_width_mm, 0.30)
            self.assertGreaterEqual(dsn.via_od_mm, 0.70)

            ses_text, rr, _dsn2, _eb2 = route_dsn_to_ses(
                f"{dsn_p}+{pro_p}",
                out_ses=None,
                cfg=RouteConfig(step_um=200, max_iters=25, use_physarum=False, auto_config=False, ignore_nets=["/GND"]),
            )
            self.assertTrue(rr.converged)
            self.assertIn("(session ", ses_text)
            # /PWR belongs to Power class (0.60 mm); at least some /PWR segments should widen above default 0.30 mm
            pwr_widths = [w for nn, _, w, _, _ in rr.tracks if nn == "/PWR"]
            self.assertTrue(pwr_widths and max(pwr_widths) > 0.30, f"expected /PWR > 0.30 mm, got {pwr_widths}")

    def test_internal_drc_detects_unrouted_and_coincident_same_net_vias(self) -> None:
        from slime.compat.specctra import dsn_to_extracted_board
        from slime.test_compat import SAMPLE_DSN

        dsn = load_dsn(SAMPLE_DSN)
        eb = dsn_to_extracted_board(dsn, RouteConfig(step_um=200, use_physarum=False, auto_config=False))
        empty = InMemRouteResult([], [], list(eb.route_layers), 0.6, 0.3, True, False, 0, 0)
        drc_empty = make_internal_drc_report(eb, empty)
        self.assertGreater(len(drc_empty["unconnected_items"]), 0)

        coincident = InMemRouteResult([], [("/SIG1", 6.0, 6.0), ("/SIG1", 6.0, 6.0)], list(eb.route_layers), 0.6, 0.3, True, False, 0, 0)
        drc_vias = make_internal_drc_report(eb, coincident)
        self.assertTrue(any(v.get("type") == "hole_to_hole" for v in drc_vias["violations"]))

    def test_daemon_bad_scope_emits_error_and_clears_state(self) -> None:
        inp = io.StringIO(
            json.dumps(
                {
                    "id": "r1",
                    "cmd": "route",
                    "format": "srj",
                    "srj": {"bounds": {"minX": 0, "maxX": 10, "minY": 0, "maxY": 10}, "connections": []},
                    "settings": {"step_um": -1},
                }
            )
            + "\n"
            + json.dumps({"id": "s1", "cmd": "shutdown"})
            + "\n"
        )
        out = io.StringIO()
        d = StdioDaemon(stdin=inp, stdout=out)
        rc = d.run()
        self.assertEqual(rc, 0)
        frames = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
        r1_err = [f for f in frames if f.get("id") == "r1" and f.get("type") in ("error", "result")]
        self.assertTrue(r1_err, f"expected correlated error frame for bad settings, got {frames}")

    def test_audit_rejects_empty_or_non_kicad_drc_json_and_cli_daemon_help(self) -> None:
        from slime import __main__ as slime_cli

        # `slime daemon --help` must print help and exit 0 (not block waiting on stdin!)
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            with self.assertRaises(SystemExit) as cm:
                slime_cli.main(["daemon", "--help"])
        self.assertEqual(cm.exception.code, 0)
        self.assertIn("daemon", buf.getvalue().lower())

        try:
            from slime._kicad import pcbnew

            k = pcbnew()
        except ImportError:
            self.skipTest("pcbnew not available")

        from slime.audit import audit_board

        with tempfile.TemporaryDirectory(prefix="slime-audit-bad-") as td:
            root = Path(td)
            b = k.CreateEmptyBoard()
            pcb = root / "empty.kicad_pcb"
            self.assertTrue(k.SaveBoard(str(pcb), b, True))
            bad_drc = root / "bad.json"
            bad_drc.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                audit_board(pcb, drc_json=bad_drc)

    def _load_ipc_entry(self):
        plugins_dir = ROOT / "integrations" / "kicad" / "plugins"
        if not (ROOT / "integrations").is_dir() or not (plugins_dir / "entry.py").is_file():
            self.skipTest("integrations directory not present in installed wheel")
        if str(plugins_dir) not in sys.path:
            sys.path.insert(0, str(plugins_dir))
        import entry as ipc_entry

        return ipc_entry

    def test_kicad_ipc_entry_connect_uses_kicad_token_kwarg(self) -> None:
        ipc_entry = self._load_ipc_entry()

        captured: dict = {}

        class _FakeKiCad:
            def __init__(self, socket_path=None, client_name=None, kicad_token=None, timeout_ms=None):
                captured["socket_path"] = socket_path
                captured["kicad_token"] = kicad_token

            def ping(self):
                return True

        fake_mod = mock.MagicMock(KiCad=_FakeKiCad)
        with mock.patch.dict(sys.modules, {"kipy": fake_mod}), mock.patch.dict(
            os.environ, {"KICAD_API_SOCKET": "ipc:///tmp/k.sock", "KICAD_API_TOKEN": "tok-123"}
        ):
            kc, err = ipc_entry._connect_kicad()
        self.assertIsNone(err)
        self.assertIsNotNone(kc)
        self.assertEqual(captured.get("kicad_token"), "tok-123")

    def test_specctra_fractional_min_track_width_rounds_up_in_ses(self) -> None:
        from slime.test_compat import SAMPLE_DSN

        with tempfile.TemporaryDirectory(prefix="slime-dsn-frac-") as td:
            root = Path(td)
            dsn_p = root / "b.dsn"
            pro_p = root / "b.kicad_pro"
            dsn_p.write_text(SAMPLE_DSN, encoding="utf-8")
            pro_p.write_text(
                json.dumps({"board": {"design_settings": {"rules": {"min_track_width": 0.4004}}}}),
                encoding="utf-8",
            )
            ses_text, rr, dsn, eb = route_dsn_to_ses(
                f"{dsn_p}+{pro_p}",
                out_ses=None,
                cfg=RouteConfig(step_um=200, max_iters=30, use_physarum=False, auto_config=False),
            )
            self.assertTrue(rr.converged)
            self.assertGreaterEqual(eb.width_um[0], 401)

            def _collect_paths(node, out):
                if isinstance(node, list) and node:
                    if node[0] == "path" and len(node) >= 3:
                        out.append(int(node[2]))
                    for ch in node[1:]:
                        _collect_paths(ch, out)

            ses_widths: list[int] = []
            _collect_paths(parse_sexpr(ses_text)[0], ses_widths)
            self.assertTrue(ses_widths, "expected emitted SES paths")
            self.assertGreaterEqual(min(ses_widths), 4004, f"SES width undercut 0.4004 mm: {ses_widths}")

            # Direct write_ses must also clamp fractional floor up to >= 4004
            synth = InMemRouteResult(
                tracks=[("/SIG1", 0, 0.4000, (5.0, 4.0), (13.0, 4.0))],
                vias=[],
                route_layers=["F.Cu", "B.Cu"],
                via_od_mm=0.6,
                via_drill_mm=0.3,
                converged=True,
                cancelled=False,
                iterations=1,
                remaining_conflicts=0,
            )
            clamped_widths: list[int] = []
            _collect_paths(parse_sexpr(write_ses(dsn, synth))[0], clamped_widths)
            self.assertEqual(clamped_widths, [4004])

    def test_internal_drc_10um_gap_underwidth_and_unowned_obstacle(self) -> None:
        base_srj = {
            "layerCount": 2,
            "minTraceWidth": 0.2,
            "nominalTraceWidth": 0.2,
            "minViaPadDiameter": 0.6,
            "minViaHoleDiameter": 0.3,
            "defaultObstacleMargin": 0.15,
            "minBoardEdgeClearance": 0.3,
            "bounds": {"minX": 0.0, "maxX": 18.0, "minY": 0.0, "maxY": 12.0},
            "obstacles": [],
            "connections": [
                {
                    "name": "N1",
                    "pointsToConnect": [
                        {"x": 3.0, "y": 5.0, "layer": "top", "pointId": "U1.1"},
                        {"x": 14.0, "y": 5.0, "layer": "top", "pointId": "U2.1"},
                    ],
                }
            ],
        }

        def _collinear_srj(gap_center_sep: float, width: float = 0.2, obstacles: list | None = None) -> dict:
            s = json.loads(json.dumps(base_srj))
            if obstacles is not None:
                s["obstacles"] = obstacles
            mid_l = 8.0
            mid_r = mid_l + gap_center_sep
            s["traces"] = [
                {
                    "type": "pcb_trace",
                    "pcb_trace_id": "t1",
                    "connection_name": "N1",
                    "route": [
                        {"route_type": "wire", "x": 3.0, "y": 5.0, "width": width, "layer": "top"},
                        {"route_type": "wire", "x": mid_l, "y": 5.0, "width": width, "layer": "top"},
                    ],
                },
                {
                    "type": "pcb_trace",
                    "pcb_trace_id": "t2",
                    "connection_name": "N1",
                    "route": [
                        {"route_type": "wire", "x": mid_r, "y": 5.0, "width": width, "layer": "top"},
                        {"route_type": "wire", "x": 14.0, "y": 5.0, "width": width, "layer": "top"},
                    ],
                },
            ]
            return s

        # Touching caps (0.20 mm center separation for 0.20 mm tracks) -> clean
        s_touch = _collinear_srj(0.20)
        eb_t = srj_to_extracted_board(s_touch)
        drc_t = make_internal_drc_report(eb_t, srj_traces_to_inmem_result(s_touch, eb_t))
        self.assertTrue(summarize_drc_report(drc_t)["clean"], drc_t)

        # 0.010 mm physical gap (0.21 mm center separation) -> unconnected via internal DRC AND daemon
        s_gap10 = _collinear_srj(0.21)
        eb_g = srj_to_extracted_board(s_gap10)
        drc_g = make_internal_drc_report(eb_g, srj_traces_to_inmem_result(s_gap10, eb_g))
        self.assertGreater(len(drc_g["unconnected_items"]), 0)
        self.assertFalse(summarize_drc_report(drc_g)["clean"])

        inp = io.StringIO(
            json.dumps({"id": 1, "type": "drc", "srj": s_gap10})
            + "\n"
            + json.dumps({"id": 2, "type": "shutdown"})
            + "\n"
        )
        out = io.StringIO()
        StdioDaemon(inp, out).run()
        d_frames = [json.loads(ln) for ln in out.getvalue().splitlines() if ln.strip()]
        drc_frame = next(f for f in d_frames if f.get("id") == 1)
        self.assertFalse(drc_frame["summary"]["clean"])
        self.assertGreater(drc_frame["summary"]["unconnected_count"], 0)

        # Under-width 0.10 mm wire under 0.20 mm minimum -> track_width violation
        s_thin = json.loads(json.dumps(base_srj))
        s_thin["traces"] = [
            {
                "type": "pcb_trace",
                "pcb_trace_id": "t_thin",
                "connection_name": "N1",
                "route": [
                    {"route_type": "wire", "x": 3.0, "y": 5.0, "width": 0.10, "layer": "top"},
                    {"route_type": "wire", "x": 14.0, "y": 5.0, "width": 0.10, "layer": "top"},
                ],
            }
        ]
        eb_w = srj_to_extracted_board(s_thin)
        drc_w = make_internal_drc_report(eb_w, srj_traces_to_inmem_result(s_thin, eb_w))
        self.assertTrue(any(v.get("type") == "track_width" for v in drc_w["violations"]), drc_w)

        # Wire drawn straight through a 1x1 mm unowned obstacle -> violation
        s_obs = json.loads(json.dumps(base_srj))
        s_obs["obstacles"] = [
            {
                "type": "rect",
                "layers": ["top"],
                "center": {"x": 8.5, "y": 5.0},
                "width": 1.0,
                "height": 1.0,
                "connectedTo": [],
            }
        ]
        s_obs["traces"] = [
            {
                "type": "pcb_trace",
                "pcb_trace_id": "t_obs",
                "connection_name": "N1",
                "route": [
                    {"route_type": "wire", "x": 3.0, "y": 5.0, "width": 0.20, "layer": "top"},
                    {"route_type": "wire", "x": 14.0, "y": 5.0, "width": 0.20, "layer": "top"},
                ],
            }
        ]
        eb_o = srj_to_extracted_board(s_obs)
        drc_o = make_internal_drc_report(eb_o, srj_traces_to_inmem_result(s_obs, eb_o))
        self.assertGreater(len(drc_o["violations"]), 0, drc_o)
        self.assertFalse(summarize_drc_report(drc_o)["clean"])

    def test_srj_multilayer_unviad_pour_routes_and_lock_existing_copper_retains_traces(self) -> None:
        # Astra #5: 2-layer un-via'd GND pour with top pad and bottom pad MUST NOT skip routing!
        srj_pour = {
            "layerCount": 2,
            "minTraceWidth": 0.2,
            "nominalTraceWidth": 0.2,
            "minViaPadDiameter": 0.6,
            "minViaHoleDiameter": 0.3,
            "defaultObstacleMargin": 0.15,
            "minBoardEdgeClearance": 0.3,
            "bounds": {"minX": 0.0, "maxX": 18.0, "minY": 0.0, "maxY": 12.0},
            "obstacles": [
                {
                    "type": "rect",
                    "layers": ["top", "bottom"],
                    "center": {"x": 8.5, "y": 5.0},
                    "width": 12.0,
                    "height": 0.4,
                    "connectedTo": ["GND"],
                    "isCopperPour": True,
                }
            ],
            "connections": [
                {
                    "name": "GND",
                    "pointsToConnect": [
                        {"x": 3.0, "y": 5.0, "layer": "top", "pointId": "U1.1"},
                        {"x": 14.0, "y": 5.0, "layer": "bottom", "pointId": "U2.1"},
                    ],
                }
            ],
        }
        cfg = RouteConfig(step_um=200, max_iters=25, use_physarum=False, auto_config=False)
        eb_pour = srj_to_extracted_board(srj_pour, cfg)
        self.assertNotIn("GND", eb_pour.pour_nets)
        routed = route_srj(srj_pour, cfg)
        self.assertTrue(routed["stats"]["converged"])
        self.assertGreater(routed["stats"]["track_count"], 0)
        wire_count = sum(
            1
            for tr in routed["output_traces"]
            for item in tr.get("route", ())
            if item.get("route_type") == "wire"
        )
        self.assertGreater(wire_count, 0)
        drc_out = make_internal_drc_report(
            eb_pour, srj_traces_to_inmem_result(routed["output_simple_route_json"], eb_pour)
        )
        self.assertTrue(summarize_drc_report(drc_out)["clean"], drc_out)

        # lock_existing_copper=True must retain existing 0.35 mm input wire in output_traces
        srj_keep = {
            "layerCount": 2,
            "minTraceWidth": 0.2,
            "nominalTraceWidth": 0.2,
            "minViaPadDiameter": 0.6,
            "minViaHoleDiameter": 0.3,
            "defaultObstacleMargin": 0.15,
            "minBoardEdgeClearance": 0.3,
            "bounds": {"minX": 0.0, "maxX": 18.0, "minY": 0.0, "maxY": 12.0},
            "obstacles": [],
            "connections": [
                {
                    "name": "SIG1",
                    "pointsToConnect": [
                        {"x": 3.0, "y": 3.0, "layer": "top", "pointId": "U1.1"},
                        {"x": 14.0, "y": 3.0, "layer": "top", "pointId": "U2.1"},
                    ],
                },
                {
                    "name": "KEEP",
                    "pointsToConnect": [
                        {"x": 3.0, "y": 9.0, "layer": "top", "pointId": "U3.1"},
                        {"x": 14.0, "y": 9.0, "layer": "top", "pointId": "U4.1"},
                    ],
                },
            ],
            "traces": [
                {
                    "type": "pcb_trace",
                    "pcb_trace_id": "pre_keep_035",
                    "connection_name": "KEEP",
                    "route": [
                        {"route_type": "wire", "x": 3.0, "y": 9.0, "width": 0.35, "layer": "top"},
                        {"route_type": "wire", "x": 14.0, "y": 9.0, "width": 0.35, "layer": "top"},
                    ],
                }
            ],
        }
        keep_out = route_srj(
            srj_keep,
            RouteConfig(step_um=200, max_iters=25, use_physarum=False, auto_config=False, lock_existing_copper=True),
        )
        widths_keep = [
            float(item["width"])
            for tr in keep_out["output_traces"]
            if tr.get("connection_name") == "KEEP"
            for item in tr.get("route", ())
            if item.get("route_type") == "wire"
        ]
        self.assertIn(0.35, widths_keep, f"expected retained 0.35 mm input trace, got {keep_out['output_traces']}")

    def test_server_local_paths_origin_cl_and_strict_store_cap(self) -> None:
        with tempfile.TemporaryDirectory(prefix="slime-srv-sec-") as td:
            # allow_local_paths=True MUST fail closed with no_auth=True
            with self.assertRaises(ValueError):
                make_http_server(
                    host="127.0.0.1",
                    port=0,
                    no_auth=True,
                    allow_local_paths=True,
                    workspace_root=Path(td),
                )

            # Strict 4096-byte store cap on sync AND async publication
            store = JobStore(
                route_fn=lambda eb, cfg, on_progress=None, cancel_event=None: InMemRouteResult(
                    tracks=[("SIG", 0, 0.2, (3.0, 3.0), (14.0, 3.0))],
                    vias=[],
                    route_layers=list(eb.route_layers),
                    via_od_mm=0.6,
                    via_drill_mm=0.3,
                    converged=True,
                    cancelled=False,
                    iterations=1,
                    remaining_conflicts=0,
                ),
                max_store_bytes=4096,
            )
            try:
                ok_jid = store.record_sync_job(
                    "s1",
                    "fit",
                    status="COMPLETED",
                    output_bytes=b"12345678",
                    output_filename="a.ses",
                    output_format="SES",
                    drc=None,
                    statistics={},
                )
                self.assertIsNotNone(store.snapshot_job(ok_jid))

                with self.assertRaises(StoreCapacityError) as cm:
                    store.record_sync_job(
                        "s1",
                        "oversize",
                        status="COMPLETED",
                        output_bytes=b"x" * 4097,
                        output_filename="b.ses",
                        output_format="SES",
                        drc=None,
                        statistics={},
                    )
                self.assertEqual(cm.exception.status_code, 507)

                # Async SRJ job: ~2600B input fits, output+DRC exceeds 4096B -> FAILED without exceeding cap
                big_meta_srj = {
                    "layerCount": 2,
                    "minTraceWidth": 0.2,
                    "bounds": {"minX": 0.0, "maxX": 18.0, "minY": 0.0, "maxY": 12.0},
                    "connections": [
                        {
                            "name": "SIG",
                            "pointsToConnect": [
                                {"x": 3.0, "y": 3.0, "layer": "top", "pointId": "U1.1"},
                                {"x": 14.0, "y": 3.0, "layer": "top", "pointId": "U2.1"},
                            ],
                        }
                    ],
                    "metadata": {"pad": "A" * 2400},
                }
                enq = store.enqueue_job("s2", "big-srj", srj_input=big_meta_srj)
                ajid = enq["id"]
                store.start_job(ajid)
                deadline = time.monotonic() + 10.0
                last_rev = -1
                snap = store.wait_job_update(ajid, last_rev, timeout_s=1.0)
                while snap is not None and snap["state"] not in ("COMPLETED", "PARTIAL", "CANCELLED", "FAILED") and time.monotonic() < deadline:
                    last_rev = snap["rev"]
                    snap = store.wait_job_update(ajid, last_rev, timeout_s=1.0)
                self.assertIsNotNone(snap)
                assert snap is not None
                self.assertEqual(snap["state"], "FAILED")
                self.assertIsNone(snap["output_bytes"])
                with store._lock:
                    self.assertLessEqual(store._total_bytes_locked(), 4096)
            finally:
                store.close()

            # HTTP no_auth=True Origin guard (403 on cross-origin POST/PUT/DELETE) & >16-digit Content-Length (400)
            srv = make_http_server(host="127.0.0.1", port=0, no_auth=True)
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                port = srv.server_address[1]
                for method, path in (
                    ("POST", "/v1/sessions/create"),
                    ("PUT", "/v1/jobs/none/cancel"),
                    ("DELETE", "/v1/jobs/none"),
                ):
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
                    conn.request(method, path, body=b"{}", headers={"Origin": "https://evil.example", "Content-Type": "application/json"})
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 403, f"expected 403 for {method} cross-origin in no_auth mode")
                    conn.close()

                # >16-digit Content-Length rejected cleanly with 400
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
                conn.putrequest("POST", "/v1/sessions/create")
                conn.putheader("Content-Length", "9" * 17)
                conn.endheaders()
                resp = conn.getresponse()
                self.assertEqual(resp.status, 400)
                conn.close()
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=5.0)

    def test_daemon_bad_utf8_recovers_and_hard_cancel_exception_reports_cancelled(self) -> None:
        raw_bytes = b"\xff\xfe\n" + b'{"id": 1, "type": "ping"}\n' + b'{"id": 2, "type": "shutdown"}\n'
        wrapper = io.TextIOWrapper(io.BytesIO(raw_bytes), encoding="utf-8")
        out = io.StringIO()
        rc = StdioDaemon(wrapper, out).run()
        self.assertEqual(rc, 0)
        frames = [json.loads(ln) for ln in out.getvalue().splitlines() if ln.strip()]
        self.assertTrue(any(f.get("type") == "error" and "UTF-8" in str(f.get("error")) for f in frames), frames)
        self.assertTrue(any(f.get("type") == "pong" and f.get("id") == 1 for f in frames), frames)
        self.assertTrue(any(f.get("type") == "shutdown_ack" and f.get("id") == 2 for f in frames), frames)

        # Hard-cancelled worker that raises an exception MUST report status="cancelled"
        from slime.test_compat import _QueueReader, _QueueWriter, _sample_srj

        entered = threading.Event()
        release = threading.Event()

        def _raising_route(eb, cfg, on_progress=None, cancel_event=None):
            entered.set()
            cancel_event.wait(timeout=5.0)
            release.wait(timeout=5.0)
            raise RuntimeError("solver aborted on cancel")

        q_in = _QueueReader()
        q_out = _QueueWriter()
        daemon = StdioDaemon(q_in, q_out, route_fn=_raising_route)
        th = threading.Thread(target=daemon.run, daemon=True)
        th.start()
        try:
            self.assertEqual(q_out.next_frame()["type"], "ready")
            q_in.push({"id": "r-hc", "type": "route", "srj": _sample_srj(with_via=False, with_obstacles=False)})
            self.assertTrue(entered.wait(timeout=5.0))
            q_in.push({"id": "hc-1", "type": "hard_cancel"})
            ack = q_out.next_frame()
            self.assertEqual(ack["type"], "ack")
            release.set()
            res = q_out.next_frame()
            self.assertEqual(res["type"], "result")
            self.assertEqual(res["id"], "r-hc")
            self.assertEqual(res["status"], "cancelled")
            self.assertEqual(res["outputs"], {})
            self.assertTrue(res["statistics"]["cancelled"])
            q_in.push({"id": "bye", "type": "shutdown"})
            self.assertEqual(q_out.next_frame()["type"], "shutdown_ack")
        finally:
            q_in.close()
            th.join(timeout=5.0)

    def test_kicad_ipc_entry_unsaved_sync_locked_copper_report_ok_and_build_poses(self) -> None:
        ipc_entry = self._load_ipc_entry()

        # _route_report_ok MUST require verified clean DRC receipt
        self.assertFalse(ipc_entry._route_report_ok({"routed_pcb": "x"})[0])
        self.assertFalse(
            ipc_entry._route_report_ok(
                {"routed_pcb": "x", "drc": {"drc_skipped": True, "violations": 0, "unconnected": 0, "schematic_parity": 0}}
            )[0]
        )
        self.assertTrue(
            ipc_entry._route_report_ok(
                {"routed_pcb": "x", "drc": {"drc_skipped": False, "violations": 0, "unconnected": 0, "schematic_parity": 0}}
            )[0]
        )

        class _Vec:
            def __init__(self, x: int, y: int) -> None:
                self.x = x
                self.y = y

        class _Net:
            def __init__(self, name: str, code: int = 1) -> None:
                self.name = name
                self.code = code

        class _Track:
            def __init__(self, layer: int, width: int, s: tuple[int, int], e: tuple[int, int], net: str, locked: bool = False) -> None:
                self.layer = layer
                self.width = width
                self.start = _Vec(*s)
                self.end = _Vec(*e)
                self.net = _Net(net)
                self.locked = locked
                self.id = ""

        class _FakeBoard:
            def __init__(self, proj_dir: Path, name: str, tracks: list) -> None:
                self._proj = type("Proj", (), {"path": str(proj_dir)})()
                self.name = name
                self._tracks = tracks
                self.commits = 0

            def get_project(self):
                return self._proj

            def get_layer_by_name(self, lname: str) -> int:
                return {"F.Cu": 3, "B.Cu": 34}[lname]

            def get_footprints(self):
                return []

            def get_tracks(self):
                return list(self._tracks)

            def get_vias(self):
                return []

            def get_nets(self):
                return [_Net("GND", 1), _Net("V33", 2)]

            def begin_commit(self):
                self.commits += 1
                return "c1"

            def push_commit(self, c, label):
                pass

            def drop_commit(self, c):
                pass

        with tempfile.TemporaryDirectory(prefix="slime-ipc-sync-") as td:
            root = Path(td)
            pcb = root / "demo.kicad_pcb"
            pcb.write_text(
                '(kicad_pcb (version 20241229)\n'
                '  (net 0 "")\n'
                '  (net 1 "GND")\n'
                '  (net 2 "V33")\n'
                '  (segment (start 12 1) (end 12 15) (width 0.2) (layer "F.Cu") (net 1) (locked))\n'
                ')\n',
                encoding="utf-8",
            )

            # Case 1: unsaved live unlocked track absent from disk -> MUST refuse before launching CLI
            unsaved_board = _FakeBoard(
                root,
                "demo.kicad_pcb",
                tracks=[
                    _Track(3, 200_000, (12_000_000, 1_000_000), (12_000_000, 15_000_000), "GND", locked=True),
                    _Track(3, 200_000, (1_000_000, 1_000_000), (5_000_000, 1_000_000), "V33", locked=False),
                ],
            )
            fake_kc = mock.MagicMock()
            fake_kc.get_board.return_value = unsaved_board
            err_buf = io.StringIO()
            with mock.patch.object(ipc_entry, "_connect_kicad", return_value=(fake_kc, None)), mock.patch.object(
                ipc_entry, "_run_subprocess"
            ) as mock_sub, mock.patch("sys.stderr", err_buf):
                rc = ipc_entry.run_action("route")
            self.assertEqual(rc, 1)
            self.assertIn("unsaved changes", err_buf.getvalue().lower())
            self.assertEqual(mock_sub.call_count, 0)
            self.assertEqual(unsaved_board.commits, 0)

            # Case 2: live == disk with locked copper -> MUST pass --keep-existing-tracks even when keep_existing=False
            synced_board = _FakeBoard(
                root,
                "demo.kicad_pcb",
                tracks=[
                    _Track(3, 200_000, (12_000_000, 1_000_000), (12_000_000, 15_000_000), "GND", locked=True),
                ],
            )
            fake_kc.get_board.return_value = synced_board
            seen_cmds: list[list[str]] = []

            def _fake_sub(cmd: list[str], *, timeout_s: float):
                seen_cmds.append(list(cmd))
                out_idx = cmd.index("-o") + 1
                out_dir = Path(cmd[out_idx])
                out_dir.mkdir(parents=True, exist_ok=True)
                routed_p = out_dir / "demo.routed.kicad_pcb"
                routed_p.write_text(pcb.read_text(encoding="utf-8"), encoding="utf-8")
                sha = hashlib.sha256(routed_p.read_bytes()).hexdigest()
                payload = {
                    "ok": True,
                    "routed_pcb": str(routed_p),
                    "drc": {
                        "drc_skipped": False,
                        "violations": 0,
                        "unconnected": 0,
                        "schematic_parity": 0,
                        "pcb_sha256": sha,
                    },
                }
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

            with mock.patch.object(ipc_entry, "_connect_kicad", return_value=(fake_kc, None)), mock.patch.object(
                ipc_entry, "_run_subprocess", side_effect=_fake_sub
            ), mock.patch.object(ipc_entry, "_apply_route_commit", return_value=0) as mock_commit:
                rc = ipc_entry.run_action("route", keep_existing=False)
            self.assertEqual(rc, 0)
            self.assertEqual(len(seen_cmds), 1)
            self.assertIn("--keep-existing-tracks", seen_cmds[0])
            self.assertFalse(mock_commit.call_args.kwargs["replace_existing"])

            # Case 3: build action with placement_action == "ran" and missing poses.json MUST refuse commit
            def _fake_build_no_poses(cmd: list[str], *, timeout_s: float):
                out_idx = cmd.index("-o") + 1
                out_dir = Path(cmd[out_idx])
                out_dir.mkdir(parents=True, exist_ok=True)
                final_p = out_dir / "demo.routed.kicad_pcb"
                final_p.write_text(pcb.read_text(encoding="utf-8"), encoding="utf-8")
                sha = hashlib.sha256(final_p.read_bytes()).hexdigest()
                payload = {
                    "ok": True,
                    "final_pcb": str(final_p),
                    "placement": {"action": "ran"},
                    "drc": {
                        "drc_skipped": False,
                        "violations": 0,
                        "unconnected": 0,
                        "schematic_parity": 0,
                        "pcb_sha256": sha,
                    },
                }
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

            err_buf2 = io.StringIO()
            with mock.patch.object(ipc_entry, "_connect_kicad", return_value=(fake_kc, None)), mock.patch.object(
                ipc_entry, "_run_subprocess", side_effect=_fake_build_no_poses
            ), mock.patch("sys.stderr", err_buf2):
                rc = ipc_entry.run_action("build")
            self.assertEqual(rc, 1)
            self.assertIn("poses.json", err_buf2.getvalue())
            self.assertEqual(synced_board.commits, 0)


if __name__ == "__main__":
    unittest.main()
