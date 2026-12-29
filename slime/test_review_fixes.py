"""Regression tests locking in all P0/P1 fixes from Astra Review 1 & 2 and Release Gate 1 & 2."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from slime.compat._board_builder import make_internal_drc_report
from slime.compat.daemon import StdioDaemon
from slime.compat.server import make_http_server
from slime.compat.specctra import load_dsn, parse_dsn_text, route_dsn_to_ses
from slime.compat.srj import result_to_srj_traces, route_srj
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

    def test_kicad_ipc_entry_connect_uses_kicad_token_kwarg(self) -> None:
        sys.path.insert(0, str(ROOT / "integrations" / "kicad" / "plugins"))
        import entry as ipc_entry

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


if __name__ == "__main__":
    unittest.main()
