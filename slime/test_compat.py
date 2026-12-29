"""Comprehensive hermetic test suite for slime's compatibility layer and KiCad pure-IPC package."""
from __future__ import annotations

import base64
import contextlib
import io
import json
from pathlib import Path
import queue
import shutil
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import unittest
import urllib.error
import urllib.request
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from integrations.kicad import build_pcm_zip as pcm_builder
except ImportError:
    pcm_builder = None  # type: ignore[assignment]
from slime import __main__ as slime_main
from slime.compat import (
    dsn_to_extracted_board,
    kicad_layer_to_srj,
    load_dsn,
    result_to_srj_traces,
    route_dsn_to_ses,
    route_srj,
    split_design_spec,
    srj_layer_to_kicad,
    srj_to_extracted_board,
    write_ses,
)
from slime.compat._board_builder import make_internal_drc_report, summarize_drc_report
from slime.compat.daemon import CAPABILITIES, PROTOCOL_VERSION, StdioDaemon
from slime.compat.freerouting_cli import main as freerouting_main, parse_freerouting_args
from slime.compat.server import make_http_server
from slime.compat.specctra import parse_sexpr, quote_sexpr_atom
from slime.config import VERSION
from slime.route.config import InMemRouteResult, RouteConfig, UnroutedNetFailure

INTEGRATIONS_KICAD = ROOT / "integrations" / "kicad"

# Compact 18x12 mm 2-layer Specctra DSN (resolution um 10 -> 1 mm = 10000 units)
# Includes:
# - Leading `/` net names (`/SIG1`, `/GND`, `/PWR`, `/SKIP_NET`)
# - KiCad split reference pin token `"REF**"-1` and `"REF**"-2`
# - Net classes `Power` and `Signal`
SAMPLE_DSN = """\
(pcb "test_compat_board"
  (parser
    (string_quote ")
    (space_in_quoted_tokens on)
    (host_cad "KiCad's Pcbnew")
    (host_version "9.0.0")
  )
  (resolution um 10)
  (structure
    (layer F.Cu (type signal) (property (index 0)))
    (layer B.Cu (type signal) (property (index 1)))
    (boundary
      (rect pcb 0 -120000 180000 0)
    )
    (via "Via[0-1]_600:300_um")
    (rule
      (width 2000)
      (clearance 1500)
      (clearance 3000 (type edge))
    )
  )
  (placement
    (component "R_0603"
      (place R1 50000 -40000 front 0)
      (place R2 130000 -40000 front 0)
      (place "REF**" 50000 -80000 front 0)
      (place R3 130000 -80000 front 0)
    )
  )
  (library
    (image "R_0603"
      (pin "Rect_800x800_um" 1 -8000 0)
      (pin "Rect_800x800_um" 2 8000 0)
    )
    (padstack "Rect_800x800_um"
      (shape (rect F.Cu -4000 -4000 4000 4000))
      (attach off)
    )
    (padstack "Via[0-1]_600:300_um"
      (shape (circle F.Cu 6000))
      (shape (circle B.Cu 6000))
      (attach off)
    )
  )
  (network
    (net "/SIG1" (pins R1-1 R2-1))
    (net "/GND" (pins R1-2 R2-2))
    (net "/PWR" (pins "REF**"-1 R3-1))
    (net "/SKIP_NET" (pins "REF**"-2 R3-2))
    (class Signal "/SIG1" "/GND"
      (circuit (use_via "Via[0-1]_600:300_um"))
      (rule (width 2000) (clearance 1500))
    )
    (class Power "/PWR" "/SKIP_NET"
      (circuit (use_via "Via[0-1]_600:300_um"))
      (rule (width 2500) (clearance 1500))
    )
  )
)
"""

SAMPLE_RULES = """\
(rules PCB test_compat_board
  (resolution um 10)
  (rule
    (width 3000)
    (clearance 2000)
    (clearance 4000 (type edge))
  )
  (class HighSpeed "/SIG1"
    (rule (width 2800) (clearance 1800))
  )
)
"""

SAMPLE_KICAD_DRU = """\
(version 1)
(rule "hole clr" (constraint hole_clearance (min 0.35mm)))
(rule "edge clr" (constraint edge_clearance (min 0.55mm)))
(rule "min clr" (constraint clearance (min 0.22mm)))
(rule "min w" (constraint track_width (min 0.25mm)))
"""


def _fast_route_cfg(**overrides: Any) -> RouteConfig:
    base: Dict[str, Any] = {
        "step_um": 200,
        "max_iters": 15,
        "hard_iter": 6,
        "use_physarum": False,
        "straighten_octilinear": False,
        "run_drc": False,
    }
    base.update(overrides)
    return RouteConfig.from_dict(base)


def _sample_srj(
    *,
    with_via: bool = True,
    with_warnings: bool = False,
    with_outline: bool = True,
    with_obstacles: bool = True,
) -> Dict[str, Any]:
    srj: Dict[str, Any] = {
        "layerCount": 2,
        "minTraceWidth": 0.2,
        "nominalTraceWidth": 0.2,
        "minViaPadDiameter": 0.6,
        "minViaHoleDiameter": 0.3,
        "defaultObstacleMargin": 0.15,
        "minBoardEdgeClearance": 0.3,
        "bounds": {"minX": 0.0, "maxX": 18.0, "minY": 0.0, "maxY": 12.0},
        "connections": [
            {
                "name": "SIG_TOP",
                "pointsToConnect": [
                    {"x": 3.0, "y": 3.0, "layer": "top", "pointId": "U1.1"},
                    {"x": 14.0, "y": 3.0, "layer": "top", "pointId": "U2.1"},
                ],
            },
        ],
        "obstacles": [],
    }
    if with_via:
        srj["connections"].append(
            {
                "name": "SIG_VIA",
                "pointsToConnect": [
                    {"x": 3.5, "y": 8.5, "layer": "top", "pointId": "U1.2"},
                    {"x": 13.5, "y": 8.5, "layer": "bottom", "pointId": "U2.2"},
                ],
            }
        )
    if with_outline:
        srj["outline"] = [
            {"x": 0.0, "y": 0.0},
            {"x": 18.0, "y": 0.0},
            {"x": 18.0, "y": 12.0},
            {"x": 0.0, "y": 12.0},
        ]
    if with_obstacles:
        srj["obstacles"] = [
            {
                "type": "rect",
                "layers": ["top"],
                "center": {"x": 8.5, "y": 6.0},
                "width": 1.2,
                "height": 0.8,
                "connectedTo": [],
            },
            {
                "type": "rect",
                "shape": "circle",
                "layers": ["top", "bottom"],
                "center": {"x": 11.5, "y": 6.0},
                "width": 0.9,
                "height": 0.9,
                "connectedTo": [],
            },
            {
                "type": "rect",
                "layers": ["bottom"],
                "center": {"x": 6.0, "y": 6.0},
                "width": 1.4,
                "height": 0.6,
                "ccwRotationDegrees": 35.0,
                "connectedTo": [],
            },
            {
                "type": "rect",
                "layers": ["top", "bottom"],
                "center": {"x": 16.0, "y": 10.0},
                "width": 1.0,
                "height": 1.0,
                "isNonPlatedHole": True,
                "connectedTo": [],
            },
            {
                "type": "rect",
                "layers": ["bottom"],
                "center": {"x": 9.0, "y": 10.2},
                "width": 2.0,
                "height": 0.6,
                "isCopperPour": True,
                "connectedTo": ["GND_POUR"],
            },
            {
                "type": "rect",
                "layers": ["top"],
                "center": {"x": 9.0, "y": 1.2},
                "width": 1.0,
                "height": 0.5,
                "isCopperPour": True,
                "connectedTo": [],
            },
        ]
        # Register GND_POUR as a connection so connected copper pour maps to pour_nets
        srj["connections"].append(
            {
                "name": "GND_POUR",
                "pointsToConnect": [
                    {"x": 9.0, "y": 10.2, "layers": ["top", "bottom"], "pointId": "J1.1"},
                ],
            }
        )
    if with_warnings:
        srj["differentialPairs"] = [{"name": "USB", "positive": "D+", "negative": "D-"}]
        srj["buses"] = [{"name": "SPI", "nets": ["SIG_TOP"]}]
    return srj


def _find_sexpr(node: Any, head: str) -> Optional[List[Any]]:
    if isinstance(node, list) and node:
        if isinstance(node[0], str) and node[0].lower() == head.lower():
            return node
        for child in node[1:]:
            found = _find_sexpr(child, head)
            if found is not None:
                return found
    return None


def _fake_route_result(
    eb: Any,
    cfg: RouteConfig,
    *,
    on_progress=None,
    cancel_event=None,
    unrouted: Optional[List[UnroutedNetFailure]] = None,
    tracks: Optional[List[Tuple[str, int, float, Tuple[float, float], Tuple[float, float]]]] = None,
    vias: Optional[List[Tuple[str, float, float]]] = None,
) -> InMemRouteResult:
    if on_progress is not None:
        on_progress({"stage": "init", "iter": 1, "conflicts": 1})
        on_progress({"stage": "checkpoint", "iter": 2, "conflicts": 0, "checkpoint": True})
    cancelled = bool(cancel_event is not None and cancel_event.is_set())
    default_tracks = (
        [("/SIG1", 0, 0.2, (4.2, 4.0), (12.2, 4.0))]
        if tracks is None and not cancelled
        else list(tracks or ())
    )
    default_vias = list(vias or ())
    failures = list(unrouted or ())
    return InMemRouteResult(
        tracks=default_tracks,
        vias=default_vias,
        route_layers=list(eb.route_layers),
        via_od_mm=eb.via_od_um / 1000.0,
        via_drill_mm=eb.via_drill_um / 1000.0,
        converged=(not cancelled and not failures),
        cancelled=cancelled,
        iterations=2,
        remaining_conflicts=len(failures),
        unrouted_net_failures=failures,
    )


class _QueueReader:
    """Line-oriented blocking stdin substitute for deterministic StdioDaemon tests."""

    def __init__(self) -> None:
        self._q: "queue.Queue[str]" = queue.Queue()

    def push(self, frame: Dict[str, Any]) -> None:
        self._q.put(json.dumps(frame) + "\n")

    def close(self) -> None:
        self._q.put("")

    def readline(self) -> str:
        return self._q.get(timeout=10.0)


class _QueueWriter:
    """Thread-safe NDJSON stdout capture that also allows waiting for each emitted frame."""

    def __init__(self) -> None:
        self._q: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self.frames: List[Dict[str, Any]] = []
        self._lock = threading.Lock()

    def write(self, data: str) -> int:
        for line in data.splitlines():
            if line.strip():
                obj = json.loads(line)
                with self._lock:
                    self.frames.append(obj)
                self._q.put(obj)
        return len(data)

    def flush(self) -> None:
        return None

    def next_frame(self, timeout: float = 10.0) -> Dict[str, Any]:
        return self._q.get(timeout=timeout)


def _http_json(
    url: str,
    *,
    method: str = "GET",
    body: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 15.0,
) -> Tuple[int, Dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req_headers = {"Accept": "application/json"}
    if data is not None:
        req_headers["Content-Type"] = "application/json"
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        return exc.code, json.loads(raw) if raw else {}


class TestSpecctraRoundtrip(unittest.TestCase):
    def test_leading_slash_and_split_ref_token_and_netclasses(self) -> None:
        dsn = load_dsn(SAMPLE_DSN)
        self.assertIn("/SIG1", dsn.nets)
        self.assertIn("/GND", dsn.nets)
        self.assertIn("/PWR", dsn.nets)
        self.assertIn("/SKIP_NET", dsn.nets)
        # KiCad split ref token `"REF**"-1` and `"REF**"-2`
        self.assertEqual(dsn.nets["/PWR"].pins, [("REF**", "1"), ("R3", "1")])
        self.assertEqual(dsn.nets["/SKIP_NET"].pins, [("REF**", "2"), ("R3", "2")])
        self.assertEqual(quote_sexpr_atom("/SIG1"), '"/SIG1"')
        self.assertEqual(quote_sexpr_atom("REF**"), '"REF**"')

        eb = dsn_to_extracted_board(dsn, _fast_route_cfg())
        self.assertIn("REF**.1", eb.pads)
        self.assertIn("REF**.2", eb.pads)
        self.assertEqual(eb.pads["REF**.1"].net, "/PWR")
        self.assertIn("/SIG1", eb.net_pads)
        self.assertIn("/GND", eb.net_pads)

    def test_y_axis_flip_roundtrip(self) -> None:
        dsn_flipped = load_dsn(SAMPLE_DSN, flip_y=True)
        dsn_plain = load_dsn(SAMPLE_DSN, flip_y=False)
        # DSN places R1 at (50000, -40000) with scale 0.0001 mm/unit
        self.assertAlmostEqual(dsn_flipped.placements["R1"].xy_mm[0], 5.0, places=5)
        self.assertAlmostEqual(dsn_flipped.placements["R1"].xy_mm[1], 4.0, places=5)
        self.assertAlmostEqual(dsn_plain.placements["R1"].xy_mm[1], -4.0, places=5)

        fake_res = InMemRouteResult(
            tracks=[("/SIG1", 0, 0.2, (5.0, 4.0), (13.0, 4.0))],
            vias=[("/SIG1", 9.0, 4.0)],
            route_layers=["F.Cu", "B.Cu"],
            via_od_mm=0.6,
            via_drill_mm=0.3,
            converged=True,
            cancelled=False,
            iterations=1,
            remaining_conflicts=0,
        )
        ses_flipped = write_ses(dsn_flipped, fake_res, flip_y=True)
        roots = parse_sexpr(ses_flipped)
        path_node = _find_sexpr(roots[0], "path")
        self.assertIsNotNone(path_node)
        assert path_node is not None
        # (path F.Cu 2000 50000 -40000 130000 -40000) -> original DSN Y=-40000 restored!
        self.assertEqual(path_node[1], "F.Cu")
        self.assertEqual(int(path_node[2]), 2000)
        self.assertEqual([int(x) for x in path_node[3:]], [50000, -40000, 130000, -40000])
        via_node = _find_sexpr(roots[0], "via")
        self.assertIsNotNone(via_node)
        assert via_node is not None
        self.assertEqual(int(via_node[2]), 90000)
        self.assertEqual(int(via_node[3]), -40000)

        ses_plain = write_ses(dsn_plain, fake_res, flip_y=False)
        plain_path = _find_sexpr(parse_sexpr(ses_plain)[0], "path")
        self.assertIsNotNone(plain_path)
        assert plain_path is not None
        self.assertEqual([int(x) for x in plain_path[3:]], [50000, 40000, 130000, 40000])

    def test_plus_delimited_sidecars(self) -> None:
        with tempfile.TemporaryDirectory(prefix="slime-sidecar-") as td:
            tmp = Path(td)
            dsn_p = tmp / "board.dsn"
            rules_p = tmp / "board.rules"
            dru_p = tmp / "board.kicad_dru"
            dsn_p.write_text(SAMPLE_DSN, encoding="utf-8")
            rules_p.write_text(SAMPLE_RULES, encoding="utf-8")
            dru_p.write_text(SAMPLE_KICAD_DRU, encoding="utf-8")

            spec = f"{dsn_p}+{rules_p}+{dru_p}"
            main_path, extras = split_design_spec(spec)
            self.assertEqual(main_path, dsn_p)
            self.assertEqual(extras, [rules_p, dru_p])

            dsn = load_dsn(spec)
            self.assertEqual(dsn.sidecars, [rules_p, dru_p])
            self.assertAlmostEqual(dsn.default_width_mm, 0.30, places=5)
            self.assertAlmostEqual(dsn.default_clearance_mm, 0.22, places=5)
            self.assertAlmostEqual(dsn.edge_clearance_mm, 0.55, places=5)
            self.assertAlmostEqual(dsn.hole_clearance_mm, 0.35, places=5)
            self.assertIn("HighSpeed", dsn.classes)
            self.assertIn("/SIG1", dsn.classes["HighSpeed"].nets)

    def test_route_inmem_and_ses_structure_and_placement_omitted(self) -> None:
        with tempfile.TemporaryDirectory(prefix="slime-ses-") as td:
            ses_path = Path(td) / "out.ses"
            ses_text, res, dsn, eb = route_dsn_to_ses(
                SAMPLE_DSN,
                out_ses=ses_path,
                cfg=_fast_route_cfg(),
            )
            self.assertTrue(ses_path.is_file())
            self.assertEqual(ses_path.read_text(encoding="utf-8"), ses_text)
            self.assertGreater(len(res.tracks), 0)
            self.assertNotIn("(placement", ses_text)

            roots = parse_sexpr(ses_text)
            self.assertEqual(len(roots), 1)
            session = roots[0]
            self.assertEqual(session[0], "session")
            self.assertIsNone(_find_sexpr(session, "placement"))
            routes = _find_sexpr(session, "routes")
            self.assertIsNotNone(routes)
            self.assertIsNotNone(_find_sexpr(routes, "library_out"))
            net_out = _find_sexpr(routes, "network_out")
            self.assertIsNotNone(net_out)
            # Leading `/` net names survive roundtrip
            net_names = [
                child[1]
                for child in net_out[1:]
                if isinstance(child, list) and child and child[0] == "net"
            ]
            self.assertIn("/SIG1", net_names)
            self.assertIn("/GND", net_names)

            # Optional include_placement=True emits (placement ...)
            ses_with_pl = write_ses(dsn, res, include_placement=True)
            self.assertIsNotNone(_find_sexpr(parse_sexpr(ses_with_pl)[0], "placement"))

    def test_ignore_nets_and_ignore_net_classes_and_include_nets(self) -> None:
        dsn = load_dsn(SAMPLE_DSN)

        eb_ign = dsn_to_extracted_board(dsn, _fast_route_cfg(ignore_nets=["/SKIP_NET"]))
        self.assertNotIn("/SKIP_NET", eb_ign.net_pads)
        self.assertIn("/SIG1", eb_ign.net_pads)
        self.assertIn("/PWR", eb_ign.net_pads)

        eb_cls = dsn_to_extracted_board(dsn, _fast_route_cfg(ignore_net_classes=["Power"]))
        self.assertNotIn("/PWR", eb_cls.net_pads)
        self.assertNotIn("/SKIP_NET", eb_cls.net_pads)
        self.assertIn("/SIG1", eb_cls.net_pads)
        self.assertIn("/GND", eb_cls.net_pads)

        eb_inc = dsn_to_extracted_board(dsn, _fast_route_cfg(include_nets=["/SIG1"]))
        self.assertEqual(set(eb_inc.net_pads.keys()), {"/SIG1"})


class TestSrjAdapter(unittest.TestCase):
    def test_layer_mapping_bidirectional(self) -> None:
        pairs = [("top", "F.Cu"), ("bottom", "B.Cu"), ("inner1", "In1.Cu"), ("inner2", "In2.Cu")]
        for srj_name, kicad_name in pairs:
            self.assertEqual(srj_layer_to_kicad(srj_name), kicad_name)
            self.assertEqual(kicad_layer_to_srj(kicad_name), srj_name)
        self.assertEqual(srj_layer_to_kicad("TOP"), "F.Cu")
        self.assertEqual(srj_layer_to_kicad("F.Cu"), "F.Cu")

    def test_obstacles_outline_and_single_vs_multilayer_points(self) -> None:
        srj = _sample_srj(with_via=True, with_warnings=True, with_outline=True, with_obstacles=True)
        # Override polygon outline to verify it takes precedence over bounds
        srj["outline"] = [
            {"x": 0.0, "y": 0.0},
            {"x": 20.0, "y": 0.0},
            {"x": 20.0, "y": 14.0},
            {"x": 0.0, "y": 14.0},
        ]
        eb = srj_to_extracted_board(srj, _fast_route_cfg())
        self.assertEqual(eb.board_poly.bounds, (0.0, 0.0, 20.0, 14.0))
        self.assertGreaterEqual(len(eb.holes), 1)
        self.assertIn("GND_POUR", eb.pour_nets)
        self.assertGreaterEqual(len(eb.keep_tracks[0]), 1)
        self.assertGreaterEqual(len(eb.keep_vias), 1)
        # Single-layer vs multi-layer connection points
        self.assertEqual(eb.pads["U1.1"].layers, [0])
        self.assertFalse(eb.pads["U1.1"].is_pth)
        self.assertEqual(eb.pads["U2.2"].layers, [1])
        self.assertFalse(eb.pads["U2.2"].is_pth)
        self.assertEqual(eb.pads["J1.1"].layers, [0, 1])
        self.assertTrue(eb.pads["J1.1"].is_pth)

    def test_end_to_end_route_srj_emits_wires_vias_and_warnings(self) -> None:
        srj = _sample_srj(with_via=True, with_warnings=True, with_outline=True, with_obstacles=True)
        out = route_srj(srj, _fast_route_cfg())
        self.assertIn("output_simple_route_json", out)
        self.assertIn("output_traces", out)
        traces = out["output_traces"]
        self.assertIsInstance(traces, list)
        self.assertGreater(len(traces), 0)

        route_types = set()
        for tr in traces:
            self.assertEqual(tr["type"], "pcb_trace")
            self.assertIn("pcb_trace_id", tr)
            self.assertIn("connection_name", tr)
            for item in tr["route"]:
                route_types.add(item["route_type"])
                if item["route_type"] == "wire":
                    for k in ("x", "y", "width", "layer"):
                        self.assertIn(k, item)
                elif item["route_type"] == "via":
                    for k in ("x", "y", "from_layer", "to_layer", "via_diameter", "via_hole_diameter"):
                        self.assertIn(k, item)
        self.assertIn("wire", route_types)
        self.assertIn("via", route_types)

        warnings = out["stats"]["warnings"]
        self.assertTrue(any("differentialPairs" in w for w in warnings))
        self.assertTrue(any("buses" in w for w in warnings))

    def test_result_to_srj_traces_direct(self) -> None:
        fake = InMemRouteResult(
            tracks=[("NET1", 0, 0.2, (1.0, 1.0), (5.0, 1.0)), ("NET1", 1, 0.2, (5.0, 1.0), (9.0, 1.0))],
            vias=[("NET1", 5.0, 1.0)],
            route_layers=["F.Cu", "B.Cu"],
            via_od_mm=0.6,
            via_drill_mm=0.3,
            converged=True,
            cancelled=False,
            iterations=1,
            remaining_conflicts=0,
        )
        traces = result_to_srj_traces(fake)
        self.assertEqual(len(traces), 1)
        via_entries = [r for r in traces[0]["route"] if r["route_type"] == "via"]
        self.assertEqual(len(via_entries), 1)
        self.assertEqual({via_entries[0]["from_layer"], via_entries[0]["to_layer"]}, {"top", "bottom"})


class TestFreeroutingCli(unittest.TestCase):
    def test_version_flag_both_entrypoints(self) -> None:
        for runner in (lambda: freerouting_main(["--version"]), lambda: slime_main.main(["freerouting", "--version"])):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = runner()
            self.assertEqual(rc, 0)
            self.assertIn(VERSION, buf.getvalue())

    def test_parse_canonical_and_legacy_flags(self) -> None:
        opts = parse_freerouting_args(
            [
                "-de",
                "a.dsn",
                "-do",
                "a.ses",
                "-drc",
                "drc.json",
                "-mp",
                "12",
                "-inc",
                "Power,HV",
                "--router.autorouter.max_passes=15",
                "--router.result_json=result.json",
                "--cli.progress_format=ndjson",
                "--gui.enabled=false",
                "--slime.strict-exit",
            ]
        )
        self.assertEqual(opts["de"], "a.dsn")
        self.assertEqual(opts["do"], "a.ses")
        self.assertEqual(opts["drc"], "drc.json")
        self.assertEqual(opts["max_passes"], 15)
        self.assertEqual(opts["ignore_net_classes"], ["Power", "HV"])
        self.assertEqual(opts["result_json"], "result.json")
        self.assertEqual(opts["progress_format"], "ndjson")
        self.assertTrue(opts["strict_exit"])

    def test_missing_input_returns_1(self) -> None:
        with tempfile.TemporaryDirectory(prefix="slime-cli-miss-") as td:
            missing = Path(td) / "nonexistent.dsn"
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = freerouting_main(["-de", str(missing)])
            self.assertEqual(rc, 1)

    def test_canonical_and_legacy_route_outputs_drc_and_result_json(self) -> None:
        with tempfile.TemporaryDirectory(prefix="slime-cli-") as td:
            tmp = Path(td)
            dsn_p = tmp / "board.dsn"
            ses_p = tmp / "board.ses"
            drc_p = tmp / "drc.json"
            res_p = tmp / "result.json"
            dsn_p.write_text(SAMPLE_DSN, encoding="utf-8")

            stdout_buf = io.StringIO()
            with contextlib.redirect_stdout(stdout_buf):
                rc = freerouting_main(
                    [
                        "-de",
                        str(dsn_p),
                        "-do",
                        str(ses_p),
                        "-drc",
                        str(drc_p),
                        "-inc",
                        "Power",
                        "--router.autorouter.max_passes=15",
                        f"--router.result_json={res_p}",
                        "--cli.progress_format=ndjson",
                        "--gui.enabled=false",
                    ],
                    route_fn=lambda eb, cfg, on_progress=None, cancel_event=None: _fake_route_result(
                        eb, cfg, on_progress=on_progress, cancel_event=cancel_event
                    ),
                )
            self.assertEqual(rc, 0)
            self.assertTrue(ses_p.is_file())
            self.assertTrue(drc_p.is_file())
            self.assertTrue(res_p.is_file())

            drc = json.loads(drc_p.read_text(encoding="utf-8"))
            self.assertEqual(drc["$schema"], "https://schemas.kicad.org/drc.v1.json")
            self.assertEqual(drc["coordinate_units"], "mm")
            self.assertIn("violations", drc)
            self.assertIn("unconnected_items", drc)

            manifest = json.loads(res_p.read_text(encoding="utf-8"))
            self.assertTrue(manifest["output_written"])
            self.assertIn("board_statistics", manifest)
            self.assertIn("unrouted_net_failures", manifest["board_statistics"])

            ndjson_lines = [json.loads(line) for line in stdout_buf.getvalue().splitlines() if line.strip()]
            types = [ev.get("type") for ev in ndjson_lines]
            self.assertIn("progress", types)
            self.assertIn("result", types)

    def test_strict_exit_returns_2_on_unrouted_while_default_returns_0(self) -> None:
        with tempfile.TemporaryDirectory(prefix="slime-cli-strict-") as td:
            tmp = Path(td)
            dsn_p = tmp / "board.dsn"
            ses_p = tmp / "board.ses"
            drc_p = tmp / "drc.json"
            res_p = tmp / "result.json"
            dsn_p.write_text(SAMPLE_DSN, encoding="utf-8")

            unrouted = [
                UnroutedNetFailure(
                    net_name="/SIG1",
                    failure_type="blocked",
                    category="CONGESTION",
                    retryable=True,
                    permanent_blocker=False,
                    description="No path found for /SIG1",
                )
            ]
            fake_fn = lambda eb, cfg, on_progress=None, cancel_event=None: _fake_route_result(
                eb, cfg, on_progress=on_progress, cancel_event=cancel_event, unrouted=unrouted
            )

            rc_default = freerouting_main(
                ["-de", str(dsn_p), "-do", str(ses_p), "-drc", str(drc_p), "-mp", "5"],
                route_fn=fake_fn,
            )
            self.assertEqual(rc_default, 0)

            rc_strict = freerouting_main(
                [
                    "-de",
                    str(dsn_p),
                    "-do",
                    str(ses_p),
                    "-drc",
                    str(drc_p),
                    f"--router.result_json={res_p}",
                    "--slime.strict-exit",
                ],
                route_fn=fake_fn,
            )
            self.assertEqual(rc_strict, 2)
            manifest = json.loads(res_p.read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["board_statistics"]["unrouted_net_failures"]), 1)

    def test_slime_main_freerouting_dispatch_real_route(self) -> None:
        with tempfile.TemporaryDirectory(prefix="slime-cli-real-") as td:
            tmp = Path(td)
            dsn_p = tmp / "board.dsn"
            ses_p = tmp / "board.ses"
            dsn_p.write_text(SAMPLE_DSN, encoding="utf-8")
            rc = slime_main.main(["freerouting", "-de", str(dsn_p), "-do", str(ses_p), "-mp", "12", "-inc", "Power"])
            self.assertEqual(rc, 0)
            ses_txt = ses_p.read_text(encoding="utf-8")
            self.assertIn("(session", ses_txt)
            self.assertNotIn("(placement", ses_txt)


class TestStdioDaemon(unittest.TestCase):
    def test_sync_commands_ready_ping_schema_drc_shutdown(self) -> None:
        cmds = [
            {"id": 1, "type": "ping"},
            {"id": 2, "type": "get_schema"},
            {"id": 3, "type": "drc", "design": SAMPLE_DSN},
            {"id": 4, "type": "shutdown"},
        ]
        stdin = io.StringIO("\n".join(json.dumps(c) for c in cmds) + "\n")
        stdout = io.StringIO()
        daemon = StdioDaemon(stdin, stdout)
        rc = daemon.run()
        self.assertEqual(rc, 0)

        frames = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
        self.assertEqual(frames[0]["type"], "ready")
        self.assertEqual(frames[0]["protocol_version"], PROTOCOL_VERSION)
        self.assertEqual(frames[0]["capabilities"], CAPABILITIES)

        by_id = {f.get("id"): f for f in frames if "id" in f}
        self.assertEqual(by_id[1]["type"], "pong")
        self.assertEqual(by_id[2]["type"], "schema")
        self.assertEqual(by_id[2]["route_config_schema"]["title"], "SlimeRouteConfig")
        self.assertEqual(by_id[3]["type"], "drc_result")
        self.assertEqual(by_id[3]["drc"]["$schema"], "https://schemas.kicad.org/drc.v1.json")
        self.assertEqual(by_id[4]["type"], "shutdown_ack")

    def test_async_route_dsn_srj_progress_checkpoint_and_soft_cancel(self) -> None:
        started = threading.Event()
        allow_finish = threading.Event()

        def controlled_route(eb: Any, cfg: RouteConfig, on_progress=None, cancel_event=None) -> InMemRouteResult:
            if on_progress is not None:
                on_progress({"stage": "iter", "iter": 1, "conflicts": 2})
                on_progress({"stage": "ckpt", "iter": 2, "conflicts": 0, "checkpoint": True})
            if cfg.ignore_nets == ["__hold__"]:
                started.set()
                cancel_event.wait(timeout=5.0)
                allow_finish.set()
            return _fake_route_result(eb, cfg, on_progress=None, cancel_event=cancel_event)

        stdin = _QueueReader()
        stdout = _QueueWriter()
        daemon = StdioDaemon(stdin, stdout, route_fn=controlled_route)
        thread = threading.Thread(target=daemon.run, daemon=True)
        thread.start()

        try:
            ready = stdout.next_frame()
            self.assertEqual(ready["type"], "ready")
            self.assertEqual(ready["protocol_version"], 1)

            # Inline DSN route -> progress + checkpoint + result
            stdin.push({"id": "r-dsn", "type": "route", "design": SAMPLE_DSN, "options": {"run_drc": True}})
            dsn_types = []
            dsn_result = None
            while dsn_result is None:
                fr = stdout.next_frame()
                dsn_types.append(fr["type"])
                if fr["type"] == "result" and fr.get("id") == "r-dsn":
                    dsn_result = fr
            self.assertIn("progress", dsn_types)
            self.assertIn("checkpoint", dsn_types)
            self.assertEqual(dsn_result["status"], "completed")
            self.assertIn("(session", dsn_result["outputs"]["ses_utf8"])
            self.assertEqual(dsn_result["drc"]["$schema"], "https://schemas.kicad.org/drc.v1.json")

            # Inline SRJ route -> progress + checkpoint + result
            stdin.push({"id": "r-srj", "type": "route", "srj": _sample_srj(with_via=False, with_obstacles=False)})
            srj_types = []
            srj_result = None
            while srj_result is None:
                fr = stdout.next_frame()
                srj_types.append(fr["type"])
                if fr["type"] == "result" and fr.get("id") == "r-srj":
                    srj_result = fr
            self.assertIn("progress", srj_types)
            self.assertIn("checkpoint", srj_types)
            self.assertEqual(srj_result["status"], "completed")
            self.assertIn("srj_traces", srj_result["outputs"])

            # Soft cancel an active route
            stdin.push(
                {
                    "id": "r-cancel",
                    "type": "route",
                    "design": SAMPLE_DSN,
                    "settings": {"ignore_nets": ["__hold__"]},
                }
            )
            self.assertTrue(started.wait(timeout=5.0))
            stdin.push({"id": "c-1", "type": "soft_cancel"})

            ack_seen = False
            cancel_result = None
            while not (ack_seen and cancel_result is not None):
                fr = stdout.next_frame()
                if fr["type"] == "ack" and fr.get("id") == "c-1":
                    self.assertEqual(fr["command"], "soft_cancel")
                    self.assertEqual(fr["target_id"], "r-cancel")
                    ack_seen = True
                elif fr["type"] == "result" and fr.get("id") == "r-cancel":
                    cancel_result = fr
            self.assertTrue(allow_finish.is_set())
            self.assertEqual(cancel_result["status"], "cancelled")
            self.assertTrue(cancel_result["statistics"]["cancelled"])

            stdin.push({"id": "bye", "type": "shutdown"})
            while True:
                fr = stdout.next_frame()
                if fr["type"] == "shutdown_ack":
                    self.assertEqual(fr["id"], "bye")
                    break
        finally:
            stdin.close()
            thread.join(timeout=5.0)
            self.assertFalse(thread.is_alive())


class TestHttpCompatServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._stderr_ctx = contextlib.redirect_stderr(io.StringIO())
        cls._stderr_ctx.__enter__()
        cls.srv = make_http_server(
            "127.0.0.1",
            0,
            compat="all",
            no_auth=True,
            route_fn=_fake_route_result,
        )
        cls.port = cls.srv.server_address[1]
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.srv.shutdown()
        cls.srv.server_close()
        cls.thread.join(timeout=5.0)
        cls._stderr_ctx.__exit__(None, None, None)

    def test_freerouting_rest_v1_full_lifecycle_and_sync_autoroute(self) -> None:
        code, status = _http_json(f"{self.base}/v1/system/status")
        self.assertEqual(code, 200)
        self.assertEqual(status["status"], "OK")
        self.assertEqual(status["version"], VERSION)

        code, openapi = _http_json(f"{self.base}/openapi/openapi.json")
        self.assertEqual(code, 200)
        self.assertEqual(openapi["openapi"], "3.0.3")
        self.assertIn("/v1/autoroute", openapi["paths"])

        code, sess = _http_json(f"{self.base}/v1/sessions/create", method="POST", body={"host": "test"})
        self.assertEqual(code, 200)
        sid = sess["id"]

        code, job = _http_json(
            f"{self.base}/v1/jobs/enqueue",
            method="POST",
            body={"session_id": sid, "name": "test_board"},
        )
        self.assertEqual(code, 200)
        jid = job["id"]

        code, job = _http_json(
            f"{self.base}/v1/jobs/{jid}/settings",
            method="POST",
            body={"autorouter": {"max_passes": 10}},
        )
        self.assertEqual(code, 200)

        dsn_b64 = base64.b64encode(SAMPLE_DSN.encode("utf-8")).decode("ascii")
        code, uploaded = _http_json(
            f"{self.base}/v1/jobs/{jid}/input",
            method="POST",
            body={"filename": "board.dsn", "data": dsn_b64},
        )
        self.assertEqual(code, 200)
        self.assertEqual(uploaded["size"], len(SAMPLE_DSN.encode("utf-8")))

        code, _ = _http_json(f"{self.base}/v1/jobs/{jid}/start", method="PUT")
        self.assertEqual(code, 200)

        deadline = time.monotonic() + 10.0
        polled: Dict[str, Any] = {}
        while time.monotonic() < deadline:
            code, polled = _http_json(f"{self.base}/v1/jobs/{jid}")
            self.assertEqual(code, 200)
            if polled["state"] in ("COMPLETED", "FAILED", "CANCELLED"):
                break
            time.sleep(0.02)
        self.assertEqual(polled["state"], "COMPLETED")

        code, out = _http_json(f"{self.base}/v1/jobs/{jid}/output")
        self.assertEqual(code, 200)
        raw = base64.b64decode(out["data"])
        self.assertEqual(len(raw), out["size"])
        self.assertEqual(zlib.crc32(raw) & 0xFFFFFFFF, out["crc32"])
        self.assertIn(b"(session", raw)

        code, drc = _http_json(f"{self.base}/v1/jobs/{jid}/drc")
        self.assertEqual(code, 200)
        self.assertEqual(drc["$schema"], "https://schemas.kicad.org/drc.v1.json")

        code, drc_sum = _http_json(f"{self.base}/v1/jobs/{jid}/drc/summary")
        self.assertEqual(code, 200)
        self.assertIn("violation_count", drc_sum)
        self.assertIn("clean", drc_sum)

        code, sync = _http_json(
            f"{self.base}/v1/autoroute",
            method="POST",
            body={
                "file_content": SAMPLE_DSN,
                "output_formats": ["SES", "DRC_JSON", "DRC_SUMMARY"],
            },
        )
        self.assertEqual(code, 200)
        self.assertEqual(sync["status"], "COMPLETED")
        self.assertIn("(session", sync["outputs"]["SES"])
        self.assertEqual(sync["outputs"]["DRC_JSON"]["$schema"], "https://schemas.kicad.org/drc.v1.json")
        self.assertIn("violation_count", sync["outputs"]["DRC_SUMMARY"])

    def test_tscircuit_http_api_sync_and_async(self) -> None:
        srj = _sample_srj(with_via=False, with_obstacles=False)
        code, solved = _http_json(
            f"{self.base}/autorouting/solve",
            method="POST",
            body={"input_simple_route_json": srj},
        )
        self.assertEqual(code, 200)
        self.assertIn("autorouting_result", solved)
        self.assertIsInstance(solved["autorouting_result"]["output_traces"], list)

        code, created = _http_json(
            f"{self.base}/autorouting/jobs/create",
            method="POST",
            body={"input_simple_route_json": srj, "display_name": "srj-test"},
        )
        self.assertEqual(code, 200)
        ajid = created["autorouting_job"]["autorouting_job_id"]

        deadline = time.monotonic() + 10.0
        job_state: Dict[str, Any] = {}
        while time.monotonic() < deadline:
            code, job_state = _http_json(f"{self.base}/autorouting/jobs/get?autorouting_job_id={ajid}")
            self.assertEqual(code, 200)
            if job_state["autorouting_job"]["is_finished"]:
                break
            time.sleep(0.02)
        self.assertTrue(job_state["autorouting_job"]["is_finished"])
        self.assertFalse(job_state["autorouting_job"]["has_error"])

        code, output = _http_json(f"{self.base}/autorouting/jobs/get_output?autorouting_job_id={ajid}")
        self.assertEqual(code, 200)
        self.assertIsInstance(output["autorouting_job_output"]["output_pcb_traces"], list)

    def test_mcp_and_a2a_agent_card(self) -> None:
        code, card = _http_json(f"{self.base}/.well-known/agent.json")
        self.assertEqual(code, 200)
        self.assertEqual(card["name"], "slime")
        self.assertTrue(card["capabilities"]["mcp"])

        code, init = _http_json(
            f"{self.base}/v1/mcp",
            method="POST",
            body={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        )
        self.assertEqual(code, 200)
        self.assertEqual(init["result"]["protocolVersion"], "2024-11-05")

        code, listed = _http_json(
            f"{self.base}/v1/mcp",
            method="POST",
            body={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        )
        self.assertEqual(code, 200)
        tool_names = {t["name"] for t in listed["result"]["tools"]}
        self.assertIn("slime_status", tool_names)
        self.assertIn("slime_route", tool_names)

        code, called = _http_json(
            f"{self.base}/v1/mcp",
            method="POST",
            body={"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "slime_status", "arguments": {}}},
        )
        self.assertEqual(code, 200)
        payload = json.loads(called["result"]["content"][0]["text"])
        self.assertEqual(payload["status"], "OK")
        self.assertIn("job_count", payload)

    def test_bearer_token_auth(self) -> None:
        token = "slime-hermetic-token"
        srv = make_http_server("127.0.0.1", 0, compat="all", no_auth=False, api_key=token, route_fn=_fake_route_result)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url_base = f"http://127.0.0.1:{srv.server_address[1]}"
            # Public endpoints stay accessible
            code, _ = _http_json(f"{url_base}/v1/system/status")
            self.assertEqual(code, 200)
            # Missing token -> 401
            code, _ = _http_json(f"{url_base}/v1/sessions/list")
            self.assertEqual(code, 401)
            # Valid Bearer token -> 200
            code, sessions = _http_json(
                f"{url_base}/v1/sessions/list",
                headers={"Authorization": f"Bearer {token}"},
            )
            self.assertEqual(code, 200)
            self.assertIsInstance(sessions, list)
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=5.0)


class TestKiCadPcmPackage(unittest.TestCase):
    def _require_integrations(self) -> None:
        if pcm_builder is None or not (ROOT / "integrations").is_dir() or not INTEGRATIONS_KICAD.is_dir():
            self.skipTest("integrations directory not present in installed wheel")

    def test_metadata_json_pcm_v2_invariants(self) -> None:
        self._require_integrations()
        assert pcm_builder is not None
        meta = json.loads((INTEGRATIONS_KICAD / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(pcm_builder.validate_metadata_v2(meta), [])
        self.assertEqual(meta["$schema"], pcm_builder.PCM_SCHEMA_V2)
        self.assertIn(".", meta["identifier"])
        self.assertEqual(len(meta["versions"]), 1)
        v0 = meta["versions"][0]
        self.assertEqual(v0["runtime"], "ipc")
        for forbidden in ("download_url", "download_sha256", "download_size", "install_size"):
            self.assertNotIn(forbidden, v0)

        # Negative validation checks
        bad = json.loads(json.dumps(meta))
        bad["versions"][0]["download_url"] = "https://example.invalid/pkg.zip"
        self.assertTrue(any("download_url" in e for e in pcm_builder.validate_metadata_v2(bad)))

    def test_plugin_json_api_v1_invariants(self) -> None:
        self._require_integrations()
        assert pcm_builder is not None
        meta = json.loads((INTEGRATIONS_KICAD / "metadata.json").read_text(encoding="utf-8"))
        plugins_dir = INTEGRATIONS_KICAD / "plugins"
        plugin = json.loads((plugins_dir / "plugin.json").read_text(encoding="utf-8"))
        self.assertEqual(pcm_builder.validate_plugin_v1(plugin, plugins_dir, expected_id=meta["identifier"]), [])
        self.assertEqual(plugin["runtime"]["type"], "python")
        actions = {a["identifier"]: a for a in plugin["actions"]}
        self.assertIn("route_board", actions)
        self.assertIn("place_board", actions)
        self.assertEqual(actions["route_board"]["scopes"], ["pcb"])
        self.assertEqual(actions["place_board"]["scopes"], ["pcb"])

    def test_build_pcm_zip_layout_no_extra_wrapper(self) -> None:
        self._require_integrations()
        assert pcm_builder is not None
        meta = json.loads((INTEGRATIONS_KICAD / "metadata.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory(prefix="slime-pcm-") as td:
            out_zip = Path(td) / "slime.zip"
            built = pcm_builder.build_pcm_zip(INTEGRATIONS_KICAD, out_zip=out_zip)
            self.assertEqual(built, out_zip.resolve())
            with zipfile.ZipFile(out_zip, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("metadata.json", names)
                self.assertIn("plugins/plugin.json", names)
                self.assertIn("plugins/entry.py", names)
                bad_prefix = f"plugins/{meta['identifier']}/"
                self.assertFalse(any(n.startswith(bad_prefix) for n in names))
                self.assertFalse(any(n.endswith(".pyc") or "__pycache__" in n for n in names))

    def test_build_pcm_zip_has_valid_icon_asset(self) -> None:
        self._require_integrations()
        assert pcm_builder is not None
        with tempfile.TemporaryDirectory(prefix="slime-pcm-icon-") as td:
            out_zip = Path(td) / "slime.zip"
            pcm_builder.build_pcm_zip(INTEGRATIONS_KICAD, out_zip=out_zip)
            with zipfile.ZipFile(out_zip, "r") as zf:
                icon_names = sorted(
                    n for n in zf.namelist() if n.startswith("resources/") and n.lower().endswith((".png", ".svg"))
                )
                self.assertTrue(icon_names, "PCM ZIP is missing an icon asset under resources/ (*.png or *.svg)")
                raw = zf.read(icon_names[0])
                if icon_names[0].lower().endswith(".png"):
                    self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))
                else:
                    self.assertIn(b"<svg", raw)

    def test_build_pcm_zip_bundles_resources_dir_when_present(self) -> None:
        self._require_integrations()
        assert pcm_builder is not None
        with tempfile.TemporaryDirectory(prefix="slime-pcm-synth-") as td:
            tmp = Path(td)
            pkg = tmp / "kicad_pkg"
            shutil.copytree(INTEGRATIONS_KICAD, pkg)
            res_dir = pkg / "resources"
            res_dir.mkdir(exist_ok=True)
            png_stub = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
            (res_dir / "icon.png").write_bytes(png_stub)
            out_zip = tmp / "out.zip"
            pcm_builder.build_pcm_zip(pkg, out_zip=out_zip)
            with zipfile.ZipFile(out_zip, "r") as zf:
                self.assertIn("resources/icon.png", zf.namelist())
                self.assertEqual(zf.read("resources/icon.png"), png_stub)

    def test_internal_drc_report_helper(self) -> None:
        dsn = load_dsn(SAMPLE_DSN)
        eb = dsn_to_extracted_board(dsn, _fast_route_cfg())
        res = InMemRouteResult(
            tracks=[("/SIG1", 0, 0.2, (4.0, 4.0), (10.0, 4.0)), ("/GND", 0, 0.2, (4.0, 4.05), (10.0, 4.05))],
            vias=[],
            route_layers=["F.Cu", "B.Cu"],
            via_od_mm=0.6,
            via_drill_mm=0.3,
            converged=True,
            cancelled=False,
            iterations=1,
            remaining_conflicts=0,
        )
        drc = make_internal_drc_report(eb, res, source_name="test")
        summary = summarize_drc_report(drc)
        self.assertEqual(drc["$schema"], "https://schemas.kicad.org/drc.v1.json")
        self.assertGreater(summary["violation_count"], 0)
        self.assertFalse(summary["clean"])

    def test_real_kicad10_dsn_ses_roundtrip_and_pro_sidecar(self) -> None:
        try:
            from slime._kicad import pcbnew, run_kicad_drc
            from slime.config import resolve_kicad_cli

            k = pcbnew()
            if not resolve_kicad_cli().exists():
                self.skipTest("kicad-cli not installed")
        except ImportError:
            self.skipTest("pcbnew not available")

        with tempfile.TemporaryDirectory(prefix="slime-kicad-dsn-") as td:
            out = Path(td)
            b = k.CreateEmptyBoard()
            pts = [(0, 0), (20_000_000, 0), (20_000_000, 15_000_000), (0, 15_000_000)]
            for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
                seg = k.PCB_SHAPE(b)
                seg.SetShape(k.SHAPE_T_SEGMENT)
                seg.SetLayer(k.Edge_Cuts)
                seg.SetStart(k.VECTOR2I(x0, y0))
                seg.SetEnd(k.VECTOR2I(x1, y1))
                seg.SetWidth(100_000)
                b.Add(seg)

            n1 = k.NETINFO_ITEM(b, "/SIG_A", 1)
            n2 = k.NETINFO_ITEM(b, "SIG_B", 2)
            b.Add(n1)
            b.Add(n2)
            for ref, x_mm, y_mm, na, nb in (("R1", 4.0, 5.0, n1, n2), ("R2", 16.0, 10.0, n2, n1)):
                fp = k.FOOTPRINT(b)
                fp.SetReference(ref)
                fp.Reference().SetVisible(False)
                fp.SetPosition(k.VECTOR2I(int(x_mm * 1e6), int(y_mm * 1e6)))
                for idx, (dx, net) in enumerate(((-1.0, na), (1.0, nb)), 1):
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

            pcb_in = out / "mini.kicad_pcb"
            self.assertTrue(k.SaveBoard(str(pcb_in), b, True))
            dsn_path = out / "mini.dsn"
            self.assertTrue(k.ExportSpecctraDSN(b, str(dsn_path)))
            del b

            # Also verify +sidecar .kicad_pro min_track_width extraction
            pro_path = out / "mini.kicad_pro"
            pro_path.write_text(json.dumps({"board": {"design_settings": {"rules": {"min_track_width": 0.16}}}}))
            parsed = load_dsn(f"{dsn_path}+{pro_path}")
            self.assertTrue(parsed.has_explicit_unit)
            self.assertAlmostEqual(parsed.default_width_mm, 0.16, places=4)
            self.assertIsNotNone(parsed.boundary)
            self.assertAlmostEqual(parsed.boundary.area, 300.0, places=1)

            from slime.compat import freerouting_cli

            ses_path = out / "mini.ses"
            rc = freerouting_cli.main([
                "-de", f"{dsn_path}+{pro_path}",
                "-do", str(ses_path),
                "--router.autorouter.max_passes=30",
                "--gui.enabled=false",
            ])
            self.assertEqual(rc, 0)

            b2 = k.LoadBoard(str(pcb_in))
            imp_ok = k.ImportSpecctraSES(b2, str(ses_path))
            self.assertTrue(imp_ok is True or (type(imp_ok) is int and imp_ok == 0))
            pcb_routed = out / "mini_routed.kicad_pcb"
            (out / "mini_routed.kicad_pro").write_text(pro_path.read_text())
            self.assertTrue(k.SaveBoard(str(pcb_routed), b2, True))
            net_names = {t.GetNetname() for t in b2.GetTracks() if t.Type() == k.PCB_TRACE_T}
            self.assertEqual(net_names, {"/SIG_A", "SIG_B"})
            del b2

            dr = run_kicad_drc(pcb_routed, out / "kicad_drc.json", refill_zones=False, schematic_parity=False)
            self.assertEqual(len(dr.get("violations", [])), 0)
            self.assertEqual(len(dr.get("unconnected_items", [])), 0)

    def test_kicad_pcb_sidecar_footprint_clearance_and_gnd_stitch(self) -> None:
        from slime.compat import freerouting_cli
        from slime.compat._board_builder import stitch_gnd_vias

        with tempfile.TemporaryDirectory(prefix="slime-pcb-sidecar-") as td:
            root = Path(td)
            dsn_p = root / "demo.dsn"
            pcb_p = root / "demo.kicad_pcb"
            dsn_p.write_text(SAMPLE_DSN, encoding="utf-8")
            pcb_p.write_text(
                '(kicad_pcb (version 20241229)\n'
                '  (footprint "Test:R_0603" (layer "F.Cu")\n'
                '    (property "Reference" "R1" (at 0 0 0) (layer "F.SilkS"))\n'
                '    (clearance 0.22)\n'
                '  )\n'
                '  (zone (net 2) (net_name "/GND") (layer "F.Cu"))\n'
                ')\n',
                encoding="utf-8",
            )
            parsed = load_dsn(dsn_p, load_adjacent_files=True)
            self.assertAlmostEqual(parsed.footprint_clearances_mm.get("R1", 0.0), 0.22, places=4)
            self.assertIn("/GND", parsed.pour_nets)
            eb = dsn_to_extracted_board(parsed, _fast_route_cfg())
            r1_pads = [p for p in eb.pads.values() if p.ref == "R1"]
            self.assertTrue(r1_pads and all(p.clearance_mm >= 0.22 for p in r1_pads))

            # Verify --feature_flags.load_adjacent_files=true and --slime.stitch-gnd parse cleanly
            parsed_cli = freerouting_cli.parse_freerouting_args([
                "-de", str(dsn_p),
                "-do", str(root / "demo.ses"),
                "--feature_flags.load_adjacent_files=true",
                "--slime.stitch-gnd",
            ])
            self.assertTrue(parsed_cli["load_adjacent_files"])
            self.assertTrue(parsed_cli["stitch_gnd"])
            self.assertEqual(parsed_cli["warnings"], [])

            # Verify pure-Shapely stitch_gnd_vias adds clean GND vias on an open board
            res = InMemRouteResult(
                tracks=[], vias=[], route_layers=list(eb.route_layers),
                via_od_mm=eb.via_od_um / 1000.0, via_drill_mm=eb.via_drill_um / 1000.0,
                converged=True, cancelled=False, iterations=1, remaining_conflicts=0,
            )
            stitched = stitch_gnd_vias(eb, res)
            self.assertGreater(len(stitched), 0)
            self.assertTrue(all(v[0] == "/GND" for v in stitched))


if __name__ == "__main__":
    unittest.main()
