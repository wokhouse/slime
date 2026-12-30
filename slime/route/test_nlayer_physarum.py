"""Comprehensive unit tests for true L-layer Physarum (PH02/PHR2), star-node vias, and span-aware C kernel."""
from __future__ import annotations

from pathlib import Path
import struct
import sys
import unittest

import numpy as np
import shapely as sh

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slime.route.config import RouteConfig
from slime.route.emit import resolve_via_emit_records
from slime.route.extract import ExtractedBoard, PadInfo
from slime.route.kernel import KernelHandle
from slime.route.physarum import (
    LAYER_PLANE_DEDICATED,
    LAYER_PLANE_MIXED,
    LAYER_SIG_ANY,
    LAYER_SIG_H,
    LAYER_SIG_V,
    PH02_FLAG_FP16_BBOX,
    VIA_KIND_BLIND,
    VIA_KIND_BURIED,
    VIA_KIND_MICROVIA,
    VIA_KIND_THROUGH,
    LayerSpec,
    PhysarumGuide,
    ViaTypeSpec,
    _solve_physarum_nlayer_scipy,
    build_default_via_specs,
    build_stackup_layer_specs,
    decode_physarum_v2_response,
    encode_physarum_v2_request,
    encode_physarum_v2_response,
    solve_physarum_nlayer,
)
from slime.route.solver import route_inmem


def _make_synthetic_nlayer_board(
    route_layers: list[str],
    *,
    all_copper_layers: list[str] | None = None,
    dedicated_plane_layers: set[str] | None = None,
    plane_nets: dict[str, list[str]] | None = None,
    W: int = 80,
    H: int = 60,
    step_um: int = 200,
) -> ExtractedBoard:
    L = len(route_layers)
    all_cu = list(all_copper_layers) if all_copper_layers is not None else list(route_layers)
    ded = set(dedicated_plane_layers) if dedicated_plane_layers is not None else set()
    p_nets = dict(plane_nets) if plane_nets is not None else {}
    step_mm = step_um / 1000.0
    board = sh.box(0.0, 0.0, W * step_mm, H * step_mm)

    # Place 2 crossing nets on F.Cu (layer 0) so multi-layer routing & Physarum have real currents
    p1a = PadInfo("U1.1", "U1", "1", "NET_H", 1, (2.0, 6.0), [0], {0: sh.Point(2.0, 6.0).buffer(0.2)}, None, False, 0.15)
    p1b = PadInfo("U2.1", "U2", "1", "NET_H", 1, (14.0, 6.0), [0], {0: sh.Point(14.0, 6.0).buffer(0.2)}, None, False, 0.15)
    p2a = PadInfo("U3.1", "U3", "1", "NET_V", 2, (8.0, 2.0), [0], {0: sh.Point(8.0, 2.0).buffer(0.2)}, None, False, 0.15)
    p2b = PadInfo("U4.1", "U4", "1", "NET_V", 2, (8.0, 10.0), [0], {0: sh.Point(8.0, 10.0).buffer(0.2)}, None, False, 0.15)

    pads = {"U1.1": p1a, "U2.1": p1b, "U3.1": p2a, "U4.1": p2b}
    pin_nodes = {}
    for k, pd in pads.items():
        ix = int(round(pd.xy_mm[0] / step_mm))
        iy = int(round(pd.xy_mm[1] / step_mm))
        pin_nodes[k] = (iy * W + ix, [])

    static = np.zeros((2, L, H, W), dtype=np.int16)
    static[:, :, 0, :] = -1
    static[:, :, H - 1, :] = -1
    static[:, :, :, 0] = -1
    static[:, :, :, W - 1] = -1

    # KiCad-like synthetic layer IDs: F.Cu=0, In1=4, In2=6, In3=8, In4=10, B.Cu=2
    lid_map = {"F.Cu": 0, "In1.Cu": 4, "In2.Cu": 6, "In3.Cu": 8, "In4.Cu": 10, "B.Cu": 2}
    r_ids = [lid_map.get(ln, 100 + i) for i, ln in enumerate(route_layers)]
    a_ids = [lid_map.get(ln, 100 + i) for i, ln in enumerate(all_cu)]

    return ExtractedBoard(
        pcb_path=Path("/tmp/fake_nlayer.kicad_pcb"),
        copper_count=len(all_cu),
        route_layers=route_layers,
        route_layer_ids=r_ids,
        plane_nets=p_nets,
        pour_nets=set(),
        board_poly=board,
        step_um=step_um,
        x0_mm=0.0,
        y0_mm=0.0,
        W=W,
        H=H,
        width_um=[160],
        clearance_um=150,
        via_od_um=400,
        via_drill_um=200,
        hole_clr_um=200,
        hole_to_hole_um=250,
        edge_clr_um=250,
        net_ids={"NET_H": 1, "NET_V": 2},
        id_to_net={1: "NET_H", 2: "NET_V"},
        pads=pads,
        net_pads={"NET_H": ["U1.1", "U2.1"], "NET_V": ["U3.1", "U4.1"]},
        static=static,
        holes=[],
        keep_tracks={},
        keep_vias=[],
        via_exclude_extra=[],
        pin_nodes=pin_nodes,
        all_copper_layers=all_cu,
        all_copper_layer_ids=a_ids,
        dedicated_plane_layers=ded,
    )


class NLayerPhysarumTests(unittest.TestCase):
    def test_4l_and_6l_hv_layer_sorting(self) -> None:
        """Horizontal nets must prefer inner H layers and vertical nets must prefer inner V layers on 4L/6L."""
        # 4L all-signal stackup: F.Cu (ANY), In1.Cu (H), In2.Cu (V), B.Cu (ANY)
        # Put high resist on outer layers in the middle so inner H/V sorting is cleanly exercised.
        layers_4l = build_stackup_layer_specs(["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"])
        self.assertEqual([ls.role for ls in layers_4l], [LAYER_SIG_ANY, LAYER_SIG_H, LAYER_SIG_V, LAYER_SIG_ANY])
        self.assertAlmostEqual(layers_4l[0].cost_x, 1.0)
        self.assertAlmostEqual(layers_4l[0].cost_y, 1.0)
        self.assertAlmostEqual(layers_4l[0].cost_diag, 1.06)
        self.assertAlmostEqual(layers_4l[1].cost_x, 0.85)
        self.assertAlmostEqual(layers_4l[1].cost_y, 1.85)
        self.assertAlmostEqual(layers_4l[1].cost_diag, 1.45)
        self.assertAlmostEqual(layers_4l[2].cost_x, 1.85)
        self.assertAlmostEqual(layers_4l[2].cost_y, 0.85)
        self.assertAlmostEqual(layers_4l[2].cost_diag, 1.45)

        nx, ny, nl, K = 14, 14, 4, 2
        valid = np.ones((nl, ny, nx), dtype=np.uint8)
        resist = np.ones((nl, ny, nx), dtype=np.float32)
        # Discourage outer-layer routing in the interior so signals drop to inner H/V layers
        resist[0, 2:-2, 2:-2] = 4.0
        resist[3, 2:-2, 2:-2] = 4.0
        sources = np.zeros((K, nl, ny, nx), dtype=np.float32)
        # Commodity 0: long horizontal run across y=7
        sources[0, 0, 7, 1] = +0.5
        sources[0, 0, 7, 12] = -0.5
        # Commodity 1: long vertical run across x=7
        sources[1, 0, 1, 7] = +0.5
        sources[1, 0, 12, 7] = -0.5

        vias_4l = [ViaTypeSpec(VIA_KIND_THROUGH, 0, 3, via_len_mm=1.2, cap=0.8, cost_mul=1.0)]
        tot4, flw4, _pc4, _ = _solve_physarum_nlayer_scipy(
            nx, ny, layers_4l, vias_4l, 1.0, 16, 1.3, 0.45, valid, resist, sources,
        )
        self.assertEqual(tot4.shape, (4, ny, nx))
        # Horizontal commodity 0 must put strictly more flow on In1.Cu (H, layer 1) than In2.Cu (V, layer 2)
        h_on_h = float(flw4[0, 1].sum())
        h_on_v = float(flw4[0, 2].sum())
        self.assertGreater(h_on_h, h_on_v * 1.5, f"Expected H net on H layer: H={h_on_h:.3f} vs V={h_on_v:.3f}")
        # Vertical commodity 1 must put strictly more flow on In2.Cu (V, layer 2) than In1.Cu (H, layer 1)
        v_on_v = float(flw4[1, 2].sum())
        v_on_h = float(flw4[1, 1].sum())
        self.assertGreater(v_on_v, v_on_h * 1.5, f"Expected V net on V layer: V={v_on_v:.3f} vs H={v_on_h:.3f}")

        # 6L stackup with dedicated GND planes on In1.Cu and In4.Cu:
        # F.Cu(ANY), In1.Cu(DED), In2.Cu(H), In3.Cu(V), In4.Cu(DED), B.Cu(ANY)
        layers_6l = build_stackup_layer_specs(
            ["F.Cu", "In1.Cu", "In2.Cu", "In3.Cu", "In4.Cu", "B.Cu"],
            dedicated_planes=["In1.Cu", "In4.Cu"],
        )
        self.assertEqual(
            [ls.role for ls in layers_6l],
            [LAYER_SIG_ANY, LAYER_PLANE_DEDICATED, LAYER_SIG_H, LAYER_SIG_V, LAYER_PLANE_DEDICATED, LAYER_SIG_ANY],
        )
        nl6 = 6
        valid6 = np.ones((nl6, ny, nx), dtype=np.uint8)
        resist6 = np.ones((nl6, ny, nx), dtype=np.float32)
        resist6[0, 2:-2, 2:-2] = 4.0
        resist6[5, 2:-2, 2:-2] = 4.0
        sources6 = np.zeros((K, nl6, ny, nx), dtype=np.float32)
        sources6[0, 0, 7, 1] = +0.5
        sources6[0, 0, 7, 12] = -0.5
        sources6[1, 0, 1, 7] = +0.5
        sources6[1, 0, 12, 7] = -0.5
        vias_6l = [ViaTypeSpec(VIA_KIND_THROUGH, 0, 5, via_len_mm=1.2, cap=0.8, cost_mul=1.0)]
        tot6, flw6, pc6, _ = _solve_physarum_nlayer_scipy(
            nx, ny, layers_6l, vias_6l, 1.0, 16, 1.3, 0.45, valid6, resist6, sources6,
        )
        # Dedicated planes In1.Cu (1) and In4.Cu (4) must have zero signal vein & zero signal flow
        self.assertEqual(float(tot6[1].max()), 0.0)
        self.assertEqual(float(tot6[4].max()), 0.0)
        self.assertEqual(float(flw6[:, 1].max()), 0.0)
        self.assertEqual(float(flw6[:, 4].max()), 0.0)
        # H net sorts onto In2.Cu (2) and V net sorts onto In3.Cu (3)
        self.assertGreater(float(flw6[0, 2].sum()), float(flw6[0, 3].sum()) * 1.5)
        self.assertGreater(float(flw6[1, 3].sum()), float(flw6[1, 2].sum()) * 1.5)
        # Dedicated planes tracked non-zero via-antipad perforation density
        self.assertGreater(float(pc6[1].max()), 0.0)
        self.assertGreater(float(pc6[4].max()), 0.0)

    def test_dedicated_plane_valid_zero_and_plane_cut_perforation_penalty(self) -> None:
        """Dedicated planes must force valid=0 (zero lateral signal) and dense via fences must elevate plane_cut & lengthen nearby vias."""
        layers = build_stackup_layer_specs(
            ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            dedicated_planes=["In1.Cu"],
        )
        nx, ny, nl = 12, 12, 4
        # Intentionally pass valid=1 on In1.Cu to verify solver strictly forces valid=0 on dedicated planes
        valid = np.ones((nl, ny, nx), dtype=np.uint8)
        resist = np.ones((nl, ny, nx), dtype=np.float32)

        # Create a dense fence of 4 parallel nets dropping from F.Cu (0) to B.Cu (3) along x=5, y=4..7
        K = 4
        sources = np.zeros((K, nl, ny, nx), dtype=np.float32)
        for k_i in range(K):
            yy = 4 + k_i
            sources[k_i, 0, yy, 2] = +0.8
            sources[k_i, 3, yy, 9] = -0.8

        vias = [ViaTypeSpec(VIA_KIND_THROUGH, 0, 3, via_len_mm=1.6, cap=0.55, cost_mul=1.0)]
        diag_pen: dict = {}
        tot_p, flw_p, pc_p, _ = _solve_physarum_nlayer_scipy(
            nx, ny, layers, vias, 1.0, 12, 1.25, 0.45, valid, resist, sources,
            plane_cut_alpha=0.8, diagnostics=diag_pen,
        )
        diag_nopen: dict = {}
        _tot_0, _flw_0, _pc_0, _ = _solve_physarum_nlayer_scipy(
            nx, ny, layers, vias, 1.0, 12, 1.25, 0.45, valid, resist, sources,
            plane_cut_alpha=0.0, diagnostics=diag_nopen,
        )

        # Dedicated plane In1.Cu (layer 1) must have strictly zero signal vein and flow
        self.assertEqual(float(tot_p[1].max()), 0.0)
        self.assertEqual(float(flw_p[:, 1].max()), 0.0)
        # Non-dedicated layers must have zero plane_cut
        self.assertEqual(float(pc_p[0].max()), 0.0)
        self.assertEqual(float(pc_p[2].max()), 0.0)
        self.assertEqual(float(pc_p[3].max()), 0.0)
        # Dedicated plane In1.Cu must record elevated plane_cut around the via fence
        self.assertGreater(float(pc_p[1].max()), 0.05)
        # Effective via spoke lengths with plane_cut_alpha > 0 must exceed base spoke length (0.8 mm)
        base_spoke = 0.5 * 1.6
        self.assertGreater(
            float(diag_pen["final_spoke_len_eff"].max()),
            base_spoke * 1.05,
            "Dense via fence must softly lengthen nearby vias via plane_cut",
        )
        np.testing.assert_allclose(diag_nopen["final_spoke_len_eff"], base_spoke, rtol=1e-6)

    def test_star_node_kirchhoff_conservation_with_blind_buried_microvias(self) -> None:
        """Star-node L-layer solver must conserve Kirchhoff current max(|div(Q)-s|)/max(|s|) < 1e-2 with through+blind+buried+microvias."""
        # 6L stackup: F.Cu(0), In1.Cu(1, H), In2.Cu(2, V), In3.Cu(3, H), In4.Cu(4, V), B.Cu(5)
        layers = build_stackup_layer_specs(["F.Cu", "In1.Cu", "In2.Cu", "In3.Cu", "In4.Cu", "B.Cu"])
        vias = [
            ViaTypeSpec(VIA_KIND_THROUGH, 0, 5, via_len_mm=2.6, cap=0.55, cost_mul=1.0),
            ViaTypeSpec(VIA_KIND_BLIND, 0, 2, via_len_mm=1.4, cap=0.65, cost_mul=0.75),
            ViaTypeSpec(VIA_KIND_BURIED, 2, 4, via_len_mm=1.5, cap=0.60, cost_mul=0.80),
            ViaTypeSpec(VIA_KIND_MICROVIA, 0, 1, via_len_mm=0.9, cap=0.70, cost_mul=0.55),
            ViaTypeSpec(VIA_KIND_MICROVIA, 1, 2, via_len_mm=0.9, cap=0.70, cost_mul=0.55),
            ViaTypeSpec(VIA_KIND_MICROVIA, 4, 5, via_len_mm=0.9, cap=0.70, cost_mul=0.55),
        ]
        nx, ny, nl, K = 10, 10, 6, 4
        valid = np.ones((nl, ny, nx), dtype=np.uint8)
        resist = np.ones((nl, ny, nx), dtype=np.float32)
        sources = np.zeros((K, nl, ny, nx), dtype=np.float32)
        # Net 0: F.Cu -> In2.Cu (exercises blind + microvia)
        sources[0, 0, 2, 2] = +0.6
        sources[0, 2, 7, 8] = -0.6
        # Net 1: In2.Cu -> In4.Cu (exercises buried via)
        sources[1, 2, 1, 8] = +0.4
        sources[1, 4, 8, 1] = -0.4
        # Net 2: F.Cu -> B.Cu multi-sink (exercises through + microvias)
        sources[2, 0, 5, 1] = +0.9
        sources[2, 3, 5, 5] = -0.4
        sources[2, 5, 5, 8] = -0.5
        # Net 3: In1.Cu -> B.Cu
        sources[3, 1, 8, 3] = +0.5
        sources[3, 5, 2, 7] = -0.5

        diag: dict = {}
        tot, flw, _pc, n_cells = _solve_physarum_nlayer_scipy(
            nx, ny, layers, vias, 1.0, 14, 1.24, 0.45, valid, resist, sources,
            diagnostics=diag,
        )
        self.assertEqual(n_cells, nl * ny * nx)
        self.assertEqual(diag["n_hubs"], len(vias) * nx * ny)
        self.assertTrue(np.isfinite(tot).all() and np.isfinite(flw).all())
        self.assertLess(
            diag["max_kcl_rel_err"],
            1e-2,
            f"Kirchhoff current conservation violated: rel_err={diag['max_kcl_rel_err']}",
        )
        # Virtual hub nodes have zero pin_eps and zero external source -> exact machine-precision KCL!
        self.assertLess(
            diag["max_hub_kcl_rel_err"],
            1e-10,
            f"Star hub KCL error too large: {diag['max_hub_kcl_rel_err']}",
        )

    def test_stacked_microvia_q_adj_penalty_reduces_stacked_conductance(self) -> None:
        """Stacked microvias (0-1 + 1-2 sharing layer 1) must incur Q_adj occlusion penalty vs non-adjacent spans."""
        layers = build_stackup_layer_specs(["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"])
        nx, ny, nl, K = 8, 8, 4, 2
        valid = np.ones((nl, ny, nx), dtype=np.uint8)
        resist = np.ones((nl, ny, nx), dtype=np.float32)
        sources = np.zeros((K, nl, ny, nx), dtype=np.float32)
        # Commodity 0: drops F.Cu(0) -> In1.Cu(1) right at (4,4)
        sources[0, 0, 4, 4] = +1.0
        sources[0, 1, 4, 4] = -1.0
        # Commodity 1: drops In1.Cu(1) -> In2.Cu(2) right at (4,4)
        sources[1, 1, 4, 4] = +1.0
        sources[1, 2, 4, 4] = -1.0

        # Case A: both are MICROVIA -> triggers Q_adj stacked-microvia penalty
        vias_uvia = [
            ViaTypeSpec(VIA_KIND_MICROVIA, 0, 1, via_len_mm=1.0, cap=0.55, cost_mul=1.0),
            ViaTypeSpec(VIA_KIND_MICROVIA, 1, 2, via_len_mm=1.0, cap=0.55, cost_mul=1.0),
        ]
        # Case B: identical geometry/cap/len but marked BLIND/BURIED (no stacked microvia Q_adj extra penalty)
        vias_non_uvia = [
            ViaTypeSpec(VIA_KIND_BLIND, 0, 1, via_len_mm=1.0, cap=0.55, cost_mul=1.0),
            ViaTypeSpec(VIA_KIND_BURIED, 1, 2, via_len_mm=1.0, cap=0.55, cost_mul=1.0),
        ]
        d_u: dict = {}
        d_b: dict = {}
        _solve_physarum_nlayer_scipy(nx, ny, layers, vias_uvia, 1.0, 10, 1.25, 0.45, valid, resist, sources, diagnostics=d_u)
        _solve_physarum_nlayer_scipy(nx, ny, layers, vias_non_uvia, 1.0, 10, 1.25, 0.45, valid, resist, sources, diagnostics=d_b)

        xy_c = 4 * nx + 4
        idx_u = np.nonzero((d_u["hub_vt"] == 0) & (d_u["hub_xy"] == xy_c))[0][0]
        idx_b = np.nonzero((d_b["hub_vt"] == 0) & (d_b["hub_xy"] == xy_c))[0][0]
        self.assertLess(
            float(d_u["final_D_via"][idx_u]),
            float(d_b["final_D_via"][idx_b]),
            "Stacked microvia Q_adj penalty must reduce stacked barrel conductance",
        )

    def test_ph02_phr2_codec_roundtrip_dense_and_fp16_bbox(self) -> None:
        """PH02 request is 4-byte aligned and PHR2 round-trips both dense float32 and fp16 bbox-cropped flows."""
        # Use odd M (nl=3, ny=5, nx=7 -> M=105, M % 4 == 1) to verify 4-byte alignment padding!
        nx, ny, nl, K = 7, 5, 3, 4
        layers = [
            LayerSpec.outer("F.Cu", 0, base_cost=1.0),
            LayerSpec.inner_h("In1.Cu", 1, base_cost=1.05),
            LayerSpec.outer("B.Cu", 2, base_cost=1.15),
        ]
        vias = [
            ViaTypeSpec(VIA_KIND_THROUGH, 0, 2, via_len_mm=2.5, cap=0.55, cost_mul=1.0),
            ViaTypeSpec(VIA_KIND_MICROVIA, 0, 1, via_len_mm=0.9, cap=0.70, cost_mul=0.55),
        ]
        valid = np.ones((nl, ny, nx), dtype=np.uint8)
        resist = np.ones((nl, ny, nx), dtype=np.float32)
        sources = np.zeros((K, nl, ny, nx), dtype=np.float32)
        sources[0, 0, 1, 1] = 0.5
        sources[0, 2, 3, 5] = -0.5

        req = encode_physarum_v2_request(
            nx, ny, layers, vias, 0.85, 10, 1.24, 0.45, valid, resist, sources, fp16_bbox=True,
        )
        self.assertEqual(req[:4], b"PH02")
        self.assertEqual(len(req) % 4, 0, "PH02 request must be 4-byte aligned")
        m = nl * ny * nx
        valid_padded = (m + 3) & ~3
        expected_req_len = 48 + nl * 24 + len(vias) * 28 + valid_padded + m * 4 + K * m * 4
        self.assertEqual(len(req), expected_req_len)

        # Build sparse-ish realistic normalized flows (net 0 active in corner, net 1 empty, net 2 inner, net 3 full)
        rng = np.random.default_rng(7)
        tot = rng.uniform(0.0, 1.0, size=(nl, ny, nx)).astype(np.float32)
        flw = np.zeros((K, nl, ny, nx), dtype=np.float32)
        flw[0, 0:2, 1:4, 1:5] = rng.uniform(0.05, 1.0, size=(2, 3, 4)).astype(np.float32)
        # flw[1] intentionally all zeros (empty bbox case)
        flw[2, 1:2, 2:3, 3:6] = rng.uniform(0.1, 0.9, size=(1, 1, 3)).astype(np.float32)
        flw[3] = rng.uniform(0.01, 1.0, size=(nl, ny, nx)).astype(np.float32)

        # 1. Dense PHR2 round-trip (exact bit-for-bit equality)
        raw_dense = encode_physarum_v2_response(tot, flw, gpu_ms=3.75, fp16_bbox=False)
        self.assertEqual(raw_dense[:4], b"PHR2")
        tot_d, flw_d, ms_d = decode_physarum_v2_response(raw_dense, nx, ny, nl, K)
        self.assertAlmostEqual(ms_d, 3.75, places=4)
        np.testing.assert_array_equal(tot_d, tot)
        np.testing.assert_array_equal(flw_d, flw)

        # 2. fp16 bbox-cropped PHR2 round-trip (smaller wire size + fp16 accuracy)
        raw_fp16 = encode_physarum_v2_response(tot, flw, gpu_ms=2.5, fp16_bbox=True)
        self.assertEqual(raw_fp16[:4], b"PHR2")
        self.assertEqual(len(raw_fp16) % 4, 0, "PHR2 fp16 frame must be 4-byte aligned")
        self.assertLess(len(raw_fp16), len(raw_dense), "fp16 bbox frame should compress sparse flows")
        tot_h, flw_h, ms_h = decode_physarum_v2_response(raw_fp16, nx, ny, nl, K)
        self.assertAlmostEqual(ms_h, 2.5, places=4)
        np.testing.assert_array_equal(tot_h, tot)
        np.testing.assert_allclose(flw_h, flw, atol=2e-3, rtol=2e-3)
        self.assertEqual(float(flw_h[1].max()), 0.0)

        # 3. Validation checks on malformed PH02/PHR2 frames
        with self.assertRaises(ValueError):
            decode_physarum_v2_response(raw_fp16[:-4], nx, ny, nl, K)
        with self.assertRaises(ValueError):
            decode_physarum_v2_response(raw_fp16 + b"\x00\x00\x00\x00", nx, ny, nl, K)
        err_frame = struct.pack("<4sIfI", b"PHR2", 1, 0.0, 0) + b"boom"
        with self.assertRaises(RuntimeError):
            decode_physarum_v2_response(err_frame, nx, ny, nl, K)

    def test_build_net_cost_bias_exact_layer_map_and_hv_directional(self) -> None:
        """build_net_cost_bias must map exact stack layers (no 2L collapse) and emit H/V directional multipliers."""
        eb = _make_synthetic_nlayer_board(
            route_layers=["F.Cu", "In2.Cu", "In3.Cu", "B.Cu"],
            all_copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "In3.Cu", "In4.Cu", "B.Cu"],
            dedicated_plane_layers={"In1.Cu", "In4.Cu"},
            plane_nets={"GND": ["In1.Cu", "In4.Cu"]},
            W=40,
            H=30,
            step_um=400,
        )
        layers = build_stackup_layer_specs(eb.all_copper_layers, dedicated_planes=sorted(eb.dedicated_plane_layers))
        nx, ny, nl = 16, 12, 6
        tot = np.zeros((nl, ny, nx), dtype=np.float32)
        own = np.zeros((nl, ny, nx), dtype=np.float32)
        # Put distinct signatures on In2.Cu (stack 2), In3.Cu (stack 3), and B.Cu (stack 5)
        own[2, :, :] = 0.9
        tot[2, :, :] = 0.9
        tot[3, :, :] = 0.8  # foreign congestion on In3.Cu only
        own[5, :, :] = 0.5
        tot[5, :, :] = 0.5

        guide = PhysarumGuide(
            x0_mm=0.0, y0_mm=0.0, pitch_mm=1.0, nx=nx, ny=ny, n_layers=nl,
            total_vein=tot, net_flow={"NET_H": own},
            runtime_ms=1.0, n_nodes=nx * ny * 4, backend="scipy",
            layer_names=tuple(ls.name for ls in layers),
            layer_specs=tuple(layers),
        )
        self.assertTrue(guide.has_hv_bias)
        iso = guide.build_net_cost_bias(eb, "NET_H").reshape((4, eb.H, eb.W))
        # route_layers[1] = In2.Cu (own flow 0.9 -> cheap < 1.0)
        # route_layers[2] = In3.Cu (foreign flow 0.8 -> expensive > 1.0)
        # route_layers[3] = B.Cu (own flow 0.5 -> intermediate < 1.0)
        # If 2-layer collapse were still active, In2/In3/B.Cu would all be identical!
        self.assertLess(float(iso[1].mean()), 0.80)
        self.assertGreater(float(iso[2].mean()), 1.30)
        self.assertLess(float(iso[3].mean()), 0.90)
        self.assertNotAlmostEqual(float(iso[1].mean()), float(iso[3].mean()), places=2)

        mod_x, mod_y = guide.build_net_cost_bias(eb, "NET_H", directional=True)
        mx = mod_x.reshape((4, eb.H, eb.W))
        my = mod_y.reshape((4, eb.H, eb.W))
        # Outer layers F.Cu (0) and B.Cu (3) are isotropic -> mod_x == mod_y
        np.testing.assert_allclose(mx[0], my[0], rtol=1e-6)
        np.testing.assert_allclose(mx[3], my[3], rtol=1e-6)
        # In2.Cu (route idx 1) is LAYER_SIG_H -> horizontal strictly cheaper than vertical
        self.assertLess(float(mx[1].mean()), float(my[1].mean()))
        # In3.Cu (route idx 2) is LAYER_SIG_V -> vertical strictly cheaper than horizontal
        self.assertLess(float(my[2].mean()), float(mx[2].mean()))

    def test_kernel_multi_via_span_blocking_and_non_interference(self) -> None:
        """Non-overlapping blind/buried vias at the same (x,y) must not interfere; overlapping spans & traversed tracks must block."""
        W, H, L = 40, 40, 4
        widths = [160]
        static = np.zeros((2, L, H, W), dtype=np.int16)
        static[:, :, 0, :] = -1
        static[:, :, H - 1, :] = -1
        static[:, :, :, 0] = -1
        static[:, :, :, W - 1] = -1

        # Via types:
        #   vt=0: THROUGH [0..3] (cost_mul=1.0)
        #   vt=1: BLIND   [0..1] (cost_mul=0.60)
        #   vt=2: BLIND   [2..3] (cost_mul=0.60)
        #   vt=3: BURIED  [1..2] (cost_mul=0.70)
        via_types = [
            ViaTypeSpec(VIA_KIND_THROUGH, 0, 3, cost_mul=1.0, od_um=400, drill_um=200),
            ViaTypeSpec(VIA_KIND_BLIND, 0, 1, cost_mul=0.60, od_um=300, drill_um=150),
            ViaTypeSpec(VIA_KIND_BLIND, 2, 3, cost_mul=0.60, od_um=300, drill_um=150),
            ViaTypeSpec(VIA_KIND_BURIED, 1, 2, cost_mul=0.70, od_um=300, drill_um=150),
        ]

        N = W * H
        u_mid = 20 * W + 20
        with KernelHandle(
            W, H, L, 100, 150, widths, via_od_um=400, via_clearance_um=150, static=static, via_types=via_types,
        ) as kh:
            self.assertEqual(kh.n_via_types, 4)

            # 1. Paint BLIND [0..1] (class K + 1) at (20, 20)
            kh.paint(np.array([u_mid], dtype=np.int32), np.array([kh.K + 1], dtype=np.int32), +1)

            # Check availability at (20, 20):
            # - THROUGH [0..3] (K+0) overlaps [0..1] -> BLOCKED
            # - BLIND   [0..1] (K+1) overlaps [0..1] -> BLOCKED
            # - BLIND   [2..3] (K+2) does NOT overlap [0..1] -> FREE!
            # - BURIED  [1..2] (K+3) overlaps on layer 1 -> BLOCKED
            self.assertEqual(kh.available(2, kh.K + 0)[u_mid], 0)
            self.assertEqual(kh.available(2, kh.K + 1)[u_mid], 0)
            self.assertEqual(kh.available(2, kh.K + 2)[u_mid], 1)
            self.assertEqual(kh.available(2, kh.K + 3)[u_mid], 0)

            # Track occupancy at (20, 20): layers 0 & 1 blocked, layers 2 & 3 FREE!
            trk_avail = kh.available(2, 0).reshape((L, H, W))
            self.assertEqual(trk_avail[0, 20, 20], 0)
            self.assertEqual(trk_avail[1, 20, 20], 0)
            self.assertEqual(trk_avail[2, 20, 20], 1)
            self.assertEqual(trk_avail[3, 20, 20], 1)

            # 2. Check conflicts: BLIND [2..3] at exact same (20, 20) has 0 conflicts!
            self.assertEqual(
                kh.conflicts(np.array([u_mid], dtype=np.int32), np.array([kh.K + 2], dtype=np.int32)),
                0,
            )
            # THROUGH [0..3] and BURIED [1..2] at (20, 20) have 1 conflict each!
            self.assertEqual(
                kh.conflicts(np.array([u_mid], dtype=np.int32), np.array([kh.K + 0], dtype=np.int32)),
                1,
            )
            self.assertEqual(
                kh.conflicts(np.array([u_mid], dtype=np.int32), np.array([kh.K + 3], dtype=np.int32)),
                1,
            )

            # 3. Route Net 2 strictly conflict-free from layer 2 to layer 3 passing through (20, 20):
            # Must succeed using BLIND [2..3] (vt=2) directly over Net 1's BLIND [0..1] via!
            start_n2 = np.array([2 * N + 20 * W + 15], dtype=np.int32)
            goal_n2 = 3 * N + 20 * W + 25
            # Force Net 2 through a narrow corridor at y=20 so it must cross x=20
            p2, w2, vt2 = kh.route_branch(
                net_id=2,
                starts=start_n2,
                target=goal_n2,
                base_w=0,
                wide_w=0,
                layer_mask=0b1100,  # layers 2 & 3 only
                present=1e5,
                layer_costs=[0.0, 0.0, 0.0, 0.0],
                hf=1.05,
                via_cost=20.0,
                own_vias=np.empty(0, dtype=np.int32),
                return_via_types=True,
            )
            self.assertGreater(len(p2), 0, "Net 2 should route on layers 2-3 above Net 1's blind 0-1 via")
            used_vts = [int(v) for v in vt2 if int(v) >= 0]
            self.assertIn(2, used_vts, f"Expected blind [2..3] via type (vt=2), got {used_vts}")
            self.assertNotIn(0, used_vts, "Should not use blocked through-via when cheaper blind [2..3] is open")

            # 4. Unpainting BLIND [0..1] must cleanly restore occupancy to 0
            kh.paint(np.array([u_mid], dtype=np.int32), np.array([kh.K + 1], dtype=np.int32), -1)
            self.assertEqual(kh.available(2, kh.K + 0)[u_mid], 1)
            self.assertEqual(kh.available(2, kh.K + 1)[u_mid], 1)
            self.assertEqual(kh.available(2, 0)[u_mid], 1)

            # 5. Track painted on layer 3 must block THROUGH [0..3] & BLIND [2..3], NOT BLIND [0..1]!
            kh.paint(np.array([3 * N + u_mid], dtype=np.int32), np.array([0], dtype=np.int32), +1)
            self.assertEqual(kh.available(2, kh.K + 0)[u_mid], 0)
            self.assertEqual(kh.available(2, kh.K + 2)[u_mid], 0)
            self.assertEqual(kh.available(2, kh.K + 1)[u_mid], 1)
            self.assertEqual(kh.available(2, kh.K + 3)[u_mid], 1)

    def test_span_via_dedup_keyed_by_net_xy_span_and_route_inmem_4l(self) -> None:
        """Span-aware via emission deduplicates by (net, x, y, l_lo, l_hi), and 4L route_inmem runs end-to-end."""
        eb = _make_synthetic_nlayer_board(
            route_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            W=80,
            H=60,
            step_um=200,
        )
        # Same (net, x, y) with TWO distinct spans (0, 1) and (2, 3) must emit TWO vias;
        # duplicate (net, x, y, 0, 1) must deduplicate to ONE!
        via_spans = [
            ("NET_H", 5.0, 5.0, 0, 1, VIA_KIND_MICROVIA),
            ("NET_H", 5.0, 5.0, 0, 1, VIA_KIND_MICROVIA),  # duplicate
            ("NET_H", 5.0, 5.0, 2, 3, VIA_KIND_BLIND),     # distinct span at same (x, y)
            ("NET_V", 5.0, 5.0, 0, 1, VIA_KIND_MICROVIA),  # distinct net at same (x, y, span)
        ]
        recs = resolve_via_emit_records(eb, [("NET_H", 5.0, 5.0)], via_spans=via_spans)
        self.assertEqual(len(recs), 3)
        kinds = sorted(r[5] for r in recs)
        self.assertEqual(kinds, [VIA_KIND_BLIND, VIA_KIND_MICROVIA, VIA_KIND_MICROVIA])

        # End-to-end 4L route_inmem with true L-layer Physarum + blind/buried vias enabled
        cfg = RouteConfig(
            step_um=200,
            max_iters=25,
            use_physarum=True,
            physarum_pitch_mm=1.0,
            physarum_iters=8,
            physarum_remote="local",
            auto_config=False,
            allow_blind_buried_vias=True,
            allow_microvias=True,
            enforce_octilinear=False,
            straighten_octilinear=False,
        )
        res = route_inmem(eb, cfg)
        self.assertTrue(res.converged, f"Expected clean 4L convergence, failures={res.unrouted_net_failures}")
        self.assertEqual(res.remaining_conflicts, 0)
        self.assertEqual(res.physarum_backend, "scipy")
        self.assertGreater(len(res.tracks), 0)
        self.assertEqual(len(res.via_spans), len(res.vias))


if __name__ == "__main__":
    unittest.main()
