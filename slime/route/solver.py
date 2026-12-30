"""High-level negotiated PCB router, continuous widener, GND stitcher, KiCad emitter & DRC verifier."""
from __future__ import annotations

from collections import Counter, defaultdict
import ctypes as ct
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import shapely as sh

from slime._kicad import get_pcbnew, run_kicad_drc

from slime.route.extract import ExtractedBoard, NM, extract_board, restore_donor_copper_zones
from slime.route.physarum import PhysarumGuide, solve_physarum_2layer
from slime.route.straighten import (
    audit_octilinear_angles,
    enforce_octilinear_tracks,
    straighten_octilinear_chains,
)

HERE = Path(__file__).resolve().parent
LIB_PATH = HERE / "libslime_route.so"


def _find_c_compiler() -> List[str]:
    env_cc = os.environ.get("SLIME_CC")
    if env_cc:
        return env_cc.split()
    zig_env = os.environ.get("ZIG_BIN")
    if zig_env and Path(zig_env).is_file():
        return [zig_env, "cc"]
    zig_path = shutil.which("zig")
    if zig_path:
        return [zig_path, "cc"]
    for cand in sorted((Path.home() / "opt").glob("zig-*/zig"), reverse=True):
        if cand.is_file():
            return [str(cand), "cc"]
    for compiler in ("cc", "gcc", "clang"):
        found = shutil.which(compiler)
        if found:
            return [found]
    return ["cc"]


def ensure_kernel_built() -> Path:
    src = HERE / "kernel.c"
    if not LIB_PATH.is_file() or LIB_PATH.stat().st_mtime < src.stat().st_mtime:
        cc = _find_c_compiler()
        subprocess.run([*cc, "-O3", "-shared", "-fPIC", "-o", str(LIB_PATH), str(src), "-lm"], check=True)
    return LIB_PATH


class KernelHandle:
    """Thin, safe ctypes wrapper around the dynamic C routing kernel `libslime_route.so`."""

    def __init__(
        self,
        W: int,
        H: int,
        L: int,
        step_um: int,
        clearance_um: int,
        width_um: Sequence[int],
        via_od_um: int,
        via_clearance_um: int,
        static: np.ndarray,
        via_drill_um: int = 200,
        hole_to_hole_um: int = 250,
    ):
        lib = ct.CDLL(str(ensure_kernel_built()))
        self._lib = lib
        vp = ct.c_void_p
        ci = ct.c_int
        cf = ct.c_float
        lib.rt_create.argtypes = [ci, ci, ci, ci, ci, ci, vp, ci, ci, ci, ci, vp]
        lib.rt_create.restype = vp
        lib.rt_free.argtypes = [vp]
        lib.rt_clear_history.argtypes = [vp]
        lib.rt_decay.argtypes = [vp, cf]
        lib.rt_paint.argtypes = [vp, vp, vp, ci, ci]
        lib.rt_conflicts.argtypes = [vp, vp, vp, ci, cf]
        lib.rt_conflicts.restype = ci
        lib.rt_available.argtypes = [vp, ci, ci, vp]
        lib.rt_route_branch.argtypes = [vp, ci, vp, ci, ci, ci, ci, ci, cf, vp, cf, cf, cf, vp, ci, vp, vp, vp, ci]
        lib.rt_route_branch.restype = ci
        lib.rt_route_plane_drop.argtypes = [vp, ci, ci, ci, cf, vp, cf, cf, vp, ci, vp, vp, vp, ci, vp]
        lib.rt_route_plane_drop.restype = ci

        self.W, self.H, self.L, self.K = W, H, L, len(width_um)
        self.N = W * H
        self.M = L * self.N
        self._static = np.ascontiguousarray(static, dtype=np.int16)
        assert self._static.size == (self.K + 1) * self.M
        w_arr = np.ascontiguousarray(width_um, dtype=np.int32)
        self._ptr = lib.rt_create(
            W, H, L, self.K, step_um, clearance_um, w_arr.ctypes.data,
            via_od_um, via_clearance_um, via_drill_um, hole_to_hole_um,
            self._static.ctypes.data,
        )
        assert self._ptr, "rt_create failed"
        self._out_n = np.empty(self.M, dtype=np.int32)
        self._out_w = np.empty(self.M, dtype=np.int32)

    def close(self):
        if getattr(self, "_ptr", None):
            self._lib.rt_free(self._ptr)
            self._ptr = None

    def __del__(self):
        self.close()

    def clear_history(self):
        self._lib.rt_clear_history(self._ptr)

    def decay(self, factor: float):
        self._lib.rt_decay(self._ptr, ct.c_float(factor))

    def paint(self, nodes: np.ndarray, widths: np.ndarray, sign: int):
        if len(nodes) == 0:
            return
        n_a = np.ascontiguousarray(nodes, dtype=np.int32)
        w_a = np.ascontiguousarray(widths, dtype=np.int32)
        self._lib.rt_paint(self._ptr, n_a.ctypes.data, w_a.ctypes.data, len(n_a), int(sign))

    def conflicts(self, nodes: np.ndarray, widths: np.ndarray, add_hist: float = 0.0) -> int:
        if len(nodes) == 0:
            return 0
        n_a = np.ascontiguousarray(nodes, dtype=np.int32)
        w_a = np.ascontiguousarray(widths, dtype=np.int32)
        return int(self._lib.rt_conflicts(self._ptr, n_a.ctypes.data, w_a.ctypes.data, len(n_a), ct.c_float(add_hist)))

    def available(self, net_id: int, w_class: int) -> np.ndarray:
        sz = self.N if w_class == self.K else self.M
        out = np.empty(sz, dtype=np.uint8)
        self._lib.rt_available(self._ptr, int(net_id), int(w_class), out.ctypes.data)
        return out

    def route_branch(
        self,
        net_id: int,
        starts: np.ndarray,
        target: int,
        base_w: int,
        wide_w: int,
        layer_mask: int,
        present: float,
        layer_costs: Sequence[float],
        hf: float,
        via_cost: float,
        own_vias: np.ndarray,
        turn_cost: float = 2.2,
        phys_cost: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        st_a = np.ascontiguousarray(starts, dtype=np.int32)
        lc_a = np.ascontiguousarray(layer_costs, dtype=np.float32)
        ov_a = np.ascontiguousarray(own_vias, dtype=np.int32)
        pc_ptr = 0
        pc_a = None
        if phys_cost is not None:
            pc_a = np.ascontiguousarray(phys_cost, dtype=np.float32)
            pc_ptr = pc_a.ctypes.data
        r = int(self._lib.rt_route_branch(
            self._ptr, int(net_id), st_a.ctypes.data, len(st_a), int(target),
            int(base_w), int(wide_w), int(layer_mask), ct.c_float(present),
            lc_a.ctypes.data, ct.c_float(turn_cost), ct.c_float(hf), ct.c_float(via_cost),
            ov_a.ctypes.data, len(ov_a), pc_ptr,
            self._out_n.ctypes.data, self._out_w.ctypes.data, self.M,
        ))
        if r <= 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        return self._out_n[:r].copy(), self._out_w[:r].copy()

    def route_plane_drop(
        self,
        net_id: int,
        start: int,
        base_w: int,
        present: float,
        layer_costs: Sequence[float],
        via_cost: float,
        own_vias: np.ndarray,
        target_mask: Optional[np.ndarray] = None,
        turn_cost: float = 2.0,
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        lc_a = np.ascontiguousarray(layer_costs, dtype=np.float32)
        ov_a = np.ascontiguousarray(own_vias, dtype=np.int32)
        tm_ptr = 0
        tm_a = None
        if target_mask is not None:
            tm_a = np.ascontiguousarray(target_mask, dtype=np.uint8)
            tm_ptr = tm_a.ctypes.data
        out_via = ct.c_int(-1)
        r = int(self._lib.rt_route_plane_drop(
            self._ptr, int(net_id), int(start), int(base_w), ct.c_float(present),
            lc_a.ctypes.data, ct.c_float(turn_cost), ct.c_float(via_cost),
            ov_a.ctypes.data, len(ov_a), tm_ptr,
            self._out_n.ctypes.data, self._out_w.ctypes.data, self.M, ct.byref(out_via),
        ))
        if r <= 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), -1
        return self._out_n[:r].copy(), self._out_w[:r].copy(), int(out_via.value)


@dataclass
class RouteConfig:
    step_um: int = 80
    max_iters: int = 75
    hard_iter: int = 18
    seed: int = 31
    via_cost: float = 28.0
    fast_mode: bool = False
    # Optional net -> target_width_mm (e.g. {'BAT': 0.45, 'V33': 0.45, 'TIP': 0.28})
    target_widths_mm: Dict[str, float] = field(default_factory=dict)
    # Optional net -> minimum enforced width_mm (eliminates floor-width spans on critical power nets!)
    min_widths_mm: Dict[str, float] = field(default_factory=dict)
    # Optional net -> required single routing layer name (e.g. {'LX1': 'B.Cu', 'LX2': 'B.Cu', 'CORE_LX': 'F.Cu'} -> zero vias!)
    layer_locked_nets: Dict[str, str] = field(default_factory=dict)
    # Optional net -> rigid parent ref to copy exact donor copper segments translated by (fp_new - fp_donor)!
    preseed_donor_nets: Dict[str, str] = field(default_factory=dict)
    # Optional critical front-side direct return branches: [(name, padA_key, padB_key, width_mm)]
    direct_returns: List[Tuple[str, str, str, float]] = field(default_factory=list)
    # Optional explicit layer costs matching route_layers order
    layer_costs: Optional[List[float]] = None
    via_od_override_um: Optional[int] = None
    via_drill_override_um: Optional[int] = None
    # Slime-mold (Physarum) global guidance & exact octilinear post-route straightening
    use_physarum: bool = True
    physarum_pitch_mm: float = 0.85
    physarum_iters: int = 14
    physarum_gamma: float = 1.24
    physarum_remote: Optional[str] = None
    turn_cost: float = 0.55
    enforce_octilinear: bool = True
    straighten_octilinear: bool = True


def simplify_collinear_tracks(
    tracks: List[Tuple[str, int, float, Tuple[float, float], Tuple[float, float]]],
    vias: List[Tuple[str, float, float]],
) -> List[Tuple[str, int, float, Tuple[float, float], Tuple[float, float]]]:
    """Merge consecutive collinear same-net/layer/width segments without crossing a via or junction."""
    stop = {(net, round(x, 6), round(y, 6)) for net, x, y in vias}
    deg: Counter = Counter()
    for net, lay, _, u, v in tracks:
        deg[(net, lay, round(u[0], 6), round(u[1], 6))] += 1
        deg[(net, lay, round(v[0], 6), round(v[1], 6))] += 1

    out: List[Tuple[str, int, float, Tuple[float, float], Tuple[float, float]]] = []
    for net, lay, w, u, v in tracks:
        if math.hypot(u[0] - v[0], u[1] - v[1]) < 1e-6:
            continue
        if out:
            bn, bl, bw, x, y = out[-1]
            uk = (round(u[0], 6), round(u[1], 6))
            yk = (round(y[0], 6), round(y[1], 6))
            if (net, lay, w) == (bn, bl, bw) and uk == yk and (net, *uk) not in stop and deg[(net, lay, *uk)] == 2:
                if abs(math.dist(x, u) + math.dist(u, v) - math.dist(x, v)) < 1e-6:
                    out[-1] = (bn, bl, bw, x, v)
                    continue
        out.append((net, lay, w, u, v))
    return out


def widen_tracks_continuous(
    eb: ExtractedBoard,
    tracks: List[Tuple[str, int, float, Tuple[float, float], Tuple[float, float]]],
    vias: List[Tuple[str, float, float]],
    target_widths_mm: Dict[str, float],
) -> Tuple[List[Tuple[str, int, float, Tuple[float, float], Tuple[float, float]]], int]:
    """Continuously widen tracks on target nets up to exact Shapely clearance against pads, drills, keepouts, edge, and neighbors."""
    if not target_widths_mm:
        return tracks, 0
    tr = [list(t) for t in tracks]
    clr = eb.clearance_um / 1000.0
    hclr = eb.hole_clr_um / 1000.0
    eclr = eb.edge_clr_um / 1000.0
    vrad = (eb.via_od_um / 1000.0) / 2.0
    changes = 0

    for li in range(len(eb.route_layers)):
        items = []
        for idx, (net, lay, w, u, v) in enumerate(tr):
            if lay == li:
                items.append((net, sh.LineString([u, v]), w / 2.0, clr, idx))
        for net, vx, vy in vias:
            items.append((net, sh.Point(vx, vy), vrad, clr, None))
        for pinfo in eb.pads.values():
            if li in pinfo.cu_polys:
                items.append((pinfo.net, pinfo.cu_polys[li], 0.0, max(clr, pinfo.clearance_mm), None))
        for kg in eb.keep_tracks[li]:
            items.append(("", kg, 0.0, 0.008, None))
        for hg in eb.holes:
            items.append(("", hg, 0.0, hclr + 0.006, None))
        if eb.route_layers[li].startswith("In") and eb.slot_holes and eb.slot_clr_mm > hclr:
            for sg in eb.slot_holes:
                items.append(("", sg, 0.0, eb.slot_clr_mm + 0.008, None))
        items.append(("", eb.board_poly.boundary, 0.0, eclr + 0.015, None))

        geoms = [it[1] for it in items]
        radii = [it[2] for it in items]
        tree = sh.STRtree(geoms)

        for j, (net, geom, rad, _, tr_idx) in enumerate(items):
            target = _lookup_target_width(net, target_widths_mm) if tr_idx is not None else None
            if target is None:
                continue
            if rad * 2.0 >= target - 1e-4:
                continue
            limit = target
            for q in tree.query(geom, predicate="dwithin", distance=target + 0.4):
                bnet, hgeom, _, bclr, _ = items[q]
                if net and bnet == net:
                    continue
                d = geom.distance(hgeom)
                limit = min(limit, 2.0 * (d - bclr - radii[q] - 0.009))
            steps = [w for w in (1.50, 1.20, 1.00, 0.85, 0.70, 0.55, 0.45, 0.38, 0.32, 0.28, 0.24, 0.20) if w <= target + 1e-4]
            if target not in steps:
                steps.insert(0, target)
            for cand_w in sorted(steps, reverse=True):
                if cand_w <= limit and cand_w > radii[j] * 2.0 + 0.005:
                    radii[j] = cand_w / 2.0
                    tr[tr_idx][2] = cand_w
                    changes += 1
                    break

    return [tuple(t) for t in tr], changes


def _node_to_layer_xy(eb: ExtractedBoard, node: int) -> Tuple[int, float, float]:
    N = eb.W * eb.H
    lay = node // N
    u = node % N
    x = eb.x0_mm + (u % eb.W) * (eb.step_um / 1000.0)
    y = eb.y0_mm + (u // eb.W) * (eb.step_um / 1000.0)
    return lay, round(x, 6), round(y, 6)


def _lookup_target_width(net_name: str, target_widths_mm: Dict[str, float]) -> Optional[float]:
    if not net_name or not target_widths_mm:
        return None
    if net_name in target_widths_mm:
        return target_widths_mm[net_name]
    leaf = net_name.rsplit("/", 1)[-1]
    return target_widths_mm.get(leaf)


def _select_width_classes(
    eb: ExtractedBoard,
    net_name: str,
    target_widths_mm: Dict[str, float],
    min_widths_mm: Optional[Dict[str, float]] = None,
) -> Tuple[int, int]:
    """Return (base_w_idx, wide_w_idx), honoring optional min_widths_mm floor for critical power nets."""
    ws = eb.width_um
    tgt = _lookup_target_width(net_name, target_widths_mm)
    mn = _lookup_target_width(net_name, min_widths_mm or {})
    wide_idx = max((i for i, w in enumerate(ws) if w <= round(tgt * 1000) + 15), default=0) if tgt is not None else 0
    base_idx = 0
    if mn is not None:
        mn_um = round(mn * 1000)
        base_idx = min(wide_idx, max((i for i, w in enumerate(ws) if w <= mn_um + 15), default=0))
    return base_idx, wide_idx


def _order_terminals_mst(eb: ExtractedBoard, pad_keys: List[str]) -> List[str]:
    """Order terminals of a multi-pin net via Prim MST from first IC/connector pad."""
    if len(pad_keys) <= 2:
        return list(pad_keys)
    from scipy.sparse.csgraph import minimum_spanning_tree

    start_idx = min(range(len(pad_keys)), key=lambda i: (not pad_keys[i].startswith(("U", "J")), pad_keys[i]))
    coords = np.array([eb.pads[pk].xy_mm for pk in pad_keys], dtype=np.float64)
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.hypot(diff[:, :, 0], diff[:, :, 1])
    mst = minimum_spanning_tree(dist)
    rows, cols = mst.nonzero()
    adj: List[List[int]] = [[] for _ in range(len(pad_keys))]
    for r, c in zip(rows.tolist(), cols.tolist()):
        adj[r].append(c)
        adj[c].append(r)
    seq_idx: List[int] = []
    seen = {start_idx}
    stack = [start_idx]
    while stack:
        u = stack.pop(0)
        seq_idx.append(u)
        for v in sorted(adj[u]):
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return [pad_keys[i] for i in seq_idx]


def emit_and_refill_kicad(
    eb: ExtractedBoard,
    tracks: List[Tuple[str, int, float, Tuple[float, float], Tuple[float, float]]],
    vias: List[Tuple[str, float, float]],
    out_dir: Path,
    double_refill: bool = True,
) -> Dict:
    """Emit all tracks and vias natively into KiCad 10, run canonical zone-refill DRC, and return full receipt."""
    k = get_pcbnew()
    pcb_path = eb.pcb_path
    b = k.LoadBoard(str(pcb_path))

    # Clear any old tracks/vias before clean emission
    for tr in list(b.GetTracks()):
        b.Delete(tr)

    net_by_name = {b.FindNet(i).GetNetname(): b.FindNet(i) for i in range(b.GetNetCount()) if b.FindNet(i)}

    for net, lay_idx, w_mm, u, v in tracks:
        if math.hypot(u[0] - v[0], u[1] - v[1]) < 1e-5:
            continue
        seg = k.PCB_TRACK(b)
        seg.SetStart(k.VECTOR2I(round(u[0] * NM), round(u[1] * NM)))
        seg.SetEnd(k.VECTOR2I(round(v[0] * NM), round(v[1] * NM)))
        seg.SetWidth(round(w_mm * NM))
        seg.SetLayer(eb.route_layer_ids[lay_idx])
        if net in net_by_name:
            seg.SetNet(net_by_name[net])
        b.Add(seg)

    # Deduplicate vias cleanly
    seen_vias = set()
    via_count = 0
    for net, vx, vy in vias:
        vk = (round(vx * NM), round(vy * NM))
        if vk in seen_vias:
            continue
        seen_vias.add(vk)
        v = k.PCB_VIA(b)
        v.SetPosition(k.VECTOR2I(vk[0], vk[1]))
        v.SetWidth(k.F_Cu, eb.via_od_um * 1000)
        v.SetDrill(eb.via_drill_um * 1000)
        v.SetViaType(k.VIATYPE_THROUGH)
        v.SetLayerPair(k.F_Cu, k.B_Cu)
        if net in net_by_name:
            v.SetNet(net_by_name[net])
        b.Add(v)
        via_count += 1

    assert k.SaveBoard(str(pcb_path), b, True)

    def run_drc(out_json: Path, refill: bool) -> Dict:
        return run_kicad_drc(pcb_path, out_json, refill=refill, save_board=refill)

    d1 = run_drc(out_dir / "drc-refill1.json", refill=True)
    h1 = hashlib.sha256(pcb_path.read_bytes()).hexdigest()
    byte_stable = None
    if double_refill:
        d2 = run_drc(out_dir / "drc-refill2.json", refill=True)
        h2 = hashlib.sha256(pcb_path.read_bytes()).hexdigest()
        byte_stable = (h1 == h2)
    dr = run_drc(out_dir / "drc-readonly.json", refill=False)

    return {
        "pcb_sha256": hashlib.sha256(pcb_path.read_bytes()).hexdigest(),
        "byte_stable_refill": byte_stable,
        "emitted_tracks": len(tracks),
        "emitted_vias": via_count,
        "violations": len(dr.get("violations", [])),
        "violation_types": dict(Counter(v.get("type") for v in dr.get("violations", []))),
        "unconnected": len(dr.get("unconnected_items", [])),
        "schematic_parity": len(dr.get("schematic_parity", [])),
        "ignored": len(dr.get("ignored_checks", [])),
    }


def _place_gnd_stitching_vias(
    eb: ExtractedBoard,
    kh: KernelHandle,
    gnd_net_id: int,
    existing_vias: List[Tuple[str, float, float]],
    existing_tracks: Optional[List[Tuple[str, int, float, Tuple[float, float], Tuple[float, float]]]] = None,
    pitch_mm: float = 3.5,
) -> List[Tuple[str, float, float]]:
    """Place clean GND pour stitching vias on open grid sites away from tracks, pads, drills, keepouts, artwork, and GND endpoints."""
    if gnd_net_id <= 0 or "GND" not in eb.pour_nets:
        return []
    avail = kh.available(gnd_net_id, kh.K).reshape(eb.H, eb.W)
    step_mm = eb.step_um / 1000.0
    pitch_cells = max(4, int(round(pitch_mm / step_mm)))
    min_d_mm = max(1.6, pitch_mm * 0.55)
    placed_xy = [(x, y) for _, x, y in existing_vias]
    gnd_tr_pts = []
    if existing_tracks:
        for nn, _, _, u, v in existing_tracks:
            if nn == "GND":
                gnd_tr_pts.append(u)
                gnd_tr_pts.append(v)
    added: List[Tuple[str, float, float]] = []

    for iy in range(pitch_cells // 2, eb.H - 2, pitch_cells):
        for ix in range(pitch_cells // 2, eb.W - 2, pitch_cells):
            if not avail[iy, ix]:
                continue
            vx = round(eb.x0_mm + ix * step_mm, 6)
            vy = round(eb.y0_mm + iy * step_mm, 6)
            if any(math.hypot(vx - ox, vy - oy) < min_d_mm for ox, oy in placed_xy):
                continue
            # Keep stitch vias clear of existing GND track endpoints to avoid KiCad 'track_not_centered_on_via' warnings!
            if any(math.hypot(vx - tx, vy - ty) < 0.50 for tx, ty in gnd_tr_pts):
                continue
            added.append(("GND", vx, vy))
            placed_xy.append((vx, vy))
            u = iy * eb.W + ix
            kh.paint(np.array([u], dtype=np.int32), np.array([kh.K], dtype=np.int32), +1)
    return added


def route_board(
    in_project_or_pcb: Path,
    out_dir: Path,
    donor_pcb: Optional[Path] = None,
    cfg: Optional[RouteConfig] = None,
) -> Dict:
    """Full end-to-end C-accelerated negotiated routing pipeline on a disposable copy."""
    cfg = cfg or RouteConfig()
    t0 = time.perf_counter()
    in_path = in_project_or_pcb.resolve()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    proj_dir = out_dir / "project"
    if proj_dir.exists():
        shutil.rmtree(proj_dir)

    if in_path.is_dir():
        shutil.copytree(in_path, proj_dir)
        pcbs = sorted(proj_dir.glob("*.kicad_pcb"))
        assert len(pcbs) == 1, f"Expected 1 .kicad_pcb in {proj_dir}, got {pcbs}"
        pcb_path = pcbs[0]
    else:
        shutil.copytree(in_path.parent, proj_dir)
        pcb_path = proj_dir / in_path.name
    if (proj_dir / "SHA256SUMS").exists():
        (proj_dir / "SHA256SUMS").unlink()

    restored_zones = 0
    if donor_pcb is not None:
        restored_zones = restore_donor_copper_zones(pcb_path, donor_pcb.resolve())

    t_ext = time.perf_counter()
    eb = extract_board(
        pcb_path,
        step_um=cfg.step_um,
        via_od_override_um=cfg.via_od_override_um,
        via_drill_override_um=cfg.via_drill_override_um,
    )
    ext_s = time.perf_counter() - t_ext
    L = len(eb.route_layers)
    all_layers_mask = (1 << L) - 1
    if cfg.layer_costs is not None:
        lcosts = list(cfg.layer_costs)
    elif L == 2:
        lcosts = [0.0, 0.25]  # Prefer F.Cu on 2L to preserve B.Cu ground plane!
    elif L == 4:
        # F.Cu, In2.Cu, In3.Cu (SYS_3V3 plane -> moderate penalty to preserve plane while allowing tight crossovers), B.Cu
        lcosts = [0.0, 0.08, 0.50, 0.05]
    else:
        lcosts = [0.05 * i for i in range(L)]

    print(
        f"[route] extracted {pcb_path.name} ({eb.copper_count}L, route={eb.route_layers}, "
        f"grid={eb.W}x{eb.H}@{eb.step_um}um, planes={eb.plane_nets}, pours={sorted(eb.pour_nets)}) in {ext_s:.2f}s",
        flush=True,
    )

    # Preseed rigidly coupled critical switching nets directly from donor copper (e.g. saved 1.846mm 0-via LX1/LX2!)
    preseeded_tracks: List[Tuple[str, int, float, Tuple[float, float], Tuple[float, float]]] = []
    preseeded_net_names: Set[str] = set()
    if donor_pcb is not None and cfg.preseed_donor_nets:
        from slime.route.extract import _rasterize_geom
        k = get_pcbnew()
        bd_pre = k.LoadBoard(str(donor_pcb.resolve()))
        bt_pre = k.LoadBoard(str(pcb_path))
        d_fps = {fp.GetReference(): fp for fp in bd_pre.GetFootprints()}
        t_fps = {fp.GetReference(): fp for fp in bt_pre.GetFootprints()}
        lid_to_r = {klid: idx for idx, klid in enumerate(eb.route_layer_ids)}
        step_mm = eb.step_um / 1000.0
        clr_mm = eb.clearance_um / 1000.0
        via_od_mm = eb.via_od_um / 1000.0
        for tr_d in bd_pre.GetTracks():
            if tr_d.Type() != k.PCB_TRACE_T:
                continue
            full_nn = tr_d.GetNetname()
            parent_ref = _lookup_target_width(full_nn, cfg.preseed_donor_nets)
            if not parent_ref or parent_ref not in d_fps or parent_ref not in t_fps:
                continue
            if abs((t_fps[parent_ref].GetOrientationDegrees() - d_fps[parent_ref].GetOrientationDegrees()) % 360.0) > 0.1:
                continue
            t_obj = k.Cast_to_PCB_TRACK(tr_d)
            klid = t_obj.GetLayer()
            if klid not in lid_to_r:
                continue
            rli = lid_to_r[klid]
            dx_mm = (t_fps[parent_ref].GetPosition().x - d_fps[parent_ref].GetPosition().x) / NM
            dy_mm = (t_fps[parent_ref].GetPosition().y - d_fps[parent_ref].GetPosition().y) / NM
            u_pt = (round(t_obj.GetStart().x / NM + dx_mm, 6), round(t_obj.GetStart().y / NM + dy_mm, 6))
            v_pt = (round(t_obj.GetEnd().x / NM + dx_mm, 6), round(t_obj.GetEnd().y / NM + dy_mm, 6))
            w_mm = round(t_obj.GetWidth() / NM, 4)
            preseeded_tracks.append((full_nn, rli, w_mm, u_pt, v_pt))
            preseeded_net_names.add(full_nn)
            # Stamp preseeded copper into eb.static so no negotiated net collides with it!
            nid = eb.net_ids.get(full_nn, -1)
            seg_g = sh.LineString([u_pt, v_pt])
            for wi, w_um in enumerate(eb.width_um):
                m = _rasterize_geom(seg_g.buffer(w_mm / 2.0 + clr_mm + w_um / 2000.0 + 0.004, quad_segs=8), eb.x0_mm, eb.y0_mm, step_mm, eb.W, eb.H)
                cur = eb.static[wi, rli, m]
                eb.static[wi, rli, m] = np.where((cur == 0) | (cur == nid), nid, -1) if nid > 0 else -1
            vm = _rasterize_geom(seg_g.buffer(w_mm / 2.0 + clr_mm + via_od_mm / 2.0 + 0.004, quad_segs=8), eb.x0_mm, eb.y0_mm, step_mm, eb.W, eb.H)
            cur_v = eb.static[len(eb.width_um), 0, vm]
            eb.static[len(eb.width_um), 0, vm] = np.where((cur_v == 0) | (cur_v == nid), nid, -1) if nid > 0 else -1
        if preseeded_tracks:
            print(f"[route] preseeded {len(preseeded_tracks)} donor segments across {sorted(preseeded_net_names)}", flush=True)

    # Optional 2-layer multi-commodity Physarum global guide (remote CUDA worker or local SciPy fallback!)
    phys_guide: Optional[PhysarumGuide] = None
    phys_cost_by_net: Dict[str, np.ndarray] = {}
    rule_keepout_polys: List[sh.Geometry] = []
    if cfg.use_physarum or cfg.straighten_octilinear:
        k = get_pcbnew()
        b_meta = k.LoadBoard(str(pcb_path))
        for z in b_meta.Zones():
            if z.GetIsRuleArea() and (z.GetDoNotAllowTracks() or z.GetDoNotAllowVias()):
                ol = z.Outline()
                for oi in range(ol.OutlineCount()):
                    lp = ol.Outline(oi)
                    pts = [(lp.CPoint(j).x / NM, lp.CPoint(j).y / NM) for j in range(lp.PointCount())]
                    if len(pts) >= 3:
                        pg = sh.Polygon(pts)
                        if not pg.is_valid:
                            pg = pg.buffer(0)
                        if not pg.is_empty:
                            rule_keepout_polys.append(pg)
        if cfg.use_physarum:
            fp_bodies = []
            for fp in b_meta.GetFootprints():
                if len(list(fp.Pads())) >= 6 and not fp.GetReference().startswith("J"):
                    bb = fp.GetBoundingBox(False, False)
                    fp_bodies.append(sh.box(bb.GetLeft() / NM, bb.GetTop() / NM, bb.GetRight() / NM, bb.GetBottom() / NM))
            phys_guide = solve_physarum_2layer(
                eb,
                rule_keepouts=rule_keepout_polys,
                fp_bodies=fp_bodies,
                pitch_mm=cfg.physarum_pitch_mm,
                n_iters=cfg.physarum_iters,
                gamma=cfg.physarum_gamma,
                remote_url=cfg.physarum_remote,
            )
            print(
                f"[slime] physarum ({phys_guide.backend}): {phys_guide.n_nodes} nodes x "
                f"{len(phys_guide.net_flow)} nets in {phys_guide.runtime_ms:.1f} ms",
                flush=True,
            )
            for nn in phys_guide.net_flow:
                phys_cost_by_net[nn] = phys_guide.build_net_cost_bias(eb, nn)

    kh = KernelHandle(
        eb.W, eb.H, L, eb.step_um, eb.clearance_um, eb.width_um,
        eb.via_od_um, eb.clearance_um, eb.static,
        via_drill_um=eb.via_drill_um, hole_to_hole_um=eb.hole_to_hole_um,
    )
    N = eb.W * eb.H

    # Build routing jobs — ALL participating in negotiated rip-up-and-retry so plane drops never get boxed in!
    # 1. Dedicated-plane drop jobs (e.g. GND & SYS_3V3 on 6L!)
    # 2. Explicit direct front-side ground returns (if configured)
    # 3. All multi-pad non-plane signal/power nets (wide power nets prioritized first!)
    direct_jobs: List[Tuple[str, str, int, int, int, int]] = []
    for dname, ka, kb, w_mm in cfg.direct_returns:
        if ka in eb.pin_nodes and kb in eb.pin_nodes:
            nid_net = eb.pads[ka].net
            wi = max((i for i, w in enumerate(eb.width_um) if w <= round(w_mm * 1000) + 15), default=0)
            li_a = eb.pin_nodes[ka][0] // N
            li_b = eb.pin_nodes[kb][0] // N
            lmask_d = (1 << li_a) if li_a == li_b else all_layers_mask
            direct_jobs.append((f"ret:{dname}", nid_net, eb.pin_nodes[ka][0], eb.pin_nodes[kb][0], wi, lmask_d))

    # Mixed power-pour+routing layers (e.g. SYS_3V3 on In3.Cu) route as real connected trees -> 0 SYS_3V3 opens!
    dedicated_plane_nets = sorted(
        nn for nn, ls in eb.plane_nets.items()
        if ls and not any(ln in eb.route_layers for ln in ls)
    )
    # Cluster same-layer SMD plane pads within 1.8 mm into independent 1-4 pad drop micro-jobs!
    # That way a conflict on 1 pad rips up ONLY that tiny cluster (0.002s instead of all 100 pads!).
    plane_jobs: Dict[str, Tuple[str, List[str]]] = {}
    for pnet in dedicated_plane_nets:
        if pnet not in eb.net_ids:
            continue
        smd_pads = [pk for pk in eb.net_pads.get(pnet, ()) if not eb.pads[pk].is_pth and pk in eb.pin_nodes]
        used_p: Set[str] = set()
        cid = 0
        for pk in smd_pads:
            if pk in used_p:
                continue
            li0 = eb.pin_nodes[pk][0] // N
            cluster = [pk]
            used_p.add(pk)
            for opk in smd_pads:
                if opk in used_p or len(cluster) >= 3:
                    continue
                if eb.pin_nodes[opk][0] // N == li0 and math.dist(eb.pads[pk].xy_mm, eb.pads[opk].xy_mm) <= 1.8:
                    cluster.append(opk)
                    used_p.add(opk)
            plane_jobs[f"drop:{pnet}#{cid}"] = (pnet, cluster)
            cid += 1

    skip_tree_nets = set(dedicated_plane_nets) | preseeded_net_names
    if "GND" in eb.pour_nets:
        skip_tree_nets.add("GND")

    tree_nets = [
        nn for nn, pks in eb.net_pads.items()
        if nn not in skip_tree_nets and len(pks) >= 2
    ]
    tree_nets.sort(key=lambda nn: (
        0 if _lookup_target_width(nn, cfg.target_widths_mm) is not None else 1,
        -(_lookup_target_width(nn, cfg.target_widths_mm) or 0.0),
        -len(eb.net_pads[nn]),
        nn,
    ))
    tree_seqs = {nn: _order_terminals_mst(eb, eb.net_pads[nn]) for nn in tree_nets}

    # Negotiated rip-up-and-retry loop in C!
    t_neg = time.perf_counter()
    rng = random.Random(cfg.seed)
    routed: Dict[str, Tuple[np.ndarray, np.ndarray, List[Tuple[List[int], List[int]]], List[int]]] = {}
    # Prioritize layer-locked critical power escapes FIRST (before plane drops & signals!), so LX1/LX2/SW_A/B/SW get zero-via direct wide copper!
    locked_nets = [nn for nn in tree_nets if _lookup_target_width(nn, cfg.layer_locked_nets) is not None]
    other_tree = [nn for nn in tree_nets if _lookup_target_width(nn, cfg.layer_locked_nets) is None]
    job_order = locked_nets + [j[0] for j in direct_jobs] + list(plane_jobs.keys()) + other_tree
    direct_map = {j[0]: j for j in direct_jobs}
    job_net: Dict[str, str] = {}
    for jk in job_order:
        if jk in plane_jobs:
            job_net[jk] = plane_jobs[jk][0]
        elif jk in direct_map:
            job_net[jk] = direct_map[jk][1]
        else:
            job_net[jk] = jk
    net_to_jobs: Dict[str, List[str]] = defaultdict(list)
    for jk, nn in job_net.items():
        net_to_jobs[nn].append(jk)

    def solve_one(jkey: str, present: float, hf: float, use_phys: bool = True) -> Optional[Tuple[np.ndarray, np.ndarray, List, List]]:
        if jkey in plane_jobs:
            pnet, smd_pads = plane_jobs[jkey]
            nid = eb.net_ids[pnet]
            # Respect hole-to-hole against already-placed vias from other same-net drop clusters!
            peer_vias: List[int] = [
                v for pjk in net_to_jobs[pnet] if pjk != jkey and pjk in routed for v in routed[pjk][3]
            ]
            own_v: List[int] = []
            # Only mark copper owned by THIS cluster in seen_mask so another cluster's rip-up never leaves a dangling stub!
            seen_mask = np.zeros(kh.M, dtype=np.uint8)
            paths = []
            all_pts: List[int] = []
            all_ws: List[int] = []
            for pk in smd_pads:
                st_node, _ = eb.pin_nodes[pk]
                if seen_mask[st_node]:
                    continue
                p, w, via_u = kh.route_plane_drop(
                    nid, st_node, 0, present, lcosts, 16.0,
                    np.asarray(peer_vias + own_v, np.int32), target_mask=seen_mask,
                )
                if len(p) == 0:
                    return None
                pl = p.tolist()
                wl = w.tolist()
                if len(pl) > 1:
                    paths.append((pl, wl))
                    all_pts.extend(pl)
                    all_ws.extend(wl)
                for node in pl:
                    seen_mask[node] = 1
                if via_u >= 0:
                    own_v.append(via_u)
                    for li in range(L):
                        seen_mask[li * N + via_u] = 1
            pts_arr = np.asarray(all_pts + own_v, dtype=np.int32)
            ws_arr = np.asarray(all_ws + [kh.K] * len(own_v), dtype=np.int32)
            return pts_arr, ws_arr, paths, own_v

        if jkey in direct_map:
            _, nn, na, nb, bw, lmask = direct_map[jkey]
            nid = eb.net_ids[nn]
            p, w = kh.route_branch(nid, np.array([na], np.int32), nb, 0, bw, lmask, present, lcosts, hf, cfg.via_cost, np.empty(0, np.int32))
            if len(p) == 0:
                return None
            return p, w, [(p.tolist(), w.tolist())], []

        nid = eb.net_ids[jkey]
        seq = tree_seqs[jkey]
        bw, ww = _select_width_classes(eb, jkey, cfg.target_widths_mm, cfg.min_widths_mm)
        # Optional single-layer lock (e.g. LX1/LX2/SW_A/SW_B/SW on B.Cu only, CORE_LX on F.Cu only -> ZERO vias!)
        lock_ln = _lookup_target_width(jkey, cfg.layer_locked_nets)
        if lock_ln is not None and lock_ln in eb.route_layers:
            lmask_net = 1 << eb.route_layers.index(lock_ln)
        else:
            lmask_net = all_layers_mask
        sources = [eb.pin_nodes[seq[0]][0]]
        own_vias: List[int] = []
        paths = []
        all_pts: List[int] = []
        all_ws: List[int] = []
        pcost = phys_cost_by_net.get(jkey) if (cfg.use_physarum and use_phys) else None
        for pk in seq[1:]:
            goal = eb.pin_nodes[pk][0]
            if goal in sources:
                continue
            # Try enforced min width + layer lock first; gracefully fall back to bw=0 only if strictly impossible on static grid
            p, w = kh.route_branch(
                nid, np.asarray(sources, np.int32), goal, bw, ww, lmask_net,
                present, lcosts, hf, cfg.via_cost, np.asarray(own_vias, np.int32),
                turn_cost=cfg.turn_cost, phys_cost=pcost,
            )
            if len(p) == 0 and bw > 0:
                p, w = kh.route_branch(
                    nid, np.asarray(sources, np.int32), goal, 0, ww, lmask_net,
                    present, lcosts, hf, cfg.via_cost, np.asarray(own_vias, np.int32),
                    turn_cost=cfg.turn_cost, phys_cost=pcost,
                )
            if len(p) == 0 and lmask_net != all_layers_mask:
                p, w = kh.route_branch(
                    nid, np.asarray(sources, np.int32), goal, 0, ww, all_layers_mask,
                    present, lcosts, hf, cfg.via_cost, np.asarray(own_vias, np.int32),
                    turn_cost=cfg.turn_cost, phys_cost=pcost,
                )
            if len(p) == 0:
                return None
            pl = p.tolist()
            wl = w.tolist()
            sources.extend(pl)
            if len(pl) > 1:
                paths.append((pl, wl))
                all_pts.extend(pl)
                all_ws.extend(wl)
                for a, b_ in zip(pl, pl[1:]):
                    if (a // N) != (b_ // N):
                        own_vias.append(a % N)
        pts_arr = np.asarray(all_pts + own_vias, dtype=np.int32)
        ws_arr = np.asarray(all_ws + [kh.K] * len(own_vias), dtype=np.int32)
        return pts_arr, ws_arr, paths, own_vias

    def unpaint_net_peers(jk: str):
        for pjk in net_to_jobs[job_net[jk]]:
            if pjk in routed:
                kh.paint(routed[pjk][0], routed[pjk][1], -1)

    def paint_net_peers(jk: str):
        for pjk in net_to_jobs[job_net[jk]]:
            if pjk in routed:
                kh.paint(routed[pjk][0], routed[pjk][1], +1)

    active = list(job_order)
    last_issue_keys: Set[str] = set()
    best_conflicts = 10**9
    solved_clean = False
    iters_run = 0

    for it in range(cfg.max_iters):
        iters_run = it + 1
        force_reshuffle = (it >= 10 and len(active) == len(job_order) and best_conflicts <= 25)
        if it > 0:
            rng.shuffle(active)
        # Escalate present penalty aggressively past via_cost + fast Weighted A* (hf=1.55 -> 1.35) for 5-10x faster negotiation!
        present = min(220.0, 4.0 + 4.5 * it)
        hf_now = 1.62 if it < 4 else (1.42 if it < 16 else 1.22)
        vc_orig = cfg.via_cost
        if len(active) <= 4 and it >= 25:
            cfg.via_cost = max(10.0, vc_orig * 0.65)
        for jk in active:
            if jk in plane_jobs:
                if jk in routed:
                    kh.paint(routed[jk][0], routed[jk][1], -1)
            else:
                unpaint_net_peers(jk)
            # On deadlock-breaker reshuffle, let non-conflicting blockers re-route around high history zones!
            if (not force_reshuffle) and jk in routed and kh.conflicts(routed[jk][0], routed[jk][1], 0.0) == 0:
                if jk in plane_jobs:
                    kh.paint(routed[jk][0], routed[jk][1], +1)
                else:
                    paint_net_peers(jk)
                continue
            res = None
            use_phys_now = (it < 28)
            if it >= cfg.hard_iter:
                res = solve_one(jk, 1e5, 1.22, use_phys=use_phys_now)
            if res is None:
                res = solve_one(jk, present, hf_now, use_phys=use_phys_now)
            if res is None and jk in direct_map:
                _, nn, na, nb, bw, _ = direct_map[jk]
                p, w = kh.route_branch(eb.net_ids[nn], np.array([na], np.int32), nb, 0, bw, all_layers_mask, present, lcosts, 1.25, cfg.via_cost, np.empty(0, np.int32))
                if len(p) > 0:
                    pl = p.tolist()
                    vs = [a % N for a, b_ in zip(pl, pl[1:]) if (a // N) != (b_ // N)]
                    res = (np.asarray(pl + vs, np.int32), np.asarray(w.tolist() + [kh.K] * len(vs), np.int32), [(pl, w.tolist())], vs)
            if res is None:
                if jk in plane_jobs:
                    if jk in routed:
                        kh.paint(routed[jk][0], routed[jk][1], +1)
                else:
                    paint_net_peers(jk)
                continue
            routed[jk] = res
            if jk in plane_jobs:
                kh.paint(routed[jk][0], routed[jk][1], +1)
            else:
                paint_net_peers(jk)
        cfg.via_cost = vc_orig

        kh.decay(0.95)
        issues: Dict[str, int] = {}
        hist_inc = 0.85 + 0.08 * min(it, 15)
        # Check conflicts net-by-net (unpaints each multi-job plane net ONCE instead of 65 times!)
        for nn, pjks in net_to_jobs.items():
            for pjk in pjks:
                if pjk in routed:
                    kh.paint(routed[pjk][0], routed[pjk][1], -1)
            for pjk in pjks:
                if pjk not in routed:
                    issues[pjk] = 100
                else:
                    c = kh.conflicts(routed[pjk][0], routed[pjk][1], hist_inc)
                    if c > 0:
                        issues[pjk] = c
            for pjk in pjks:
                if pjk in routed:
                    kh.paint(routed[pjk][0], routed[pjk][1], +1)
        tot_c = sum(issues.values())
        if tot_c < best_conflicts:
            best_conflicts = tot_c
        if it < 5 or it % 5 == 0 or not issues:
            print(f"  [negotiate] iter={it:2d} t={time.perf_counter()-t_neg:5.2f}s conflicts={tot_c:4d} nets={len(issues):2d}", flush=True)
        active = list(issues.keys())
        last_issue_keys = set(active)
        if not issues:
            solved_clean = True
            break
        # Deadlock breaker: if stalled on <= 12 nets, trigger a full history-guided reshuffle round so non-conflicting blockers yield!
        if len(active) <= 12 and it >= 8 and (it % 5 == 0):
            active = list(job_order)

    # Strict conflict-free shortening polish pass!
    if solved_clean:
        kh.clear_history()
        for jk in job_order:
            old = routed[jk]
            unpaint_net_peers(jk)
            cand = solve_one(jk, 1e5, 1.08)
            if cand is not None and len(cand[3]) <= len(old[3]) and len(cand[0]) <= len(old[0]):
                routed[jk] = cand
            paint_net_peers(jk)

    neg_s = time.perf_counter() - t_neg
    plane_drop_misses = []

    # Convert grid paths + pad escape stubs + preseeded donor segments into continuous track segments & vias
    tracks: List[Tuple[str, int, float, Tuple[float, float], Tuple[float, float]]] = list(preseeded_tracks)
    vias: List[Tuple[str, float, float]] = []
    emitted_stubs: Set[str] = set()

    for jk, (_, _, paths, own_v) in routed.items():
        if jk in plane_jobs:
            nn, smd_pads = plane_jobs[jk]
            for pk in smd_pads:
                if pk not in emitted_stubs:
                    emitted_stubs.add(pk)
                    node, stub = eb.pin_nodes[pk]
                    if stub:
                        tracks.append((nn, node // N, eb.width_um[0] / 1000.0, stub[0], stub[1]))
        elif jk in direct_map:
            _, nn, _, _, bw, _ = direct_map[jk]
            for dname, ka, kb, _ in cfg.direct_returns:
                if f"ret:{dname}" == jk:
                    for pk in (ka, kb):
                        if pk not in emitted_stubs:
                            emitted_stubs.add(pk)
                            node, stub = eb.pin_nodes[pk]
                            if stub:
                                tracks.append((nn, node // N, eb.width_um[0] / 1000.0, stub[0], stub[1]))
        else:
            nn = jk
            bw_st, _ = _select_width_classes(eb, nn, cfg.target_widths_mm, cfg.min_widths_mm)
            stub_w_mm = eb.width_um[bw_st] / 1000.0
            for pk in tree_seqs[jk]:
                if pk not in emitted_stubs:
                    emitted_stubs.add(pk)
                    node, stub = eb.pin_nodes[pk]
                    if stub:
                        tracks.append((nn, node // N, stub_w_mm, stub[0], stub[1]))

        for pl, wl in paths:
            for (a, wa), (b_, wb) in zip(zip(pl, wl), zip(pl[1:], wl[1:])):
                la, ax, ay = _node_to_layer_xy(eb, a)
                lb, bx, by = _node_to_layer_xy(eb, b_)
                if la == lb:
                    w_mm = eb.width_um[min(wa, wb)] / 1000.0
                    tracks.append((nn, la, w_mm, (ax, ay), (bx, by)))
        for vu in own_v:
            _, vx, vy = _node_to_layer_xy(eb, vu)
            vias.append((nn, vx, vy))

    # Add clean GND pour stitching vias (denser on 2L to prevent floating F.Cu islands!)
    gnd_stitch = _place_gnd_stitching_vias(eb, kh, eb.net_ids.get("GND", 0), vias, existing_tracks=tracks, pitch_mm=2.8 if L == 2 else 3.2)
    vias.extend(gnd_stitch)

    # Simplify BEFORE repair so KernelHandle occupancy matches emitted track widths exactly!
    tracks = simplify_collinear_tracks(tracks, vias)

    # Emit to KiCad 10 and run canonical zone-refill DRC!
    t_emit = time.perf_counter()
    drc_receipt = emit_and_refill_kicad(eb, tracks, vias, out_dir, double_refill=False)

    # Auto-repair any remaining unconnected GND/plane pads OR split copper pour components reported by KiCad DRC!
    for repair_round in range(5):
        if drc_receipt["unconnected"] == 0:
            break
        dr_now = json.loads((out_dir / "drc-readonly.json").read_bytes())
        repaired_any = False
        import re as _re
        step_mm = eb.step_um / 1000.0

        def parse_item(desc: str):
            m_pad = _re.search(r"Pad\s+([^\s]+)\s+\[([^\]]+)\]\s+of\s+([^\s]+)", desc)
            if m_pad:
                return ("pad", m_pad.group(2), f"{m_pad.group(3)}.{m_pad.group(1)}")
            m_via = _re.search(r"Via\s+\[([^\]]+)\]", desc)
            if m_via:
                return ("via", m_via.group(1), None)
            m_zone = _re.search(r"Zone\b[^\[]*\[([^\]]+)\]", desc)
            if m_zone:
                return ("zone", m_zone.group(1), None)
            m_trk = _re.search(r"Track\s+\[([^\]]+)\]", desc)
            if m_trk:
                return ("track", m_trk.group(1), None)
            return (None, None, None)

        # First collect ALL pour nets that have any unconnected item and bridge their multi-layer copper components!
        open_pour_nets = sorted({
            nm for item in dr_now.get("unconnected_items", [])
            for it_o in item.get("items", [])
            for _, nm, _ in [parse_item(it_o.get("description", ""))]
            if nm and nm in eb.pour_nets and nm in eb.net_ids
        })
        if open_pour_nets:
            k = get_pcbnew()
            b_ref = k.LoadBoard(str(eb.pcb_path))
            lid_to_ridx = {klid: idx for idx, klid in enumerate(eb.route_layer_ids)}
            for net_nm in open_pour_nets:
                nid = eb.net_ids[net_nm]
                avail_v = kh.available(nid, kh.K).reshape(eb.H, eb.W)
                own_v_ids = [
                    max(0, min(eb.H - 1, int(round((vy - eb.y0_mm) / step_mm)))) * eb.W
                    + max(0, min(eb.W - 1, int(round((vx - eb.x0_mm) / step_mm))))
                    for vn, vx, vy in vias if vn == net_nm
                ]
                cu_items: List[Tuple[int, sh.Geometry, bool]] = []
                for z in b_ref.Zones():
                    if z.GetIsRuleArea() or z.GetNetname() != net_nm:
                        continue
                    for klid in z.GetLayerSet().Seq():
                        ps = z.GetFilledPolysList(klid)
                        for oi in range(ps.OutlineCount()):
                            lp = ps.Outline(oi)
                            pts = [(lp.CPoint(j).x / NM, lp.CPoint(j).y / NM) for j in range(lp.PointCount())]
                            if len(pts) < 3:
                                continue
                            hp = []
                            for hi in range(ps.HoleCount(oi)):
                                hl = ps.Hole(oi, hi)
                                hpts = [(hl.CPoint(j).x / NM, hl.CPoint(j).y / NM) for j in range(hl.PointCount())]
                                if len(hpts) >= 3:
                                    hp.append(hpts)
                            poly = sh.Polygon(pts, hp).buffer(0)
                            if not poly.is_empty:
                                cu_items.append((klid, poly, True))
                for tr_k in b_ref.GetTracks():
                    if tr_k.GetNetname() != net_nm or tr_k.Type() != k.PCB_TRACE_T:
                        continue
                    s_t = k.Cast_to_PCB_TRACK(tr_k)
                    g = sh.LineString([(s_t.GetStart().x / NM, s_t.GetStart().y / NM), (s_t.GetEnd().x / NM, s_t.GetEnd().y / NM)]).buffer(s_t.GetWidth() / (2.0 * NM))
                    cu_items.append((s_t.GetLayer(), g, False))
                for pinfo in eb.pads.values():
                    if pinfo.net != net_nm:
                        continue
                    for rli, pg in pinfo.cu_polys.items():
                        cu_items.append((eb.route_layer_ids[rli], pg, False))

                barrels: List[sh.Geometry] = [sh.Point(vx, vy).buffer(eb.via_od_um / 2000.0) for vn, vx, vy in vias if vn == net_nm]
                for pinfo in eb.pads.values():
                    if pinfo.net == net_nm and pinfo.is_pth:
                        barrels.append(sh.Point(pinfo.xy_mm).buffer(0.25))

                ncu = len(cu_items)
                parent_uf = list(range(ncu))
                def uf_find(a: int) -> int:
                    while parent_uf[a] != a:
                        parent_uf[a] = parent_uf[parent_uf[a]]
                        a = parent_uf[a]
                    return a
                def uf_union(a: int, b_: int):
                    ra, rb = uf_find(a), uf_find(b_)
                    if ra != rb:
                        parent_uf[ra] = rb

                by_klid: Dict[int, List[int]] = defaultdict(list)
                for idx_c, (klid, _, _) in enumerate(cu_items):
                    by_klid[klid].append(idx_c)
                for klid, idxs in by_klid.items():
                    geoms_l = [cu_items[i][1] for i in idxs]
                    tr_l = sh.STRtree(geoms_l)
                    for a_i, b_i in tr_l.query(geoms_l, predicate="intersects").T:
                        if a_i < b_i:
                            uf_union(idxs[a_i], idxs[b_i])
                all_g = [x[1] for x in cu_items]
                tr_all = sh.STRtree(all_g) if all_g else None
                if tr_all is not None:
                    for bg in barrels:
                        hits = tr_all.query(bg, predicate="intersects")
                        if len(hits) >= 2:
                            h0 = int(hits[0])
                            for hk in hits[1:]:
                                uf_union(h0, int(hk))

                comps: Dict[int, List[int]] = defaultdict(list)
                for idx_c in range(ncu):
                    comps[uf_find(idx_c)].append(idx_c)
                comp_list = sorted(comps.values(), key=lambda c_ids: -sum(cu_items[i][1].area for i in c_ids))
                if len(comp_list) < 2:
                    continue
                main_comp = comp_list[0]
                avail_t_all = kh.available(nid, 0)

                def comp_nodes(c_ids: List[int], max_pts: int = 240) -> List[int]:
                    nodes = []
                    for ci in c_ids:
                        klid, g, _ = cu_items[ci]
                        if klid not in lid_to_ridx:
                            continue
                        rli = lid_to_ridx[klid]
                        bx0, by0, bx1, by1 = g.bounds
                        ix0 = max(1, int(math.floor((bx0 - eb.x0_mm) / step_mm)))
                        iy0 = max(1, int(math.floor((by0 - eb.y0_mm) / step_mm)))
                        ix1 = min(eb.W - 1, int(math.ceil((bx1 - eb.x0_mm) / step_mm)) + 1)
                        iy1 = min(eb.H - 1, int(math.ceil((by1 - eb.y0_mm) / step_mm)) + 1)
                        if ix0 >= ix1 or iy0 >= iy1:
                            continue
                        sub = avail_t_all[rli * N : (rli + 1) * N].reshape(eb.H, eb.W)[iy0:iy1, ix0:ix1]
                        ys_t, xs_t = np.nonzero(sub)
                        if not len(xs_t):
                            continue
                        stride = max(1, len(xs_t) // 48)
                        xs_s, ys_s = xs_t[::stride], ys_t[::stride]
                        cx_t = eb.x0_mm + (ix0 + xs_s) * step_mm
                        cy_t = eb.y0_mm + (iy0 + ys_s) * step_mm
                        for h in np.flatnonzero(sh.contains_xy(g, cx_t, cy_t)):
                            nodes.append(rli * N + int(iy0 + ys_s[h]) * eb.W + int(ix0 + xs_s[h]))
                            if len(nodes) >= max_pts:
                                return nodes
                    return nodes

                main_nodes = comp_nodes(main_comp, max_pts=400)
                main_geom = sh.unary_union([cu_items[i][1] for i in main_comp])
                for sub_comp in comp_list[1:]:
                    sub_geom = sh.unary_union([cu_items[i][1] for i in sub_comp])
                    overlap = sub_geom.intersection(main_geom)
                    bridged = False
                    if not overlap.is_empty:
                        bx0, by0, bx1, by1 = overlap.bounds
                        ix0 = max(1, int(math.floor((bx0 - eb.x0_mm) / step_mm)))
                        iy0 = max(1, int(math.floor((by0 - eb.y0_mm) / step_mm)))
                        ix1 = min(eb.W - 1, int(math.ceil((bx1 - eb.x0_mm) / step_mm)) + 1)
                        iy1 = min(eb.H - 1, int(math.ceil((by1 - eb.y0_mm) / step_mm)) + 1)
                        if ix0 < ix1 and iy0 < iy1:
                            ys_i, xs_i = np.nonzero(avail_v[iy0:iy1, ix0:ix1])
                            if len(xs_i):
                                cx_v = eb.x0_mm + (ix0 + xs_i) * step_mm
                                cy_v = eb.y0_mm + (iy0 + ys_i) * step_mm
                                ht = np.flatnonzero(sh.contains_xy(overlap, cx_v, cy_v))
                                if len(ht):
                                    cen = overlap.representative_point()
                                    bh = min(ht, key=lambda h: (cx_v[h] - cen.x) ** 2 + (cy_v[h] - cen.y) ** 2)
                                    vx, vy = round(float(cx_v[bh]), 6), round(float(cy_v[bh]), 6)
                                    u = int(iy0 + ys_i[bh]) * eb.W + int(ix0 + xs_i[bh])
                                    vias.append((net_nm, vx, vy))
                                    kh.paint(np.array([u], dtype=np.int32), np.array([kh.K], dtype=np.int32), +1)
                                    own_v_ids.append(u)
                                    avail_v = kh.available(nid, kh.K).reshape(eb.H, eb.W)
                                    repaired_any = True
                                    bridged = True
                    if bridged:
                        continue
                    # Multi-source route FROM main_nodes TO up to 12 candidate points inside sub_comp (including pad pin_nodes + stubs!)
                    sub_pairs: List[Tuple[int, List[Tuple[float, float]]]] = [(sn, []) for sn in comp_nodes(sub_comp, max_pts=40)]
                    for pk in eb.net_pads.get(net_nm, ()):
                        if pk in eb.pin_nodes and any(sub_geom.intersects(pg) for pg in eb.pads[pk].cu_polys.values()):
                            sub_pairs.insert(0, eb.pin_nodes[pk])
                    if sub_pairs and main_nodes:
                        for target_s, t_stub in sub_pairs[:12]:
                            p, w = kh.route_branch(
                                nid, np.asarray(main_nodes, np.int32), target_s,
                                0, 0, all_layers_mask, 1e5, lcosts, 1.18, cfg.via_cost, np.asarray(own_v_ids, np.int32),
                            )
                            if len(p) > 0:
                                pl, wl = p.tolist(), w.tolist()
                                vs = [a % N for a, b_ in zip(pl, pl[1:]) if (a // N) != (b_ // N)]
                                kh.paint(np.asarray(pl + vs, np.int32), np.asarray(wl + [kh.K] * len(vs), np.int32), +1)
                                own_v_ids.extend(vs)
                                avail_v = kh.available(nid, kh.K).reshape(eb.H, eb.W)
                                avail_t_all = kh.available(nid, 0)
                                if t_stub:
                                    tracks.append((net_nm, target_s // N, eb.width_um[0] / 1000.0, t_stub[0], t_stub[1]))
                                for (a, wa), (b_, wb) in zip(zip(pl, wl), zip(pl[1:], wl[1:])):
                                    la, ax, ay = _node_to_layer_xy(eb, a)
                                    lb, bx, by = _node_to_layer_xy(eb, b_)
                                    if la == lb:
                                        tracks.append((net_nm, la, eb.width_um[min(wa, wb)] / 1000.0, (ax, ay), (bx, by)))
                                for vu in vs:
                                    _, vx, vy = _node_to_layer_xy(eb, vu)
                                    vias.append((net_nm, vx, vy))
                                main_nodes.extend(pl)
                                repaired_any = True
                                break

        if repaired_any:
            tracks = simplify_collinear_tracks(tracks, vias)
            print(f"  [repair {repair_round}] re-emitting with bridged/stitched pour components ({open_pour_nets})...", flush=True)
            drc_receipt = emit_and_refill_kicad(eb, tracks, vias, out_dir, double_refill=False)
            continue

        # Fallback Case 2: non-pour pad/track/via opens
        for item in dr_now.get("unconnected_items", []):
            its = item.get("items", [])
            if len(its) < 2:
                continue
            t1, n1, k1 = parse_item(its[0].get("description", ""))
            t2, n2, k2 = parse_item(its[1].get("description", ""))
            net_nm = n1 or n2
            if not net_nm or net_nm not in eb.net_ids or t1 == "zone" or t2 == "zone":
                continue
            nid = eb.net_ids[net_nm]
            # If this is a dedicated-plane net (e.g. SYS_3V3 or GND) and one endpoint is an SMD pad, drop straight to plane first!
            if net_nm in eb.plane_nets and (t1 == "pad" or t2 == "pad"):
                pad_k = k1 if t1 == "pad" else k2
                if pad_k in eb.pin_nodes:
                    st_n, st_stub = eb.pin_nodes[pad_k]
                    own_vs = [
                        max(0, min(eb.H - 1, int(round((vy - eb.y0_mm) / step_mm)))) * eb.W
                        + max(0, min(eb.W - 1, int(round((vx - eb.x0_mm) / step_mm))))
                        for vn, vx, vy in vias if vn == net_nm
                    ]
                    p, w, via_u = kh.route_plane_drop(nid, st_n, 0, 1e5, lcosts, 16.0, np.asarray(own_vs, np.int32), target_mask=None)
                    if len(p) > 0 and via_u >= 0:
                        pl, wl = p.tolist(), w.tolist()
                        kh.paint(np.asarray(pl + [via_u], np.int32), np.asarray(wl + [kh.K], np.int32), +1)
                        if st_stub:
                            tracks.append((net_nm, st_n // N, eb.width_um[0] / 1000.0, st_stub[0], st_stub[1]))
                        for (a, wa), (b_, wb) in zip(zip(pl, wl), zip(pl[1:], wl[1:])):
                            la, ax, ay = _node_to_layer_xy(eb, a)
                            lb, bx, by = _node_to_layer_xy(eb, b_)
                            if la == lb:
                                tracks.append((net_nm, la, eb.width_um[min(wa, wb)] / 1000.0, (ax, ay), (bx, by)))
                        _, vx, vy = _node_to_layer_xy(eb, via_u)
                        vias.append((net_nm, vx, vy))
                        repaired_any = True
                        continue
            def item_node(it_obj, kind, key):
                if kind == "pad" and key in eb.pin_nodes:
                    return eb.pin_nodes[key]
                pos = it_obj.get("pos", {})
                if "x" in pos and "y" in pos:
                    gx = max(1, min(eb.W - 2, int(round((pos["x"] - eb.x0_mm) / step_mm))))
                    gy = max(1, min(eb.H - 2, int(round((pos["y"] - eb.y0_mm) / step_mm))))
                    for rad in range(0, 6):
                        for dy in range(-rad, rad + 1):
                            for dx in range(-rad, rad + 1):
                                ix, iy = gx + dx, gy + dy
                                if not (1 <= ix < eb.W - 1 and 1 <= iy < eb.H - 1):
                                    continue
                                for li in range(L):
                                    sv = eb.static[0, li, iy, ix]
                                    if sv == 0 or sv == nid:
                                        return (li * N + iy * eb.W + ix, [(pos["x"], pos["y"]), (eb.x0_mm + ix * step_mm, eb.y0_mm + iy * step_mm)] if rad > 0 else [])
                return None

            n_a = item_node(its[0], t1, k1)
            n_b = item_node(its[1], t2, k2)
            if n_a is None or n_b is None:
                continue
            p, w = kh.route_branch(nid, np.array([n_a[0]], np.int32), n_b[0], 0, 0, all_layers_mask, 1e5, lcosts, 1.15, cfg.via_cost, np.empty(0, np.int32))
            if len(p) == 0:
                continue
            pl = p.tolist()
            wl = w.tolist()
            vs = [a % N for a, b_ in zip(pl, pl[1:]) if (a // N) != (b_ // N)]
            kh.paint(np.asarray(pl + vs, np.int32), np.asarray(wl + [kh.K] * len(vs), np.int32), +1)
            for node, stub in (n_a, n_b):
                if stub:
                    tracks.append((net_nm, node // N, eb.width_um[0] / 1000.0, stub[0], stub[1]))
            for (a, wa), (b_, wb) in zip(zip(pl, wl), zip(pl[1:], wl[1:])):
                la, ax, ay = _node_to_layer_xy(eb, a)
                lb, bx, by = _node_to_layer_xy(eb, b_)
                if la == lb:
                    tracks.append((net_nm, la, eb.width_um[min(wa, wb)] / 1000.0, (ax, ay), (bx, by)))
            for vu in vs:
                _, vx, vy = _node_to_layer_xy(eb, vu)
                vias.append((net_nm, vx, vy))
            repaired_any = True
        if not repaired_any:
            break
        tracks = simplify_collinear_tracks(tracks, vias)
        print(f"  [repair {repair_round}] re-emitting with bridged/stitched open islands...", flush=True)
        drc_receipt = emit_and_refill_kicad(eb, tracks, vias, out_dir, double_refill=False)

    # Also guard via_not_centered warnings and post-widen pinched opens cleanly!
    tracks, widened_cnt = widen_tracks_continuous(eb, tracks, vias, cfg.target_widths_mm)
    tracks = simplify_collinear_tracks(tracks, vias)
    drc_receipt = emit_and_refill_kicad(eb, tracks, vias, out_dir, double_refill=False)

    # Post-widen cleanup: snap any track endpoint grazing a same-net via center (track_not_centered_on_via),
    # prune dangling stitch vias, and drop a direct via for any single plane pad pinched by widening!
    for clean_it in range(6):
        if drc_receipt["violations"] == 0 and drc_receipt["unconnected"] == 0:
            break
        dr_now = json.loads((out_dir / "drc-readonly.json").read_bytes())
        changed = False
        # 1. Prune dangling stitch vias
        bad_vias = set()
        for v in dr_now.get("violations", []):
            if v.get("type") == "via_dangling":
                for it_o in v.get("items", []):
                    pos = it_o.get("pos", {})
                    if "x" in pos and "y" in pos:
                        bad_vias.add((round(pos["x"], 3), round(pos["y"], 3)))
        if bad_vias:
            before_v = len(vias)
            vias = [vt for vt in vias if (round(vt[1], 3), round(vt[2], 3)) not in bad_vias]
            if len(vias) < before_v:
                print(f"  [prune] removed {before_v - len(vias)} dangling stitch via(s)", flush=True)
                changed = True
        # 2. Snap track endpoints that graze a same-net via without landing on its exact center!
        off_vias = set()
        for v in dr_now.get("violations", []):
            if v.get("type") == "track_not_centered_on_via":
                for it_o in v.get("items", []):
                    if "Via" in it_o.get("description", ""):
                        pos = it_o.get("pos", {})
                        if "x" in pos and "y" in pos:
                            off_vias.add((pos["x"], pos["y"]))
        if off_vias:
            new_tracks = []
            for nn, li, w, u, v_pt in tracks:
                nu, nv = u, v_pt
                for vx, vy in off_vias:
                    if 1e-4 < math.hypot(nu[0] - vx, nu[1] - vy) < 0.30:
                        nu = (vx, vy); changed = True
                    if 1e-4 < math.hypot(nv[0] - vx, nv[1] - vy) < 0.30:
                        nv = (vx, vy); changed = True
                new_tracks.append((nn, li, w, nu, nv))
            tracks = new_tracks
        # 3. Direct plane-drop on BOTH endpoints of any remaining open pad/track stub on a dedicated plane net!
        import re as _re2
        step_mm = eb.step_um / 1000.0
        for item in dr_now.get("unconnected_items", []):
            for it_o in item.get("items", []):
                desc = it_o.get("description", "")
                m_p = _re2.search(r"Pad\s+([^\s]+)\s+\[([^\]]+)\]\s+of\s+([^\s]+)", desc)
                m_t = _re2.search(r"Track\s+\[([^\]]+)\]\s+on\s+([^\s,]+)", desc)
                net_nm = m_p.group(2) if m_p else (m_t.group(1) if m_t else None)
                if not net_nm or net_nm not in eb.plane_nets or net_nm not in eb.net_ids:
                    continue
                nid = eb.net_ids[net_nm]
                st_n = None
                st_stub = []
                if m_p:
                    pad_k = f"{m_p.group(3)}.{m_p.group(1)}"
                    if pad_k in eb.pin_nodes:
                        st_n, st_stub = eb.pin_nodes[pad_k]
                elif m_t:
                    pos = it_o.get("pos", {})
                    lay_name = m_t.group(2)
                    if "x" in pos and lay_name in eb.route_layers:
                        rli = eb.route_layers.index(lay_name)
                        gx = max(1, min(eb.W - 2, int(round((pos["x"] - eb.x0_mm) / step_mm))))
                        gy = max(1, min(eb.H - 2, int(round((pos["y"] - eb.y0_mm) / step_mm))))
                        # If exact pixel isn't owned by nid, find nearest passable pixel within 3 cells
                        for rad in range(0, 4):
                            found_s = None
                            for dy in range(-rad, rad + 1):
                                for dx in range(-rad, rad + 1):
                                    ix, iy = gx + dx, gy + dy
                                    if 1 <= ix < eb.W - 1 and 1 <= iy < eb.H - 1:
                                        sv = eb.static[0, rli, iy, ix]
                                        if sv == 0 or sv == nid:
                                            found_s = (ix, iy)
                                            break
                                if found_s:
                                    break
                            if found_s:
                                gx, gy = found_s
                                break
                        st_n = rli * N + gy * eb.W + gx
                        st_stub = [(pos["x"], pos["y"]), (eb.x0_mm + gx * step_mm, eb.y0_mm + gy * step_mm)]
                if st_n is None:
                    continue
                # Skip if already has a same-net via within 0.25 mm!
                _, sx_, sy_ = _node_to_layer_xy(eb, st_n)
                if any(vn == net_nm and math.hypot(vx - sx_, vy - sy_) < 0.25 for vn, vx, vy in vias):
                    continue
                own_vs = [
                    max(0, min(eb.H - 1, int(round((vy - eb.y0_mm) / step_mm)))) * eb.W
                    + max(0, min(eb.W - 1, int(round((vx - eb.x0_mm) / step_mm))))
                    for vn, vx, vy in vias if vn == net_nm
                ]
                for pjk in net_to_jobs.get(net_nm, ()):
                    if pjk in routed:
                        kh.paint(routed[pjk][0], routed[pjk][1], -1)
                p, w, via_u = kh.route_plane_drop(nid, st_n, 0, 1e5, lcosts, 16.0, np.asarray(own_vs, np.int32), target_mask=None)
                for pjk in net_to_jobs.get(net_nm, ()):
                    if pjk in routed:
                        kh.paint(routed[pjk][0], routed[pjk][1], +1)
                if len(p) > 0 and via_u >= 0:
                    pl, wl = p.tolist(), w.tolist()
                    kh.paint(np.asarray(pl + [via_u], np.int32), np.asarray(wl + [kh.K], np.int32), +1)
                    if st_stub and math.dist(st_stub[0], st_stub[1]) > 1e-4:
                        tracks.append((net_nm, st_n // N, eb.width_um[0] / 1000.0, st_stub[0], st_stub[1]))
                    for (a, wa), (b_, wb) in zip(zip(pl, wl), zip(pl[1:], wl[1:])):
                        la, ax, ay = _node_to_layer_xy(eb, a)
                        lb, bx, by = _node_to_layer_xy(eb, b_)
                        if la == lb:
                            tracks.append((net_nm, la, eb.width_um[min(wa, wb)] / 1000.0, (ax, ay), (bx, by)))
                    _, vx, vy = _node_to_layer_xy(eb, via_u)
                    vias.append((net_nm, vx, vy))
                    changed = True
        # Also handle any remaining Zone <-> Zone pour island split created after widening!
        if not changed and drc_receipt["unconnected"] > 0:
            open_pn = sorted({
                m_z.group(1)
                for item in dr_now.get("unconnected_items", [])
                for it_o in item.get("items", [])
                for m_z in [_re2.search(r"Zone\b[^\[]*\[([^\]]+)\]", it_o.get("description", ""))]
                if m_z and m_z.group(1) in eb.pour_nets and m_z.group(1) in eb.net_ids
            })
            if open_pn:
                # Re-run stitch check on open pour nets via available via inside unstitched islands
                k = get_pcbnew()
                b_ref2 = k.LoadBoard(str(eb.pcb_path))
                for net_nm in open_pn:
                    nid = eb.net_ids[net_nm]
                    av_v = kh.available(nid, kh.K).reshape(eb.H, eb.W)
                    for z in b_ref2.Zones():
                        if z.GetIsRuleArea() or z.GetNetname() != net_nm:
                            continue
                        for klid in z.GetLayerSet().Seq():
                            ps = z.GetFilledPolysList(klid)
                            for oi in range(ps.OutlineCount()):
                                lp = ps.Outline(oi)
                                pts = [(lp.CPoint(j).x / NM, lp.CPoint(j).y / NM) for j in range(lp.PointCount())]
                                if len(pts) < 3:
                                    continue
                                poly = sh.Polygon(pts).buffer(0)
                                if poly.is_empty:
                                    continue
                                if any(poly.contains(sh.Point(vx, vy)) for vn, vx, vy in vias if vn == net_nm):
                                    continue
                                bx0, by0, bx1, by1 = poly.bounds
                                ix0 = max(1, int(math.floor((bx0 - eb.x0_mm) / step_mm)))
                                iy0 = max(1, int(math.floor((by0 - eb.y0_mm) / step_mm)))
                                ix1 = min(eb.W - 1, int(math.ceil((bx1 - eb.x0_mm) / step_mm)) + 1)
                                iy1 = min(eb.H - 1, int(math.ceil((by1 - eb.y0_mm) / step_mm)) + 1)
                                if ix0 < ix1 and iy0 < iy1:
                                    ys_i, xs_i = np.nonzero(av_v[iy0:iy1, ix0:ix1])
                                    if len(xs_i):
                                        cx_v = eb.x0_mm + (ix0 + xs_i) * step_mm
                                        cy_v = eb.y0_mm + (iy0 + ys_i) * step_mm
                                        ht = np.flatnonzero(sh.contains_xy(poly, cx_v, cy_v))
                                        if len(ht):
                                            vx, vy = round(float(cx_v[ht[0]]), 6), round(float(cy_v[ht[0]]), 6)
                                            u = int(iy0 + ys_i[ht[0]]) * eb.W + int(ix0 + xs_i[ht[0]])
                                            vias.append((net_nm, vx, vy))
                                            kh.paint(np.array([u], dtype=np.int32), np.array([kh.K], dtype=np.int32), +1)
                                            av_v = kh.available(nid, kh.K).reshape(eb.H, eb.W)
                                            changed = True
        if not changed:
            break
        tracks = simplify_collinear_tracks(tracks, vias)
        drc_receipt = emit_and_refill_kicad(eb, tracks, vias, out_dir, double_refill=False)

    # Exact octilinear mitering + mid-line jog-pushing straightener (0/45/90-degree compliance!)
    straighten_stats: Dict[str, int] = {"segs_before": len(tracks), "shortcuts": 0, "jog_pushes": 0, "segs_after": len(tracks)}
    if cfg.enforce_octilinear:
        tracks, _n_oct = enforce_octilinear_tracks(eb, tracks)
    if cfg.straighten_octilinear:
        tracks, straighten_stats = straighten_octilinear_chains(eb, tracks, vias, rule_keepout_polys, max_passes=3)
        tracks = simplify_collinear_tracks(tracks, vias)
        if cfg.enforce_octilinear:
            tracks, _ = enforce_octilinear_tracks(eb, tracks)
        print(
            f"[slime] straighten: {straighten_stats['segs_before']} -> {len(tracks)} segs "
            f"(miters={straighten_stats['shortcuts']}, jog_pushes={straighten_stats['jog_pushes']})",
            flush=True,
        )
        drc_receipt = emit_and_refill_kicad(eb, tracks, vias, out_dir, double_refill=not cfg.fast_mode)
        # Prune any via left dangling by straightening
        if drc_receipt["violation_types"].get("via_dangling", 0) > 0:
            dr_post = json.loads((out_dir / "drc-readonly.json").read_bytes())
            bad_v = {
                (round(it_o["pos"]["x"], 3), round(it_o["pos"]["y"], 3))
                for v in dr_post.get("violations", []) if v.get("type") == "via_dangling"
                for it_o in v.get("items", []) if "x" in it_o.get("pos", {}) and "y" in it_o.get("pos", {})
            }
            if bad_v:
                vias = [vt for vt in vias if (round(vt[1], 3), round(vt[2], 3)) not in bad_v]
                drc_receipt = emit_and_refill_kicad(eb, tracks, vias, out_dir, double_refill=not cfg.fast_mode)
    elif not cfg.fast_mode:
        drc_receipt = emit_and_refill_kicad(eb, tracks, vias, out_dir, double_refill=True)
    emit_s = time.perf_counter() - t_emit

    non_oct_segs, max_ang_err_deg = audit_octilinear_angles(tracks)

    # Measure total trace length per layer and per target net
    len_by_layer: Dict[str, float] = defaultdict(float)
    len_by_net: Dict[str, float] = defaultdict(float)
    for nn, li, _, u, v in tracks:
        d = math.dist(u, v)
        len_by_layer[eb.route_layers[li]] += d
        len_by_net[nn] += d

    kh.close()
    total_s = time.perf_counter() - t0
    summary = {
        "board": pcb_path.name,
        "routed_pcb": str(pcb_path),
        "copper_layers": eb.copper_count,
        "route_layers": eb.route_layers,
        "restored_donor_zones": restored_zones,
        "physarum_backend": phys_guide.backend if phys_guide is not None else None,
        "physarum_ms": round(phys_guide.runtime_ms, 2) if phys_guide is not None else 0.0,
        "grid_solved_clean": solved_clean,
        "grid_final_conflicts": best_conflicts,
        "negotiate_iters": iters_run,
        "plane_drop_misses": plane_drop_misses,
        "gnd_stitch_vias": len(gnd_stitch),
        "widened_segments": widened_cnt,
        "straighten_stats": straighten_stats,
        "non_oct_segments": non_oct_segs,
        "max_angle_error_deg": round(max_ang_err_deg, 4),
        "total_track_length_mm": round(sum(len_by_layer.values()), 3),
        "length_by_layer_mm": {k_: round(v_, 3) for k_, v_ in sorted(len_by_layer.items())},
        "target_net_lengths_mm": {nn: round(len_by_net.get(nn, 0.0), 3) for nn in sorted(cfg.target_widths_mm)},
        "timing_seconds": {
            "extract": round(ext_s, 2),
            "physarum": round((phys_guide.runtime_ms / 1000.0) if phys_guide is not None else 0.0, 2),
            "negotiate_and_widen": round(neg_s, 2),
            "emit_and_drc": round(emit_s, 2),
            "total": round(total_s, 2),
        },
        "drc": drc_receipt,
    }
    (out_dir / "route-summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(
        f"[route] DONE in {total_s:.1f}s | tracks={drc_receipt['emitted_tracks']} vias={drc_receipt['emitted_vias']} "
        f"len={summary['total_track_length_mm']}mm | DRC viol={drc_receipt['violations']} "
        f"opens={drc_receipt['unconnected']} parity={drc_receipt['schematic_parity']}",
        flush=True,
    )
    return summary
