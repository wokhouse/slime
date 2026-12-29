"""Fast vectorized 2D grid width-aware detour & pad-escape evaluator.

Pre-rasterizes static board outline, drills, and keepouts ONCE on CPU, then stamps
dynamic moved pads in < 0.5 ms and runs exact octilinear A* detours around obstacles.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import shapely as sh

from slime.config import DEFAULT_DETOUR_GRID_MM, DEFAULT_VIA_MM, NM
from slime.model import (
    BoardSpec,
    PadSpec,
    PartSpec,
    Pose,
    part_pad_xy_at,
    transformed_bounds,
    transformed_poly,
)

_BLOCKING_OBSTACLE_KINDS = frozenset({"drill", "rule", "service", "antenna", "cord", "cut", "flange"})
_SQRT2 = 1.4142135623730951
_OCT_DIFF = _SQRT2 - 1.0


@dataclass(frozen=True)
class BranchSpec:
    id: str
    net: str
    a: Tuple[str, str]  # (ref, pad_num)
    b: Tuple[str, str]  # (ref, pad_num)
    width_mm: float
    weight: float = 1.0
    front_only: bool = False


@dataclass(frozen=True)
class DetourResult:
    branch_id: str
    found: bool
    length_mm: float
    straight_mm: float
    straight_clear: bool
    detour_ratio: float
    path_mm: List[Tuple[float, float]]


class DetourRouter:
    """Fast CPU octilinear width-aware detour & escape checker."""

    def __init__(self, spec: BoardSpec, grid_mm: float = DEFAULT_DETOUR_GRID_MM):
        if isinstance(grid_mm, bool) or not isinstance(grid_mm, (int, float)) or not math.isfinite(grid_mm) or grid_mm <= 0:
            raise ValueError(f"grid_mm must be a positive finite number, got {grid_mm!r}")
        if spec.edge_poly is None or spec.edge_poly.is_empty:
            raise ValueError("spec.edge_poly must be non-empty")
        grid_nm = round(grid_mm * NM)
        if grid_nm <= 0:
            raise ValueError(f"grid_mm={grid_mm!r} rounds to 0 nm")

        self.spec = spec
        self.grid_mm = float(grid_mm)
        self.grid_nm = grid_nm
        xmin, ymin, xmax, ymax = spec.edge_poly.bounds
        self.x0 = math.floor(xmin / self.grid_nm) * self.grid_nm
        self.y0 = math.floor(ymin / self.grid_nm) * self.grid_nm
        self.nx = int(math.ceil((xmax - self.x0) / self.grid_nm)) + 1
        self.ny = int(math.ceil((ymax - self.y0) / self.grid_nm)) + 1

        # Precompute grid coordinates in nm
        xs = self.x0 + np.arange(self.nx, dtype=np.float64) * self.grid_nm
        ys = self.y0 + np.arange(self.ny, dtype=np.float64) * self.grid_nm
        gx, gy = np.meshgrid(xs, ys, indexing="xy")  # shape (ny, nx)

        # Static board interior mask (inset by 0.30 mm edge clearance; fallback if tiny board)
        inner = spec.edge_poly.buffer(-300_000)
        board_poly = inner if not inner.is_empty else spec.edge_poly
        inside = sh.contains_xy(board_poly, gx.ravel(), gy.ravel()).reshape(self.ny, self.nx)
        self.static_blocked = ~inside

        # Pre-stamp static drill / copper-blocking keepouts using local bbox slicing
        for ob in spec.obstacles:
            if ob.kind in _BLOCKING_OBSTACLE_KINDS and not ob.poly.is_empty:
                buf = ob.poly.buffer(max(ob.gap_nm, 200_000))
                if buf.is_empty:
                    continue
                bx0, by0, bx1, by1 = buf.bounds
                ix0 = max(0, int(math.floor((bx0 - self.x0) / self.grid_nm)))
                iy0 = max(0, int(math.floor((by0 - self.y0) / self.grid_nm)))
                ix1 = min(self.nx, int(math.ceil((bx1 - self.x0) / self.grid_nm)) + 1)
                iy1 = min(self.ny, int(math.ceil((by1 - self.y0) / self.grid_nm)) + 1)
                if ix0 < ix1 and iy0 < iy1:
                    sub_gx = gx[iy0:iy1, ix0:ix1]
                    sub_gy = gy[iy0:iy1, ix0:ix1]
                    self.static_blocked[iy0:iy1, ix0:ix1] |= sh.contains_xy(
                        buf, sub_gx.ravel(), sub_gy.ravel()
                    ).reshape(iy1 - iy0, ix1 - ix0)

        # Pad lookup + precomputed fixed pad bounds + movable pad metadata
        self.pad_lookup: Dict[Tuple[str, str], PadSpec] = {}
        self._fixed_pad_cache: List[Tuple[str, str, str, Tuple[float, float, float, float]]] = []
        self._movable_pad_specs: List[Tuple[str, PartSpec, List[Tuple[PadSpec, Tuple[float, float, float, float]]]]] = []
        for r, p in spec.parts.items():
            mov_pads: List[Tuple[PadSpec, Tuple[float, float, float, float]]] = []
            for pd in p.pads:
                self.pad_lookup.setdefault((r, pd.num), pd)
                if not pd.poly0.is_empty:
                    bnd = pd.poly0.bounds
                    if p.fixed:
                        self._fixed_pad_cache.append((r, pd.num, pd.net, bnd))
                    else:
                        mov_pads.append((pd, bnd))
            if not p.fixed and mov_pads:
                self._movable_pad_specs.append((r, p, mov_pads))

    def _xy_to_ij(self, x_nm: int, y_nm: int) -> Tuple[int, int]:
        ix = int(round((x_nm - self.x0) / self.grid_nm))
        iy = int(round((y_nm - self.y0) / self.grid_nm))
        return max(0, min(self.nx - 1, ix)), max(0, min(self.ny - 1, iy))

    def build_pad_cache(self, poses: Dict[str, Pose]) -> List[Tuple[str, str, str, Tuple[float, float, float, float]]]:
        """Fast bbox list of all flashed pads for a full pose map: (ref, pad_num, net, bounds)."""
        out = list(self._fixed_pad_cache)
        for r, part, pads_with_bnds in self._movable_pad_specs:
            pose = poses[r]
            px0, py0, pa0 = part.x0_nm, part.y0_nm, part.ang0_deg
            qx, qy, qa = pose.x_nm, pose.y_nm, pose.ang_deg
            for pd, bnd0 in pads_with_bnds:
                tb = transformed_bounds(bnd0, px0, py0, pa0, qx, qy, qa)
                if tb is None:
                    tb = transformed_poly(pd.poly0, px0, py0, pa0, qx, qy, qa).bounds
                out.append((r, pd.num, pd.net, tb))
        return out

    def route_branch(
        self,
        poses: Dict[str, Pose],
        branch: BranchSpec,
        pad_cache: Optional[List[Tuple[str, str, str, Tuple[float, float, float, float]]]] = None,
        window_margin_mm: float = 7.0,
    ) -> DetourResult:
        if (
            isinstance(window_margin_mm, bool)
            or not isinstance(window_margin_mm, (int, float))
            or not math.isfinite(window_margin_mm)
            or window_margin_mm < 0
        ):
            raise ValueError(f"window_margin_mm must be finite and >= 0, got {window_margin_mm!r}")
        pa = self.pad_lookup.get(branch.a)
        pb = self.pad_lookup.get(branch.b)
        if pa is None or pb is None:
            return DetourResult(branch.id, False, math.inf, math.inf, False, math.inf, [])
        ax, ay = part_pad_xy_at(self.spec.parts[branch.a[0]], pa, poses[branch.a[0]])
        bx, by = part_pad_xy_at(self.spec.parts[branch.b[0]], pb, poses[branch.b[0]])
        straight_mm = math.hypot(ax - bx, ay - by) / NM
        if pad_cache is None:
            pad_cache = self.build_pad_cache(poses)

        # Local bounding window first (slices ~60x60 instead of copying whole 400x400 board!)
        w_nm = round(window_margin_mm * NM)
        wx0, wy0 = self._xy_to_ij(min(ax, bx) - w_nm, min(ay, by) - w_nm)
        wx1, wy1 = self._xy_to_ij(max(ax, bx) + w_nm, max(ay, by) + w_nm)
        sub_nx = wx1 - wx0 + 1
        sub_ny = wy1 - wy0 + 1
        win_xmin = self.x0 + wx0 * self.grid_nm
        win_ymin = self.y0 + wy0 * self.grid_nm
        win_xmax = self.x0 + wx1 * self.grid_nm
        win_ymax = self.y0 + wy1 * self.grid_nm

        # Conservative half-width + clearance, quantized cleanly so tight QFN/SOT pin escapes stay passable
        inflate_nm = max(0, round((branch.width_mm / 2.0) * NM) + self.spec.copper_gap_nm - self.grid_nm // 2)
        static_win = self.static_blocked[wy0 : wy1 + 1, wx0 : wx1 + 1]
        grid_f = static_win.copy()
        a_bnd = b_bnd = None
        g_nm = self.grid_nm
        x0_g, y0_g = self.x0, self.y0
        br_a, br_b, br_net = branch.a, branch.b, branch.net
        for r, pnum, net, bnd in pad_cache:
            if (r, pnum) == br_a:
                a_bnd = bnd
                continue
            if (r, pnum) == br_b:
                b_bnd = bnd
                continue
            if net and net == br_net:
                continue
            if bnd[2] + inflate_nm < win_xmin or bnd[0] - inflate_nm > win_xmax or bnd[3] + inflate_nm < win_ymin or bnd[1] - inflate_nm > win_ymax:
                continue
            ix0 = max(0, int(math.floor((bnd[0] - inflate_nm - x0_g) / g_nm)) - wx0)
            ix1 = min(sub_nx - 1, int(math.ceil((bnd[2] + inflate_nm - x0_g) / g_nm)) - wx0)
            iy0 = max(0, int(math.floor((bnd[1] - inflate_nm - y0_g) / g_nm)) - wy0)
            iy1 = min(sub_ny - 1, int(math.ceil((bnd[3] + inflate_nm - y0_g) / g_nm)) - wy0)
            if ix0 <= ix1 and iy0 <= iy1:
                grid_f[iy0 : iy1 + 1, ix0 : ix1 + 1] = True

        # Unblock only the exact start and goal pad bounds and center cells so adjacent
        # fine-pitch foreign-net pads are never erased.
        si_g, sj_g = self._xy_to_ij(ax, ay)
        gi_g, gj_g = self._xy_to_ij(bx, by)
        si, sj = si_g - wx0, sj_g - wy0
        gi, gj = gi_g - wx0, gj_g - wy0
        for bnd in (a_bnd, b_bnd):
            if bnd is not None:
                ix0 = max(0, int(math.ceil((bnd[0] - x0_g) / g_nm)) - wx0)
                iy0 = max(0, int(math.ceil((bnd[1] - y0_g) / g_nm)) - wy0)
                ix1 = min(sub_nx - 1, int(math.floor((bnd[2] - x0_g) / g_nm)) - wx0)
                iy1 = min(sub_ny - 1, int(math.floor((bnd[3] - y0_g) / g_nm)) - wy0)
                if ix0 <= ix1 and iy0 <= iy1:
                    grid_f[iy0 : iy1 + 1, ix0 : ix1 + 1] = False
        grid_f[sj, si] = False
        grid_f[gj, gi] = False

        # Straight-line check via sampling on the local front inflated grid
        steps = max(2, int(math.ceil(straight_mm / (self.grid_mm * 0.5))))
        straight_clear = True
        for s in range(1, steps):
            t = s / steps
            ix_g, iy_g = self._xy_to_ij(round(ax + t * (bx - ax)), round(ay + t * (by - ay)))
            if grid_f[iy_g - wy0, ix_g - wx0]:
                straight_clear = False
                break

        # 2-layer octilinear A* with flat 1D Python lists (3-5x faster than 3D NumPy scalar indexing)
        neighbors = (
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, _SQRT2), (1, -1, _SQRT2), (-1, 1, _SQRT2), (-1, -1, _SQRT2),
        )
        via_cost_cells = DEFAULT_VIA_MM / self.grid_mm
        n_layers = 1 if branch.front_only else 2
        layer_stride = sub_ny * sub_nx
        total_nodes = n_layers * layer_stride

        inf = math.inf
        gscore = [inf] * total_nodes
        came = [-1] * total_nodes
        start_idx = sj * sub_nx + si
        goal_idx = gj * sub_nx + gi
        gscore[start_idx] = 0.0

        dx0, dy0 = abs(si - gi), abs(sj - gj)
        h0 = (dx0 if dx0 > dy0 else dy0) + _OCT_DIFF * (dy0 if dx0 > dy0 else dx0)
        pq: List[Tuple[float, float, int]] = [(h0, 0.0, start_idx)]
        found = False
        best_cost = inf
        visited = 0
        max_expand = 14_000
        grids = [grid_f.tolist()] if n_layers == 1 else [grid_f.tolist(), static_win.tolist()]
        heappop = heapq.heappop
        heappush = heapq.heappush

        while pq and visited < max_expand:
            _, gc, cur_idx = heappop(pq)
            if gc > gscore[cur_idx] + 1e-9:
                continue
            visited += 1
            if cur_idx == goal_idx:
                found = True
                best_cost = gc
                break
            if cur_idx < layer_stride:
                cl = 0
                rem = cur_idx
                base_off = 0
            else:
                cl = 1
                rem = cur_idx - layer_stride
                base_off = layer_stride
            cy, cx = divmod(rem, sub_nx)
            gcur = grids[cl]
            row_c = gcur[cy]
            for dx, dy, step_cost in neighbors:
                nx_ = cx + dx
                ny_ = cy + dy
                if nx_ < 0 or nx_ >= sub_nx or ny_ < 0 or ny_ >= sub_ny:
                    continue
                if gcur[ny_][nx_]:
                    continue
                if dx != 0 and dy != 0 and (row_c[nx_] or gcur[ny_][cx]):
                    continue
                n_idx = base_off + ny_ * sub_nx + nx_
                ng = gc + step_cost
                if ng + 1e-9 < gscore[n_idx]:
                    gscore[n_idx] = ng
                    came[n_idx] = cur_idx
                    adx = nx_ - gi
                    if adx < 0:
                        adx = -adx
                    ady = ny_ - gj
                    if ady < 0:
                        ady = -ady
                    hv = (adx if adx > ady else ady) + _OCT_DIFF * (ady if adx > ady else adx)
                    if cl == 1:
                        hv += via_cost_cells
                    heappush(pq, (ng + hv, ng, n_idx))
            # Via transition between Front and Back (only where both layers clear)
            if n_layers == 2 and not grids[0][cy][cx] and not grids[1][cy][cx]:
                nl = 1 - cl
                n_idx = (layer_stride if nl else 0) + rem
                ng = gc + via_cost_cells
                if ng + 1e-9 < gscore[n_idx]:
                    gscore[n_idx] = ng
                    came[n_idx] = cur_idx
                    adx = cx - gi
                    if adx < 0:
                        adx = -adx
                    ady = cy - gj
                    if ady < 0:
                        ady = -ady
                    hv = (adx if adx > ady else ady) + _OCT_DIFF * (ady if adx > ady else adx)
                    if nl == 1:
                        hv += via_cost_cells
                    heappush(pq, (ng + hv, ng, n_idx))

        if not found:
            return DetourResult(branch.id, False, math.inf, straight_mm, straight_clear, math.inf, [])

        path_cells: List[Tuple[int, int]] = []
        cur_i = goal_idx
        while cur_i >= 0:
            rem = cur_i if cur_i < layer_stride else (cur_i - layer_stride)
            py_i, px_i = divmod(rem, sub_nx)
            path_cells.append((px_i + wx0, py_i + wy0))
            cur_i = came[cur_i]
        path_cells.reverse()
        path_mm = [((x0_g + ix * g_nm) / NM, (y0_g + iy * g_nm) / NM) for ix, iy in path_cells]
        length_mm = max(straight_mm, best_cost * self.grid_mm)
        ratio = length_mm / max(straight_mm, 0.25)
        return DetourResult(branch.id, True, length_mm, straight_mm, straight_clear, ratio, path_mm)

    def evaluate_branches(
        self, poses: Dict[str, Pose], branches: List[BranchSpec]
    ) -> Dict[str, DetourResult]:
        if not branches:
            return {}
        cache = self.build_pad_cache(poses)
        return {b.id: self.route_branch(poses, b, pad_cache=cache) for b in branches}
