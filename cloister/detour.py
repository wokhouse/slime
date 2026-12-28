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

from cloister.model import NM, BoardSpec, Pose, part_pads_at, part_pad_xy_at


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

    def __init__(self, spec: BoardSpec, grid_mm: float = 0.25):
        self.spec = spec
        self.grid_mm = grid_mm
        self.grid_nm = round(grid_mm * NM)
        xmin, ymin, xmax, ymax = spec.edge_poly.bounds
        self.x0 = math.floor(xmin / self.grid_nm) * self.grid_nm
        self.y0 = math.floor(ymin / self.grid_nm) * self.grid_nm
        self.nx = int(math.ceil((xmax - self.x0) / self.grid_nm)) + 1
        self.ny = int(math.ceil((ymax - self.y0) / self.grid_nm)) + 1

        # Precompute grid coordinates in nm
        xs = self.x0 + np.arange(self.nx, dtype=np.float64) * self.grid_nm
        ys = self.y0 + np.arange(self.ny, dtype=np.float64) * self.grid_nm
        gx, gy = np.meshgrid(xs, ys, indexing="xy")  # shape (ny, nx)
        pts = sh.points(gx.ravel(), gy.ravel())

        # Static board interior mask (inset by 0.30 mm edge clearance)
        inner = spec.edge_poly.buffer(-300_000)
        inside = sh.contains_xy(inner, gx.ravel(), gy.ravel()).reshape(self.ny, self.nx)
        self.static_blocked = ~inside

        # Pre-stamp static drill / copper-blocking keepouts
        for ob in spec.obstacles:
            if ob.kind in ("drill", "antenna", "cord", "cut", "flange"):
                buf = ob.poly.buffer(max(ob.gap_nm, 200_000))
                hit = sh.contains_xy(buf, gx.ravel(), gy.ravel()).reshape(self.ny, self.nx)
                self.static_blocked |= hit

        # Pad lookup
        self.pad_lookup = {}
        for r, p in spec.parts.items():
            for pd in p.pads:
                self.pad_lookup.setdefault((r, pd.num), pd)

    def _xy_to_ij(self, x_nm: int, y_nm: int) -> Tuple[int, int]:
        ix = int(round((x_nm - self.x0) / self.grid_nm))
        iy = int(round((y_nm - self.y0) / self.grid_nm))
        return max(0, min(self.nx - 1, ix)), max(0, min(self.ny - 1, iy))

    def _stamp_rect(self, grid: np.ndarray, bounds_nm: Tuple[float, float, float, float], pad_nm: int):
        xmin, ymin, xmax, ymax = bounds_nm
        ix0 = max(0, int(math.floor((xmin - pad_nm - self.x0) / self.grid_nm)))
        ix1 = min(self.nx - 1, int(math.ceil((xmax + pad_nm - self.x0) / self.grid_nm)))
        iy0 = max(0, int(math.floor((ymin - pad_nm - self.y0) / self.grid_nm)))
        iy1 = min(self.ny - 1, int(math.ceil((ymax + pad_nm - self.y0) / self.grid_nm)))
        if ix0 <= ix1 and iy0 <= iy1:
            grid[iy0 : iy1 + 1, ix0 : ix1 + 1] = True

    def _clear_disk(self, grid: np.ndarray, cx_nm: int, cy_nm: int, rad_nm: int):
        ix0, iy0 = self._xy_to_ij(cx_nm - rad_nm, cy_nm - rad_nm)
        ix1, iy1 = self._xy_to_ij(cx_nm + rad_nm, cy_nm + rad_nm)
        grid[iy0 : iy1 + 1, ix0 : ix1 + 1] = False

    def build_pad_cache(self, poses: Dict[str, Pose]) -> List[Tuple[str, str, str, Tuple[float, float, float, float]]]:
        """Fast bbox list of all flashed pads for a full pose map: (ref, pad_num, net, bounds)."""
        out = []
        for r, part in self.spec.parts.items():
            pose = poses[r]
            for pd, _, _, pg in part_pads_at(part, pose):
                if not pg.is_empty:
                    out.append((r, pd.num, pd.net, pg.bounds))
        return out

    def route_branch(
        self,
        poses: Dict[str, Pose],
        branch: BranchSpec,
        pad_cache: Optional[List[Tuple[str, str, str, Tuple[float, float, float, float]]]] = None,
        window_margin_mm: float = 7.0,
    ) -> DetourResult:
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
        grid_f = self.static_blocked[wy0 : wy1 + 1, wx0 : wx1 + 1].copy()
        grid_b = self.static_blocked[wy0 : wy1 + 1, wx0 : wx1 + 1].copy()
        a_bnd = b_bnd = None
        for r, pnum, net, bnd in pad_cache:
            if (r, pnum) == branch.a:
                a_bnd = bnd
                continue
            if (r, pnum) == branch.b:
                b_bnd = bnd
                continue
            if net and net == branch.net:
                continue
            if bnd[2] + inflate_nm < win_xmin or bnd[0] - inflate_nm > win_xmax or bnd[3] + inflate_nm < win_ymin or bnd[1] - inflate_nm > win_ymax:
                continue
            ix0 = max(0, int(math.floor((bnd[0] - inflate_nm - self.x0) / self.grid_nm)) - wx0)
            ix1 = min(sub_nx - 1, int(math.ceil((bnd[2] + inflate_nm - self.x0) / self.grid_nm)) - wx0)
            iy0 = max(0, int(math.floor((bnd[1] - inflate_nm - self.y0) / self.grid_nm)) - wy0)
            iy1 = min(sub_ny - 1, int(math.ceil((bnd[3] + inflate_nm - self.y0) / self.grid_nm)) - wy0)
            if ix0 <= ix1 and iy0 <= iy1:
                grid_f[iy0 : iy1 + 1, ix0 : ix1 + 1] = True

        # Unblock start and goal pad polygons cleanly (plus immediate 1-cell escape around fine-pitch pads)
        si_g, sj_g = self._xy_to_ij(ax, ay)
        gi_g, gj_g = self._xy_to_ij(bx, by)
        si, sj = si_g - wx0, sj_g - wy0
        gi, gj = gi_g - wx0, gj_g - wy0
        rad_cells = max(1, int(round(round(0.22 * NM) / self.grid_nm)))
        for bnd, cx_l, cy_l in ((a_bnd, si, sj), (b_bnd, gi, gj)):
            if bnd is not None:
                ix0 = max(0, self._xy_to_ij(round(bnd[0]), round(bnd[1]))[0] - wx0)
                iy0 = max(0, self._xy_to_ij(round(bnd[0]), round(bnd[1]))[1] - wy0)
                ix1 = min(sub_nx - 1, self._xy_to_ij(round(bnd[2]), round(bnd[3]))[0] - wx0)
                iy1 = min(sub_ny - 1, self._xy_to_ij(round(bnd[2]), round(bnd[3]))[1] - wy0)
                if ix0 <= ix1 and iy0 <= iy1:
                    grid_f[iy0 : iy1 + 1, ix0 : ix1 + 1] = False
            grid_f[max(0, cy_l - rad_cells) : min(sub_ny, cy_l + rad_cells + 1), max(0, cx_l - rad_cells) : min(sub_nx, cx_l + rad_cells + 1)] = False
        grid_f[sj, si] = False
        grid_f[gj, gi] = False

        # Straight-line check via Bresenham sampling on the local front inflated grid
        steps = max(2, int(math.ceil(straight_mm / (self.grid_mm * 0.5))))
        straight_clear = True
        for s in range(1, steps):
            t = s / steps
            ix_g, iy_g = self._xy_to_ij(round(ax + t * (bx - ax)), round(ay + t * (by - ay)))
            if grid_f[iy_g - wy0, ix_g - wx0]:
                straight_clear = False
                break

        # 2-layer octilinear A* (layer 0 = Front, layer 1 = Back with via cost = 2.8 mm if not front_only)
        SQRT2 = 1.4142135623730951
        neighbors = (
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, SQRT2), (1, -1, SQRT2), (-1, 1, SQRT2), (-1, -1, SQRT2),
        )
        via_cost_cells = 2.8 / self.grid_mm
        n_layers = 1 if branch.front_only else 2

        gscore = np.full((n_layers, sub_ny, sub_nx), np.inf, dtype=np.float64)
        gscore[0, sj, si] = 0.0
        came: Dict[Tuple[int, int, int], Tuple[int, int, int]] = {}
        dx0, dy0 = abs(si - gi), abs(sj - gj)
        h0 = max(dx0, dy0) + (SQRT2 - 1.0) * min(dx0, dy0)
        pq: List[Tuple[float, float, int, int, int]] = [(h0, 0.0, 0, si, sj)]
        found = False
        best_cost = math.inf
        visited = 0
        max_expand = 14_000
        grids = [grid_f.tolist(), grid_b.tolist()]

        while pq and visited < max_expand:
            _, gc, cl, cx, cy = heapq.heappop(pq)
            if gc > gscore[cl, cy, cx] + 1e-9:
                continue
            visited += 1
            if cl == 0 and cx == gi and cy == gj:
                found = True
                best_cost = gc
                break
            gcur = grids[cl]
            row_c = gcur[cy]
            for dx, dy, step_cost in neighbors:
                nx_, ny_ = cx + dx, cy + dy
                if nx_ < 0 or nx_ >= sub_nx or ny_ < 0 or ny_ >= sub_ny:
                    continue
                if gcur[ny_][nx_]:
                    continue
                if dx != 0 and dy != 0 and row_c[nx_] and gcur[ny_][cx]:
                    continue
                ng = gc + step_cost
                if ng + 1e-9 < gscore[cl, ny_, nx_]:
                    gscore[cl, ny_, nx_] = ng
                    came[(cl, nx_, ny_)] = (cl, cx, cy)
                    adx = abs(nx_ - gi)
                    ady = abs(ny_ - gj)
                    hv = (adx if adx > ady else ady) + 0.4142135623730951 * (ady if adx > ady else adx)
                    if cl == 1:
                        hv += via_cost_cells
                    heapq.heappush(pq, (ng + hv, ng, cl, nx_, ny_))
            # Via transition between Front and Back (only where both layers clear)
            if n_layers == 2:
                nl = 1 - cl
                if not grids[0][cy][cx] and not grids[1][cy][cx]:
                    ng = gc + via_cost_cells
                    if ng + 1e-9 < gscore[nl, cy, cx]:
                        gscore[nl, cy, cx] = ng
                        came[(nl, cx, cy)] = (cl, cx, cy)
                        adx = abs(cx - gi)
                        ady = abs(cy - gj)
                        hv = (adx if adx > ady else ady) + 0.4142135623730951 * (ady if adx > ady else adx)
                        if nl == 1:
                            hv += via_cost_cells
                        heapq.heappush(pq, (ng + hv, ng, nl, cx, cy))

        if not found:
            return DetourResult(branch.id, False, math.inf, straight_mm, straight_clear, math.inf, [])

        path_cells = [(gi + wx0, gj + wy0)]
        cur = (0, gi, gj)
        while cur in came:
            cur = came[cur]
            path_cells.append((cur[1] + wx0, cur[2] + wy0))
        path_cells.reverse()
        path_mm = [((self.x0 + ix * self.grid_nm) / NM, (self.y0 + iy * self.grid_nm) / NM) for ix, iy in path_cells]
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
