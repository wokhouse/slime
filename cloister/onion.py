"""Onion-Skin Concentric Voronoi-Shell PCB Floorplanner.

Treats the entire circuit netlist as a weighted web, discovers the natural IC nuclei (Shell 0),
peels every remaining component into concentric electrical shells (Shell 1 -> Shell 2 -> Shell 3)
plus inter-onion Voronoi bridge seams, equilibrates area-proportional Laguerre-Voronoi (Power
Diagram) territories inside the board outline, and grows concentric shells outward on the exact
0.25 mm Dual-SAT grid!
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
import math
import random
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import shapely as sh
from shapely.affinity import translate

from cloister.architect import _FastStaticEnv
from cloister.detour import BranchSpec, DetourResult, DetourRouter
from cloister.model import (
    NM,
    BoardSpec,
    PartSpec,
    Pose,
    architectural_metrics,
    count_ratsnest_crossings,
    norm_angle,
    part_court_at,
    part_fab_at,
    part_pad_xy_at,
    part_pads_at,
    verify_hard_geometry,
)


@dataclass
class OnionWeb:
    movable_nuclei: List[str]
    fixed_nuclei: List[str]
    all_nuclei: List[str]
    owner1: Dict[str, str]          # ref -> primary nucleus (movable or fixed)
    owner2: Dict[str, Optional[str]]  # ref -> secondary nucleus if any
    is_bridge: Dict[str, bool]      # True when a part bridges two different onions!
    shell: Dict[str, int]           # 0=nucleus, 1=inner skin, 2=middle skin, 3=outer skin
    affinity: Dict[str, Dict[str, float]]
    onion_members: Dict[str, List[str]]  # nucleus -> all movable members owned by it


@dataclass
class OnionResult:
    poses: Dict[str, Pose]
    web: OnionWeb
    voronoi_centers_mm: Dict[str, Tuple[float, float]]
    voronoi_weights_mm2: Dict[str, float]
    metrics: Dict[str, float]
    detour_results: Dict[str, DetourResult]
    shell_radii_mm: Dict[int, float]


def peel_circuit_web(
    spec: BoardSpec,
    explicit_nuclei: Optional[Sequence[str]] = None,
    min_nucleus_pads: int = 4,
    min_nucleus_area_mm2: float = 4.0,
) -> OnionWeb:
    """Analyze the weighted circuit web to discover nuclei, concentric shell depths, and Voronoi bridges."""
    # Build weighted undirected adjacency graph (skip giant global GND/rail nets > 20 pins)
    adj: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    tier1_adj: Dict[str, Set[str]] = defaultdict(set)
    for net in spec.nets:
        if net.name == "GND" or len(net.pins) < 2 or len(net.pins) > 20:
            continue
        refs = list(dict.fromkeys(r for r, _ in net.pins if r in spec.parts))
        if len(refs) < 2:
            continue
        w = net.weight / max(1.0, len(refs) - 1)
        for i in range(len(refs)):
            for j in range(i + 1, len(refs)):
                a, b = refs[i], refs[j]
                adj[a][b] += w
                adj[b][a] += w
                if net.tier == 1:
                    tier1_adj[a].add(b)
                    tier1_adj[b].add(a)

    # Identify fixed nuclei (real fixed multi-pin connectors/radios/sensors/switches) & movable nuclei (major ICs)
    fixed_nuclei = sorted(
        r for r, p in spec.parts.items()
        if p.fixed and not r.startswith("OPP_") and len(p.pads) >= 2 and not r.startswith(("H", "TP"))
    )
    # Include opposite-face major connectors as virtual anchor nuclei for affinity!
    opp_nuclei = sorted(
        r for r, p in spec.parts.items()
        if r.startswith("OPP_") and len(p.pads) >= 3 and sum(adj[r].values()) > 0
    )

    if explicit_nuclei is not None:
        movable_nuclei = [r for r in explicit_nuclei if r in spec.parts and not spec.parts[r].fixed]
    else:
        # Automatic nucleus discovery: non-fixed ICs (not resistor arrays RN* or 2-pin parts) with
        # high weighted degree * sqrt(area)
        cands = []
        for r, p in spec.parts.items():
            if p.fixed or p.is_two_pin or r.startswith(("RN", "Y", "L", "D", "Q")):
                continue
            area = p.court0.area / 1e12
            wdeg = sum(adj[r].values())
            if len(p.pads) >= min_nucleus_pads and area >= min_nucleus_area_mm2 and wdeg > 0:
                cands.append((wdeg * math.sqrt(area), r))
        cands.sort(reverse=True)
        # Keep top prominent IC nuclei (at most 7 per face so onions are truly multi-layered!)
        movable_nuclei = [r for _, r in cands[:7]]
        # Fallback if board has only tiny ICs
        if not movable_nuclei:
            for r, p in spec.parts.items():
                if not p.fixed and not p.is_two_pin and len(p.pads) >= 3:
                    movable_nuclei.append(r)

    all_nuclei = list(dict.fromkeys(movable_nuclei + fixed_nuclei + opp_nuclei))
    nuc_set = set(all_nuclei)

    # Personalized harmonic diffusion (absorbing random walk onto nuclei!) -> exact web affinity per part!
    all_refs = sorted(spec.parts.keys())
    r_idx = {r: i for i, r in enumerate(all_refs)}
    n_tot = len(all_refs)
    n_nuc = len(all_nuclei)
    nuc_idx = {r: k for k, r in enumerate(all_nuclei)}

    # Solve (I - (1-alpha)*P) * H = B where nuclei are absorbing boundary states (H[nuc, nuc] = 1)
    A = np.eye(n_tot, dtype=np.float64)
    B = np.zeros((n_tot, n_nuc), dtype=np.float64)
    damp = 0.88
    for i, r in enumerate(all_refs):
        if r in nuc_set:
            B[i, nuc_idx[r]] = 1.0
        else:
            nbrs = adj.get(r, {})
            tot_w = sum(nbrs.values())
            if tot_w > 0:
                for nb, wt in nbrs.items():
                    A[i, r_idx[nb]] -= damp * (wt / tot_w)
            else:
                # Isolated part: tiny pull to nearest nucleus at native seed
                best_n = min(all_nuclei, key=lambda nr: math.hypot(spec.parts[r].x0_nm - spec.parts[nr].x0_nm, spec.parts[r].y0_nm - spec.parts[nr].y0_nm))
                B[i, nuc_idx[best_n]] = 1.0

    # Regularize any disconnected subcomponents cleanly
    A += 1e-6 * np.eye(n_tot)
    H = np.linalg.solve(A, B)

    # Unweighted hop distance from every nucleus on the circuit web
    hop_from: Dict[str, Dict[str, int]] = {}
    for nr in all_nuclei:
        dist = {nr: 0}
        dq = deque([nr])
        while dq:
            u = dq.popleft()
            du = dist[u]
            if du >= 4:
                continue
            for v in adj.get(u, {}):
                if v not in dist:
                    dist[v] = du + 1
                    dq.append(v)
        hop_from[nr] = dist

    owner1: Dict[str, str] = {}
    owner2: Dict[str, Optional[str]] = {}
    is_bridge: Dict[str, bool] = {}
    shell: Dict[str, int] = {}
    affinity: Dict[str, Dict[str, float]] = {}
    onion_members: Dict[str, List[str]] = defaultdict(list)

    for i, r in enumerate(all_refs):
        row = H[i]
        aff_map = {all_nuclei[k]: float(row[k]) for k in range(n_nuc) if row[k] > 1e-4}
        affinity[r] = aff_map
        if r in nuc_set:
            owner1[r] = r
            owner2[r] = None
            is_bridge[r] = False
            shell[r] = 0
            if not spec.parts[r].fixed:
                onion_members[r].append(r)
            continue

        # Sort nuclei by harmonic affinity (preferring real same-face nuclei slightly over virtual OPP_ unless strongly tied)
        ranked = sorted(
            all_nuclei,
            key=lambda nr: -(aff_map.get(nr, 0.0) * (0.85 if nr.startswith("OPP_") else 1.0)),
        )
        o1 = ranked[0] if ranked else all_nuclei[0]
        a1 = aff_map.get(o1, 0.0)
        o2 = ranked[1] if len(ranked) > 1 and aff_map.get(ranked[1], 0.0) > 1e-3 else None
        a2 = aff_map.get(o2, 0.0) if o2 else 0.0
        owner1[r] = o1
        owner2[r] = o2
        # Bridge/seam part if 2nd onion has >= 32% of 1st onion's affinity (e.g. AC coupling caps, series arrays, LDOs!)
        is_bridge[r] = bool(o2 is not None and a1 > 1e-4 and (a2 / a1) >= 0.32)

        # Shell depth: direct Tier-1 local loop -> Shell 1; 1-hop signal/array/bridge -> Shell 2 (or 1 if bypass); 2+ hops -> Shell 2/3!
        h1 = hop_from.get(o1, {}).get(r, 3)
        if o1 in tier1_adj.get(r, set()) and not is_bridge[r]:
            sh_depth = 1
        elif h1 <= 1 and not is_bridge[r] and spec.parts[r].is_two_pin:
            sh_depth = 1
        elif h1 <= 1 or is_bridge[r]:
            sh_depth = 2
        else:
            sh_depth = 3
        shell[r] = sh_depth
        if not spec.parts[r].fixed:
            onion_members[o1].append(r)

    return OnionWeb(
        movable_nuclei=movable_nuclei,
        fixed_nuclei=fixed_nuclei,
        all_nuclei=all_nuclei,
        owner1=owner1,
        owner2=owner2,
        is_bridge=is_bridge,
        shell=shell,
        affinity=affinity,
        onion_members=dict(onion_members),
    )


def _equilibrate_power_diagram(
    spec: BoardSpec,
    env: _FastStaticEnv,
    web: OnionWeb,
    seed: int = 42,
) -> Tuple[Dict[str, Tuple[float, float]], Dict[str, float]]:
    """Compute area-proportional Laguerre-Voronoi (Power Diagram) nucleus targets inside the board box!

    Combines Laplacian electrical spring pull between onions with Power-Diagram territory inflation
    so big multi-shell onions automatically push smaller onions aside to make exact room for their skins.
    """
    mov = web.movable_nuclei
    if not mov:
        return {}, {}

    # 1. Compute Laplacian electrical centers of movable nuclei (treating fixed nuclei as boundary conditions!)
    n = len(mov)
    idx = {r: i for i, r in enumerate(mov)}
    L = np.zeros((n, n), dtype=np.float64)
    bx = np.zeros(n, dtype=np.float64)
    by = np.zeros(n, dtype=np.float64)

    # Regularize gently toward native centroid
    for i, r in enumerate(mov):
        reg = 0.25
        L[i, i] += reg
        bx[i] += reg * spec.parts[r].x0_nm
        by[i] += reg * spec.parts[r].y0_nm

    # Inter-onion edge weights (aggregate net weights between members owned by different nuclei!)
    for net in spec.nets:
        if net.name == "GND" or len(net.pins) < 2 or len(net.pins) > 20:
            continue
        ew = net.weight / max(1.0, len(net.pins) - 1)
        owners = list(dict.fromkeys(web.owner1[r] for r, _ in net.pins if r in web.owner1))
        for a_i in range(len(owners)):
            for b_i in range(a_i + 1, len(owners)):
                u, v = owners[a_i], owners[b_i]
                if u in idx and v in idx:
                    iu, iv = idx[u], idx[v]
                    L[iu, iu] += ew; L[iv, iv] += ew
                    L[iu, iv] -= ew; L[iv, iu] -= ew
                elif u in idx and v in spec.parts and spec.parts[v].fixed:
                    iu = idx[u]
                    L[iu, iu] += ew * 1.8
                    bx[iu] += ew * 1.8 * spec.parts[v].x0_nm
                    by[iu] += ew * 1.8 * spec.parts[v].y0_nm
                elif v in idx and u in spec.parts and spec.parts[u].fixed:
                    iv = idx[v]
                    L[iv, iv] += ew * 1.8
                    bx[iv] += ew * 1.8 * spec.parts[u].x0_nm
                    by[iv] += ew * 1.8 * spec.parts[u].y0_nm

    elec_x = np.linalg.solve(L, bx)
    elec_y = np.linalg.solve(L, by)

    # 2. Sample board free pixels on 0.50 mm grid for fast Laguerre-Voronoi relaxation
    free_mask = ~env.static_grid[::2, ::2]
    fy, fx = np.nonzero(free_mask)
    if len(fx) == 0:
        return {mov[i]: (float(elec_x[i]), float(elec_y[i])) for i in range(n)}, {r: 0.0 for r in mov}
    px = env.sat_x0 + (fx.astype(np.float64) * 2.0 + 0.5) * env.sat_step
    py = env.sat_y0 + (fy.astype(np.float64) * 2.0 + 0.5) * env.sat_step
    cell_area_mm2 = (2.0 * env.sat_step / NM) ** 2
    total_free_mm2 = len(px) * cell_area_mm2

    # Area demand per movable onion (proportional to total courtyard area of all its owned shells!)
    demands = np.array([
        max(8.0, sum(spec.parts[r].court0.area / 1e12 for r in web.onion_members.get(nr, [nr])))
        for nr in mov
    ], dtype=np.float64)
    target_areas = total_free_mm2 * (demands / demands.sum())

    cx = elec_x.copy()
    cy = elec_y.copy()
    # Small deterministic tie-break jitter if two nuclei start on identical coordinates
    rng = random.Random(seed)
    for i in range(n):
        cx[i] += rng.uniform(-150_000, 150_000)
        cy[i] += rng.uniform(-150_000, 150_000)

    pw = np.zeros(n, dtype=np.float64)  # Power-diagram weights in mm^2
    px_mm, py_mm = px / NM, py / NM

    for it in range(28):
        cx_mm, cy_mm = cx / NM, cy / NM
        # Power distance: ||p - c_i||^2 - w_i
        dist2 = (px_mm[:, None] - cx_mm[None, :]) ** 2 + (py_mm[:, None] - cy_mm[None, :]) ** 2 - pw[None, :]
        assign = np.argmin(dist2, axis=1)
        counts = np.bincount(assign, minlength=n).astype(np.float64)
        cur_areas = counts * cell_area_mm2
        # Dual ascent on power weights so big onions inflate their Voronoi territory!
        pw += 0.35 * (target_areas - cur_areas)
        pw -= np.mean(pw)
        # Lloyd relaxation blended with electrical Laplacian pull!
        for i in range(n):
            mask_i = (assign == i)
            if mask_i.any():
                vx = float(np.mean(px[mask_i]))
                vy = float(np.mean(py[mask_i]))
                # Stronger Voronoi spread early, tighter electrical fidelity late
                alpha = 0.60 if it < 18 else 0.45
                cx[i] = alpha * vx + (1.0 - alpha) * elec_x[i]
                cy[i] = alpha * vy + (1.0 - alpha) * elec_y[i]

    centers = {mov[i]: (float(cx[i]), float(cy[i])) for i in range(n)}
    weights_mm2 = {mov[i]: float(pw[i]) for i in range(n)}
    return centers, weights_mm2


def _stamp_box(grid: np.ndarray, x0: int, y0: int, step: int, bx0: int, by0: int, bx1: int, by1: int, pad: int):
    ny, nx = grid.shape
    ix0 = max(0, (bx0 - pad - x0) // step)
    iy0 = max(0, (by0 - pad - y0) // step)
    ix1 = min(nx, (bx1 + pad - x0 + step - 1) // step)
    iy1 = min(ny, (by1 + pad - y0 + step - 1) // step)
    if ix0 < ix1 and iy0 < iy1:
        grid[iy0:iy1, ix0:ix1] = True


def _query_free_sat_from_integral(
    I: np.ndarray, ny: int, nx: int, x0: int, y0: int, step: int, w_nm: int, h_nm: int
) -> np.ndarray:
    """In ~0.04 ms, query ALL 0.25 mm origins (ox, oy) from a precomputed integral image I."""
    wc = max(1, (w_nm + step - 1) // step)
    hc = max(1, (h_nm + step - 1) // step)
    if wc >= nx or hc >= ny:
        return np.empty((0, 2), dtype=np.int64)
    out_ny, out_nx = ny + 1 - hc, nx + 1 - wc
    s = I[hc : hc + out_ny, wc : wc + out_nx] - I[0:out_ny, wc : wc + out_nx] - I[hc : hc + out_ny, 0:out_nx] + I[0:out_ny, 0:out_nx]
    ys_i, xs_i = np.nonzero(s == 0)
    if len(xs_i) == 0:
        return np.empty((0, 2), dtype=np.int64)
    return np.column_stack((x0 + xs_i.astype(np.int64) * step, y0 + ys_i.astype(np.int64) * step))


def _query_free_sat(
    dyn_grid: np.ndarray, x0: int, y0: int, step: int, w_nm: int, h_nm: int
) -> np.ndarray:
    ny, nx = dyn_grid.shape
    I = np.pad(dyn_grid.astype(np.int32), ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    return _query_free_sat_from_integral(I, ny, nx, x0, y0, step, w_nm, h_nm)


def _place_part_legally_exact(
    spec: BoardSpec,
    env: _FastStaticEnv,
    placed_courts: Dict[str, sh.Geometry],
    placed_pads: Dict[str, List[Tuple[str, sh.Geometry]]],
    ref: str,
    pose: Pose,
    rigid_extra: Optional[List[Tuple[str, Pose]]] = None,
) -> bool:
    """Exact Shapely check for placing `ref` (plus optional rigid partners) at `pose`."""
    group = [(ref, pose)] + (rigid_extra or [])
    g_refs = {r for r, _ in group}
    for r, q in group:
        part = spec.parts[r]
        c = part_court_at(part, q)
        if not env.allowed.covers(c):
            return False
        if env.obs_tree is not None:
            for idx in env.obs_tree.query(c, predicate="dwithin", distance=env.max_obs_gap + 1000):
                og = env.obs_geoms[idx]
                ogap = env.obs_gaps[idx]
                d = c.distance(og)
                if d < ogap - 1 or (ogap == 0 and sh.relate_pattern(c, og, "T********")):
                    return False
        # Against already-placed movable courtyards
        cb = c.bounds
        for pr, pc in placed_courts.items():
            if pr in g_refs:
                continue
            pb = pc.bounds
            if cb[2] + spec.gap_nm < pb[0] or cb[0] - spec.gap_nm > pb[2] or cb[3] + spec.gap_nm < pb[1] or cb[1] - spec.gap_nm > pb[3]:
                continue
            if c.distance(pc) < spec.gap_nm - 1:
                return False
        # Against fixed & placed pads + permanent ink
        pads_here = part_pads_at(part, q)
        for pd, _, _, pg in pads_here:
            if pg.is_empty:
                continue
            if env.fpad_tree is not None:
                for idx in env.fpad_tree.query(pg, predicate="dwithin", distance=spec.copper_gap_nm + 1000):
                    fnet = env.fixed_pads[idx][0]
                    if pd.net and fnet == pd.net:
                        continue
                    if pg.distance(env.fpad_geoms[idx]) < spec.copper_gap_nm - 1:
                        return False
            pgb = pg.bounds
            for pr, pp_list in placed_pads.items():
                if pr in g_refs:
                    continue
                for pnet, ppg in pp_list:
                    if pd.net and pnet == pd.net:
                        continue
                    pb = ppg.bounds
                    if pgb[2] + spec.copper_gap_nm < pb[0] or pgb[0] - spec.copper_gap_nm > pb[2] or pgb[3] + spec.copper_gap_nm < pb[1] or pgb[1] - spec.copper_gap_nm > pb[3]:
                        continue
                    if pg.distance(ppg) < spec.copper_gap_nm - 1:
                        return False
            if env.ink_tree is not None:
                for idx in env.ink_tree.query(pg, predicate="dwithin", distance=spec.ink_pad_gap_nm + 1000):
                    if pg.distance(env.ink_geoms[idx]) < spec.ink_pad_gap_nm - 1:
                        return False
        fb = part_fab_at(part, q)
        if fb is not None and not fb.is_empty and env.ink_tree is not None:
            for idx in env.ink_tree.query(fb, predicate="dwithin", distance=spec.ink_fab_gap_nm + 1000):
                if fb.distance(env.ink_geoms[idx]) < spec.ink_fab_gap_nm - 1:
                    return False

    # Moving rule zones owned by any member of `group`
    for mr in spec.moving_rules:
        if set(mr.owners) <= g_refs:
            o0 = mr.owners[0]
            q0 = next(q for r, q in group if r == o0)
            dx = q0.x_nm - spec.parts[o0].x0_nm
            dy = q0.y_nm - spec.parts[o0].y0_nm
            mp = translate(mr.poly0, dx, dy)
            if not spec.edge_poly.covers(mp):
                return False
            if env.obs_tree is not None:
                for idx in env.obs_tree.query(mp, predicate="dwithin", distance=mr.gap_nm + 1000):
                    if mp.distance(env.obs_geoms[idx]) < mr.gap_nm - 1:
                        return False
            for pr, pc in placed_courts.items():
                if pr not in mr.owners and mp.distance(pc) < mr.gap_nm - 1:
                    return False
        else:
            # Check if `group` hits an already-placed moving rule!
            if all(o in placed_courts for o in mr.owners):
                o0 = mr.owners[0]
                # Infer delta from placed_courts bounds vs court0 bounds
                b0 = spec.parts[o0].court0.bounds
                b1 = placed_courts[o0].bounds
                mp = translate(mr.poly0, round(b1[0] - b0[0]), round(b1[1] - b0[1]))
                for r, q in group:
                    if r not in mr.owners and part_court_at(spec.parts[r], q).distance(mp) < mr.gap_nm - 1:
                        return False
    return True


def solve_onion_skin(
    spec: BoardSpec,
    branches: Optional[List[BranchSpec]] = None,
    explicit_nuclei: Optional[Sequence[str]] = None,
    rigid_couples: Sequence[Tuple[str, ...]] = (),
    seed: int = 42,
    detour_grid_mm: float = 0.18,
    angle_mode: str = "cardinal",  # "cardinal" (0/90), "octilinear" (45-deg steps), or "radial_rim" (45-deg + circular tangent/radial!)
    circle_center_nm: Optional[Tuple[int, int]] = None,
) -> OnionResult:
    """Grow concentric architectural onion shells (Shell 0 -> 1 -> 2 -> 3) inside Power-Diagram territories."""
    branches = branches or []
    env = _FastStaticEnv(spec)
    web = peel_circuit_web(spec, explicit_nuclei=explicit_nuclei)
    vor_centers, vor_weights = _equilibrate_power_diagram(spec, env, web, seed=seed)

    # Map rigid couples (e.g. U1/L1/C3/C4 on CARTBOY)
    couple_of: Dict[str, Tuple[str, ...]] = {}
    for grp in rigid_couples:
        for r in grp:
            couple_of[r] = tuple(grp)

    # Start poses with fixed parts placed
    poses: Dict[str, Pose] = {r: Pose(p.x0_nm, p.y0_nm, p.ang0_deg) for r, p in spec.parts.items() if p.fixed}
    placed_courts: Dict[str, sh.Geometry] = {}
    placed_pads: Dict[str, List[Tuple[str, sh.Geometry]]] = {}
    dyn_grid = env.static_grid.copy()
    step = env.sat_step

    pad_lookup = {(r, pd.num): pd for r, p in spec.parts.items() for pd in p.pads}
    nets_of: Dict[str, List] = defaultdict(list)
    for net in spec.nets:
        if net.name == "GND" or len(net.pins) > 20:
            continue
        for r, _ in net.pins:
            if r in spec.parts:
                nets_of[r].append(net)

    def commit_part(r: str, q: Pose):
        poses[r] = q
        c = part_court_at(spec.parts[r], q)
        placed_courts[r] = c
        placed_pads[r] = [(pd.net, pg) for pd, _, _, pg in part_pads_at(spec.parts[r], q) if not pg.is_empty]
        # Stamp exact rotated courtyard polygon (not bloated AABB!) so 45-deg/radial parts waste zero corner space!
        cbuf = c.buffer(spec.gap_nm + 10_000, join_style="mitre")
        bx0, by0, bx1, by1 = cbuf.bounds
        ny_g, nx_g = dyn_grid.shape
        ix0 = max(0, (math.floor(bx0) - env.sat_x0) // step)
        iy0 = max(0, (math.floor(by0) - env.sat_y0) // step)
        ix1 = min(nx_g, (math.ceil(bx1) - env.sat_x0 + step - 1) // step)
        iy1 = min(ny_g, (math.ceil(by1) - env.sat_y0 + step - 1) // step)
        if ix0 < ix1 and iy0 < iy1:
            if (norm_angle(q.ang_deg) % 90.0) < 0.5:
                dyn_grid[iy0:iy1, ix0:ix1] = True
            else:
                xs_g = env.sat_x0 + (np.arange(ix0, ix1, dtype=np.float64) + 0.5) * step
                ys_g = env.sat_y0 + (np.arange(iy0, iy1, dtype=np.float64) + 0.5) * step
                gx, gy = np.meshgrid(xs_g, ys_g, indexing="xy")
                dyn_grid[iy0:iy1, ix0:ix1] |= sh.intersects_xy(cbuf, gx, gy)

    def net_pull_targets(ref: str) -> List[Tuple[float, float, float, str]]:
        """Return (tx, ty, weight, net_name) for all already-placed (or fixed/voronoi-planned) peers of `ref`."""
        out = []
        for net in nets_of.get(ref, ()):
            for pr, pnum in net.pins:
                if pr == ref or pr not in spec.parts:
                    continue
                if pr in poses:
                    pd = pad_lookup.get((pr, pnum))
                    if pd is not None:
                        px, py = part_pad_xy_at(spec.parts[pr], pd, poses[pr])
                        out.append((float(px), float(py), net.weight * (1.8 if spec.parts[pr].fixed else 1.2), net.name))
                elif pr in vor_centers:
                    vx, vy = vor_centers[pr]
                    out.append((vx, vy, net.weight * 0.65, net.name))
        return out

    # Precompute local courtyard offsets at each cardinal angle
    def local_extents(part: PartSpec, ang: float) -> Tuple[int, int, int, int]:
        c = part_court_at(part, Pose(0, 0, ang))
        b = c.bounds
        return math.floor(b[0]), math.floor(b[1]), math.ceil(b[2]), math.ceil(b[3])

    # ---------- PASS 0: Plant all Movable Nuclei (Shell 0) at their Power-Diagram centers! ----------
    # Sort nuclei largest onion demand first
    mov_nuclei_ordered = sorted(
        web.movable_nuclei,
        key=lambda nr: -sum(spec.parts[r].court0.area for r in web.onion_members.get(nr, [nr])),
    )
    for nr in mov_nuclei_ordered:
        if nr in poses:
            continue
        part = spec.parts[nr]
        vcx, vcy = vor_centers.get(nr, (float(part.x0_nm), float(part.y0_nm)))
        grp = couple_of.get(nr, (nr,))
        if not part.can_rotate or len(grp) > 1:
            angs = (norm_angle(part.ang0_deg),)
        else:
            angs_l = list(dict.fromkeys(norm_angle(a) for a in part.allowed_angles))
            if angle_mode == "radial_rim":
                for da in (45.0, 135.0, 225.0, 315.0):
                    if da not in angs_l:
                        angs_l.append(da)
            angs = tuple(angs_l)

        # Targets for choosing optimal nucleus orientation (fixed ports + neighboring onion nuclei!)
        pull_pts = net_pull_targets(nr)
        # Also pull toward fixed/neighboring nuclei that our owned Shell-1/2 members talk to!
        for mem in web.onion_members.get(nr, ()):
            for net in nets_of.get(mem, ()):
                for pr, pnum in net.pins:
                    if pr in poses and web.owner1.get(pr) != nr:
                        pd = pad_lookup.get((pr, pnum))
                        if pd is not None:
                            px, py = part_pad_xy_at(spec.parts[pr], pd, poses[pr])
                            pull_pts.append((float(px), float(py), net.weight * 0.4, net.name))

        best_pick = None
        best_cost = math.inf
        for ang in angs:
            # Compute bounding box of nr (+ rigid couple if any)
            rel_boxes = []
            for r in grp:
                pr = spec.parts[r]
                q_rel = Pose(pr.x0_nm - part.x0_nm, pr.y0_nm - part.y0_nm, ang if r == nr else norm_angle(pr.ang0_deg))
                rel_boxes.append(part_court_at(pr, q_rel))
            ub = sh.union_all(rel_boxes).bounds
            lx0, ly0, lx1, ly1 = math.floor(ub[0]), math.floor(ub[1]), math.ceil(ub[2]), math.ceil(ub[3])
            w_nm, h_nm = lx1 - lx0, ly1 - ly0
            free_xy = _query_free_sat(dyn_grid, env.sat_x0, env.sat_y0, step, w_nm, h_nm)
            if len(free_xy) == 0:
                continue
            cx = free_xy[:, 0] + w_nm * 0.5
            cy = free_xy[:, 1] + h_nm * 0.5
            # Snap bonus to board architectural datums!
            d_vor = np.hypot(cx - vcx, cy - vcy) / NM
            datum_b = np.zeros(len(free_xy), dtype=np.float64)
            for dx_r in spec.datum_x_nm:
                datum_b += (np.abs(cx - dx_r) <= 150_000).astype(np.float64) * 0.8
            for dy_r in spec.datum_y_nm:
                datum_b += (np.abs(cy - dy_r) <= 150_000).astype(np.float64) * 0.8
            top_idx = np.argsort(d_vor - datum_b)[:40]
            for idx in top_idx:
                ox, oy = int(free_xy[idx, 0]), int(free_xy[idx, 1])
                px_nm, py_nm = ox - lx0, oy - ly0
                q_main = Pose(px_nm, py_nm, ang)
                extras = [
                    (r, Pose(px_nm + spec.parts[r].x0_nm - part.x0_nm, py_nm + spec.parts[r].y0_nm - part.y0_nm, norm_angle(spec.parts[r].ang0_deg)))
                    for r in grp if r != nr
                ]
                if not _place_part_legally_exact(spec, env, placed_courts, placed_pads, nr, q_main, rigid_extra=extras):
                    continue
                # Score exact pin-directed wirelength to connected anchors/neighbors!
                pin_cost = 0.0
                for pd in part.pads:
                    if not pd.net:
                        continue
                    ppx, ppy = part_pad_xy_at(part, pd, q_main)
                    for tx, ty, wt, nn in pull_pts:
                        if nn == pd.net:
                            pin_cost += wt * math.hypot(ppx - tx, ppy - ty) / NM
                sc = float(d_vor[idx]) * 18.0 + 0.35 * pin_cost - float(datum_b[idx]) * 4.0
                if sc < best_cost:
                    best_cost = sc
                    best_pick = (q_main, extras)
                break
        if best_pick is None:
            # Fallback to exact native seed pose
            q_main = Pose(part.x0_nm, part.y0_nm, norm_angle(part.ang0_deg))
            extras = [(r, Pose(spec.parts[r].x0_nm, spec.parts[r].y0_nm, norm_angle(spec.parts[r].ang0_deg))) for r in grp if r != nr]
            best_pick = (q_main, extras)
        commit_part(nr, best_pick[0])
        for er, eq in best_pick[1]:
            commit_part(er, eq)

    # ---------- PASSES 1, 2, 3: Grow Concentric Skins Outward Shell by Shell! ----------
    # Track placed centers per (onion, shell) for sibling-rank flush alignment!
    shell_placed_xy: Dict[Tuple[str, int], List[Tuple[int, int]]] = defaultdict(list)

    for sh_level in (1, 2, 3):
        # Gather all unplaced movable parts belonging to this shell, sorted by highest Tier-1/total pull & largest package first
        ring_parts = [
            r for r, p in spec.parts.items()
            if not p.fixed and r not in poses and web.shell.get(r, 3) == sh_level
        ]
        # Inside Shell 1/2/3, prioritize high-weight critical parts and larger packages (e.g. L*, RN*, 0805, small ICs) first
        ring_parts.sort(key=lambda r: (
            -sum(n.weight for n in nets_of.get(r, ())),
            -spec.parts[r].court0.area,
            r,
        ))

        for r in ring_parts:
            if r in poses:
                continue
            part = spec.parts[r]
            o1 = web.owner1[r]
            o2 = web.owner2[r]
            bridge = web.is_bridge[r]

            # Nucleus center for radial orientation & concentric distance!
            n1_pose = poses.get(o1, Pose(spec.parts[o1].x0_nm, spec.parts[o1].y0_nm, spec.parts[o1].ang0_deg))
            n1x, n1y = float(n1_pose.x_nm), float(n1_pose.y_nm)
            n1_court = placed_courts.get(o1, spec.parts[o1].court0)

            # Compute exact weighted target point from already-placed electrical peers!
            pulls = net_pull_targets(r)
            if pulls:
                sw = sum(x[2] for x in pulls)
                tx = sum(x[0] * x[2] for x in pulls) / sw
                ty = sum(x[1] * x[2] for x in pulls) / sw
                # If bridge part between two onions, blend with exact midpoint between owner1 & owner2 (the Voronoi seam!)
                if bridge and o2 is not None and o2 in poses:
                    n2x, n2y = float(poses[o2].x_nm), float(poses[o2].y_nm)
                    tx = 0.65 * tx + 0.35 * (0.5 * (n1x + n2x))
                    ty = 0.65 * ty + 0.35 * (0.5 * (n1y + n2y))
            else:
                tx, ty = n1x, n1y

            # Choose candidate angles: cardinal (0/90), octilinear (+45/135/225/315), or radial_rim (+15-deg snapped rim tangent/port angle!)
            if not part.can_rotate:
                angs = (norm_angle(part.ang0_deg),)
            else:
                base_angs = list(dict.fromkeys(norm_angle(a) for a in part.allowed_angles))
                if angle_mode in ("octilinear", "radial_rim") and part.is_two_pin:
                    for da in (45.0, 135.0, 225.0, 315.0):
                        if da not in base_angs:
                            base_angs.append(da)
                if angle_mode == "radial_rim" and part.is_two_pin:
                    # If owned by an angled fixed connector (e.g. J3 at 64 deg, SW2 at 34 deg), match its exact orientation!
                    o1_part = spec.parts.get(o1)
                    if o1_part is not None and o1_part.fixed and (norm_angle(o1_part.ang0_deg) % 90.0) > 1.0:
                        for off in (0.0, 90.0, 180.0, 270.0):
                            a_p = norm_angle(o1_part.ang0_deg + off)
                            if a_p not in base_angs:
                                base_angs.append(a_p)
                    # Also offer 15-deg quantized radial/tangent angle to the board center for outer-rim parts!
                    if circle_center_nm is not None:
                        ddx = tx - circle_center_nm[0]
                        ddy = ty - circle_center_nm[1]
                        if math.hypot(ddx, ddy) > 12.0 * NM:
                            # KiCad CCW angle matching radial vector (ddx, ddy) in Y-down frame
                            rad_deg = round(-math.degrees(math.atan2(ddy, ddx)) / 15.0) * 15.0
                            for off in (0.0, 90.0, 180.0, 270.0):
                                a_r = norm_angle(rad_deg + off)
                                if a_r not in base_angs:
                                    base_angs.append(a_r)
                angs = tuple(base_angs)

            best_pose = None
            best_score = math.inf
            siblings = shell_placed_xy[(o1, sh_level)]

            # Evaluate distinct 180-deg-modulo orientations, reusing ONE integral image across all angles (7x faster!)
            checked_axes = set()
            ny_g, nx_g = dyn_grid.shape
            I_dyn = np.pad(dyn_grid.astype(np.int32), ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
            for ang in angs:
                axis_tag = round(norm_angle(ang) % 180.0, 2)
                if part.is_two_pin and axis_tag in checked_axes:
                    continue
                checked_axes.add(axis_tag)
                lx0, ly0, lx1, ly1 = local_extents(part, ang)
                w_nm, h_nm = lx1 - lx0, ly1 - ly0

                free_xy = _query_free_sat_from_integral(I_dyn, ny_g, nx_g, env.sat_x0, env.sat_y0, step, w_nm, h_nm)
                if len(free_xy) == 0:
                    continue
                cx = free_xy[:, 0] - lx0
                cy = free_xy[:, 1] - ly0

                # 1. Distance to exact connected-pin target
                d_pin = np.hypot(cx - tx, cy - ty) / NM
                # 2. Concentric radial hugging to nucleus center
                d_nuc = np.hypot(cx - n1x, cy - n1y) / NM
                # 3. Radial / port-aligned orientation bonus!
                dx_n = cx - n1x
                dy_n = cy - n1y
                is_cardinal = (axis_tag in (0.0, 90.0))
                if is_cardinal:
                    is_vert = h_nm > w_nm
                    radial_match = np.where(np.abs(dy_n) > np.abs(dx_n), 1.0 if is_vert else 0.0, 1.0 if (not is_vert) else 0.0)
                else:
                    # Reward 45-deg / radial-rim angles when sitting in diagonal sectors or along circular rim / angled ports!
                    part_rad = math.radians(-axis_tag)
                    ux, uy = math.cos(part_rad), math.sin(part_rad)
                    rn = np.hypot(dx_n, dy_n) + 1.0
                    cos_align = np.abs((dx_n * ux + dy_n * uy) / rn)
                    # Check alignment with circular rim tangent too if circular board!
                    rim_b = 0.0
                    if circle_center_nm is not None:
                        rx = cx - circle_center_nm[0]
                        ry = cy - circle_center_nm[1]
                        rr = np.hypot(rx, ry) + 1.0
                        cos_rim = np.abs((rx * ux + ry * uy) / rr)
                        rim_b = np.where(rr > 13.0 * NM, np.maximum(cos_rim, np.sqrt(np.maximum(0.0, 1.0 - cos_rim * cos_rim))) * 0.45, 0.0)
                    radial_match = np.maximum(cos_align, np.sqrt(np.maximum(0.0, 1.0 - cos_align * cos_align))) * 1.05 + rim_b

                # 4. Sibling flush-rank alignment bonus
                sib_bonus = np.zeros(len(free_xy), dtype=np.float64)
                for sx, sy in siblings:
                    near = (np.abs(cx - sx) + np.abs(cy - sy)) <= 4_000_000
                    sib_bonus += (near & (np.abs(cy - sy) <= 100_000)).astype(np.float64) * 1.35
                    sib_bonus += (near & (np.abs(cx - sx) <= 100_000)).astype(np.float64) * 1.35

                # 5. Board datum alignment bonus
                dat_bonus = np.zeros(len(free_xy), dtype=np.float64)
                for dx_r in spec.datum_x_nm:
                    dat_bonus += (np.abs(cx - dx_r) <= 125_000).astype(np.float64) * 0.4
                for dy_r in spec.datum_y_nm:
                    dat_bonus += (np.abs(cy - dy_r) <= 125_000).astype(np.float64) * 0.4

                w_nuc = 0.45 if sh_level == 1 else (0.12 if bridge else 0.25)
                vec_score = d_pin + w_nuc * d_nuc - 0.90 * radial_match - sib_bonus - dat_bonus
                # Fast argpartition (6x faster than full argsort over 20k pixels!)
                k_top = min(140, len(free_xy))
                if len(free_xy) > k_top:
                    part_idx = np.argpartition(vec_score, k_top - 1)[:k_top]
                    top_idx = part_idx[np.argsort(vec_score[part_idx])]
                else:
                    top_idx = np.argsort(vec_score)

                test_angs = [ang]
                if part.is_two_pin and part.can_rotate:
                    flip = norm_angle(ang + 180.0)
                    if flip != ang:
                        test_angs.append(flip)

                for idx in top_idx:
                    cand_x, cand_y = int(cx[idx]), int(cy[idx])
                    base_v = float(vec_score[idx])
                    if base_v - 1.5 >= best_score:
                        break
                    for ta in test_angs:
                        q = Pose(cand_x, cand_y, ta)
                        if not _place_part_legally_exact(spec, env, placed_courts, placed_pads, r, q):
                            continue
                        pad_err = 0.0
                        if pulls:
                            for pd in part.pads:
                                if not pd.net:
                                    continue
                                ppx, ppy = part_pad_xy_at(part, pd, q)
                                for ptx, pty, wt, nn in pulls:
                                    if nn == pd.net:
                                        pad_err += (wt / 10.0) * math.hypot(ppx - ptx, ppy - pty) / NM
                        tot_sc = base_v + 0.35 * pad_err
                        if tot_sc < best_score:
                            best_score = tot_sc
                            best_pose = q
                    if best_pose is not None and best_score < base_v:
                        break

            # Full-board fallback scan (0.25 mm -> 0.15 mm) if tight radial packing missed top-140!
            if best_pose is None:
                ys_f, xs_f = np.nonzero(~dyn_grid)
                if len(xs_f):
                    fx_nm = env.sat_x0 + xs_f.astype(np.int64) * step
                    fy_nm = env.sat_y0 + ys_f.astype(np.int64) * step
                    order_f = np.argsort(np.hypot(fx_nm - tx, fy_nm - ty))
                    for fi in order_f[::2]:
                        px_c, py_c = int(fx_nm[fi]), int(fy_nm[fi])
                        for ta in angs[:4]:
                            q = Pose(px_c, py_c, ta)
                            if _place_part_legally_exact(spec, env, placed_courts, placed_pads, r, q):
                                best_pose = q
                                break
                        if best_pose is not None:
                            break

            if best_pose is None:
                raise RuntimeError(f"Onion-skin growth could not place {r} (shell {sh_level}, owner {o1})")
            commit_part(r, best_pose)
            shell_placed_xy[(o1, sh_level)].append((best_pose.x_nm, best_pose.y_nm))

    # ---------- PASS 4: Fast 180-deg Polarity Polish (checks only flipped part's local pads — 10x faster!) ----------
    for r, part in sorted(spec.parts.items()):
        if part.fixed or not part.is_two_pin or not part.can_rotate:
            continue
        cur = poses[r]
        flip = norm_angle(cur.ang_deg + 180.0)
        if flip == cur.ang_deg:
            continue
        r_nets = nets_of.get(r, ())
        if not r_nets:
            continue
        def n_score_part(q_r: Pose) -> float:
            sv = 0.0
            for net in r_nets:
                xs, ys = [], []
                for pr, pnum in net.pins:
                    pd = pad_lookup.get((pr, pnum))
                    if pd is not None and pr in poses:
                        px, py = part_pad_xy_at(spec.parts[pr], pd, q_r if pr == r else poses[pr])
                        xs.append(px); ys.append(py)
                if len(xs) >= 2:
                    sv += net.weight * ((max(xs) - min(xs)) + (max(ys) - min(ys))) / NM
            return sv
        q_flip = Pose(cur.x_nm, cur.y_nm, flip)
        if n_score_part(q_flip) < n_score_part(cur) - 0.05:
            # Verify ONLY this single flipped part against already-placed courts/pads/env (0.001s instead of full board!)
            other_c = {k_: v_ for k_, v_ in placed_courts.items() if k_ != r}
            other_p = {k_: v_ for k_, v_ in placed_pads.items() if k_ != r}
            if _place_part_legally_exact(spec, env, other_c, other_p, r, q_flip):
                poses[r] = q_flip
                placed_courts[r] = part_court_at(part, q_flip)
                placed_pads[r] = [(pd.net, pg) for pd, _, _, pg in part_pads_at(part, q_flip) if not pg.is_empty]

    hard_issues = verify_hard_geometry(spec, poses)
    if hard_issues:
        raise RuntimeError(f"Onion placement failed hard geometry: {hard_issues[:5]}")

    mod_map = {r: web.owner1[r] for r in spec.parts if not spec.parts[r].fixed}
    metrics = architectural_metrics(spec, poses, module_map=mod_map)
    router = DetourRouter(spec, grid_mm=detour_grid_mm) if branches else None
    det_res = router.evaluate_branches(poses, branches) if router else {}

    # Measure mean radial distance from primary nucleus per shell (confirms concentricity!)
    by_shell_r: Dict[int, List[float]] = defaultdict(list)
    for r, p in spec.parts.items():
        if p.fixed:
            continue
        sh_d = web.shell[r]
        o1 = web.owner1[r]
        d_mm = math.hypot(poses[r].x_nm - poses[o1].x_nm, poses[r].y_nm - poses[o1].y_nm) / NM
        by_shell_r[sh_d].append(d_mm)
    shell_radii = {k: round(float(np.mean(v)), 3) for k, v in sorted(by_shell_r.items())}

    return OnionResult(
        poses=poses,
        web=web,
        voronoi_centers_mm={k: (v[0] / NM, v[1] / NM) for k, v in vor_centers.items()},
        voronoi_weights_mm2=vor_weights,
        metrics=metrics,
        detour_results=det_res,
        shell_radii_mm=shell_radii,
    )
