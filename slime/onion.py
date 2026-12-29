"""Onion-Skin Concentric Voronoi-Shell PCB Floorplanner.

Treats the entire circuit netlist as a weighted web, discovers the natural IC nuclei (Shell 0),
peels every remaining component into concentric electrical shells (Shell 1 -> Shell 2 -> Shell 3)
plus inter-onion Voronoi bridge seams, equilibrates area-proportional Laguerre-Voronoi (Power
Diagram) territories inside the board outline, and grows concentric shells outward on the exact
0.25 mm Dual-SAT grid!
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import math
import random
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import shapely as sh
from shapely.affinity import scale, translate

from slime.config import DEFAULT_DETOUR_GRID_MM, NM, PHYSARUM
from slime.detour import BranchSpec, DetourResult, DetourRouter
from slime.model import (
    BoardSpec,
    PadSpec,
    PartSpec,
    Pose,
    architectural_metrics,
    norm_angle,
    part_court_at,
    part_pad_xy_at,
    verify_hard_geometry,
)
from slime.nets import classify_part_role, is_ground_net
from slime.spatial import (
    DecouplingAssignment,
    FastStaticEnv,
    PartLocalCache,
    build_integral_image,
    datum_alignment_bonus,
    detect_circle_center_nm,
    find_decoupling_assignments,
    fine_pitch_escape_standoff_nm,
    local_net_score,
    part_legal_exact,
    query_free_sat_from_integral,
    two_pin_flip_angle,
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
    physarum_vein: Optional[np.ndarray] = None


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
        if is_ground_net(net.name) or len(net.pins) < 2 or len(net.pins) > 20:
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
        if p.fixed and not r.startswith("OPP_") and len(p.pads) >= 2 and classify_part_role(r, len(p.pads)) != "mounting"
    )
    # Include opposite-face major connectors as virtual anchor nuclei for affinity!
    opp_nuclei = sorted(
        r for r, p in spec.parts.items()
        if r.startswith("OPP_") and len(p.pads) >= 3 and sum(adj[r].values()) > 0
    )

    if explicit_nuclei is not None:
        movable_nuclei = [r for r in explicit_nuclei if r in spec.parts and not spec.parts[r].fixed]
    else:
        # Automatic nucleus discovery: non-fixed ICs (excluding resistor arrays RN*, crystals, passives, discrete Q*)
        # with high weighted degree * sqrt(area)
        cands = []
        for r, p in spec.parts.items():
            if p.fixed or p.is_two_pin or classify_part_role(r, len(p.pads)) != "ic" or r.upper().startswith("Q"):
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

    # Guard empty nuclei (e.g. board containing only 2-pin movable parts or 1-pin fixed parts).
    if not all_nuclei:
        return OnionWeb(
            movable_nuclei=[],
            fixed_nuclei=[],
            all_nuclei=[],
            owner1={r: r for r in spec.parts},
            owner2={r: None for r in spec.parts},
            is_bridge={r: False for r in spec.parts},
            shell={r: (0 if p.fixed else 1) for r, p in spec.parts.items()},
            affinity={r: {} for r in spec.parts},
            onion_members={},
        )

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
    env: FastStaticEnv,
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
        if is_ground_net(net.name) or len(net.pins) < 2 or len(net.pins) > 20:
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


def _place_part_legally_exact(
    spec: BoardSpec,
    env: FastStaticEnv,
    placed_courts: Dict[str, sh.Geometry],
    placed_pads: Dict[str, List[Tuple[str, sh.Geometry]]],
    ref: str,
    pose: Pose,
    rigid_extra: Optional[List[Tuple[str, Pose]]] = None,
    placed_poses: Optional[Dict[str, Pose]] = None,
    *,
    local_cache: Optional[PartLocalCache] = None,
    placed_court_bounds: Optional[Dict[str, Tuple[float, float, float, float]]] = None,
    placed_pad_bounds: Optional[Dict[str, List[Tuple[str, float, float, float, float, sh.Geometry]]]] = None,
    placed_pad_envelopes: Optional[Dict[str, Tuple[float, float, float, float]]] = None,
) -> bool:
    """Exact Shapely check for placing `ref` (plus optional rigid partners) at `pose`."""
    return part_legal_exact(
        spec,
        env,
        placed_courts,
        placed_pads,
        ref,
        pose,
        rigid_extra=rigid_extra,
        placed_poses=placed_poses,
        local_cache=local_cache,
        placed_court_bounds=placed_court_bounds,
        placed_pad_bounds=placed_pad_bounds,
        placed_pad_envelopes=placed_pad_envelopes,
    )


def _solve_placement_physarum_1layer(
    spec: BoardSpec,
    poses: Dict[str, Pose],
    placed_courts: Dict[str, sh.Geometry],
    pad_lookup: Dict[Tuple[str, str], PadSpec],
    *,
    pitch_mm: float = 1.0,
    n_iters: int = 10,
    gamma: float = 1.22,
) -> Optional[Tuple[np.ndarray, float, float, float]]:
    """Fast 1-layer multi-commodity Physarum vascular field around locked Shell 0/1 nuclei & obstacles."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    bx0_nm, by0_nm, bx1_nm, by1_nm = spec.edge_poly.bounds
    x0_p, y0_p = bx0_nm / NM, by0_nm / NM
    nx_p = max(6, int(math.ceil((bx1_nm - bx0_nm) / NM / pitch_mm)))
    ny_p = max(6, int(math.ceil((by1_nm - by0_nm) / NM / pitch_mm)))
    if nx_p * ny_p > 12_000:
        pitch_mm = math.sqrt(((bx1_nm - bx0_nm) / NM) * ((by1_nm - by0_nm) / NM) / 6000.0)
        nx_p = max(6, int(math.ceil((bx1_nm - bx0_nm) / NM / pitch_mm)))
        ny_p = max(6, int(math.ceil((by1_nm - by0_nm) / NM / pitch_mm)))

    xs_p = x0_p + (np.arange(nx_p) + 0.5) * pitch_mm
    ys_p = y0_p + (np.arange(ny_p) + 0.5) * pitch_mm
    gx_p, gy_p = np.meshgrid(xs_p, ys_p, indexing="xy")

    edge_mm = scale(spec.edge_poly, 1.0 / NM, 1.0 / NM, origin=(0, 0))
    shrunk_mm = edge_mm.buffer(-0.25)
    valid_p = sh.contains_xy(shrunk_mm if not shrunk_mm.is_empty else edge_mm, gx_p, gy_p)

    def _bbox_slice(geom_mm: sh.Geometry) -> Tuple[int, int, int, int]:
        gx0, gy0, gx1, gy1 = geom_mm.bounds
        ix0 = max(0, int(math.floor((gx0 - x0_p) / pitch_mm)))
        iy0 = max(0, int(math.floor((gy0 - y0_p) / pitch_mm)))
        ix1 = min(nx_p, int(math.ceil((gx1 - x0_p) / pitch_mm)) + 1)
        iy1 = min(ny_p, int(math.ceil((gy1 - y0_p) / pitch_mm)) + 1)
        return ix0, iy0, ix1, iy1

    for ob in spec.obstacles:
        if ob.poly.is_empty:
            continue
        om = scale(ob.poly, 1.0 / NM, 1.0 / NM, origin=(0, 0))
        ix0, iy0, ix1, iy1 = _bbox_slice(om)
        if ix0 < ix1 and iy0 < iy1:
            valid_p[iy0:iy1, ix0:ix1] &= ~sh.intersects_xy(om, gx_p[iy0:iy1, ix0:ix1], gy_p[iy0:iy1, ix0:ix1])

    body_p = np.zeros((ny_p, nx_p), dtype=bool)
    for cg in placed_courts.values():
        if not cg.is_empty:
            cm = scale(cg, 1.0 / NM, 1.0 / NM, origin=(0, 0))
            ix0, iy0, ix1, iy1 = _bbox_slice(cm)
            if ix0 < ix1 and iy0 < iy1:
                body_p[iy0:iy1, ix0:ix1] |= sh.intersects_xy(cm, gx_p[iy0:iy1, ix0:ix1], gy_p[iy0:iy1, ix0:ix1])

    comm_pts: Dict[str, List[Tuple[float, float, float]]] = defaultdict(list)
    for net in spec.nets:
        if is_ground_net(net.name) or net.name.startswith("unconnected-"):
            continue
        pl_pins = []
        for rp, pn in net.pins:
            if rp in poses and (rp, pn) in pad_lookup:
                px, py = part_pad_xy_at(spec.parts[rp], pad_lookup[(rp, pn)], poses[rp])
                pl_pins.append((px / NM, py / NM))
        if len(pl_pins) < 2:
            continue
        grp = "TIER1" if net.tier == 1 else ("TIER2" if net.tier == 2 else "TIER3")
        amp = 0.65 if net.tier == 1 else (0.35 if net.tier == 2 else 0.15)
        comm_pts[grp].append((pl_pins[0][0], pl_pins[0][1], +amp))
        for px, py in pl_pins[1:]:
            comm_pts[grp].append((px, py, -amp / (len(pl_pins) - 1)))

    cnames = [k_c for k_c, pts_c in comm_pts.items() if len(pts_c) >= 2]
    if not cnames:
        return None
    pin_c: Dict[str, List[Tuple[int, float]]] = {}
    for cn in cnames:
        ents = []
        for px, py, cur in comm_pts[cn]:
            ix = int(np.clip(round((px - x0_p) / pitch_mm - 0.5), 0, nx_p - 1))
            iy = int(np.clip(round((py - y0_p) / pitch_mm - 0.5), 0, ny_p - 1))
            valid_p[iy, ix] = True
            body_p[iy, ix] = False
            ents.append((iy * nx_p + ix, cur))
        pin_c[cn] = ents

    c2n = np.full(ny_p * nx_p, -1, dtype=np.int32)
    act = np.nonzero(valid_p.ravel())[0]
    n_nod = len(act)
    if n_nod < 4:
        return None
    c2n[act] = np.arange(n_nod, dtype=np.int32)

    ul, vl, ll = [], [], []
    for dx, dy, bl in [(1, 0, 1.0), (0, 1, 1.0), (1, 1, 1.48), (1, -1, 1.48)]:
        ys_s, xs_s = slice(max(0, -dy), ny_p - max(0, dy)), slice(max(0, -dx), nx_p - max(0, dx))
        ys_d, xs_d = slice(max(0, dy), ny_p - max(0, -dy)), slice(max(0, dx), nx_p - max(0, -dx))
        m = valid_p[ys_s, xs_s] & valid_p[ys_d, xs_d]
        yi, xi = np.nonzero(m)
        if len(xi) == 0:
            continue
        syi, sxi = yi + max(0, -dy), xi + max(0, -dx)
        dyi, dxi = yi + max(0, dy), xi + max(0, dx)
        ul.append(c2n[syi * nx_p + sxi])
        vl.append(c2n[dyi * nx_p + dxi])
        ll.append(bl * np.where(body_p[syi, sxi] | body_p[dyi, dxi], 5.5, 1.0))
    if not ul:
        return None
    eu, ev, elen = np.concatenate(ul), np.concatenate(vl), np.concatenate(ll)

    S = np.zeros((n_nod, len(cnames)), dtype=np.float64)
    for ki, cn in enumerate(cnames):
        for cell, cur in pin_c[cn]:
            nid = c2n[cell]
            if nid >= 0:
                S[nid, ki] += cur
        nz = np.nonzero(S[:, ki])[0]
        if len(nz) >= 2:
            S[nz[-1], ki] -= S[:, ki].sum()

    D_e = np.ones(len(eu), dtype=np.float64)
    pdiag = np.full(n_nod, PHYSARUM.pin_eps, dtype=np.float64)
    rsp = np.concatenate([eu, ev, np.arange(n_nod)])
    csp = np.concatenate([ev, eu, np.arange(n_nod)])
    for _ in range(n_iters):
        w = D_e / elen
        deg = np.bincount(eu, weights=w, minlength=n_nod) + np.bincount(ev, weights=w, minlength=n_nod) + pdiag
        try:
            P = spla.splu(sp.csc_matrix((np.concatenate([-w, -w, deg]), (rsp, csp)), shape=(n_nod, n_nod))).solve(S)
        except (RuntimeError, np.linalg.LinAlgError):
            return None
        Qm = np.sqrt(np.sum((w[:, None] * (P[eu] - P[ev])) ** 2, axis=1))
        fq = (Qm ** gamma) / (1.0 + 0.5 * ((Qm / 1.5) ** gamma))
        D_e = np.clip(0.55 * D_e + 0.45 * fq, 1e-3, 5.0)

    nv = np.zeros(n_nod, dtype=np.float64)
    np.add.at(nv, eu, D_e)
    np.add.at(nv, ev, D_e)
    vg = np.zeros(ny_p * nx_p, dtype=np.float64)
    vg[act] = nv
    vg = vg.reshape((ny_p, nx_p))
    vmax = float(np.percentile(vg[vg > 0], 98.0)) if np.any(vg > 0) else 1.0
    return np.clip(vg / max(vmax, 1e-6), 0.0, 1.0).astype(np.float32), x0_p, y0_p, pitch_mm


@dataclass
class _OnionState:
    spec: BoardSpec
    env: FastStaticEnv
    web: OnionWeb
    vor_centers: Dict[str, Tuple[float, float]]
    wide_rail_pins: Dict[Tuple[str, str], List]
    decoupling_parent: Dict[str, Tuple[str, str, str]]  # cap_ref -> (parent_ref, rail, parent_pad_num)
    decoupling_info: Dict[str, DecouplingAssignment]
    pad_lookup: Dict[Tuple[str, str], PadSpec]
    nets_of: Dict[str, List]
    local_cache: PartLocalCache
    fine_pitch_standoffs: Dict[str, int]
    poses: Dict[str, Pose]
    placed_courts: Dict[str, sh.Geometry]
    placed_court_bounds: Dict[str, Tuple[float, float, float, float]]
    placed_pads: Dict[str, List[Tuple[str, sh.Geometry]]]
    placed_pad_bounds: Dict[str, List[Tuple[str, float, float, float, float, sh.Geometry]]]
    placed_pad_envelopes: Dict[str, Tuple[float, float, float, float]]
    dyn_grid: np.ndarray

    def commit_part(self, r: str, q: Pose) -> None:
        self.poses[r] = q
        loc = self.local_cache.get(r, q.ang_deg)
        c = translate(loc.court, q.x_nm, q.y_nm)
        lcb = loc.court_bounds
        cb = (lcb[0] + q.x_nm, lcb[1] + q.y_nm, lcb[2] + q.x_nm, lcb[3] + q.y_nm)
        self.placed_courts[r] = c
        self.placed_court_bounds[r] = cb
        pads_g: List[Tuple[str, sh.Geometry]] = []
        pads_b: List[Tuple[str, float, float, float, float, sh.Geometry]] = []
        for _pnum, pnet, _px, _py, lpg, lpb in loc.pads:
            pg = translate(lpg, q.x_nm, q.y_nm)
            pads_g.append((pnet, pg))
            pads_b.append((pnet, lpb[0] + q.x_nm, lpb[1] + q.y_nm, lpb[2] + q.x_nm, lpb[3] + q.y_nm, pg))
        self.placed_pads[r] = pads_g
        self.placed_pad_bounds[r] = pads_b
        if loc.pads_bounds is not None:
            pb = loc.pads_bounds
            self.placed_pad_envelopes[r] = (pb[0] + q.x_nm, pb[1] + q.y_nm, pb[2] + q.x_nm, pb[3] + q.y_nm)
        else:
            self.placed_pad_envelopes.pop(r, None)

        # Stamp exact courtyard occupancy (fast AABB for cardinal angles; exact rotated poly for 45-deg/radial!)
        step = self.env.sat_step
        pad = self.spec.gap_nm + 10_000
        ny_g, nx_g = self.dyn_grid.shape
        rem = norm_angle(q.ang_deg) % 90.0
        if min(rem, 90.0 - rem) < 0.5:
            ix0 = max(0, (math.floor(cb[0]) - pad - self.env.sat_x0) // step)
            iy0 = max(0, (math.floor(cb[1]) - pad - self.env.sat_y0) // step)
            ix1 = min(nx_g, (math.ceil(cb[2]) + pad - self.env.sat_x0 + step - 1) // step)
            iy1 = min(ny_g, (math.ceil(cb[3]) + pad - self.env.sat_y0 + step - 1) // step)
            if ix0 < ix1 and iy0 < iy1:
                self.dyn_grid[iy0:iy1, ix0:ix1] = True
        else:
            cbuf = c.buffer(pad, join_style="round", quad_segs=4)
            bx0, by0, bx1, by1 = cbuf.bounds
            ix0 = max(0, (math.floor(bx0) - self.env.sat_x0) // step)
            iy0 = max(0, (math.floor(by0) - self.env.sat_y0) // step)
            ix1 = min(nx_g, (math.ceil(bx1) - self.env.sat_x0 + step - 1) // step)
            iy1 = min(ny_g, (math.ceil(by1) - self.env.sat_y0 + step - 1) // step)
            if ix0 < ix1 and iy0 < iy1:
                xs_g = self.env.sat_x0 + (np.arange(ix0, ix1, dtype=np.float64) + 0.5) * step
                ys_g = self.env.sat_y0 + (np.arange(iy0, iy1, dtype=np.float64) + 0.5) * step
                gx, gy = np.meshgrid(xs_g, ys_g, indexing="xy")
                self.dyn_grid[iy0:iy1, ix0:ix1] |= sh.intersects_xy(cbuf, gx, gy)

    def net_pull_targets(self, ref: str) -> List[Tuple[float, float, float, str]]:
        """Return (tx, ty, weight, net_name) for all already-placed (or fixed/voronoi-planned) peers of `ref`."""
        out: List[Tuple[float, float, float, str]] = []
        dec = self.decoupling_parent.get(ref)
        dec_rail = dec[1] if dec is not None else ""
        # Strong dedicated pull from a decoupling cap directly to its assigned parent IC supply pin!
        if dec is not None:
            par, rail, target_pn = dec
            if par in self.poses:
                if target_pn and (par, target_pn) in self.pad_lookup:
                    px, py = part_pad_xy_at(self.spec.parts[par], self.pad_lookup[(par, target_pn)], self.poses[par])
                    out.append((float(px), float(py), 28.0, rail or "__PARENT__"))
                else:
                    pns = self.wide_rail_pins.get((par, rail), ()) if rail else ()
                    if pns:
                        for pn in pns:
                            pd = self.pad_lookup.get((par, pn))
                            if pd is not None:
                                px, py = part_pad_xy_at(self.spec.parts[par], pd, self.poses[par])
                                out.append((float(px), float(py), 24.0, rail))
                    else:
                        out.append((float(self.poses[par].x_nm), float(self.poses[par].y_nm), 22.0, "__PARENT__"))
            elif par in self.vor_centers:
                vx, vy = self.vor_centers[par]
                out.append((vx, vy, 18.0, rail or "__PARENT__"))

        for net in self.nets_of.get(ref, ()):
            # For multi-pin decoupling rails already bound to a specific IC pin, skip competing cap/far-IC pulls!
            if dec is not None and net.name == dec_rail and len(net.pins) >= 4:
                continue
            for pr, pnum in net.pins:
                if pr == ref or pr not in self.spec.parts:
                    continue
                if pr in self.poses:
                    pd = self.pad_lookup.get((pr, pnum))
                    if pd is not None:
                        px, py = part_pad_xy_at(self.spec.parts[pr], pd, self.poses[pr])
                        out.append((float(px), float(py), net.weight * (1.8 if self.spec.parts[pr].fixed else 1.2), net.name))
                elif pr in self.vor_centers:
                    vx, vy = self.vor_centers[pr]
                    out.append((vx, vy, net.weight * 0.65, net.name))
        return out


def _local_extents(part: PartSpec, ang: float, local_cache: Optional[PartLocalCache] = None) -> Tuple[int, int, int, int]:
    if local_cache is not None:
        return local_cache.get(part.ref, ang).extents
    c = part_court_at(part, Pose(0, 0, ang))
    b = c.bounds
    return math.floor(b[0]), math.floor(b[1]), math.ceil(b[2]), math.ceil(b[3])


def _bind_wide_rail_decoupling(
    spec: BoardSpec,
    web: OnionWeb,
    parent_overrides: Optional[Dict[str, str]],
) -> Tuple[Dict[Tuple[str, str], List], Dict[str, Tuple[str, str, str]], Dict[str, DecouplingAssignment]]:
    """Apply explicit parent overrides and bind decoupling caps (wide & multi-pin rails) to specific IC pins."""
    wide_rail_pins: Dict[Tuple[str, str], List] = defaultdict(list)
    for net in spec.nets:
        if not is_ground_net(net.name) and len(net.pins) > 20:
            for pr, pn in net.pins:
                if pr in spec.parts:
                    wide_rail_pins[(pr, net.name)].append(pn)

    assignments = find_decoupling_assignments(
        spec,
        parent_overrides=parent_overrides,
        explicit_nuclei=web.all_nuclei,
    )
    decoupling_parent: Dict[str, Tuple[str, str, str]] = {}
    for cap_ref, info in assignments.items():
        par = info.parent_ref
        # Place each decoupling cap strictly after its parent (Shell 1 around Shell-0 nuclei/fixed parts).
        par_shell = web.shell.get(par, 0)
        cap_shell = min(3, par_shell + 1) if par_shell > 0 else 1
        web.owner1[cap_ref] = par
        web.shell[cap_ref] = cap_shell
        decoupling_parent[cap_ref] = (par, info.rail, info.parent_pad)
    return wide_rail_pins, decoupling_parent, assignments


def _place_nuclei_pass0(
    st: _OnionState,
    couple_of: Dict[str, Tuple[str, ...]],
    angle_mode: str,
) -> None:
    """Plant all movable nuclei (Shell 0) at their Power-Diagram centers, largest onion demand first."""
    spec, env, web = st.spec, st.env, st.web
    step = env.sat_step
    mov_nuclei_ordered = sorted(
        web.movable_nuclei,
        key=lambda nr: -sum(spec.parts[r].court0.area for r in web.onion_members.get(nr, [nr])),
    )
    for nr in mov_nuclei_ordered:
        if nr in st.poses:
            continue
        part = spec.parts[nr]
        vcx, vcy = st.vor_centers.get(nr, (float(part.x0_nm), float(part.y0_nm)))
        grp = couple_of.get(nr, (nr,))
        if not part.can_rotate or len(grp) > 1:
            angs: Tuple[float, ...] = (norm_angle(part.ang0_deg),)
        else:
            allowed_set = {norm_angle(a) for a in part.allowed_angles}
            angs_l = list(dict.fromkeys(norm_angle(a) for a in part.allowed_angles))
            if angle_mode == "radial_rim":
                for da in (45.0, 135.0, 225.0, 315.0):
                    if da in allowed_set and da not in angs_l:
                        angs_l.append(da)
            angs = tuple(angs_l) if angs_l else (norm_angle(part.ang0_deg),)

        pull_pts = st.net_pull_targets(nr)
        for mem in web.onion_members.get(nr, ()):
            for net in st.nets_of.get(mem, ()):
                for pr, pnum in net.pins:
                    if pr in st.poses and web.owner1.get(pr) != nr:
                        pd = st.pad_lookup.get((pr, pnum))
                        if pd is not None:
                            px, py = part_pad_xy_at(spec.parts[pr], pd, st.poses[pr])
                            pull_pts.append((float(px), float(py), net.weight * 0.4, net.name))

        best_pick = None
        best_cost = math.inf
        ny_g, nx_g = st.dyn_grid.shape
        integral_dyn = build_integral_image(st.dyn_grid)
        for ang in angs:
            if len(grp) == 1:
                lx0, ly0, lx1, ly1 = _local_extents(part, ang, st.local_cache)
            else:
                rel_boxes = []
                for r in grp:
                    pr = spec.parts[r]
                    q_rel = Pose(pr.x0_nm - part.x0_nm, pr.y0_nm - part.y0_nm, ang if r == nr else norm_angle(pr.ang0_deg))
                    rel_boxes.append(part_court_at(pr, q_rel))
                ub = sh.union_all(rel_boxes).bounds
                lx0, ly0, lx1, ly1 = math.floor(ub[0]), math.floor(ub[1]), math.ceil(ub[2]), math.ceil(ub[3])
            w_nm, h_nm = lx1 - lx0, ly1 - ly0
            free_xy = query_free_sat_from_integral(integral_dyn, ny_g, nx_g, env.sat_x0, env.sat_y0, step, w_nm, h_nm)
            if len(free_xy) == 0:
                continue
            cx = free_xy[:, 0] + w_nm * 0.5
            cy = free_xy[:, 1] + h_nm * 0.5
            d_vor = np.hypot(cx - vcx, cy - vcy) / NM
            datum_b = datum_alignment_bonus(
                cx, cy, spec.datum_x_nm, spec.datum_y_nm, tol_nm=150_000, weight_x=0.8, weight_y=0.8
            )
            top_idx = np.argsort(d_vor - datum_b)[:40]
            for idx in top_idx:
                ox, oy = int(free_xy[idx, 0]), int(free_xy[idx, 1])
                px_nm, py_nm = ox - lx0, oy - ly0
                q_main = Pose(px_nm, py_nm, ang)
                extras = [
                    (
                        r,
                        Pose(
                            px_nm + spec.parts[r].x0_nm - part.x0_nm,
                            py_nm + spec.parts[r].y0_nm - part.y0_nm,
                            norm_angle(spec.parts[r].ang0_deg),
                        ),
                    )
                    for r in grp
                    if r != nr
                ]
                if not _place_part_legally_exact(
                    spec,
                    env,
                    st.placed_courts,
                    st.placed_pads,
                    nr,
                    q_main,
                    rigid_extra=extras,
                    placed_poses=st.poses,
                    local_cache=st.local_cache,
                    placed_court_bounds=st.placed_court_bounds,
                    placed_pad_bounds=st.placed_pad_bounds,
                    placed_pad_envelopes=st.placed_pad_envelopes,
                ):
                    continue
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
        if best_pick is None and len(grp) == 1:
            fb_q = _fallback_place_part(st, nr, vcx, vcy, angs)
            if fb_q is not None:
                best_pick = (fb_q, [])
        if best_pick is None:
            q_main = Pose(part.x0_nm, part.y0_nm, norm_angle(part.ang0_deg))
            extras = [
                (r, Pose(spec.parts[r].x0_nm, spec.parts[r].y0_nm, norm_angle(spec.parts[r].ang0_deg)))
                for r in grp
                if r != nr
            ]
            best_pick = (q_main, extras)
        st.commit_part(nr, best_pick[0])
        for er, eq in best_pick[1]:
            st.commit_part(er, eq)


def _candidate_shell_angles(
    spec: BoardSpec,
    part: PartSpec,
    o1: str,
    tx: float,
    ty: float,
    angle_mode: str,
    circle_center_nm: Optional[Tuple[int, int]],
) -> Tuple[Tuple[float, ...], Set[float]]:
    """Build candidate angles strictly constrained to `part.allowed_angles`."""
    if not part.can_rotate:
        angs = (norm_angle(part.ang0_deg),)
        return angs, set(angs)
    allowed_set = {norm_angle(a) for a in part.allowed_angles}
    base_angs = list(dict.fromkeys(norm_angle(a) for a in part.allowed_angles))
    if angle_mode in ("octilinear", "radial_rim") and part.is_two_pin:
        for da in (45.0, 135.0, 225.0, 315.0):
            if da in allowed_set and da not in base_angs:
                base_angs.append(da)
    if angle_mode == "radial_rim" and part.is_two_pin:
        o1_part = spec.parts.get(o1)
        if o1_part is not None and o1_part.fixed and (norm_angle(o1_part.ang0_deg) % 90.0) > 1.0:
            for off in (0.0, 90.0, 180.0, 270.0):
                a_p = norm_angle(o1_part.ang0_deg + off)
                if a_p in allowed_set and a_p not in base_angs:
                    base_angs.append(a_p)
        if circle_center_nm is not None:
            ddx = tx - circle_center_nm[0]
            ddy = ty - circle_center_nm[1]
            if math.hypot(ddx, ddy) > 12.0 * NM:
                rad_deg = round(-math.degrees(math.atan2(ddy, ddx)) / 15.0) * 15.0
                for off in (0.0, 90.0, 180.0, 270.0):
                    a_r = norm_angle(rad_deg + off)
                    if a_r in allowed_set and a_r not in base_angs:
                        base_angs.append(a_r)
    angs = tuple(base_angs) if base_angs else (norm_angle(part.ang0_deg),)
    return angs, allowed_set


def _fallback_place_part(
    st: _OnionState,
    r: str,
    tx: float,
    ty: float,
    angs: Tuple[float, ...],
) -> Optional[Pose]:
    """Full-board fallback scan when tight radial top-140 packing misses a legal spot."""
    ys_f, xs_f = np.nonzero(~st.dyn_grid)
    if not len(xs_f):
        return None
    step = st.env.sat_step
    fx_nm = st.env.sat_x0 + xs_f.astype(np.int64) * step
    fy_nm = st.env.sat_y0 + ys_f.astype(np.int64) * step
    order_f = np.argsort(np.hypot(fx_nm - tx, fy_nm - ty))
    for fi in order_f:
        px_c, py_c = int(fx_nm[fi]), int(fy_nm[fi])
        for ta in angs:
            q = Pose(px_c, py_c, ta)
            if _place_part_legally_exact(
                st.spec,
                st.env,
                st.placed_courts,
                st.placed_pads,
                r,
                q,
                placed_poses=st.poses,
                local_cache=st.local_cache,
                placed_court_bounds=st.placed_court_bounds,
                placed_pad_bounds=st.placed_pad_bounds,
                placed_pad_envelopes=st.placed_pad_envelopes,
            ):
                return q
    return None


def _place_shell_part(
    st: _OnionState,
    r: str,
    sh_level: int,
    siblings: List[Tuple[int, int]],
    angle_mode: str,
    circle_center_nm: Optional[Tuple[int, int]],
    phys_vein: Optional[np.ndarray],
    phys_meta: Optional[Tuple[float, float, float]],
    physarum_porosity: float,
    physarum_bridge_gain: float,
) -> Pose:
    """Place a single Shell 1/2/3 part around its primary nucleus using one shared integral image."""
    spec, env, web = st.spec, st.env, st.web
    step = env.sat_step
    part = spec.parts[r]
    o1 = web.owner1[r]
    o2 = web.owner2[r]
    bridge = web.is_bridge[r]

    n1_pose = st.poses.get(o1, Pose(spec.parts[o1].x0_nm, spec.parts[o1].y0_nm, spec.parts[o1].ang0_deg))
    n1x, n1y = float(n1_pose.x_nm), float(n1_pose.y_nm)

    pulls = st.net_pull_targets(r)
    if pulls:
        sw = sum(x[2] for x in pulls)
        tx = sum(x[0] * x[2] for x in pulls) / sw
        ty = sum(x[1] * x[2] for x in pulls) / sw
        if bridge and o2 is not None and o2 in st.poses:
            n2x, n2y = float(st.poses[o2].x_nm), float(st.poses[o2].y_nm)
            tx = 0.65 * tx + 0.35 * (0.5 * (n1x + n2x))
            ty = 0.65 * ty + 0.35 * (0.5 * (n1y + n2y))
    else:
        tx, ty = n1x, n1y

    angs, allowed_set = _candidate_shell_angles(spec, part, o1, tx, ty, angle_mode, circle_center_nm)

    # Precompute nearby fine-pitch IC boxes for soft pin-escape & silkscreen breathing standoff
    fp_boxes: List[Tuple[float, float, float, float, int]] = []
    if part.is_two_pin and st.fine_pitch_standoffs:
        for ic_r, standoff in st.fine_pitch_standoffs.items():
            if standoff > spec.gap_nm:
                ic_b = st.placed_court_bounds.get(ic_r)
                if ic_b is not None:
                    fp_boxes.append((ic_b[0], ic_b[1], ic_b[2], ic_b[3], standoff))

    best_pose: Optional[Pose] = None
    best_score = math.inf
    checked_axes: Set[float] = set()
    ny_g, nx_g = st.dyn_grid.shape
    integral_dyn = build_integral_image(st.dyn_grid)

    for ang in angs:
        axis_tag = round(norm_angle(ang) % 180.0, 2)
        if part.is_two_pin and axis_tag in checked_axes:
            continue
        checked_axes.add(axis_tag)
        loc = st.local_cache.get(r, ang)
        lx0, ly0, lx1, ly1 = loc.extents
        w_nm, h_nm = lx1 - lx0, ly1 - ly0

        free_xy = query_free_sat_from_integral(integral_dyn, ny_g, nx_g, env.sat_x0, env.sat_y0, step, w_nm, h_nm)
        if len(free_xy) == 0:
            continue
        cx = free_xy[:, 0] - lx0
        cy = free_xy[:, 1] - ly0

        d_pin = np.hypot(cx - tx, cy - ty) / NM
        d_nuc = np.hypot(cx - n1x, cy - n1y) / NM
        dx_n = cx - n1x
        dy_n = cy - n1y
        if axis_tag in (0.0, 90.0):
            is_vert = h_nm > w_nm
            radial_match = np.where(
                np.abs(dy_n) > np.abs(dx_n), 1.0 if is_vert else 0.0, 1.0 if (not is_vert) else 0.0
            )
        else:
            # Use the actual transformed 2-pin package axis (handles vertically-drawn native footprints!)
            ux, uy = loc.pad_axis_uv
            rn = np.hypot(dx_n, dy_n) + 1.0
            cos_align = np.abs((dx_n * ux + dy_n * uy) / rn)
            rim_b = 0.0
            if circle_center_nm is not None:
                rx = cx - circle_center_nm[0]
                ry = cy - circle_center_nm[1]
                rr = np.hypot(rx, ry) + 1.0
                cos_rim = np.abs((rx * ux + ry * uy) / rr)
                rim_b = np.where(
                    rr > 13.0 * NM,
                    np.maximum(cos_rim, np.sqrt(np.maximum(0.0, 1.0 - cos_rim * cos_rim))) * 0.45,
                    0.0,
                )
            radial_match = np.maximum(cos_align, np.sqrt(np.maximum(0.0, 1.0 - cos_align * cos_align))) * 1.05 + rim_b

        sib_bonus = np.zeros(len(free_xy), dtype=np.float64)
        for sx, sy in siblings:
            near = (np.abs(cx - sx) + np.abs(cy - sy)) <= 4_000_000
            sib_bonus += (near & (np.abs(cy - sy) <= 100_000)).astype(np.float64) * 1.35
            sib_bonus += (near & (np.abs(cx - sx) <= 100_000)).astype(np.float64) * 1.35

        # Soft pin-escape & silkscreen breathing standoff around fine-pitch QFNs/SOICs
        escape_pen = np.zeros(len(free_xy), dtype=np.float64)
        if fp_boxes:
            px0_a = cx + lx0
            py0_a = cy + ly0
            px1_a = cx + lx1
            py1_a = cy + ly1
            for ib0, ib1, ib2, ib3, standoff in fp_boxes:
                gdx = np.maximum(0.0, np.maximum(px0_a - ib2, ib0 - px1_a))
                gdy = np.maximum(0.0, np.maximum(py0_a - ib3, ib1 - py1_a))
                gap_nm_a = np.hypot(gdx, gdy)
                shortfall_mm = np.maximum(0.0, (standoff - gap_nm_a) / NM)
                escape_pen += shortfall_mm * 1.4

        dat_bonus = datum_alignment_bonus(
            cx, cy, spec.datum_x_nm, spec.datum_y_nm, tol_nm=125_000, weight_x=0.4, weight_y=0.4
        )
        w_nuc = (
            0.0
            if (r in st.decoupling_parent and st.decoupling_parent[r][0] in st.poses)
            else (0.45 if sh_level == 1 else (0.12 if bridge else 0.25))
        )
        phys_term = 0.0
        if phys_vein is not None and phys_meta is not None and sh_level >= 2 and r not in st.decoupling_parent:
            px0, py0, ppitch = phys_meta
            ny_v, nx_v = phys_vein.shape
            ix_v = np.clip(np.floor((cx / NM - px0) / ppitch).astype(np.int32), 0, nx_v - 1)
            iy_v = np.clip(np.floor((cy / NM - py0) / ppitch).astype(np.int32), 0, ny_v - 1)
            v_here = phys_vein[iy_v, ix_v].astype(np.float64)
            phys_term = -physarum_bridge_gain * v_here if bridge else physarum_porosity * v_here

        vec_score = d_pin + w_nuc * d_nuc - 0.90 * radial_match - sib_bonus - dat_bonus + escape_pen + phys_term
        k_top = min(140, len(free_xy))
        if len(free_xy) > k_top:
            part_idx = np.argpartition(vec_score, k_top - 1)[:k_top]
            top_idx = part_idx[np.argsort(vec_score[part_idx])]
        else:
            top_idx = np.argsort(vec_score)

        test_angs = [ang]
        if part.is_two_pin and part.can_rotate:
            flip = norm_angle(ang + 180.0)
            if flip != ang and flip in allowed_set:
                test_angs.append(flip)

        legal_hits = 0
        for idx in top_idx:
            cand_x, cand_y = int(cx[idx]), int(cy[idx])
            base_v = float(vec_score[idx])
            # Since pad_err >= 0 and top_idx is sorted by base_v, base_v >= best_score cannot improve!
            if base_v >= best_score:
                break
            for ta in test_angs:
                q = Pose(cand_x, cand_y, ta)
                if not _place_part_legally_exact(
                    spec,
                    env,
                    st.placed_courts,
                    st.placed_pads,
                    r,
                    q,
                    placed_poses=st.poses,
                    local_cache=st.local_cache,
                    placed_court_bounds=st.placed_court_bounds,
                    placed_pad_bounds=st.placed_pad_bounds,
                    placed_pad_envelopes=st.placed_pad_envelopes,
                ):
                    continue
                legal_hits += 1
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
            if legal_hits >= 16:
                break

    if best_pose is None:
        best_pose = _fallback_place_part(st, r, tx, ty, angs)
    if best_pose is None:
        raise RuntimeError(f"Onion-skin growth could not place {r} (shell {sh_level}, owner {o1})")
    return best_pose


def _polish_onion_polarity(st: _OnionState) -> None:
    """Fast 180-deg polarity polish checking both ordinary nets and wide-rail decoupling targets."""
    spec, env = st.spec, st.env
    for r, part in sorted(spec.parts.items()):
        cur = st.poses[r]
        flip = two_pin_flip_angle(part, cur.ang_deg)
        if flip is None:
            continue
        r_nets = st.nets_of.get(r, ())
        dec = st.decoupling_parent.get(r)
        if not r_nets and dec is None:
            continue
        q_flip = Pose(cur.x_nm, cur.y_nm, flip)
        cur_score = local_net_score(spec, r_nets, st.poses, st.pad_lookup) if r_nets else 0.0
        flip_score = (
            local_net_score(spec, r_nets, st.poses, st.pad_lookup, override_ref=r, override_pose=q_flip)
            if r_nets
            else 0.0
        )
        if dec is not None:
            par, rail, target_pn = dec
            if par in st.poses:
                cap_pd = next((pd for pd in part.pads if pd.net == rail), None)
                if cap_pd is not None:
                    if target_pn and (par, target_pn) in st.pad_lookup:
                        tx, ty = part_pad_xy_at(spec.parts[par], st.pad_lookup[(par, target_pn)], st.poses[par])
                    else:
                        tx, ty = st.poses[par].x_nm, st.poses[par].y_nm
                    cx0, cy0 = part_pad_xy_at(part, cap_pd, cur)
                    cx1, cy1 = part_pad_xy_at(part, cap_pd, q_flip)
                    cur_score += 20.0 * math.hypot(cx0 - tx, cy0 - ty) / NM
                    flip_score += 20.0 * math.hypot(cx1 - tx, cy1 - ty) / NM
        if flip_score < cur_score - 0.05:
            if part_legal_exact(
                spec,
                env,
                st.placed_courts,
                st.placed_pads,
                r,
                q_flip,
                placed_poses=st.poses,
                local_cache=st.local_cache,
                placed_court_bounds=st.placed_court_bounds,
                placed_pad_bounds=st.placed_pad_bounds,
                placed_pad_envelopes=st.placed_pad_envelopes,
                ignore_refs={r},
            ):
                st.commit_part(r, q_flip)


def solve_onion_skin(
    spec: BoardSpec,
    branches: Optional[List[BranchSpec]] = None,
    explicit_nuclei: Optional[Sequence[str]] = None,
    rigid_couples: Sequence[Tuple[str, ...]] = (),
    seed: int = 42,
    detour_grid_mm: float = DEFAULT_DETOUR_GRID_MM,
    angle_mode: str = "cardinal",  # "cardinal" (0/90), "octilinear" (45-deg steps), or "radial_rim" (45-deg + circular tangent/radial!)
    circle_center_nm: Optional[Tuple[int, int]] = None,
    use_physarum: bool = True,
    physarum_porosity: float = 1.8,
    physarum_bridge_gain: float = 1.2,
    parent_overrides: Optional[Dict[str, str]] = None,
) -> OnionResult:
    """Grow concentric architectural onion shells (Shell 0 -> 1 -> 2 -> 3) inside Power-Diagram territories,
    optionally guided by a multi-commodity Physarum vascular field after Shell 0/1 land."""
    branches = branches or []
    if angle_mode == "radial_rim" and circle_center_nm is None:
        circle_center_nm = detect_circle_center_nm(spec.edge_poly)
    env = FastStaticEnv(spec)
    web = peel_circuit_web(spec, explicit_nuclei=explicit_nuclei)
    vor_centers, vor_weights = _equilibrate_power_diagram(spec, env, web, seed=seed)
    wide_rail_pins, decoupling_parent, decoupling_info = _bind_wide_rail_decoupling(spec, web, parent_overrides)

    couple_of: Dict[str, Tuple[str, ...]] = {}
    for grp in rigid_couples:
        for r in grp:
            couple_of[r] = tuple(grp)

    pad_lookup = {(r, pd.num): pd for r, p in spec.parts.items() for pd in p.pads}
    nets_of: Dict[str, List] = defaultdict(list)
    for net in spec.nets:
        if is_ground_net(net.name) or len(net.pins) > 20:
            continue
        for r, _ in net.pins:
            if r in spec.parts:
                nets_of[r].append(net)

    fine_pitch_standoffs = {
        r: st_nm
        for r, p in spec.parts.items()
        if (st_nm := fine_pitch_escape_standoff_nm(p, spec.gap_nm)) > spec.gap_nm
    }

    st = _OnionState(
        spec=spec,
        env=env,
        web=web,
        vor_centers=vor_centers,
        wide_rail_pins=wide_rail_pins,
        decoupling_parent=decoupling_parent,
        decoupling_info=decoupling_info,
        pad_lookup=pad_lookup,
        nets_of=nets_of,
        local_cache=PartLocalCache(spec),
        fine_pitch_standoffs=fine_pitch_standoffs,
        poses={r: Pose(p.x0_nm, p.y0_nm, p.ang0_deg) for r, p in spec.parts.items() if p.fixed},
        placed_courts={},
        placed_court_bounds={},
        placed_pads={},
        placed_pad_bounds={},
        placed_pad_envelopes={},
        dyn_grid=env.static_grid.copy(),
    )

    _place_nuclei_pass0(st, couple_of, angle_mode)

    shell_placed_xy: Dict[Tuple[str, int], List[Tuple[int, int]]] = defaultdict(list)
    phys_vein: Optional[np.ndarray] = None
    phys_meta: Optional[Tuple[float, float, float]] = None

    for sh_level in (1, 2, 3):
        if sh_level == 2 and use_physarum and phys_vein is None:
            res_p = _solve_placement_physarum_1layer(spec, st.poses, st.placed_courts, pad_lookup)
            if res_p is not None:
                phys_vein, px0, py0, ppitch = res_p
                phys_meta = (px0, py0, ppitch)
        ring_parts = [
            r for r, p in spec.parts.items()
            if not p.fixed and r not in st.poses and web.shell.get(r, 3) == sh_level
        ]
        # Place decoupling caps FIRST within their shell so they claim the closest supply-pin slots!
        ring_parts.sort(key=lambda r: (
            0 if r in decoupling_parent else 1,
            -sum(n.weight for n in nets_of.get(r, ())),
            -spec.parts[r].court0.area,
            r,
        ))
        for r in ring_parts:
            if r in st.poses:
                continue
            o1 = web.owner1[r]
            best_pose = _place_shell_part(
                st,
                r,
                sh_level,
                shell_placed_xy[(o1, sh_level)],
                angle_mode,
                circle_center_nm,
                phys_vein,
                phys_meta,
                physarum_porosity,
                physarum_bridge_gain,
            )
            st.commit_part(r, best_pose)
            shell_placed_xy[(o1, sh_level)].append((best_pose.x_nm, best_pose.y_nm))

    _polish_onion_polarity(st)

    hard_issues = verify_hard_geometry(spec, st.poses)
    if hard_issues:
        raise RuntimeError(f"Onion placement failed hard geometry: {hard_issues[:5]}")

    mod_map = {r: web.owner1[r] for r in spec.parts if not spec.parts[r].fixed}
    metrics = architectural_metrics(spec, st.poses, module_map=mod_map)
    router = DetourRouter(spec, grid_mm=detour_grid_mm) if branches else None
    det_res = router.evaluate_branches(st.poses, branches) if router else {}

    by_shell_r: Dict[int, List[float]] = defaultdict(list)
    for r, p in spec.parts.items():
        if p.fixed:
            continue
        sh_d = web.shell[r]
        o1 = web.owner1[r]
        by_shell_r[sh_d].append(math.hypot(st.poses[r].x_nm - st.poses[o1].x_nm, st.poses[r].y_nm - st.poses[o1].y_nm) / NM)
    shell_radii = {k: round(float(np.mean(v)), 3) for k, v in sorted(by_shell_r.items())}

    return OnionResult(
        poses=st.poses,
        web=web,
        voronoi_centers_mm={k: (v[0] / NM, v[1] / NM) for k, v in vor_centers.items()},
        voronoi_weights_mm2=vor_weights,
        metrics=metrics,
        detour_results=det_res,
        shell_radii_mm=shell_radii,
        physarum_vein=phys_vein,
    )
