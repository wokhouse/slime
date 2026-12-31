"""High-level negotiated PCB router orchestrator (`route_inmem`, `route_board`)."""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from dataclasses import replace as dataclass_replace
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import shapely as sh
from shapely.ops import nearest_points

from slime._kicad import pcbnew
from slime.config import DEFAULT_MARGINS, DEFAULT_STEP_UM, NM
from slime.io_utils import (
    assert_owned_or_empty_dir,
    atomic_write_json,
    copy_kicad_sidecars,
    mark_dir_owned,
    replace_dir_atomically,
)
from slime.nets import is_ground_net, is_power_net, signal_basename
from slime.route.components import (
    ExactViaChecker,
    bridge_net_components,
    build_copper_components,
    default_layer_costs,
    find_blocking_candidates_for_island,
    find_local_blocking_nets_for_island,
    find_same_layer_seam_candidates,
    local_fine_bridge,
    node_to_layer_xy,
    octilinear_dogleg,
    rebuild_kh_with_copper,
    stamp_copper_into_static,
)
from slime.route.config import (
    InMemRouteResult,
    RouteConfig,
    UnroutedNetFailure,
    route_succeeded,
)
from slime.route.emit import (
    PAD_DESC_RE,
    ZONE_DESC_RE,
    PreservedCopper,
    emit_and_refill_kicad,
    extract_preserved_copper,
    heal_starved_thermals,
    match_known_net,
    place_gnd_stitching_vias,
    place_hs_return_vias,
    place_local_gnd_return_vias,
    prune_dangling_tracks,
    prune_dangling_vias,
    snap_tracks_to_via_centers,
    verify_final_drc,
)
from slime.route.extract import (
    ExtractedBoard,
    extract_board,
    infer_step_and_pitch_from_pcb,
    infer_step_um_from_pcb,
    restore_donor_copper_zones,
)
from slime.route.kernel import KernelHandle, ensure_kernel_built
from slime.route.physarum import (
    PhysarumGuide,
    SlimePlan,
    ViaTypeSpec,
    build_default_via_specs,
    build_slime_plan,
    build_stackup_layer_specs,
    solve_physarum_2layer,
    solve_physarum_nlayer,
)
from slime.route.straighten import (
    audit_octilinear_angles,
    enforce_octilinear_tracks,
    straighten_octilinear_chains,
)
from slime.route.widen import (
    TrackSeg,
    ViaPt,
    lookup_target_width,
    simplify_collinear_tracks,
    widen_tracks_continuous,
)

__all__ = [
    "RouteConfig",
    "InMemRouteResult",
    "UnroutedNetFailure",
    "KernelHandle",
    "ensure_kernel_built",
    "auto_configure_board",
    "simplify_collinear_tracks",
    "widen_tracks_continuous",
    "emit_and_refill_kicad",
    "route_inmem",
    "route_board",
    "route_succeeded",
    "TrackSeg",
    "ViaPt",
]

_HIGH_PWR_NET_RE = re.compile(
    r"(?:^|[_-])(?:SW\d*|LX\d*|BST\d*|VBUS|VBAT|BAT\d*|VSYS\w*|SYS|VIN\w*|5V\w*|V5|5\.0V|12V\w*|12\.0V|POE\w*|PWR)(?:$|[_-])",
    re.IGNORECASE,
)
_LOGIC_PWR_NET_RE = re.compile(
    r"(?:^|[_-])(?:V33|3V3|3\.3V|VDD\w*|VCC\w*|SYS_3V3|CTRL_3V3)(?:$|[_-])",
    re.IGNORECASE,
)
_LOW_PWR_NET_RE = re.compile(
    r"(?:^|[_-])(?:V18|1V8|1\.8V|V25|2V5|2\.5V|V12|1V2|1\.2V)(?:$|[_-])",
    re.IGNORECASE,
)
_SIGNAL_CTRL_NET_RE = re.compile(
    r"(?:^|[_-])(?:BTN|EN|ENABLE|ON|OFF|DIS|GOOD|PG|OK|STAT|FLAG|DET|MON|LED|RST|RESET|IRQ|INT|WAKE|SLEEP|CTRL|SEL|SENS|SENSE|BOOT|KEY|N)(?:$|[_-])",
    re.IGNORECASE,
)


def auto_configure_board(eb: ExtractedBoard, cfg: RouteConfig) -> RouteConfig:
    """Return a board-aware copy of `cfg` with inferred 2L layer costs and power/switching target widths.

    Never mutates `cfg`. Caller-supplied `layer_costs` and `target_widths_mm` entries always take
    precedence and are never overwritten.
    """
    if not cfg.auto_config:
        return cfg

    L = len(eb.route_layers)
    new_layer_costs = cfg.layer_costs
    if new_layer_costs is None and L == 2 and set(eb.route_layers) == {"F.Cu", "B.Cu"}:
        f_idx = eb.route_layers.index("F.Cu")
        b_idx = eb.route_layers.index("B.Cu")
        smd_f = sum(1 for p in eb.pads.values() if (not p.is_pth) and f_idx in p.layers)
        smd_b = sum(1 for p in eb.pads.values() if (not p.is_pth) and b_idx in p.layers)
        gnd_pour_layers: Set[str] = set()
        for pn, lays in eb.pour_layers.items():
            if is_ground_net(pn):
                gnd_pour_layers.update(lays)
        if not gnd_pour_layers and any(is_ground_net(pn) for pn in eb.pour_nets):
            gnd_pour_layers.add("B.Cu")
        if smd_f >= 10 and smd_f >= 4 * max(1, smd_b) and "B.Cu" in gnd_pour_layers:
            lc = [0.0, 0.0]
            lc[f_idx] = 0.0
            lc[b_idx] = 0.95
            new_layer_costs = lc
        elif smd_b >= 10 and smd_b >= 4 * max(1, smd_f) and "F.Cu" in gnd_pour_layers:
            lc = [0.0, 0.0]
            lc[b_idx] = 0.0
            lc[f_idx] = 0.95
            new_layer_costs = lc

    min_w_mm = eb.width_um[0] / 1000.0
    max_w_mm = max(eb.width_um) / 1000.0
    high_w = max(round(min_w_mm + 0.30, 3), 1.00 if max_w_mm >= 0.44 else 0.70)
    logic_w = max(round(min_w_mm + 0.20, 3), 0.50)
    low_w = max(round(min_w_mm + 0.14, 3), 0.35)

    merged_targets = dict(cfg.target_widths_mm)
    added_targets = False
    # Seed target widths from .kicad_pro netclass track_width for non-Default classes (e.g. POWER 0.5-0.8 mm).
    # Only sets target_widths_mm (for continuous open-space widening), never hard min_widths_mm at tight escapes.
    from slime.sexpr_io import load_kicad_pro_netclasses

    pro_nc_widths: Dict[str, float] = {}
    pro_path = eb.pcb_path.with_suffix(".kicad_pro") if getattr(eb, "pcb_path", None) else None
    if pro_path is not None:
        cls_specs, _, _ = load_kicad_pro_netclasses(pro_path)
        for cname, cspec in cls_specs.items():
            if cname == "Default":
                continue
            tw_mm = cspec.get("track_width", 0.0)
            if math.isfinite(tw_mm) and tw_mm > min_w_mm:
                pro_nc_widths[cname] = round(tw_mm, 3)

    net_classes_map = getattr(eb, "net_classes", None) or {}
    from slime.nets import is_diff_pair_net

    for nn, pks in eb.net_pads.items():
        if len(pks) < 2 or is_ground_net(nn) or is_diff_pair_net(nn):
            continue
        if lookup_target_width(nn, merged_targets) is not None:
            continue
        # Honor explicit non-Default netclass width even on poured rails (trunks into pads/islands)
        nc_tw = max((pro_nc_widths.get(c, 0.0) for c in net_classes_map.get(nn, ())), default=0.0)
        if nc_tw > min_w_mm:
            merged_targets[nn] = nc_tw
            added_targets = True
            continue
        base = signal_basename(nn)
        if not base or _SIGNAL_CTRL_NET_RE.search(base):
            continue
        if _HIGH_PWR_NET_RE.search(base):
            merged_targets[nn] = high_w
            added_targets = True
        elif _LOGIC_PWR_NET_RE.search(base) or is_power_net(nn):
            merged_targets[nn] = logic_w
            added_targets = True
        elif _LOW_PWR_NET_RE.search(base):
            merged_targets[nn] = low_w
            added_targets = True

    if new_layer_costs is cfg.layer_costs and not added_targets:
        return cfg
    return dataclass_replace(
        cfg,
        layer_costs=new_layer_costs,
        target_widths_mm=merged_targets,
    )


def _net_in_filter(net_name: str, patterns: Sequence[str]) -> bool:
    if not patterns:
        return False
    pset = set(patterns)
    if net_name in pset:
        return True
    return net_name.rsplit("/", 1)[-1] in pset


def compute_eligible_nets(eb: ExtractedBoard, cfg: RouteConfig) -> Set[str]:
    """Resolve the exact set of routable net names honoring ignore_nets, include_nets, and ignore_net_classes."""
    all_nets = set(eb.net_ids.keys())
    ignored_cls_exact = {c.strip() for c in (cfg.ignore_net_classes or ()) if c.strip()}
    ignored_cls_lower = {c.lower() for c in ignored_cls_exact}
    net_classes = getattr(eb, "net_classes", None) or {}
    eligible: Set[str] = set()
    for nn in all_nets:
        if cfg.ignore_nets and _net_in_filter(nn, cfg.ignore_nets):
            continue
        if cfg.include_nets is not None and not _net_in_filter(nn, cfg.include_nets):
            continue
        if ignored_cls_lower and net_classes:
            nc_set = net_classes.get(nn, ())
            if any(c in ignored_cls_exact or c.lower() in ignored_cls_lower for c in nc_set):
                continue
        eligible.add(nn)
    return eligible


def _is_cancelled(cancel_event: Any) -> bool:
    if cancel_event is None:
        return False
    checker = getattr(cancel_event, "is_set", None)
    return bool(checker()) if callable(checker) else bool(cancel_event)


def _emit_progress(on_progress: Optional[Callable[[Dict[str, Any]], None]], event: Dict[str, Any]) -> None:
    if on_progress is not None:
        on_progress(event)


def _select_width_classes(
    eb: ExtractedBoard,
    net_name: str,
    target_widths_mm: Dict[str, float],
    min_widths_mm: Optional[Dict[str, float]] = None,
) -> Tuple[int, int]:
    """Return `(base_w_idx, wide_w_idx)`, choosing the smallest class >= `min_widths_mm` independently of target.

    Returns `(-1, -1)` if `min_widths_mm` exceeds every available grid width class.
    """
    ws = eb.width_um
    tgt = lookup_target_width(net_name, target_widths_mm)
    mn = lookup_target_width(net_name, min_widths_mm or {})
    if mn is not None:
        mn_um = math.ceil(mn * 1000.0 - 1e-6)
        base_idx = next((i for i, w in enumerate(ws) if w >= mn_um), -1)
        if base_idx < 0:
            return -1, -1
    else:
        base_idx = 0
    if tgt is None:
        wide_idx = base_idx
    else:
        tgt_um = round(tgt * 1000)
        wide_cand = max((i for i, w in enumerate(ws) if w <= tgt_um + 15), default=base_idx)
        wide_idx = max(base_idx, wide_cand)
    return base_idx, wide_idx


def _resolve_net_policy(
    eb: ExtractedBoard,
    net_name: str,
    cfg: RouteConfig,
) -> Tuple[int, int, int, Optional[float], Optional[int], Optional[str]]:
    """Resolve `(base_w, wide_w, layer_mask, min_w_mm, locked_rli, policy_error)` for `net_name`."""
    L = len(eb.route_layers)
    all_layers_mask = (1 << L) - 1
    bw, ww = _select_width_classes(eb, net_name, cfg.target_widths_mm, cfg.min_widths_mm)
    min_w_mm = lookup_target_width(net_name, cfg.min_widths_mm)
    lock_ln = lookup_target_width(net_name, cfg.layer_locked_nets)
    if bw < 0:
        return (
            -1,
            -1,
            0,
            min_w_mm,
            None,
            f"Net {net_name} min_width {min_w_mm}mm exceeds max grid width {max(eb.width_um) / 1000.0}mm",
        )
    if lock_ln is not None:
        if lock_ln not in eb.route_layers:
            return (
                bw,
                ww,
                0,
                min_w_mm,
                None,
                f"Net {net_name} locked to layer {lock_ln!r} which is not in route_layers {eb.route_layers}",
            )
        locked_rli = eb.route_layers.index(lock_ln)
        return bw, ww, (1 << locked_rli), min_w_mm, locked_rli, None
    return bw, ww, all_layers_mask, min_w_mm, None, None


def _validate_segments_policy(
    eb: ExtractedBoard,
    cfg: RouteConfig,
    segs: Sequence[TrackSeg],
    vias: Sequence[ViaPt] = (),
) -> bool:
    """Verify every track segment and via honors hard `min_widths_mm` and `layer_locked_nets` contracts."""
    for s_net, s_li, s_w, _u, _v in segs:
        if s_li < 0 or s_li >= len(eb.route_layers):
            return False
        mn = lookup_target_width(s_net, cfg.min_widths_mm)
        if mn is not None and s_w + 1e-6 < mn:
            return False
        lock_ln = lookup_target_width(s_net, cfg.layer_locked_nets)
        if lock_ln is not None and eb.route_layers[s_li] != lock_ln:
            return False
    for v_net, _vx, _vy in vias:
        if lookup_target_width(v_net, cfg.layer_locked_nets) is not None:
            return False
    return True


def _validate_copper_scope_and_policy(
    eb: ExtractedBoard,
    cfg: RouteConfig,
    eligible_nets: Set[str],
    segs: Sequence[TrackSeg],
    vias: Sequence[ViaPt] = (),
) -> List[str]:
    """Return any scope (`eligible_nets`), `min_widths_mm`, or `layer_locked_nets` violations across emitted copper."""
    errs: List[str] = []
    seen_keys: Set[Tuple[str, str]] = set()
    for s_net, s_li, s_w, _u, _v in segs:
        if s_net not in eligible_nets:
            if (s_net, "scope_seg") not in seen_keys:
                seen_keys.add((s_net, "scope_seg"))
                errs.append(f"Emitted track segment for excluded net {s_net!r}")
            continue
        if s_li < 0 or s_li >= len(eb.route_layers):
            if (s_net, "bad_layer") not in seen_keys:
                seen_keys.add((s_net, "bad_layer"))
                errs.append(f"Emitted track segment on invalid layer index {s_li} for net {s_net!r}")
            continue
        mn = lookup_target_width(s_net, cfg.min_widths_mm)
        if mn is not None and s_w + 1e-6 < mn:
            if (s_net, "min_width") not in seen_keys:
                seen_keys.add((s_net, "min_width"))
                errs.append(f"Emitted track segment width {s_w:.4f}mm < min_width {mn:.4f}mm for net {s_net!r}")
        lock_ln = lookup_target_width(s_net, cfg.layer_locked_nets)
        if lock_ln is not None and eb.route_layers[s_li] != lock_ln:
            if (s_net, "layer_lock") not in seen_keys:
                seen_keys.add((s_net, "layer_lock"))
                errs.append(
                    f"Emitted track segment on {eb.route_layers[s_li]} violates layer lock {lock_ln!r} for net {s_net!r}"
                )
    for v_net, _vx, _vy in vias:
        if v_net not in eligible_nets:
            if (v_net, "scope_via") not in seen_keys:
                seen_keys.add((v_net, "scope_via"))
                errs.append(f"Emitted via for excluded net {v_net!r}")
            continue
        lock_ln = lookup_target_width(v_net, cfg.layer_locked_nets)
        if lock_ln is not None:
            if (v_net, "via_lock") not in seen_keys:
                seen_keys.add((v_net, "via_lock"))
                errs.append(f"Emitted through-via violates single-layer lock {lock_ln!r} for net {v_net!r}")
    return errs


def _pour_net_pads_connected_to_pour(
    eb: ExtractedBoard,
    net_name: str,
    cfg: RouteConfig,
) -> bool:
    """Return True iff every pad of `net_name` shares a layer (and pour outline when available) with its pour."""
    if net_name not in eb.pour_nets:
        return False
    pks = eb.net_pads.get(net_name, ())
    if len(pks) < 2:
        return True
    pour_layer_names = eb.pour_layers.get(net_name, set())
    if not pour_layer_names:
        return False
    pour_ridxs = {idx for idx, ln in enumerate(eb.route_layers) if ln in pour_layer_names}
    if not pour_ridxs:
        return False
    lock_ln = lookup_target_width(net_name, cfg.layer_locked_nets)
    if lock_ln is not None:
        if lock_ln not in pour_layer_names or lock_ln not in eb.route_layers:
            return False
        pour_ridxs = {eb.route_layers.index(lock_ln)}
    # Use per-layer pour polygons scoped strictly to the allowed/locked `pour_ridxs` so a B.Cu pour
    # never bridges disconnected F.Cu pours when the net is locked to F.Cu (or has no vertical vias).
    by_layer_map = (getattr(eb, "pour_polys_by_layer", None) or {}).get(net_name)
    layer_pieces: List[Tuple[int, sh.Polygon]] = []
    if by_layer_map:
        for rli in sorted(pour_ridxs):
            ln_r = eb.route_layers[rli]
            g_l = by_layer_map.get(ln_r)
            if g_l is None or g_l.is_empty:
                continue
            if isinstance(g_l, sh.Polygon):
                layer_pieces.append((rli, g_l))
            else:
                for sub in getattr(g_l, "geoms", ()):
                    if isinstance(sub, sh.Polygon) and not sub.is_empty:
                        layer_pieces.append((rli, sub))
        if not layer_pieces:
            return False
    else:
        pour_poly = eb.pour_polys.get(net_name)
        if pour_poly is not None and not pour_poly.is_empty:
            pieces = [pour_poly] if isinstance(pour_poly, sh.Polygon) else [
                g for g in getattr(pour_poly, "geoms", ()) if isinstance(g, sh.Polygon) and not g.is_empty
            ]
            if not pieces:
                return False
            for rli in sorted(pour_ridxs):
                for piece in pieces:
                    layer_pieces.append((rli, piece))

    if not layer_pieces:
        return True

    # Require ALL pads of `net_name` to share one connected component of same-layer pour pieces
    # joined ONLY through multi-layer/PTH pads that contact both pieces (never via un-via'd cross-layer overlap).
    n_p = len(pks)
    n_z = len(layer_pieces)
    parent = list(range(n_p + n_z))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for pi, pk in enumerate(pks):
        pinfo = eb.pads.get(pk)
        if pinfo is None:
            return False
        shared = set(pinfo.layers) & pour_ridxs
        if not shared:
            return False
        touched_any = False
        for zi, (zrli, zpoly) in enumerate(layer_pieces):
            if zrli not in shared:
                continue
            pg = pinfo.cu_polys.get(zrli)
            if (pg is not None and not pg.is_empty and zpoly.intersects(pg)) or sh.contains_xy(
                zpoly, pinfo.xy_mm[0], pinfo.xy_mm[1]
            ):
                _union(pi, n_p + zi)
                touched_any = True
        if not touched_any:
            return False

    for z1 in range(n_z):
        l1, g1 = layer_pieces[z1]
        for z2 in range(z1 + 1, n_z):
            l2, g2 = layer_pieces[z2]
            if l1 == l2 and g1.intersects(g2):
                _union(n_p + z1, n_p + z2)

    root0 = _find(0)
    return all(_find(i) == root0 for i in range(1, n_p))


def _unconnected_pad_components(
    eb: ExtractedBoard,
    net_name: str,
    pad_keys: Sequence[str],
    existing_tracks: Sequence[TrackSeg],
    existing_vias: Sequence[ViaPt],
    existing_arcs: Sequence[Tuple[str, int, sh.Geometry]] = (),
    existing_via_specs: Sequence[Tuple[str, float, float, float, float, Optional[Set[int]]]] = (),
) -> List[List[str]]:
    """Cluster `pad_keys` of `net_name` through existing tracks, arcs, and vias; return connected pad groups."""
    pks = list(pad_keys)
    if len(pks) <= 1:
        return [pks] if pks else []

    net_tracks = [t for t in existing_tracks if t[0] == net_name]
    net_arcs = [a for a in existing_arcs if a[0] == net_name]
    net_vspecs = [vs for vs in existing_via_specs if vs[0] == net_name]
    net_vias = [v for v in existing_vias if v[0] == net_name]
    if not net_tracks and not net_arcs and not net_vspecs and not net_vias:
        return [[pk] for pk in pks]

    n_layers = len(eb.route_layers)
    all_lays = set(range(n_layers))
    # Items: (layer_idx, buffered_geom, optional_pad_idx)
    cu_items: List[Tuple[int, sh.Geometry, Optional[int]]] = []
    barrels: List[Tuple[Set[int], sh.Geometry]] = []
    tol = 1e-3

    for p_idx, pk in enumerate(pks):
        pinfo = eb.pads[pk]
        for rli, pg in pinfo.cu_polys.items():
            if not pg.is_empty:
                cu_items.append((rli, pg.buffer(tol), p_idx))
        if pinfo.is_pth:
            bg = pinfo.drill_poly if (pinfo.drill_poly is not None and not pinfo.drill_poly.is_empty) else sh.Point(pinfo.xy_mm).buffer(0.1)
            barrels.append((all_lays, bg.buffer(tol)))

    for _nn, rli, w_mm, u_pt, v_pt in net_tracks:
        if 0 <= rli < n_layers and math.hypot(u_pt[0] - v_pt[0], u_pt[1] - v_pt[1]) >= 1e-6:
            cu_items.append((rli, sh.LineString([u_pt, v_pt]).buffer(max(0.5 * w_mm, 0.01) + tol), None))
    for _nn, rli, ag in net_arcs:
        if 0 <= rli < n_layers and ag is not None and not ag.is_empty:
            cu_items.append((rli, ag.buffer(tol), None))

    via_r_def = eb.via_od_um / 2000.0
    if net_vspecs:
        for _nn, vx, vy, v_od, _v_drill, v_lays in net_vspecs:
            barrels.append((all_lays if v_lays is None else v_lays, sh.Point(vx, vy).buffer(max(via_r_def, 0.5 * v_od) + tol)))
    else:
        for _nn, vx, vy in net_vias:
            barrels.append((all_lays, sh.Point(vx, vy).buffer(via_r_def + tol)))

    n_items = len(cu_items)
    if n_items < 2:
        return [[pk] for pk in pks]

    parent = list(range(n_items))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b_: int) -> None:
        ra, rb = find(a), find(b_)
        if ra != rb:
            parent[ra] = rb

    # Group same pad across multiple copper layers (PTH / multi-layer pad)
    pad_first_item: Dict[int, int] = {}
    by_lay: Dict[int, List[int]] = defaultdict(list)
    for idx_i, (rli, _g, p_idx) in enumerate(cu_items):
        by_lay[rli].append(idx_i)
        if p_idx is not None:
            if p_idx in pad_first_item:
                union(pad_first_item[p_idx], idx_i)
            else:
                pad_first_item[p_idx] = idx_i

    for _rli, idxs in by_lay.items():
        if len(idxs) < 2:
            continue
        geoms_l = [cu_items[i][1] for i in idxs]
        tree_l = sh.STRtree(geoms_l)
        for a_i, b_i in tree_l.query(geoms_l, predicate="intersects").T:
            if a_i < b_i:
                union(idxs[a_i], idxs[b_i])

    for v_lays, b_geom in barrels:
        touched: List[int] = []
        for rli in v_lays:
            for idx_i in by_lay.get(rli, ()):
                if cu_items[idx_i][1].intersects(b_geom):
                    touched.append(idx_i)
        if len(touched) >= 2:
            t0 = touched[0]
            for tk in touched[1:]:
                union(t0, tk)

    groups: Dict[int, List[str]] = {}
    for p_idx, pk in enumerate(pks):
        item_idx = pad_first_item.get(p_idx)
        root_k = find(item_idx) if item_idx is not None else -(p_idx + 1)
        groups.setdefault(root_k, []).append(pk)
    return list(groups.values())


def _order_components_mst(eb: ExtractedBoard, comps: Sequence[List[str]]) -> List[List[str]]:
    """Order pad component groups via Prim MST using minimum pairwise pad distance."""
    if len(comps) <= 2:
        return [list(c) for c in comps]
    left = [list(c) for c in comps]
    start = min(left, key=lambda grp: (not any(pk.startswith(("U", "J")) for pk in grp), grp[0]))
    seq = [start]
    left.remove(start)

    def _comp_dist(ca: Sequence[str], cb: Sequence[str]) -> float:
        return min(math.dist(eb.pads[a].xy_mm, eb.pads[b].xy_mm) for a in ca for b in cb)

    while left:
        best_c = min(left, key=lambda c: min(_comp_dist(c, s) for s in seq))
        seq.append(best_c)
        left.remove(best_c)
    return seq


def _smd_pads_connected_to_plane_via(
    eb: ExtractedBoard,
    net_name: str,
    smd_pads: Sequence[str],
    existing_tracks: Sequence[TrackSeg],
    existing_vias: Sequence[ViaPt],
    existing_arcs: Sequence[Tuple[str, int, sh.Geometry]] = (),
    existing_via_specs: Sequence[Tuple[str, float, float, float, float, Optional[Set[int]]]] = (),
) -> Set[str]:
    """Return SMD pad keys on `net_name` already connected via existing copper to a through-via."""
    net_vspecs = [vs for vs in existing_via_specs if vs[0] == net_name and vs[5] is None]
    net_vias = [v for v in existing_vias if v[0] == net_name] if not existing_via_specs else []
    if not net_vspecs and not net_vias:
        return set()
    # Include a synthetic sentinel pad at each through-via; any SMD pad clustered with it is already dropped!
    n_layers = len(eb.route_layers)
    tol = 1e-3
    via_r_def = eb.via_od_um / 2000.0
    via_geoms: List[sh.Geometry] = []
    if net_vspecs:
        for _nn, vx, vy, v_od, _vd, _vl in net_vspecs:
            via_geoms.append(sh.Point(vx, vy).buffer(max(via_r_def, 0.5 * v_od) + tol))
    else:
        for _nn, vx, vy in net_vias:
            via_geoms.append(sh.Point(vx, vy).buffer(via_r_def + tol))
    if not via_geoms:
        return set()

    cu_by_lay: Dict[int, List[sh.Geometry]] = defaultdict(list)
    for _nn, rli, w_mm, u_pt, v_pt in existing_tracks:
        if _nn == net_name and 0 <= rli < n_layers and math.hypot(u_pt[0] - v_pt[0], u_pt[1] - v_pt[1]) >= 1e-6:
            cu_by_lay[rli].append(sh.LineString([u_pt, v_pt]).buffer(max(0.5 * w_mm, 0.01) + tol))
    for _nn, rli, ag in existing_arcs:
        if _nn == net_name and 0 <= rli < n_layers and ag is not None and not ag.is_empty:
            cu_by_lay[rli].append(ag.buffer(tol))

    connected: Set[str] = set()
    for pk in smd_pads:
        pinfo = eb.pads[pk]
        for rli, pg in pinfo.cu_polys.items():
            if pg.is_empty:
                continue
            pg_b = pg.buffer(tol)
            if any(pg_b.intersects(vg) for vg in via_geoms):
                connected.add(pk)
                break
            layer_cu = cu_by_lay.get(rli)
            if not layer_cu:
                continue
            # BFS along same-layer existing copper from pad to any through-via
            seen_idx: Set[int] = set()
            q_g = [pg_b]
            hit_v = False
            while q_g and not hit_v:
                cur_g = q_g.pop()
                for idx_c, cg in enumerate(layer_cu):
                    if idx_c in seen_idx:
                        continue
                    if cur_g.intersects(cg):
                        seen_idx.add(idx_c)
                        if any(cg.intersects(vg) for vg in via_geoms):
                            hit_v = True
                            break
                        q_g.append(cg)
            if hit_v:
                connected.add(pk)
                break
    return connected


def _order_terminals_mst(eb: ExtractedBoard, pad_keys: List[str]) -> List[str]:
    """Order terminals of a multi-pin net via Prim MST from first IC/connector pad."""
    if len(pad_keys) <= 2:
        return list(pad_keys)
    left = list(pad_keys)
    start = min(left, key=lambda pk: (not pk.startswith(("U", "J")), pk))
    seq = [start]
    left.remove(start)
    while left:
        best_p = min(
            left,
            key=lambda p: min(math.dist(eb.pads[p].xy_mm, eb.pads[s].xy_mm) for s in seq),
        )
        seq.append(best_p)
        left.remove(best_p)
    return seq


def _collect_track_keepouts(eb: ExtractedBoard) -> Dict[int, List[sh.Geometry]]:
    if eb.rule_keepouts:
        out: Dict[int, List[sh.Geometry]] = {i: [] for i in range(len(eb.route_layers))}
        for r_idxs, no_tr, _, poly in eb.rule_keepouts:
            if no_tr and not poly.is_empty:
                for li in r_idxs:
                    if li in out:
                        out[li].append(poly)
        return out
    return {li: list(gs) for li, gs in eb.keep_tracks.items()}


def _collect_all_keepouts(eb: ExtractedBoard) -> List[sh.Geometry]:
    if eb.rule_keepouts:
        return [poly for _, no_tr, no_via, poly in eb.rule_keepouts if (no_tr or no_via) and not poly.is_empty]
    out: List[sh.Geometry] = []
    for gs in eb.keep_tracks.values():
        out.extend(gs)
    out.extend(eb.keep_vias)
    return out


def _extract_donor_preseed(
    donor_pcb: Path,
    pcb_path: Path,
    eb: ExtractedBoard,
    cfg: RouteConfig,
    eligible_nets: Optional[Set[str]] = None,
) -> Tuple[List[TrackSeg], List[ViaPt], Set[str]]:
    # Validate every requested donor net key exists on the target board before loading/stamping copper
    target_leaves = {nn.rsplit("/", 1)[-1] for nn in eb.net_ids}
    unknown_keys = [
        dn for dn in sorted(cfg.preseed_donor_nets)
        if dn not in eb.net_ids and dn not in target_leaves
    ]
    if unknown_keys:
        raise ValueError(
            f"preseed_donor_nets references net(s) not present on target board {pcb_path.name}: {unknown_keys}"
        )

    elig = compute_eligible_nets(eb, cfg) if eligible_nets is None else eligible_nets
    excluded_keys: List[str] = []
    for dn in sorted(cfg.preseed_donor_nets):
        matched_nets = [nn for nn in eb.net_ids if nn == dn or nn.rsplit("/", 1)[-1] == dn]
        if matched_nets and any(nn not in elig for nn in matched_nets):
            excluded_keys.append(dn)
    if excluded_keys:
        raise ValueError(
            f"preseed_donor_nets conflicts with route net scope (ignore_nets/include_nets/ignore_net_classes): "
            f"{excluded_keys}"
        )

    k = pcbnew()
    bd_pre = k.LoadBoard(str(donor_pcb.resolve()))
    bt_pre = k.LoadBoard(str(pcb_path))
    d_fps = {fp.GetReference(): fp for fp in bd_pre.GetFootprints()}
    t_fps = {fp.GetReference(): fp for fp in bt_pre.GetFootprints()}
    lid_to_r = {klid: idx for idx, klid in enumerate(eb.route_layer_ids)}

    pre_tracks: List[TrackSeg] = []
    pre_vias: List[ViaPt] = []
    pre_nets: Set[str] = set()
    for tr_d in bd_pre.GetTracks():
        full_nn = tr_d.GetNetname()
        parent_ref = lookup_target_width(full_nn, cfg.preseed_donor_nets)
        if not parent_ref or parent_ref not in d_fps or parent_ref not in t_fps:
            continue
        if full_nn and full_nn not in eb.net_ids:
            raise ValueError(
                f"Donor copper on net {full_nn!r} has no matching net on target board {pcb_path.name}"
            )
        if not full_nn or full_nn not in elig:
            continue
        dfp, tfp = d_fps[parent_ref], t_fps[parent_ref]
        if dfp.IsFlipped() != tfp.IsFlipped():
            continue
        if abs((tfp.GetOrientationDegrees() - dfp.GetOrientationDegrees()) % 360.0) > 0.1:
            continue
        dx_mm = (tfp.GetPosition().x - dfp.GetPosition().x) / NM
        dy_mm = (tfp.GetPosition().y - dfp.GetPosition().y) / NM
        if tr_d.Type() == k.PCB_TRACE_T:
            t_obj = k.Cast_to_PCB_TRACK(tr_d)
            klid = t_obj.GetLayer()
            if klid not in lid_to_r:
                continue
            rli = lid_to_r[klid]
            u_pt = (round(t_obj.GetStart().x / NM + dx_mm, 6), round(t_obj.GetStart().y / NM + dy_mm, 6))
            v_pt = (round(t_obj.GetEnd().x / NM + dx_mm, 6), round(t_obj.GetEnd().y / NM + dy_mm, 6))
            w_mm = round(t_obj.GetWidth() / NM, 4)
            pre_tracks.append((full_nn, rli, w_mm, u_pt, v_pt))
            pre_nets.add(full_nn)
        elif tr_d.Type() == k.PCB_VIA_T:
            v_obj = k.Cast_to_PCB_VIA(tr_d)
            vp = v_obj.GetPosition()
            pre_vias.append((full_nn, round(vp.x / NM + dx_mm, 6), round(vp.y / NM + dy_mm, 6)))
            pre_nets.add(full_nn)
    if (pre_tracks or pre_vias) and not _validate_segments_policy(eb, cfg, pre_tracks, pre_vias):
        raise ValueError(
            f"preseed_donor_nets copper violates hard min_widths_mm or layer_locked_nets policy on {pcb_path.name}"
        )
    return pre_tracks, pre_vias, pre_nets


def _emit_path_to_copper(
    eb: ExtractedBoard,
    net_nm: str,
    pl: List[int],
    wl: List[int],
    vs: List[int],
    tracks: List[TrackSeg],
    vias: List[ViaPt],
    dynamic_via_nodes: Dict[Tuple[str, float, float], int],
    stubs: Sequence[Tuple[int, List[Tuple[float, float]]]] = (),
    *,
    stub_width_mm: Optional[float] = None,
) -> None:
    N = eb.W * eb.H
    sw_mm = (eb.width_um[0] / 1000.0) if stub_width_mm is None else stub_width_mm
    for node, stub in stubs:
        if stub and math.dist(stub[0], stub[1]) > 1e-4:
            tracks.append((net_nm, node // N, sw_mm, stub[0], stub[1]))
    for (a, wa), (b_, wb) in zip(zip(pl, wl), zip(pl[1:], wl[1:])):
        la, ax, ay = node_to_layer_xy(eb, a)
        lb, bx, by = node_to_layer_xy(eb, b_)
        if la == lb:
            tracks.append((net_nm, la, eb.width_um[min(wa, wb)] / 1000.0, (ax, ay), (bx, by)))
    for vu in vs:
        _, vx, vy = node_to_layer_xy(eb, vu)
        vias.append((net_nm, vx, vy))
        dynamic_via_nodes[(net_nm, round(vx, 3), round(vy, 3))] = vu


def _repair_non_pour_opens(
    dr_now: Dict,
    eb: ExtractedBoard,
    kh: KernelHandle,
    eligible_nets: Set[str],
    tracks: List[TrackSeg],
    vias: List[ViaPt],
    dynamic_via_nodes: Dict[Tuple[str, float, float], int],
    lcosts: Sequence[float],
    via_cost: float,
    exact_via_checker: Optional[ExactViaChecker] = None,
    *,
    cfg: Optional[RouteConfig] = None,
    extra_vias: Sequence[ViaPt] = (),
    extra_cu_geoms: Sequence[Tuple[str, int, sh.Geometry]] = (),
) -> bool:
    """Repair non-pour pad/track/via opens strictly within `eligible_nets` and hard width/layer contracts."""
    L = len(eb.route_layers)
    N = eb.W * eb.H
    step_mm = eb.step_um / 1000.0
    eff_cfg = cfg or RouteConfig()
    layer_name_to_ridx = {lname: idx for idx, lname in enumerate(eb.route_layers)}
    changed = False

    for item in dr_now.get("unconnected_items", []):
        its = item.get("items", [])
        if len(its) < 2:
            continue
        d0, d1_s = its[0].get("description", ""), its[1].get("description", "")
        m_p0, m_p1 = PAD_DESC_RE.search(d0), PAD_DESC_RE.search(d1_s)
        if ZONE_DESC_RE.search(d0) or ZONE_DESC_RE.search(d1_s):
            continue
        net_nm = match_known_net(d0, eligible_nets) or match_known_net(d1_s, eligible_nets)
        if not net_nm or net_nm not in eligible_nets or net_nm not in eb.net_ids:
            continue
        bw, ww, lmask_net, _min_w_mm, locked_rli, policy_err = _resolve_net_policy(eb, net_nm, eff_cfg)
        if policy_err is not None:
            continue
        req_w_mm = eb.width_um[bw] / 1000.0
        nid = eb.net_ids[net_nm]
        own_vs = [
            max(0, min(eb.H - 1, int(round((vy - eb.y0_mm) / step_mm)))) * eb.W
            + max(0, min(eb.W - 1, int(round((vx - eb.x0_mm) / step_mm))))
            for vn, vx, vy in list(vias) + list(extra_vias) if vn == net_nm
        ]
        avail_t_now = kh.available(nid, bw)

        mp = m_p0 or m_p1
        if net_nm in eb.plane_nets and mp is not None and locked_rli is None:
            pad_k = f"{mp.group(3)}.{mp.group(1)}"
            if pad_k in eb.pin_nodes:
                st_n, st_stub = eb.pin_nodes[pad_k]
                if avail_t_now[st_n]:
                    p, w, via_u = kh.route_plane_drop(
                        nid, st_n, bw, 1e5, list(lcosts), 16.0, np.asarray(own_vs, np.int32), target_mask=None,
                    )
                    if len(p) > 0 and via_u >= 0:
                        pl, wl = p.tolist(), w.tolist()
                        kh.paint(np.asarray(pl + [via_u], np.int32), np.asarray(wl + [kh.K], np.int32), +1)
                        _emit_path_to_copper(
                            eb, net_nm, pl, wl, [via_u], tracks, vias, dynamic_via_nodes, [(st_n, st_stub)],
                            stub_width_mm=req_w_mm,
                        )
                        changed = True
                        continue

        def item_node(it_obj: Dict, m_pad) -> Optional[Tuple[int, List[Tuple[float, float]]]]:
            if m_pad:
                pk = f"{m_pad.group(3)}.{m_pad.group(1)}"
                if pk in eb.pin_nodes and avail_t_now[eb.pin_nodes[pk][0]]:
                    nd, st = eb.pin_nodes[pk]
                    if locked_rli is not None and (nd // N) != locked_rli:
                        pass
                    elif (not st) or exact_via_checker is None or exact_via_checker.segment_ok(
                        net_nm, nd // N, st[0], st[1], req_w_mm
                    ):
                        return (nd, st)
            desc = it_obj.get("description", "")
            cand_layers = [idx for lname, idx in layer_name_to_ridx.items() if lname in desc] or list(range(L))
            if locked_rli is not None:
                cand_layers = [li for li in cand_layers if li == locked_rli]
            if not cand_layers:
                return None
            pos = it_obj.get("pos", {})
            if "x" in pos and "y" in pos:
                tx_pos, ty_pos = float(pos["x"]), float(pos["y"])
                # KiCad DRC reports a PCB_ARC's circle center in `pos`, not a point on the arc copper
                if desc.startswith("Track (arc)"):
                    arc_cands = [
                        (g_li, ag) for g_nn, g_li, ag in extra_cu_geoms
                        if g_nn == net_nm and g_li in cand_layers and ag is not None and not ag.is_empty
                    ]
                    if not arc_cands:
                        return None
                    _, best_arc = min(arc_cands, key=lambda pair: pair[1].distance(sh.Point(tx_pos, ty_pos)))
                    rp = best_arc.representative_point()
                    tx_pos, ty_pos = float(rp.x), float(rp.y)
                gx = max(1, min(eb.W - 2, int(round((tx_pos - eb.x0_mm) / step_mm))))
                gy = max(1, min(eb.H - 2, int(round((ty_pos - eb.y0_mm) / step_mm))))
                for rad in range(0, 4):
                    for dy in range(-rad, rad + 1):
                        for dx in range(-rad, rad + 1):
                            ix, iy = gx + dx, gy + dy
                            if not (1 <= ix < eb.W - 1 and 1 <= iy < eb.H - 1):
                                continue
                            for li in cand_layers:
                                nd = li * N + iy * eb.W + ix
                                if avail_t_now[nd]:
                                    stub = (
                                        [(tx_pos, ty_pos), (eb.x0_mm + ix * step_mm, eb.y0_mm + iy * step_mm)]
                                        if rad > 0 or math.hypot(tx_pos - (eb.x0_mm + ix * step_mm), ty_pos - (eb.y0_mm + iy * step_mm)) > 1e-4
                                        else []
                                    )
                                    if stub and exact_via_checker is not None:
                                        if not exact_via_checker.segment_ok(net_nm, li, stub[0], stub[1], req_w_mm):
                                            continue
                                    return (nd, stub)
            return None

        n_a = item_node(its[0], m_p0)
        n_b = item_node(its[1], m_p1)
        if n_a is None or n_b is None:
            continue
        p, w = kh.route_branch(
            nid, np.array([n_a[0]], np.int32), n_b[0],
            bw, ww, lmask_net, 1e5, list(lcosts), 1.15, via_cost,
            np.asarray(own_vs, np.int32),
        )
        if len(p) == 0:
            continue
        pl, wl = p.tolist(), w.tolist()
        vs = [a % N for a, b_ in zip(pl, pl[1:]) if (a // N) != (b_ // N)]
        cand_segs: List[TrackSeg] = []
        cand_vias: List[ViaPt] = []
        _emit_path_to_copper(eb, net_nm, pl, wl, vs, cand_segs, cand_vias, {}, (n_a, n_b), stub_width_mm=req_w_mm)
        if not _validate_segments_policy(eb, eff_cfg, cand_segs, cand_vias):
            continue
        kh.paint(np.asarray(pl + vs, np.int32), np.asarray(wl + [kh.K] * len(vs), np.int32), +1)
        _emit_path_to_copper(
            eb, net_nm, pl, wl, vs, tracks, vias, dynamic_via_nodes, (n_a, n_b),
            stub_width_mm=req_w_mm,
        )
        changed = True
    return changed


def _reroute_and_verify_ripped_nets(
    eb: ExtractedBoard,
    cfg: RouteConfig,
    lcosts: Sequence[float],
    track_keepouts: Dict[int, List[sh.Geometry]],
    rem_tracks: List[TrackSeg],
    rem_vias: List[ViaPt],
    txn_checker: ExactViaChecker,
    blockers: Sequence[str],
    *,
    max_rip_iters: Optional[int] = None,
    extra_tracks: Sequence[TrackSeg] = (),
    extra_vias: Sequence[ViaPt] = (),
    extra_cu_geoms: Sequence[Tuple[str, int, sh.Geometry]] = (),
    extra_via_specs: Sequence[Tuple[str, float, float, float, float, Optional[Set[int]]]] = (),
) -> Optional[Tuple[List[TrackSeg], List[ViaPt]]]:
    """Atomically reroute `blockers` around committed bridge copper and verify geometry + hard width/layer contracts."""
    N = eb.W * eb.H
    ripped_set = set(blockers)

    if any(
        rn not in eb.net_ids
        or len(eb.net_pads.get(rn, ())) < 2
        or any(pk not in eb.pin_nodes for pk in eb.net_pads.get(rn, ()))
        for rn in blockers
    ):
        return None

    rip_policies: Dict[str, Tuple[int, int, int, Optional[float], Optional[int]]] = {}
    for rn in blockers:
        bw_r, ww_r, lmask_r, min_w_r, locked_rli, pol_err = _resolve_net_policy(eb, rn, cfg)
        if pol_err is not None:
            return None
        rip_policies[rn] = (bw_r, ww_r, lmask_r, min_w_r, locked_rli)

    rip_order = sorted(
        blockers,
        key=lambda nn: (-(lookup_target_width(nn, cfg.target_widths_mm) or 0.0), -len(eb.net_pads[nn]), nn),
    )
    rip_seqs = {rn: _order_terminals_mst(eb, eb.net_pads[rn]) for rn in rip_order}
    max_ww = max((rip_policies[rn][1] for rn in rip_order), default=0)
    rip_routed: Dict[str, Tuple[np.ndarray, np.ndarray, List[Tuple[List[int], List[int]]], List[int]]] = {}
    rip_solved = False
    rng_rip = random.Random(cfg.seed + len(rip_order) * 97)

    with rebuild_kh_with_copper(
        eb,
        list(rem_tracks) + list(extra_tracks),
        list(rem_vias) + (list(extra_vias) if not extra_via_specs else []),
        cushion_mm=0.011,
        max_width_idx=max_ww,
        extra_cu_geoms=extra_cu_geoms,
        extra_via_specs=extra_via_specs,
    ) as kh_rip:
        def _solve_rip_net(rn: str, present: float, hf: float, vcost_now: float):
            nid_r = eb.net_ids[rn]
            seq_r = rip_seqs[rn]
            bw_r, ww_r, lmask_r, _min_w_r, locked_rli = rip_policies[rn]
            # Never silently relax hard min_widths_mm or layer_locked_nets
            if locked_rli is not None:
                if any((eb.pin_nodes[pk][0] // N) != locked_rli for pk in seq_r):
                    return None
            sources = [eb.pin_nodes[seq_r[0]][0]]
            own_vs: List[int] = []
            paths_r: List[Tuple[List[int], List[int]]] = []
            all_pts: List[int] = []
            all_ws: List[int] = []
            for pk in seq_r[1:]:
                goal = eb.pin_nodes[pk][0]
                if goal in sources:
                    continue
                p, w = kh_rip.route_branch(
                    nid_r, np.asarray(sources, np.int32), goal, bw_r, ww_r, lmask_r,
                    present, list(lcosts), hf, vcost_now, np.asarray(own_vs, np.int32),
                    turn_cost=cfg.turn_cost,
                )
                if len(p) == 0:
                    return None
                pl, wl = p.tolist(), w.tolist()
                sources.extend(pl)
                if len(pl) > 1:
                    paths_r.append((pl, wl))
                    all_pts.extend(pl)
                    all_ws.extend(wl)
                    for a, b_ in zip(pl, pl[1:]):
                        if (a // N) != (b_ // N):
                            own_vs.append(a % N)
            return (
                np.asarray(all_pts + own_vs, dtype=np.int32),
                np.asarray(all_ws + [kh_rip.K] * len(own_vs), dtype=np.int32),
                paths_r,
                own_vs,
            )

        n_iters = max_rip_iters if max_rip_iters is not None else (1 if len(rip_order) == 1 else (20 if len(rip_order) >= 4 else 14))
        order_now = list(rip_order)
        best_rc = 10**9
        stag_r = 0
        for rit in range(n_iters):
            if rit > 0 and len(order_now) > 1:
                rng_rip.shuffle(order_now)
            present_r = 1e5 if (len(rip_order) == 1 or rit >= 6) else (6.0 + 10.0 * rit)
            hf_r = 1.25 if rit < 5 else 1.15
            vcost_r = cfg.via_cost if rit < 8 else max(10.0, cfg.via_cost * 0.65)
            for rn in order_now:
                if rn in rip_routed:
                    kh_rip.paint(rip_routed[rn][0], rip_routed[rn][1], -1)
                res_r = _solve_rip_net(rn, present_r, hf_r, vcost_r)
                if res_r is None and present_r >= 1e5:
                    res_r = _solve_rip_net(rn, 120.0, 1.35, vcost_r)
                if res_r is not None:
                    rip_routed[rn] = res_r
                if rn in rip_routed:
                    kh_rip.paint(rip_routed[rn][0], rip_routed[rn][1], +1)
            if len(rip_routed) < len(rip_order):
                continue
            kh_rip.decay(0.95)
            tot_c = 0
            for rn in rip_order:
                kh_rip.paint(rip_routed[rn][0], rip_routed[rn][1], -1)
                tot_c += kh_rip.conflicts(rip_routed[rn][0], rip_routed[rn][1], 1.2)
                kh_rip.paint(rip_routed[rn][0], rip_routed[rn][1], +1)
            if tot_c == 0:
                rip_solved = True
                break
            if tot_c < best_rc:
                best_rc = tot_c
                stag_r = 0
            else:
                stag_r += 1
                if rit >= 8 and stag_r >= 6:
                    break

    if not rip_solved:
        return None

    new_tracks: List[TrackSeg] = []
    new_vias: List[ViaPt] = []
    for rn in rip_order:
        _, _, paths_r, own_vs = rip_routed[rn]
        bw_r, _ = _select_width_classes(eb, rn, cfg.target_widths_mm, cfg.min_widths_mm)
        stub_w = eb.width_um[bw_r] / 1000.0
        for pk in rip_seqs[rn]:
            node, stub = eb.pin_nodes[pk]
            if stub and math.dist(stub[0], stub[1]) > 1e-4:
                new_tracks.append((rn, node // N, stub_w, stub[0], stub[1]))
        for pl, wl in paths_r:
            for (a, wa), (b_, wb) in zip(zip(pl, wl), zip(pl[1:], wl[1:])):
                la, ax, ay = node_to_layer_xy(eb, a)
                lb, bx, by = node_to_layer_xy(eb, b_)
                if la == lb:
                    new_tracks.append((rn, la, eb.width_um[min(wa, wb)] / 1000.0, (ax, ay), (bx, by)))
        for vu in own_vs:
            _, vxn, vyn = node_to_layer_xy(eb, vu)
            new_vias.append((rn, vxn, vyn))

    def _miter_new_tracks(segs: List[TrackSeg]) -> Optional[List[TrackSeg]]:
        if audit_octilinear_angles(segs)[0] == 0:
            return segs
        out_s: List[TrackSeg] = []
        for s_net, s_li, s_w, s_u, s_v in segs:
            if audit_octilinear_angles([(s_net, s_li, s_w, s_u, s_v)])[0] == 0:
                out_s.append((s_net, s_li, s_w, s_u, s_v))
                continue
            chosen: Optional[List[Tuple[Tuple[float, float], Tuple[float, float]]]] = None
            for pts in octilinear_dogleg(s_u, s_v):
                legs = [
                    (a, b_) for a, b_ in zip(pts, pts[1:])
                    if math.hypot(b_[0] - a[0], b_[1] - a[1]) >= 1e-5
                ]
                if legs and all(txn_checker.segment_ok(s_net, s_li, a, b_, s_w, tol_mm=0.005) for a, b_ in legs):
                    chosen = legs
                    break
            if chosen is None:
                return None
            for a, b_ in chosen:
                out_s.append((s_net, s_li, s_w, a, b_))
        return out_s

    new_tracks = simplify_collinear_tracks(new_tracks, new_vias)
    if cfg.enforce_octilinear:
        mitered = _miter_new_tracks(new_tracks)
        if mitered is None:
            return None
        new_tracks = simplify_collinear_tracks(mitered, new_vias)
    rip_target_widths = {
        rn: tw for rn in rip_order
        for tw in [lookup_target_width(rn, cfg.target_widths_mm)]
        if tw is not None
    }
    if rip_target_widths:
        all_w, _ = widen_tracks_continuous(
            eb, rem_tracks + new_tracks, rem_vias + new_vias, rip_target_widths,
            protect_nets=[nm for nm in eb.net_ids if nm not in ripped_set],
            extra_tracks=extra_tracks,
            extra_vias=extra_vias,
            extra_cu_geoms=extra_cu_geoms,
            extra_via_specs=extra_via_specs,
        )
        new_tracks = [s for s in all_w if s[0] in ripped_set]
        new_tracks = simplify_collinear_tracks(new_tracks, new_vias)
        if cfg.enforce_octilinear:
            mitered = _miter_new_tracks(new_tracks)
            if mitered is None:
                return None
            new_tracks = simplify_collinear_tracks(mitered, new_vias)

    non_oct_new, _ = audit_octilinear_angles(new_tracks)
    if non_oct_new != 0:
        return None
    if not _validate_segments_policy(eb, cfg, new_tracks, new_vias):
        return None
    for v_net, v_x, v_y in new_vias:
        if not txn_checker.ok(v_net, sh.Point(v_x, v_y), tol_mm=0.005):
            return None
        txn_checker.add_via(v_net, v_x, v_y)
    for s_net, s_li, s_w, s_u, s_v in new_tracks:
        if not txn_checker.segment_ok(s_net, s_li, s_u, s_v, s_w, tol_mm=0.005):
            return None
        txn_checker.add_segment(s_net, s_u, s_v, s_w, layer_ridx=s_li)
    return new_tracks, new_vias


def _ripup_and_heal_trapped_islands(
    b_ref: Any,
    eb: ExtractedBoard,
    open_pour_nets: Sequence[str],
    tracks: List[TrackSeg],
    vias: List[ViaPt],
    *,
    cfg: RouteConfig,
    lcosts: Sequence[float],
    track_keepouts: Dict[int, List[sh.Geometry]],
    protected_nets: Set[str],
    max_islands: int = 16,
    stats: Optional[Dict[str, int]] = None,
    failed_island_keys: Optional[Set[Tuple[str, float, float]]] = None,
    preserved: Optional[PreservedCopper] = None,
) -> bool:
    """Stage 3: targeted rip-up & atomic re-route (3a via, 3b same-layer seam, 3c 4-net mini-negotiation)."""
    lid_to_ridx = {klid: idx for idx, klid in enumerate(eb.route_layer_ids)}
    p_tracks: Sequence[TrackSeg] = preserved.tracks if preserved is not None else ()
    p_vias: Sequence[ViaPt] = preserved.vias if preserved is not None else ()
    p_arcs: Sequence[Tuple[str, int, sh.Geometry]] = preserved.arc_polys if preserved is not None else ()
    p_vspecs: Sequence[Tuple[str, float, float, float, float, Optional[Set[int]]]] = (
        preserved.via_specs if preserved is not None else ()
    )
    healed_any = False
    attempts = 0

    def _pick_tie_stub(
        checker: ExactViaChecker,
        net_nm: str,
        sub_by_layer_: Mapping[int, sh.Geometry],
        sub_layers: Sequence[int],
        vx: float,
        vy: float,
        *,
        seg_w_mm: float,
        allowed_layers: Set[int],
    ) -> Optional[List[TrackSeg]]:
        # Direct overlap on any allowed sub_layer means the via lands directly inside the island copper
        for rli in sub_layers:
            if rli not in allowed_layers:
                continue
            sg_l = sub_by_layer_.get(rli)
            if sg_l is not None and not sg_l.is_empty and sh.contains_xy(sg_l, vx, vy):
                return []
        v_pt = (round(vx, 6), round(vy, 6))
        v_sh = sh.Point(vx, vy)
        for rli in sub_layers:
            if rli not in allowed_layers:
                continue
            sg_l = sub_by_layer_.get(rli)
            if sg_l is None or sg_l.is_empty:
                continue
            p_on = nearest_points(sg_l, v_sh)[0]
            u_pt = (round(p_on.x, 6), round(p_on.y, 6))
            for pts in octilinear_dogleg(u_pt, v_pt):
                legs = list(zip(pts, pts[1:]))
                if all(checker.segment_ok(net_nm, rli, a, b_, seg_w_mm, tol_mm=0.005) for a, b_ in legs):
                    return [
                        (net_nm, rli, seg_w_mm, a, b_)
                        for a, b_ in legs
                        if math.hypot(b_[0] - a[0], b_[1] - a[1]) >= 1e-6
                    ]
        return None

    for net_nm in open_pour_nets:
        if attempts >= max_islands:
            break
        if net_nm not in eb.net_ids:
            continue
        bw_p, _ww_p, lmask_p, min_w_p, locked_rli_p, pol_err_p = _resolve_net_policy(eb, net_nm, cfg)
        if pol_err_p is not None:
            continue
        net_w_mm = max(
            eb.width_um[bw_p] / 1000.0,
            float(min_w_p) if min_w_p is not None else 0.0,
        )
        vias_allowed_p = locked_rli_p is None
        allowed_layers_p = {locked_rli_p} if locked_rli_p is not None else set(range(len(eb.route_layers)))

        cu_items, comp_list = build_copper_components(b_ref, eb, net_nm, vias=list(vias) + list(p_vias))
        if len(comp_list) < 2:
            continue

        def _comp_by_layer(c_ids: Sequence[int]) -> Dict[int, sh.Geometry]:
            grouped: Dict[int, List[sh.Geometry]] = defaultdict(list)
            for ci in c_ids:
                klid, g = cu_items[ci]
                if klid in lid_to_ridx and not g.is_empty:
                    grouped[lid_to_ridx[klid]].append(g)
            return {rli: sh.unary_union(gs) for rli, gs in grouped.items()}

        main_geom = sh.unary_union([cu_items[i][1] for i in comp_list[0]])
        main_by_layer = _comp_by_layer(comp_list[0])

        def _merge_healed(sub_geom_: sh.Geometry, sub_by_layer_: Dict[int, sh.Geometry]) -> None:
            nonlocal main_geom
            main_geom = sh.unary_union([main_geom, sub_geom_])
            for rli_m, sg_m in sub_by_layer_.items():
                main_by_layer[rli_m] = sh.unary_union([main_by_layer[rli_m], sg_m]) if rli_m in main_by_layer else sg_m

        t_s3_start = time.perf_counter()
        for sub_comp in comp_list[1:]:
            if attempts >= max_islands or (time.perf_counter() - t_s3_start) > 18.0:
                break
            sub_geom = sh.unary_union([cu_items[i][1] for i in sub_comp])
            sub_by_layer = _comp_by_layer(sub_comp)
            sub_layers = list(sub_by_layer.keys())
            if sub_geom.is_empty or not sub_layers:
                continue
            rp_s = sub_geom.representative_point()
            isl_key = (net_nm, round(rp_s.x, 1), round(rp_s.y, 1))
            if failed_island_keys is not None and isl_key in failed_island_keys:
                continue
            attempts += 1
            healed_sub = False

            # Stage 3a: Opposite-layer through-via rip-up & heal (0-3 blockers)
            # Never emit through-vias when net_nm is locked to a single routing layer!
            candidates = (
                find_blocking_candidates_for_island(
                    net_nm,
                    sub_geom,
                    sub_layers,
                    main_by_layer,
                    eb,
                    list(tracks) + list(p_tracks),
                    list(vias) + list(p_vias),
                    protected_nets=sorted(protected_nets),
                    board=b_ref,
                    max_search_dist_mm=1.4,
                    max_results=5,
                    min_width_mm=net_w_mm,
                )
                if vias_allowed_p
                else []
            )
            for vx, vy, blockers in candidates:
                if (time.perf_counter() - t_s3_start) > 18.0:
                    break
                ripped_set = set(blockers)
                rem_tracks = [t for t in tracks if t[0] not in ripped_set] if ripped_set else list(tracks)
                rem_vias = [v for v in vias if v[0] not in ripped_set] if ripped_set else list(vias)
                txn_checker = ExactViaChecker.from_copper(
                    eb,
                    rem_tracks + list(p_tracks),
                    rem_vias,
                    extra_cu_geoms=p_arcs,
                    extra_via_specs=p_vspecs,
                )
                if not txn_checker.ok(net_nm, sh.Point(vx, vy), tol_mm=0.005):
                    continue
                tie_stub = _pick_tie_stub(
                    txn_checker,
                    net_nm,
                    sub_by_layer,
                    sub_layers,
                    vx,
                    vy,
                    seg_w_mm=net_w_mm,
                    allowed_layers=allowed_layers_p,
                )
                if tie_stub is None:
                    continue
                if not _validate_segments_policy(eb, cfg, tie_stub, [(net_nm, vx, vy)]):
                    continue

                rem_vias.append((net_nm, vx, vy))
                txn_checker.add_via(net_nm, vx, vy)
                for seg in tie_stub:
                    rem_tracks.append(seg)
                    txn_checker.add_segment(net_nm, seg[3], seg[4], seg[2], layer_ridx=seg[1])

                if not blockers:
                    tracks[:] = rem_tracks
                    vias[:] = rem_vias
                    _merge_healed(sub_geom, sub_by_layer)
                    if stats is not None:
                        stats["stage3_healed"] = stats.get("stage3_healed", 0) + 1
                    print(
                        f"  [self-heal:S3a] bridged {net_nm} island via ({vx:.3f},{vy:.3f}) (0 nets ripped, stub={len(tie_stub)})",
                        file=sys.stderr,
                        flush=True,
                    )
                    healed_any = True
                    healed_sub = True
                    break

                rerouted = _reroute_and_verify_ripped_nets(
                    eb, cfg, lcosts, track_keepouts, rem_tracks, rem_vias, txn_checker, blockers,
                    extra_tracks=p_tracks, extra_vias=p_vias, extra_cu_geoms=p_arcs, extra_via_specs=p_vspecs,
                )
                if rerouted is None:
                    print(
                        f"  [self-heal:S3a] rollback {net_nm} ({vx:.3f},{vy:.3f}): could not cleanly reroute {blockers}",
                        file=sys.stderr,
                        flush=True,
                    )
                    continue
                new_tracks, new_vias = rerouted
                tracks[:] = rem_tracks + new_tracks
                vias[:] = rem_vias + new_vias
                _merge_healed(sub_geom, sub_by_layer)
                if stats is not None:
                    stats["stage3_healed"] = stats.get("stage3_healed", 0) + 1
                    stats["stage3_nets_rerouted"] = stats.get("stage3_nets_rerouted", 0) + len(blockers)
                print(
                    f"  [self-heal:S3a] healed {net_nm} island via ({vx:.3f},{vy:.3f}); rerouted {blockers} (stub={len(tie_stub)})",
                    file=sys.stderr,
                    flush=True,
                )
                healed_any = True
                healed_sub = True
                break

            if healed_sub:
                continue

            # Stage 3b: Same-layer seam bridging across split F.Cu/B.Cu pours separated by 0-3 signal tracks
            seam_cands = find_same_layer_seam_candidates(
                net_nm,
                sub_by_layer,
                main_by_layer,
                eb,
                list(tracks) + list(p_tracks),
                list(vias) + list(p_vias),
                protected_nets=sorted(protected_nets),
                max_seam_dist_mm=3.5,
                max_blocking_nets=3,
                max_results=6,
                min_width_mm=net_w_mm,
                layer_mask=lmask_p,
            )
            for rli_s, legs, blockers in seam_cands:
                if rli_s not in allowed_layers_p:
                    continue
                cand_seam_segs = [(net_nm, rli_s, net_w_mm, a_pt, b_pt) for a_pt, b_pt in legs]
                if not _validate_segments_policy(eb, cfg, cand_seam_segs):
                    continue
                ripped_set = set(blockers)
                rem_tracks = [t for t in tracks if t[0] not in ripped_set] if ripped_set else list(tracks)
                rem_vias = [v for v in vias if v[0] not in ripped_set] if ripped_set else list(vias)
                txn_checker = ExactViaChecker.from_copper(
                    eb,
                    rem_tracks + list(p_tracks),
                    rem_vias,
                    extra_cu_geoms=p_arcs,
                    extra_via_specs=p_vspecs,
                )
                if not all(txn_checker.segment_ok(net_nm, rli_s, a, b_, net_w_mm, tol_mm=0.005) for a, b_ in legs):
                    continue
                for a_pt, b_pt in legs:
                    rem_tracks.append((net_nm, rli_s, net_w_mm, a_pt, b_pt))
                    txn_checker.add_segment(net_nm, a_pt, b_pt, net_w_mm, layer_ridx=rli_s)
                if not blockers:
                    tracks[:] = rem_tracks
                    vias[:] = rem_vias
                    _merge_healed(sub_geom, sub_by_layer)
                    if stats is not None:
                        stats["stage3_healed"] = stats.get("stage3_healed", 0) + 1
                        stats["stage3_seam_bridges"] = stats.get("stage3_seam_bridges", 0) + 1
                    print(
                        f"  [self-heal:S3b] seam-bridged {net_nm} on {eb.route_layers[rli_s]} (0 nets ripped, legs={len(legs)})",
                        file=sys.stderr,
                        flush=True,
                    )
                    healed_any = True
                    healed_sub = True
                    break

                rerouted = _reroute_and_verify_ripped_nets(
                    eb, cfg, lcosts, track_keepouts, rem_tracks, rem_vias, txn_checker, blockers,
                    extra_tracks=p_tracks, extra_vias=p_vias, extra_cu_geoms=p_arcs, extra_via_specs=p_vspecs,
                )
                if rerouted is None:
                    continue
                new_tracks, new_vias = rerouted
                tracks[:] = rem_tracks + new_tracks
                vias[:] = rem_vias + new_vias
                _merge_healed(sub_geom, sub_by_layer)
                if stats is not None:
                    stats["stage3_healed"] = stats.get("stage3_healed", 0) + 1
                    stats["stage3_seam_bridges"] = stats.get("stage3_seam_bridges", 0) + 1
                    stats["stage3_nets_rerouted"] = stats.get("stage3_nets_rerouted", 0) + len(blockers)
                print(
                    f"  [self-heal:S3b] seam-bridged {net_nm} on {eb.route_layers[rli_s]}; rerouted {blockers}",
                    file=sys.stderr,
                    flush=True,
                )
                healed_any = True
                healed_sub = True
                break

            if healed_sub:
                continue

            # Stage 3c: Targeted 1-island mini-negotiation ripping up to 4 local blocking nets
            local_blockers = find_local_blocking_nets_for_island(
                net_nm,
                sub_geom,
                main_geom,
                eb,
                tracks,
                vias,
                protected_nets=sorted(protected_nets),
                search_radius_mm=2.5,
                max_nets=4,
            )
            if not local_blockers:
                continue
            sizes_to_try: List[int] = []
            for k_try in (len(local_blockers), min(3, len(local_blockers))):
                if k_try >= 2 and k_try not in sizes_to_try:
                    sizes_to_try.append(k_try)
            if not sizes_to_try:
                sizes_to_try = [len(local_blockers)]

            for k_try in sizes_to_try:
                rip_nets = local_blockers[:k_try]
                ripped_set = set(rip_nets)
                rem_tracks = [t for t in tracks if t[0] not in ripped_set]
                rem_vias = [v for v in vias if v[0] not in ripped_set]
                txn_checker = ExactViaChecker.from_copper(
                    eb,
                    rem_tracks + list(p_tracks),
                    rem_vias,
                    extra_cu_geoms=p_arcs,
                    extra_via_specs=p_vspecs,
                )

                bridged_in_cleared = False
                # (i) Direct opposite-layer via in cleared space (only if vias allowed for net_nm)
                if vias_allowed_p:
                    free_vias = find_blocking_candidates_for_island(
                        net_nm, sub_geom, sub_layers, main_by_layer, eb, rem_tracks + list(p_tracks), rem_vias + list(p_vias),
                        protected_nets=sorted(protected_nets), max_search_dist_mm=1.6,
                        max_blocking_nets=0, max_results=3, min_width_mm=net_w_mm,
                    )
                    for vx, vy, b0 in free_vias:
                        if b0 or not txn_checker.ok(net_nm, sh.Point(vx, vy), tol_mm=0.005):
                            continue
                        tie_stub = _pick_tie_stub(
                            txn_checker,
                            net_nm,
                            sub_by_layer,
                            sub_layers,
                            vx,
                            vy,
                            seg_w_mm=net_w_mm,
                            allowed_layers=allowed_layers_p,
                        )
                        if tie_stub is None:
                            continue
                        if not _validate_segments_policy(eb, cfg, tie_stub, [(net_nm, vx, vy)]):
                            continue
                        rem_vias.append((net_nm, vx, vy))
                        txn_checker.add_via(net_nm, vx, vy)
                        for seg in tie_stub:
                            rem_tracks.append(seg)
                            txn_checker.add_segment(net_nm, seg[3], seg[4], seg[2], layer_ridx=seg[1])
                        bridged_in_cleared = True
                        break

                # (ii) Direct same-layer seam bridge in cleared space
                if not bridged_in_cleared:
                    free_seams = find_same_layer_seam_candidates(
                        net_nm, sub_by_layer, main_by_layer, eb, rem_tracks + list(p_tracks), rem_vias + list(p_vias),
                        protected_nets=sorted(protected_nets), max_seam_dist_mm=4.0,
                        max_blocking_nets=0, max_results=3, min_width_mm=net_w_mm, layer_mask=lmask_p,
                    )
                    for rli_s, legs, b0 in free_seams:
                        if b0 or rli_s not in allowed_layers_p:
                            continue
                        cand_seam_segs = [(net_nm, rli_s, net_w_mm, a_pt, b_pt) for a_pt, b_pt in legs]
                        if not _validate_segments_policy(eb, cfg, cand_seam_segs):
                            continue
                        if not all(txn_checker.segment_ok(net_nm, rli_s, a, b_, net_w_mm, tol_mm=0.005) for a, b_ in legs):
                            continue
                        for a_pt, b_pt in legs:
                            rem_tracks.append((net_nm, rli_s, net_w_mm, a_pt, b_pt))
                            txn_checker.add_segment(net_nm, a_pt, b_pt, net_w_mm, layer_ridx=rli_s)
                        bridged_in_cleared = True
                        break

                # (iii) Fine 60 um 2-layer octilinear BFS in cleared space
                if not bridged_in_cleared:
                    bfs_segs: List[TrackSeg] = []
                    bfs_vias: List[ViaPt] = []
                    if local_fine_bridge(
                        eb, net_nm, sub_geom, sub_layers, main_by_layer, txn_checker,
                        emit_seg=lambda la, u_p, v_p, w_m: bfs_segs.append((net_nm, la, w_m, u_p, v_p)),
                        emit_via=lambda vx_, vy_: bfs_vias.append((net_nm, vx_, vy_)),
                        sub_by_layer=sub_by_layer, half_w=8.0, step=0.06, width_mm=net_w_mm,
                        layer_mask=lmask_p, allow_vias=vias_allowed_p,
                    ):
                        if _validate_segments_policy(eb, cfg, bfs_segs, bfs_vias):
                            rem_tracks.extend(bfs_segs)
                            rem_vias.extend(bfs_vias)
                            bridged_in_cleared = True

                if not bridged_in_cleared:
                    continue

                rerouted = _reroute_and_verify_ripped_nets(
                    eb, cfg, lcosts, track_keepouts, rem_tracks, rem_vias, txn_checker, rip_nets,
                    max_rip_iters=28,
                    extra_tracks=p_tracks, extra_vias=p_vias, extra_cu_geoms=p_arcs, extra_via_specs=p_vspecs,
                )
                if rerouted is None:
                    print(
                        f"  [self-heal:S3c] rollback {net_nm} mini-negotiate over {rip_nets}",
                        file=sys.stderr,
                        flush=True,
                    )
                    continue
                new_tracks, new_vias = rerouted
                tracks[:] = rem_tracks + new_tracks
                vias[:] = rem_vias + new_vias
                _merge_healed(sub_geom, sub_by_layer)
                if stats is not None:
                    stats["stage3_healed"] = stats.get("stage3_healed", 0) + 1
                    stats["stage3_mini_neg"] = stats.get("stage3_mini_neg", 0) + 1
                    stats["stage3_nets_rerouted"] = stats.get("stage3_nets_rerouted", 0) + len(rip_nets)
                print(
                    f"  [self-heal:S3c] mini-negotiated {net_nm} island; rerouted {rip_nets}",
                    file=sys.stderr,
                    flush=True,
                )
                healed_any = True
                healed_sub = True
                break

            if (not healed_sub) and failed_island_keys is not None:
                failed_island_keys.add(isl_key)

    return healed_any


def route_inmem(
    eb: ExtractedBoard,
    cfg: Optional[RouteConfig] = None,
    *,
    preseeded_tracks: Sequence[TrackSeg] = (),
    preseeded_vias: Sequence[ViaPt] = (),
    preseeded_net_names: Optional[Set[str]] = None,
    fixed_copper_tracks: Sequence[TrackSeg] = (),
    fixed_copper_vias: Sequence[ViaPt] = (),
    fixed_copper_arcs: Sequence[Tuple[str, int, sh.Geometry]] = (),
    fixed_copper_via_specs: Sequence[Tuple[str, float, float, float, float, Optional[Set[int]]]] = (),
    phys_guide: Optional[PhysarumGuide] = None,
    slime_plan: Optional[SlimePlan] = None,
    diff_pair_hops: Sequence[Any] = (),
    diff_pair_fascicles: Sequence[Any] = (),
    demoted_pair_partners: Optional[Mapping[str, str]] = None,
    hs_return_nets: Optional[Set[str]] = None,
    on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
    cancel_event: Optional[Any] = None,
) -> InMemRouteResult:
    """Pure KiCad-independent in-memory routing pipeline returning `InMemRouteResult`.

    Honors `cfg.ignore_nets`, `cfg.include_nets`, `cfg.ignore_net_classes`, hard width/layer
    contracts, cooperative `cancel_event`, `on_progress`, and emits structured `UnroutedNetFailure` entries.
    """
    raw_cfg = (cfg or RouteConfig()).validate()
    eff_cfg = auto_configure_board(eb, raw_cfg)
    L = len(eb.route_layers)
    N = eb.W * eb.H
    all_layers_mask = (1 << L) - 1
    lcosts = default_layer_costs(L, eff_cfg)
    eligible_nets: Set[str] = compute_eligible_nets(eb, eff_cfg)
    preseeded_tracks = [t for t in preseeded_tracks if t[0] in eligible_nets]
    preseeded_vias = [v for v in preseeded_vias if v[0] in eligible_nets]
    preseeded_set: Set[str] = {n for n in (preseeded_net_names or ()) if n in eligible_nets}
    failures: List[UnroutedNetFailure] = []
    has_policy_failure = False

    for fb_pad in eb.pin_node_fallbacks:
        pinfo = eb.pads.get(fb_pad)
        failures.append(UnroutedNetFailure(
            net_name=pinfo.net if pinfo else "",
            failure_type="pin_escape_fallback",
            category="RULES",
            retryable=False,
            permanent_blocker=False,
            description=f"Pad {fb_pad} fell back to an unverified escape cell",
        ))

    _ = demoted_pair_partners  # retired: demoted pairs now share their SlimeCorridor + FascicleSpine naturally
    from slime.nets import is_rf_or_clock_net
    from slime.physics.return_path import build_return_path_cost_bias

    n_rl = len(eb.route_layers)
    ref_plane_polys: Dict[int, sh.Geometry] = {}
    if "GND" in eb.pour_nets and "GND" not in eb.plane_nets and not eb.board_poly.is_empty:
        ref_geom = eb.board_poly.buffer(-max(0.2, eb.edge_clr_um / 1000.0))
        if not ref_geom.is_empty and eb.holes:
            ref_geom = ref_geom.difference(sh.union_all([h.buffer(0.15) for h in eb.holes]))
        if not ref_geom.is_empty:
            for li in range(n_rl):
                ref_plane_polys[li] = ref_geom
    return_bias_3d = (
        build_return_path_cost_bias(
            eb.W, eb.H, n_rl, eb.x0_mm, eb.y0_mm, eb.step_um / 1000.0, ref_plane_polys
        ).astype(np.float32, copy=False)
        if ref_plane_polys
        else None
    )

    hs_nets_eff: Set[str] = set(hs_return_nets or ()) | {
        nn for nn in eligible_nets if is_rf_or_clock_net(nn)
    }

    use_nlayer_phys = (
        eb.copper_count > 2
        or len(eb.route_layers) > 2
        or eff_cfg.allow_blind_buried_vias
        or eff_cfg.allow_microvias
    )
    if eff_cfg.use_physarum and phys_guide is None:
        _emit_progress(on_progress, {"stage": "physarum"})
        if use_nlayer_phys:
            phys_guide = solve_physarum_nlayer(
                eb,
                rule_keepouts=_collect_all_keepouts(eb),
                fp_bodies=eb.fp_bodies,
                fp_bodies_back=eb.fp_bodies_back,
                pitch_mm=eff_cfg.physarum_pitch_mm,
                n_iters=eff_cfg.physarum_iters,
                gamma=eff_cfg.physarum_gamma,
                allow_blind_buried=eff_cfg.allow_blind_buried_vias,
                allow_microvias=eff_cfg.allow_microvias,
                remote_url=eff_cfg.physarum_remote,
                eligible_nets=eligible_nets,
            )
        else:
            phys_guide = solve_physarum_2layer(
                eb,
                rule_keepouts=_collect_all_keepouts(eb),
                fp_bodies=eb.fp_bodies,
                fp_bodies_back=eb.fp_bodies_back,
                pitch_mm=eff_cfg.physarum_pitch_mm,
                n_iters=eff_cfg.physarum_iters,
                gamma=eff_cfg.physarum_gamma,
                remote_url=eff_cfg.physarum_remote,
                eligible_nets=eligible_nets,
            )
    if slime_plan is None and phys_guide is not None:
        slime_plan = build_slime_plan(eb, phys_guide, fascicles=diff_pair_fascicles)

    # Byte-bounded window cache (64 MiB cap vs 4.3-8.7 GiB dense full-board cache!)
    _pad_xy_by_net: Dict[str, Tuple[Tuple[float, float], ...]] = {
        nn: tuple(eb.pads[pk].xy_mm for pk in eb.net_pads.get(nn, ()) if pk in eb.pads)
        for nn in eligible_nets
    }
    _win_cache: "OrderedDict[Tuple[str, Tuple[int, int, int, int]], Tuple[int, Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]]]" = OrderedDict()
    _win_cache_bytes = 0
    _WIN_CACHE_MAX_BYTES = 64 * 1024 * 1024
    _win_stats = {
        "r1_try": 0, "r1_ok": 0, "r1_rescue": 0,
        "byp_hi_pres": 0, "byp_no_corr": 0,
        "cache_hit": 0, "cache_miss": 0,
    }

    def get_windowed_slime(
        net_name: str,
        bbox: Tuple[int, int, int, int],
        want_mask: bool,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        nonlocal _win_cache_bytes
        if slime_plan is None:
            return None, None, None, None
        ck = (net_name, bbox)
        hit = _win_cache.get(ck)
        if hit is not None:
            _win_cache.move_to_end(ck)
            _win_stats["cache_hit"] += 1
            p_iso, p_x, p_y, cmask = hit[1]
            return p_iso, p_x, p_y, (cmask if want_mask else None)
        _win_stats["cache_miss"] += 1
        corr = slime_plan.corridors.get(net_name)
        bx0, by0, bx1, by1 = bbox
        rb_win = None
        if return_bias_3d is not None and net_name in hs_nets_eff:
            rb_win = return_bias_3d[:, by0 : by1 + 1, bx0 : bx1 + 1]
        slot_off = 0.0
        norm_xy = (0.0, 1.0)
        if corr is not None and corr.fascicle_id is not None and corr.lane_idx >= 0 and corr.n_lanes >= 2:
            slot_off = (float(corr.lane_idx) - 0.5 * float(corr.n_lanes - 1)) * corr.lane_pitch_mm
            norm_xy = corr.normal_xy
        own_xys = _pad_xy_by_net.get(net_name, ())
        if slime_plan.guide.has_hv_bias:
            wx, wy = slime_plan.windowed_cost_bias(
                eb, net_name, bbox, directional=True,
                slot_offset_mm=slot_off, normal_xy=norm_xy,
                own_pad_xys=own_xys, capsule_weight=0.45,
                return_bias_win=rb_win,
            )
            p_iso, p_x, p_y = None, wx, wy
        else:
            wi = slime_plan.windowed_cost_bias(
                eb, net_name, bbox, directional=False,
                slot_offset_mm=slot_off, normal_xy=norm_xy,
                own_pad_xys=own_xys, capsule_weight=0.45,
                return_bias_win=rb_win,
            )
            p_iso, p_x, p_y = wi, None, None
        cmask = slime_plan.windowed_corridor_mask(eb, net_name, bbox) if corr is not None else None
        val = (p_iso, p_x, p_y, cmask)
        nbytes = sum(int(a.nbytes) for a in val if isinstance(a, np.ndarray))
        if nbytes <= _WIN_CACHE_MAX_BYTES // 2:
            _win_cache[ck] = (nbytes, val)
            _win_cache_bytes += nbytes
            while _win_cache_bytes > _WIN_CACHE_MAX_BYTES and _win_cache:
                _, (eb_n, _) = _win_cache.popitem(last=False)
                _win_cache_bytes -= eb_n
        return p_iso, p_x, p_y, (cmask if want_mask else None)

    def net_allowed(nn: str) -> bool:
        return nn in eligible_nets

    all_existing_tracks: List[TrackSeg] = list(preseeded_tracks) + list(fixed_copper_tracks)
    all_existing_vias: List[ViaPt] = list(preseeded_vias) + list(fixed_copper_vias)

    # Tuple: (jkey, net_name, node_a, node_b, base_w, wide_w, lmask, fallback_lmask, ka, kb)
    direct_jobs: List[Tuple[str, str, int, int, int, int, int, int, str, str]] = []
    for d_idx, (dname, ka, kb, w_mm) in enumerate(eff_cfg.direct_returns):
        if ka in eb.pads and kb in eb.pads:
            net_a = eb.pads[ka].net
            net_b = eb.pads[kb].net
            if not net_a or net_a != net_b:
                raise ValueError(
                    f"direct_returns entry {dname!r} connects pads on different nets: "
                    f"{ka} ({net_a!r}) vs {kb} ({net_b!r})"
                )
        if ka in eb.pin_nodes and kb in eb.pin_nodes:
            nid_net = eb.pads[ka].net
            if not net_allowed(nid_net):
                continue
            bw_pol, _ww_pol, lmask_pol, _min_w_pol, locked_rli_pol, pol_err = _resolve_net_policy(eb, nid_net, eff_cfg)
            if pol_err is not None:
                has_policy_failure = True
                failures.append(UnroutedNetFailure(
                    net_name=nid_net,
                    failure_type="constraint_unsatisfied",
                    category="RULES",
                    retryable=False,
                    permanent_blocker=True,
                    description=pol_err,
                ))
                continue
            li_a = eb.pin_nodes[ka][0] // N
            li_b = eb.pin_nodes[kb][0] // N
            if locked_rli_pol is not None and (li_a != locked_rli_pol or li_b != locked_rli_pol):
                has_policy_failure = True
                failures.append(UnroutedNetFailure(
                    net_name=nid_net,
                    failure_type="constraint_unsatisfied",
                    category="RULES",
                    retryable=False,
                    permanent_blocker=True,
                    description=f"Direct return {dname!r} endpoints ({ka}, {kb}) are not on locked layer {eb.route_layers[locked_rli_pol]}",
                ))
                continue
            wi_cand = max((i for i, w in enumerate(eb.width_um) if w <= round(w_mm * 1000) + 15), default=bw_pol)
            wi = max(bw_pol, wi_cand)
            if locked_rli_pol is not None:
                lmask_d = lmask_pol
                fallback_lmask_d = lmask_pol
            else:
                lmask_d = (1 << li_a) if li_a == li_b else all_layers_mask
                fallback_lmask_d = all_layers_mask
            direct_jobs.append((
                f"ret:{d_idx}:{dname}", nid_net, eb.pin_nodes[ka][0], eb.pin_nodes[kb][0],
                bw_pol, wi, lmask_d, fallback_lmask_d, ka, kb,
            ))

    dedicated_plane_nets = sorted(
        nn for nn, ls in eb.plane_nets.items()
        if ls and not any(ln in eb.route_layers for ln in ls) and net_allowed(nn)
    )
    plane_jobs: Dict[str, Tuple[str, List[str]]] = {}
    plane_job_bw: Dict[str, int] = {}
    for pnet in dedicated_plane_nets:
        if pnet not in eb.net_ids:
            continue
        all_smd_pads = [pk for pk in eb.net_pads.get(pnet, ()) if not eb.pads[pk].is_pth and pk in eb.pin_nodes]
        already_dropped = _smd_pads_connected_to_plane_via(
            eb,
            pnet,
            all_smd_pads,
            all_existing_tracks,
            all_existing_vias,
            fixed_copper_arcs,
            fixed_copper_via_specs,
        )
        smd_pads = [pk for pk in all_smd_pads if pk not in already_dropped]
        bw_p, _ww_p, _lm_p, _mw_p, locked_rli_p, pol_err_p = _resolve_net_policy(eb, pnet, eff_cfg)
        if smd_pads and (pol_err_p is not None or locked_rli_p is not None):
            has_policy_failure = True
            lock_desc = (
                pol_err_p
                if pol_err_p is not None
                else f"Net {pnet} is locked to {eb.route_layers[locked_rli_p]} and cannot drop through-vias to plane"
                if locked_rli_p is not None
                else f"Net {pnet} policy unsatisfied"
            )
            failures.append(UnroutedNetFailure(
                net_name=pnet,
                failure_type="constraint_unsatisfied",
                category="RULES",
                retryable=False,
                permanent_blocker=True,
                description=lock_desc,
            ))
            continue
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
            jk_drop = f"drop:{pnet}#{cid}"
            plane_jobs[jk_drop] = (pnet, cluster)
            plane_job_bw[jk_drop] = max(0, bw_p)
            cid += 1

    skip_tree_nets = set(dedicated_plane_nets)
    for pn in eb.pour_nets:
        if is_ground_net(pn) and _pour_net_pads_connected_to_pour(eb, pn, eff_cfg):
            skip_tree_nets.add(pn)

    candidate_tree_nets = [
        nn for nn, pks in eb.net_pads.items()
        if nn not in skip_tree_nets and len(pks) >= 2 and net_allowed(nn)
    ]
    tree_nets: List[str] = []
    tree_comp_seqs: Dict[str, List[List[str]]] = {}
    tree_policies: Dict[str, Tuple[int, int, int, Optional[float], Optional[int]]] = {}
    for nn in candidate_tree_nets:
        pks_valid = [pk for pk in eb.net_pads[nn] if pk in eb.pin_nodes]
        if len(pks_valid) < 2:
            continue
        comps = _unconnected_pad_components(
            eb,
            nn,
            pks_valid,
            all_existing_tracks,
            all_existing_vias,
            fixed_copper_arcs,
            fixed_copper_via_specs,
        )
        if len(comps) <= 1:
            # All pads on this net are already electrically connected by preserved/preseeded copper
            continue
        bw_n, ww_n, lmask_n, min_w_n, locked_rli_n, pol_err = _resolve_net_policy(eb, nn, eff_cfg)
        if pol_err is not None:
            has_policy_failure = True
            failures.append(UnroutedNetFailure(
                net_name=nn,
                failure_type="constraint_unsatisfied",
                category="RULES",
                retryable=False,
                permanent_blocker=True,
                description=pol_err,
            ))
            continue
        if locked_rli_n is not None:
            impossible_comp = any(
                not any((eb.pin_nodes[pk][0] // N) == locked_rli_n for pk in comp)
                for comp in comps
            )
            if impossible_comp:
                has_policy_failure = True
                failures.append(UnroutedNetFailure(
                    net_name=nn,
                    failure_type="constraint_unsatisfied",
                    category="RULES",
                    retryable=False,
                    permanent_blocker=True,
                    description=(
                        f"Net {nn} is locked to {eb.route_layers[locked_rli_n]} but has terminal pad(s) "
                        f"with no escape node on that layer"
                    ),
                ))
                continue
        tree_nets.append(nn)
        tree_comp_seqs[nn] = _order_components_mst(eb, comps)
        tree_policies[nn] = (bw_n, ww_n, lmask_n, min_w_n, locked_rli_n)

    tree_nets.sort(key=lambda nn: (
        0 if lookup_target_width(nn, eff_cfg.target_widths_mm) is not None else 1,
        -(lookup_target_width(nn, eff_cfg.target_widths_mm) or 0.0),
        -len(eb.net_pads[nn]),
        nn,
    ))
    tree_seqs = {nn: [pk for comp in tree_comp_seqs[nn] for pk in comp] for nn in tree_nets}

    locked_nets = [nn for nn in tree_nets if lookup_target_width(nn, eff_cfg.layer_locked_nets) is not None]
    other_tree = [nn for nn in tree_nets if lookup_target_width(nn, eff_cfg.layer_locked_nets) is None]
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

    # Precompute pad grid bboxes per job for fast spatial-neighbor selection during plateau escape
    job_pad_bbox: Dict[str, Tuple[int, int, int, int]] = {}
    for jk in job_order:
        if jk in plane_jobs:
            pks_j: Sequence[str] = plane_jobs[jk][1]
        elif jk in direct_map:
            pks_j = (direct_map[jk][8], direct_map[jk][9])
        else:
            pks_j = tree_seqs[jk]
        xs_j = [(eb.pin_nodes[pk][0] % N) % eb.W for pk in pks_j if pk in eb.pin_nodes]
        ys_j = [(eb.pin_nodes[pk][0] % N) // eb.W for pk in pks_j if pk in eb.pin_nodes]
        if xs_j and ys_j:
            job_pad_bbox[jk] = (min(xs_j), min(ys_j), max(xs_j), max(ys_j))
        else:
            job_pad_bbox[jk] = (0, 0, eb.W - 1, eb.H - 1)

    t_neg = time.perf_counter()
    rng = random.Random(eff_cfg.seed)
    routed: Dict[str, Tuple[np.ndarray, np.ndarray, List[Tuple[List[int], List[int]]], List[int]]] = {}
    best_routed: Optional[Dict[str, Tuple[np.ndarray, np.ndarray, List[Tuple[List[int], List[int]]], List[int]]]] = None
    best_conflicts = 10**9 if job_order else 0
    best_issues: Dict[str, int] = {}
    solved_clean = (len(job_order) == 0) and (not has_policy_failure)
    cancelled = False
    iters_run = 0
    plane_drop_misses: List[str] = []
    local_gnd_vias: List[ViaPt] = []
    gnd_stitch: List[ViaPt] = []
    tracks: List[TrackSeg] = list(preseeded_tracks)
    vias: List[ViaPt] = list(preseeded_vias)
    via_spans: List[Tuple[str, float, float, int, int, int]] = []
    widen_s = 0.0
    widened_cnt = 0
    straighten_s = 0.0
    straighten_stats: Dict[str, Any] = {"segs_before": len(tracks), "shortcuts": 0, "jog_pushes": 0, "segs_after": len(tracks)}

    route_via_types: Optional[List[ViaTypeSpec]] = None
    if (eff_cfg.allow_blind_buried_vias or eff_cfg.allow_microvias) and L >= 3:
        rl_specs = build_stackup_layer_specs(eb.route_layers)
        route_via_types = build_default_via_specs(
            rl_specs,
            allow_blind_buried=eff_cfg.allow_blind_buried_vias,
            allow_microvias=eff_cfg.allow_microvias,
            via_od_um=eb.via_od_um,
            via_drill_um=eb.via_drill_um,
        )
    multi_via_active = bool(route_via_types and len(route_via_types) > 1)

    from slime.route.extract import effective_via_clearance_um

    with KernelHandle(
        eb.W, eb.H, L, eb.step_um, eb.clearance_um, eb.width_um,
        eb.via_od_um, effective_via_clearance_um(eb), eb.static,
        via_drill_um=eb.via_drill_um, hole_to_hole_um=eb.hole_to_hole_um,
        via_types=route_via_types,
    ) as kh:
        seen_mask_buf = np.zeros(kh.M, dtype=np.uint8)
        # Authoritative map of exact `(nodes, widths)` arrays currently painted into `kh` per job (H4)
        painted_jobs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

        def unpaint_job(jk: str) -> None:
            prev = painted_jobs.pop(jk, None)
            if prev is not None:
                kh.paint(prev[0], prev[1], -1)

        def paint_job(jk: str) -> None:
            if jk not in routed:
                unpaint_job(jk)
                return
            pts_w = (routed[jk][0], routed[jk][1])
            if jk in painted_jobs:
                unpaint_job(jk)
            kh.paint(pts_w[0], pts_w[1], +1)
            painted_jobs[jk] = pts_w

        def unpaint_net_peers(jk: str) -> None:
            for pjk in net_to_jobs[job_net[jk]]:
                unpaint_job(pjk)

        def paint_net_peers(jk: str) -> None:
            for pjk in net_to_jobs[job_net[jk]]:
                if pjk in routed:
                    paint_job(pjk)

        def _pack_single_branch(p: np.ndarray, w: np.ndarray, vt_arr: Optional[np.ndarray] = None):
            if len(p) == 0:
                return None
            pl = p.tolist()
            wl = w.tolist()
            vtl = vt_arr.tolist() if vt_arr is not None else None
            vs: List[int] = []
            vts: List[int] = []
            for idx_p, (a, b_) in enumerate(zip(pl, pl[1:])):
                if (a // N) != (b_ // N):
                    vs.append(a % N)
                    vt_i = vtl[idx_p] if (vtl is not None and vtl[idx_p] >= 0) else 0
                    vts.append(vt_i)
            return (
                np.asarray(pl + vs, dtype=np.int32),
                np.asarray(wl + [kh.K + vt_i for vt_i in vts], dtype=np.int32),
                [(pl, wl)],
                vs,
                vts,
            )

        def solve_one(jkey: str, present: float, hf: float, via_cost_now: float, use_phys: bool = True):
            if jkey in plane_jobs:
                pnet, smd_pads = plane_jobs[jkey]
                nid = eb.net_ids[pnet]
                bw_drop = plane_job_bw.get(jkey, 0)
                peer_vias: List[int] = [
                    v for pjk in net_to_jobs[pnet] if pjk != jkey and pjk in routed for v in routed[pjk][3]
                ]
                own_v: List[int] = []
                seen_mask_buf.fill(0)
                paths, all_pts, all_ws = [], [], []
                for pk in smd_pads:
                    st_node, _ = eb.pin_nodes[pk]
                    if seen_mask_buf[st_node]:
                        continue
                    p, w, via_u = kh.route_plane_drop(
                        nid, st_node, bw_drop, present, lcosts, min(16.0, via_cost_now),
                        np.asarray(peer_vias + own_v, np.int32), target_mask=seen_mask_buf,
                    )
                    if len(p) == 0:
                        return None
                    pl, wl = p.tolist(), w.tolist()
                    if len(pl) > 1:
                        paths.append((pl, wl))
                        all_pts.extend(pl)
                        all_ws.extend(wl)
                    for node in pl:
                        seen_mask_buf[node] = 1
                    if via_u >= 0:
                        own_v.append(via_u)
                        for li in range(L):
                            seen_mask_buf[li * N + via_u] = 1
                return (
                    np.asarray(all_pts + own_v, dtype=np.int32),
                    np.asarray(all_ws + [kh.K] * len(own_v), dtype=np.int32),
                    paths,
                    own_v,
                    [0] * len(own_v),
                )

            if jkey in direct_map:
                _, nn, na, nb, bw_d, ww_d, lmask, _, _, _ = direct_map[jkey]
                if multi_via_active:
                    p, w, vt_out = kh.route_branch(
                        eb.net_ids[nn], np.array([na], np.int32), nb, bw_d, ww_d, lmask,
                        present, lcosts, hf, via_cost_now, np.empty(0, np.int32),
                        return_via_types=True,
                    )
                    return _pack_single_branch(p, w, vt_out)
                p, w = kh.route_branch(
                    eb.net_ids[nn], np.array([na], np.int32), nb, bw_d, ww_d, lmask,
                    present, lcosts, hf, via_cost_now, np.empty(0, np.int32),
                )
                return _pack_single_branch(p, w)

            nid = eb.net_ids[jkey]
            comps = tree_comp_seqs[jkey]
            bw, ww, lmask_net, _min_w_n, locked_rli = tree_policies[jkey]
            sources = [
                eb.pin_nodes[pk][0]
                for pk in comps[0]
                if pk in eb.pin_nodes and (locked_rli is None or (eb.pin_nodes[pk][0] // N) == locked_rli)
            ]
            if not sources:
                return None
            own_vias: List[int] = []
            own_vts: List[int] = []
            paths, all_pts, all_ws = [], [], []
            # Clean 2-rung windowed Physarum Corridor Crystallization (deleted unused intermediate rung!):
            #   Rung 1 (present < 95): stable net SlimeCorridor bbox + preferred layer mask + soft corr_mask (1.65x)
            #   Rung 2 (fallback): full-board PathFinder (guarantees zero new deadlocks!)
            corr_net = slime_plan.corridors.get(jkey) if (eff_cfg.use_physarum and slime_plan is not None) else None
            if corr_net is not None and use_phys and L >= 3:
                lcosts_net = [max(0.0, float(lcosts[li]) + corr_net.layer_costs_delta[li]) for li in range(L)]
            else:
                lcosts_net = lcosts

            for comp in comps[1:]:
                cand_goals = [
                    eb.pin_nodes[pk][0]
                    for pk in comp
                    if pk in eb.pin_nodes and (locked_rli is None or (eb.pin_nodes[pk][0] // N) == locked_rli)
                ]
                if not cand_goals:
                    return None
                if any(g in sources for g in cand_goals):
                    sources.extend(cand_goals)
                    continue
                # Pick the pad in `comp` closest to already-connected sources
                goal = cand_goals[0]
                if len(cand_goals) > 1:
                    src_xys = [node_to_layer_xy(eb, s)[1:] for s in sources[:32]]
                    goal = min(
                        cand_goals,
                        key=lambda g: min(math.dist(node_to_layer_xy(eb, g)[1:], xy) for xy in src_xys),
                    )

                src_arr = np.asarray(sources, np.int32)
                ov_arr = np.asarray(own_vias, np.int32)
                ovt_arr = np.asarray(own_vts, np.int32) if multi_via_active else None

                # Compute endpoint fine-grid span so every window strictly encloses sources & goal
                ep_xs = [(int(s) % N) % eb.W for s in sources] + [(int(goal) % N) % eb.W]
                ep_ys = [(int(s) % N) // eb.W for s in sources] + [(int(goal) % N) // eb.W]
                ep_lmask = 0
                for s_n in sources:
                    ep_lmask |= (1 << (int(s_n) // N))
                ep_lmask |= (1 << (int(goal) // N))

                def _call_kh(
                    lmask_use: int,
                    bbox_use: Optional[Tuple[int, int, int, int]],
                    p_iso: Optional[np.ndarray],
                    p_x: Optional[np.ndarray],
                    p_y: Optional[np.ndarray],
                    cm_use: Optional[np.ndarray],
                    c_pen: float,
                ):
                    if multi_via_active:
                        return kh.route_branch(
                            nid, src_arr, goal, bw, ww, lmask_use,
                            present, lcosts_net, hf, via_cost_now, ov_arr,
                            turn_cost=eff_cfg.turn_cost, phys_cost=p_iso,
                            phys_cost_x=p_x, phys_cost_y=p_y,
                            own_via_types=ovt_arr, return_via_types=True,
                            bbox=bbox_use, corr_mask=cm_use, corr_outside_pen=c_pen,
                        )
                    p_o, w_o = kh.route_branch(
                        nid, src_arr, goal, bw, ww, lmask_use,
                        present, lcosts_net, hf, via_cost_now, ov_arr,
                        turn_cost=eff_cfg.turn_cost, phys_cost=p_iso,
                        phys_cost_x=p_x, phys_cost_y=p_y,
                        bbox=bbox_use, corr_mask=cm_use, corr_outside_pen=c_pen,
                    )
                    return p_o, w_o, None

                p = w = np.empty(0, dtype=np.int32)
                vt_out = None
                tried_win = False
                if eff_cfg.use_physarum and use_phys and slime_plan is not None:
                    if corr_net is None:
                        _win_stats["byp_no_corr"] += 1
                    elif present >= 65.0:
                        _win_stats["byp_hi_pres"] += 1
                    else:
                        tried_win = True
                        c_bb = corr_net.tight_bbox_cells
                        if min(ep_xs) >= c_bb[0] and max(ep_xs) <= c_bb[2] and min(ep_ys) >= c_bb[1] and max(ep_ys) <= c_bb[3]:
                            bb1 = c_bb
                        else:
                            bb1 = (
                                max(0, min(c_bb[0], min(ep_xs) - 8)),
                                max(0, min(c_bb[1], min(ep_ys) - 8)),
                                min(eb.W - 1, max(c_bb[2], max(ep_xs) + 8)),
                                min(eb.H - 1, max(c_bb[3], max(ep_ys) + 8)),
                            )
                        _is_tight_spine = bin(corr_net.preferred_layer_mask).count("1") <= 2
                        lm1 = lmask_net & (corr_net.preferred_layer_mask | ep_lmask) if present < (55.0 if _is_tight_spine else 35.0) else lmask_net
                        if lm1 == 0:
                            lm1 = lmask_net
                        _win_stats["r1_try"] += 1
                        pi1, px1, py1, cm1 = get_windowed_slime(jkey, bb1, want_mask=(present < 45.0))
                        p, w, vt_out = _call_kh(lm1, bb1, pi1, px1, py1, cm1, 1.65)
                        if len(p) > 0:
                            _win_stats["r1_ok"] += 1
                if len(p) == 0:
                    if tried_win:
                        _win_stats["r1_rescue"] += 1
                    p, w, vt_out = _call_kh(lmask_net, None, None, None, None, None, 1.0)
                if len(p) == 0:
                    return None
                pl, wl = p.tolist(), w.tolist()
                vtl = vt_out.tolist() if vt_out is not None else None
                sources.extend(pl)
                sources.extend(cand_goals)
                if len(pl) > 1:
                    paths.append((pl, wl))
                    all_pts.extend(pl)
                    all_ws.extend(wl)
                    for idx_p, (a, b_) in enumerate(zip(pl, pl[1:])):
                        if (a // N) != (b_ // N):
                            own_vias.append(a % N)
                            vt_i = vtl[idx_p] if (vtl is not None and vtl[idx_p] >= 0) else 0
                            own_vts.append(vt_i)
            return (
                np.asarray(all_pts + own_vias, dtype=np.int32),
                np.asarray(all_ws + [kh.K + vt_i for vt_i in own_vts], dtype=np.int32),
                paths,
                own_vias,
                own_vts,
            )

        def _job_grid_bbox(jk: str) -> Tuple[int, int, int, int]:
            if jk in routed and len(routed[jk][0]) > 0:
                u = routed[jk][0] % N
                xs_u = u % eb.W
                ys_u = u // eb.W
                return int(xs_u.min()), int(ys_u.min()), int(xs_u.max()), int(ys_u.max())
            return job_pad_bbox[jk]

        def _bbox_gap(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
            dx = max(0, max(a[0] - b[2], b[0] - a[2]))
            dy = max(0, max(a[1] - b[3], b[1] - a[3]))
            return math.hypot(dx, dy)

        def _find_spatial_neighbors(bad_jobs: Sequence[str], max_neighbors: int) -> List[str]:
            bad_set = set(bad_jobs)
            bad_boxes = [_job_grid_bbox(bjk) for bjk in bad_jobs]
            if not bad_boxes:
                return []
            scored: List[Tuple[float, str]] = []
            for ojk in job_order:
                if ojk in bad_set:
                    continue
                ob = _job_grid_bbox(ojk)
                d = min(_bbox_gap(ob, bb) for bb in bad_boxes)
                scored.append((d, ojk))
            scored.sort(key=lambda x: (x[0], rng.random()))
            return [ojk for _, ojk in scored[:max_neighbors]]

        active = list(job_order)
        stagnant_iters = 0
        plateau_escapes = 0
        escape_bad: List[str] = []
        escape_nbrs: List[str] = []

        if job_order:
            for it in range(eff_cfg.max_iters):
                if _is_cancelled(cancel_event):
                    cancelled = True
                    _emit_progress(on_progress, {"stage": "cancelled", "iter": it, "conflicts": best_conflicts})
                    break
                iters_run = it + 1
                is_escape_iter = bool(escape_bad)
                force_reshuffle = is_escape_iter or (it >= 10 and len(active) == len(job_order) and best_conflicts <= 25)
                present = min(220.0, 4.0 + 4.5 * it)
                hf_now = 1.62 if it < 4 else (1.42 if it < 16 else 1.22)
                if is_escape_iter:
                    pert_mult = (0.60, 0.80, 1.30, 0.50)[plateau_escapes % 4]
                    via_cost_now = max(8.0, eff_cfg.via_cost * pert_mult)
                    rng.shuffle(escape_bad)
                    rng.shuffle(escape_nbrs)
                    active = list(escape_bad) + list(escape_nbrs)
                    escape_bad = []
                    escape_nbrs = []
                    # Unpaint the ENTIRE trapped cluster + neighbors simultaneously (zero double-unpaint via painted_jobs)
                    for ejk in active:
                        if ejk in plane_jobs:
                            unpaint_job(ejk)
                        else:
                            unpaint_net_peers(ejk)
                    for jk in active:
                        if _is_cancelled(cancel_event):
                            cancelled = True
                            break
                        # Ensure jk (and same-net peers for non-plane jobs) are unpainted before replacing/solving
                        if jk in plane_jobs:
                            unpaint_job(jk)
                        else:
                            unpaint_net_peers(jk)
                        res = solve_one(jk, present, 1.25, via_cost_now, use_phys=False)
                        if res is None:
                            res = solve_one(jk, max(8.0, present * 0.5), 1.35, via_cost_now, use_phys=False)
                        if res is not None:
                            routed[jk] = res
                        if jk in plane_jobs:
                            if jk in routed:
                                paint_job(jk)
                        else:
                            paint_net_peers(jk)
                    # Guarantee every routed job is painted exactly once (even after cancellation/skip)
                    for rjk in routed:
                        if rjk not in painted_jobs:
                            paint_job(rjk)
                else:
                    if it > 0:
                        rng.shuffle(active)
                    via_cost_now = max(10.0, eff_cfg.via_cost * 0.65) if (len(active) <= 4 and it >= 25) else eff_cfg.via_cost
                    for jk in active:
                        if _is_cancelled(cancel_event):
                            cancelled = True
                            break
                        if jk in plane_jobs:
                            unpaint_job(jk)
                        else:
                            unpaint_net_peers(jk)
                        if (not force_reshuffle) and jk in routed and kh.conflicts(routed[jk][0], routed[jk][1], 0.0) == 0:
                            if jk in plane_jobs:
                                paint_job(jk)
                            else:
                                paint_net_peers(jk)
                            continue
                        res = None
                        use_phys_now = (it < 28)
                        if it >= eff_cfg.hard_iter:
                            res = solve_one(jk, 1e5, 1.22, via_cost_now, use_phys=use_phys_now)
                        if res is None:
                            res = solve_one(jk, present, hf_now, via_cost_now, use_phys=use_phys_now)
                        if res is None and jk in direct_map:
                            _, nn, na, nb, bw_d, ww_d, lmask_d, fb_lmask_d, _, _ = direct_map[jk]
                            if fb_lmask_d != lmask_d:
                                if multi_via_active:
                                    p, w, vt_out = kh.route_branch(
                                        eb.net_ids[nn], np.array([na], np.int32), nb, bw_d, ww_d,
                                        fb_lmask_d, present, lcosts, 1.25, via_cost_now, np.empty(0, np.int32),
                                        return_via_types=True,
                                    )
                                    res = _pack_single_branch(p, w, vt_out)
                                else:
                                    p, w = kh.route_branch(
                                        eb.net_ids[nn], np.array([na], np.int32), nb, bw_d, ww_d,
                                        fb_lmask_d, present, lcosts, 1.25, via_cost_now, np.empty(0, np.int32),
                                    )
                                    res = _pack_single_branch(p, w)
                        if res is None:
                            if jk in plane_jobs:
                                if jk in routed:
                                    paint_job(jk)
                            else:
                                paint_net_peers(jk)
                            continue
                        routed[jk] = res
                        if jk in plane_jobs:
                            paint_job(jk)
                        else:
                            paint_net_peers(jk)
                if cancelled:
                    break

                kh.decay(0.95)
                issues: Dict[str, int] = {}
                hist_inc = 0.85 + 0.08 * min(it, 15)
                for _nn, pjks in net_to_jobs.items():
                    for pjk in pjks:
                        unpaint_job(pjk)
                    for pjk in pjks:
                        if pjk not in routed:
                            issues[pjk] = 100
                        else:
                            c = kh.conflicts(routed[pjk][0], routed[pjk][1], hist_inc)
                            if c > 0:
                                issues[pjk] = c
                    for pjk in pjks:
                        if pjk in routed:
                            paint_job(pjk)
                tot_c = sum(issues.values())
                if tot_c < best_conflicts:
                    best_conflicts = tot_c
                    best_routed = dict(routed)
                    best_issues = dict(issues)
                    stagnant_iters = 0
                else:
                    stagnant_iters += 1
                _emit_progress(on_progress, {
                    "stage": "negotiate",
                    "iter": it,
                    "conflicts": tot_c,
                    "active_nets": len(issues),
                    "elapsed_s": round(time.perf_counter() - t_neg, 3),
                })
                if it < 5 or it % 5 == 0 or not issues or is_escape_iter:
                    print(
                        f"  [negotiate] iter={it:2d} t={time.perf_counter()-t_neg:5.2f}s conflicts={tot_c:4d} nets={len(issues):2d}"
                        + (" [plateau-escape]" if is_escape_iter else ""),
                        file=sys.stderr,
                        flush=True,
                    )
                active = list(issues.keys())
                if not issues:
                    solved_clean = not has_policy_failure
                    break

                # Plateau deadlock escape: rip up conflicting nets + 2-3 nearest spatial neighbors simultaneously
                if (
                    stagnant_iters >= 8
                    and (stagnant_iters - 8) % 5 == 0
                    and (0 < len(issues) <= 6 or 0 < tot_c <= 24)
                ):
                    plateau_escapes += 1
                    escape_bad = list(issues.keys())
                    n_nbrs = min(9, max(3, 3 * len(escape_bad)))
                    escape_nbrs = _find_spatial_neighbors(escape_bad, max_neighbors=n_nbrs)
                elif len(active) <= 12 and it >= 8 and (it % 5 == 0):
                    active = list(job_order)

                # Stagnation budget: do not stop early while conflicts <= 30 with budget left
                if (
                    it >= max(eff_cfg.hard_iter + 14, 28)
                    and stagnant_iters >= 18
                    and best_conflicts > 30
                    and (plateau_escapes >= 2 or (len(issues) > 6 and tot_c > 24))
                ):
                    print(
                        f"  [negotiate] early stop at iter={it} (stagnant={stagnant_iters}, best_conflicts={best_conflicts}, escapes={plateau_escapes})",
                        file=sys.stderr,
                        flush=True,
                    )
                    break

            if solved_clean and not cancelled:
                kh.clear_history()
                for jk in job_order:
                    if _is_cancelled(cancel_event):
                        cancelled = True
                        break
                    old = routed[jk]
                    unpaint_net_peers(jk)
                    cand = solve_one(jk, 1e5, 1.08, eff_cfg.via_cost)
                    if cand is not None and len(cand[3]) <= len(old[3]) and len(cand[0]) <= len(old[0]):
                        routed[jk] = cand
                    paint_net_peers(jk)
                best_routed = dict(routed)

        chosen_routed = best_routed if (not solved_clean and best_routed is not None) else routed

        for jk in job_order:
            if jk in plane_jobs and jk not in chosen_routed:
                plane_drop_misses.append(jk)
                failures.append(UnroutedNetFailure(
                    net_name=plane_jobs[jk][0],
                    failure_type="plane_drop_failed",
                    category="INTERRUPTED" if cancelled else "CONGESTION",
                    retryable=True,
                    permanent_blocker=False,
                    description=f"Plane-drop cluster {jk} could not find a legal via/path",
                ))
            elif jk not in chosen_routed or jk in best_issues:
                if not solved_clean:
                    nn = job_net[jk]
                    failures.append(UnroutedNetFailure(
                        net_name=nn,
                        failure_type="cancelled" if cancelled else "unresolved_conflict",
                        category="INTERRUPTED" if cancelled else "CONGESTION",
                        retryable=True,
                        permanent_blocker=False,
                        description=(
                            f"Routing cancelled before {jk} completed"
                            if cancelled
                            else f"Job {jk} finished with {best_issues.get(jk, 100)} conflict(s)"
                        ),
                    ))

        emitted_stubs: Set[str] = set()
        for jk, entry_j in chosen_routed.items():
            paths, own_v = entry_j[2], entry_j[3]
            own_vt = entry_j[4] if len(entry_j) > 4 else [0] * len(own_v)
            used_nodes_j: Set[int] = {nd for pl, _wl in paths for nd in pl}
            if jk in plane_jobs:
                nn, smd_pads = plane_jobs[jk]
                stub_w_mm = eb.width_um[plane_job_bw.get(jk, 0)] / 1000.0
                stub_pks: Sequence[str] = smd_pads
            elif jk in direct_map:
                _, nn, _, _, bw_d, ww_d, _, _, ka, kb = direct_map[jk]
                stub_w_mm = eb.width_um[max(bw_d, ww_d)] / 1000.0
                stub_pks = (ka, kb)
            else:
                nn = jk
                bw_st = tree_policies[jk][0]
                stub_w_mm = eb.width_um[bw_st] / 1000.0
                # Emit stubs for single-pad components or any pad whose pin_node was actually reached
                stub_pks = [
                    pk for comp in tree_comp_seqs[jk] for pk in comp
                    if len(comp) == 1 or eb.pin_nodes[pk][0] in used_nodes_j
                ]
            for pk in stub_pks:
                if pk not in emitted_stubs:
                    emitted_stubs.add(pk)
                    node, stub = eb.pin_nodes[pk]
                    if stub:
                        tracks.append((nn, node // N, stub_w_mm, stub[0], stub[1]))
            for pl, wl in paths:
                for (a, wa), (b_, wb) in zip(zip(pl, wl), zip(pl[1:], wl[1:])):
                    la, ax, ay = node_to_layer_xy(eb, a)
                    lb, bx, by = node_to_layer_xy(eb, b_)
                    if la == lb:
                        tracks.append((nn, la, eb.width_um[min(wa, wb)] / 1000.0, (ax, ay), (bx, by)))
            for vu, vt_i in zip(own_v, own_vt):
                _, vx, vy = node_to_layer_xy(eb, vu)
                vias.append((nn, vx, vy))
                l_lo_v, l_hi_v, vkind_v = kh.via_spans[vt_i] if 0 <= vt_i < len(kh.via_spans) else (0, max(0, L - 1), 0)
                via_spans.append((nn, vx, vy, l_lo_v, l_hi_v, vkind_v))

    neg_s = time.perf_counter() - t_neg
    if _win_stats["r1_try"] or _win_stats["byp_hi_pres"] or _win_stats["byp_no_corr"]:
        print(
            f"[route] corridor-crystallize: r1={_win_stats['r1_ok']}/{_win_stats['r1_try']} "
            f"rescue={_win_stats['r1_rescue']} byp_pres={_win_stats['byp_hi_pres']} "
            f"byp_nocorr={_win_stats['byp_no_corr']} win_cache={_win_stats['cache_hit']}/"
            f"{_win_stats['cache_hit'] + _win_stats['cache_miss']} ({_win_cache_bytes / (1024 * 1024):.1f}MiB)",
            file=sys.stderr,
            flush=True,
        )
    tracks = simplify_collinear_tracks(tracks, vias)
    arcs: List[Tuple[str, int, float, Tuple[float, float], Tuple[float, float], Tuple[float, float]]] = []

    if not cancelled:
        t_w = time.perf_counter()
        tracks, widened_cnt = widen_tracks_continuous(
            eb,
            tracks,
            vias,
            eff_cfg.target_widths_mm,
            protect_nets=tuple(preseeded_set),
            extra_tracks=fixed_copper_tracks,
            extra_vias=fixed_copper_vias if not fixed_copper_via_specs else (),
            extra_cu_geoms=fixed_copper_arcs,
            extra_via_specs=fixed_copper_via_specs,
            slime_plan=slime_plan,
        )
        tracks = simplify_collinear_tracks(tracks, vias)
        widen_s = time.perf_counter() - t_w

        t_st = time.perf_counter()
        track_keepouts = _collect_track_keepouts(eb)
        if eff_cfg.enforce_octilinear:
            tracks, _ = enforce_octilinear_tracks(
                eb,
                tracks,
                vias=vias,
                rule_polys=track_keepouts,
                extra_tracks=fixed_copper_tracks,
                extra_vias=fixed_copper_vias if not fixed_copper_via_specs else (),
                extra_cu_geoms=fixed_copper_arcs,
                extra_via_specs=fixed_copper_via_specs,
            )
        if eff_cfg.straighten_octilinear:
            tracks, straighten_stats = straighten_octilinear_chains(
                eb,
                tracks,
                vias,
                track_keepouts,
                max_passes=3,
                preseed_donor_nets=tuple(preseeded_set),
                extra_tracks=fixed_copper_tracks,
                extra_vias=fixed_copper_vias if not fixed_copper_via_specs else (),
                extra_cu_geoms=fixed_copper_arcs,
                extra_via_specs=fixed_copper_via_specs,
            )
            tracks = simplify_collinear_tracks(tracks, vias)
            if eff_cfg.enforce_octilinear:
                tracks, _ = enforce_octilinear_tracks(
                    eb,
                    tracks,
                    vias=vias,
                    rule_polys=track_keepouts,
                    extra_tracks=fixed_copper_tracks,
                    extra_vias=fixed_copper_vias if not fixed_copper_via_specs else (),
                    extra_cu_geoms=fixed_copper_arcs,
                    extra_via_specs=fixed_copper_via_specs,
                )
        straighten_s = time.perf_counter() - t_st

        # P4 Slice 3 + Phase B3: Local HiGHS Elastic Corridor LP + Coupled & Single-Ended Rounded-Arc Squigglies
        from slime.route.elastic import (
            arcs_to_cu_geoms,
            discover_single_ended_match_groups,
            legalize_fascicle_corridor,
            tune_fascicle_bus_lengths,
            tune_single_ended_bus_lengths,
        )

        if diff_pair_hops or diff_pair_fascicles:
            from slime.route.diffpairs import tune_diff_pair_skew

            tune_checker = ExactViaChecker.from_copper(
                eb,
                list(tracks) + list(fixed_copper_tracks),
                list(vias) + list(fixed_copper_vias),
                extra_cu_geoms=fixed_copper_arcs,
                extra_via_specs=fixed_copper_via_specs,
            )
            if diff_pair_fascicles:
                tracks, el_stats = legalize_fascicle_corridor(
                    eb, diff_pair_fascicles, tracks, list(vias) + list(fixed_copper_vias),
                    exact_checker=tune_checker,
                )
                tracks, arcs, bus_stats = tune_fascicle_bus_lengths(
                    eb, diff_pair_fascicles, tracks, arcs, list(vias) + list(fixed_copper_vias),
                    exact_checker=tune_checker,
                )
                straighten_stats["elastic_lanes_shifted"] = int(el_stats.get("lanes_shifted", 0))
                straighten_stats["bus_arc_waves"] = int(bus_stats.get("waves_added", 0))
                straighten_stats["bus_lanes_tuned"] = int(bus_stats.get("lanes_tuned", 0))
                if el_stats.get("lanes_shifted", 0) or bus_stats.get("waves_added", 0):
                    print(
                        f"[route] elastic/bus: shifted={el_stats.get('lanes_shifted', 0)} "
                        f"waves={bus_stats.get('waves_added', 0)} arcs={len(arcs)}",
                        file=sys.stderr,
                        flush=True,
                    )
            if diff_pair_hops:
                # Refresh checker with emitted arcs so intra-pair bumps never touch bus arcs!
                tune_checker_p = ExactViaChecker.from_copper(
                    eb,
                    list(tracks) + list(fixed_copper_tracks),
                    list(vias) + list(fixed_copper_vias),
                    extra_cu_geoms=list(fixed_copper_arcs) + arcs_to_cu_geoms(arcs),
                    extra_via_specs=fixed_copper_via_specs,
                ) if arcs else tune_checker
                tracks, tune_stats = tune_diff_pair_skew(
                    eb,
                    diff_pair_hops,
                    tracks,
                    list(vias) + list(fixed_copper_vias),
                    arcs=arcs,
                    exact_checker=tune_checker_p,
                )
                straighten_stats["diff_pair_bumps"] = int(tune_stats.get("bumps_added", 0))

        # Phase B3: Single-ended parallel memory/QSPI byte-lane rounded-arc matching (e.g. SDRAM DQ0..31)
        if eff_cfg.auto_config:
            dp_excl = {n for h in diff_pair_hops for n in (h.p_net, h.n_net)} | set(preseeded_net_names or ())
            se_groups = discover_single_ended_match_groups(eb, exclude_nets=dp_excl)
            if se_groups:
                tracks, arcs, se_stats = tune_single_ended_bus_lengths(
                    eb, se_groups, tracks, arcs, list(vias) + list(fixed_copper_vias),
                )
                straighten_stats["se_bus_waves"] = int(se_stats.get("se_waves_added", 0))
                straighten_stats["se_bus_nets"] = int(se_stats.get("se_nets_tuned", 0))
                if se_stats.get("se_waves_added", 0):
                    print(
                        f"[route] se-bus-match: groups={se_stats.get('se_groups_matched', 0)} "
                        f"nets={se_stats.get('se_nets_tuned', 0)} waves={se_stats.get('se_waves_added', 0)} total_arcs={len(arcs)}",
                        file=sys.stderr,
                        flush=True,
                    )

        all_inmem_arc_geoms = list(fixed_copper_arcs) + arcs_to_cu_geoms(arcs)

        # Place local return vias + HS return vias + pour stitching vias strictly per exact eligible pour/plane net (B7)
        # Never emit through-vias on a net locked to a single routing layer via layer_locked_nets!
        local_ret_nets = sorted(
            nm for nm in (eb.pour_nets | set(eb.plane_nets.keys()))
            if nm in eligible_nets
            and nm in eb.net_ids
            and is_ground_net(nm)
            and lookup_target_width(nm, eff_cfg.layer_locked_nets) is None
        )
        stitch_pour_nets = sorted(
            nm for nm in eb.pour_nets
            if nm in eligible_nets
            and nm in eb.net_ids
            and is_ground_net(nm)
            and lookup_target_width(nm, eff_cfg.layer_locked_nets) is None
        )
        if local_ret_nets or stitch_pour_nets:
            all_stitch_tracks = list(tracks) + list(fixed_copper_tracks)
            all_stitch_vias = list(vias) + list(fixed_copper_vias)
            with rebuild_kh_with_copper(
                eb,
                all_stitch_tracks,
                vias,
                widths_to_stamp=(),
                extra_cu_geoms=all_inmem_arc_geoms,
                extra_via_specs=fixed_copper_via_specs,
            ) as kh_stitch:
                if eff_cfg.auto_config:
                    for pnm in local_ret_nets:
                        added_loc = place_local_gnd_return_vias(
                            eb,
                            kh_stitch,
                            eb.net_ids[pnm],
                            all_stitch_vias,
                            existing_tracks=all_stitch_tracks,
                            max_dist_mm=2.0,
                            layer_locked_nets=eff_cfg.layer_locked_nets,
                        )
                        local_gnd_vias.extend(added_loc)
                        vias.extend(added_loc)
                        all_stitch_vias.extend(added_loc)
                        if hs_nets_eff:
                            added_hs = place_hs_return_vias(
                                eb,
                                kh_stitch,
                                eb.net_ids[pnm],
                                hs_nets_eff,
                                all_stitch_vias,
                                existing_tracks=all_stitch_tracks,
                                layer_locked_nets=eff_cfg.layer_locked_nets,
                            )
                            local_gnd_vias.extend(added_hs)
                            vias.extend(added_hs)
                            all_stitch_vias.extend(added_hs)
                for pnm in stitch_pour_nets:
                    added_st = place_gnd_stitching_vias(
                        eb,
                        kh_stitch,
                        eb.net_ids[pnm],
                        all_stitch_vias,
                        existing_tracks=all_stitch_tracks,
                        pitch_mm=2.8 if L == 2 else 5.0,
                        layer_locked_nets=eff_cfg.layer_locked_nets,
                    )
                    gnd_stitch.extend(added_st)
                    vias.extend(added_st)
                    all_stitch_vias.extend(added_st)

    policy_violations = _validate_copper_scope_and_policy(eb, eff_cfg, eligible_nets, tracks, vias)
    if policy_violations:
        has_policy_failure = True
        for pmsg in policy_violations:
            failures.append(UnroutedNetFailure(
                net_name="",
                failure_type="constraint_unsatisfied",
                category="RULES",
                retryable=False,
                permanent_blocker=True,
                description=pmsg,
            ))

    non_oct_segs, max_ang_err_deg = audit_octilinear_angles(tracks)
    return InMemRouteResult(
        tracks=tracks,
        vias=vias,
        route_layers=list(eb.route_layers),
        via_od_mm=eb.via_od_um / 1000.0,
        via_drill_mm=eb.via_drill_um / 1000.0,
        converged=(solved_clean and not cancelled and not has_policy_failure),
        cancelled=cancelled,
        iterations=iters_run,
        remaining_conflicts=0 if (solved_clean and not has_policy_failure) else int(best_conflicts),
        unrouted_net_failures=failures,
        physarum_backend=phys_guide.backend if phys_guide is not None else "off",
        physarum_fallback_reason=phys_guide.fallback_reason if phys_guide is not None else None,
        timing_seconds={
            "physarum": round((phys_guide.runtime_ms / 1000.0) if phys_guide is not None else 0.0, 3),
            "negotiate": round(neg_s, 3),
            "widen": round(widen_s, 3),
            "straighten": round(straighten_s, 3),
        },
        octilinear_stats={
            **straighten_stats,
            "non_oct_segments": non_oct_segs,
            "max_angle_error_deg": round(max_ang_err_deg, 4),
            "local_gnd_return_vias": len(local_gnd_vias),
            "gnd_stitch_vias": len(gnd_stitch),
            "widened_segments": widened_cnt,
        },
        plane_drop_misses=plane_drop_misses,
        via_spans=via_spans,
        arcs=arcs,
    )


def _is_same_or_within(child: Path, parent: Path) -> bool:
    """Return True iff resolved `child` equals `parent` or resides inside `parent`."""
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _copy_project_dir_safe(src_dir: Path, dst_dir: Path) -> None:
    """Copy a KiCad project directory into `dst_dir` without following symlinks escaping `src_dir`."""
    src_root = src_dir.resolve(strict=True)
    dst_dir.mkdir(parents=True, exist_ok=True)
    for dirpath, dirnames, filenames in os.walk(src_root, followlinks=False):
        cur_src = Path(dirpath)
        rel = cur_src.relative_to(src_root)
        cur_dst = dst_dir / rel
        cur_dst.mkdir(parents=True, exist_ok=True)
        for dname in list(dirnames):
            cand = cur_src / dname
            if cand.is_symlink():
                raise ValueError(f"Refusing to follow symlink directory inside project input: {cand}")
        for fname in filenames:
            cand = cur_src / fname
            if cand.is_symlink():
                raise ValueError(f"Refusing to follow symlink file inside project input: {cand}")
            shutil.copy2(cand, cur_dst / fname)


def route_board(
    in_project_or_pcb: Path,
    out_dir: Path,
    donor_pcb: Optional[Path] = None,
    cfg: Optional[RouteConfig] = None,
    *,
    on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
    cancel_event: Optional[Any] = None,
) -> Dict:
    """Full end-to-end C-accelerated negotiated routing pipeline on a staged disposable copy."""
    raw_cfg = (cfg or RouteConfig()).validate()
    t0 = time.perf_counter()

    # Validate inputs, donor, and destination containment BEFORE creating or removing any directory (B1)
    raw_in = Path(in_project_or_pcb)
    if not raw_in.exists():
        raise FileNotFoundError(f"Input project or board not found: {raw_in}")
    in_path = raw_in.resolve(strict=True)
    if in_path.is_dir():
        in_pcbs = sorted(in_path.glob("*.kicad_pcb"))
        if len(in_pcbs) != 1:
            raise ValueError(f"Expected 1 .kicad_pcb in {in_path}, got {in_pcbs}")
    elif not in_path.is_file():
        raise ValueError(f"Expected a .kicad_pcb file or project directory, got {in_path}")

    donor_resolved: Optional[Path] = None
    if donor_pcb is not None:
        raw_donor = Path(donor_pcb)
        if not raw_donor.exists():
            raise FileNotFoundError(f"Donor board not found: {raw_donor}")
        donor_resolved = raw_donor.resolve(strict=True)
        if not donor_resolved.is_file():
            raise ValueError(f"Donor path must be a .kicad_pcb file, got {donor_resolved}")

    raw_out = Path(out_dir)
    if raw_out.is_symlink():
        raise ValueError(f"Refusing to write into symlink output directory: {raw_out}")
    if (raw_out / "project").is_symlink():
        raise ValueError(f"Refusing to replace symlink directory: {raw_out / 'project'}")
    out_dir = raw_out.resolve()
    proj_dir = out_dir / "project"
    if proj_dir.is_symlink():
        raise ValueError(f"Refusing to replace symlink directory: {proj_dir}")
    if _is_same_or_within(in_path, proj_dir):
        raise ValueError(f"Refusing to overwrite input {in_path} inside output project directory {proj_dir}")
    if donor_resolved is not None and _is_same_or_within(donor_resolved, proj_dir):
        raise ValueError(f"Refusing to overwrite donor {donor_resolved} inside output project directory {proj_dir}")
    if in_path.is_dir() and (_is_same_or_within(out_dir, in_path) or _is_same_or_within(proj_dir, in_path)):
        raise ValueError(f"Output directory {out_dir} cannot be inside input project directory {in_path}")
    assert_owned_or_empty_dir(proj_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=".project-stage-", dir=str(out_dir)))
    try:
        if in_path.is_dir():
            _copy_project_dir_safe(in_path, stage_dir)
            pcbs = sorted(stage_dir.glob("*.kicad_pcb"))
            if len(pcbs) != 1:
                raise ValueError(f"Expected 1 .kicad_pcb in {stage_dir}, got {pcbs}")
            pcb_path = pcbs[0]
        else:
            pcb_path = copy_kicad_sidecars(
                in_path,
                stage_dir,
                copy_pcb=True,
                include_schematic=True,
                include_fab=True,
                include_shapes=True,
            )
        if (stage_dir / "SHA256SUMS").exists():
            (stage_dir / "SHA256SUMS").unlink()

        restored_zones = 0
        if donor_resolved is not None:
            restored_zones = restore_donor_copper_zones(pcb_path, donor_resolved)

        t_ext = time.perf_counter()
        step_um_eff = raw_cfg.step_um
        if step_um_eff == 0:
            step_um_eff = infer_step_um_from_pcb(pcb_path)
        elif raw_cfg.auto_config and step_um_eff == DEFAULT_STEP_UM:
            auto_step, min_pitch_um = infer_step_and_pitch_from_pcb(pcb_path, default_step_um=DEFAULT_STEP_UM)
            if (min_pitch_um > 0 and (min_pitch_um % step_um_eff != 0)) or (min_pitch_um == 0 and auto_step > step_um_eff):
                step_um_eff = auto_step

        from dataclasses import replace as _dc_replace
        from slime.physics.ampacity import ipc2221_min_width_mm, load_physics_spec

        phys_spec = load_physics_spec(pcb_path)
        merged_min_widths = dict(raw_cfg.min_widths_mm)
        for pnet, pamps in phys_spec.net_currents_a.items():
            if pnet not in merged_min_widths and pamps > 0.0:
                w_ipc = ipc2221_min_width_mm(
                    pamps,
                    delta_t_c=phys_spec.max_dt_c,
                    copper_oz=phys_spec.copper_oz,
                )
                if w_ipc > 0.0:
                    merged_min_widths[pnet] = w_ipc
        if merged_min_widths != dict(raw_cfg.min_widths_mm):
            raw_cfg = _dc_replace(raw_cfg, min_widths_mm=merged_min_widths)

        from slime.sexpr_io import parse_kicad_dru

        dru_pre = parse_kicad_dru(pcb_path.with_suffix(".kicad_dru"))
        extra_min_widths = [
            math.ceil(w * 1000.0 - 1e-6)
            for w in raw_cfg.min_widths_mm.values()
        ]
        # Pre-seed exact .kicad_dru scoped netclass min widths (e.g. 180 um outer) into width ladder
        for _nc_nm, _lscope, _min_um in dru_pre.netclass_min_widths_um:
            if _min_um > 0 and _min_um not in extra_min_widths:
                extra_min_widths.append(_min_um)
        eb = extract_board(
            pcb_path,
            step_um=step_um_eff,
            via_od_override_um=raw_cfg.via_od_override_um,
            via_drill_override_um=raw_cfg.via_drill_override_um,
            dedicated_plane_layers=raw_cfg.dedicated_plane_layers,
            max_grid_cells=raw_cfg.max_grid_cells,
            extra_widths_um=extra_min_widths,
            allow_auto_coarsen=(raw_cfg.step_um == 0 or (raw_cfg.auto_config and raw_cfg.step_um == DEFAULT_STEP_UM)),
        )
        # Apply unscoped and outer-layer .kicad_dru netclass track_width minima during routing so
        # outer tracks get full clearance; emit.py clamps inner layers down to any narrower inner rule.
        if dru_pre.netclass_min_widths_um:
            dru_mw = dict(raw_cfg.min_widths_mm)
            for _nc_nm, _lscope, _min_um in dru_pre.netclass_min_widths_um:
                if _min_um <= 0 or _lscope.lower() == "inner":
                    continue
                _mw_mm = _min_um / 1000.0
                for _nn, _cls_set in (getattr(eb, "net_classes", None) or {}).items():
                    if _nc_nm in _cls_set and (_nn not in dru_mw or _mw_mm > dru_mw[_nn]):
                        dru_mw[_nn] = _mw_mm
            if dru_mw != dict(raw_cfg.min_widths_mm):
                raw_cfg = _dc_replace(raw_cfg, min_widths_mm=dru_mw)
        ext_s = time.perf_counter() - t_ext
        eff_cfg = auto_configure_board(eb, raw_cfg)
        L = len(eb.route_layers)
        known_nets = set(eb.net_ids.keys())
        eligible_nets = compute_eligible_nets(eb, eff_cfg)

        print(
            f"[route] extracted {pcb_path.name} ({eb.copper_count}L, route={eb.route_layers}, "
            f"grid={eb.W}x{eb.H}@{eb.step_um}um, planes={eb.plane_nets}, pours={sorted(eb.pour_nets)}) in {ext_s:.2f}s",
            file=sys.stderr,
            flush=True,
        )
        if eff_cfg.auto_config:
            lcosts_log = default_layer_costs(L, eff_cfg)
            print(
                f"[route] auto-config: step_um={eb.step_um} layer_costs={lcosts_log} "
                f"target_widths={len(eff_cfg.target_widths_mm)} net(s)",
                file=sys.stderr,
                flush=True,
            )

        preseeded_tracks: List[TrackSeg] = []
        preseeded_vias: List[ViaPt] = []
        preseeded_net_names: Set[str] = set()
        preserved = PreservedCopper()

        if eff_cfg.lock_existing_copper:
            preserved = extract_preserved_copper(pcb_path, eb)
            if preserved.uuids:
                stamp_copper_into_static(
                    eb,
                    eb.static,
                    preserved.tracks,
                    (),
                    cushion_mm=DEFAULT_MARGINS.raster_cushion_mm,
                    extra_cu_geoms=preserved.arc_polys,
                    extra_via_specs=preserved.via_specs,
                )
                print(
                    f"[route] locked {len(preserved.tracks)} existing track(s), "
                    f"{preserved.arc_count} arc(s), and {len(preserved.vias)} via(s)",
                    file=sys.stderr,
                    flush=True,
                )

        if donor_resolved is not None and eff_cfg.preseed_donor_nets:
            d_tr, d_v, d_nets = _extract_donor_preseed(
                donor_resolved, pcb_path, eb, eff_cfg, eligible_nets=eligible_nets,
            )
            if d_tr or d_v:
                preseeded_tracks.extend(d_tr)
                preseeded_vias.extend(d_v)
                preseeded_net_names.update(d_nets)
                stamp_copper_into_static(eb, eb.static, d_tr, d_v, cushion_mm=0.004)
                print(
                    f"[route] preseeded {len(d_tr)} donor segment(s) and {len(d_v)} via(s) across {sorted(d_nets)}",
                    file=sys.stderr,
                    flush=True,
                )

        # P4 Slices 1-3: Discover diff pairs -> group vascular fascicles -> Fascicle-Physarum -> Coupled-Pose C Core
        from slime.route.diffpairs import discover_diff_pairs, group_fascicles, route_diff_pair_poses
        from slime.sexpr_io import load_kicad_pro_netclasses

        _pro_cls_specs, _, _ = load_kicad_pro_netclasses(pcb_path.with_suffix(".kicad_pro"))
        dp_discovery = discover_diff_pairs(
            eb,
            eligible_nets=eligible_nets - preseeded_net_names - preserved.nets,
            pro_class_specs=_pro_cls_specs,
            dru=dru_pre,
        )
        dp_hops_all = dp_discovery.hops
        dp_fascicles_all = group_fascicles(eb, dp_hops_all)
        hs_return_nets = set(dp_discovery.hs_nets)

        # Pre-compute Physarum guide once so backup seed retries reuse it at zero extra cost
        shared_phys_guide: Optional[PhysarumGuide] = None
        if eff_cfg.use_physarum:
            _emit_progress(on_progress, {"stage": "physarum"})
            use_nlayer_phys = (
                eb.copper_count > 2
                or len(eb.route_layers) > 2
                or eff_cfg.allow_blind_buried_vias
                or eff_cfg.allow_microvias
            )
            if use_nlayer_phys:
                shared_phys_guide = solve_physarum_nlayer(
                    eb,
                    rule_keepouts=_collect_all_keepouts(eb),
                    fp_bodies=eb.fp_bodies,
                    fp_bodies_back=eb.fp_bodies_back,
                    pitch_mm=eff_cfg.physarum_pitch_mm,
                    n_iters=eff_cfg.physarum_iters,
                    gamma=eff_cfg.physarum_gamma,
                    allow_blind_buried=eff_cfg.allow_blind_buried_vias,
                    allow_microvias=eff_cfg.allow_microvias,
                    remote_url=eff_cfg.physarum_remote,
                    eligible_nets=eligible_nets,
                    diff_pair_hops=dp_hops_all,
                    fascicles=dp_fascicles_all,
                )
            else:
                shared_phys_guide = solve_physarum_2layer(
                    eb,
                    rule_keepouts=_collect_all_keepouts(eb),
                    fp_bodies=eb.fp_bodies,
                    fp_bodies_back=eb.fp_bodies_back,
                    pitch_mm=eff_cfg.physarum_pitch_mm,
                    n_iters=eff_cfg.physarum_iters,
                    gamma=eff_cfg.physarum_gamma,
                    remote_url=eff_cfg.physarum_remote,
                    eligible_nets=eligible_nets,
                    diff_pair_hops=dp_hops_all,
                    fascicles=dp_fascicles_all,
                )
            print(
                f"[slime] physarum ({shared_phys_guide.backend}): "
                f"{shared_phys_guide.runtime_ms:.1f} ms"
                + (f" (fallback: {shared_phys_guide.fallback_reason})" if shared_phys_guide.fallback_reason else ""),
                file=sys.stderr,
                flush=True,
            )

        from .elastic import discover_single_ended_match_groups as _disc_se_early
        _se_excl_early = {n for h in dp_hops_all for n in (h.p_net, h.n_net)} | preseeded_net_names | preserved.nets
        se_groups_early = _disc_se_early(eb, exclude_nets=_se_excl_early) if eff_cfg.auto_config else []

        shared_slime_plan: Optional[SlimePlan] = (
            build_slime_plan(eb, shared_phys_guide, fascicles=dp_fascicles_all, se_groups=se_groups_early)
            if shared_phys_guide is not None
            else None
        )

        coupled_dp_hops = []
        partial_dp_nets: Set[str] = set()
        dp_s = 0.0
        if dp_hops_all and eff_cfg.auto_config:
            t_dp = time.perf_counter()
            dp_tr, dp_v, dp_complete_nets, partial_dp_nets, coupled_dp_hops, dp_logs = route_diff_pair_poses(
                eb,
                dp_hops_all,
                lcosts=default_layer_costs(L, eff_cfg),
                via_cost=eff_cfg.via_cost,
                phys_guide=shared_phys_guide,
                slime_plan=shared_slime_plan,
                fascicles=dp_fascicles_all,
                fixed_copper_tracks=list(preserved.tracks) + list(preseeded_tracks),
                fixed_copper_vias=list(preserved.vias) + list(preseeded_vias),
                fixed_copper_arcs=preserved.arc_polys,
                fixed_copper_via_specs=preserved.via_specs,
            )
            if dp_tr or dp_v:
                preseeded_tracks.extend(dp_tr)
                preseeded_vias.extend(dp_v)
                preseeded_net_names.update(dp_complete_nets)
                stamp_copper_into_static(eb, eb.static, dp_tr, dp_v, cushion_mm=0.004)
            n_dir = sum(1 for lg in dp_logs if lg.get("status") == "coupled_direct")
            n_hyb = sum(1 for lg in dp_logs if lg.get("status") == "coupled_hybrid")
            rej_hist: Dict[str, int] = defaultdict(int)
            for lg in dp_logs:
                if lg.get("status") == "demoted":
                    rej_hist[str(lg.get("reason", "unknown"))] += 1
            dp_s = time.perf_counter() - t_dp
            print(
                f"[route] diff-pairs (pose-C): discovered={len(dp_hops_all)} coupled={len(coupled_dp_hops)} "
                f"(direct={n_dir} hybrid={n_hyb} multi_pad={len(partial_dp_nets)//2}) "
                f"demoted={len(dp_hops_all) - len(coupled_dp_hops)} reasons={dict(rej_hist)} "
                f"segs={len(dp_tr)} vias={len(dp_v)} in {dp_s:.2f}s",
                file=sys.stderr,
                flush=True,
            )

        demoted_pair_partners: Dict[str, str] = {}
        coupled_ids = {h.hop_id for h in coupled_dp_hops}
        for h_dp in dp_hops_all:
            if h_dp.hop_id not in coupled_ids:
                demoted_pair_partners[h_dp.p_net] = h_dp.n_net
                demoted_pair_partners[h_dp.n_net] = h_dp.p_net

        track_keepouts = _collect_track_keepouts(eb)
        protected_ripup_nets: Set[str] = (
            set(eb.pour_nets)
            | set(eb.plane_nets.keys())
            | set(preseeded_net_names)
            | set(partial_dp_nets)
            | set(preserved.nets)
            | (known_nets - eligible_nets)
        )
        for _dname, ka, _kb, _w in eff_cfg.direct_returns:
            if ka in eb.pads and eb.pads[ka].net:
                protected_ripup_nets.add(eb.pads[ka].net)

        preserve_uuids_opt: Optional[Set[str]] = preserved.uuids or None
        clean_pcb_bytes = pcb_path.read_bytes()

        # Build seed/layer-cost schedule: attempt 0 is primary, backups only run when attempt 0 isn't clean
        attempt_cfgs: List[RouteConfig] = [eff_cfg]
        if eff_cfg.self_heal and eff_cfg.run_drc and eff_cfg.auto_retry_seeds > 0:
            base_lc = default_layer_costs(L, eff_cfg)
            seed_deltas = (17, 43, 71, 103, 139)
            relax_levels = (0.55, 0.35, 0.25)
            for r_idx in range(eff_cfg.auto_retry_seeds):
                sd = eff_cfg.seed + (seed_deltas[r_idx] if r_idx < len(seed_deltas) else 29 * (r_idx + 1))
                lc_try = list(base_lc)
                if L == 2 and eff_cfg.layer_costs is not None:
                    hi_i = 1 if lc_try[1] >= lc_try[0] else 0
                    if lc_try[hi_i] > 0.65:
                        lc_try[hi_i] = relax_levels[min(r_idx, len(relax_levels) - 1)]
                vc_try = max(14.0, round(eff_cfg.via_cost * (0.85 if r_idx == 0 else 0.75), 2))
                iters_try = max(eff_cfg.max_iters, 105)
                attempt_cfgs.append(dataclass_replace(eff_cfg, seed=sd, layer_costs=lc_try, via_cost=vc_try, max_iters=iters_try))

        repair_max_w_idx = 0
        if eff_cfg.min_widths_mm:
            for nn_m in eligible_nets:
                if lookup_target_width(nn_m, eff_cfg.min_widths_mm) is not None:
                    bw_m, ww_m = _select_width_classes(eb, nn_m, eff_cfg.target_widths_mm, eff_cfg.min_widths_mm)
                    repair_max_w_idx = max(repair_max_w_idx, bw_m, ww_m)

        from slime.route.elastic import arcs_to_cu_geoms as _arcs_to_cu_geoms

        def _rebuild_attempt_kh(
            tr_cur: Sequence[TrackSeg],
            vi_cur: Sequence[ViaPt],
            arc_geoms_cur: Optional[Sequence[Tuple[str, int, sh.Geometry]]] = None,
        ) -> KernelHandle:
            return rebuild_kh_with_copper(
                eb,
                list(tr_cur) + preserved.tracks,
                vi_cur,
                max_width_idx=repair_max_w_idx,
                extra_cu_geoms=preserved.arc_polys if arc_geoms_cur is None else arc_geoms_cur,
                extra_via_specs=preserved.via_specs,
            )

        def _run_attempt(attempt_idx: int, a_cfg: RouteConfig):
            if attempt_idx > 0:
                pcb_path.write_bytes(clean_pcb_bytes)
                print(
                    f"[route] retry attempt {attempt_idx}/{len(attempt_cfgs) - 1}: "
                    f"seed={a_cfg.seed} layer_costs={default_layer_costs(L, a_cfg)} via_cost={a_cfg.via_cost}",
                    file=sys.stderr,
                    flush=True,
                )

            res_i = route_inmem(
                eb,
                a_cfg,
                preseeded_tracks=preseeded_tracks,
                preseeded_vias=preseeded_vias,
                preseeded_net_names=preseeded_net_names,
                fixed_copper_tracks=preserved.tracks,
                fixed_copper_vias=preserved.vias,
                fixed_copper_arcs=preserved.arc_polys,
                fixed_copper_via_specs=preserved.via_specs,
                phys_guide=shared_phys_guide,
                slime_plan=shared_slime_plan,
                diff_pair_hops=coupled_dp_hops,
                diff_pair_fascicles=dp_fascicles_all if (coupled_dp_hops or demoted_pair_partners) else (),
                hs_return_nets=hs_return_nets,
                on_progress=on_progress,
                cancel_event=cancel_event,
            )
            tr_i = list(res_i.tracks)
            vi_i = list(res_i.vias)
            lc_i = default_layer_costs(L, a_cfg)

            t_em0 = time.perf_counter()
            do_drc_i = bool(a_cfg.run_drc and not res_i.cancelled)
            # Single refill DRC per intermediate round (skip redundant drc-readonly until final pass!)
            drc_i = emit_and_refill_kicad(
                eb,
                tr_i,
                vi_i,
                out_dir,
                double_refill=False,
                run_drc=do_drc_i,
                verify_readonly=False,
                preserve_uuids=preserve_uuids_opt,
                via_spans=res_i.via_spans if (a_cfg.allow_blind_buried_vias or a_cfg.allow_microvias) else None,
                arcs=res_i.arcs,
            )
            sh_stats: Dict[str, int] = {
                "stage1a": 0,
                "stage1b": 0,
                "stage2_astar": 0,
                "stage2_local_bfs": 0,
                "stage3_healed": 0,
                "stage3_seam_bridges": 0,
                "stage3_mini_neg": 0,
                "stage3_nets_rerouted": 0,
                "starved_thermals_healed": 0,
            }

            if do_drc_i:
                k = pcbnew()
                dynamic_via_nodes: Dict[Tuple[str, float, float], int] = {}
                kh = _rebuild_attempt_kh(tr_i, vi_i)
                attempt_arc_polys = list(preserved.arc_polys) + _arcs_to_cu_geoms(res_i.arcs)
                failed_s3_islands: Set[Tuple[str, float, float]] = set()
                try:
                    kh_stale = False
                    prev_opens = -1
                    s12_stalled_rounds = 0
                    t_sh_start = time.perf_counter()
                    for _clean_it in range(14):
                        if drc_i["violations"] == 0 and drc_i["unconnected"] == 0:
                            break
                        if _clean_it >= 2 and (time.perf_counter() - t_sh_start) > 48.0:
                            print(
                                f"  [self-heal] time budget reached at round {_clean_it} "
                                f"(viol={drc_i['violations']} opens={drc_i['unconnected']})",
                                file=sys.stderr,
                                flush=True,
                            )
                            break
                        if _is_cancelled(cancel_event):
                            break
                        cur_opens = int(drc_i["unconnected"])
                        if prev_opens >= 0 and cur_opens >= prev_opens:
                            s12_stalled_rounds += 1
                        else:
                            s12_stalled_rounds = 0
                        prev_opens = cur_opens
                        if kh_stale:
                            kh.close()
                            kh = _rebuild_attempt_kh(tr_i, vi_i, attempt_arc_polys)
                            dynamic_via_nodes.clear()
                            kh_stale = False

                        dr_json = out_dir / "drc-refill1.json"
                        dr_now = json.loads(dr_json.read_bytes()) if dr_json.is_file() else {}
                        changed = False
                        tracks_modified = False
                        stage3_changed = False

                        vi_i, n_pruned = prune_dangling_vias(
                            dr_now, vi_i, eligible_nets, eb=eb, kh=kh, dynamic_via_nodes=dynamic_via_nodes,
                        )
                        if n_pruned:
                            print(f"  [prune] removed {n_pruned} dangling stitch via(s)", file=sys.stderr, flush=True)
                            changed = True
                            kh_stale = True

                        tr_i, n_tr_pruned = prune_dangling_tracks(
                            dr_now,
                            tr_i,
                            vi_i + preserved.vias,
                            eb,
                            eligible_nets,
                            extra_tracks=preserved.tracks,
                            extra_cu_geoms=attempt_arc_polys,
                            preserve_uuids=preserve_uuids_opt,
                        )
                        if n_tr_pruned:
                            print(f"  [prune] removed {n_tr_pruned} dangling track stub(s)", file=sys.stderr, flush=True)
                            changed = True
                            tracks_modified = True
                            kh_stale = True

                        tr_i, snapped = snap_tracks_to_via_centers(dr_now, tr_i, vi_i + preserved.vias, eb, eligible_nets)
                        if snapped:
                            changed = True
                            tracks_modified = True
                            kh_stale = True

                        if kh_stale:
                            kh.close()
                            kh = _rebuild_attempt_kh(tr_i, vi_i, attempt_arc_polys)
                            dynamic_via_nodes.clear()
                            kh_stale = False

                        open_pour_nets = sorted({
                            nm for item in dr_now.get("unconnected_items", [])
                            for it_o in item.get("items", [])
                            for nm in [match_known_net(it_o.get("description", ""), eligible_nets)]
                            if nm and nm in eb.pour_nets and nm in eligible_nets and nm in eb.net_ids
                        })
                        b_ref: Any = None
                        exact_checker: Optional[ExactViaChecker] = None
                        pour_bridged = False
                        bridge_round_stats: Dict[str, int] = {}
                        if open_pour_nets:
                            b_ref = k.LoadBoard(str(eb.pcb_path))
                            exact_checker = ExactViaChecker.from_copper(
                                eb,
                                tr_i + preserved.tracks,
                                vi_i,
                                extra_cu_geoms=preserved.arc_polys,
                                extra_via_specs=preserved.via_specs,
                            )
                            for net_nm in open_pour_nets:
                                _bw_p, _ww_p, lmask_p, min_w_p, locked_rli_p, pol_err_p = _resolve_net_policy(
                                    eb, net_nm, a_cfg,
                                )
                                if pol_err_p is not None:
                                    continue
                                n_before = len(tr_i)
                                bridged = bridge_net_components(
                                    b_ref,
                                    eb,
                                    kh,
                                    net_nm,
                                    lcosts=lc_i,
                                    via_cost=a_cfg.via_cost,
                                    emit_seg=lambda la, u_pt, v_pt, w_mm, _nn=net_nm: tr_i.append((_nn, la, w_mm, u_pt, v_pt)),
                                    emit_via=lambda vx, vy, _nn=net_nm: vi_i.append((_nn, vx, vy)),
                                    vias=vi_i + preserved.vias,
                                    dynamic_via_nodes=dynamic_via_nodes,
                                    exact_via_checker=exact_checker,
                                    probe_step_mm=0.05,
                                    hf=1.18,
                                    max_main_pts=400,
                                    max_sub_pts=40,
                                    max_targets=12,
                                    use_local_bfs=a_cfg.self_heal,
                                    stats=bridge_round_stats,
                                    layer_mask=lmask_p,
                                    min_width_mm=min_w_p,
                                    allow_vias=(locked_rli_p is None),
                                )
                                if bridged:
                                    pour_bridged = True
                                    changed = True
                                    if len(tr_i) != n_before:
                                        tracks_modified = True
                            for sk in ("stage1a", "stage1b", "stage2_astar", "stage2_local_bfs"):
                                sh_stats[sk] += bridge_round_stats.get(sk, 0)
                            if pour_bridged:
                                print(
                                    f"  [self-heal:S1/S2] bridged pour island(s): "
                                    f"S1a={bridge_round_stats.get('stage1a', 0)} "
                                    f"S1b={bridge_round_stats.get('stage1b', 0)} "
                                    f"S2_astar={bridge_round_stats.get('stage2_astar', 0)} "
                                    f"S2_local={bridge_round_stats.get('stage2_local_bfs', 0)} "
                                    f"left={bridge_round_stats.get('unhealed', 0)}",
                                    file=sys.stderr,
                                    flush=True,
                                )

                        # Stage 3: Targeted Rip-Up & Heal (3a via, 3b same-layer seam, 3c 4-net mini-negotiation)
                        if a_cfg.self_heal and open_pour_nets and ((not pour_bridged) or s12_stalled_rounds >= 1):
                            if b_ref is None:
                                b_ref = k.LoadBoard(str(eb.pcb_path))
                            s3_stats: Dict[str, int] = {}
                            if _ripup_and_heal_trapped_islands(
                                b_ref,
                                eb,
                                open_pour_nets,
                                tr_i,
                                vi_i,
                                cfg=a_cfg,
                                lcosts=lc_i,
                                track_keepouts=track_keepouts,
                                protected_nets=protected_ripup_nets,
                                max_islands=16,
                                stats=s3_stats,
                                failed_island_keys=failed_s3_islands,
                                preserved=preserved if preserved.uuids else None,
                            ):
                                for sk in ("stage3_healed", "stage3_seam_bridges", "stage3_mini_neg", "stage3_nets_rerouted"):
                                    sh_stats[sk] += s3_stats.get(sk, 0)
                                changed = True
                                tracks_modified = True
                                stage3_changed = True
                                kh_stale = True

                        if dr_now.get("unconnected_items") and not stage3_changed:
                            if exact_checker is None:
                                exact_checker = ExactViaChecker.from_copper(
                                    eb,
                                    tr_i + preserved.tracks,
                                    vi_i,
                                    extra_cu_geoms=preserved.arc_polys,
                                    extra_via_specs=preserved.via_specs,
                                )
                            if _repair_non_pour_opens(
                                dr_now,
                                eb,
                                kh,
                                eligible_nets,
                                tr_i,
                                vi_i,
                                dynamic_via_nodes,
                                lc_i,
                                a_cfg.via_cost,
                                exact_via_checker=exact_checker,
                                cfg=a_cfg,
                                extra_vias=preserved.vias,
                                extra_cu_geoms=preserved.arc_polys,
                            ):
                                changed = True
                                tracks_modified = True

                        # Stage 4: Heal starved_thermal SMD pads on eligible pour nets before refill
                        if a_cfg.heal_starved_thermals and drc_i["violation_types"].get("starved_thermal", 0) > 0:
                            n_therm = heal_starved_thermals(eb.pcb_path, dr_now, eb.pour_nets & eligible_nets)
                            if n_therm > 0:
                                sh_stats["starved_thermals_healed"] += n_therm
                                print(
                                    f"  [self-heal:S4] converted {n_therm} starved_thermal SMD pad(s) to full zone connect",
                                    file=sys.stderr,
                                    flush=True,
                                )
                                changed = True

                        if not changed:
                            break
                        if tracks_modified and a_cfg.enforce_octilinear:
                            tr_i, _ = enforce_octilinear_tracks(
                                eb,
                                tr_i,
                                vias=vi_i,
                                rule_polys=track_keepouts,
                                extra_tracks=preserved.tracks,
                                extra_vias=preserved.vias if not preserved.via_specs else (),
                                extra_cu_geoms=preserved.arc_polys,
                                extra_via_specs=preserved.via_specs,
                            )
                        tr_i = simplify_collinear_tracks(tr_i, vi_i)
                        v_keep_i = {(vn, round(vx, 3), round(vy, 3)) for vn, vx, vy in vi_i}
                        vspans_i = (
                            [vs for vs in res_i.via_spans if (vs[0], round(vs[1], 3), round(vs[2], 3)) in v_keep_i]
                            if (a_cfg.allow_blind_buried_vias or a_cfg.allow_microvias)
                            else None
                        )
                        drc_i = emit_and_refill_kicad(
                            eb,
                            tr_i,
                            vi_i,
                            out_dir,
                            double_refill=False,
                            run_drc=True,
                            verify_readonly=False,
                            preserve_uuids=preserve_uuids_opt,
                            via_spans=vspans_i,
                            arcs=res_i.arcs,
                        )
                finally:
                    kh.close()

            if do_drc_i and ((drc_i["violations"] or 0) > 0 or (drc_i["unconnected"] or 0) > 0):
                print(
                    f"  [self-heal] attempt {attempt_idx} ended with viol={drc_i['violations']} "
                    f"opens={drc_i['unconnected']} types={drc_i['violation_types']}",
                    file=sys.stderr,
                    flush=True,
                )

            _NON_ROUTING_DRC_TYPES = frozenset({
                "silk_over_copper",
                "silk_overlap",
                "silk_edge_clearance",
                "text_height",
                "text_thickness",
                "courtyards_overlap",
                "courtyard_overlap",
                "malformed_courtyard",
                "lib_footprint_issues",
                "footprint_symbol_mismatch",
                "footprint_type_mismatch",
                "padstack",
            })
            drc_skipped_i = bool(drc_i.get("drc_skipped"))
            err_types_i = drc_i.get("error_violation_types")
            if err_types_i is None:
                err_types_i = drc_i.get("violation_types", {})
            route_viol_i = (
                sum(
                    int(cnt)
                    for vtype, cnt in err_types_i.items()
                    if vtype not in _NON_ROUTING_DRC_TYPES
                )
                if not drc_skipped_i
                else 10**9
            )
            tot_len_i = sum(math.dist(u, v) for _, _, _, u, v in tr_i)
            # Cancelled and drc_skipped attempts NEVER outscore a verified completed attempt (H8)
            score_i = (
                1 if res_i.cancelled else 0,
                1 if drc_skipped_i else 0,
                int(drc_i["unconnected"]) if drc_i.get("unconnected") is not None else 10**9,
                route_viol_i,
                int(drc_i["schematic_parity"]) if drc_i.get("schematic_parity") is not None else 10**9,
                int(res_i.remaining_conflicts),
                round(tot_len_i, 2),
            )
            return {
                "score": score_i,
                "inmem_res": res_i,
                "tracks": tr_i,
                "vias": vi_i,
                "drc": drc_i,
                "self_heal_stats": sh_stats,
                "pcb_bytes": pcb_path.read_bytes(),
                "cfg": a_cfg,
                "emit_s": time.perf_counter() - t_em0,
                "attempt_idx": attempt_idx,
            }

        best_win: Optional[Dict[str, Any]] = None
        emit_s_total = 0.0
        attempts_run = 0
        operation_cancelled = False
        for idx_a, a_cfg in enumerate(attempt_cfgs):
            # Stop BEFORE resetting the board for another seed if cancellation was requested (H8)
            if idx_a > 0 and _is_cancelled(cancel_event):
                operation_cancelled = True
                break
            attempts_run = idx_a + 1
            cand = _run_attempt(idx_a, a_cfg)
            emit_s_total += cand["emit_s"]
            if best_win is None or cand["score"] < best_win["score"]:
                best_win = cand
            sc = cand["score"]
            if cand["inmem_res"].cancelled:
                operation_cancelled = True
                break
            if sc[0] == 0 and sc[1] == 0 and sc[2] == 0 and sc[3] == 0 and sc[4] == 0:
                break
            # Persist best non-clean attempt into failed-project before starting slower backup retries
            # so an external timeout/SIGTERM never discards a completed low-violation board.
            if best_win is cand and (idx_a + 1) < len(attempt_cfgs):
                ckpt_pub = out_dir / "failed-project"
                if (
                    not ckpt_pub.is_symlink()
                    and not _is_same_or_within(in_path, ckpt_pub)
                    and (donor_resolved is None or not _is_same_or_within(donor_resolved, ckpt_pub))
                ):
                    ckpt_tmp = Path(tempfile.mkdtemp(prefix=".ckpt-", dir=str(out_dir)))
                    try:
                        shutil.copytree(stage_dir, ckpt_tmp, dirs_exist_ok=True, symlinks=True)
                        (ckpt_tmp / pcb_path.name).write_bytes(best_win["pcb_bytes"])
                        mark_dir_owned(ckpt_tmp)
                        assert_owned_or_empty_dir(ckpt_pub)
                        replace_dir_atomically(ckpt_tmp, ckpt_pub, require_owned=True)
                    except Exception:
                        shutil.rmtree(ckpt_tmp, ignore_errors=True)

        if best_win is None:
            raise RuntimeError("No routing attempts executed")
        inmem_res: InMemRouteResult = best_win["inmem_res"]
        tracks: List[TrackSeg] = best_win["tracks"]
        vias: List[ViaPt] = best_win["vias"]
        drc_receipt: Dict = best_win["drc"]
        self_heal_stats: Dict[str, int] = best_win["self_heal_stats"]
        win_cfg: RouteConfig = best_win["cfg"]
        any_cancelled = bool(inmem_res.cancelled or operation_cancelled)

        # Always restore best completed attempt bytes if a later retry touched disk
        if best_win["attempt_idx"] != attempts_run - 1:
            pcb_path.write_bytes(best_win["pcb_bytes"])

        do_drc = bool(win_cfg.run_drc and not inmem_res.cancelled and not operation_cancelled)
        if do_drc:
            t_fin = time.perf_counter()
            # Run canonical final double-refill + read-only DRC ONCE at the very end!
            drc_receipt = verify_final_drc(
                pcb_path,
                out_dir,
                emitted_tracks=drc_receipt["emitted_tracks"],
                emitted_vias=drc_receipt["emitted_vias"],
                double_refill=not win_cfg.fast_mode,
                prev_refill_sha256=drc_receipt["pcb_sha256"],
            )
            for _post_it in range(3):
                if (
                    drc_receipt["violation_types"].get("via_dangling", 0) == 0
                    and drc_receipt["violation_types"].get("track_dangling", 0) == 0
                    and drc_receipt["violation_types"].get("track_not_centered_on_via", 0) == 0
                    and (not win_cfg.heal_starved_thermals or drc_receipt["violation_types"].get("starved_thermal", 0) == 0)
                ):
                    break
                dr_post = json.loads((out_dir / "drc-readonly.json").read_bytes())
                final_arc_polys = list(preserved.arc_polys) + _arcs_to_cu_geoms(inmem_res.arcs)
                vias, n_pruned = prune_dangling_vias(dr_post, vias, eligible_nets)
                tracks, n_tr_pruned = prune_dangling_tracks(
                    dr_post,
                    tracks,
                    vias + preserved.vias,
                    eb,
                    eligible_nets,
                    extra_tracks=preserved.tracks,
                    extra_cu_geoms=final_arc_polys,
                    preserve_uuids=preserve_uuids_opt,
                )
                tracks, snapped = snap_tracks_to_via_centers(dr_post, tracks, vias + preserved.vias, eb, eligible_nets)
                n_therm = 0
                if win_cfg.heal_starved_thermals and drc_receipt["violation_types"].get("starved_thermal", 0) > 0:
                    n_therm = heal_starved_thermals(eb.pcb_path, dr_post, eb.pour_nets & eligible_nets)
                    if n_therm > 0:
                        self_heal_stats["starved_thermals_healed"] += n_therm
                        print(
                            f"  [self-heal:S4] converted {n_therm} starved_thermal SMD pad(s) to full zone connect",
                            file=sys.stderr,
                            flush=True,
                        )
                if not (n_pruned or n_tr_pruned or snapped or n_therm):
                    break
                if snapped and win_cfg.enforce_octilinear:
                    tracks, _ = enforce_octilinear_tracks(
                        eb,
                        tracks,
                        vias=vias,
                        rule_polys=track_keepouts,
                        extra_tracks=preserved.tracks,
                        extra_vias=preserved.vias if not preserved.via_specs else (),
                        extra_cu_geoms=preserved.arc_polys,
                        extra_via_specs=preserved.via_specs,
                    )
                tracks = simplify_collinear_tracks(tracks, vias)
                v_keep_fin = {(vn, round(vx, 3), round(vy, 3)) for vn, vx, vy in vias}
                vspans_fin = (
                    [vs for vs in inmem_res.via_spans if (vs[0], round(vs[1], 3), round(vs[2], 3)) in v_keep_fin]
                    if (win_cfg.allow_blind_buried_vias or win_cfg.allow_microvias)
                    else None
                )
                drc_receipt = emit_and_refill_kicad(
                    eb,
                    tracks,
                    vias,
                    out_dir,
                    double_refill=not win_cfg.fast_mode,
                    run_drc=True,
                    verify_readonly=True,
                    preserve_uuids=preserve_uuids_opt,
                    via_spans=vspans_fin,
                    arcs=inmem_res.arcs,
                )
            emit_s_total += time.perf_counter() - t_fin

        non_oct_segs, max_ang_err_deg = audit_octilinear_angles(tracks)

        len_by_layer: Dict[str, float] = defaultdict(float)
        len_by_net: Dict[str, float] = defaultdict(float)
        for nn, li, _, u, v in tracks:
            d = math.dist(u, v)
            len_by_layer[eb.route_layers[li]] += d
            len_by_net[nn] += d

        final_policy_violations = _validate_copper_scope_and_policy(eb, win_cfg, eligible_nets, tracks, vias)
        final_failures = [f.to_dict() for f in inmem_res.unrouted_net_failures]
        existing_fail_descs = {str(f.get("description", "")) for f in final_failures}
        for pmsg in final_policy_violations:
            if pmsg not in existing_fail_descs:
                final_failures.append(UnroutedNetFailure(
                    net_name="",
                    failure_type="constraint_unsatisfied",
                    category="RULES",
                    retryable=False,
                    permanent_blocker=True,
                    description=pmsg,
                ).to_dict())
        grid_clean_final = bool(inmem_res.converged and not final_policy_violations)
        if final_policy_violations and isinstance(drc_receipt, dict) and not drc_receipt.get("drc_skipped"):
            drc_receipt = dict(drc_receipt)
            vtypes_fin = dict(drc_receipt.get("violation_types") or {})
            vtypes_fin["slime_policy_violation"] = vtypes_fin.get("slime_policy_violation", 0) + len(final_policy_violations)
            drc_receipt["violation_types"] = vtypes_fin
            drc_receipt["violations"] = int(drc_receipt.get("violations") or 0) + len(final_policy_violations)

        total_s = time.perf_counter() - t0
        neg_s = inmem_res.timing_seconds.get("negotiate", 0.0)
        widen_s = inmem_res.timing_seconds.get("widen", 0.0)
        pcb_name = pcb_path.name
        summary = {
            "board": pcb_name,
            "routed_pcb": "",
            "copper_layers": eb.copper_count,
            "route_layers": eb.route_layers,
            "step_um": eb.step_um,
            "seed_used": win_cfg.seed,
            "attempt_count": attempts_run,
            "restored_donor_zones": restored_zones,
            "physarum_backend": None if inmem_res.physarum_backend == "off" else inmem_res.physarum_backend,
            "physarum_fallback_reason": inmem_res.physarum_fallback_reason,
            "physarum_ms": round(inmem_res.timing_seconds.get("physarum", 0.0) * 1000.0, 2),
            "grid_solved_clean": grid_clean_final,
            "cancelled": any_cancelled,
            "grid_final_conflicts": inmem_res.remaining_conflicts,
            "negotiate_iters": inmem_res.iterations,
            "plane_drop_misses": inmem_res.plane_drop_misses,
            "unrouted_net_failures": final_failures,
            "local_gnd_return_vias": int(inmem_res.octilinear_stats.get("local_gnd_return_vias", 0)),
            "gnd_stitch_vias": int(inmem_res.octilinear_stats.get("gnd_stitch_vias", 0)),
            "widened_segments": int(inmem_res.octilinear_stats.get("widened_segments", 0)),
            "straighten_stats": inmem_res.octilinear_stats,
            "self_heal_stats": self_heal_stats,
            "non_oct_segments": non_oct_segs,
            "max_angle_error_deg": round(max_ang_err_deg, 4),
            "total_track_length_mm": round(sum(len_by_layer.values()), 3),
            "length_by_layer_mm": {k_: round(v_, 3) for k_, v_ in sorted(len_by_layer.items())},
            "target_net_lengths_mm": {nn: round(len_by_net.get(nn, 0.0), 3) for nn in sorted(win_cfg.target_widths_mm)},
            "timing_seconds": {
                "extract": round(ext_s, 2),
                "physarum": round(inmem_res.timing_seconds.get("physarum", 0.0), 2),
                "diffpairs": round(dp_s, 2),
                "negotiate": round(neg_s, 2),
                "widen": round(widen_s, 2),
                "straighten": round(inmem_res.timing_seconds.get("straighten", 0.0), 2),
                "negotiate_and_widen": round(neg_s + widen_s, 2),
                "emit_and_drc": round(emit_s_total, 2),
                "total": round(total_s, 2),
            },
            "drc": drc_receipt,
        }

        # Publish staged project atomically ONLY after routing/DRC completed without error (B1).
        # Never overwrite an existing owned `out_dir/project` with a failed run: keep failed output
        # separately under `out_dir/failed-project`.
        mark_dir_owned(stage_dir)
        if route_succeeded(summary):
            publish_dir = proj_dir
        else:
            publish_dir = out_dir / "failed-project"
            if publish_dir.is_symlink():
                raise ValueError(f"Refusing to replace symlink directory: {publish_dir}")
            if _is_same_or_within(in_path, publish_dir):
                raise ValueError(f"Refusing to overwrite input {in_path} inside output directory {publish_dir}")
            if donor_resolved is not None and _is_same_or_within(donor_resolved, publish_dir):
                raise ValueError(f"Refusing to overwrite donor {donor_resolved} inside output directory {publish_dir}")
        assert_owned_or_empty_dir(publish_dir)
        replace_dir_atomically(stage_dir, publish_dir, require_owned=True)
        final_pcb_path = publish_dir / pcb_name
        summary["routed_pcb"] = str(final_pcb_path)
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    atomic_write_json(out_dir / "route-summary.json", summary, indent=2, sort_keys=True)
    print(
        f"[route] DONE in {total_s:.1f}s | tracks={drc_receipt['emitted_tracks']} vias={drc_receipt['emitted_vias']} "
        f"len={summary['total_track_length_mm']}mm | DRC viol={drc_receipt['violations']} "
        f"opens={drc_receipt['unconnected']} parity={drc_receipt['schematic_parity']}"
        + (" [DRC skipped]" if drc_receipt.get("drc_skipped") else "")
        + (" [CANCELLED]" if any_cancelled else ""),
        file=sys.stderr,
        flush=True,
    )
    return summary
