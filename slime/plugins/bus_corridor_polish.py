"""One bounded repair of difficult native Slime branches plus stranded bypass-cap rescue."""
from dataclasses import replace
from math import ceil, isfinite

from slime import engine
from slime.config import branch_refs
from slime.plugins.bypass_loop_guard import tighten_bypass_loops

NAME = 'bus_corridor_polish'
DESCRIPTION = 'Try one incremental repair of blocked, overlapping or circuitous branches.'
_MAX_DIRTY_PARTS = 6
_NUCLEUS_PAD_THRESHOLD = 16


def rank_key(spec, result):
    """Match rank_of in cpp/slime_solver.cpp, including the 5% detour bands."""
    s = result.route_summary
    ratio = s.worst_detour_ratio
    if not isfinite(ratio):
        ratio_cmp = float('inf') if ratio != float('-inf') else float('-inf')
        band = ceil((100. - 1.15) / .05) if ratio_cmp > 0 else 0
    else:
        ratio_cmp = ratio
        band = 0 if ratio <= 1.15 else ceil((min(ratio, 100.) - 1.15) / .05)
    return (not result.hard_ok, s.unroutable_count, s.overlap_cells, band,
            s.total_vias, result.crossings, result.total_wl_mm, ratio_cmp)


def _targets(spec, summary, allowed):
    dirty = {}
    deferred_nuclei = {}
    # Overlap is a board-level count; use branch congestion to localize it.
    branches = sorted(summary.results, reverse=True, key=lambda b: (
        not b.found, b.congestion_cost if summary.overlap_cells else 0., b.detour_ratio, b.via_count))
    for branch in branches:
        if branch.found and not summary.overlap_cells and branch.detour_ratio <= 1.25:
            continue
        # Decode SL01 insertion IDs and named branches exactly as diagnostics do.
        # Prefer moving small/satellite endpoints over ripping up dense multi-pin IC nuclei.
        movable = [
            ref for ref in sorted(branch_refs(spec, branch.branch_id))
            if ref in spec.parts and not spec.parts[ref].fixed and (not allowed or ref in allowed)
        ]
        small = [ref for ref in movable if len(spec.parts[ref].pads) < _NUCLEUS_PAD_THRESHOLD]
        chosen = small if small else movable
        for ref in chosen:
            dirty[ref] = None
            if len(dirty) == _MAX_DIRTY_PARTS:
                return tuple(dirty)
        if not branch.found or summary.overlap_cells:
            for ref in movable:
                if ref not in dirty:
                    deferred_nuclei[ref] = None
    for ref in deferred_nuclei:
        if len(dirty) >= _MAX_DIRTY_PARTS:
            break
        dirty[ref] = None
    return tuple(dirty)


def post_solve(spec, result, ctx):
    config = ctx.config or engine.SlimeConfig()
    dirty = _targets(spec, result.route_summary, config.dirty_parts)
    out = result
    if dirty:
        # Preserve explicit couples, angle and routing constraints, and backend.
        repair = replace(config, seeds=(result.seed_used,), num_threads=1,
                         alns_budget_ms=min(40., config.alns_budget_ms))
        trial = engine.solve_slime_incremental(
            spec, warm_poses=result.poses, dirty_parts=dirty, config=repair)
        accept = trial.hard_ok and rank_key(spec, trial) < rank_key(spec, result)
        ctx.notes.append(f"{NAME}: {'accepted' if accept else 'rejected'} repair of {', '.join(dirty)}")
        out = trial if accept else result
    # Rescue severely stranded wide-rail/multi-pin decoupling caps (> 3.0 mm) if bypass_loop_guard didn't run.
    if not getattr(ctx, '_bypass_loop_guard_ran', False):
        out = tighten_bypass_loops(
            spec, out, ctx, trigger_dist_mm=3.0, target_dist_mm=2.0, source_name=NAME
        )
    return out
