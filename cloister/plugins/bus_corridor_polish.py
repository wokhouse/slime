"""One bounded repair of difficult native RouteFlow branches."""
from dataclasses import replace
from math import ceil

from cloister import routeflow
from cloister.overrides import _branch_refs

NAME = 'bus_corridor_polish'
DESCRIPTION = 'Try one incremental repair of blocked, overlapping or circuitous branches.'


def rank_key(spec, result):
    """Match rank_of in cpp/rf_solver.cpp, including the 5% detour bands."""
    s = result.route_summary
    ratio = s.worst_detour_ratio
    band = 0 if ratio <= 1.15 else ceil((min(ratio, 100.) - 1.15) / .05)
    return (not result.hard_ok, s.unroutable_count, s.overlap_cells, band,
            s.total_vias, result.crossings, result.total_wl_mm, ratio)


def _targets(spec, summary, allowed):
    dirty = {}
    # Overlap is a board-level count; use branch congestion to localize it.
    branches = sorted(summary.results, reverse=True, key=lambda b: (
        not b.found, b.congestion_cost if summary.overlap_cells else 0., b.detour_ratio, b.via_count))
    for branch in branches:
        if branch.found and not summary.overlap_cells and branch.detour_ratio <= 1.25:
            continue
        # Decode RF01 insertion IDs and named branches exactly as diagnostics do.
        for ref in sorted(_branch_refs(spec, branch.branch_id)):
            if not spec.parts[ref].fixed and (not allowed or ref in allowed):
                dirty[ref] = None
                if len(dirty) == 6:
                    return tuple(dirty)
    return tuple(dirty)


def post_solve(spec, result, ctx):
    config = ctx.config or routeflow.RouteFlowConfig(remote_url='local')
    dirty = _targets(spec, result.route_summary, config.dirty_parts)
    if not dirty:
        return result
    # Preserve explicit couples, angle and routing constraints, and backend.
    repair = replace(config, seeds=(result.seed_used,), num_threads=1,
                     alns_budget_ms=min(40., config.alns_budget_ms))
    trial = routeflow.solve_routeflow_incremental(
        spec, warm_poses=result.poses, dirty_parts=dirty, config=repair)
    accept = trial.hard_ok and rank_key(spec, trial) < rank_key(spec, result)
    ctx.notes.append(f"{NAME}: {'accepted' if accept else 'rejected'} repair of {', '.join(dirty)}")
    return trial if accept else result
