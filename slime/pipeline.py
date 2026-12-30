"""Slime planning from a BoardSpec or an unrouted KiCad board."""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from . import engine, kicad_io
from .engine import SlimeConfig, SlimeResult
from .io_utils import _assert_no_symlink_components, atomic_write_json
from .model import BoardSpec, Pose, verify_hard_geometry
from .overrides import BoardOverrides, apply_overrides, diagnose_result
from .plugins import HookContext, load_active_plugins
from .render import RenderArtifacts, render_kicad_catalog


@dataclass
class PlanArtifacts:
    result: SlimeResult
    report: dict[str, Any]
    placed_pcb: Path | None
    poses_json: Path | None
    report_json: Path | None
    overrides_json: Path | None
    active_hooks: list[str]
    render: RenderArtifacts | None = None


def _write_artifacts(plan: PlanArtifacts, directory: Path, board: Path | None) -> None:
    if board is not None:
        target = directory / f'{board.stem}.placed.kicad_pcb'
        if plan.result.hard_ok:
            plan.placed_pcb = kicad_io.apply_poses_to_kicad(board, target, plan.result.poses)
        else:
            # Never promote a hard-invalid placement artifact; remove any stale prior .placed board.
            plan.placed_pcb = None
            if not target.is_symlink() and target.is_file():
                try:
                    if not target.samefile(board):
                        target.unlink()
                except OSError:
                    pass
    plan.poses_json = kicad_io.save_poses_json(directory / 'poses.json', plan.result.poses)
    plan.report_json = atomic_write_json(directory / 'report.json', plan.report, indent=2)
    plan.overrides_json = directory / 'overrides.json'
    # Exclusive create: even a concurrent editor must win over a new starter.
    try:
        with plan.overrides_json.open('x', encoding='utf-8') as f:
            json.dump(plan.report['starter_overrides'], f, indent=2, allow_nan=False)
            f.write('\n')
    except FileExistsError:
        pass


def plan_board(source: str | Path | BoardSpec, *, out_dir: str | Path | None = None,
               face: str = 'F', overrides: BoardOverrides | str | Path | None = None,
               warm_poses: Mapping[str, Pose] | str | Path | None = None,
               hooks: Sequence[str] = (), disable_default_hooks: bool = False,
               config: SlimeConfig | None = None, remote_url: str | None = None,
               verify: bool = True, render: bool = False, render_quarter: bool = True,
               render_samples: int = 112, render_shadows: bool = False,
               render_fab: dict[str, str] | None = None,
               fix_groups: bool = True,
               mount_courtyards_both_faces: bool = False,
               placer: str = 'cpp',
               schematic: str | Path | None = None) -> PlanArtifacts:
    """Apply policy, solve once with the C++20 Pin-Relation engine, then verify and diagnose.

    Hooks are trusted Python. Defaults precede override hooks and call-site hooks.
    When a sibling `.kicad_sch` (or explicit `schematic` path) exists, schematic
    pin-relation hints (wide-rail decoupling, electrical pin types, ESD clamps) are
    automatically extracted and sent to C++20 via SL02; otherwise C++ extracts all
    pin relations directly from the board netlist via SL01.
    `placer='cpp'` (default) runs the native C++20 Pin-Relation solver;
    `placer='relations_py'` runs the pure-Python reference micro-cell packer.
    """
    if placer not in ('cpp', 'relations_py', 'relations', 'relations_hybrid'):
        raise ValueError(
            f'unsupported placer {placer!r}: expected "cpp" or "relations_py"'
        )
    if isinstance(source, BoardSpec):
        spec, board = source, None
    else:
        board = Path(source)
        if not board.is_file():
            raise FileNotFoundError(f'board file not found: {board}')
        spec = None
    directory = Path(out_dir) if out_dir is not None else None
    if render and (board is None or directory is None):
        raise ValueError('render=True requires a .kicad_pcb source and out_dir')
    if spec is None:
        if board is None:
            raise ValueError('a .kicad_pcb path or BoardSpec is required')
        spec = kicad_io.load_kicad_board(
            board,
            face=face,
            fix_groups=fix_groups,
            mount_courtyards_both_faces=mount_courtyards_both_faces,
        )
    if directory is not None:
        _assert_no_symlink_components(directory)
        directory.mkdir(parents=True, exist_ok=True)
    if isinstance(overrides, (str, Path)):
        overrides = BoardOverrides.load(overrides)
    policy = overrides or BoardOverrides()
    cfg = config or SlimeConfig()
    if isinstance(warm_poses, (str, Path)):
        warm_poses = kicad_io.load_poses_json(warm_poses)
    if warm_poses is None:
        warm_poses = cfg.warm_poses
    spec, cfg, warm = apply_overrides(spec, cfg, policy, warm_poses=warm_poses)
    cfg = replace(cfg, warm_poses=warm)
    if remote_url is not None:
        cfg = replace(cfg, remote_url=remote_url)
    active = load_active_plugins([*policy.hooks, *hooks],
                                 include_defaults=not (disable_default_hooks or policy.disable_default_hooks))
    ctx = HookContext(board, directory, overrides)
    ctx.config = cfg
    for hook in active:
        spec, cfg = hook.pre_condition(spec, cfg, ctx)
        ctx.config = cfg

    # Auto-extract schematic Pin-Relation hints when a sibling .kicad_sch (or explicit schematic) exists!
    sch_ir = None
    sch_src = schematic if schematic is not None else board
    if sch_src is not None and placer in ('cpp', 'relations', 'relations_hybrid', 'relations_py'):
        from .relations import extract_pin_relations
        from .schematic import load_schematic_graph

        sch_graph = None
        try:
            sch_graph = load_schematic_graph(sch_src)
        except FileNotFoundError:
            if schematic is not None:
                raise
        if sch_graph is not None:
            sch_ir = extract_pin_relations(spec, sch_graph, explicit_couples=cfg.explicit_couples)
            ctx.decoupling_owners = dict(sch_ir.decoupling_owners)
            if cfg.relation_hints is None:
                cfg = replace(cfg, relation_hints=sch_ir.to_engine_hints())
                ctx.config = cfg

    # SL01/SL02 rejects *either* incremental input in portfolio mode. Preserve the
    # effective settings (including local-only operation) for any repair hook.
    rel_meta = None
    if cfg.dirty_parts and cfg.warm_poses is not None:
        mode = 'incremental'
        result = engine.solve_slime_incremental(spec, cfg.warm_poses, cfg.dirty_parts, cfg,
                                                       verify=False)
    elif placer in ('relations_py', 'relations', 'relations_hybrid'):
        from .relation_pack import solve_pin_relations
        from .relations import extract_pin_relations

        ir = sch_ir if sch_ir is not None else extract_pin_relations(spec, None, explicit_couples=cfg.explicit_couples)
        ctx.decoupling_owners = dict(ir.decoupling_owners)
        cfg = replace(cfg, warm_poses=None, dirty_parts=())
        rmode = 'relations' if placer in ('relations', 'relations_py') else 'hybrid'
        mode = placer
        result, rel_meta = solve_pin_relations(spec, ir, cfg, mode=rmode)
    else:
        mode = 'portfolio'
        cfg = replace(cfg, warm_poses=None, dirty_parts=())
        result = engine.solve_slime_portfolio(spec, cfg, verify=False)
        # Phase 3.2: closed-loop Physarum-to-placement feedback epoch
        physarum_notes: list[str] = []
        if cfg.physarum_feedback_epochs > 0 and result.hard_ok:
            from .route.physarum import solve_physarum_for_board_spec
            from .plugins.bus_corridor_polish import rank_key

            cur_rank = rank_key(spec, result)
            for _epoch in range(cfg.physarum_feedback_epochs):
                _guide, cong = solve_physarum_for_board_spec(spec, result.poses, remote_url=cfg.remote_url)
                dirty = [ref for ref, val in sorted(cong.items(), key=lambda kv: -kv[1]) if val > 0.05][:6]
                if not dirty:
                    break
                fb_cfg = replace(
                    cfg,
                    seeds=(result.seed_used,),
                    num_threads=1,
                    porosity_strength=cfg.porosity_strength * 1.25,
                    alns_budget_ms=min(80.0, cfg.alns_budget_ms),
                    warm_poses=result.poses,
                    dirty_parts=tuple(dirty),
                    physarum_feedback_epochs=0,
                )
                trial = engine.solve_slime_incremental(spec, result.poses, dirty, fb_cfg, verify=False)
                if trial.hard_ok and rank_key(spec, trial) < cur_rank:
                    wl_ok = trial.total_wl_mm <= result.total_wl_mm * 1.03 + 3.0
                    xng_ok = trial.crossings <= result.crossings + 5
                    hard_fix = (
                        trial.route_summary.unroutable_count < result.route_summary.unroutable_count
                        or trial.route_summary.overlap_cells < result.route_summary.overlap_cells
                    )
                    if hard_fix or (wl_ok and xng_ok):
                        result = trial
                        cur_rank = rank_key(spec, trial)
                        physarum_notes.append(f'improved rank via {", ".join(dirty)}')
                    else:
                        break
                else:
                    break
    ctx.config = replace(cfg, verify=verify)
    for hook in active:
        result = hook.post_solve(spec, result, ctx)
    if verify:
        issues = verify_hard_geometry(spec, result.poses)
        if issues:
            result.hard_ok = False
            detail = 'Shapely: ' + '; '.join(issues)
            result.hard_error = '; '.join(filter(None, (result.hard_error, detail)))

    ranks = {}
    for hook in active:
        key = hook.rank_key(spec, result)
        if key is not None:
            if not isinstance(key, tuple):
                raise TypeError(f'{hook.name}.rank_key must return a tuple or None')
            ranks[hook.name] = list(key)
    names = [hook.name for hook in active]
    report = diagnose_result(spec, result)
    report.update(
        mode=mode,
        active_hooks=names,
        hook_notes=ctx.notes,
        hook_rank_keys=ranks,
        physarum_feedback_notes=locals().get('physarum_notes', []),
    )
    if rel_meta is not None:
        report['pin_relations'] = {
            'mode': rel_meta.mode,
            'seeds_tried': rel_meta.seeds_tried,
            'best_seed': rel_meta.best_seed,
            'relation_counts': rel_meta.relation_counts,
            'micro_cell_counts': rel_meta.micro_cell_counts,
            'timings_ms': rel_meta.timings_ms,
            'polish_notes': rel_meta.polish_notes,
            'decoupling_stats_before': list(rel_meta.decoupling_stats_before),
            'decoupling_stats_after': list(rel_meta.decoupling_stats_after),
            'ir': rel_meta.ir_summary,
        }
    elif sch_ir is not None:
        ir_d = sch_ir.to_dict()
        report['pin_relations'] = {
            'mode': 'cpp_sl02',
            'relation_counts': ir_d['relation_counts'],
            'micro_cell_counts': ir_d['micro_cell_counts'],
            'active_count': ir_d['active_count'],
            'active_edge_count': ir_d['active_edge_count'],
            'decoupling_count': ir_d['decoupling_count'],
        }
    plan = PlanArtifacts(result, report, None, None, None, None, names)
    if directory is not None:
        _write_artifacts(plan, directory, board)
        if render and plan.placed_pcb is not None:
            plan.render = render_kicad_catalog(
                plan.placed_pcb,
                directory / 'render',
                source_dir=board.parent if board is not None else None,
                quarter=render_quarter,
                samples=render_samples,
                shadows=render_shadows,
                fab_options=render_fab,
            )
            plan.report['render'] = plan.render.to_summary()
            if plan.report_json is not None:
                atomic_write_json(plan.report_json, plan.report, indent=2)
    return plan
