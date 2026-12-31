"""Slime planning from a BoardSpec or an unrouted KiCad board."""
from __future__ import annotations

import json
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import shapely as sh

from . import engine, kicad_io
from .config import NM
from .engine import SlimeConfig, SlimeResult
from .io_utils import _assert_no_symlink_components, atomic_write_json
from .model import BoardSpec, Pose, verify_hard_geometry
from .nets import classify_part_role, is_ground_net
from .overrides import BoardOverrides, apply_overrides, diagnose_result
from .plugins import HookContext, load_active_plugins
from .render import RenderArtifacts, render_kicad_catalog


def _select_under_courtyard_opposite_face(
    spec: BoardSpec,
    *,
    z_via_mm: float = 1.55,
) -> list[str]:
    """Pure 3D-potential opposite-face selection (F.Cu -> B.Cu).

    Selects movable 2-pin SMD passives whose anchor IC pads sit deeper inside the
    anchor's courtyard than board-thickness via height (`z_via_mm`), where placing
    directly beneath the pad field on the opposite face via one via is strictly
    shorter in 3D than routing outside the anchor's courtyard on the same face.
    Perimeter packages (QFN/QFP/SOIC/connectors) have depth < 0.8 mm and never flip.
    """
    moving_rule_owners = {r for mr in spec.moving_rules for r in mr.owners}
    drill_polys = [obs.poly for obs in spec.obstacles if obs.kind == "drill" and not obs.poly.is_empty]
    drill_union = sh.union_all(drill_polys) if drill_polys else None

    # Map non-GND net -> list of fixed non-connector SMD anchor pads (e.g., BGA balls)
    net_anchor_pads: dict[str, list[tuple[str, Any]]] = {}
    for net in spec.nets:
        if not net.name or is_ground_net(net.name):
            continue
        apads: list[tuple[str, Any]] = []
        for r, pn in net.pins:
            part = spec.parts.get(r)
            if (
                part is None
                or not part.fixed
                or r.startswith("OPP_")
                or part.court0.is_empty
                or part.role in ("connector", "mounting")
            ):
                continue
            for pd in part.pads:
                if pd.num == pn:
                    if drill_union is not None and not pd.poly0.is_empty and drill_union.intersects(pd.poly0):
                        break
                    apads.append((r, pd))
                    break
        if apads:
            net_anchor_pads[net.name] = apads

    selected: list[str] = []
    for ref, part in sorted(spec.parts.items()):
        if part.fixed or ref.startswith("OPP_"):
            continue
        if not part.is_two_pin or len(part.pads) != 2 or ref in moving_rule_owners:
            continue
        role = classify_part_role(ref, len(part.pads))
        if role in ("connector", "mounting", "switch", "led", "ui"):
            continue
        sig_nets = [pd.net for pd in part.pads if pd.net and not is_ground_net(pd.net)]
        if not sig_nets:
            continue
        flip_ok = False
        for nn in sig_nets:
            apads_n = net_anchor_pads.get(nn)
            if not apads_n:
                continue
            depths: list[float] = []
            for aref, apd in apads_n:
                acourt = spec.parts[aref].court0
                pt = sh.Point(apd.x0_nm, apd.y0_nm)
                if acourt.contains(pt):
                    depths.append(float(acourt.exterior.distance(pt)) / NM)
                else:
                    depths.append(0.0)
            if depths:
                depths.sort()
                med_d = depths[len(depths) // 2]
                if med_d >= z_via_mm:
                    flip_ok = True
                    break
        if flip_ok:
            selected.append(ref)
    return selected


def _run_two_face_plan(
    board: Path,
    b_refs: Sequence[str],
    *,
    reason: str,
    out_dir: Path | None,
    overrides: BoardOverrides | str | Path | None,
    hooks: Sequence[str],
    disable_default_hooks: bool,
    config: SlimeConfig | None,
    remote_url: str | None,
    verify: bool,
    render: bool,
    render_quarter: bool,
    render_samples: int,
    render_shadows: bool,
    render_fab: dict[str, str] | None,
    fix_groups: bool,
    mount_courtyards_both_faces: bool,
    placer: str,
    schematic: str | Path | None,
) -> PlanArtifacts:
    """Solve coupled 2-face placement: flip `b_refs` to B.Cu, solve F.Cu, then solve B.Cu with F.Cu OPP_ anchors."""
    from .partition import apply_face_partition_to_kicad

    sch_path = Path(schematic) if schematic is not None else board.with_suffix(".kicad_sch")
    sch_arg: Path | None = sch_path if sch_path.is_file() else None
    b_set = sorted(set(b_refs))

    with TemporaryDirectory() as tmp:
        troot = Path(tmp)
        work_pcb = troot / board.name
        apply_face_partition_to_kicad(board, work_pcb, {r: "B" for r in b_set}, copy_project_files=True)
        # Preserve original .kicad_sch next to work_pcb if board had sibling schematic sheets
        for sch_f in board.parent.glob("*.kicad_sch"):
            dst_s = troot / sch_f.name
            if not dst_s.exists():
                shutil.copy2(sch_f, dst_s)

        spec_f_chk = kicad_io.load_kicad_board(
            work_pcb, face="F", fix_groups=fix_groups, mount_courtyards_both_faces=mount_courtyards_both_faces,
        )
        has_f_mov = any(not p.fixed and not r.startswith("OPP_") for r, p in spec_f_chk.parts.items())
        plan_f: PlanArtifacts | None = None
        if has_f_mov:
            plan_f = plan_board(
                work_pcb,
                out_dir=troot / "f_out",
                face="F",
                overrides=overrides,
                hooks=hooks,
                disable_default_hooks=disable_default_hooks,
                config=config,
                remote_url=remote_url,
                verify=verify,
                render=False,
                fix_groups=fix_groups,
                mount_courtyards_both_faces=mount_courtyards_both_faces,
                placer=placer,
                schematic=sch_arg,
            )
            if plan_f.placed_pcb is not None and plan_f.placed_pcb.is_file():
                shutil.copy2(plan_f.placed_pcb, work_pcb)

        plan_b = plan_board(
            work_pcb,
            out_dir=troot / "b_out",
            face="B",
            overrides=overrides,
            hooks=hooks,
            disable_default_hooks=disable_default_hooks,
            config=config,
            remote_url=remote_url,
            verify=verify,
            render=False,
            fix_groups=fix_groups,
            mount_courtyards_both_faces=mount_courtyards_both_faces,
            placer=placer,
            schematic=sch_arg,
        )

        ok_f = True if plan_f is None else bool(plan_f.result.hard_ok)
        ok_b = bool(plan_b.result.hard_ok)
        merged_poses: dict[str, Pose] = {}
        if plan_f is not None:
            merged_poses.update({r: p for r, p in plan_f.result.poses.items() if not r.startswith("OPP_")})
        merged_poses.update({r: p for r, p in plan_b.result.poses.items() if not r.startswith("OPP_")})

        merged_res = replace(
            plan_b.result,
            hard_ok=(ok_f and ok_b),
            hard_error="; ".join(
                filter(None, (plan_f.result.hard_error if plan_f is not None else "", plan_b.result.hard_error))
            ),
            poses=merged_poses,
            runtime_ms=(plan_f.result.runtime_ms if plan_f is not None else 0.0) + plan_b.result.runtime_ms,
        )
        merged_rep = dict(plan_b.report)
        merged_rep["hard_ok"] = merged_res.hard_ok
        merged_rep["two_face"] = {
            "reason": reason,
            "flipped_to_b": b_set,
            "f_movable": sum(1 for r, p in spec_f_chk.parts.items() if not p.fixed and not r.startswith("OPP_")),
            "b_movable": len(b_set),
            "f_hard_ok": ok_f,
            "b_hard_ok": ok_b,
        }
        out_plan = PlanArtifacts(merged_res, merged_rep, None, None, None, None, list(plan_b.active_hooks))

        if out_dir is not None:
            _assert_no_symlink_components(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            target = out_dir / f"{board.stem}.placed.kicad_pcb"
            if merged_res.hard_ok and plan_b.placed_pcb is not None and plan_b.placed_pcb.is_file():
                shutil.copy2(plan_b.placed_pcb, target)
                # Copy project sidecars cleanly beside placed pcb
                for sfx in (".kicad_pro", ".kicad_dru"):
                    sp = board.with_suffix(sfx)
                    if sp.is_file():
                        shutil.copy2(sp, target.with_suffix(sfx))
                out_plan.placed_pcb = target
            out_plan.poses_json = kicad_io.save_poses_json(out_dir / "poses.json", merged_poses)
            out_plan.report_json = atomic_write_json(out_dir / "report.json", merged_rep, indent=2)
            out_plan.overrides_json = out_dir / "overrides.json"
            try:
                with out_plan.overrides_json.open("x", encoding="utf-8") as f:
                    json.dump(merged_rep.get("starter_overrides", {}), f, indent=2, allow_nan=False)
                    f.write("\n")
            except FileExistsError:
                pass
            if render and out_plan.placed_pcb is not None:
                out_plan.render = render_kicad_catalog(
                    out_plan.placed_pcb,
                    out_dir / "render",
                    source_dir=board.parent,
                    quarter=render_quarter,
                    samples=render_samples,
                    shadows=render_shadows,
                    fab_options=render_fab,
                )
                out_plan.report["render"] = out_plan.render.to_summary()
                atomic_write_json(out_plan.report_json, out_plan.report, indent=2)
        return out_plan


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
        if face == 'auto':
            face = spec.face
    else:
        board = Path(source)
        if not board.is_file():
            raise FileNotFoundError(f'board file not found: {board}')
        spec = None
    directory = Path(out_dir) if out_dir is not None else None
    if render and (board is None or directory is None):
        raise ValueError('render=True requires a .kicad_pcb source and out_dir')

    # Coupled 2-face mode ('auto' on .kicad_pcb without single-face warm/dirty override):
    # 1) Pure 3D under-courtyard potential moves interior BGA/array passives directly to B.Cu.
    # 2) If F.Cu single-face solve fails hard_ok (e.g. crowded narrow strip), automatically spill
    #    via partition_kicad_board() across F and B and re-solve both faces cleanly.
    auto_two_face = (
        face == 'auto'
        and board is not None
        and warm_poses is None
        and (config is None or (not config.dirty_parts and config.warm_poses is None))
    )
    if auto_two_face:
        assert board is not None
        spec_probe = kicad_io.load_kicad_board(
            board,
            face='F',
            fix_groups=fix_groups,
            mount_courtyards_both_faces=mount_courtyards_both_faces,
        )
        under_b = _select_under_courtyard_opposite_face(spec_probe)
        if under_b:
            return _run_two_face_plan(
                board,
                under_b,
                reason='3d_under_courtyard_potential',
                out_dir=directory,
                overrides=overrides,
                hooks=hooks,
                disable_default_hooks=disable_default_hooks,
                config=config,
                remote_url=remote_url,
                verify=verify,
                render=render,
                render_quarter=render_quarter,
                render_samples=render_samples,
                render_shadows=render_shadows,
                render_fab=render_fab,
                fix_groups=fix_groups,
                mount_courtyards_both_faces=mount_courtyards_both_faces,
                placer=placer,
                schematic=schematic,
            )
        # Try single-face F first; spill to 2-face partition only if F overflows / fails hard_ok.
        plan_f_auto = plan_board(
            board,
            out_dir=directory,
            face='F',
            overrides=overrides,
            hooks=hooks,
            disable_default_hooks=disable_default_hooks,
            config=config,
            remote_url=remote_url,
            verify=verify,
            render=render,
            render_quarter=render_quarter,
            render_samples=render_samples,
            render_shadows=render_shadows,
            render_fab=render_fab,
            fix_groups=fix_groups,
            mount_courtyards_both_faces=mount_courtyards_both_faces,
            placer=placer,
            schematic=schematic,
        )
        if plan_f_auto.result.hard_ok:
            return plan_f_auto
        from .partition import partition_kicad_board

        try:
            part_res = partition_kicad_board(board, packing_ratio=0.45)
            spill_b = sorted(r for r, f_asgn in part_res.assignments.items() if f_asgn == 'B')
        except Exception:
            spill_b = []
        if not spill_b:
            # Fallback: if all movable parts are on F and area ratio was below 0.45 yet narrow strip failed hard_ok,
            # move half of movable 2-pin SMD passives (non-UI/non-THT) to B.Cu to relieve front congestion.
            mov_pass = [
                r for r, p in sorted(spec_probe.parts.items())
                if not p.fixed and not r.startswith('OPP_') and p.is_two_pin and not any(getattr(pd, 'is_pth', False) for pd in p.pads)
                and classify_part_role(r, len(p.pads)) not in ('connector', 'mounting', 'switch', 'led', 'ui')
            ]
            spill_b = mov_pass[::2]
        if spill_b:
            plan_2f = _run_two_face_plan(
                board,
                spill_b,
                reason='front_overflow_partition',
                out_dir=directory,
                overrides=overrides,
                hooks=hooks,
                disable_default_hooks=disable_default_hooks,
                config=config,
                remote_url=remote_url,
                verify=verify,
                render=render,
                render_quarter=render_quarter,
                render_samples=render_samples,
                render_shadows=render_shadows,
                render_fab=render_fab,
                fix_groups=fix_groups,
                mount_courtyards_both_faces=mount_courtyards_both_faces,
                placer=placer,
                schematic=schematic,
            )
            if plan_2f.result.hard_ok:
                return plan_2f
        # If front face STILL overflows after cell partitioning (e.g., narrow strip with large fixed connector),
        # move movable 2-pin SMD passives onto B.Cu so ICs place cleanly on F.Cu and passives place via OPP_ anchors.
        all_mov_pass = [
            r for r, p in sorted(spec_probe.parts.items())
            if not p.fixed and not r.startswith('OPP_') and p.is_two_pin
            and classify_part_role(r, len(p.pads)) not in ('connector', 'mounting', 'switch', 'led', 'ui')
        ]
        if all_mov_pass and set(all_mov_pass) != set(spill_b):
            plan_2f_pass = _run_two_face_plan(
                board,
                all_mov_pass,
                reason='front_overflow_passives_to_b',
                out_dir=directory,
                overrides=overrides,
                hooks=hooks,
                disable_default_hooks=disable_default_hooks,
                config=config,
                remote_url=remote_url,
                verify=verify,
                render=render,
                render_quarter=render_quarter,
                render_samples=render_samples,
                render_shadows=render_shadows,
                render_fab=render_fab,
                fix_groups=fix_groups,
                mount_courtyards_both_faces=mount_courtyards_both_faces,
                placer=placer,
                schematic=schematic,
            )
            if plan_2f_pass.result.hard_ok:
                return plan_2f_pass
        return plan_f_auto

    if face == 'auto':
        face = 'F'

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
