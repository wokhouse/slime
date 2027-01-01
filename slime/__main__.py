"""CLI entry point for the Slime PCB placement & routing engine (`slime` / `python -B -m slime`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import unittest

from slime.config import VERSION
from slime.route.config import add_route_cli_args, route_config_from_args


def _parse_csv(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [tok.strip() for tok in raw.split(",") if tok.strip()]


def _parse_finish(raw: str | None) -> dict[str, str] | None:
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError("--finish must not be empty (expected e.g. red:enig or black)")
    if ":" in cleaned:
        color, finish = (tok.strip() for tok in cleaned.split(":", 1))
        if not color or not finish:
            raise ValueError(f"Invalid --finish {raw!r}; expected color:finish (e.g. red:enig)")
        return {"color": color, "finish": finish}
    return {"color": cleaned}


def _add_render_args(parser: argparse.ArgumentParser, *, flag_prefix: str = "") -> None:
    desc = f" for {flag_prefix}" if flag_prefix else ""
    parser.add_argument(
        "--quarter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=f"Include scanned US quarter{desc} (default: on).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=112,
        help=f"Cycles samples{desc} (1-256, default: 112).",
    )
    parser.add_argument(
        "--shadows",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=f"Enable cast/contact shadows{desc} (default: off).",
    )
    parser.add_argument(
        "--finish",
        type=str,
        default=None,
        help=f"Optional mask:finish override{desc} (e.g. red:enig, black:hasl).",
    )


def _cmd_plan(args: argparse.Namespace) -> int:
    from slime.engine import SlimeConfig
    from slime.overrides import BoardOverrides
    from slime.pipeline import plan_board

    try:
        overrides = BoardOverrides.load(args.overrides) if args.overrides else BoardOverrides()
        if args.dirty:
            dirty = _parse_csv(args.dirty)
            overrides.dirty_parts = list(dict.fromkeys([*overrides.dirty_parts, *dirty]))

        cfg_kwargs: dict = {}
        if args.seeds:
            try:
                cfg_kwargs["seeds"] = tuple(int(x) for x in _parse_csv(args.seeds))
            except ValueError as exc:
                raise ValueError(f"invalid --seeds {args.seeds!r}: {exc}") from exc
        if args.angle_mode:
            cfg_kwargs["angle_mode"] = args.angle_mode
        if args.alns_ms is not None:
            cfg_kwargs["alns_budget_ms"] = args.alns_ms
        cfg = SlimeConfig(**cfg_kwargs)
        finish = _parse_finish(args.finish)

        warm = args.warm
        if warm is None and overrides.dirty_parts and args.out_dir:
            candidate = Path(args.out_dir) / "poses.json"
            if candidate.is_file():
                warm = candidate
            else:
                print(
                    f"note: --dirty specified without --warm and {candidate} not found; running portfolio mode.",
                    file=sys.stderr,
                )

        artifacts = plan_board(
            args.board,
            out_dir=args.out_dir,
            face=args.face,
            overrides=overrides,
            warm_poses=warm,
            hooks=args.hook or (),
            disable_default_hooks=args.no_default_hooks,
            config=cfg,
            remote_url=args.remote,
            verify=not args.no_verify,
            render=args.render,
            render_quarter=args.quarter,
            render_samples=args.samples,
            render_shadows=args.shadows,
            render_fab=finish,
            placer=args.placer,
            schematic=args.schematic,
        )
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    rep = artifacts.report
    if args.json:
        print(json.dumps(rep, indent=2))
        return 0 if rep["ok"] else 2

    s = rep["summary"]
    status = "OK" if rep["ok"] else "NEEDS_ATTENTION"
    print(
        f"[{status}] mode={rep.get('mode', '?')} backend={s['backend']} "
        f"wall={s['runtime_ms']:.1f}ms seed={s['seed_used']} alns={s['alns_accepted']}"
    )
    print(
        f"  hard_ok={s['hard_ok']} unroutable={s['unroutable_count']} ovl={s['overlap_cells']} "
        f"vias={s['total_vias']} cross={s['crossings']} worst_det={s['worst_detour_ratio']:.3f} "
        f"hpwl={s['weighted_hpwl_mm']:.1f}mm"
    )
    if s.get("hard_error"):
        print(f"  hard_error: {s['hard_error']}")
    print(f"  hooks: {', '.join(artifacts.active_hooks) or '(none)'}")
    for note in rep.get("hook_notes", []):
        print(f"  note: {note}")
    trouble = rep.get("trouble_branches", [])[:3]
    if trouble:
        parts_str = ", ".join(
            f"{b['branch_id']}(det={b['detour_ratio']:.2f},vias={b['via_count']},ok={b['found']})"
            for b in trouble
        )
        print(f"  top branches: {parts_str}")
    tight = rep.get("tight_clearances", [])[:3]
    if tight:
        tight_str = ", ".join(
            f"{t['ref_a']}-{t['ref_b']}(gap={t['gap_mm']:.3f}mm,margin={t['margin_mm']:+.3f}mm)"
            for t in tight
        )
        print(f"  tightest gaps: {tight_str}")
    if artifacts.placed_pcb:
        print(f"  placed_pcb: {artifacts.placed_pcb}")
    if artifacts.report_json:
        print(f"  report:     {artifacts.report_json}")
    if artifacts.overrides_json:
        print(f"  overrides:  {artifacts.overrides_json}")
    if artifacts.poses_json:
        print(f"  poses:      {artifacts.poses_json}")
    if artifacts.render is not None:
        r = artifacts.render
        print(f"  preview:    {r.preview_png} ({r.runtime_s:.1f}s, quarter={r.quarter}, samples={r.samples})")
        print(f"  catalog:    {r.catalog_png}")
        print(f"  blend:      {r.catalog_blend}")
        if r.standins:
            print(f"  stand-ins:  {', '.join(r.standins)}")
    return 0 if rep["ok"] else 2


def _cmd_route(args: argparse.Namespace) -> int:
    from slime.build import route_summary_ok
    from slime.route.config import RouteConfig
    from slime.route.solver import route_board

    if args.print_schema:
        print(json.dumps(RouteConfig.to_json_schema(), indent=2))
        return 0
    if args.board is None or args.out_dir is None:
        print("error: board and -o/--out-dir are required unless --print-schema is set", file=sys.stderr)
        return 2

    try:
        cfg = route_config_from_args(args)
        res = route_board(args.board, args.out_dir, donor_pcb=args.donor, cfg=cfg)
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(res, indent=2))
    return 0 if route_summary_ok(res) else 2


def _cmd_silk(args: argparse.Namespace) -> int:
    from slime.silk import author_silkscreen

    if not args.in_place and args.out_dir is None:
        print("error: -o/--out-dir is required unless --in-place is set", file=sys.stderr)
        return 2
    try:
        rep = author_silkscreen(
            args.board,
            out_dir=args.out_dir,
            in_place=args.in_place,
            min_height_mm=args.min_height,
            stroke_mm=args.stroke,
            allow_back_overflow=args.back_overflow,
            add_pin1_dots=args.pin1_dots,
            run_drc=args.drc,
        )
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        drc = rep.get("drc")
        drc_str = (
            f"viol={drc['violations']} opens={drc['unconnected']} parity={drc['schematic_parity']}"
            if drc is not None
            else "skipped"
        )
        print(
            f"[silk] {rep['pcb_path']} | front={rep['front_labels']} back_overflow={rep['back_overflow']} "
            f"unplaced={len(rep['unplaced_refs'])} dots={rep['pin1_dots']} "
            f"nonzero_angles={rep['nonzero_angle_count']} silk_drc={rep['silk_drc_violations']} ({drc_str})"
        )

    drc = rep.get("drc")
    silk_ok = bool(rep.get("ok", False))
    drc_ok = (
        True
        if drc is None
        else (drc["violations"] == 0 and drc["unconnected"] == 0 and drc["schematic_parity"] == 0)
    )
    return 0 if (silk_ok and drc_ok) else 2


def _cmd_audit(args: argparse.Namespace) -> int:
    from slime.audit import audit_board

    try:
        rep = audit_board(
            args.board,
            drc_json=args.drc_json,
            run_drc=args.run_drc,
        )
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(rep, indent=2))
        return 0 if rep["ok"] else 2

    status = "OK" if rep["ok"] else "NEEDS_ATTENTION"
    print(
        f"[{status}] {rep['board']} ({rep['copper_layers']}L) | "
        f"segs={rep['track_segments']} len={rep['total_track_length_mm']:.1f}mm "
        f"vias={rep['total_vias']} (sig={rep['signal_vias']}, gnd={rep['gnd_vias']}) "
        f"non_oct={rep['non_oct_segments']} (max_err={rep['max_angle_error_deg']:.4f}deg)"
    )
    print(
        f"  return_via max={rep['max_local_return_via_mm']}mm "
        f"outliers>2mm={len(rep['outliers_over_2mm'])} | "
        f"power_rails={len(rep['power_rails'])}"
    )
    for ln, gp in rep["ground_plane_continuity"].items():
        print(
            f"  gnd {ln:6s}: regions={gp['pour_regions']} area={gp['pour_area_mm2']}mm2 "
            f"largest={gp['largest_region_mm2']}mm2 ratio={gp['continuity_ratio']:.4f}"
        )
    if rep["drc"] is not None:
        d = rep["drc"]
        print(
            f"  drc: viol={d['violations']} opens={d['unconnected']} "
            f"parity={d['schematic_parity']} ignored={d['ignored']}"
        )
    for adv in rep["dfm_advisories"]:
        print(f"  dfm [{adv['severity']}] {adv['code']}: {adv['message']}")
    return 0 if rep["ok"] else 2


def _cmd_build(args: argparse.Namespace) -> int:
    from slime.build import build_board

    double_refill = (not bool(args.fast)) if args.double_refill is None else bool(args.double_refill)

    try:
        rcfg = route_config_from_args(args)
        finish = _parse_finish(args.finish)
        art = build_board(
            args.board,
            args.out_dir,
            place=args.place,
            face=args.face,
            overrides=args.overrides,
            route_cfg=rcfg,
            silk=args.silk,
            render=args.render,
            remote_url=args.remote,
            verify_double_refill=double_refill,
            donor_pcb=args.donor,
            silk_min_height_mm=args.silk_min_height,
            silk_stroke_mm=args.silk_stroke,
            silk_allow_back_overflow=args.back_overflow,
            silk_pin1_dots=args.pin1_dots,
            render_quarter=args.quarter,
            render_samples=args.samples,
            render_shadows=args.shadows,
            render_fab=finish,
        )
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(art.report, indent=2))
        return 0 if art.ok else 2

    status = "OK" if art.ok else "NEEDS_ATTENTION"
    board_label = art.final_pcb.name if art.final_pcb is not None else Path(art.report["input_board"]).name
    print(
        f"[{status}] build {board_label} in {art.report['timing_seconds']['total']:.1f}s "
        f"(place={art.placement_action})"
    )
    if art.report.get("error"):
        print(f"  error:     {art.report['error']}")
    if art.final_pcb is not None:
        print(f"  final_pcb: {art.final_pcb}")
    print(f"  report:    {art.report_json}")
    if art.audit is not None:
        d = art.drc
        drc_str = (
            f"viol={d['violations']} opens={d['unconnected']} parity={d['schematic_parity']} "
            f"stable={d.get('byte_stable_refill')}"
            if d is not None
            else "skipped"
        )
        print(
            f"  drc:       {drc_str} | non_oct={art.audit['non_oct_segments']} | "
            f"vias={art.audit['total_vias']} len={art.audit['total_track_length_mm']:.1f}mm"
        )
    if art.silk_report is not None:
        s = art.silk_report
        print(
            f"  silk:      front={s['front_labels']} back_overflow={s['back_overflow']} "
            f"unplaced={len(s['unplaced_refs'])} dots={s['pin1_dots']} "
            f"nonzero_angles={s['nonzero_angle_count']} silk_drc={s['silk_drc_violations']}"
        )
    if art.render is not None:
        print(f"  preview:   {art.render.preview_png}")
    return 0 if art.ok else 2


def _cmd_render(args: argparse.Namespace) -> int:
    from slime.render import render_kicad_catalog

    try:
        finish = _parse_finish(args.finish)
        art = render_kicad_catalog(
            args.board,
            args.out_dir,
            source_dir=args.source_dir,
            quarter=args.quarter,
            samples=args.samples,
            shadows=args.shadows,
            fab_options=finish,
            allow_standins=args.allow_standins,
        )
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(art.to_summary(), indent=2))
        return 0
    print(f"[OK] {art.optix_line} ({art.runtime_s:.1f}s, quarter={art.quarter}, samples={art.samples})")
    print(f"  preview:  {art.preview_png}")
    print(f"  catalog:  {art.catalog_png}")
    print(f"  blend:    {art.catalog_blend}")
    print(f"  manifest: {art.manifest_json}")
    if art.standins:
        print(f"  stand-ins: {', '.join(art.standins)}")
    return 0


def _cmd_plugins(args: argparse.Namespace) -> int:
    from slime.plugins import list_plugins, set_default_plugins

    if args.enable is not None:
        enabled = set_default_plugins(_parse_csv(args.enable))
        if not args.json:
            print(f"default plugins updated: {', '.join(enabled) or '(none)'}")
    rows = list_plugins()
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    for row in rows:
        flag = "on " if row["enabled"] else "off"
        desc = (row["description"] or "").strip().splitlines()[0] if row["description"] else ""
        print(f"  [{flag}] {row['name']:<24} {desc} ({row['path']})")
    return 0


def _cmd_promote(args: argparse.Namespace) -> int:
    from slime.plugins import promote_plugin

    info = promote_plugin(
        args.hook_path,
        name=args.name,
        enable_default=args.default,
        run_selftest=not args.no_selftest,
    )
    print(
        f"promoted {info['name']} -> {info['path']} "
        f"(default={info['enabled']}, selftest={info['selftest']})"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Forward compatibility subcommands verbatim so their flags stay drop-in identical
    if raw_argv and raw_argv[0] == "freerouting":
        from slime.compat.freerouting_cli import main as freerouting_main

        return freerouting_main(raw_argv[1:])
    if raw_argv and raw_argv[0] == "serve":
        from slime.compat.server import main as server_main

        return server_main(raw_argv[1:])
    if raw_argv and raw_argv[0] == "daemon":
        from slime.compat import daemon as daemon_mod

        daemon_main = getattr(daemon_mod, "main", None)
        if callable(daemon_main):
            return int(daemon_main(raw_argv[1:]))
        p_daemon = argparse.ArgumentParser(
            prog="slime daemon",
            description="Run zero-disk NDJSON stdio daemon (Freerouting daemon protocol v1).",
        )
        p_daemon.add_argument(
            "--max-frame-bytes",
            type=int,
            default=None,
            help="Maximum NDJSON frame size in bytes (>= 256).",
        )
        d_args = p_daemon.parse_args(raw_argv[1:])
        kwargs: dict = {}
        if d_args.max_frame_bytes is not None:
            if d_args.max_frame_bytes < 256:
                print("error: --max-frame-bytes must be >= 256", file=sys.stderr)
                return 2
            kwargs["max_frame_bytes"] = d_args.max_frame_bytes
        return daemon_mod.run_stdio_daemon(**kwargs)

    parser = argparse.ArgumentParser(
        prog="slime",
        description="Slime: Physarum vascular PCB floorplanner, C++20/CUDA router, and drop-in KiCad/autorouter pipeline.",
    )
    parser.add_argument("--version", action="version", version=f"slime {VERSION}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser(
        "plan",
        help="Plan a .kicad_pcb board with Slime (writes placed board, report, poses, starter overrides).",
    )
    p_plan.add_argument("board", type=Path, help="Input unrouted .kicad_pcb (never modified in place).")
    p_plan.add_argument("-o", "--out-dir", type=Path, required=True, help="Output directory for placed board + receipts.")
    p_plan.add_argument("--face", choices=("auto", "F", "B"), default="auto", help="Board face policy: auto (3D 2-face when beneficial, default), F, or B.")
    p_plan.add_argument("--overrides", type=Path, default=None, help="Optional BoardOverrides JSON file.")
    p_plan.add_argument("--warm", type=Path, default=None, help="Optional poses.json for incremental warm-start.")
    p_plan.add_argument("--dirty", type=str, default=None, help="Comma-separated refs to re-place incrementally.")
    p_plan.add_argument("--hook", action="append", default=[], help="Built-in plugin name or path to .py hook (repeatable).")
    p_plan.add_argument("--no-default-hooks", action="store_true", help="Disable default enabled plugins.")
    p_plan.add_argument("--seeds", type=str, default=None, help="Comma-separated portfolio seeds (e.g. 42,7,13,29).")
    p_plan.add_argument("--angle-mode", choices=("cardinal", "octilinear", "radial_rim"), default=None)
    p_plan.add_argument(
        "--placer",
        choices=("cpp", "relations_py"),
        default="cpp",
        help="Placement engine: cpp (default C++20 Pin-Relation solver) or relations_py (Python fallback).",
    )
    p_plan.add_argument(
        "--schematic",
        type=Path,
        default=None,
        help="Optional root .kicad_sch path for schematic_* placers (default: sibling of board).",
    )
    p_plan.add_argument("--alns-ms", type=float, default=None, help="CG-ALNS budget in ms per seed.")
    p_plan.add_argument("--remote", type=str, default=None, help="Remote solver host:port or 'local'.")
    p_plan.add_argument("--no-verify", action="store_true", help="Skip final Python Shapely verify_hard_geometry check.")
    p_plan.add_argument("--render", action="store_true", help="Also run optional GPU 3D catalog render.")
    _add_render_args(p_plan, flag_prefix="--render")
    p_plan.add_argument("--json", action="store_true", help="Emit pure JSON report to stdout.")

    p_route = sub.add_parser("route", help="Route a KiCad 10 board using Physarum-guided C negotiation + 0/45/90 straightening.")
    p_route.add_argument("board", type=Path, nargs="?", default=None, help="Input KiCad project dir or .kicad_pcb (copied, never edited).")
    p_route.add_argument("-o", "--out-dir", type=Path, default=None, help="Output directory for routed project + DRC receipts.")
    p_route.add_argument("--print-schema", action="store_true", help="Print RouteConfig JSON Schema to stdout and exit.")
    add_route_cli_args(p_route)

    p_build = sub.add_parser(
        "build",
        help="Hands-off end-to-end PCB build: preflight -> optional place -> route -> 0-deg silk -> double-refill DRC -> audit.",
    )
    p_build.add_argument("board", type=Path, help="Input KiCad project dir or .kicad_pcb (copied, never modified in place).")
    p_build.add_argument("-o", "--out-dir", type=Path, required=True, help="Output directory for final project + build-report.json.")
    p_build.add_argument("--place", choices=("auto", "on", "off"), default="auto", help="Placement policy (default: auto).")
    p_build.add_argument("--face", choices=("F", "B"), default="F", help="Primary placement face (default: F).")
    p_build.add_argument("--overrides", type=Path, default=None, help="Optional BoardOverrides JSON file for placement.")
    p_build.add_argument("--silk", action=argparse.BooleanOptionalAction, default=True, help="Author 0-deg silkscreen + Pin-1 dots (default: on).")
    p_build.add_argument("--silk-min-height", type=float, default=0.85, help="Minimum silkscreen refdes height in mm (default: 0.85).")
    p_build.add_argument("--silk-stroke", type=float, default=0.15, help="Silkscreen stroke thickness in mm (default: 0.15).")
    p_build.add_argument("--back-overflow", action=argparse.BooleanOptionalAction, default=True, help="Allow passive refdes overflow to B.Silkscreen (default: on).")
    p_build.add_argument("--pin1-dots", action=argparse.BooleanOptionalAction, default=True, help="Add 0.15 mm filled Pin-1 orientation dots (default: on).")
    p_build.add_argument("--double-refill", action=argparse.BooleanOptionalAction, default=None, help="Verify canonical byte-stable double-refill DRC (default: on unless --fast).")
    p_build.add_argument("--render", action="store_true", help="Also run optional GPU 3D catalog render.")
    _add_render_args(p_build, flag_prefix="--render")
    add_route_cli_args(p_build)

    p_silk = sub.add_parser("silk", help="Author board-agnostic 0-degree horizontal silkscreen refdes and Pin-1 dots.")
    p_silk.add_argument("board", type=Path, help="Input KiCad project dir or .kicad_pcb.")
    p_silk.add_argument("-o", "--out-dir", type=Path, default=None, help="Output directory for silkscreened copy + report.")
    p_silk.add_argument("--in-place", action="store_true", help="Modify the target .kicad_pcb in place.")
    p_silk.add_argument("--min-height", type=float, default=0.85, help="Minimum silkscreen refdes height in mm (default: 0.85).")
    p_silk.add_argument("--stroke", type=float, default=0.15, help="Silkscreen stroke thickness in mm (default: 0.15).")
    p_silk.add_argument("--back-overflow", action=argparse.BooleanOptionalAction, default=True, help="Allow passive refdes overflow to B.Silkscreen (default: on).")
    p_silk.add_argument("--pin1-dots", action=argparse.BooleanOptionalAction, default=True, help="Add 0.15 mm filled Pin-1 orientation dots (default: on).")
    p_silk.add_argument("--drc", action=argparse.BooleanOptionalAction, default=True, help="Verify with kicad-cli pcb drc (default: on).")
    p_silk.add_argument("--json", action="store_true", help="Emit pure JSON silkscreen report to stdout.")

    p_audit = sub.add_parser("audit", help="Audit a KiCad 10 board for octilinearity, return vias, power rails, ground pours, and DFM.")
    p_audit.add_argument("board", type=Path, help="Input KiCad project dir or .kicad_pcb.")
    p_audit.add_argument("--drc-json", type=Path, default=None, help="Optional existing KiCad DRC JSON file to include.")
    p_audit.add_argument("--run-drc", action="store_true", help="Run read-only kicad-cli pcb drc and include summary.")
    p_audit.add_argument("--json", action="store_true", help="Emit pure JSON audit report to stdout.")

    p_rend = sub.add_parser("render", help="Render a .kicad_pcb via an optional local or networked GPU 3D catalog launcher.")
    p_rend.add_argument("board", type=Path, help="Input .kicad_pcb (never modified in place).")
    p_rend.add_argument("-o", "--out-dir", type=Path, required=True, help="Output directory for preview.png, catalog.png, catalog.blend.")
    p_rend.add_argument("--source-dir", type=Path, default=None, help="Optional sibling dir to pull .kicad_pro/.fab.json/Shapes/ from.")
    _add_render_args(p_rend)
    p_rend.add_argument("--allow-standins", action="store_true", help="Allow placeholder stand-in boxes when real STEP 3D models are missing (default: refuse).")
    p_rend.add_argument("--json", action="store_true", help="Emit pure JSON render summary to stdout.")

    p_plug = sub.add_parser("plugins", help="List built-in Slime plugins or configure default enabled plugins.")
    p_plug.add_argument("--enable", type=str, default=None, help="Comma-separated default plugin names to enable (empty clears).")
    p_plug.add_argument("--json", action="store_true", help="Print plugin list as JSON.")

    p_prom = sub.add_parser("promote", help="Validate, install, and selftest a board hook into slime/plugins/.")
    p_prom.add_argument("hook_path", type=Path, help="Path to scratch .py hook file.")
    p_prom.add_argument("--name", type=str, default=None, help="Plugin identifier (default: file stem).")
    p_prom.add_argument("--default", action="store_true", help="Enable the promoted plugin in defaults.json.")
    p_prom.add_argument("--no-selftest", action="store_true", help="Skip automatic selftest gate.")

    sub.add_parser("freerouting", help="Drop-in Freerouting CLI shim (-de/-do/-inc/-mp/-drc/--router.*).")
    sub.add_parser("serve", help="Run Freerouting REST v1, tscircuit /autorouting/*, and MCP HTTP server.")
    sub.add_parser("daemon", help="Run zero-disk NDJSON stdio daemon (Freerouting daemon protocol v1).")
    sub.add_parser("selftest", help="Run the full unit test suite (architect, detour, onion, engine, kicad_io, plugins, render, route, compat).")
    sub.add_parser("info", help="Print package version, location, and public Python API.")
    args = parser.parse_args(raw_argv)

    if args.cmd == "plan":
        return _cmd_plan(args)
    if args.cmd == "route":
        return _cmd_route(args)
    if args.cmd == "build":
        return _cmd_build(args)
    if args.cmd == "silk":
        return _cmd_silk(args)
    if args.cmd == "audit":
        return _cmd_audit(args)
    if args.cmd == "render":
        return _cmd_render(args)
    if args.cmd == "plugins":
        return _cmd_plugins(args)
    if args.cmd == "promote":
        return _cmd_promote(args)
    if args.cmd == "selftest":
        suite = unittest.defaultTestLoader.discover(str(Path(__file__).resolve().parent), pattern="test_*.py")
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    if args.cmd == "info":
        import slime

        print("version:", VERSION)
        print("package:", Path(slime.__file__).resolve().parent)
        print("exports:", ", ".join(slime.__all__))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
