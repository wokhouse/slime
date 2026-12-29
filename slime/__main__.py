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

    overrides = BoardOverrides.load(args.overrides) if args.overrides else BoardOverrides()
    if args.dirty:
        dirty = _parse_csv(args.dirty)
        overrides.dirty_parts = list(dict.fromkeys([*overrides.dirty_parts, *dirty]))

    cfg_kwargs: dict = {}
    if args.seeds:
        try:
            cfg_kwargs["seeds"] = tuple(int(x) for x in _parse_csv(args.seeds))
        except ValueError as exc:
            print(f"error: invalid --seeds {args.seeds!r}: {exc}", file=sys.stderr)
            return 2
    if args.angle_mode:
        cfg_kwargs["angle_mode"] = args.angle_mode
    if args.alns_ms is not None:
        cfg_kwargs["alns_budget_ms"] = args.alns_ms
    cfg = SlimeConfig(**cfg_kwargs)

    try:
        finish = _parse_finish(args.finish)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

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
    )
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
    except ValueError as exc:
        print(f"error: invalid route configuration: {exc}", file=sys.stderr)
        return 2

    res = route_board(args.board, args.out_dir, donor_pcb=args.donor, cfg=cfg)
    if args.json:
        print(json.dumps(res, indent=2))
    drc = res.get("drc")
    if drc is None:
        return 0 if res.get("converged", False) else 2
    return 0 if (drc["violations"] == 0 and drc["unconnected"] == 0 and drc["schematic_parity"] == 0) else 2


def _cmd_render(args: argparse.Namespace) -> int:
    from slime.render import render_kicad_catalog

    try:
        finish = _parse_finish(args.finish)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    art = render_kicad_catalog(
        args.board,
        args.out_dir,
        source_dir=args.source_dir,
        quarter=args.quarter,
        samples=args.samples,
        shadows=args.shadows,
        fab_options=finish,
    )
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
        from slime.compat.daemon import run_stdio_daemon

        return run_stdio_daemon()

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
    p_plan.add_argument("--face", choices=("F", "B"), default="F", help="Board face to place (default: F).")
    p_plan.add_argument("--overrides", type=Path, default=None, help="Optional BoardOverrides JSON file.")
    p_plan.add_argument("--warm", type=Path, default=None, help="Optional poses.json for incremental warm-start.")
    p_plan.add_argument("--dirty", type=str, default=None, help="Comma-separated refs to re-place incrementally.")
    p_plan.add_argument("--hook", action="append", default=[], help="Built-in plugin name or path to .py hook (repeatable).")
    p_plan.add_argument("--no-default-hooks", action="store_true", help="Disable default enabled plugins.")
    p_plan.add_argument("--seeds", type=str, default=None, help="Comma-separated portfolio seeds (e.g. 42,7,13,29).")
    p_plan.add_argument("--angle-mode", choices=("cardinal", "octilinear", "radial_rim"), default=None)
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

    p_rend = sub.add_parser("render", help="Render a .kicad_pcb via an optional local or networked GPU 3D catalog launcher.")
    p_rend.add_argument("board", type=Path, help="Input .kicad_pcb (never modified in place).")
    p_rend.add_argument("-o", "--out-dir", type=Path, required=True, help="Output directory for preview.png, catalog.png, catalog.blend.")
    p_rend.add_argument("--source-dir", type=Path, default=None, help="Optional sibling dir to pull .kicad_pro/.fab.json/Shapes/ from.")
    _add_render_args(p_rend)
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
