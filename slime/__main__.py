"""CLI entry point for the slime & Slime PCB placement engine (`python -B -m slime`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import unittest


def _parse_csv(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [tok.strip() for tok in raw.split(",") if tok.strip()]


def _parse_finish(raw: str | None) -> dict[str, str] | None:
    if not raw:
        return None
    parts = [tok.strip() for tok in raw.split(":", 1)]
    if len(parts) == 2 and parts[0] and parts[1]:
        return {"color": parts[0], "finish": parts[1]}
    return {"color": parts[0]}


def _cmd_plan(args: argparse.Namespace) -> int:
    from slime.overrides import BoardOverrides
    from slime.pipeline import plan_board
    from slime.engine import SlimeConfig

    overrides = BoardOverrides.load(args.overrides) if args.overrides else BoardOverrides()
    if args.dirty:
        dirty = _parse_csv(args.dirty)
        overrides.dirty_parts = list(dict.fromkeys([*overrides.dirty_parts, *dirty]))

    cfg_kwargs: dict = {}
    if args.seeds:
        cfg_kwargs["seeds"] = tuple(int(x) for x in _parse_csv(args.seeds))
    if args.angle_mode:
        cfg_kwargs["angle_mode"] = args.angle_mode
    if args.alns_ms is not None:
        cfg_kwargs["alns_budget_ms"] = args.alns_ms
    cfg = SlimeConfig(**cfg_kwargs)

    warm = args.warm
    if warm is None and overrides.dirty_parts and args.out_dir:
        candidate = Path(args.out_dir) / "poses.json"
        if candidate.is_file():
            warm = candidate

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
        render_fab=_parse_finish(args.finish),
    )
    rep = artifacts.report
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
    if args.json:
        print(json.dumps(rep, indent=2))
    return 0 if rep["ok"] else 2


def _cmd_route(args: argparse.Namespace) -> int:
    from slime.route.solver import RouteConfig, route_board

    extra = json.loads(args.config.read_bytes()) if args.config else {}
    cfg = RouteConfig(
        step_um=args.step_um,
        max_iters=args.max_iters,
        via_cost=args.via_cost,
        seed=args.seed,
        fast_mode=args.fast,
        use_physarum=args.physarum,
        physarum_pitch_mm=args.physarum_pitch,
        physarum_iters=args.physarum_iters,
        physarum_remote=args.remote,
        turn_cost=args.turn_cost,
        enforce_octilinear=args.octilinear,
        straighten_octilinear=args.straighten,
        target_widths_mm=extra.get("target_widths_mm", {}),
        min_widths_mm=extra.get("min_widths_mm", {}),
        layer_locked_nets=extra.get("layer_locked_nets", {}),
        preseed_donor_nets=extra.get("preseed_donor_nets", {}),
        direct_returns=[tuple(r) for r in extra.get("direct_returns", [])],
        layer_costs=extra.get("layer_costs"),
        via_od_override_um=extra.get("via_od_override_um"),
        via_drill_override_um=extra.get("via_drill_override_um"),
    )
    res = route_board(args.board, args.out_dir, donor_pcb=args.donor, cfg=cfg)
    if args.json:
        print(json.dumps(res, indent=2))
    drc = res["drc"]
    return 0 if (drc["violations"] == 0 and drc["unconnected"] == 0 and drc["schematic_parity"] == 0) else 2


def _cmd_render(args: argparse.Namespace) -> int:
    from slime.render import render_kicad_catalog

    art = render_kicad_catalog(
        args.board,
        args.out_dir,
        source_dir=args.source_dir,
        quarter=args.quarter,
        samples=args.samples,
        shadows=args.shadows,
        fab_options=_parse_finish(args.finish),
    )
    print(f"[OK] {art.optix_line} ({art.runtime_s:.1f}s, quarter={art.quarter}, samples={art.samples})")
    print(f"  preview:  {art.preview_png}")
    print(f"  catalog:  {art.catalog_png}")
    print(f"  blend:    {art.catalog_blend}")
    print(f"  manifest: {art.manifest_json}")
    if art.standins:
        print(f"  stand-ins: {', '.join(art.standins)}")
    if args.json:
        print(json.dumps(art.to_summary(), indent=2))
    return 0


def _cmd_plugins(args: argparse.Namespace) -> int:
    from slime.plugins import list_plugins, set_default_plugins

    if args.enable is not None:
        enabled = set_default_plugins(_parse_csv(args.enable))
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
    parser = argparse.ArgumentParser(
        prog="python -B -m slime",
        description="Slime: Physarum vascular PCB floorplanner, C++20/CUDA router, and pluggable KiCad 10 pipeline.",
    )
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
    p_plan.add_argument("--render", action="store_true", help="Also run optional GPU 3D catalog render (requires configured catalog launcher).")
    p_plan.add_argument("--quarter", action=argparse.BooleanOptionalAction, default=True, help="Include scanned US quarter in --render (default: on).")
    p_plan.add_argument("--samples", type=int, default=112, help="Cycles samples for --render (1-256, default: 112).")
    p_plan.add_argument("--shadows", action=argparse.BooleanOptionalAction, default=False, help="Enable cast/contact shadows in --render (default: off).")
    p_plan.add_argument("--finish", type=str, default=None, help="Optional mask:finish override for --render (e.g. red:enig, black:hasl).")
    p_plan.add_argument("--json", action="store_true", help="Also emit full JSON report to stdout.")

    p_route = sub.add_parser("route", help="Route a KiCad 10 board using Physarum-guided C negotiation + 0/45/90 straightening.")
    p_route.add_argument("board", type=Path, help="Input KiCad project dir or .kicad_pcb (copied, never edited).")
    p_route.add_argument("-o", "--out-dir", type=Path, required=True, help="Output directory for routed project + DRC receipts.")
    p_route.add_argument("--donor", type=Path, default=None, help="Optional donor .kicad_pcb to restore copper pours.")
    p_route.add_argument("--step-um", type=int, default=80, help="Routing grid pitch in microns (default: 80).")
    p_route.add_argument("--max-iters", type=int, default=75, help="Max negotiated rip-up iterations.")
    p_route.add_argument("--via-cost", type=float, default=24.0, help="Via transition cost in grid cells.")
    p_route.add_argument("--turn-cost", type=float, default=0.55, help="Corner penalty in grid cells.")
    p_route.add_argument("--seed", type=int, default=31, help="Deterministic RNG seed.")
    p_route.add_argument("--physarum", action=argparse.BooleanOptionalAction, default=True, help="Enable 2-layer Physarum corridor guide (default: on).")
    p_route.add_argument("--physarum-pitch", type=float, default=0.85, help="Physarum grid pitch in mm (default: 0.85).")
    p_route.add_argument("--physarum-iters", type=int, default=14, help="Physarum adaptation iterations (default: 14).")
    p_route.add_argument("--remote", type=str, default=None, help="Optional remote slime_server host:port (or 'local').")
    p_route.add_argument("--octilinear", action=argparse.BooleanOptionalAction, default=True, help="Enforce pure 0/45/90 pad escape miters (default: on).")
    p_route.add_argument("--straighten", action=argparse.BooleanOptionalAction, default=True, help="Collapse staircases & push mid-line jogs (default: on).")
    p_route.add_argument("--fast", action="store_true", help="Single zone refill DRC (skip double-refill replay).")
    p_route.add_argument("--config", type=Path, default=None, help="Optional JSON file with target_widths_mm / overrides.")
    p_route.add_argument("--json", action="store_true", help="Emit route summary JSON to stdout.")

    p_rend = sub.add_parser("render", help="Render a .kicad_pcb via an optional local or networked GPU 3D catalog launcher.")
    p_rend.add_argument("board", type=Path, help="Input .kicad_pcb (never modified in place).")
    p_rend.add_argument("-o", "--out-dir", type=Path, required=True, help="Output directory for preview.png, catalog.png, catalog.blend.")
    p_rend.add_argument("--source-dir", type=Path, default=None, help="Optional sibling dir to pull .kicad_pro/.fab.json/Shapes/ from.")
    p_rend.add_argument("--quarter", action=argparse.BooleanOptionalAction, default=True, help="Include scanned US quarter (default: on).")
    p_rend.add_argument("--samples", type=int, default=112, help="Cycles samples (1-256, default: 112).")
    p_rend.add_argument("--shadows", action=argparse.BooleanOptionalAction, default=False, help="Enable cast/contact shadows (default: off).")
    p_rend.add_argument("--finish", type=str, default=None, help="Optional mask:finish override (e.g. red:enig).")
    p_rend.add_argument("--json", action="store_true", help="Also emit render summary JSON to stdout.")

    p_plug = sub.add_parser("plugins", help="List built-in Slime plugins or configure default enabled plugins.")
    p_plug.add_argument("--enable", type=str, default=None, help="Comma-separated default plugin names to enable (empty clears).")
    p_plug.add_argument("--json", action="store_true", help="Print plugin list as JSON.")

    p_prom = sub.add_parser("promote", help="Validate, install, and selftest a board hook into slime/plugins/.")
    p_prom.add_argument("hook_path", type=Path, help="Path to scratch .py hook file.")
    p_prom.add_argument("--name", type=str, default=None, help="Plugin identifier (default: file stem).")
    p_prom.add_argument("--default", action="store_true", help="Enable the promoted plugin in defaults.json.")
    p_prom.add_argument("--no-selftest", action="store_true", help="Skip automatic selftest gate.")

    sub.add_parser("selftest", help="Run the full unit test suite (detour, slime, onion, slime, kicad_io, plugins).")
    sub.add_parser("info", help="Print module locations and public Python API.")
    args = parser.parse_args(argv)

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

        print("package:", Path(slime.__file__).resolve().parent)
        print("exports:", ", ".join(slime.__all__))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
