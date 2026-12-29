"""CLI entry point for the reusable C-accelerated negotiated PCB router (`python -B -m slime.route`)."""
import argparse
import json
from pathlib import Path
import unittest

from slime.route.solver import RouteConfig, ensure_kernel_built, route_board


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -B -m slime.route",
        description="Reusable C-accelerated negotiated 2L/6L PCB router for KiCad 10.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest", help="Build kernel if needed and run unit tests.")
    sub.add_parser("build", help="Compile slime/route/libslime_route.so via zig cc -O3.")

    p_run = sub.add_parser("run", help="Route a KiCad 10 board copy and run canonical refill DRC.")
    p_run.add_argument("input", type=Path, help="Input KiCad project dir or .kicad_pcb file (copied, never edited).")
    p_run.add_argument("--out", type=Path, required=True, help="Output directory for routed project and receipts.")
    p_run.add_argument("--donor", type=Path, default=None, help="Optional donor .kicad_pcb to restore stripped copper pours.")
    p_run.add_argument("--step-um", type=int, default=80, help="Routing grid pitch in microns (default 80).")
    p_run.add_argument("--max-iters", type=int, default=75, help="Max negotiated rip-up iterations.")
    p_run.add_argument("--via-cost", type=float, default=28.0, help="Via transition cost in grid cells.")
    p_run.add_argument("--seed", type=int, default=31, help="Deterministic RNG seed.")
    p_run.add_argument("--fast", action="store_true", help="Fast inner-loop mode (single refill DRC, skip second replay).")
    p_run.add_argument("--config", type=Path, default=None, help="Optional JSON file with target_widths_mm and direct_returns.")

    args = parser.parse_args(argv)
    if args.cmd == "build":
        p = ensure_kernel_built()
        print("Built:", p)
        return 0
    if args.cmd == "selftest":
        ensure_kernel_built()
        suite = unittest.defaultTestLoader.discover(str(Path(__file__).resolve().parent), pattern="test_*.py")
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    if args.cmd == "run":
        extra = json.loads(args.config.read_bytes()) if args.config else {}
        cfg = RouteConfig(
            step_um=args.step_um,
            max_iters=args.max_iters,
            via_cost=args.via_cost,
            seed=args.seed,
            fast_mode=args.fast,
            target_widths_mm=extra.get("target_widths_mm", {}),
            min_widths_mm=extra.get("min_widths_mm", {}),
            layer_locked_nets=extra.get("layer_locked_nets", {}),
            preseed_donor_nets=extra.get("preseed_donor_nets", {}),
            direct_returns=[tuple(r) for r in extra.get("direct_returns", [])],
            layer_costs=extra.get("layer_costs"),
            via_od_override_um=extra.get("via_od_override_um"),
            via_drill_override_um=extra.get("via_drill_override_um"),
        )
        res = route_board(args.input, args.out, donor_pcb=args.donor, cfg=cfg)
        drc = res["drc"]
        return 0 if (drc["violations"] == 0 and drc["unconnected"] == 0 and drc["schematic_parity"] == 0) else 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
