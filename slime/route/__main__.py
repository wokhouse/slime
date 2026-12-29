"""CLI entry point for the reusable C-accelerated negotiated PCB router (`python -B -m slime.route`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import unittest

from slime.route.config import add_route_cli_args, route_config_from_args, route_succeeded
from slime.route.kernel import ensure_kernel_built
from slime.route.solver import route_board


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -B -m slime.route",
        description="Reusable C-accelerated negotiated multi-layer PCB router for KiCad 10.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest", help="Build kernel if needed and run unit tests.")
    sub.add_parser("build", help="Compile libslime_route.so atomically using SLIME_CC / ZIG_BIN / zig / cc.")

    p_run = sub.add_parser("run", help="Route a KiCad 10 board copy and run canonical refill DRC.")
    p_run.add_argument("input", type=Path, help="Input KiCad project dir or .kicad_pcb file (copied, never edited).")
    p_run.add_argument("-o", "--out", type=Path, required=True, help="Output directory for routed project and receipts.")
    add_route_cli_args(p_run)

    args = parser.parse_args(argv)
    if args.cmd == "build":
        p = ensure_kernel_built(force=True)
        print("Built:", p)
        return 0
    if args.cmd == "selftest":
        ensure_kernel_built()
        suite = unittest.defaultTestLoader.discover(str(Path(__file__).resolve().parent), pattern="test_*.py")
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1
    if args.cmd == "run":
        try:
            cfg = route_config_from_args(args)
            res = route_board(args.input, args.out, donor_pcb=args.donor, cfg=cfg)
        except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if getattr(args, "json", False):
            print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if route_succeeded(res) else 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
