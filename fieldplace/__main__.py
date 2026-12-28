"""Read one bare KiCad board. Write only a machine-readable proposal to stdout."""

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from .backplane import propose
from .board import apply, read
from .score import select
from .search import run


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def result(scene, poses):
    winner, scores = select(scene, poses)
    return {
        "winner": winner,
        "poses": {r: asdict(p) for r, p in poses[winner].items()} if winner else None,
        "reports": {k: dict(asdict(s), legal=s.legal) for k, s in scores.items()},
    }


def strict_json(text):
    def unique(items):
        d = dict(items)
        if len(d) != len(items):
            raise ValueError("duplicate JSON key")
        return d

    def invalid(x):
        raise ValueError("invalid JSON constant " + x)

    return json.loads(text, object_pairs_hook=unique, parse_constant=invalid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("board", type=Path)
    parser.add_argument("policy", type=Path)
    parser.add_argument(
        "--local-only", action="store_true", help="omit Backplane proposal and guided branches"
    )
    parser.add_argument(
        "--bp", type=Path, default=Path(__file__).resolve().parents[1] / "bin/bp-placement"
    )
    args = parser.parse_args()
    board = args.board.resolve(strict=True)
    sha = digest(board)
    policy_sha = digest(args.policy)
    s = apply(read(board), strict_json(args.policy.read_text()))
    bp = None
    status = "disabled"
    if not args.local_only:
        try:
            bp, doc, cfg = propose(s, board, args.bp)
            status = {
                "binary_sha256": digest(args.bp),
                "near": len(cfg["near"]),
                "strict_geometry_pass": doc["after"]["strict_geometry_pass"],
                "movable_conflicts": doc["after"]["movable_conflicts"],
            }
        except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            status = {
                "failed": str(e),
                "stderr": (getattr(e, "stderr", None) or b"").decode(errors="replace")[:600],
            }
    out = result(s, run(s, bp))
    if digest(board) != sha or digest(args.policy) != policy_sha:
        raise ValueError("input changed during solve")
    out.update(
        board_sha256=sha,
        policy_sha256=policy_sha,
        backplane=status,
        units="nm; front-frame absolute XY; angles in KiCad degrees; review only",
    )
    print(json.dumps(out, allow_nan=False, sort_keys=True, indent=2))
    return 0 if out["winner"] else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, TypeError, RuntimeError, OSError) as e:
        print(f"fieldplace: {e}", file=sys.stderr)
        sys.exit(1)
