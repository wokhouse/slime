"""Repeated, deterministic comparisons; intentionally no CAD output."""

import argparse
import collections
import json
import os
import statistics
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

from fieldplace.__main__ import digest, result
from fieldplace.backplane import propose
from fieldplace.board import apply, read
from fieldplace.score import NM, audit, distance, select
from fieldplace.search import run

from .check48 import guidance
from .crossover import make
from .verify import verify_copy

ROOT = Path(__file__).resolve().parents[1]
BP = ROOT / "bin/bp-placement"


def put(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def measured(f):
    start = time.perf_counter()
    x = f()
    return x, time.perf_counter() - start


def summary(report):
    return dict(
        asdict(report),
        legal=report.legal,
        error_counts=collections.Counter(e.split(":")[0] for e in report.errors),
    )


def rows(s, candidates):
    return {k: summary(audit(s, q)) for k, q in candidates.items()}


def series(board, cfg, out, n, replay=None):
    out.mkdir()
    put(out / "policy.json", cfg)
    sha = digest(board)
    raw, extract = measured(lambda: read(board))
    s = apply(raw, cfg)
    times = collections.defaultdict(list)
    expected = None
    expected_bp = None
    expected_old = None
    for _ in range(n):
        legacy = {}
        if replay:

            def legacy_pass():
                # run the original unedited solver. It writes only proposals in the scratch clone.
                subprocess.run(
                    [sys.executable, "-IB", "solve.py", "flex"],
                    cwd=replay,
                    check=True,
                    capture_output=True,
                    env=dict(os.environ, OPENBLAS_NUM_THREADS="1"),
                )
                candidates = {}
                for name in ("spine", "outer", "hybrid"):
                    data = json.loads((replay / (name + ".json")).read_text())
                    if set(data) != set(raw.parts):
                        raise ValueError("legacy inventory changed")
                    p = {
                        r: type(raw.parts[r].pose)(
                            round((100 + x) * NM), round((35 + y) * NM), angle, raw.parts[r].pose.face
                        )
                        for r, (x, y, angle) in data.items()
                    }
                    candidates["48-" + name] = p
                return candidates, rows(s, candidates)

            (legacy, _old), elapsed = measured(legacy_pass)
            times["legacy+audit"].append(elapsed)
            if expected_old is not None and expected_old != legacy:
                raise ValueError("legacy nondeterminism")
            expected_old = legacy

        def rust():
            q, doc, request = propose(s, board, BP)
            return q, doc, request, audit(s, q)

        (bp, doc, request, _bp_score), elapsed = measured(rust)
        times["backplane+audit"].append(elapsed)
        times["backplane-reported"].append(doc["seconds"]["solver"])
        if expected_bp is not None and bp != expected_bp:
            raise ValueError("Backplane nondeterminism")
        expected_bp = bp
        (local, lr), elapsed = measured(lambda: solve(s, None))
        times["local+audit"].append(elapsed)

        def combined(bp=bp):
            guide, _, _ = propose(s, board, BP)
            if guide != bp:
                raise ValueError("changed global proposal")
            return solve(s, guide)

        (joint, jr), elapsed = measured(combined)
        times["joint+audit"].append(elapsed)
        if any(joint[k] != v for k, v in local.items()):
            raise ValueError("ablation mismatch")
        if expected is not None and expected != joint:
            raise ValueError("nondeterminism")
        expected = joint
    winner = jr["winner"]
    if not winner:
        raise ValueError("no winner")
    pick = joint[winner]
    if not audit(s, pick).legal:
        raise ValueError("no winner")
    if replay:
        for label, poses in legacy.items():
            if poses != read(replay / label[3:] / "Pocket.kicad_pcb").original():
                raise ValueError(f"legacy readback mismatch {label}")
        verification = verify_copy(board, s, pick)
    else:
        verification = None
    if digest(board) != sha:
        raise ValueError("source changed")
    put(out / "backplane-spec.json", request)
    put(out / "backplane-raw.json", doc)
    jr.update(
        board_sha256=sha,
        policy_sha256=digest(out / "policy.json"),
        units="nm in absolute front frame; no board writes",
    )
    put(out / "proposal.json", jr)
    put(
        out / "poses.json",
        {name: {r: asdict(q) for r, q in poses.items()} for name, poses in {**legacy, **joint}.items()},
    )
    put(
        out / "paths.json",
        [
            dict(
                asdict(path_rule),
                before_nm=distance(s, path_rule, s.original()),
                after_nm=distance(s, path_rule, pick),
            )
            for path_rule in s.links
        ],
    )
    grouped = {k: v for k, v in joint.items() if k in ("guided", "topology") or k.startswith("polish")}
    meta = dict(
        board_sha256=sha,
        bp_sha256=digest(BP),
        trials=n,
        extract_once_s=extract,
        elapsed_s=times,
        median_s={k: statistics.median(v) for k, v in times.items()},
        verified=verification,
        local_winner=lr["winner"],
        winner=winner,
        guided_winner=select(s, grouped)[0],
        counts=dict(
            parts=len(s.parts),
            fixed=sum(f.locked for f in s.parts.values()),
            groups=len(s.groups),
            links=collections.Counter(path_rule.kind for path_rule in s.links),
            near=len(request["near"]),
            faces=collections.Counter(q.pose.face for q in s.parts.values()),
        ),
        raw_strict=doc["after"]["strict_geometry_pass"],
        raw_movable_conflicts=doc["after"]["movable_conflicts"],
        reports=rows(s, {**legacy, **joint}),
    )
    if replay:
        meta["preparation_once_s"] = json.loads((replay / "replay-times.json").read_text())
    put(out / "results.json", meta)
    print(out.name, winner, "medians", meta["median_s"], flush=True)
    for name, row in meta["reports"].items():
        if name in (
            winner,
            lr["winner"],
            "input",
            "backplane",
            meta["guided_winner"],
        ) or name.startswith("48-"):
            print(
                name,
                *(round(row[k] / NM, 6) for k in ("signal_nm", "local_nm", "loss")),
                len(row["errors"]),
                flush=True,
            )
    print("KiCad", verification, flush=True)


def solve(s, guide):
    out = run(s, guide)
    return out, result(s, out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    p = args.replay.resolve(strict=True)
    out = args.output
    if args.trials < 2:
        raise ValueError("replay at least twice")
    scratch = Path(os.environ["TMPDIR"]).resolve(strict=True)
    if not p.is_relative_to(scratch) or not p.name.startswith("check48-"):
        raise ValueError("use bench.replay output only")
    if digest(p / "solve.py") != "6e2d19a4fca2b4ba7137ad9263730724e5e046e2066cc2785f3a731de9601783":
        raise ValueError("unverified solver")
    board = p / "rigid/Pocket.kicad_pcb"
    if digest(board) != "c0b7e2eaf90eb097e71323b6f9dfe94e8dbff8bec0df7a51af2e93c9078ad034":
        raise ValueError("unexpected input board")
    out.mkdir(mode=0o700, parents=True)
    series(board, guidance(p, read(board)), out / "check48", args.trials, p)
    board, policy = make(out / "control")
    series(board, json.loads(policy.read_text()), out / "crossover", args.trials)


if __name__ == "__main__":
    main()
