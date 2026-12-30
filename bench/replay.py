"""Reconstitute the placement-only stages from a hash-pinned local archive."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ARCHIVE = Path(
    os.environ.get("SLIME_REPLAY_ARCHIVE", str(Path.home() / "projects/replay-archive"))
)
PIN = "b26f35b92117b9e8edb09c2549cefb7bb74071af5a96b357f560ed17335b5da0"


def prepare(archive=ARCHIVE):
    archive = archive.resolve(strict=True)
    if hashlib.sha256((archive / "SHA256SUMS").read_bytes()).hexdigest() != PIN:
        raise ValueError("unexpected archive")
    subprocess.run(["sha256sum", "--quiet", "--strict", "-c", "SHA256SUMS"], cwd=archive, check=True)
    p = Path(tempfile.mkdtemp(prefix="check48-"))
    for source in ("inputs", "tools"):
        shutil.copytree(archive / "private" / source, p, dirs_exist_ok=True)
    times = {}

    def execute(stage, *cmd):
        start = time.perf_counter()
        with (p / (stage + ".log")).open("wb") as f:
            result = subprocess.run(
                cmd,
                cwd=p,
                env=dict(os.environ, OPENBLAS_NUM_THREADS="1"),
                stdout=f,
                stderr=subprocess.PIPE,
            )
        if result.returncode:
            raise RuntimeError(f"failed {stage} in scratch {p}: " + result.stderr.decode()[-700:])
        times[stage] = time.perf_counter() - start

    execute(
        "net",
        "kicad-cli",
        "sch",
        "export",
        "netlist",
        "--format",
        "kicadxml",
        "-o",
        "master.xml",
        "input/Pocket.kicad_sch",
    )
    execute("seed", "bash", "seed.sh")
    execute("graph", "python3", "-IBS", "graph.py")
    for stage, names in [
        ("local", ["cells"]),
        ("rigid", ["rigid"]),
        ("flex", ["outer", "hybrid", "spine", "fit48"]),
    ]:
        execute(stage, sys.executable, "-IB", "solve.py", stage)
        execute(stage + "-cad", "bash", "place.sh", *names)
    execute("comparison", sys.executable, "-IB", "comparison.py")
    for f in ("comparison.log", "layout.csv", "links.csv", "pairs.csv"):
        if (archive / f).read_bytes() != (p / f).read_bytes():
            raise ValueError(f"legacy replay mismatch {f}")
    (p / "replay-times.json").write_text(json.dumps(times))
    return p


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    print(prepare(args.archive))
