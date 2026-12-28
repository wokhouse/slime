"""KiCad cross-check in a throwaway directory. Never mutate a source board."""

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from fieldplace.__main__ import digest
from fieldplace.board import read
from fieldplace.score import audit


def verify_copy(source, s, poses):
    if not audit(s, poses).legal:
        raise ValueError("illegal placement")
    import pcbnew as k

    sha = digest(source)
    with tempfile.TemporaryDirectory(prefix="fieldplace-drc-") as name:
        d = Path(name) / "project"
        shutil.copytree(source.parent, d)
        pcb = d / source.name
        board = k.LoadBoard(str(pcb))
        if not pcb.is_relative_to(d) or pcb.is_symlink():
            raise ValueError("unsafe output")
        for f in board.GetFootprints():
            r = f.GetReference()
            pose = poses[r]
            if pose != s.parts[r].pose:
                f.SetPosition(k.VECTOR2I(pose.x, pose.y))
        if not k.SaveBoard(str(pcb), board, True):
            raise RuntimeError("scratch roundtrip failed")
        reread = read(pcb)
        if reread.original() != poses or not reread.board.equals(s.board):
            raise ValueError("roundtrip coordinates or outline changed")
        if not audit(s, reread.original()).legal:
            raise ValueError("roundtrip failed legality")
        for r, f in reread.parts.items():
            expected = s.parts[r]
            if (
                f.pins != expected.pins
                or f.regions.keys() != expected.regions.keys()
                or any(not g.equals(expected.regions[side]) for side, g in f.regions.items())
            ):
                raise ValueError("roundtrip pad or region changed: " + r)
        proof = d / "proposal-drc.json"
        subprocess.run(
            [
                "kicad-cli",
                "pcb",
                "drc",
                "--all-track-errors",
                "--schematic-parity",
                "--severity-all",
                "--format",
                "json",
                "-o",
                str(proof),
                str(pcb),
            ],
            capture_output=True,
            check=True,
        )
        data = json.loads(proof.read_text())
        counts = {
            k: len(data[k])
            for k in ("violations", "unconnected_items", "schematic_parity", "ignored_checks")
        }
        if counts != {
            "violations": 0,
            "unconnected_items": 493,
            "schematic_parity": 0,
            "ignored_checks": 0,
        }:
            raise ValueError((counts, [v["description"] for v in data["violations"][:5]]))
        if digest(source) != sha:
            raise ValueError("input changed")
        return dict(
            counts,
            kicad=data["kicad_version"],
            source_sha256=sha,
            scratch_sha256=digest(pcb),
            roundtrip=len(poses),
        )
