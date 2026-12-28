"""Use the upstream binary unchanged. A proposal is not a certificate."""

import json
import os
import subprocess
import tempfile
from pathlib import Path

from .board import nm, resolve
from .score import NM, Pose


def spec(s):
    refs = sorted(s.parts)
    out = {
        "fixed": [r for r in refs if s.parts[r].locked],
        "lock_side": refs,
        "lock_orientation": refs,
        "clusters": {f"g{i}": {"parts": list(g)} for i, g in enumerate(s.groups)},
        "clearance": s.clearance / NM,
        "near": [],
        "side_keepouts": [],
        "align": [{"parts": list(g), "axis": ("col", "row")[a]} for a, g in s.rows if len(g) > 1],
    }
    for o in s.reserves:
        x, y, u, v = (z / NM for z in o.region.bounds)
        out["side_keepouts"].append(
            {"side": "both" if o.face == "*" else o.face, "rect": [[x, y], [u, v]]}
        )
    for link in s.links:
        a, b = (x.rsplit("#", 1)[0] for x in (link.a, link.b))
        try:
            resolve(s, a)
            resolve(s, b)
        except ValueError:
            continue  # Spec addresses only ref.number, not duplicate pad instances.
        if a.rsplit(".", 1)[0] == b.rsplit(".", 1)[0]:
            continue
        target = link.target or (link.cap if link.cap is not None else 0)
        out["near"].append([a, b, target / NM, link.weight])
    return out


def decode(s, rows):
    if set(rows) != set(s.parts):
        raise ValueError("incomplete upstream poses")
    out = {}
    for r, row in rows.items():
        x, y = row["xy"]
        angle = row["rot"]
        orig = s.parts[r].pose.angle
        if (angle - orig) % 360 == 0:
            angle = orig
        out[r] = Pose(nm(x), nm(y), angle, row["side"])
    return out


def propose(s, board, exe):
    cfg = spec(s)
    with tempfile.TemporaryDirectory(prefix="guide-") as d:
        specfile = Path(d) / "guide.json"
        specfile.write_text(json.dumps(cfg, allow_nan=False))
        raw = subprocess.run(
            [str(Path(exe).resolve(strict=True)), str(board), str(specfile)],
            env=dict(os.environ, RAYON_NUM_THREADS="2"),
            capture_output=True,
            timeout=120,
            check=True,
        )
    doc = json.loads(raw.stdout)
    return decode(s, doc["after"]["poses"]), doc, cfg
