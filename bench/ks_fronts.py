"""Cross-check every reported KiStack blocked pin, then separate the faces."""

import json
import re
import sys
from pathlib import Path

from fieldplace.fronts import inspect

from .ks_panel import extract


def compare(board, baseline, advisory):
    data = extract(board, baseline)
    rules = data["rules"]
    width = rules["track"] + 2 * rules["clear"]
    out = {}
    for label, parts in data["states"].items():
        report = (advisory / (label + "-placement_audit.txt")).read_text()
        reported = {
            "U1." + pin for pin in re.findall(r"^  pin\s+(\S+) [^\n]* blocked by ", report, flags=re.M)
        }
        out[label] = {}
        for face in (False, True):
            panel = inspect(parts, "U1", width=width, by_face=face)
            blocked = sorted(k for k, v in panel.items() if v["blocked"])
            if not face and reported != set(blocked):
                raise ValueError("unexpected difference from upstream flags")
            key = "same_layer" if face else "all_layers"
            out[label][key] = dict(blocked=blocked, pins=panel)
    for key in ("same_layer", "all_layers"):
        if set(out["input"][key]["pins"]) != set(out["selected"][key]["pins"]):
            raise ValueError("changed pin panel")
        start = set(out["input"][key]["blocked"])
        end = set(out["selected"][key]["blocked"])
        print(key, len(start), len(end), "added", sorted(end - start), "cleared", sorted(start - end))
    return out


if __name__ == "__main__":
    board, baseline, advisory = map(Path, sys.argv[1:])
    result = compare(board, baseline, advisory)
    with (advisory / "fronts.json").open("x") as out:
        json.dump(result, out, indent=2, sort_keys=True)
