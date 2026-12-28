"""Execute the stock search and analysis functions with an offline geometry source.
The loader and netclass resolver are intentionally replaced, not emulated.
"""

import io
import json
import sys
import time
from contextlib import redirect_stdout
from importlib.metadata import version
from pathlib import Path

import shapely as sh


def main():
    src = Path(sys.argv[1])
    dest = Path(sys.argv[2])
    data = json.loads(src.read_text())
    scripts = src.parent / "skills/layout-placement/scripts"
    sys.path.insert(0, str(scripts))
    import group_search
    import ipc_board as geo
    import local_search
    import placement_audit
    import rules

    versions = {s: version(s) for s in ("kicad-python", "shapely", "numpy", "protobuf")}
    if versions != {
        "kicad-python": "0.8.0",
        "shapely": "2.2.0",
        "numpy": "2.5.4",
        "protobuf": "5.29.6",
    }:
        raise ValueError(versions)
    ruleset = rules.Rules(data["rules"], {k: "explicit offline policy" for k in data["rules"]}, [])
    runs = {}
    for label, parts in data["states"].items():
        fps = []
        for f in parts.values():
            pads = []
            for p in f["pads"]:
                p["poly"] = sh.from_wkb(p["poly"])
                pads.append(geo.Pad(**p))
            f["courtyard"] = sh.from_wkb(f["courtyard"])
            f["pads"] = pads
            fps.append(geo.Footprint(**f))
        geometry = {"footprints": fps, "outline": sh.from_wkb(data["outline"]), "fixed_copper": []}
        geo.load = lambda path, source=geometry: source
        rules.resolve = lambda *args, **kwargs: ruleset
        common = ["--ic", "U1"]
        ties = ["C8:SYS_3V3=U1.20", "C16:CORE_1V1=U1.23", "C9:SYS_3V3=U1.30"]

        def run(mod, args):
            job = label + "-" + mod.__name__
            buf = io.StringIO()
            sys.argv = [mod.__name__ + ".py", "offline-check48", *common, *args]
            start = time.perf_counter()
            with redirect_stdout(buf):
                mod.main()
            runs[job] = dict(seconds=time.perf_counter() - start, args=sys.argv[2:])
            (dest / (job + ".txt")).write_text(buf.getvalue())
            print(job, round(runs[job]["seconds"], 4), flush=True)

        run(placement_audit, ["--tie", *ties])
        if label == "input":
            run(local_search, ["--part", "C8", "--pin", "20", "--step", "0.15", "--top", "3"])
            run(
                group_search,
                [
                    "--assign",
                    "C8:20",
                    "C16:23",
                    "C9:30",
                    "--step",
                    "0.15",
                    "--max-orders",
                    "6",
                    "--top",
                    "3",
                ],
            )
            # Counterfactual only: avoid treating the rear SMD-only parts as front obstacles.
            # Keep all through parts even when mounted on the rear. Never install these trial poses.
            geometry["footprints"] = [
                fp for fp in fps if fp.layer == "F.Cu" or any(p.through for p in fp.pads)
            ]
            front_count = len(geometry["footprints"])
            label = "front-control"
            for module in (local_search, group_search):
                run(module, runs["input-" + module.__name__]["args"][2:])
    meta = dict(
        front_control_count=front_count,
        adapter="native SWIG polys and explicit rules; no live IPC or netclass resolution",
        versions=versions,
        sha256=data["board_sha256"],
        rules=data["rules"],
        runs=runs,
    )
    (dest / "adapter.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
