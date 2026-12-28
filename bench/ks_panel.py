"""Private, no-IPC KiStack study: extract actual KiCad shapes, never a board writer."""

import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import shapely as sh
from shapely.affinity import scale, translate

from fieldplace.__main__ import digest
from fieldplace.board import apply, polygon, read
from fieldplace.score import Pose, audit


def extract(board, results):
    import pcbnew as k

    source = digest(board)
    proposal = json.loads((results / "proposal.json").read_text())
    policy = results / "policy.json"
    if source != proposal["board_sha256"] or digest(policy) != proposal["policy_sha256"]:
        raise ValueError("wrong inputs")
    scene = apply(read(board), json.loads(policy.read_text()))
    selected = {r: Pose(**p) for r, p in proposal["poses"].items()}
    if not audit(scene, selected).legal:
        raise ValueError("not a selected legal placement")
    b = k.LoadBoard(str(board))
    if any(q.GetLayer() in (k.F_Cu, k.B_Cu) for q in b.GetDrawings()):
        raise ValueError("fixed board copper")
    pro = json.loads(board.with_suffix(".kicad_pro").read_text())
    dru = board.with_suffix(".kicad_dru").read_text()
    if "(constraint clearance (min 0.16mm))" not in dru:
        raise ValueError("unexpected .dru")
    settings = pro["board"]["design_settings"]["rules"]
    (nc,) = pro["net_settings"]["classes"]
    rules = dict(
        track=max(settings["min_track_width"], nc["track_width"]),
        clear=max(0.16, settings["min_clearance"], nc["clearance"]),
        via=max(settings["min_via_diameter"], nc["via_diameter"]),
        edge=settings["min_copper_edge_clearance"],
    )

    def mm(g, x=0, y=0):
        return sh.to_wkb(scale(translate(g, x, y), 1e-6, 1e-6, origin=(0, 0)), hex=True)

    states = {}
    for label, state in [("input", scene.original()), ("selected", selected)]:
        fps = {}
        for f in b.GetFootprints():
            r = f.GetReference()
            q = state[r]
            orig = f.GetPosition()
            dx, dy = q.x - orig.x, q.y - orig.y
            court = polygon(f.GetCourtyard(k.B_CrtYd if f.IsFlipped() else k.F_CrtYd))
            pads = []
            for p in f.Pads():
                layers = [
                    (name, layer)
                    for name, layer in (("F.Cu", k.F_Cu), ("B.Cu", k.B_Cu))
                    if p.FlashLayer(layer)
                ]
                if not layers:
                    continue
                v = k.SHAPE_POLY_SET()
                p.TransformShapeToPolygon(v, layers[0][1], 0, 250, k.ERROR_OUTSIDE)
                v.Unfracture()
                c = p.GetPosition()
                pads.append(
                    dict(
                        ref=r,
                        num=p.GetNumber(),
                        net=p.GetNetname() or None,
                        poly=mm(polygon(v), dx, dy),
                        center=[(c.x + dx) / 1e6, (c.y + dy) / 1e6],
                        layers=[n for n, _ in layers],
                        through=bool(p.GetDrillSize().x),
                    )
                )
            fps[r] = dict(
                ref=r,
                value=f.GetValue(),
                x=q.x / 1e6,
                y=q.y / 1e6,
                rot=q.angle,
                layer=q.face + ".Cu",
                courtyard=mm(court, dx, dy),
                pads=pads,
            )
        states[label] = fps
    if source != digest(board):
        raise ValueError("board changed")
    return dict(board_sha256=source, outline=mm(scene.board), rules=rules, states=states)


def main():
    board = Path(sys.argv[1])
    results = Path(sys.argv[2])
    out = Path(sys.argv[3])
    ks_python = Path(sys.argv[4]).absolute()
    package = Path("vendor/kistack-study.tar.gz")
    if digest(package) != "da7d9bc48206e2ac62d805113866459646329e97aa0f69e0b610409d96de7a92":
        raise ValueError("wrong KiStack code")
    data = extract(board, results)
    out.mkdir(mode=0o700)
    with tempfile.TemporaryDirectory(prefix="ks-offline-") as tmp:
        dst = Path(tmp)
        with tarfile.open(package) as archive:
            archive.extractall(dst, filter="data")
        payload = dst / "snapshot.json"
        payload.write_text(json.dumps(data))
        subprocess.run(
            [
                str(ks_python),
                "-IB",
                str(Path(__file__).with_name("ks_worker.py")),
                str(payload),
                str(out.resolve()),
            ],
            check=True,
        )
    if digest(board) != data["board_sha256"]:
        raise ValueError("source changed")


if __name__ == "__main__":
    main()
