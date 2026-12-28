"""Original topology control. Each movable starts on the wrong side of the other."""

import json
from pathlib import Path


def make(directory):
    import pcbnew as k

    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    pcb = folder / "order.kicad_pcb"
    policy = folder / "order.json"
    if pcb.exists() or policy.exists():
        raise FileExistsError("fixture destination in use")
    b = k.BOARD()
    b.SetCopperLayerCount(2)

    def pt(x, y):
        return k.VECTOR2I(round(x * 1e6), round(y * 1e6))

    def rect(parent, layer, x, y, u, v):
        shape = k.PCB_SHAPE(parent, k.SHAPE_T_RECT)
        shape.SetLayer(layer)
        shape.SetWidth(50000)
        shape.SetStart(pt(x, y))
        shape.SetEnd(pt(u, v))
        parent.Add(shape)

    rect(b, k.Edge_Cuts, 30, 30, 60, 40)
    nets = {n: k.NETINFO_ITEM(b, n) for n in ("LEFT", "RIGHT")}
    for n in nets.values():
        b.Add(n)
    for r, x, n in [
        ("J1", 33, "LEFT"),
        ("J2", 57, "RIGHT"),
        ("C1", 40, "RIGHT"),
        ("C2", 50, "LEFT"),
        ("D1", 33, None),
    ]:
        f = k.FOOTPRINT(b)
        f.SetReference(r)
        f.SetValue("Control")
        f.SetPosition(pt(x, 35))
        f.SetLocked(r not in ("C1", "C2"))
        f.SetAttributes(k.FP_SMD)
        f.Reference().SetVisible(False)
        f.Value().SetVisible(False)
        rect(f, k.F_CrtYd, x - 1, 34, x + 1, 36)
        d = k.PAD(f)
        d.SetNumber("1")
        d.SetAttribute(k.PAD_ATTRIB_SMD)
        d.SetShape(k.PAD_SHAPE_RECT)
        d.SetLayerSet(k.PAD.SMDMask())
        d.SetSize(pt(1, 1))
        d.SetPosition(pt(x, 35))
        if n:
            d.SetNet(nets[n])
        f.Add(d)
        b.Add(f)
        if r == "D1":
            f.Flip(f.GetPosition(), k.FLIP_DIRECTION_LEFT_RIGHT)
    if not k.SaveBoard(str(pcb), b, True):
        raise RuntimeError("fixture save failed")
    cfg = {
        "movable": ["C1", "C2"],
        "clearance_mm": 0.2,
        "edge_mm": 0.25,
        "travel_mm": {"C1": [20, 2], "C2": [20, 2]},
        "links": [
            {"a": "J1.1", "b": "C2.1", "net": "LEFT"},
            {"a": "J2.1", "b": "C1.1", "net": "RIGHT"},
        ],
    }
    policy.write_text(json.dumps(cfg, indent=2) + "\n")
    return pcb, policy
