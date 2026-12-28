"""Board-specific compatibility policy, isolated from the general placer.
Coordinates translate from check-48 local mm to KiCad's absolute front frame.
"""

import csv
import hashlib
import json

from fieldplace.board import resolve

# Inherited clearances of the frozen rigid input. Do not infer exceptions from candidate poses.
PAIRS = [
    ["C114", "U106", 0.06999],
    ["C24", "J5", 0.07],
    ["J103", "P101", 0.06],
    ["J5", "J6", 0.025],
    ["J5", "SW10", 0.02],
]
KEEP = "D101 H1 H2 H3 H4 SW1 SW8 SW9 J102 J4 J6".split()
FROZEN = ("Vent", "Link", "Cutoff", "Game supply", "Output", "Audio", "Gates", "Timer")
ROWS = (
    (
        "x",
        [
            "C7 C15 C6",
            "C10 C17 C11 C12",
            "C21 C22 C23",
            "R111 R112",
            "C18 C19 R5",
            "R13 R14",
            "R113 C116",
            "RN111 RN113",
            "C104 R101",
        ],
    ),
    (
        "y",
        [
            "C9 C16 C8",
            "C4 C3 C5 C13 C14",
            "R119 R124",
            "R115 R114 R117 R116",
            "C110 C111 C112",
            "R121 R122 R123",
            "C118 R120",
            "C119 R118",
            "C31 C32",
        ],
    ),
)
PINS = {
    "links": "df0652cde9c4f41344f1d23e98596ad71f4b0cc790b8c7c5e65ff19efc70bd92",
    "pairs": "4e8ae6373e0407418463c3bba866026808a5239cb9e6d25a7803320f63d59abb",
}


def guidance(p, s):
    def load(name):
        return json.loads((p / (name + ".json")).read_text())

    def table(name):
        path = p / (name + ".csv")
        if hashlib.sha256(path.read_bytes()).hexdigest() != PINS[name]:
            raise ValueError(f"pin panel changed: {name}")
        with path.open(newline="") as f:
            return list(csv.DictReader(f))

    cells = {k: v.split() for k, v in load("groups").items()}
    mov = sorted(r for k, g in cells.items() if k not in FROZEN for r in g)
    anchors = sorted(set(s.parts) - set(mov))
    limits = {}
    flex = {}
    for r in mov:
        m = 0.26 if r == "U117" else 0.85 if r in ("L102", "U106", "U2", "U101", "L2", "L101") else 1.85
        limits[r] = [0 if r == "U1" else m, m]
    for g in cells.values():
        for r in g[1:]:
            flex[r] = (
                0.2
                if g[0] == "U1" and r.startswith("C")
                else 0.88
                if r.startswith(("C", "L"))
                else 1.65
            )
    reserve = []

    def obstacle(name, face, poly, gap=0.081):
        # These additional envelopes restrict moving parts, not the hardware they describe.
        reserve.append(
            dict(
                name=name,
                face=face,
                polygon_mm=[[100 + x, 35 + y] for x, y in poly],
                gap_mm=gap,
                **{"except": anchors},
            )
        )

    def rect(name, face, x, y, u, v, gap=0.081):
        obstacle(name, face, [(x, y), (x, v), (u, v), (u, y)], gap)

    geo = load("geometry")
    for _, _, n, on, outline, *_ in geo["zones"]:
        if n.startswith("H") and on:
            obstacle(n, "*", outline, 0.081)
        if n == "U104 / flange":
            obstacle(n, "B", outline)
    for j, (pin, _, face, xy, *_) in enumerate(geo["pads"]):
        if pin.startswith("J4.") and face == "*":
            rect("usb" + str(j), "F", *xy, 0.365)
    for j, (face, name, *xy) in enumerate(load("ink")):
        if name != "line":
            rect("ink" + str(j), face, *xy)
    rect("peg-a", "F", 9.41, 1.18, 11.08, 2.85, 0.16)
    rect("peg-b", "F", 9.41, 7.18, 11.08, 8.85, 0.16)
    rect("logo", "F", 11.23, 0.2, 27.90, 2.18)
    rect("dial", "F", 32.12, 6.6, 33.6, 30.8)
    rect("art", "B", 9.75, 22.79, 21.4, 34.24)
    rect("horn", "B", 31.43, 22.45, 34.3, 24.48)
    rect("cut", "*", 5.95, 36.85, 28.55, 38.65, 0.395)
    rect("pivot", "F", 6.45, 45.25, 10.95, 49.65)
    rect("air", "F", 13.50, 50.61, 17.90, 55.01)
    links = []

    def add(a, b, kind, w, room, expected=None):
        r = a.rsplit(".", 1)[0]
        t = b.rsplit(".", 1)[0]
        key = resolve(s, a).rsplit(".", 1)[1]
        net = s.parts[r].pins[key][0]
        if expected is not None and net != expected:
            raise ValueError("wrong scoped pin " + a)
        leaf = net.split("/")[-1]
        if leaf in ("XIN", "OUT", "LED_SW") or {r, t} in ({"U121", "U117"}, {"U106", "C113"}):
            room = 0
        if leaf in ("USB_P", "USB_N", "LINK_P", "LINK_N"):
            room = min(room, 0.33)
        if kind == "local":
            if r == "U1" and t.startswith(("C", "L")):
                room = 0
            if r in ("U8", "U106"):
                room = min(room, 0.1)
        links.append(dict(a=a, b=b, net=net, kind=kind, weight=w, growth_mm=room))

    for link in table("links"):
        add(
            link["pin_a"],
            link["pin_b"],
            "signal",
            1.0,
            {"cell": 1.15, "anchor": 2.5, "single": 1.35}[link["kind"]],
            link["net"],
        )
    for row in table("pairs"):
        w = float(row["weight"])
        add(row["a"], row["b"], "local", w, 0.05 if w >= 2 else 0.19)
    return dict(
        movable=mov,
        groups=list(cells.values()),
        rows=[[a, g.split()] for a, groups in ROWS for g in groups],
        links=links,
        travel_mm=limits,
        flex_mm=flex,
        extent_ratio=2.028,
        reserves=reserve,
        overhang=KEEP,
        clearance_mm=0.08,
        pair_clearances_mm=PAIRS,
        edge_mm=0.34,
        setbacks_mm={r: 0.21 if r == "Q1" else 0.39 for r in ("Q1", "U8", "C35", "C37", "C39", "C41")},
    )
