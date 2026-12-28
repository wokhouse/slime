"""Advisory small-part fan-out panel. Not a routing or placement certificate."""

import math

import shapely as sh


def blockers(corridor, layer, net, pads):
    return {
        name
        for name, other, layers, shape in pads
        if (not layer or layer in layers) and other != net and corridor.intersects(shape)
    }


def inspect(parts, ic, *, width, length=2.0, ground="GND", by_face=True):
    """Compare like with like: keep the pin set fixed when filtering by copper layer.

    Inspect only channels from IC signals without a small-part peer. Use only
    obstacles with <=4 pads to match KiStack's scope. Return a witness per ray.
    """
    chip = parts[ic]
    layer = chip["layer"] if by_face else None
    nearby = [
        (r + "." + q["num"], q["net"], q["layers"], sh.from_wkb(q["poly"]))
        for r, f in parts.items()
        if r != ic and len(f["pads"]) <= 4
        for q in f["pads"]
    ]
    exclude = {net for _, net, _, _ in nearby} | {None, ground}
    results = {}
    for pin in chip["pads"]:
        if pin["through"] or pin["net"] in exclude:
            continue
        ref = ic + "." + pin["num"]
        x, y = pin["center"]
        vx = x - chip["x"]
        vy = y - chip["y"]
        if ref in results:
            raise ValueError("duplicate IC pin")
        left, top, right, bottom = sh.from_wkb(pin["poly"]).bounds
        if abs(vx) >= abs(vy):
            x, angle = (right, 0) if vx > 0 else (left, 180)
        else:
            y, angle = (bottom, 90) if vy > 0 else (top, -90)
        hits = {}
        for bearing in (0, 45, -45):
            a = math.radians(angle + bearing)
            path = sh.LineString([(x, y), (x + length * math.cos(a), y + length * math.sin(a))])
            hits[str(bearing)] = sorted(
                blockers(path.buffer(width / 2, cap_style=2), layer, pin["net"], nearby)
            )
        results[ref] = {"net": pin["net"], "blocked": all(hits.values()), "hits": hits}
    return results
