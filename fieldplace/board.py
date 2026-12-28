"""Read-only KiCad extraction; no edits or implicit movement permissions."""

import math
from dataclasses import replace
from pathlib import Path

from shapely import Polygon, union_all
from shapely.affinity import translate

from .score import NM, Link, Part, Pose, Reserve, Scene, distance


def nm(x):
    if type(x) not in (int, float) or not math.isfinite(x) or abs(x) > 2147:
        raise ValueError(f"invalid coordinate {x}")
    return round(x * NM)


def nonnegative(x):
    if not 0 <= x <= 2147:
        raise ValueError("negative or unbounded length")
    return nm(x)


def polygon(q):
    def ring(v):
        return [(v.CPoint(i).x, v.CPoint(i).y) for i in range(v.PointCount())]

    polys = []
    for i in range(q.OutlineCount()):
        p = Polygon(ring(q.Outline(i)), [ring(q.Hole(i, j)) for j in range(q.HoleCount(i))])
        if not p.is_valid or not p.area:
            raise ValueError("invalid or empty contour")
        polys.append(p)
    if not polys:
        raise ValueError("geometry required")
    return union_all(polys)


def read(path):
    import pcbnew as k

    if not hasattr(k.SwigPyIterator, "next"):
        k.SwigPyIterator.next = k.SwigPyIterator.__next__
    b = k.LoadBoard(str(Path(path).resolve(strict=True)))
    if b.GetTracks():
        raise ValueError("routed or via-bearing board not supported")
    q = k.SHAPE_POLY_SET()
    if not b.GetBoardPolygonOutlines(q, False):
        raise ValueError("invalid Edge.Cuts")
    outline = polygon(q)
    parts = {}
    reserves = []
    layers = (("F", k.F_Cu, k.F_CrtYd), ("B", k.B_Cu, k.B_CrtYd))
    for f in b.GetFootprints():
        name = f.GetReference()
        p = f.GetPosition()
        face = "B" if f.IsFlipped() else "F"
        if not name or name in parts or name.endswith("?"):
            raise ValueError(f"bad or duplicate ref {name}")
        if len(f.Zones()) or any(g.GetLayer() == k.Edge_Cuts for g in f.GraphicalItems()):
            raise ValueError(f"{name}: footprint zone/cutout unsupported")
        pose = Pose(p.x, p.y, f.GetOrientationDegrees(), face)
        # Grouped graphics or a locked parent can be left behind by a translation.
        locked = bool(f.IsLocked() or f.GetParentGroup() or any(t.IsLocked() for t in f.Pads()))
        regions = {}
        pins = {}
        for side, cu, crtyd in layers:
            shapes = []
            c = f.GetCourtyard(crtyd)
            if c.OutlineCount():
                shapes.append(polygon(c))
            elif face == side:
                raise ValueError(f"{name}: missing primary courtyard")
            for i, pad in enumerate(f.Pads()):
                if pad.GetNumber():
                    pt = pad.GetPosition()
                    pins[f"{pad.GetNumber()}#{i}"] = (pad.GetNetname(), pt.x - p.x, pt.y - p.y)
                if pad.FlashLayer(cu):
                    g = k.SHAPE_POLY_SET()
                    pad.TransformShapeToPolygon(g, cu, 0, 250, k.ERROR_OUTSIDE)
                    # Custom pads can encode holes with a zero-width slit.
                    g.Unfracture()
                    shapes.append(polygon(g))
                if pad.GetDrillSize().x:
                    g = k.SHAPE_POLY_SET()
                    if not pad.TransformHoleToPolygon(g, 0, 250, k.ERROR_OUTSIDE):
                        raise ValueError(f"{name}: missing hole")
                    shapes.append(polygon(g))
            if shapes:
                regions[side] = translate(union_all(shapes), -p.x, -p.y)
        parts[name] = Part(pose, regions, pins, locked)
    for i, z in enumerate(b.Zones()):
        if not z.GetIsRuleArea():
            raise ValueError("copper pours unsupported")
        if not (z.GetDoNotAllowPads() or z.GetDoNotAllowFootprints()):
            continue
        used = [face for face, layer, _ in layers if z.IsOnLayer(layer)]
        if not used:
            raise ValueError("internal-only pad keepout")
        reserves.append(
            Reserve(
                f"zone{i}:{z.GetZoneName()}",
                used[0] if len(used) == 1 else "*",
                polygon(z.Outline()),
                0,
            )
        )
    if not parts:
        raise ValueError("empty board")
    return Scene(outline, dict(sorted(parts.items())), reserves=tuple(reserves))


def resolve(s, key):
    if "." not in key:
        raise ValueError(key)
    r, n = key.rsplit(".", 1)
    if r not in s.parts:
        raise ValueError(key)
    matches = [p for p in s.parts[r].pins if p == n or p.rsplit("#", 1)[0] == n]
    if len(matches) != 1:
        raise ValueError(f"missing or ambiguous pad {key}")
    return r + "." + matches[0]


def unique(d, allowed):
    bad = set(d) - set(allowed.split())
    if bad:
        raise ValueError(f"unknown fields {sorted(bad)}")


def apply(s, cfg):
    unique(
        cfg,
        "movable groups links clearance_mm edge_mm rows flex_mm travel_mm setbacks_mm reserves overhang extent_ratio pair_clearances_mm",
    )

    def refs(seq):
        if not isinstance(seq, (list, tuple)) or len(set(seq)) != len(seq) or set(seq) - set(s.parts):
            raise ValueError("duplicate or unknown ref")
        return tuple(seq)

    movable = refs(cfg.get("movable", []))
    if any(s.parts[r].locked for r in movable):
        raise ValueError("cannot unlock native lock/group")
    parts = {r: replace(q, locked=r not in movable) for r, q in s.parts.items()}
    groups = tuple(refs(g) for g in cfg.get("groups", []))
    if any(not g for g in groups):
        raise ValueError("empty group")
    refs([r for g in groups for r in g])
    rows = tuple((axis(a), refs(row)) for a, row in cfg.get("rows", []))
    gaps = {}
    for a, b, mm in cfg.get("pair_clearances_mm", []):
        key = tuple(sorted(refs([a, b])))
        if key in gaps:
            raise ValueError("duplicate pair")
        gaps[key] = nonnegative(mm)
    limits = cfg.get("travel_mm", {})
    refs(list(limits))
    if any(len(v) != 2 for v in limits.values()):
        raise ValueError("travel requires two bounds")
    limits = {r: tuple(map(nonnegative, m)) for r, m in limits.items()}
    flex = cfg.get("flex_mm", {})
    setbacks = cfg.get("setbacks_mm", {})
    refs(list(setbacks))
    if set(flex) - {r for g in groups for r in g[1:]}:
        raise ValueError("flex requires group membership")
    overhang = frozenset(refs(cfg.get("overhang", [])))
    if overhang.intersection(movable):
        raise ValueError("overhang must be fixed")
    reserves = list(s.reserves)
    for ob in cfg.get("reserves", []):
        unique(ob, "name face polygon_mm gap_mm except")
        face = ob.get("face", "*")
        g = Polygon([(nm(x), nm(y)) for x, y in ob["polygon_mm"]])
        ex = frozenset(refs(ob.get("except", [])))
        if face not in ("F", "B", "*") or not g.is_valid or not g.area or ex.intersection(movable):
            raise ValueError("invalid reserve")
        reserves.append(Reserve(ob["name"], face, g, nonnegative(ob.get("gap_mm", 0)), ex))
    links = []
    base = s.original()
    for link in cfg.get("links", []):
        unique(link, "a b net kind weight target_mm cap_mm growth_mm")
        a, b = (resolve(s, link[k]) for k in ("a", "b"))
        for key in (a, b):
            r, pin = key.rsplit(".", 1)
            if not link["net"] or parts[r].pins[pin][0] != link["net"]:
                raise ValueError("net mismatch " + key)
        w = link.get("weight", 1)
        kind = link.get("kind", "signal")
        if kind not in ("signal", "local") or not 0 < w < 1e6 or a == b:
            raise ValueError("invalid link")
        path_rule = Link(a, b, kind, w, nonnegative(link.get("target_mm", 0)), None)
        if "growth_mm" in link and "cap_mm" in link:
            raise ValueError("specify one cap")
        if "growth_mm" in link:
            path_rule = replace(
                path_rule, cap=distance(s, path_rule, base) + nonnegative(link["growth_mm"])
            )
        if "cap_mm" in link:
            path_rule = replace(path_rule, cap=nonnegative(link["cap_mm"]))
        links.append(path_rule)
    ratio = cfg.get("extent_ratio")
    if ratio is not None and not 2 <= ratio <= 10:
        raise ValueError("invalid group envelope ratio")
    return replace(
        s,
        parts=parts,
        groups=groups,
        rows=rows,
        links=tuple(links),
        limits=limits,
        gaps=gaps,
        flex={r: nonnegative(x) for r, x in flex.items()},
        overhang=overhang,
        extent_ratio=ratio,
        setbacks={r: nonnegative(x) for r, x in setbacks.items()},
        reserves=tuple(reserves),
        edge=nonnegative(cfg.get("edge_mm", 0)),
        clearance=nonnegative(cfg.get("clearance_mm", 0)),
    )


def axis(a):
    if a not in ("x", "y"):
        raise ValueError("unknown axis")
    return "xy".index(a)
