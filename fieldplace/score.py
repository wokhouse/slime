"""Independent placement gate. All geometry is in integer nm, in front view.
No optimizer state, board writers, Backplane scores or search tolerances here.
"""

import math
from dataclasses import dataclass, field
from itertools import pairwise

import shapely as sh
from shapely.affinity import translate

NM = 1_000_000


@dataclass(frozen=True)
class Pose:
    x: int
    y: int
    angle: float
    face: str


@dataclass(frozen=True)
class Part:
    pose: Pose
    regions: dict  # F/B -> local native polygonal occupancy, already oriented
    pins: dict  # physical number#index -> (exact net, oriented dx, dy)
    locked: bool = False


@dataclass(frozen=True)
class Reserve:
    name: str
    face: str
    region: object
    gap: int
    exempt: frozenset = frozenset()


@dataclass(frozen=True)
class Link:
    a: str
    b: str
    kind: str
    weight: float
    target: float
    cap: float | None


@dataclass(frozen=True)
class Scene:
    board: object
    parts: dict
    clearance: int = 0
    edge: int = 0
    reserves: tuple = ()
    links: tuple = ()
    groups: tuple = ()  # first ref is the relative datum
    rows: tuple = ()  # (axis, refs); preserve existing offsets along axis
    limits: dict = field(default_factory=dict)  # x,y travel in either direction
    flex: dict = field(default_factory=dict)  # per-member, per-axis deviation
    setbacks: dict = field(default_factory=dict)
    gaps: dict = field(default_factory=dict)  # explicit pair-specific floors
    overhang: frozenset = frozenset()
    extent_ratio: float | None = None

    def original(self):
        return {r: f.pose for r, f in self.parts.items()}

    def gap(self, r, t):
        return self.gaps.get(tuple(sorted((r, t))), self.clearance)

    def pin(self, key, poses):
        ref, pin = key.rsplit(".", 1)
        _, x, y = self.parts[ref].pins[pin]
        p = poses[ref]
        return p.x + x, p.y + y


@dataclass
class Report:
    errors: list
    signal_nm: float = 0.0
    local_nm: float = 0.0
    loss: float = 0.0  # weighted nm, soft targets only
    worst: dict = field(default_factory=dict)
    boxes_mm2: dict = field(default_factory=dict)
    moved: int = 0
    min_gap: dict = field(default_factory=dict)

    @property
    def legal(self):
        return not self.errors


def distance(s, path_rule, p):
    return math.dist(s.pin(path_rule.a, p), s.pin(path_rule.b, p))


def _too_close(a, b, d):
    if d == 0:
        return sh.relate_pattern(a, b, "T********")
    return sh.distance(a, b) < d


def geometry(s, p, report):
    """Spatial tree is a broad phase only. Rebuild from full candidate every time."""
    for face in "FB":
        refs = sorted(r for r, q in s.parts.items() if face in q.regions)
        if not refs:
            continue
        shapes = {r: translate(s.parts[r].regions[face], p[r].x, p[r].y) for r in refs}
        bodies = list(shapes.values())
        tree = sh.STRtree(bodies)
        for r, g in shapes.items():
            if r in s.overhang and s.parts[r].locked:
                continue
            edge = s.setbacks.get(r, s.edge)
            if not s.board.covers(g) or sh.distance(s.board.boundary, g) < edge:
                report.errors.append(f"edge:{face}:{r}")
        for ob in s.reserves:
            if ob.face not in (face, "*"):
                continue
            for i in sorted(tree.query(ob.region, predicate="dwithin", distance=ob.gap)):
                r = refs[i]
                if r not in ob.exempt and _too_close(ob.region, bodies[i], ob.gap):
                    report.errors.append(f"reserve:{face}:{ob.name}:{r}")
        reach = max([s.clearance, *s.gaps.values(), NM])
        pairs = tree.query(bodies, predicate="dwithin", distance=reach).T
        close = []
        for i, j in sorted((i, j) for i, j in pairs if i < j):
            r, t = refs[i], refs[j]
            gap = s.gap(r, t)
            d = float(sh.distance(bodies[i], bodies[j]))
            if not (s.parts[r].locked and s.parts[t].locked):
                close.append((d, r, t))
            if d < gap or (not d and _too_close(bodies[i], bodies[j], 0)):
                report.errors.append(f"gap:{face}:{r}:{t}")
        if close:
            report.min_gap[face] = min(close)
        boxes = []
        for group in s.groups:
            cells = [shapes[r] for r in group if r in shapes and p[r].face == face]
            if cells:
                outline = sh.union_all(cells).envelope
                boxes.append(outline)
                if s.extent_ratio and len(cells) > 1:
                    old = sh.total_bounds(
                        [
                            translate(s.parts[r].regions[face], s.parts[r].pose.x, s.parts[r].pose.y)
                            for r in group
                            if s.parts[r].pose.face == face
                        ]
                    )
                    w, h = old[2:] - old[:2]
                    x, y, u, v = outline.bounds
                    if (u - x) / w + (v - y) / h > s.extent_ratio:
                        report.errors.append(f"extent:{face}:{group[0]}")
        report.boxes_mm2[face] = (sum(x.area for x in boxes) / NM**2, sh.union_all(boxes).area / NM**2)


def audit(s, p):
    if set(p) != set(s.parts):
        return Report(["inventory"])
    errors = []
    base = s.original()
    delta = {}
    for r, a in base.items():
        b = p[r]
        if (
            not isinstance(b, Pose)
            or type(b.x) is not int
            or type(b.y) is not int
            or max(abs(b.x), abs(b.y)) > 2**31 - 1
        ):
            return Report(["invalid:" + r])
        if a.face != b.face:
            errors.append("face:" + r)
        if a.angle != b.angle:
            errors.append("angle:" + r)
        if s.parts[r].locked and a != b:
            errors.append("fixed:" + r)
        delta[r] = (b.x - a.x, b.y - a.y)
        if r in s.limits and any(abs(d) > m for d, m in zip(delta[r], s.limits[r])):
            errors.append("travel:" + r)
    for axis, refs in s.rows:
        for r, t in pairwise(refs):
            if delta[r][axis] != delta[t][axis]:
                errors.append(f"row:{axis}:{r}:{t}")
    for group in s.groups:
        a = group[0]
        for r in group[1:]:
            if r in s.flex and max(abs(x - y) for x, y in zip(delta[a], delta[r])) > s.flex[r]:
                errors.append(f"flex:{a}:{r}")
    report = Report(errors, moved=sum(d != (0, 0) for d in delta.values()))
    geometry(s, p, report)
    for path_rule in s.links:
        d = distance(s, path_rule, p)
        if path_rule.cap is not None and d > path_rule.cap:
            errors.append("length:" + path_rule.a + ":" + path_rule.b)
        if path_rule.kind == "signal":
            report.signal_nm += d
        else:
            report.local_nm += d
        report.loss += path_rule.weight * (
            d + (max(0, d - path_rule.target) if path_rule.target else 0)
        )
        change = d - distance(s, path_rule, base)
        witness = (change, path_rule.a, path_rule.b)
        report.worst[path_rule.kind] = max(witness, report.worst.get(path_rule.kind, witness))
    return report


def select(s, candidates):
    scores = {name: audit(s, p) for name, p in candidates.items()}
    feasible = [k for k, r in scores.items() if r.legal]
    return min(feasible, key=lambda k: (scores[k].loss, scores[k].moved), default=None), scores
