"""Translation-only trust-region search. The solver proposes; score.audit decides.
Conic distances are in mm. Geometry and candidate coordinates stay in integer nm.
"""

import math
from dataclasses import replace

import clarabel as cb
import numpy as np
import shapely as sh
from scipy.sparse import coo_matrix, csc_matrix
from shapely.affinity import translate

from .score import NM

XY = ((1, 0), (0, 1))


def minus(terms):
    return [(i, -x) for i, x in terms]


class Model:
    def __init__(self):
        self.c = []
        self.bounds = []
        self.i = []
        self.j = []
        self.v = []
        self.rhs = []
        self.cones = []

    def var(self, c=0, lo=None, hi=None):
        self.c.append(c)
        self.bounds.append((lo, hi))
        return len(self.c) - 1

    def le(self, terms, b):
        for i, x in terms:
            if abs(x) > 1e-13:
                self.i.append(len(self.rhs))
                self.j.append(i)
                self.v.append(x)
        self.rhs.append(b)

    def absolute(self, terms, d, w, limit=None):
        v = self.var(w, 0, limit)
        self.le(terms + [(v, -1)], d)
        self.le(minus(terms) + [(v, -1)], -d)

    def solve(self):
        # b - Ax in the nonnegative orthant, followed by 3D Lorentz cones.
        for i, (lo, hi) in enumerate(self.bounds):
            if lo is not None:
                self.le([(i, -1)], -lo)
            if hi is not None:
                self.le([(i, 1)], hi)
        cones = [cb.NonnegativeConeT(len(self.rhs))]
        for ell, x, y, d in self.cones:
            self.le([(ell, -1)], 0)
            self.le(minus(x), d[0])
            self.le(minus(y), d[1])
            cones.append(cb.SecondOrderConeT(3))
        size = len(self.c)
        A = coo_matrix((self.v, (self.i, self.j)), shape=(len(self.rhs), size)).tocsc()
        settings = cb.DefaultSettings()
        settings.verbose = False
        settings.max_threads = 1
        settings.tol_gap_rel = 1e-10
        settings.tol_gap_abs = 1e-10
        settings.tol_feas = 1e-10
        sol = cb.DefaultSolver(
            csc_matrix((size, size)),
            np.array(self.c, dtype=float),
            A,
            np.asarray(self.rhs),
            cones,
            settings,
        ).solve()
        if sol.status in (cb.SolverStatus.PrimalInfeasible, cb.SolverStatus.AlmostPrimalInfeasible):
            return None
        if sol.status not in (cb.SolverStatus.Solved, cb.SolverStatus.AlmostSolved):
            raise RuntimeError(str(sol.status))
        return np.asarray(sol.x)


def convex_parts(poly):
    if poly.equals(poly.convex_hull):
        return [poly]
    return list(sh.constrained_delaunay_triangles(poly).geoms)


def support(a, b, delta=(0, 0)):
    """Supporting plane on the vector of closest features, not a box or 8-axis test."""
    x, y = delta
    segment = sh.shortest_line(a, translate(b, x, y) if x or y else b)
    if segment.length == 0:
        return None
    (u, v), (w, z) = segment.coords
    n = ((w - u) / segment.length, (z - v) / segment.length)
    return n, segment.length - x * n[0] - y * n[1]


def separate(a, b, gap):
    # Decompose only obstructed hulls. Never drop a non-convex part.
    aa = a.convex_hull
    bb = b.convex_hull
    if aa.distance(bb) >= gap and not aa.intersects(bb):
        yield aa, bb
    else:
        for x in convex_parts(a):
            for y in convex_parts(b):
                yield x, y


class Neighbors:
    """Cache broad-phase pairs and supporting planes across the portfolio."""

    def __init__(self, s):
        self.scene = s
        self.pairs = []
        self.motion = {None: 0}
        self.box = {}
        for r, q in s.parts.items():
            self.motion[r] = 0 if q.locked else math.hypot(*s.limits.get(r, (2 * NM, 2 * NM)))
            self.box[r] = translate(q.regions[q.pose.face], q.pose.x, q.pose.y).bounds
        edge = sh.box(*s.board.bounds).difference(s.board)
        cutouts = [g for g in sh.get_parts(edge) if g.area]
        radius = max(self.motion.values())
        for face in "FB":
            geom = {
                r: translate(f.regions[face], f.pose.x, f.pose.y)
                for r, f in s.parts.items()
                if face in f.regions
            }
            refs = list(geom)
            tree = sh.STRtree(list(geom.values()))
            for r, a in geom.items():
                if s.parts[r].locked:
                    continue
                reach = self.motion[r] + radius + max([s.clearance, *s.gaps.values()])
                for i in sorted(tree.query(a, predicate="dwithin", distance=reach)):
                    t = refs[i]
                    if not s.parts[t].locked and t <= r:
                        continue
                    self.add(r, t, a, geom[t], s.gap(r, t))
                for ob in s.reserves:
                    if r not in ob.exempt and ob.face in (face, "*"):
                        self.add(r, None, a, ob.region, ob.gap)
                for hole in cutouts:
                    self.add(r, None, a, hole, s.setbacks.get(r, s.edge))

    def add(self, r, t, a, b, gap):
        reach = gap + self.motion[r] + self.motion[t] + 4
        if not sh.dwithin(a, b, reach):
            return
        for x, y in separate(a, b, gap):
            if sh.dwithin(x, y, reach):
                self.pairs.append((r, t, x, y, gap, support(x, y)))

    def constraints(self, m, vec, shift, branch):
        # An alternate normal only changes the local feasible cell; the required gap never changes.
        for r, t, x, y, gap, base in self.pairs:
            alt = None
            if branch:
                delta = shift[t] - shift[r]
                if max(abs(delta)) > 10:
                    alt = support(x, y, delta)
                    # Clipping a global proposal to travel bounds can put a part
                    # on an impossible side of a keepout. Preserve its original
                    # separating plane there, but allow feasible swaps elsewhere.
                    if alt and alt[1] + alt[0] @ delta < gap:
                        alt = None
            axis = alt or base
            if not axis:
                continue  # Unseparated overlap: independent gate will still reject it.
            n, d = axis
            guard = 2 if d - gap > 4 or d < gap else 0
            m.le(vec(r, n) + minus(vec(t, n)), (d - gap - guard) / NM)


def refine(
    s, guide, stage="flex", attraction=0.0, *, neighbors=None, branch=False, local_weight=1.0, margin=3
):
    if stage not in ("flex", "local", "rigid"):
        raise ValueError(stage)
    nb = neighbors or Neighbors(s)
    m = Model()
    ids = {}
    shift = {None: np.zeros(2)}

    def vec(r, n):
        return list(zip(ids.get(r, ()), n))

    def diff(r, t, n):
        return vec(r, n) + minus(vec(t, n))

    left, top, right, bottom = s.board.bounds
    for r, f in s.parts.items():
        shift[r] = np.zeros(2)
        if f.locked:
            continue
        q = f.pose
        limits = s.limits.get(r, (2 * NM, 2 * NM))
        shift[r] = np.clip([guide[r].x - q.x, guide[r].y - q.y], -np.array(limits), limits)
        edge = s.setbacks.get(r, s.edge)
        ids[r] = []
        for j in range(2):
            lo, hi = -limits[j], limits[j]
            for g in f.regions.values():
                lo = max(lo, (left, top)[j] + edge - g.bounds[j] - (q.x, q.y)[j])
                hi = min(hi, (right, bottom)[j] - edge - g.bounds[j + 2] - (q.x, q.y)[j])
            if lo > hi:
                return None
            ids[r].append(m.var(0, lo / NM, hi / NM))
        for j, n in enumerate(XY):
            m.absolute(vec(r, n), 0, 0.0002)
            if attraction:
                m.absolute(vec(r, n), shift[r][j] / NM, attraction)
    if not ids:
        return s.original()
    owner = {}
    for g in s.groups:
        root = g[0]
        for r in g:
            owner[r] = root
        for r in g[1:]:
            for j, n in enumerate(XY):
                if stage == "rigid":
                    m.absolute(diff(r, root, n), (shift[r][j] - shift[root][j]) / NM, 0, 0)
                if r in s.flex:
                    m.absolute(diff(r, root, n), 0, 0.003, s.flex[r] / NM)
        for face in "FB":
            rs = [r for r in g if s.parts[r].pose.face == face]
            if len(rs) < 2:
                continue
            relative = []
            for j, n in enumerate(XY):
                size = (max(nb.box[r][j + 2] for r in rs) - min(nb.box[r][j] for r in rs)) / NM
                for sign in (-1, 1):
                    z = m.var(0.55 if stage == "local" else 0.001)
                    relative.append((z, 1 / size))
                    for r in rs:
                        m.le(
                            vec(r, (n[0] * sign, n[1] * sign)) + [(z, -1)],
                            -sign * nb.box[r][j + (2 if sign > 0 else 0)] / NM,
                        )
            if s.extent_ratio and stage != "rigid":
                m.le(relative, max(2.0, s.extent_ratio - 0.000002))
    for j, row in s.rows:
        for r in row[1:]:
            m.absolute(diff(r, row[0], XY[j]), 0, 0, 0)
    nb.constraints(m, vec, shift, branch)
    # Norm cones use the actual oriented pin-to-pin vectors, never a finite set of directions.
    original = s.original()
    for path_rule in s.links:
        a, b = [p.rsplit(".", 1)[0] for p in (path_rule.a, path_rule.b)]
        if a not in ids and b not in ids:
            continue
        d = (np.array(s.pin(path_rule.a, original)) - s.pin(path_rule.b, original)) / NM
        w = path_rule.weight * (local_weight if path_rule.kind == "local" else 1.0)
        if stage == "local" and owner.get(a, a) != owner.get(b, b):
            w *= 0.05
        cushion = 0 if stage == "rigid" and owner.get(a, a) == owner.get(b, b) else margin
        cap = None if path_rule.cap is None else max(0, path_rule.cap - cushion) / NM
        ell = m.var(w, 0, cap)
        if path_rule.target:
            extra = m.var(w, 0)
            m.le([(ell, 1), (extra, -1)], path_rule.target / NM)
        m.cones.append((ell, diff(a, b, XY[0]), diff(a, b, XY[1]), d))
    sol = m.solve()
    if sol is None:
        return None
    motion = {r: (sol[v] if (v := ids.get(r)) else np.zeros(2)) for r in s.parts}

    def moved(r, p):
        x, y = motion[r] * NM
        return replace(p, x=p.x + round(float(x)), y=p.y + round(float(y)))

    return {r: moved(r, p) for r, p in original.items()}


def run(s, bp=None):
    """Return candidates, not an implicit winner. Includes a local-only ablation."""
    p = s.original()
    out = {"input": p}
    nb = Neighbors(s)

    def step(k, seed, **kw):
        q = refine(s, seed, neighbors=nb, **kw)
        if q is not None:
            out[k] = q
        return q or seed

    local = step("cells", p, stage="local")
    rigid = step("rigid", local, stage="rigid", branch=True)

    def polish(name, seed):
        for i in range(5):
            nxt = step(name + str(i + 1), seed, branch=True)
            if nxt == seed:
                break
            seed = nxt

    polish("flex", rigid)
    step("direct", p)
    if bp is not None:
        out["backplane"] = bp
        # Let the global solver change relative ordering. Keep a conservative
        # projection too: the alternate ordering need not fit a crowded board.
        step("topology", bp, branch=True)
        guided = step("guided", bp, attraction=0.26)
        polish("polish", guided)
    return out
