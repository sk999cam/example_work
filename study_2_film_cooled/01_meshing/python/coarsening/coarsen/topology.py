"""Block topology: patches, breakpoints, segments, equivalence classes.

All indices are 1-based and inclusive, as in CGNS. Directions are 0, 1, 2
for i, j, k.

A 1-to-1 connection maps a point idx of the zone to the donor by
    donor[|T[d]|-1] = dlo[|T[d]|-1] + sign(T[d]) * (idx[d] - lo[d])
for each direction d (CGNS Transform convention).
"""
from dataclasses import dataclass, field

import numpy as np

WALL_TYPES = ("BCWall", "BCWallViscous", "BCWallViscousHeatFlux",
              "BCWallViscousIsothermal", "BCWallInviscid")


@dataclass
class Patch:
    name: str
    lo: tuple       # PointRange begin
    hi: tuple       # PointRange end

    @property
    def normal(self):
        d = [x for x in range(3) if self.lo[x] == self.hi[x]]
        if len(d) != 1:
            raise ValueError(f"patch {self.name}: not a face range {self.lo}..{self.hi}")
        return d[0]

    def span(self, d):
        return min(self.lo[d], self.hi[d]), max(self.lo[d], self.hi[d])


@dataclass
class BC(Patch):
    family: str = ""
    bctype: str = ""

    @property
    def is_wall(self):
        return self.bctype in WALL_TYPES


@dataclass
class Conn(Patch):
    donor: str = ""
    dlo: tuple = ()
    dhi: tuple = ()
    transform: tuple = (1, 2, 3)

    def map(self, d, x):
        """Donor direction and donor index of zone index x along direction d."""
        t = self.transform[d]
        dd = abs(t) - 1
        return dd, self.dlo[dd] + int(np.sign(t)) * (x - self.lo[d])


@dataclass
class Zone:
    name: str
    dims: tuple
    bcs: list = field(default_factory=list)
    conns: list = field(default_factory=list)


@dataclass(frozen=True)
class Segment:
    zone: str
    d: int
    a: int
    b: int

    @property
    def n(self):
        return self.b - self.a + 1


@dataclass
class Member:
    seg: Segment
    reversed: bool          # relative to the class canonical direction


@dataclass
class EqClass:
    id: int
    members: list
    wall: dict = field(default_factory=dict)  # canonical end 'lo'/'hi' -> set of families

    @property
    def n(self):
        return self.members[0].seg.n


def breakpoints(zones):
    """Per-zone, per-direction breakpoint sets, closed under the connectivity.

    Start from 1, n and every patch range end, then propagate across 1-to-1
    connections until nothing changes, so matched faces carry identical
    breakpoints on both sides.
    """
    bp = {z.name: [{1, z.dims[d]} for d in range(3)] for z in zones.values()}
    for z in zones.values():
        for p in z.bcs + z.conns:
            for d in range(3):
                bp[z.name][d].update(p.span(d))
    changed = True
    while changed:
        changed = False
        for z in zones.values():
            for c in z.conns:
                n = c.normal
                for d in range(3):
                    if d == n:
                        continue
                    a, b = c.span(d)
                    for x in [x for x in bp[z.name][d] if a <= x <= b]:
                        dd, y = c.map(d, x)
                        if y not in bp[c.donor][dd]:
                            bp[c.donor][dd].add(y)
                            changed = True
    return {zn: [sorted(s) for s in v] for zn, v in bp.items()}


def segments(zones, bp):
    segs = {}
    for zn, dirs in bp.items():
        for d, pts in enumerate(dirs):
            segs[(zn, d)] = [Segment(zn, d, a, b) for a, b in zip(pts[:-1], pts[1:])]
    return segs


class _ParityUF:
    def __init__(self):
        self.parent, self.par = {}, {}

    def add(self, x):
        self.parent.setdefault(x, x)
        self.par.setdefault(x, False)

    def find(self, x):
        if self.parent[x] == x:
            return x, False
        r, p = self.find(self.parent[x])
        self.parent[x] = r
        self.par[x] = self.par[x] ^ p
        return r, self.par[x]

    def union(self, x, y, rev):
        (rx, px), (ry, py) = self.find(x), self.find(y)
        if rx == ry:
            if px ^ py != rev:
                raise ValueError(f"inconsistent orientation joining {x} and {y}")
            return
        self.parent[ry] = rx
        self.par[ry] = px ^ py ^ rev


def classes(zones):
    """Equivalence classes of segments across all 1-to-1 connections."""
    bp = breakpoints(zones)
    segs = segments(zones, bp)
    uf = _ParityUF()
    lookup = {}
    for key, lst in segs.items():
        for s in lst:
            uf.add(s)
            lookup[(s.zone, s.d, s.a, s.b)] = s
    for z in zones.values():
        for c in z.conns:
            n = c.normal
            for d in range(3):
                if d == n:
                    continue
                a, b = c.span(d)
                for s in segs[(z.name, d)]:
                    if s.a < a or s.b > b:
                        continue
                    dd, ya = c.map(d, s.a)
                    _, yb = c.map(d, s.b)
                    t = lookup.get((c.donor, dd, min(ya, yb), max(ya, yb)))
                    if t is None:
                        raise ValueError(f"{s} maps to {c.donor} d{dd} {ya}..{yb}: no segment")
                    uf.union(s, t, ya > yb)
    groups = {}
    for s in uf.parent:
        r, p = uf.find(s)
        groups.setdefault(r, []).append(Member(s, p))
    out = []
    order = sorted(groups.values(), key=lambda m: min((x.seg.zone, x.seg.d, x.seg.a) for x in m))
    for i, mem in enumerate(order):
        mem.sort(key=lambda m: (m.seg.zone, m.seg.d, m.seg.a))
        ns = {m.seg.n for m in mem}
        if len(ns) != 1:
            raise ValueError(f"class {i}: members disagree on N_old {ns}")
        cl = EqClass(i, mem)
        for m in mem:
            for bc in zones[m.seg.zone].bcs:
                if not bc.is_wall or bc.normal != m.seg.d:
                    continue
                x = bc.lo[m.seg.d]
                if x in (m.seg.a, m.seg.b):
                    end = "lo" if x == m.seg.a else "hi"
                    if m.reversed:
                        end = "hi" if end == "lo" else "lo"
                    cl.wall.setdefault(end, set()).add(bc.family)
        out.append(cl)
    return out, bp
