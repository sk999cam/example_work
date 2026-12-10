"""Mesh checks (plan 3.7): interface match, cell validity and quality, wall
spacing, wall fidelity, totals.

`mesh` is {zone: [X, Y, Z]}, each array (or h5py dataset) in storage order
(nk, nj, ni). Big blocks are processed in k-chunks.

Quality definitions (per hex cell, from its 8 corners):
  angle      the 24 face-corner angles (3 edge pairs at each corner)
  skew       equiangle skew max((tmax - 90)/90, (90 - tmin)/90)
  scaled J   det[ei, ej, ek] / (|ei||ej||ek|) at each corner, forward edges;
             > 0 for a right-handed cell
  AR         longest / shortest of the 12 edges
  growth     max ratio of consecutive edge lengths along i, j, k lines
"""
import numpy as np
from scipy.spatial import cKDTree

CHUNK_CELLS = 2_000_000


# --------------------------------------------------------------- utilities
def _face_slice(lo, hi):
    """Storage-order slices for a 1-based inclusive i,j,k range."""
    return tuple(slice(min(lo[d], hi[d]) - 1, max(lo[d], hi[d])) for d in (2, 1, 0))


def _read(coords, sl):
    return np.stack([np.asarray(c[sl]) for c in coords], axis=-1)


def totals(zones):
    pts = sum(int(np.prod(z.dims)) for z in zones.values())
    cells = sum(int(np.prod([n - 1 for n in z.dims])) for z in zones.values())
    return dict(blocks=len(zones), points=pts, cells=cells,
                mem_gb=(cells * 1e-6 * 1.0, cells * 1e-6 * 1.5))


# ---------------------------------------------------------- interface match
def interface_mismatch(zones, mesh):
    """Max |dx| over all points of every 1-to-1 patch. Returns (worst, rows)."""
    rows, worst = [], 0.0
    for zn, z in zones.items():
        for c in z.conns:
            A = _read(mesh[zn], _face_slice(c.lo, c.hi))
            B = _read(mesh[c.donor], _face_slice(c.dlo, c.dhi))
            amin = np.minimum(c.lo, c.hi)
            bmin = np.minimum(c.dlo, c.dhi)
            dims = np.abs(np.subtract(c.hi, c.lo)) + 1
            ii = np.indices(dims).reshape(3, -1).T + amin
            di = np.empty_like(ii)
            for d in range(3):
                dd = abs(c.transform[d]) - 1
                di[:, dd] = c.dlo[dd] + np.sign(c.transform[d]) * (ii[:, d] - c.lo[d])
            if (di < bmin).any() or (di > np.maximum(c.dlo, c.dhi)).any():
                raise ValueError(f"{zn}/{c.name}: transform maps outside the donor range")
            a = A[ii[:, 2] - amin[2], ii[:, 1] - amin[1], ii[:, 0] - amin[0]]
            b = B[di[:, 2] - bmin[2], di[:, 1] - bmin[1], di[:, 0] - bmin[0]]
            m = float(np.abs(a - b).max())
            rows.append((zn, c.name, c.donor, len(a), m))
            worst = max(worst, m)
    return worst, rows


# ------------------------------------------------------------ cell quality
def cell_metrics(P):
    """Per-cell metrics of a point block P (nk, nj, ni, 3)."""
    Ei = P[:, :, 1:] - P[:, :, :-1]
    Ej = P[:, 1:] - P[:, :-1]
    Ek = P[1:] - P[:-1]
    nk, nj, ni = (n - 1 for n in P.shape[:3])
    shp = (nk, nj, ni)
    amin = np.full(shp, 180.0)
    amax = np.zeros(shp)
    sjmin = np.full(shp, np.inf)
    lmin = np.full(shp, np.inf)
    lmax = np.zeros(shp)
    for c in (0, 1):
        for b in (0, 1):
            for a in (0, 1):
                ei = Ei[c:c + nk, b:b + nj, :]
                ej = Ej[c:c + nk, :, a:a + ni]
                ek = Ek[:, b:b + nj, a:a + ni]
                li = np.linalg.norm(ei, axis=-1)
                lj = np.linalg.norm(ej, axis=-1)
                lk = np.linalg.norm(ek, axis=-1)
                det = np.einsum("...x,...x->...", ei, np.cross(ej, ek))
                np.minimum(sjmin, det / (li * lj * lk), out=sjmin)
                si, sj, sk = (1 - 2 * a), (1 - 2 * b), (1 - 2 * c)
                for (e1, l1, s1), (e2, l2, s2) in (((ei, li, si), (ej, lj, sj)),
                                                    ((ej, lj, sj), (ek, lk, sk)),
                                                    ((ek, lk, sk), (ei, li, si))):
                    cs = s1 * s2 * np.einsum("...x,...x->...", e1, e2) / (l1 * l2)
                    th = np.degrees(np.arccos(np.clip(cs, -1.0, 1.0)))
                    np.minimum(amin, th, out=amin)
                    np.maximum(amax, th, out=amax)
                for l in (li, lj, lk):
                    np.minimum(lmin, l, out=lmin)
                    np.maximum(lmax, l, out=lmax)
    skew = np.maximum((amax - 90.0) / 90.0, (90.0 - amin) / 90.0)

    def growth(E, ax):
        L = np.linalg.norm(E, axis=-1)
        n = L.shape[ax]
        if n < 2:
            return 1.0
        r = np.take(L, range(1, n), axis=ax) / np.take(L, range(n - 1), axis=ax)
        return float(np.maximum(r, 1.0 / r).max())

    return dict(amin=amin, amax=amax, skew=skew, sj=sjmin, ar=lmax / lmin,
                growth=(growth(Ei, 2), growth(Ej, 1), growth(Ek, 0)))


class _Stats:
    def __init__(self):
        self.n = 0
        self.amin, self.amax = 180.0, 0.0
        self.skew_max, self.skew_sum = 0.0, 0.0
        self.ar_max, self.sj_min, self.nneg = 0.0, np.inf, 0
        self.growth = [1.0, 1.0, 1.0]

    def add(self, m):
        self.n += m["skew"].size
        self.amin = min(self.amin, float(m["amin"].min()))
        self.amax = max(self.amax, float(m["amax"].max()))
        self.skew_max = max(self.skew_max, float(m["skew"].max()))
        self.skew_sum += float(m["skew"].sum())
        self.ar_max = max(self.ar_max, float(m["ar"].max()))
        self.sj_min = min(self.sj_min, float(m["sj"].min()))
        self.nneg += int((m["sj"] <= 0).sum())
        self.growth = [max(g, h) for g, h in zip(self.growth, m["growth"])]

    def row(self):
        return dict(cells=self.n, amin=self.amin, amax=self.amax, skew_max=self.skew_max,
                    skew_mean=self.skew_sum / max(self.n, 1), ar_max=self.ar_max,
                    sj_min=self.sj_min, nneg=self.nneg, growth=self.growth)


def quality(zones, mesh, kregions=None, progress=None):
    """Quality stats per (zone, k-region).

    kregions: {zone: [k breakpoints]} (1-based point indices) to split a
    zone's stats, e.g. the hole blocks at 400 and 599. Default: whole zone.
    """
    out = {}
    for zn, z in zones.items():
        ni, nj, nk = z.dims
        bps = (kregions or {}).get(zn, [1, nk])
        per_k = max(1, CHUNK_CELLS // max(1, (ni - 1) * (nj - 1)))
        for ka, kb in zip(bps[:-1], bps[1:]):
            st = _Stats()
            k0 = ka - 1
            while k0 < kb - 1:
                k1 = min(k0 + per_k, kb - 1)          # cells k0..k1-1 (0-based)
                P = _read(mesh[zn], (slice(k0, min(k1 + 2, nk)), slice(None), slice(None)))
                m = cell_metrics(P)
                ncell = k1 - k0
                trimmed = {k: v[:ncell] for k, v in m.items() if k != "growth"}
                trimmed["growth"] = m["growth"]
                st.add(trimmed)
                k0 = k1
            out[(zn, ka, kb)] = st.row()
            if progress:
                progress(zn, ka, kb, out[(zn, ka, kb)])
    return out


# ------------------------------------------------------------ wall spacing
def wall_spacing(zones, mesh):
    """First-cell edge length off every wall BC patch: {family: [(zone, bc, min, mean, max)]}."""
    out = {}
    for zn, z in zones.items():
        for bc in z.bcs:
            if not bc.is_wall:
                continue
            d = bc.normal
            face = bc.lo[d]
            nxt = face + 1 if face == 1 else face - 1
            lo, hi = list(bc.lo), list(bc.hi)
            lo[d] = hi[d] = nxt
            A = _read(mesh[zn], _face_slice(bc.lo, bc.hi))
            B = _read(mesh[zn], _face_slice(lo, hi))
            ds = np.linalg.norm(A - B, axis=-1)
            out.setdefault(bc.family, []).append(
                (zn, bc.name, float(ds.min()), float(ds.mean()), float(ds.max())))
    return out


# ------------------------------------------------------------ wall fidelity
def _closest_on_triangles(p, a, b, c):
    """Closest points on triangles (a, b, c) to points p; all (M, 3)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = va + vb + vc
        v = vb / denom
        w = vc / denom
        res = a + ab * v[:, None] + ac * w[:, None]
        # edge and vertex regions
        m = (d1 <= 0) & (d2 <= 0)
        res[m] = a[m]
        m = (d3 >= 0) & (d4 <= d3)
        res[m] = b[m]
        m = (d6 >= 0) & (d5 <= d6)
        res[m] = c[m]
        m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
        t = d1 / (d1 - d3)
        res[m] = (a + ab * t[:, None])[m]
        m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
        t = d2 / (d2 - d6)
        res[m] = (a + ac * t[:, None])[m]
        m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
        t = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        res[m] = (b + (c - b) * t[:, None])[m]
    return res


def wall_fidelity(fine_face, pts, k=4):
    """Distance from pts (M, 3) to the triangulated fine surface fine_face (n1, n2, 3).

    The k nearest fine nodes are found with a KD-tree; every triangle of the
    quads touching them is tested.
    """
    n1, n2, _ = fine_face.shape
    flat = fine_face.reshape(-1, 3)
    tree = cKDTree(flat)
    _, nn = tree.query(pts, k=k)
    nn = np.atleast_2d(nn.T).T
    best = np.full(len(pts), np.inf)
    for col in range(nn.shape[1]):
        r, s = np.divmod(nn[:, col], n2)
        for dr in (-1, 0):
            for ds in (-1, 0):
                q0 = np.clip(r + dr, 0, n1 - 2)
                q1 = np.clip(s + ds, 0, n2 - 2)
                p00 = fine_face[q0, q1]
                p10 = fine_face[q0 + 1, q1]
                p01 = fine_face[q0, q1 + 1]
                p11 = fine_face[q0 + 1, q1 + 1]
                for a, b, c in ((p00, p10, p11), (p00, p11, p01), (p00, p10, p01),
                                (p10, p11, p01)):
                    d = np.linalg.norm(pts - _closest_on_triangles(pts, a, b, c), axis=1)
                    np.minimum(best, d, out=best)
    return best


# ------------------------------------------------------------ periodicity
def _family_faces(zones, mesh, fam):
    return [_read(mesh[z.name], _face_slice(b.lo, b.hi)).reshape(-1, 3)
            for z in zones.values() for b in z.bcs if b.family == fam]


def periodic_match(zones, mesh, fam_a, fam_b):
    """Translate fam_a's points onto fam_b (mean offset) and return
    (shift vector, max nearest-neighbour distance, n_a, n_b)."""
    A = np.concatenate(_family_faces(zones, mesh, fam_a))
    B = np.concatenate(_family_faces(zones, mesh, fam_b))
    shift = B.mean(0) - A.mean(0)
    shift[np.abs(shift) < 1e-9 * np.abs(B).max()] = 0.0
    d, _ = cKDTree(B).query(A + shift)
    return shift, float(d.max()), len(A), len(B)


# ------------------------------------------------------ wall fidelity (all)
def wall_fidelity_all(fine_zones, fine_mesh, czones, coarse):
    """Per wall BC patch: (family, zone, bc, n points, max, mean) distance of
    the coarse wall points to the triangulated fine wall face."""
    rows = []
    for zn, z in fine_zones.items():
        for b, cb in zip(z.bcs, czones[zn].bcs):
            if not b.is_wall:
                continue
            fine = _read(fine_mesh[zn], _face_slice(b.lo, b.hi))
            pts = _read(coarse[zn], _face_slice(cb.lo, cb.hi)).reshape(-1, 3)
            fine2 = fine.reshape([n for n in fine.shape[:3] if n > 1] + [3])
            d = wall_fidelity(fine2, pts)
            rows.append((b.family, zn, b.name, len(pts), float(d.max()), float(d.mean())))
    return rows
