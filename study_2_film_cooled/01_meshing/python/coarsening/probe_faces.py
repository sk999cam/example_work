"""Probe: face coverage by BC+1to1, 1to1 reciprocity, index-order sanity."""
import sys
import h5py
import numpy as np
from inspect_cgns import children, data, text

f = h5py.File(sys.argv[1], "r")
base = f["Base"]
zones = dict(children(base, "Zone_t"))
conns = []
for zn, z in zones.items():
    ni, nj, nk = data(z)[0]
    cov = {k: np.zeros(s, int) for k, s in
           [("imin", (nj, nk)), ("imax", (nj, nk)), ("jmin", (ni, nk)),
            ("jmax", (ni, nk)), ("kmin", (ni, nj)), ("kmax", (ni, nj))]}
    pats = [(c, "BC") for _, c in children(z["ZoneBC"], "BC_t")] + \
           [(c, "1to1") for _, c in children(z["ZoneGridConnectivity"], "GridConnectivity1to1_t")]
    for c, kind in pats:
        lo, hi = np.array(data(c["PointRange"]))
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        if kind == "1to1":
            conns.append((zn, text(c), tuple(lo), tuple(hi)))
        d = np.where(lo == hi)[0][0]
        side = ("i", "j", "k")[d] + ("min" if lo[d] == 1 else "max")
        a, b = [x for x in range(3) if x != d]
        cov[side][lo[a]-1:hi[a], lo[b]-1:hi[b]] += 1
    for s, c in cov.items():
        # interior points should be covered once; edges shared between patches may be 2
        inner = c[1:-1, 1:-1]
        if inner.min() != 1 or inner.max() != 1:
            print(f"{zn:10s} {s}: interior coverage min={inner.min()} max={inner.max()} "
                  f"uncovered pts={(c == 0).sum()}")
    # geometry sanity: z at kmax
    Z = z["GridCoordinates/CoordinateZ"][" data"]
    zt, zb = Z[0, :, :], Z[-1, :, :]
    print(f"{zn:10s} n=({ni},{nj},{nk})  z[k=1] {zt.min():+.5f}..{zt.max():+.5f}   "
          f"z[k=nk] {zb.min():+.5f}..{zb.max():+.5f}")
# reciprocity: each (zone, donor, range) should have a mirror in donor
nz = {}
for zn, dn, lo, hi in conns:
    nz.setdefault((zn, dn), 0); nz[(zn, dn)] += 1
bad = [(a, b, n, nz.get((b, a), 0)) for (a, b), n in nz.items() if nz.get((b, a), 0) != n]
print("1to1 patches:", len(conns), " non-reciprocal pairs:", bad or "none")
