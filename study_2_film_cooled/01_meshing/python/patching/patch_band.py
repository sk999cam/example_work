#!/usr/bin/env python3
"""Respace one block's grid lines so their first cell matches the neighbour across a face.

The coarsening tool gives every member of a class one index distribution. In stage9 the
spanwise lines of col-dom-5/6 (class col-dom-11:i) run from 6.6 mm (at x/D 0.54, beside
the hole) to 19.8 mm long and are clustered toward the collar, so no class setting can
match them to the collar (col-dom-2/4) all along the face, which leaves a large spacing
jump across the interface. This patch moves only the
interior points of the named block(s), along their own lines:

  - each line keeps its points, end points and the spacing at its far end;
  - the first cell at the face becomes the neighbour block's first cell there;
  - in between, `graded` (coarsen/distrib.py): geometric ramps (ratio <= g) from the two
    ends to a constant plateau that fills the line;
  - the first and last lines (on faces shared with other blocks) are unchanged, and the
    new distribution is blended in over `--blend` lines from them;
  - new points lie on the original line (cubic spline in arc length).

The block must be a vertical extrusion (same x, y on every k plane, flat k planes), as
every col-dom block is. Faces stay bit-identical: only interior points move (by a plan-view displacement that is
exactly zero on every face).

    python3 patch_band.py IN.cgns OUT.cgns --block col-dom-5:col-dom-2 --block col-dom-6:col-dom-4
"""
import argparse, os, shutil, sys

import h5py
import numpy as np
from scipy.interpolate import CubicSpline

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'coarsning', 'python'))
from coarsen.cgnsio import read_topology   # noqa: E402
from coarsen.distrib import graded         # noqa: E402


def patch(f, zones, zn, nb_name, g, nblend, log):
    z = zones[zn]
    conn = [c for c in z.conns if c.donor == nb_name]
    assert len(conn) == 1, f'{zn}: {len(conn)} faces shared with {nb_name}'
    c = conn[0]
    d = c.normal
    assert d in (0, 1), 'the face must be an i or j face'
    e = 1 - d                                     # the other in-plane direction
    G = [f[f'Base/{zn}/GridCoordinates/Coordinate{q}/ data'] for q in 'XYZ']
    X, Y, Z = (np.asarray(a[...]) for a in G)     # (nk, nj, ni)
    assert np.abs(X - X[0]).max() < 1e-12 and np.abs(Y - Y[0]).max() < 1e-12, 'not an extrusion'
    for k in range(Z.shape[0]):
        assert np.ptp(Z[k]) < 1e-12, 'k planes not flat'
    P = np.stack([X[0], Y[0]], -1)                # (nj, ni, 2) in storage order
    if d == 1:
        P = np.swapaxes(P, 0, 1)                  # lines along j: (ni, nj, 2)
    # P[line (along e), point along the line (along d), xy]
    face_lo = c.lo[d] == 1
    if not face_lo:
        P = P[:, ::-1]
    # neighbour first cell at each face point (k = 1 plane), via the connection transform
    dd = abs(c.transform[d]) - 1
    Gn = [f[f'Base/{nb_name}/GridCoordinates/Coordinate{q}/ data'] for q in 'XY']
    Xn, Yn = np.asarray(Gn[0][0]), np.asarray(Gn[1][0])     # (nj, ni) of the neighbour
    inward = 1 if c.dlo[dd] == 1 else -1
    nl, npt = P.shape[0], P.shape[1]
    hn = np.empty(nl)
    for l in range(nl):
        idx = [0, 0, 0]
        idx[d] = c.lo[d]
        idx[e] = l + 1
        idx[2] = 1
        di = [0, 0, 0]
        for a in range(3):
            t = c.transform[a]
            di[abs(t) - 1] = c.dlo[abs(t) - 1] + int(np.sign(t)) * (idx[a] - c.lo[a])
        p0 = np.array([Xn[di[1] - 1, di[0] - 1], Yn[di[1] - 1, di[0] - 1]])
        assert np.abs(p0 - P[l, 0]).max() < 1e-12, 'face points do not match'
        di[dd] += inward
        p1 = np.array([Xn[di[1] - 1, di[0] - 1], Yn[di[1] - 1, di[0] - 1]])
        hn[l] = np.linalg.norm(p1 - p0)
    Pn = P.copy()
    stats = []
    for l in range(nl):
        t = min(l, nl - 1 - l) / nblend
        w = 0.0 if t <= 0 else (1.0 if t >= 1 else t * t * (3 - 2 * t))
        ds = np.linalg.norm(np.diff(P[l], axis=0), axis=1)
        s0 = np.concatenate([[0.0], np.cumsum(ds)])
        L = s0[-1]
        if w > 0:
            s1 = graded(npt, L, hn[l], ds[-1], g)
            s = w * s1 + (1 - w) * s0
            sp = CubicSpline(s0, P[l], axis=0)
            q = sp(s)
            q[0], q[-1] = P[l, 0], P[l, -1]
            Pn[l] = q
        dn = np.linalg.norm(np.diff(Pn[l], axis=0), axis=1)
        stats.append((l + 1, L, hn[l], ds[0], dn[0], ds[-1], dn[-1], dn.min(), dn.max(), w))
    if not face_lo:
        Pn = Pn[:, ::-1]
    if d == 1:
        Pn = np.swapaxes(Pn, 0, 1)                # back to (nj, ni, 2)
    assert Pn.shape[:2] == X.shape[1:], (Pn.shape, X.shape)
    # add the plan-view displacement to every k plane: it is exactly 0 on the unpatched lines
    # and at the line ends, so face points stay bit-identical to the neighbours'
    dX, dY = Pn[..., 0] - X[0], Pn[..., 1] - Y[0]
    assert np.all(dX[[0, -1], :] == 0) and np.all(dX[:, [0, -1]] == 0)
    assert np.all(dY[[0, -1], :] == 0) and np.all(dY[:, [0, -1]] == 0)
    G[0][...] = X + dX
    G[1][...] = Y + dY
    st = np.array(stats)
    r_old = np.maximum(st[:, 3] / st[:, 2], st[:, 2] / st[:, 3])
    r_new = np.maximum(st[:, 4] / st[:, 2], st[:, 2] / st[:, 4])
    log(f'{zn}: {nl} lines along {"ij"[d]} from its {"ijk"[d]}{"min" if face_lo else "max"} face '
        f'(shared with {nb_name}); g {g}, blend {nblend} lines')
    log(f'  line length {st[:, 1].min()*1e3:.2f}-{st[:, 1].max()*1e3:.2f} mm; neighbour first cell '
        f'{st[:, 2].min()*1e6:.1f}-{st[:, 2].max()*1e6:.1f} um')
    log(f'  first cell {st[:, 3].min()*1e6:.1f}-{st[:, 3].max()*1e6:.1f} -> '
        f'{st[:, 4].min()*1e6:.1f}-{st[:, 4].max()*1e6:.1f} um; jump across the face max '
        f'{r_old.max():.2f} -> {r_new.max():.2f}')
    log(f'  far-end cell kept: max change {np.abs(st[:, 6] / st[:, 5] - 1).max():.1e}; '
        f'smallest cell {st[:, 7].min()*1e6:.1f} um (was {min(np.linalg.norm(np.diff(P[l], axis=0), axis=1).min() for l in range(nl))*1e6:.1f})')
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('dst')
    ap.add_argument('--block', action='append', required=True, help='BLOCK:NEIGHBOUR')
    ap.add_argument('--g', type=float, default=1.05)
    ap.add_argument('--blend', type=int, default=8)
    a = ap.parse_args()
    zones = read_topology(a.src)
    shutil.copyfile(a.src, a.dst)
    with h5py.File(a.dst, 'r+') as f:
        for spec in a.block:
            zn, nb = spec.split(':')
            patch(f, zones, zn, nb, a.g, a.blend, print)
    print('wrote', a.dst)


if __name__ == '__main__':
    main()
