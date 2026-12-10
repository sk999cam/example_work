#!/usr/bin/env python3
"""Delta/eta per resolution region (methods 2.3, Table 2 and Fig. 3), point by point from the coordinates.

usage:
  python3 resolution_regions.py RUN (--set S | --batch N) [--case C] [--out DIR]

The regions fill the domain (buffers excluded) and do not overlap. In D, with x = 0 at the centreline breakout:
  hole blocks below the plate (k >= ktip):
    exit      z >= -0.5
    diffuser  z < -0.5 and s >= -3.5   (s = x cos(30) + z sin(30), along the axis from the breakout)
    metering  s < -3.5
  above the plate:
    exit       hole blocks (the columns over the breakout face; vertical), 0 <= z <= 0.5
    freestream z >= 4
    approach   x < -1.00       (leading edge of the breakout on the centre plane)
    jet        -1.00 <= x < 2.36 (trailing edge)
    near_wake  2.36 <= x < XB
    far_wake   XB <= x <= X_OUT, XB = 10.2529, the face between col-dom-10/11/12 and col-dom-13/14/15
               (a plane x = const on every mesh of the family)
  x > X_OUT = 20 is left out of every region and of the domain row: the paper stops at x/D 20, and x/D 20-25 is a
  buffer, not reported (owner 2026-11-26).
Delta = |J|^(1/3), eta = (nu^3/eps_m)^(1/4), eps from tke_budget.budget_block, as in length_scales.py;
points with eps <= 0 are left out, the inlet and exit buffers (tau = 0) are excluded.
-> resolution_regions.txt: volume, volume-weighted mean (max) of Delta/eta, % of volume with Delta/eta > 1, 2, 3,
   volume-weighted mean eta (um), per region and for the whole domain.
"""
import argparse, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tke_io import load_case, grid, read_stat3  # noqa: E402

D = 0.00775
CA, SA = np.cos(np.radians(30.0)), np.sin(np.radians(30.0))
X_LE, X_TE, XB, X_OUT = -1.00, 2.36, 10.2529, 20.0
H_EXIT, Z_FS, S_MD = 0.5, 4.0, -3.5
NAMES = ['metering', 'diffuser', 'exit', 'approach', 'jet', 'near_wake', 'far_wake', 'freestream']


def labels(X, hole, kp):
    """Region index (into NAMES) of every point of a block, X (nk, nj, ni, 3) in m."""
    x, z = X[..., 0] / D, X[..., 2] / D
    lab = np.full(x.shape, -1, np.int8)
    above = np.zeros(x.shape, bool)
    above[:kp] = True                                   # k = 1 is the top; k = ktip the plate plane
    if not hole:
        above[:] = True
    lab[above] = np.select([z[above] >= Z_FS, x[above] < X_LE, x[above] < X_TE, x[above] < XB],
                           [7, 3, 4, 5], 6)
    if hole:
        ex = above & (z <= H_EXIT)
        lab[ex] = 2
        below = ~above
        s = x * CA + z * SA
        lab[below] = np.select([z[below] >= -H_EXIT, s[below] >= S_MD], [2, 1], 0)
    lab[above & (x > X_OUT)] = -2                       # beyond the paper domain
    return lab


def main():
    from tke_budget import budget_block
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run')
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--set', choices=['A', 'B'])
    g.add_argument('--batch', type=int)
    ap.add_argument('--case')
    ap.add_argument('--out')
    a = ap.parse_args()
    case = a.case or a.run
    label = f'set{a.set}' if a.set else f'b{a.batch:03d}'
    out = a.out or os.path.join(a.run, f'resolution_{label}')
    os.makedirs(out, exist_ok=True)
    info, blocks = load_case(case)
    kp = info['ktip'] - 1
    reg = NAMES + ['domain']
    acc = {r: dict(V=0.0, de=0.0, eta=0.0, mx=0.0, v1=0.0, v2=0.0, v3=0.0, n=0) for r in reg}
    nbad = npts = 0
    t0 = time.time()
    for nb, b in blocks.items():
        S, meta = read_stat3(a.run, b, f'.{a.set}' if a.set else f'_b{a.batch:03d}')
        X = grid(case, b)
        f = budget_block(S, meta['mean_time'], X)
        del S
        r = f['rho']
        em = np.maximum(f['eps'], 1e-30) / r
        eta = ((f['mu'] / r) ** 3 / em) ** 0.25
        de = f['dV'] ** (1.0 / 3.0) / eta
        lab = labels(X, b['hole'], kp)
        keep = ~f['buf'] & (lab != -2)
        ok = (f['eps'] > 0) & keep
        nbad += int(((~(f['eps'] > 0)) & keep).sum())
        npts += int(keep.sum())
        dV = np.where(ok, f['dV'], 0.0)
        assert (lab[keep] >= 0).all(), f'unlabelled points in block {nb}'
        del f, X
        for i, rn in enumerate(reg):
            m = ok if rn == 'domain' else ok & (lab == i)
            if not m.any():
                continue
            v, d, e = dV[m], de[m], eta[m]
            A = acc[rn]
            A['V'] += v.sum(); A['de'] += (d * v).sum(); A['eta'] += (e * v).sum(); A['mx'] = max(A['mx'], d.max())
            A['v1'] += v[d > 1].sum(); A['v2'] += v[d > 2].sum(); A['v3'] += v[d > 3].sum(); A['n'] += int(m.sum())
        print(f'  block {nb:2d} {b["zone"]:12s} done, {time.time() - t0:.0f} s', flush=True)
    Vd = acc['domain']['V']
    with open(os.path.join(out, 'resolution_regions.txt'), 'w') as fh:
        fh.write(f'# resolution_regions.py {a.run} {label}; bounds in the docstring; buffers and x/D > {X_OUT:g} '
                 f'excluded\n')
        fh.write(f'# points with eps <= 0 (left out): {nbad} of {npts}\n')
        fh.write(f'{"region":11s} {"points":>10s} {"vol %":>6s} {"De/eta mean":>11s} {"(max)":>7s} '
                 f'{">1 %":>6s} {">2 %":>6s} {">3 %":>6s} {"eta um":>7s}\n')
        for rn in reg:
            A = acc[rn]
            V = A['V'] or 1.0
            fh.write(f'{rn:11s} {A["n"]:10d} {100 * A["V"] / Vd:6.2f} {A["de"] / V:11.3f} {A["mx"]:7.2f} '
                     f'{100 * A["v1"] / V:6.1f} {100 * A["v2"] / V:6.1f} {100 * A["v3"] / V:6.1f} '
                     f'{1e6 * A["eta"] / V:7.1f}\n')
    print(open(os.path.join(out, 'resolution_regions.txt')).read())


if __name__ == '__main__':
    main()
