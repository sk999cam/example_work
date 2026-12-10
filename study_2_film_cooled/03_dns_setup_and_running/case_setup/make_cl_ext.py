#!/usr/bin/env python3
"""Extra centreline sampler cl_ext: the parts of the y = 0 plane that cl does not cover.

    python3 make_cl_ext.py CASE [--out DIR] [--interval 521]

cl covers x/D -3..25, z/D 0..3 (zprof). The combined plane is one structured grid:
  x/D -6..25 step 0.02 (cl's x values plus -6..-3.02);
  z/D -3.5..-0.02 step 0.02 (inside the hole), cl's zprof 0..3, then 3.02..5 step 0.02.
cl_ext is every grid point outside cl's rectangle (x >= -3 and 0 <= z <= 3) that lies in the
fluid: the hole interior and the strip z/D 3..5, plus x/D -6..-3. Points in solids are dropped.
Writes samp_points_cl_ext.bin (as make_tke_inputs.py) and cl_ext_grid.npz (x/D, z/D of the full
grid and the flat grid index of every cl and cl_ext point, for plot_cl_movie.py --ext). Prints
the samplers.txt line; add it and raise the count on line 1.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_tke_inputs as m  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('case')
    ap.add_argument('--out')
    ap.add_argument('--interval', type=int, default=521)
    a = ap.parse_args()
    out = a.out or a.case
    x = np.round(np.arange(-6.0, 25.0 + 1e-9, 0.02), 10)
    zc = m.zprof()
    zh = np.round(np.arange(-3.5, -0.02 + 1e-9, 0.02), 10)
    zt = np.round(np.arange(3.02, 5.0 + 1e-9, 0.02), 10)
    z = np.concatenate([zh, zc, zt])
    X, Z = np.meshgrid(x, z, indexing='ij')
    in_cl = (X >= -3.0 - 1e-9) & (Z >= 0) & (Z <= 3.0 + 1e-9)
    # cl's own points in this grid: x/D -3..25 by 0.02 (1401), z = zprof (195), z fastest
    icl = np.flatnonzero(in_cl.ravel())
    assert len(icl) == 1401 * 195
    cand = np.flatnonzero(~in_cl.ravel())
    P = np.stack([X.ravel()[cand], np.zeros(len(cand)), Z.ravel()[cand]], -1)

    info, blocks = m.load_case(a.case)
    blk, ijk, w, best = m.locate_points(a.case, blocks, P * m.D, info['span'])
    ok = blk > 0
    pf = 'samp_points_cl_ext.bin'
    m.write_points(os.path.join(out, pf), blk[ok], ijk[ok], w[ok])
    np.savez(os.path.join(out, 'cl_ext_grid.npz'), x=x, z=z, icl=icl, iext=cand[ok])
    zz = P[ok, 2]
    print(f'{len(cand)} candidates, {ok.sum()} in the fluid: {(zz < 0).sum()} in the hole, '
          f'{(zz > 3).sum()} above z/D 3, {((zz >= 0) & (zz <= 3)).sum()} at x/D -6..-3')
    print(f'{ok.sum() * 20 / 1e6:.2f} MB per record (float32); samplers.txt line:')
    print(f'cl_ext {a.interval} 4 {pf}')


if __name__ == '__main__':
    main()
