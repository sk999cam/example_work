#!/usr/bin/env python3
"""Extra cross-plane samplers x4_ext, x10_ext: the band z/D 3..5 above the x4 / x10 planes.

    python3 make_x_ext.py CASE [--out DIR] [--interval 521] [--names x4 x10]

x4 / x10 cover the full pitch (y/D -3..3 step 0.02, 301) and z/D 0..3 (zprof, 195). <name>_ext adds
z/D 3.02..5 step 0.02 over the same y, so the two make one grid y x (zprof + 3.02..5). Points are
located as make_tke_inputs.py does (y folded into the span). Writes samp_points_<name>_ext.bin and
<name>_ext_grid.npz (a = y/D, b = z/D of the combined grid, ibase / iext = flat combined-grid index of
every base / ext point, for plot_samp_movie.py). Prints the samplers.txt lines.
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
    ap.add_argument('--names', nargs='+', default=['x4', 'x10'])
    a = ap.parse_args()
    out = a.out or a.case
    info, blocks = m.load_case(a.case)
    span = info['span']
    ymin = min(float(m.grid(a.case, b)[..., 1].min()) for b in blocks if not b['hole'])
    lines = []
    for name in a.names:
        Pb, shp = m.plane(name, 0.02, span / m.D)
        Pb = Pb.reshape(*shp, 3)
        y, zb = Pb[:, 0, 1], Pb[0, :, 2]
        zt = np.round(np.arange(3.02, 5.0 + 1e-9, 0.02), 10)
        z = np.concatenate([zb, zt])
        ny, nz = len(y), len(z)
        ibase = (np.arange(ny)[:, None] * nz + np.arange(len(zb))[None, :]).ravel()
        Y, Z = np.meshgrid(y, zt, indexing='ij')
        P = np.stack([np.full(Y.size, float(name[1:])), Y.ravel(), Z.ravel()], -1)
        cand = (np.arange(ny)[:, None] * nz + len(zb) + np.arange(len(zt))[None, :]).ravel()
        Pm = P * m.D
        Pm[:, 1] = ymin + np.mod(Pm[:, 1] - ymin, span)
        blk, ijk, w, best = m.locate_points(a.case, blocks, Pm, span)
        ok = blk > 0
        pf = f'samp_points_{name}_ext.bin'
        m.write_points(os.path.join(out, pf), blk[ok], ijk[ok], w[ok])
        np.savez(os.path.join(out, f'{name}_ext_grid.npz'), a=y, b=z, ibase=ibase, iext=cand[ok])
        print(f'{name}_ext: {ok.sum()} of {len(P)} points located, {ok.sum() * 20 / 1e6:.2f} MB per record')
        lines.append(f'{name}_ext {a.interval} 4 {pf}')
    print('samplers.txt lines:')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
