#!/usr/bin/env python3
"""3-D snapshot slabs at x/D stations for a cross-plane KHMH (volumes.txt for 4dns_cpu_eff_tke.f90).

    python3 make_slabs.py CASE --out FILE [--x0 0] [--x1 20] [--dx 1] [--half 4] [--h 5]
                          [--interval 1042] [--t-start 0] [--name slabs]

At every station x/D = x0, x0 + dx, ..., x1: the grid planes i of each block that the plane
x = station crosses (between z = 0 .. h D, or the whole hole depth in the hole blocks), plus `half`
planes either side. That is enough for the solver's derivative stencils and the x-derivatives
of the KHMH terms at the station; the separations r are then in the cross-plane (r_y, r_z) only.
Around the hole the grid lines are curved, so a station takes most of those blocks.
The i ranges of all stations are merged per block into contiguous index boxes (no point twice),
written as ONE volume: vol_<name>_<n>.bin per snapshot (boxes in order), vol_<name>.xyz once.
Also writes FILE.json: the boxes and, per station, the blocks and i ranges it covers.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_tke_inputs as m  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('case')
    ap.add_argument('--out', required=True)
    ap.add_argument('--x0', type=float, default=0.0)
    ap.add_argument('--x1', type=float, default=20.0)
    ap.add_argument('--dx', type=float, default=1.0)
    ap.add_argument('--half', type=int, default=4)
    ap.add_argument('--h', type=float, default=5.0)
    ap.add_argument('--interval', type=int, default=1042)
    ap.add_argument('--t-start', type=float, default=0.0)
    ap.add_argument('--name', default='slabs')
    a = ap.parse_args()
    info, blocks = m.load_case(a.case)
    ktip = info['ktip']
    stations = np.round(np.arange(a.x0, a.x1 + 1e-9, a.dx), 6)
    sel, per = {}, {}
    for b in blocks:
        G = m.grid(a.case, b) / m.D
        zc = G[:, 0, 0, 2] if not b['hole'] else G[:ktip, 0, 0, 2]
        kh = int(np.nonzero(zc <= a.h + 1e-9)[0].min())          # k = 0 is the top
        x = G[kh:, :, :, 0]
        xlo, xhi = x.min(axis=(0, 1)), x.max(axis=(0, 1))         # x range of each i plane
        for xs in stations:
            if not (x.min() <= xs <= x.max()):
                continue
            ii = np.nonzero((xlo <= xs) & (xhi >= xs))[0]
            if not len(ii):
                ii = [int(np.abs(0.5 * (xlo + xhi) - xs).argmin())]
            i0, i1 = max(0, min(ii) - a.half), min(b['ni'] - 1, max(ii) + a.half)
            sel.setdefault(b['n'], [kh, set()])[1].update(range(i0, i1 + 1))
            per.setdefault(f'{xs:g}', []).append([int(b['n']), int(i0) + 1, int(i1) + 1])
    boxes, npts = [], 0
    for nb in sorted(sel):
        kh, s = sel[nb]
        b = next(bb for bb in blocks if bb['n'] == nb)
        ii = sorted(s)
        runs, start = [], ii[0]
        for p, q in zip(ii, ii[1:] + [None]):
            if q != p + 1:
                runs.append((start, p))
                start = q
        for i0, i1 in runs:
            bx = (nb, i0 + 1, i1 + 1, 1, b['nj'], kh + 1, b['nk'])
            boxes.append(bx)
            npts += (i1 - i0 + 1) * b['nj'] * (b['nk'] - kh)
    with open(a.out, 'w') as fh:
        fh.write('1\n')
        fh.write(f'{a.name} {a.interval} {a.t_start:.10e} {len(boxes)}\n')
        for bx in boxes:
            fh.write(' '.join(str(v) for v in bx) + '\n')
    json.dump({'name': a.name, 'stations_xD': [float(s) for s in stations], 'half': a.half, 'h_D': a.h,
               'interval': a.interval, 'points': int(npts), 'boxes': [list(map(int, bx)) for bx in boxes],
               'station_ranges': per}, open(a.out + '.json', 'w'), indent=1)
    print(f'{len(stations)} stations x/D {stations[0]:g}..{stations[-1]:g}: {len(boxes)} boxes, {npts:,} points, '
          f'{npts * 20 / 1e9:.3f} GB per snapshot')


if __name__ == '__main__':
    main()
