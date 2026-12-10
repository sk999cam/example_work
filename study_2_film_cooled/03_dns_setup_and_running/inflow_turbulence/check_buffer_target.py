"""Check the inlet-buffer target of 4DNS (Taylor-shifted, solver 2026-10-15) against the box.

usage: python3 check_buffer_target.py RUN_DIR

RUN_DIR holds a run made with a test build that dumps, at its last step, the inflow-turbulence
part of the buffer target of every point (buftgt_<rank>.txt: a header 'nb js ks nturb
turb_time', then 'i j k u v w' per point, local indices). Independently of the solver, each
point's target should be the box as frozen turbulence carried at uref:
  plane position P = nturb - 1 + turb_time - (x(i, j, k) - x(1, j, k)) / lturb,
  value = aturb * (plane floor(P) + (P - floor(P)) (plane floor(P) + 1 - plane floor(P))),
planes 1-based and periodic in ilength, at the stacked inlet index of the point (as
check_inlet_dns.py). Prints the largest difference per block and per buffer index i, and the
difference from the old target (the inlet-face plane at every i) for scale.
"""
import glob
import json
import os
import sys

import numpy as np


def main():
    run = sys.argv[1]
    info = json.load(open(os.path.join(run, 'case_info.json')))
    blocks = {b['n']: b for b in info['blocks']}
    lines = open(os.path.join(run, 'input_cpu.txt')).read().split('\n')
    bc = next(t for t in (ln.split() for ln in lines) if len(t) == 12)
    aturb, lturb, ilength = float(bc[6]), float(bc[7]), int(bc[8])
    chain = info['inlet_chain']
    nk, njin = blocks[chain[0]]['nk'], info['njin']
    box = np.memmap(os.path.join(run, 'inflow_turb.dat'), '<f8', 'r').reshape(ilength, nk, njin, 3)
    off, o = {}, 0
    for n in chain:
        off[n] = o
        o += blocks[n]['nj'] - 1
    grids = {}
    worst, worst_old, npts = 0.0, 0.0, 0
    by_i = {}
    files = sorted(glob.glob(os.path.join(run, 'buftgt_*.txt')))
    if not files:
        sys.exit('no buftgt_*.txt in ' + run)
    for f in files:
        hdr = open(f).readline().split()
        nb, js, ks, nturb, tt = int(hdr[0]), int(hdr[1]), int(hdr[2]), int(hdr[3]), float(hdr[4])
        d = np.loadtxt(f, skiprows=1, ndmin=2)
        if d.size == 0:
            continue
        b = blocks[nb]
        if nb not in grids:
            grids[nb] = np.fromfile(os.path.join(run, f'grid_{nb}'), '<f8').reshape(b['nk'], b['nj'], b['ni'], 3)
        g = grids[nb]
        i = d[:, 0].astype(int)
        jg = d[:, 1].astype(int) + js - 1
        kg = d[:, 2].astype(int) + ks - 1
        x = g[kg - 1, jg - 1, i - 1, 0]
        x1 = g[kg - 1, jg - 1, 0, 0]
        P = nturb - 1 + tt - (x - x1) / lturb
        p0 = np.floor(P).astype(int)
        fr = (P - p0)[:, None]
        jd = off[nb] + jg - 1                   # 0-based stacked index
        a0 = box[(p0 - 1) % ilength, kg - 1, jd]
        a1 = box[p0 % ilength, kg - 1, jd]
        exp = aturb * (a0 + fr * (a1 - a0))
        P0 = nturb - 1 + tt                     # the old target: the inlet-face position everywhere
        q0 = int(np.floor(P0))
        old = aturb * (box[(q0 - 1) % ilength, kg - 1, jd]
                       + (P0 - q0) * (box[q0 % ilength, kg - 1, jd] - box[(q0 - 1) % ilength, kg - 1, jd]))
        err = np.abs(d[:, 3:6] - exp).max(axis=1)
        dold = np.abs(d[:, 3:6] - old).max(axis=1)
        worst = max(worst, err.max())
        worst_old = max(worst_old, dold.max())
        npts += len(d)
        for ii in np.unique(i):
            m = i == ii
            e, l = by_i.get(ii, (0.0, 0.0))
            by_i[ii] = (max(e, err[m].max()), max(l, ((x - x1) / lturb)[m].max()))
        print(f'{os.path.basename(f)}: block {nb} js {js} ks {ks}, {len(d)} points, nturb {nturb}, '
              f'turb_time {tt:.4f}: max |solver - frozen box| {err.max():.2e} m/s, '
              f'max |solver - old target| {dold.max():.2f} m/s')
    print(f'\n{npts} buffer points: max |solver - frozen box| {worst:.2e} m/s '
          f'(box u rms {aturb * box[::50, :, :, 0].std():.2f} m/s); max |solver - old target| {worst_old:.2f} m/s')
    print('  i   lag (planes)   max error (m/s)')
    for ii in sorted(by_i):
        print(f'{ii:3d}   {by_i[ii][1]:10.2f}   {by_i[ii][0]:.2e}')


if __name__ == '__main__':
    main()
