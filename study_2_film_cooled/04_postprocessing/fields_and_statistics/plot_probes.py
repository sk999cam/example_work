#!/usr/bin/env python3
"""Probe time histories of a 4DNS run (the 'probes' sampler, every 10 steps), all jobs.

usage: python3 plot_probes.py RUN [--out DIR] [--last TUD]

RUN holds samplers.txt, samp_probes.bin/.time, samp_points_probes.bin and tke_inputs.json (the
probe labels). Writes into DIR (default RUN/pictures_probes):
  R01_probe_history.png   u and T against t U/D for the hole, the jet exit, the wake and the
                          upstream BL; dashed lines mark the job starts (step counter reset)
and prints mean and rms of u and T over the last TUD (default 2) D/U for the key probes.
"""
import argparse, json, os, sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tke_io import read_sampler  # noqa: E402

D = 0.00775
U_INF = 86.2812
GROUPS = [('hole centre, s = -5 .. -1.25 D', ['hole s-5 c', 'hole s-3.75 c', 'hole s-2.5 c', 'hole s-1.25 c']),
          ('hole s = -1.25 D, across the section', ['hole s-1.25 y+', 'hole s-1.25 y-', 'hole s-1.25 n+',
                                                    'hole s-1.25 n-']),
          ('jet x/D = 1', ['jet x1 z0.1', 'jet x1 z0.25', 'jet x1 z0.5', 'jet x1 z1']),
          ('wake y/D = 0, z/D = 0.25', ['wake x3 y0 z0.25', 'wake x5 y0 z0.25', 'wake x10 y0 z0.25',
                                        'wake x20 y0 z0.25']),
          ('upstream BL x/D = -2.3, freestream', ['bl x-2.3 z0.05', 'bl x-2.3 z0.2', 'bl x-2.3 z0.7', 'fs x0'])]
KEY = ['hole s-5 c', 'hole s-1.25 c', 'hole s-1.25 n+', 'jet x1 z0.25', 'jet x1 z0.5', 'wake x5 y0 z0.25',
       'wake x10 y0 z0.25', 'wake x20 y0 z0.25', 'bl x-2.3 z0.05', 'bl x-2.3 z0.2']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run')
    ap.add_argument('--out')
    ap.add_argument('--last', type=float, default=2.0)
    a = ap.parse_args()
    out = a.out or os.path.join(a.run, 'pictures_probes')
    os.makedirs(out, exist_ok=True)
    t, st, Q = read_sampler(a.run, 'probes')
    lab = json.load(open(os.path.join(a.run, 'tke_inputs.json')))['samplers']['probes']['labels']
    L = {l: i for i, l in enumerate(lab)}
    tU = t * U_INF / D
    starts = tU[1:][np.diff(st) < 0]             # the step counter restarts with every job

    fig, ax = plt.subplots(len(GROUPS), 2, figsize=(14, 3 * len(GROUPS)), sharex=True)
    for r, (ttl, ls) in enumerate(GROUPS):
        for l in ls:
            p = L[l]
            ax[r, 0].plot(tU, Q[:, p, 1], lw=0.5, label=l)
            ax[r, 1].plot(tU, Q[:, p, 4], lw=0.5, label=l)
        ax[r, 0].set_ylabel('u (m/s)'); ax[r, 1].set_ylabel('T (K)')
        for c in range(2):
            ax[r, c].set_title(ttl, fontsize=9)
            for s in starts:
                ax[r, c].axvline(s, color='k', ls='--', lw=0.7)
        ax[r, 1].legend(fontsize=7, loc='best')
    for x in ax[-1]:
        x.set_xlabel('t U/D')
    fig.suptitle(f'{os.path.basename(os.path.abspath(a.run))} probes (every 10 steps; dashed: job starts)')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'R01_probe_history.png'), dpi=120)
    plt.close(fig)

    m = tU > tU[-1] - a.last
    print(f'{len(t)} records, t U/D {tU[0]:.2f}-{tU[-1]:.2f}, job starts at t U/D '
          + ', '.join(f'{s:.2f}' for s in starts))
    print(f'last {a.last} D/U:')
    print(f'  {"probe":22s} {"u mean":>7s} {"u rms":>6s} {"T mean":>7s} {"T rms":>6s}')
    for l in KEY:
        p = L[l]
        print(f'  {l:22s} {Q[m, p, 1].mean():7.1f} {Q[m, p, 1].std():6.2f} {Q[m, p, 4].mean():7.1f} '
              f'{Q[m, p, 4].std():6.2f}')
    print('wrote', os.path.join(out, 'R01_probe_history.png'))


if __name__ == '__main__':
    main()
