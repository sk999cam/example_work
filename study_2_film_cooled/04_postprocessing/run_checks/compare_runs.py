#!/usr/bin/env python3
"""Compare the flow fields of two 4DNS runs of the same case (e.g. old and new solver binaries).

usage: python3 compare_runs.py RUN_A RUN_B [--set S] [--out DIR]

Each RUN dir holds case_info.json, input_cpu.txt, grid_<n> and a restart set (default: the one
named in its restart_latest.txt). Reported:
  - whether the restart files are byte-identical (flo2_<n>.S);
  - per variable (rho, u, v, w, T, p) the max and rms of |B - A| over every grid point, scaled by
    rho_inf, U_inf, (T0_fs - T0_cool), and q_inf = rho_inf U_inf^2 / 2, with where the max is;
  - the monitor_dns.dat histories (mass flows in, coolant, out) over the steps both runs have;
  - pictures on the centre plane y = 0: T of A, T of B, B - A for T and u (DIR, default RUN_B/compare).
"""
import argparse
import filecmp
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_field as pf  # noqa: E402
from plot_field import D, Sampler, deck_gas, derived, load, plane_y0, show  # noqa: E402

pf.LABEL['du'] = 'Δu (m/s)'
pf.CMAP['du'] = 'RdBu_r'


def monitor(run):
    f = os.path.join(run, 'monitor_dns.dat')
    return np.loadtxt(f, ndmin=2) if os.path.exists(f) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_a')
    ap.add_argument('run_b')
    ap.add_argument('--set', default=None)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    sets = [a.set or open(os.path.join(r, 'restart_latest.txt')).read().strip() for r in (a.run_a, a.run_b)]
    out = a.out or os.path.join(a.run_b, 'compare')
    os.makedirs(out, exist_ok=True)
    gam, cp, *_ = deck_gas(a.run_a)

    info, A = load(a.run_a, sets[0])
    _, B = load(a.run_b, sets[1])
    times = [float(open(os.path.join(r, f'time_{s}.txt')).readline()) for r, s in zip((a.run_a, a.run_b), sets)]
    print(f'A: {a.run_a} set {sets[0]}, t = {times[0]:.9e} s')
    print(f'B: {a.run_b} set {sets[1]}, t = {times[1]:.9e} s')

    same = [filecmp.cmp(os.path.join(a.run_a, f"flo2_{d['b']['n']}.{sets[0]}"),
                        os.path.join(a.run_b, f"flo2_{d['b']['n']}.{sets[1]}"), shallow=False) for d in A]
    print(f'restart files byte-identical: {sum(same)} of {len(same)} blocks')

    fa = [derived(d['q'], gam, cp) for d in A]
    fb = [derived(d['q'], gam, cp) for d in B]
    for d, f in zip(A, fa):
        f['rho'] = d['q'][..., 0]
    for d, f in zip(B, fb):
        f['rho'] = d['q'][..., 0]
    # U_inf, rho_inf: the 99th percentile of u and the matching density on the whole field of A
    u_all = np.concatenate([f['u'].ravel() for f in fa])
    U_inf = float(np.percentile(u_all, 99.0))
    rho_inf = float(np.median(np.concatenate([f['rho'].ravel() for f in fa])))
    q_inf = 0.5 * rho_inf * U_inf ** 2
    scale = dict(rho=rho_inf, u=U_inf, v=U_inf, w=U_inf, T=300.0 - 199.02, p=q_inf)
    print(f'scales: rho_inf {rho_inf:.4f} kg/m3, U_inf {U_inf:.2f} m/s, dT0 {scale["T"]:.2f} K, '
          f'q_inf {q_inf:.1f} Pa')

    print(f'{"var":>4} {"max|B-A|":>12} {"/scale":>10} {"rms":>12} {"/scale":>10}  at (block, i, j, k)   x/D, y/D, z/D')
    rows = []
    for v in ('rho', 'u', 'v', 'w', 'T', 'p'):
        mx, at, s2, n = -1.0, None, 0.0, 0
        for d, ra, rb in zip(A, fa, fb):
            dd = np.abs(rb[v] - ra[v])
            s2 += float((dd ** 2).sum())
            n += dd.size
            m = float(dd.max())
            if m > mx:
                kk, jj, ii = np.unravel_index(np.argmax(dd), dd.shape)
                mx, at = m, (d['b']['n'], ii + 1, jj + 1, kk + 1, d['g'][kk, jj, ii] / D)
        rms = np.sqrt(s2 / n)
        rows.append((v, mx, rms))
        print(f'{v:>4} {mx:12.4e} {mx / scale[v]:10.3e} {rms:12.4e} {rms / scale[v]:10.3e}  '
              f'({at[0]}, {at[1]}, {at[2]}, {at[3]})  {at[4][0]:6.2f} {at[4][1]:6.2f} {at[4][2]:6.2f}')

    ma, mb = monitor(a.run_a), monitor(a.run_b)
    if ma is not None and mb is not None:
        common = np.intersect1d(ma[:, 0], mb[:, 0])
        ia = np.isin(ma[:, 0], common)
        ib = np.isin(mb[:, 0], common)
        print(f'monitor_dns.dat: {len(common)} common rows (steps {int(common.min())}-{int(common.max())})')
        for c, name in ((3, 'mdot_in'), (4, 'mdot_cool'), (5, 'mdot_out'), (6, 'imbalance')):
            xa, xb = ma[ia, c], mb[ib, c]
            print(f'  {name:>10}: A last {xa[-1]: .8e}  B last {xb[-1]: .8e}  max|B-A| {np.abs(xb - xa).max():.3e}'
                  f'  (max|A| {np.abs(xa).max():.3e})')

    # pictures on y = 0
    for d, f in zip(A, fa):
        d['f'] = {'T': f['T'], 'u': f['u']}
    for d, f, g in zip(A, fa, fb):
        d['f']['dT'] = g['T'] - f['T']
        d['f']['du'] = g['u'] - f['u']
        d['f']['TB'] = g['T']
    sm = Sampler(A, ['T', 'TB', 'dT', 'du'])
    X, Z, r = plane_y0(sm, ['T', 'TB', 'dT', 'du'], -3 * D, 12 * D, -2 * D, 3 * D, n=1200)
    fig, axs = plt.subplots(4, 1, figsize=(11, 12))
    show(axs[0], X, Z, r['T'], 'T', f'T, A ({os.path.basename(a.run_a)})')
    show(axs[1], X, Z, r['TB'], 'T', f'T, B ({os.path.basename(a.run_b)})')
    show(axs[2], X, Z, r['dT'], 'dT', 'T(B) - T(A)')
    show(axs[3], X, Z, r['du'], 'du', 'u(B) - u(A)')
    for ax in axs:
        ax.set_ylabel('z/D')
    axs[-1].set_xlabel('x/D')
    fig.suptitle(f'centre plane y = 0, t = {times[1]:.4e} s', fontsize=9)
    fn = os.path.join(out, 'compare_y0.png')
    fig.savefig(fn, dpi=130, bbox_inches='tight')
    print('wrote', fn)


if __name__ == '__main__':
    main()
