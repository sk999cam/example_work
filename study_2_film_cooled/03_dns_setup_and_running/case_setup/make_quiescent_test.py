#!/usr/bin/env python3
"""Quiescent-preservation test (plan L1a) from a deck written by make_dns_case.py.

Everything starts at rest at uniform p0, T0 and every boundary target is made
consistent with rest: inlet profile u = 0 at p0/T0, freestream U = 0, exit
pressure p0, coolant reservoir at p0/T0. Any flow that appears comes from the
discretisation (metrics, interfaces, corners, periodic seams, boundary
conditions). Grid files are linked, not copied.

    python3 make_quiescent_test.py CASE_DIR TEST_DIR [--nsteps 400] [--every 50]
    (run the solver in TEST_DIR, then)  python3 make_quiescent_test.py --report TEST_DIR

The report gives max|u| per block (hole blocks without the last 8 k planes:
the reservoir face carries the sqrt(dp) response of the stagnation inflow at
zero Mach) and, if hole-wall interface slices were written, their history.
"""
import argparse
import glob
import json
import os
import shutil

import numpy as np


def make(a):
    os.makedirs(a.test, exist_ok=True)
    for g in glob.glob(os.path.join(a.case, 'grid_*')):
        dst = os.path.join(a.test, os.path.basename(g))
        if not os.path.exists(dst):
            os.symlink(os.path.abspath(g), dst)
    for f in ('tip_topology.txt', 'probe.txt', 'case_info.json'):
        shutil.copy(os.path.join(a.case, f), a.test)
    L = open(os.path.join(a.case, 'input_cpu.txt')).read().split('\n')
    info = json.load(open(os.path.join(a.case, 'case_info.json')))
    p0 = None
    for n, l in enumerate(L):
        t = l.split()
        if len(t) == 12:                           # inlet line
            p0 = t[1]
            t[2] = p0
            L[n] = ' '.join(t)
        elif len(t) == 5 and n + 1 < len(L) and len(L[n + 1].split()) == 7:   # nsteps line
            L[n] = f'{a.nsteps} {a.nsteps} 1000000000 0 0'
        elif len(t) == 7 and t[-1] == '1' and n > 0 and len(L[n - 1].split()) == 5:  # cfl line
            t[3] = str(a.ifsat) if a.ifsat is not None else t[3]
            L[n] = ' '.join(t)
    # last non-empty line: coolant
    last = max(n for n, l in enumerate(L) if l.strip())
    toin = [l.split() for l in L if len(l.split()) == 12][0][0]
    L[last] = f'{p0} {toin} 0.0 20 1'
    open(os.path.join(a.test, 'input_cpu.txt'), 'w').write('\n'.join(L))
    open(os.path.join(a.test, 'freestream.txt'), 'w').write(f'2\n-10.0 0.0 {p0}\n10.0 0.0 {p0}\n')
    open(os.path.join(a.test, 'inlet_bl.txt'), 'w').write(f'2\n0.0 0.0 {toin} {p0}\n1.0 0.0 {toin} {p0}\n')
    # interface slices: every hole block's hole-wall face (its k <= ktip part is the collar interface)
    sl = []
    for b in info['blocks']:
        for fc, e in b['faces'].items():
            if isinstance(e, dict) and e['wall_below']:
                d, idx = ('i', 1) if fc == 'im' else ('j', 1)
                sl.append(f'{b["n"]} {d} {idx} {a.every} wall_if_{b["n"]:02d}')
    open(os.path.join(a.test, 'slices.txt'), 'w').write(f'{len(sl)}\n' + ''.join(s + '\n' for s in sl))
    shutil.copy(os.path.join(a.case, 'submit.sh'), a.test)
    print(f'quiescent test in {a.test}: {a.nsteps} steps, {len(sl)} interface slices; run submit.sh there')


def report(test):
    info = json.load(open(os.path.join(test, 'case_info.json')))
    s = open(os.path.join(test, 'restart_latest.txt')).read().strip()
    rows = []
    for b in info['blocks']:
        f = np.fromfile(os.path.join(test, f'flo2_{b["n"]}.{s}')).reshape(-1, 5)
        n = np.fromfile(os.path.join(test, f'nod2_{b["n"]}.{s}'), dtype='<i4').reshape(-1, 3)
        u = np.sqrt(f[:, 1] ** 2 + f[:, 2] ** 2 + f[:, 3] ** 2) / f[:, 0]
        if b['hole']:
            u = u[n[:, 2] <= b['nk'] - 8]
        rows.append((u.max(), b['zone'], b['n']))
    for v, z, n in sorted(rows)[::-1][:6]:
        print(f'  block {n:2d} {z:12s} max|u| {v:.2e} m/s')
    ktip = info['ktip']
    for p in sorted(glob.glob(os.path.join(test, 'slice_wall_if_*.bin'))):
        n = int(p.split('_')[-1].split('.')[0])
        b = next(x for x in info['blocks'] if x['n'] == n)
        na = b['nj'] if open(os.path.join(test, 'slices.txt')).read().find(f'{n} i 1') >= 0 else b['ni']
        r = np.fromfile(p).reshape(-1, b['nk'], na, 5)
        u = np.sqrt(r[..., 1] ** 2 + r[..., 2] ** 2 + r[..., 3] ** 2) / r[..., 0]
        hist = [u[m, :ktip].max() for m in range(len(u))]
        rate = (hist[-1] / hist[-2]) if len(hist) > 1 and hist[-2] > 0 else float('nan')
        print(f'  {os.path.basename(p)} ({b["zone"]}): ' + ' '.join(f'{h:.1e}' for h in hist)
              + f'   last ratio x{rate:.2f}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('case', nargs='?')
    ap.add_argument('test')
    ap.add_argument('--nsteps', type=int, default=400)
    ap.add_argument('--every', type=int, default=50)
    ap.add_argument('--ifsat', type=int, default=None)
    ap.add_argument('--report', action='store_true')
    a = ap.parse_args()
    report(a.test) if a.report else make(a)
