"""STAR-CCM+ RANS solution -> 4DNS initial field (restart files), on the same mesh.

usage: python3 rans_to_dns.py CASE_DIR VERTICES.csv [--out DIR]

CASE_DIR is a make_dns_case.py deck (grid_<n>, case_info.json, input_cpu.txt); VERTICES.csv is
written by starccm/macros/ExportVertices.java from a sim on the same CGNS mesh: absolute pressure,
temperature and velocity at every mesh vertex. The 4DNS grid points are those vertices, so each
point takes the value of the STAR vertex at the same position (nearest neighbour; the match
distance is checked, no interpolation). Shared points of neighbouring blocks get the same value.

Writes, per block, block-natural restart files (read by read_restart_direct, layout B):
  flo2_<n>  (nk, nj, ni, 5) float64: rho, rho u, rho v, rho w, Et = p/(gam-1) + rho |u|^2 / 2
  nod2_<n>  (nk, nj, ni, 3) int32:   i, j, k (1-based)
and time.txt (time 0, counters 0, nturb 2 as a cold start; no dt line, so dt is derived as for a
cold start). rho comes from p and T with the DNS gas constants (cp 1005, gamma 1.4, as the deck),
so the field satisfies the DNS equation of state. input_cpu.txt must have irestart = 1
(make_dns_case.py --irestart 1). No restart_latest.txt: the solver reads the legacy names.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pyarrow.csv as pacsv
from scipy.spatial import cKDTree

CP, GAM = 1005.0, 1.4
RG = CP * (GAM - 1) / GAM


def column(names, key):
    hits = [n for n in names if n.startswith(key)]
    if len(hits) != 1:
        sys.exit(f'rans_to_dns: column "{key}" not found once in {names}')
    return hits[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('case')
    ap.add_argument('csv')
    ap.add_argument('--out', help='output directory (default: the case directory)')
    ap.add_argument('--tol', type=float, default=1e-9, help='max vertex match distance (m)')
    a = ap.parse_args()
    out = a.out or a.case
    os.makedirs(out, exist_ok=True)
    t0 = time.time()

    info = json.load(open(os.path.join(a.case, 'case_info.json')))
    tab = pacsv.read_csv(a.csv)
    names = tab.column_names
    cols = [column(names, k) for k in ('Absolute Pressure', 'Temperature', 'Velocity[i]', 'Velocity[j]',
                                       'Velocity[k]', 'X', 'Y', 'Z')]
    p, T, u, v, w, X, Y, Z = (tab.column(c).to_numpy().astype(np.float64) for c in cols)
    del tab
    print(f'{os.path.basename(a.csv)}: {len(p):,} vertices [{time.time() - t0:.0f}s]')
    for nm, q in (('p', p), ('T', T), ('u', u), ('v', v), ('w', w)):
        if not np.all(np.isfinite(q)):
            sys.exit(f'rans_to_dns: non-finite {nm} in the CSV')
    tree = cKDTree(np.column_stack([X, Y, Z]))
    print(f'k-d tree built [{time.time() - t0:.0f}s]')

    worst, total = 0.0, 0
    print(f'{"block":>5} {"zone":11s} {"points":>10} {"match max m":>12} {"T min":>7} {"T max":>7} '
          f'{"p min":>9} {"p max":>9} {"|u| max":>8}')
    for b in sorted(info['blocks'], key=lambda d: d['n']):
        n, ni, nj, nk = b['n'], b['ni'], b['nj'], b['nk']
        g = np.fromfile(os.path.join(a.case, f'grid_{n}'), '<f8').reshape(nk, nj, ni, 3)
        d, idx = tree.query(g.reshape(-1, 3), workers=-1)
        dmax = float(d.max())
        worst = max(worst, dmax)
        if dmax > a.tol:
            sys.exit(f'rans_to_dns: block {n} ({b["zone"]}): a grid point is {dmax:.3e} m from the nearest '
                     f'STAR vertex (tol {a.tol:g}); is the sim on the same mesh as the deck?')
        pb, Tb, ub, vb, wb = p[idx], T[idx], u[idx], v[idx], w[idx]
        ro = pb / (RG * Tb)
        q = np.empty((nk * nj * ni, 5))
        q[:, 0] = ro
        q[:, 1] = ro * ub
        q[:, 2] = ro * vb
        q[:, 3] = ro * wb
        q[:, 4] = pb / (GAM - 1) + 0.5 * ro * (ub * ub + vb * vb + wb * wb)
        q.astype('<f8').tofile(os.path.join(out, f'flo2_{n}'))
        K, J, I = np.meshgrid(np.arange(1, nk + 1), np.arange(1, nj + 1), np.arange(1, ni + 1), indexing='ij')
        np.stack([I, J, K], -1).astype('<i4').tofile(os.path.join(out, f'nod2_{n}'))
        total += nk * nj * ni
        print(f'{n:5d} {b["zone"]:11s} {nk * nj * ni:10,d} {dmax:12.2e} {Tb.min():7.1f} {Tb.max():7.1f} '
              f'{pb.min():9.0f} {pb.max():9.0f} {np.sqrt(ub * ub + vb * vb + wb * wb).max():8.1f}')

    open(os.path.join(out, 'time.txt'), 'w').write('0.0\n0\n0\n2\n0\n0\n')
    stale = os.path.join(out, 'restart_latest.txt')
    if os.path.exists(stale):
        os.remove(stale)
        print('removed restart_latest.txt (the solver now reads flo2_<n>, nod2_<n>, time.txt)')
    print(f'{total:,} points written to {out}, worst match {worst:.2e} m [{time.time() - t0:.0f}s]')
    print('check input_cpu.txt has irestart = 1 (make_dns_case.py --irestart 1)')


if __name__ == '__main__':
    main()
