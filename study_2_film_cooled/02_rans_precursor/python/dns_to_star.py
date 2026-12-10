"""4DNS restart set -> STAR-CCM+ initial-condition table on the same mesh (URANS perturbation start).

usage: python3 dns_to_star.py DNS_CASE CELLS.csv OUT.csv [--set A|B] [--pref 76596.2]

DNS_CASE is a 4DNS deck (case_info.json, grid_<n>) with a restart set flo2_<n>.<set> + nod2_<n>.<set>
(per-rank records, as the solver writes them; dns/python/dns_to_dns.py reads them the same way).
CELLS.csv comes from starccm/macros/ExportCells.java on a sim on the same CGNS mesh: X Y Z are
the STAR cell centroids plus the model fields to keep (k, omega, intermittency).

The STAR cells are the hexes of the DNS grid. For every hex the DNS primitives at its 8 nodes
(u v w, T = p/(rho R), p = (gamma-1)(Et - rho|u|^2/2)) are averaged, and the hex is matched to
the STAR cell whose centroid is nearest the mean of its 8 nodes (checked one-to-one; the
distance is reported against the cell size). Hexes shared by two blocks do not exist (blocks
meet at faces), so the match is a bijection.

OUT.csv (STAR file table): X,Y,Z,u,v,w,T,p,k,omega,gamma, one row per STAR cell, at the STAR
centroid. p is gauge (absolute - --pref, the sim's reference pressure). k, omega and gamma are
the STAR values of CELLS.csv (the URANS model state); u v w T p are the DNS instantaneous field.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
from scipy.spatial import cKDTree

CP, GAM = 1005.0, 1.4
RG = CP * (GAM - 1) / GAM


def column(names, key):
    c = [n for n in names if n.startswith(key)]
    if len(c) != 1:
        sys.exit(f'dns_to_star: column {key!r} not found once in {names}')
    return c[0]


def block_cells(case, b, rset):
    """Cell centres (m, 3) and cell-mean primitives u v w T p (m, 5) of block b."""
    n, ni, nj, nk = b['n'], b['ni'], b['nj'], b['nk']
    G = np.fromfile(os.path.join(case, f'grid_{n}'), '<f8').reshape(nk, nj, ni, 3)
    q = np.fromfile(os.path.join(case, f'flo2_{n}.{rset}'), '<f8').reshape(-1, 5)
    idx = np.fromfile(os.path.join(case, f'nod2_{n}.{rset}'), '<i4').reshape(-1, 3) - 1
    Q = np.full((nk, nj, ni, 5), np.nan)
    Q[idx[:, 2], idx[:, 1], idx[:, 0]] = q
    if np.isnan(Q).any():
        sys.exit(f'dns_to_star: block {n}: {int(np.isnan(Q[..., 0]).sum())} nodes missing in set {rset}')
    ro = Q[..., 0]
    u, v, w = Q[..., 1] / ro, Q[..., 2] / ro, Q[..., 3] / ro
    p = (GAM - 1) * (Q[..., 4] - 0.5 * ro * (u * u + v * v + w * w))
    T = p / (ro * RG)
    P = np.stack([u, v, w, T, p], -1)

    def avg(A):
        return 0.125 * (A[:-1, :-1, :-1] + A[:-1, :-1, 1:] + A[:-1, 1:, :-1] + A[:-1, 1:, 1:]
                        + A[1:, :-1, :-1] + A[1:, :-1, 1:] + A[1:, 1:, :-1] + A[1:, 1:, 1:])
    c = avg(G).reshape(-1, 3)
    h = np.linalg.norm(G[1:, 1:, 1:] - G[:-1, :-1, :-1], axis=-1).reshape(-1)  # cell diagonal
    return c, avg(P).reshape(-1, 5), h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('case')
    ap.add_argument('cells')
    ap.add_argument('out')
    ap.add_argument('--set', default='A')
    ap.add_argument('--pref', type=float, default=76596.2, help='STAR reference pressure (Pa)')
    a = ap.parse_args()
    t0 = time.time()
    info = json.load(open(os.path.join(a.case, 'case_info.json')))
    C, P, H = [], [], []
    for b in sorted(info['blocks'], key=lambda d: d['n']):
        c, p, h = block_cells(a.case, b, a.set)
        C.append(c), P.append(p), H.append(h)
    C, P, H = np.concatenate(C), np.concatenate(P), np.concatenate(H)
    print(f'DNS set {a.set}: {len(C):,} cells, T {P[:, 3].min():.1f}..{P[:, 3].max():.1f} K, '
          f'p {P[:, 4].min():.0f}..{P[:, 4].max():.0f} Pa, |u| max {np.linalg.norm(P[:, :3], axis=1).max():.1f} '
          f'[{time.time() - t0:.0f}s]')

    tab = pacsv.read_csv(a.cells)
    names = tab.column_names
    X = np.column_stack([tab.column(column(names, k)).to_numpy() for k in ('X', 'Y', 'Z')])
    kk = tab.column(column(names, 'Turbulent Kinetic Energy')).to_numpy()
    om = tab.column(column(names, 'Specific Dissipation Rate')).to_numpy()
    ga = tab.column(column(names, 'Intermittency')).to_numpy()
    us = tab.column(column(names, 'Velocity[i]')).to_numpy() if any(
        n.startswith('Velocity[i]') for n in names) else None
    del tab
    print(f'STAR: {len(X):,} cells [{time.time() - t0:.0f}s]')
    if len(X) != len(C):
        sys.exit(f'dns_to_star: {len(X):,} STAR cells but {len(C):,} DNS hexes')

    d, i = cKDTree(C).query(X, workers=-1)
    rel = d / H[i]
    nuniq = len(np.unique(i))
    print(f'match: max distance {d.max():.2e} m, max distance / cell diagonal {rel.max():.3f}, '
          f'one-to-one {nuniq == len(i)} ({nuniq:,} distinct) [{time.time() - t0:.0f}s]')
    if nuniq != len(i) or rel.max() > 0.25:
        sys.exit('dns_to_star: the STAR cells and the DNS hexes do not match one to one')
    Q = P[i]
    if us is not None:
        du = Q[:, 0] - us
        print(f'DNS u - STAR u: mean {du.mean():+.3f} m/s, rms {du.std():.3f} m/s (the DNS fluctuations)')
    out = pa.table({'X': X[:, 0], 'Y': X[:, 1], 'Z': X[:, 2], 'u': Q[:, 0], 'v': Q[:, 1], 'w': Q[:, 2],
                    'T': Q[:, 3], 'p': Q[:, 4] - a.pref, 'k': kk, 'omega': om, 'gamma': ga})
    pacsv.write_csv(out, a.out)
    print(f'wrote {a.out} ({os.path.getsize(a.out) / 1e9:.1f} GB) [{time.time() - t0:.0f}s]')


if __name__ == '__main__':
    main()
