#!/usr/bin/env python3
"""Reference mean for the region TKE series of 4dns_cpu_eff_tke.f90: tkeref_<n> per block.

usage: python3 make_tke_ref.py RUN [--case CASE] (--init | --restart A|B | --stat3 A|B | --batch N)
           [--out DIR]

  --init        u, v, w, T of the block-natural start field flo2_<n> (e.g. the RANS start)
  --restart S   instantaneous u, v, w, T of restart set S (flush: no statistics yet)
  --stat3 S     Favre means u~, v~, w~, T~ of the cumulative istats = 3 sums of set S
  --batch N     the same from batch N (stat3_<n>_b<NNN>)

RUN holds the run's files; CASE the deck (grid_<n>, case_info.json; default RUN). Writes
tkeref_<n> into DIR (default RUN): block-natural (nk, nj, ni, 4) float64, as the solver reads
it ((4, ni, nj, nk) in Fortran order). Refresh it each job during the statistics, so the
region K follows the converging mean.
"""
import argparse, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tke_io import load_case, read_stat3, restart_field, conserved_to_prim, IDX  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run')
    ap.add_argument('--case')
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--init', action='store_true')
    g.add_argument('--restart', choices=['A', 'B'])
    g.add_argument('--stat3', choices=['A', 'B'])
    g.add_argument('--batch', type=int)
    ap.add_argument('--out')
    a = ap.parse_args()
    case, out = a.case or a.run, a.out or a.run
    _, blocks = load_case(case)
    for n, b in blocks.items():
        if a.init:
            F = np.fromfile(os.path.join(a.run, f'flo2_{n}'), '<f8').reshape(b['nk'], b['nj'], b['ni'], 5)
            R = conserved_to_prim(F)[..., 1:5]
        elif a.restart:
            P = conserved_to_prim(restart_field(a.run, b, a.restart))
            R = P[..., 1:5]
        else:
            S, _ = read_stat3(a.run, b, f'.{a.stat3}' if a.stat3 else f'_b{a.batch:03d}')
            r = S[..., IDX['rho']]
            R = np.stack([S[..., IDX['rhou']] / r, S[..., IDX['rhov']] / r, S[..., IDX['rhow']] / r,
                          S[..., IDX['rhoT']] / r], -1)
        if not np.isfinite(R).all():
            sys.exit(f'make_tke_ref: block {n} has non-finite values')
        np.ascontiguousarray(R, '<f8').tofile(os.path.join(out, f'tkeref_{n}'))
    src = 'start field flo2_<n>' if a.init else f'restart {a.restart}' if a.restart else (f'stat3 {a.stat3}' if a.stat3 else f'batch {a.batch}')
    print(f'tkeref_<n> for {len(blocks)} blocks from {src} written to {out}')


if __name__ == '__main__':
    main()
