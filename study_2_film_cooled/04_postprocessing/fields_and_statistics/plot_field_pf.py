#!/usr/bin/env python3
"""plot_field.py, parallel and lighter on memory (speed_up_postprocessing.md): the same pictures
from the same numbers, bit for bit (check: identical PNGs on tke_test/R1, section 7).

usage: python3 plot_field_pf.py RUN_DIR [--set A|B|init] [--out DIR] [--ref RUN_DIR:SET] [--nw N]

What changed against plot_field.py, and why:
  - plot_field.py held every block's grid, restart field and 8 (10 with --ref) derived float64
    fields at once, and its Sampler a concatenated copy of all of them: ~13 GB for C50b, ~47 GB
    for C193b. Here each block is read and derived in its own block_pool worker, which returns only
    the plate planes k = ktip, ktip - 1 and the values at its plane corners;
  - the plane cells are located once per mesh and cached (plane_locate.py);
  - the restart reorder is tke_io_f.restart_field (compiled loop, same copy of the same doubles).
The fields are plot_field.derived's, the pictures plot_field.main's code, copied verbatim
(pictures() below, between the marks); its blocks are the plate planes (_KPlanes), sm and plane_*
answer with the assembled planes.
"""
import argparse, os, sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import block_pool  # noqa: E402
import plane_locate as pl_  # noqa: E402
import plot_field as pf  # noqa: E402
from plot_field import D, RANGE, CMAP, LABEL, show, deck_gas, derived  # noqa: E402,F401
from tke_io_f import restart_field  # noqa: E402

# worker peak RSS on C50b block 7 (5.36 M points, VmHWM, section 7): 0.84 GB = 157 B/point, with
# --ref 1.19 GB = 222 B/point; +15 % -> 180 and 260. BASE on top keeps small blocks covered.
BASE = 1.0 * block_pool.GB
PER_POINT = {'one': 180, 'ref': 260}


class _KPlanes:
    """Stands in for a block array in the plate code, which only reads planes k = ktip - 1 and
    ktip: A[k] and A[k, ...] give the stored plane k; any other k raises."""

    def __init__(self, planes):
        self.p = planes

    def __getitem__(self, key):
        if isinstance(key, tuple):
            return self.p[key[0]][key[1:]]
        return self.p[key]


def block_q(run, b, rset):
    """(nk, nj, ni, 5) conserved field of block b, as plot_field.load."""
    shp = (b['nk'], b['nj'], b['ni'])
    if rset == 'init':
        return np.fromfile(os.path.join(run, f"flo2_{b['n']}")).reshape(*shp, 5)
    q = restart_field(run, b, rset)
    assert np.isfinite(q).all(), f"block {b['n']}: points missing from the restart set"
    return q


def work(run, b, rset, ref, gas, kp, sp):
    """Worker for one block: its plate planes (grid and fields at ktip - 1, ktip) and its plane parts."""
    gam, cp = gas
    g = np.fromfile(os.path.join(run, f"grid_{b['n']}")).reshape(b['nk'], b['nj'], b['ni'], 3)
    f = derived(block_q(run, b, rset), gam, cp)
    if ref:
        fr = derived(block_q(ref[0], b, ref[1]), gam, cp)
        f['dT'] = f['T'] - fr['T']
        f['dp'] = f['p'] - fr['p']
        del fr
    ks = (kp - 1, kp)
    plate = ({k: g[k].copy() for k in ks},
             {n: {k: f[n][k].copy() for k in ks} for n in ('eta', 'T', 'u', 'v', 'w')})
    parts = [pl_.take(s[b['n']], {n: f[n] for n in names}) for s, names in sp]
    return plate, parts


_TABLE = {}


def plane_y0(sm, names, *a, **k):
    return _TABLE[('y0', a, tuple(sorted(k.items())))]


def plane_x(sm, names, *a, **k):
    return _TABLE[('x', a, tuple(sorted(k.items())))]


def pictures(a, out, tag, blocks, info, mu_ref, tref, mu_s, sm):
    """plot_field.main after its sampler, verbatim."""
    # ---- copied from plot_field.py main, unchanged ----
    def save(fig, name):
        fig.suptitle(tag, fontsize=9)
        fig.savefig(os.path.join(out, name + '.png'), dpi=150, bbox_inches='tight')
        plt.close(fig)
        print('wrote', name)

    # ---- plate plane (k = ktip in every block): eta, wall shear
    kp = info['ktip'] - 1
    for name, rng, fname in (('eta', None, 'P01_eta_plate'), ('tau_x', None, 'P10_wall_shear_x_plate')):
        for view, (x0, x1), suffix in (('whole', (-15 * D, 25 * D), ''), ('near', (-2 * D, 8 * D), '_near')):
            fig, ax = plt.subplots(figsize=(13, 3.6) if view == 'whole' else (9, 4.6))
            for d in blocks:
                g = d['g'][kp]
                if name == 'eta':
                    C = d['f']['eta'][kp]
                else:
                    f, ga = d['f'], d['g']
                    T = f['T'][kp]
                    mu = mu_ref * (T / tref) ** 1.5 * (tref + mu_s) / (T + mu_s)
                    dz = ga[kp - 1, ..., 2] - ga[kp, ..., 2]
                    C = mu * (f['u'][kp - 1] - f['u'][kp]) / dz
                    wall = (f['u'][kp] == 0) & (f['v'][kp] == 0) & (f['w'][kp] == 0)
                    C = np.where(wall, C, np.nan)
                lo, hi = RANGE[name]
                m = ax.pcolormesh(g[..., 0] / D, g[..., 1] / D, C, shading='gouraud',
                                  cmap=CMAP.get(name, 'jet'), vmin=lo, vmax=hi)
            ax.set_xlim(x0 / D, x1 / D)
            ax.set_ylim(-3, 3)
            ax.set_aspect('equal')
            ax.set_xlabel('x/D')
            ax.set_ylabel('y/D')
            ax.set_title(('plate η (z = 0, the hole exit included)' if name == 'eta'
                          else 'plate wall shear τ_x (first point above the wall)'), fontsize=10)
            plt.colorbar(m, ax=ax, label=LABEL[name], shrink=0.8)
            save(fig, fname + suffix)

    # ---- centre plane y = 0
    views = {'hole': (-6.5 * D, 3.2 * D, -3.6 * D, 1.2 * D),
             'near': (-1.5 * D, 12 * D, -0.5 * D, 4.5 * D),
             'domain': (-15 * D, 25 * D, -3.4 * D, 10 * D)}
    cnames = [('T', 'P02_Temperature_centreline'), ('u', 'P03_Velocity_x_centreline'),
              ('Mach', 'P06_Mach_centreline'), ('p', 'P11_Pressure_centreline'),
              ('T0', 'P13_T0_centreline')]
    if a.ref:
        cnames += [('dT', 'D02_dT_centreline'), ('dp', 'D11_dp_centreline')]
    for v, (x0, x1, z0, z1) in views.items():
        X, Z, r = plane_y0(sm, [c for c, _ in cnames], x0, x1, z0, z1,
                           n=1400 if v == 'domain' else 900)
        for c, fname in cnames:
            fig, ax = plt.subplots(figsize=(13, 4.5) if v == 'domain' else (9, 5))
            show(ax, X, Z, r[c], c, f'centre plane y = 0: {LABEL[c]}' +
                 (f' (minus {a.ref})' if c.startswith('d') else ''))
            ax.set_xlabel('x/D')
            ax.set_ylabel('z/D')
            save(fig, f'{fname}_{v}')

    # ---- cross planes, looking upstream (y axis reversed, as seen from downstream)
    for xd in (1, 5, 10):
        Y, Z, r = plane_x(sm, ['eta', 'v', 'w'], xd * D)
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
        show(ax[0], Y, Z, r['eta'], 'eta', f'η at x/D = {xd} (looking upstream)')
        sp = np.hypot(r['v'], r['w'])
        show(ax[1], Y, Z, sp, '|v,w|', f'secondary velocity at x/D = {xd}')
        ax[1].streamplot(Y[0] / D, Z[:, 0] / D, np.nan_to_num(r['v']), np.nan_to_num(r['w']),
                         color='k', density=1.2, linewidth=0.5, arrowsize=0.6)
        for x in ax:
            x.invert_xaxis()
            x.set_xlabel('y/D')
            x.set_ylabel('z/D')
        save(fig, f'P08_eta_x_D={xd}')
    print('pictures in', out)
    # ---- end of the copy ----


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--set', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--ref', default=None, help='RUN_DIR:SET for difference plots')
    ap.add_argument('--nw', type=int, help='blocks at once (default by storage, block_pool.default_nw)')
    a = ap.parse_args()
    rset = a.set or open(os.path.join(a.run, 'restart_latest.txt')).read().strip()
    out = a.out or os.path.join(a.run, f'pictures_{rset}')
    os.makedirs(out, exist_ok=True)
    gam, cp, mu_ref, tref, mu_s = deck_gas(a.run)
    import json
    info = json.load(open(os.path.join(a.run, 'case_info.json')))
    bl = info['blocks']
    tag = f"{os.path.basename(os.path.abspath(a.run))} set {rset}"
    if rset != 'init':
        tl = open(os.path.join(a.run, f'time_{rset}.txt')).readline().strip()
        tag += f", t = {float(tl):.3e} s"
    names = ['T', 'u', 'Mach', 'p', 'eta', 'v', 'w', 'T0']
    cn = ['T', 'u', 'Mach', 'p', 'T0'] + (['dT', 'dp'] if a.ref else [])
    ref = tuple(a.ref.rsplit(':', 1)) if a.ref else None
    # the planes plot_field.main samples, with the fields it takes from each
    planes, pnames = [], []
    for x0, x1, z0, z1, n in ((-6.5 * D, 3.2 * D, -3.6 * D, 1.2 * D, 900), (-1.5 * D, 12 * D, -0.5 * D, 4.5 * D, 900),
                              (-15 * D, 25 * D, -3.4 * D, 10 * D, 1400)):
        planes.append(pl_.plane('y0', a.run, bl, x0, x1, z0, z1, n=n)); pnames.append(cn)
    for xd in (1, 5, 10):
        planes.append(pl_.plane('x', a.run, bl, xd * D)); pnames.append(['eta', 'v', 'w'])
    pl_.release()
    sp = [pl_.split(P) for P in planes]
    kp = info['ktip'] - 1
    jobs = [(b['n'], (a.run, b, rset, ref, (gam, cp), kp, [({b['n']: s[b['n']]}, nm) for s, nm in zip(sp, pnames)]))
            for b in bl]
    npt = {b['n']: b['nk'] * b['nj'] * b['ni'] for b in bl}
    pp = PER_POINT['ref' if ref else 'one']
    print('reading the blocks ...', flush=True)
    res = dict(block_pool.run(work, jobs, lambda n: BASE + pp * npt[n], nw=a.nw or block_pool.default_nw(a.run)))
    for P, nm, q in zip(planes, pnames, range(len(planes))):
        v = pl_.assemble(P, [res[b['n']][1][q] for b in bl], nm)
        _TABLE[(P['kind'], tuple(P['args']), tuple(sorted(P['kw'].items())))] = (P['X'], P['Y'], v)
    blocks = [{'g': _KPlanes(res[b['n']][0][0]), 'f': {n: _KPlanes(v) for n, v in res[b['n']][0][1].items()}}
              for b in bl]
    res = None
    block_pool.free()
    pictures(a, out, tag, blocks, info, mu_ref, tref, mu_s, None)


if __name__ == '__main__':
    main()
