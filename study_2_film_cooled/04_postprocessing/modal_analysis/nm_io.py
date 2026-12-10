#!/usr/bin/env python3
"""Shared paths, the R3 region and readers for the per-record, per-variable files (PLAN.md).

    from nm_io import *
    L = layout('c50b')                        # layout.json: sub-boxes, records, variables, scales
    a = read_var('c50b', rec, 'v1')           # list of (nk, nj, ni) arrays, one per R3 sub-box (scale applied)
    x = read_xyz('c50b')                      # list of (nk, nj, ni, 3) grid arrays of the same sub-boxes

File: <out>/<var>/vol_nearwall_<rec>_<var>.bin = the R3 sub-boxes in order, each (nk, nj, ni) C order, dtype and
scale from layout.json (value = stored x scale). The sub-boxes are index ranges of the snapshot boxes
(`volumes.txt`), so every file is reconstructable from vol_nearwall.xyz.
"""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'dns', 'python'))
sys.path.insert(0, os.path.join(HERE, '..', 'q_video_c50b'))

D, U_INF = 0.00775, 86.28
T0_FS, T0_COOL = 300.0, 199.02
CASES = {
    'c50b': dict(run='/mnt/Tank/DNS/film_cooling/C50b_BR15', batch=6),
    'c100b': dict(run='/mnt/Elements/DNS/film_cooling/C100b_BR15', batch=6),
    'c193b': dict(run='/mnt/Elements/DNS/film_cooling/C193b_BR15', batch=10),   # RC-A3: b010 (10 FT)
    'c20bw': dict(run='/mnt/Tank/DNS/film_cooling/C20bW_BR15', batch=6),        # RC-A3b: 20M LES, b006 (6 FT)
}
OUT = '/mnt/Elements/DNS/analysis/nearwall_modes'     # per-record files and final means (user: everything on Elements)
WORK = '/mnt/Tank/DNS/analysis/nearwall_modes'        # working copies read many times (means, metrics, partial sums)

# variables: name -> (dtype, scale, unit, description)
VARS = {
    'v1': ('float32', 1.0, 'm/s', '(rho/rho_bar)^1/2 (u - U~)'),
    'v2': ('float32', 1.0, 'm/s', '(rho/rho_bar)^1/2 (v - V~)'),
    'v3': ('float32', 1.0, 'm/s', '(rho/rho_bar)^1/2 (w - W~)'),
    'Tpp': ('float32', 1.0, 'K', 'T - T~'),
    'pp': ('float32', 1.0, 'Pa', 'rho R T - p_bar'),
    'rhop': ('float32', 1.0, 'kg/m^3', 'rho - rho_bar'),
}
# Q, lambda2 and R_x are not stored per record (user, 2026-11-05): they are recomputed later on decomposed or
# reconstructed fields; u'' = v (rho_bar / rho)^1/2 with rho = rho_bar + rho' recovers the velocity exactly.
# columns of the per-box means file
MEAN_COLS = ['rho', 'U', 'V', 'W', 'T', 'p', 'txx', 'tyy', 'tzz', 'txy', 'txz', 'tyz',
             'dUdx', 'dUdy', 'dUdz', 'dVdx', 'dVdy', 'dVdz', 'dWdx', 'dWdy', 'dWdz']
# columns of the accumulated sums (S1 and S0), per box point
SYM = ['xx', 'yy', 'zz', 'xy', 'xz', 'yz']
ACC_COLS = ([f'Pi_{c}' for c in SYM] + [f'eps_{c}' for c in SYM]
            + ['rho', 'rhou', 'rhov', 'rhow', 'rhoT'] + [f'rhou{c}' for c in ('uu', 'vv', 'ww', 'uv', 'uw', 'vw')])


def r3_mask(x):
    """R3, the stored region (user 2026-11-06): hole top 1D (-1 < z/D < 0) and the plate over the whole snapshot box
    in x (x/D -3.6..14.9), z/D <= 2, abs(y/D) <= 2. It replaces R2 (2026-11-05: plate x/D -1..10 only), extended to
    hold the approach BL and the film to x/D 14.9."""
    Y, Z = x[..., 1] / D, x[..., 2] / D
    return ((Z < 0) & (Z > -1)) | ((Z >= 0) & (Z <= 2) & (np.abs(Y) <= 2))


def paths(case):
    return os.path.join(OUT, case), os.path.join(WORK, case)


def layout(case):
    return json.load(open(os.path.join(paths(case)[0], 'layout.json')))


def var_path(case, rec, var):
    return os.path.join(paths(case)[0], var, f'vol_nearwall_{rec:05d}_{var}.bin')


def sub_slices(L):
    """(box index in volume_spec order, slices into that box's (nk, nj, ni) array) per sub-box."""
    out = []
    for s in L['subboxes']:
        out.append((s['box'], (slice(s['k'][0], s['k'][1]), slice(s['j'][0], s['j'][1]), slice(s['i'][0], s['i'][1]))))
    return out


def read_var(case, rec, var, L=None):
    L = L or layout(case)
    dt, sc = L['vars'][var]['dtype'], L['vars'][var]['scale']
    a = np.fromfile(var_path(case, rec, var), dt)
    out, p = [], 0
    for s in L['subboxes']:
        n = s['n']
        out.append(a[p:p + n].astype(np.float32).reshape(s['shape']) * sc)
        p += n
    assert p == a.size, f'{var_path(case, rec, var)}: {a.size} values, layout {p}'
    return out


def read_xyz(case, L=None):
    from tke_io import read_volume
    L = L or layout(case)
    X = [x for _, x in read_volume(L['run'], 'nearwall', xyz=True)]
    return [X[b][sl] for b, sl in sub_slices(L)]
