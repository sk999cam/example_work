#!/usr/bin/env python3
"""Readers and helpers for the 4dns_cpu_eff_tke.f90 statistics outputs (solver/stats_design.md).

    from tke_io import *
    info, blocks = load_case(CASE)                 # case_info.json, blocks by number
    S, meta = read_stat3(RUN, b, '.A')             # (nk, nj, ni, 74) sums (77 with if_LES 1), meta['mean_time']
    M = stat3_means(S, meta['mean_time'])          # dict of mean fields (Favre where noted)
    t, steps, Q = read_sampler(RUN, 'probes')      # Q (nrec, npts, 5): rho u v w T
    reg = read_regions(RUN)                        # dict: nstep, time, names, data (nrec, nreg, 6)
    V = read_volume(RUN, CASE, 'nearwall', rec)    # list of (block, box, (nk, nj, ni, 5)) per box

Index conventions: block-natural arrays are (nk, nj, ni, ...) in C order, as grid_<n>; the
solver's global indices i, j, k are 1-based.
"""
import json, os

import numpy as np

NTK = 74
CP, GAM = 1005.0, 1.4
CV = CP / GAM
RG = CP - CV

# istats = 3 quantities (1-based in stats_design.md, 0-based here)
STAT3 = ['rho', 'rhou', 'rhov', 'rhow', 'Et', 'rhouu', 'rhovv', 'rhoww', 'rhouv', 'rhouw', 'rhovw',
         'rho|u|', 'rhous', 'rhovs', 'rhows', 'rhoh0', 'rhoh0u', 'rhoh0v', 'rhoh0w', 'p', 'pp', 'T',
         'qx/T', 'qy/T', 'qz/T', 'diss/T', 's',
         'u', 'v', 'w', 'TT', 'rhoT', 'rhoTT', 'rhouT', 'rhovT', 'rhowT',
         'rhoq2u', 'rhoq2v', 'rhoq2w', 'pu', 'pv', 'pw', 'pdiv', 'tau_u_x', 'tau_u_y', 'tau_u_z',
         'phi', 'txx', 'tyy', 'tzz', 'txy', 'txz', 'tyz',
         'ux2', 'uy2', 'uz2', 'vx2', 'vy2', 'vz2', 'wx2', 'wy2', 'wz2',
         'rhouTT', 'rhovTT', 'rhowTT', 'qxT', 'qyT', 'qzT', 'qx', 'qy', 'qz', 'q.gradT', 'Tpdiv',
         'Tphi']
assert len(STAT3) == NTK
# if_LES = 1 runs carry three more (75-77): mu_t and the SGS parts of phi and q.gradT
STAT3_LES = ['mut', 'phi_sgs', 'q.gradT_sgs']
NTK_LES = NTK + len(STAT3_LES)
STAT3 = STAT3 + STAT3_LES
IDX = {n: i for i, n in enumerate(STAT3)}


def load_case(case):
    info = json.load(open(os.path.join(case, 'case_info.json')))
    return info, {b['n']: b for b in info['blocks']}


def grid(case, b):
    return np.fromfile(os.path.join(case, f'grid_{b["n"]}'), '<f8').reshape(b['nk'], b['nj'], b['ni'], 3)


def read_stat3(run, b, suffix):
    """Sums of block b from stat3_<n><suffix> (suffix '.A', '.B' or '_b001'), and the sampled
    time of that set (stat3_time_<S>.txt, or stat3_batches.txt for a batch)."""
    n = b['n']
    a = np.fromfile(os.path.join(run, f'stat3_{n}{suffix}'), '<f8')
    npt = b['nk'] * b['nj'] * b['ni']
    assert a.size in (NTK * npt, NTK_LES * npt), f'stat3_{n}{suffix}: {a.size} doubles'
    S = a.reshape(b['nk'], b['nj'], b['ni'], a.size // npt)
    meta = {}
    if suffix.startswith('.'):
        L = open(os.path.join(run, f'stat3_time_{suffix[1]}.txt')).read().split()
        meta = {'mean_time': float(L[0]), 'samples': int(L[1]), 'batches': int(L[2])}
    else:
        nb = int(suffix[2:])
        for line in open(os.path.join(run, 'stat3_batches.txt')):
            f = line.split()
            if int(f[0]) == nb:
                meta = {'mean_time': float(f[1]), 'time': float(f[2]), 'nstep': int(f[3]),
                        'samples': int(f[4])}
    return S, meta


def stat3_means(S, mean_time):
    """Mean fields from the sums. Reynolds means <.>, Favre means ~ (= <rho .>/<rho>)."""
    m = {k: S[..., i] / mean_time for k, i in IDX.items() if i < S.shape[-1]}
    r = m['rho']
    out = {'rho': r, 'p': m['p'], 'T': m['T']}
    out['U'] = np.stack([m['rhou'], m['rhov'], m['rhow']], -1) / r[..., None]   # Favre
    out['u_rey'] = np.stack([m['u'], m['v'], m['w']], -1)
    U = out['U']
    R = np.empty(r.shape + (3, 3))   # Favre Reynolds stress <rho u''u''>/<rho>
    for (a, b), key in {(0, 0): 'rhouu', (1, 1): 'rhovv', (2, 2): 'rhoww', (0, 1): 'rhouv',
                        (0, 2): 'rhouw', (1, 2): 'rhovw'}.items():
        R[..., a, b] = R[..., b, a] = m[key] / r - U[..., a] * U[..., b]
    out['R'] = R
    out['k'] = 0.5 * np.trace(R, axis1=-2, axis2=-1)
    out['T_favre'] = m['rhoT'] / r
    out['TT_favre'] = m['rhoTT'] / r - out['T_favre'] ** 2          # ~T''^2
    out['uT_favre'] = np.stack([m['rhouT'], m['rhovT'], m['rhowT']], -1) / r[..., None] \
        - U * out['T_favre'][..., None]                            # ~u''T''
    out['T_var'] = m['TT'] - m['T'] ** 2
    out['p_var'] = m['pp'] - m['p'] ** 2
    out['phi'] = m['phi']
    out['tau'] = np.stack([m['txx'], m['tyy'], m['tzz'], m['txy'], m['txz'], m['tyz']], -1)
    out['grad2'] = np.stack([m[k] for k in ('ux2', 'uy2', 'uz2', 'vx2', 'vy2', 'vz2',
                                            'wx2', 'wy2', 'wz2')], -1)
    out['raw'] = m
    return out


def sampler_list(run):
    """[(name, interval, nbytes, pointfile)] from samplers.txt."""
    L = open(os.path.join(run, 'samplers.txt')).read().split('\n')
    n = int(L[0].split()[0])
    out = []
    for line in L[1:1 + n]:
        f = line.split()
        out.append((f[0], int(f[1]), int(f[2]), f[3]))
    return out


def read_points(path):
    with open(path, 'rb') as fh:
        npts = int(np.fromfile(fh, '<i4', 1)[0])
        ib = np.fromfile(fh, '<i4', 4 * npts).reshape(npts, 4)
        wb = np.fromfile(fh, '<f8', 3 * npts).reshape(npts, 3)
    return ib, wb


def read_sampler(run, name, data=None):
    """time (nrec,), nstep (nrec,), Q (nrec, npts, 5) rho u v w T. Records repeated after a crash
    restart (non-increasing time) are dropped, keeping the latest. data: the folder holding
    samp_<name>.bin/.time if not RUN (e.g. RUN/flush_samplers)."""
    sl = {s[0]: s for s in sampler_list(run)}[name]
    ib, _ = read_points(os.path.join(run, sl[3]))
    npts = len(ib)
    dt = '<f4' if sl[2] == 4 else '<f8'
    data = data or run
    a = np.fromfile(os.path.join(data, f'samp_{name}.bin'), dt)
    nrec = a.size // (npts * 5)
    Q = a[:nrec * npts * 5].reshape(nrec, npts, 5)
    tt = np.loadtxt(os.path.join(data, f'samp_{name}.time'), ndmin=2)
    rec, step, t = tt[:, 0].astype(int), tt[:, 1].astype(int), tt[:, 2]
    # the time file has one line per record written; a record index may repeat after a crash
    last = {}
    for r_, s_, t_ in zip(rec, step, t):
        last[r_] = (s_, t_)
    keep = [r_ for r_ in sorted(last) if r_ < nrec]
    tt = np.array([last[r_][1] for r_ in keep])
    ss = np.array([last[r_][0] for r_ in keep])
    return tt, ss, Q[keep]


def read_regions(run):
    names = [l.split(None, 1)[1].strip() for l in open(os.path.join(run, 'regions_info.txt'))
             if not l.startswith('#')]
    a = np.loadtxt(os.path.join(run, 'regions.dat'), ndmin=2)
    return {'nstep': a[:, 0].astype(int), 'time': a[:, 1], 'names': names,
            'data': a[:, 2:].reshape(len(a), len(names), 6),
            'columns': ['V', 'mass', 'K_ref', 'rhoT2_ref', 'Phi', 'KE']}


def volume_spec(run):
    """{name: (interval, t_start, [box (blk, i0, i1, j0, j1, k0, k1)])} from volumes.txt."""
    toks = open(os.path.join(run, 'volumes.txt')).read().split()
    p = 0
    nvol = int(toks[p]); p += 1
    out = {}
    for _ in range(nvol):
        name, itv, t0, nbox = toks[p], int(toks[p + 1]), float(toks[p + 2]), int(toks[p + 3])
        p += 4
        boxes = []
        for _ in range(nbox):
            boxes.append(tuple(int(t) for t in toks[p:p + 7]))
            p += 7
        out[name] = (itv, t0, boxes)
    return out


def read_volume(run, name, rec=None, xyz=False):
    """Boxes of one snapshot (rec) or of the grid (xyz=True): list of (box, array (nk, nj, ni, nv))."""
    _, _, boxes = volume_spec(run)[name]
    if xyz:
        a, nv = np.fromfile(os.path.join(run, f'vol_{name}.xyz'), '<f8'), 3
    else:
        a, nv = np.fromfile(os.path.join(run, f'vol_{name}_{rec:05d}.bin'), '<f4'), 5
    out, p = [], 0
    for bx in boxes:
        ni, nj, nk = bx[2] - bx[1] + 1, bx[4] - bx[3] + 1, bx[6] - bx[5] + 1
        n = ni * nj * nk * nv
        out.append((bx, a[p:p + n].reshape(nk, nj, ni, nv)))
        p += n
    return out


def conserved_to_prim(Q):
    """(..., 5) rho, rho u, rho v, rho w, Et -> rho, u, v, w, T."""
    r = Q[..., 0]
    u, v, w = Q[..., 1] / r, Q[..., 2] / r, Q[..., 3] / r
    T = (Q[..., 4] / r - 0.5 * (u * u + v * v + w * w)) / CV
    return np.stack([r, u, v, w, T], -1)


def restart_field(run, b, rset):
    """Block-natural (nk, nj, ni, 5) conserved field from flo2_<n>.<S> + nod2_<n>.<S>."""
    n, ni, nj, nk = b['n'], b['ni'], b['nj'], b['nk']
    q = np.fromfile(os.path.join(run, f'flo2_{n}.{rset}'), '<f8').reshape(-1, 5)
    idx = np.fromfile(os.path.join(run, f'nod2_{n}.{rset}'), '<i4').reshape(-1, 3) - 1
    F = np.full((nk, nj, ni, 5), np.nan)
    F[idx[:, 2], idx[:, 1], idx[:, 0]] = q
    return F
