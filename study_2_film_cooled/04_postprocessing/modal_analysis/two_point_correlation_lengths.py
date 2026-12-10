#!/usr/bin/env python3
"""RC-33 (G7): integral lengths of u'', w'' and T'' in y and z from two-point correlations of the near-wall
snapshots (R3 per-record files of nearwall_modes, read with nm_io.read_var), by region.

usage: python3 g7.py CASE --setup [--stride S]         # reference points, partners, directions -> WORK/CASE/setup.npz
       python3 g7.py CASE --sums [--rec R0 R1]         # per-chunk two-point sums -> WORK/CASE/chunk_<c>.npz
       python3 g7.py CASE --final [--chunks C0 C1 ...] # lengths per region -> results/g7_CASE[_tag].txt

Definitions:
  Variables: v1 = (rho/rho_bar)^1/2 u'' and v3 = (rho/rho_bar)^1/2 w'' (nearwall_modes VARS, Favre fluctuations
  with the density weight of the stored records), and T'' = T - T~.
  Reference points: every S-th grid point in each index direction of each R3 sub-box (S = --stride), inside R3
  and in a point-wise region (regions_pp masks, build_regions.REGIONS).
  Directions: along each grid-line family (k, j, i) through the reference point; the family counts as y if
  |e_y| > 0.9 for its unit tangent e at the point, as z if |e_z| > 0.9, otherwise it is not used. Partners at
  index offsets +-m, m in MSET (geometric, 1-150), inside the sub-box and R3; separation r = |x(p+m) - x(p)|.
  Sums per chunk of CHUNK records: S_m = sum a(p) a(p+m), and sum a^2 at every R3 point of the sub-boxes.
  R_p(r) = <a_p a_p+m> / (<a_p^2> <a_p+m^2>)^1/2 (time means over the records used).
  Integral length per point and side: L = int_0^r0 R dr (trapezoid over the offsets), r0 the first zero
  crossing; if R stays positive to the last partner the side is "open" and its integral a lower bound. L_p is
  the mean of the two sides (one side if the other has no partner). Region value: median and mean of L_p over
  the reference points, the fraction of open sides, the point count.
  Guard (PLAN G7): flag a regional length above a quarter of the box in that direction (R3: y over 4 D, so 1 D;
  z from 0 to 2 D above the plate, so 0.5 D).
  Record chunks: CHUNK = 130 records (26 D/U at 0.2 D/U); 4 chunks = 104 D/U, the length of the 193M stretch.
  Sampling error: jackknife over the chunks.
"""
import argparse, json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, '..', '..')
sys.path.insert(0, os.path.join(REPO, 'analysis', 'nearwall_modes'))
sys.path.insert(0, os.path.join(REPO, 'analysis', 'regions_pp'))
from nm_io import layout, read_var, read_xyz, D  # noqa: E402

VARS = ('v1', 'v3', 'Tpp')
REG = ['hole_metering', 'hole_diffuser', 'exit', 'near_jet_0_3', 'wake_3_10', 'wake_10_25', 'upstream_bl']
REGLAB = {'hole_diffuser': 'hole diffuser (top 1 D)', 'exit': 'hole exit', 'near_jet_0_3': 'jet x/D 0-3',
          'wake_3_10': 'film x/D 3-10', 'wake_10_25': 'film x/D 10-14.9 (R3 end)', 'upstream_bl': 'approach layer',
          'hole_metering': 'hole metering'}
MSET = np.unique(np.round(np.geomspace(1, 150, 45)).astype(int))
CHUNK = 130
WORKR = '/mnt/Tank/DNS/analysis/correlation_lengths'
RES = os.path.join(HERE, 'results')
RUNDIR = {'c50b': 'C50b_BR15', 'c193b': 'C193b_BR15', 'c20bw': 'C20bW_BR15'}


def work(case):
    w = os.path.join(WORKR, case)
    os.makedirs(w, exist_ok=True)
    return w


def r3(x):
    Y, Z = x[..., 1] / D, x[..., 2] / D
    return ((Z < 0) & (Z > -1)) | ((Z >= 0) & (Z <= 2) & (np.abs(Y) <= 2))


def setup(case, stride):
    L = layout(case)
    X = read_xyz(case, L)
    regdir = os.path.join('/mnt/Tank/DNS/analysis/regions_pp', RUNDIR[case])
    out = {}
    tot = 0
    for s, (sb, x) in enumerate(zip(L['subboxes'], X)):
        sh = x.shape[:3]
        reg = np.load(os.path.join(regdir, f'region_{sb["block"]}.npy'))[
            sb['k'][0]:sb['k'][1], sb['j'][0]:sb['j'][1], sb['i'][0]:sb['i'][1]]
        ok3 = r3(x)
        ref = np.zeros(sh, bool)
        ref[::stride, ::stride, ::stride] = True
        ref &= ok3 & (reg >= 0)
        kk, jj, ii = np.nonzero(ref)
        flat = np.ravel_multi_index((kk, jj, ii), sh)
        rows = []
        for ax in range(3):
            idx = [kk, jj, ii]
            nb = [kk.copy(), jj.copy(), ii.copy()]
            nb[ax] = np.minimum(nb[ax] + 1, sh[ax] - 1)
            nb2 = [kk.copy(), jj.copy(), ii.copy()]
            nb2[ax] = np.maximum(nb2[ax] - 1, 0)
            t = x[tuple(nb)] - x[tuple(nb2)]
            e = t / np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-30)
            dirc = np.where(np.abs(e[:, 1]) > 0.9, 1, np.where(np.abs(e[:, 2]) > 0.9, 2, 0))
            use = dirc > 0
            if not use.any():
                continue
            pi, sep, val = [], [], []                         # partner flat index, separation, valid (per side, m)
            for sg in (1, -1):
                for m in MSET:
                    q = [a[use].copy() for a in idx]
                    q[ax] = q[ax] + sg * m
                    v = (q[ax] >= 0) & (q[ax] < sh[ax])
                    qc = [np.clip(a, 0, n - 1) for a, n in zip(q, sh)]
                    v &= ok3[tuple(qc)]
                    pi.append(np.ravel_multi_index(qc, sh).astype(np.int32))
                    sep.append((np.linalg.norm(x[tuple(qc)] - x[kk[use], jj[use], ii[use]], axis=-1) / D).astype('f4'))
                    val.append(v)
            # a partner is valid only if all nearer partners on that side are valid (contiguous line in R3)
            val = np.array(val).reshape(2, len(MSET), -1)
            val = np.cumprod(val, axis=1).astype(bool).reshape(2 * len(MSET), -1)
            out[f's{s}_a{ax}_ref'] = flat[use].astype(np.int32)
            out[f's{s}_a{ax}_dir'] = dirc[use].astype(np.int8)
            out[f's{s}_a{ax}_reg'] = reg[kk[use], jj[use], ii[use]].astype(np.int8)
            out[f's{s}_a{ax}_xyz'] = (x[kk[use], jj[use], ii[use]] / D).astype('f4')
            out[f's{s}_a{ax}_pi'] = np.array(pi)
            out[f's{s}_a{ax}_sep'] = np.array(sep)
            out[f's{s}_a{ax}_val'] = val
            tot += use.sum()
        print(f'sub-box {s}: {ref.sum()} reference points', flush=True)
    np.savez(os.path.join(work(case), 'setup.npz'), mset=MSET, stride=stride, **out)
    print(f'{tot} reference point-directions')


def sums(case, r0, r1):
    L = layout(case)
    St = np.load(os.path.join(work(case), 'setup.npz'))
    keys = sorted({k.rsplit('_', 1)[0] for k in St.files if k.startswith('s') and k.endswith('_ref')})
    recs = [r for r, _ in L['records']]
    recs = [r for r in recs if r0 <= r <= r1] if r0 is not None else recs
    nsub = len(L['subboxes'])
    for c0 in range(0, len(recs), CHUNK):
        cr = recs[c0:c0 + CHUNK]
        c = c0 // CHUNK if r0 is None else f'{r0}_{c0 // CHUNK}'
        fn = os.path.join(work(case), f'chunk_{c}.npz')
        if os.path.exists(fn):
            continue
        acc = {f'{v}_{k}': np.zeros(St[f'{k}_pi'].shape) for v in VARS for k in keys}
        sq = {f'{v}_{s}': np.zeros(L['subboxes'][s]['n']) for v in VARS for s in range(nsub)}
        t0 = time.time()
        for r in cr:
            for v in VARS:
                A = read_var(case, r, v, L)
                for s in range(nsub):
                    a = A[s].ravel().astype(np.float64)
                    sq[f'{v}_{s}'] += a * a
                for k in keys:
                    a = A[int(k[1:].split('_')[0])].ravel()
                    acc[f'{v}_{k}'] += a[St[f'{k}_ref']][None, :] * a[St[f'{k}_pi']]
        np.savez(fn + '.tmp.npz', n=len(cr), rec0=cr[0], rec1=cr[-1], **acc, **sq)
        os.replace(fn + '.tmp.npz', fn)
        print(f'chunk {c}: records {cr[0]}-{cr[-1]} [{time.time() - t0:.0f} s]', flush=True)


def lengths(St, k, S, sq, n):
    """L_p per reference point (D) and the open flags, from the summed products S (2*nm x npt) of one key."""
    nm = len(St['mset'])
    sub = int(k[1:].split('_')[0])
    ref, pi, sep, val = St[f'{k}_ref'], St[f'{k}_pi'], St[f'{k}_sep'], St[f'{k}_val']
    var = sq[sub] / n
    R = (S / n) / np.sqrt(var[ref][None, :] * var[pi])
    R = np.where(val, R, np.nan).reshape(2, nm, -1)
    sp = sep.reshape(2, nm, -1).astype(float)
    Ls, opn = [], []
    for side in range(2):
        r = np.vstack([np.zeros((1, R.shape[2])), sp[side]])
        f = np.vstack([np.ones((1, R.shape[2])), R[side]])
        neg = (f <= 0) | np.isnan(f)
        first = np.where(neg.any(0), neg.argmax(0), f.shape[0])           # first non-positive or invalid offset
        L_ = np.zeros(R.shape[2])
        for j in range(1, f.shape[0]):
            inside = j < first
            L_ += np.where(inside, 0.5 * (f[j] + f[j - 1]) * (r[j] - r[j - 1]), 0.0)
        # zero crossing between first-1 and first: add the linear part to the crossing
        lastr = first < f.shape[0]
        jj = np.clip(first, 1, f.shape[0] - 1)
        fz = f[jj, np.arange(f.shape[1])]
        fa = f[jj - 1, np.arange(f.shape[1])]
        ra, rb = r[jj - 1, np.arange(f.shape[1])], r[jj, np.arange(f.shape[1])]
        cross = lastr & np.isfinite(fz) & (fz <= 0) & (fa > 0)
        L_ += np.where(cross, 0.5 * fa * (rb - ra) * fa / np.maximum(fa - fz, 1e-30), 0.0)
        has = val.reshape(2, nm, -1)[side, 0]
        Ls.append(np.where(has, L_, np.nan))
        opn.append(np.where(has, ~cross, False))
    L2 = np.nanmean(np.array(Ls), 0)
    return L2, np.array(opn).sum(0), (~np.isnan(np.array(Ls))).sum(0)


def final(case, chunks, tag):
    L = layout(case)
    St = np.load(os.path.join(work(case), 'setup.npz'))
    keys = sorted({k.rsplit('_', 1)[0] for k in St.files if k.startswith('s') and k.endswith('_ref')})
    nsub = len(L['subboxes'])
    files = sorted(f for f in os.listdir(work(case)) if f.startswith('chunk_') and f.endswith('.npz')
                   and not f.endswith('.tmp.npz'))
    if chunks:
        files = [f'chunk_{c}.npz' for c in chunks]
    C = [np.load(os.path.join(work(case), f)) for f in files]
    ntot = sum(int(c['n']) for c in C)

    def region_values(Cs):
        n = sum(int(c['n']) for c in Cs)
        out = {}
        for v in VARS:
            sq = [sum(c[f'{v}_{s}'] for c in Cs) for s in range(nsub)]
            for k in keys:
                S = sum(c[f'{v}_{k}'] for c in Cs)
                Lp, op, ns = lengths(St, k, S, sq, n)
                d, rg = St[f'{k}_dir'], St[f'{k}_reg']
                for dd, dn in ((1, 'y'), (2, 'z')):
                    for ir in np.unique(rg):
                        m = (d == dd) & (rg == ir) & np.isfinite(Lp)
                        if m.any():
                            q = out.setdefault((v, dn, REG[ir]), [[], [], []])
                            q[0].append(Lp[m]); q[1].append(op[m]); q[2].append(ns[m])
        return {key: (np.concatenate(a), np.concatenate(b), np.concatenate(c_)) for key, (a, b, c_) in out.items()}

    full = region_values(C)
    jk = [region_values([c for j, c in enumerate(C) if j != i]) for i in range(len(C))] if len(C) > 2 else []
    T = [f'# RC-33 (G7) integral lengths, {case}, chunks {files[0]}..{files[-1]} ({len(C)} x up to {CHUNK} records,'
         f' {ntot} records, {ntot * 0.2:.0f} D/U at 0.2 D/U), stride {int(St["stride"])} (g7.py)',
         '# L in D: median | mean over reference points; open = share of line sides where R stays > 0 to the last',
         '# partner (lower bound); SE = jackknife over chunks (median). Flag *: above a quarter of the box (y 1 D, z 0.5 D).',
         f'{"region":28s} {"var":4s} {"dir":3s} {"L med":>7s} {"L mean":>7s} {"SE":>6s} {"open":>5s} {"points":>7s}']
    for r in REG:
        for v in VARS:
            for dn in ('y', 'z'):
                key = (v, dn, r)
                if key not in full:
                    continue
                Lp, op, ns = full[key]
                med = np.median(Lp)
                se = np.nan
                if jk:
                    J = np.array([np.median(j[key][0]) for j in jk if key in j])
                    se = np.sqrt((len(J) - 1) / len(J) * ((J - J.mean()) ** 2).sum())
                flag = '*' if med > (1.0 if dn == 'y' else 0.5) else ' '
                T.append(f'{REGLAB[r]:28s} {v:4s} {dn:3s} {med:7.3f} {Lp.mean():7.3f} {se:6.3f} '
                         f'{op.sum() / max(ns.sum(), 1):5.2f} {Lp.size:7d}{flag}')
    T.append('')
    T.append('ln(L_T / L_u) (median lengths; u = v1):')
    for r in REG:
        for dn in ('y', 'z'):
            a, b = full.get(('Tpp', dn, r)), full.get(('v1', dn, r))
            if a is not None and b is not None and np.median(a[0]) > 0 and np.median(b[0]) > 0 and a[0].size >= 100:
                T.append(f'   {REGLAB[r]:28s} {dn}: {np.log(np.median(a[0]) / np.median(b[0])):+.3f}')
    os.makedirs(RES, exist_ok=True)
    fn = os.path.join(RES, f'g7_{case}{"_" + tag if tag else ""}.txt')
    open(fn, 'w').write('\n'.join(T) + '\n')
    print('\n'.join(T))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('case', choices=list(RUNDIR))
    ap.add_argument('--setup', action='store_true')
    ap.add_argument('--stride', type=int, default=3)
    ap.add_argument('--sums', action='store_true')
    ap.add_argument('--rec', type=int, nargs=2)
    ap.add_argument('--final', action='store_true')
    ap.add_argument('--chunks', nargs='+')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    if a.setup:
        setup(a.case, a.stride)
    if a.sums:
        sums(a.case, *(a.rec or (None, None)))
    if a.final:
        final(a.case, a.chunks, a.tag)
