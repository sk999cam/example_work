#!/usr/bin/env python3
"""Pass 1 (PLAN.md): read each near-wall snapshot once; write the per-record, per-variable files on R3 and
accumulate the S1 / S0 sums over the whole snapshot box.

    python3 reader.py c50b --setup                 # layout.json, means and metrics per box (once)
    python3 reader.py c50b --rec 0 0 --nw 1 --tag test1      # one record (first-frame test)
    python3 reader.py c50b --rec 0 63 --nw 8 --tag test64    # records 0..63
    python3 reader.py c50b --nw 8                            # every record to the last batch's end (tag main)
    python3 reader.py c50b --finalize                        # sum the partial S1 / S0 sums -> <out>/s1/

Per record r (records after the last batch's end time are not used):
  v_i = (rho/rho_bar)^1/2 (u_i - U~_i), T'' = T - T~, p' = rho R T - p_bar, rho' = rho - rho_bar  (float32, on R3)
  (Q, lambda2 and R_x are not stored: recomputed later on decomposed fields, user 2026-11-05)
  whole box, summed over records (float64):
    Pi_ij  = p' (du''_i/dx_j + du''_j/dx_i)                   pressure-strain (trace/2 = pressure-dilatation)
    eps_ij = tau'_ik du''_j/dx_k + tau'_jk du''_i/dx_k         dissipation tensor (trace/2 = dissipation),
             tau = mu(T) (G + G^T - 2/3 div I), Sutherland mu as the solver, tau' = tau - tau_bar (stat3)
    rho, rho u_i, rho T, rho u_i u_j                           window check S0
u'' = u - U~ (Favre); its gradient is G - grad U~ (grad U~ of the batch means, same operator).
Jobs: the records are split into nw contiguous ranges, one job each (block_pool). A job checkpoints its sums
every --ckpt records to WORK/<case>/partial/ and resumes from there; record files are written under .tmp names and
renamed when all variables are done, and existing records are not rewritten.
"""
import argparse, json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from nm_io import (CASES, VARS, MEAN_COLS, ACC_COLS, SYM, r3_mask, paths, var_path, sub_slices)  # noqa: E402

GB = 1 << 30
PAIRS = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]


def gas(run):
    for ln in open(os.path.join(run, 'input_cpu.txt')):
        t = ln.split()
        if len(t) == 6:
            try:
                gam, cp, mu_ref, tref, mu_s, prd = map(float, t)
                if 1.0 < gam < 2.0:
                    return dict(gam=gam, cp=cp, mu_ref=mu_ref, tref=tref, mu_s=mu_s, R=cp - cp / gam,
                                mu_c1=mu_ref / tref ** 1.5 * (tref + mu_s))
            except ValueError:
                pass
    raise SystemExit('no gas line in input_cpu.txt')


def batch_end(run, batch):
    for ln in open(os.path.join(run, 'stat3_batches.txt')):
        f = ln.split()
        if int(f[0]) == batch:
            return float(f[2]), float(f[1])
    raise SystemExit(f'batch {batch} not in stat3_batches.txt')


# ---------------------------------------------------------------------------------------------------
# setup: layout, means and metrics per box
# ---------------------------------------------------------------------------------------------------
def xyz_box(run, m):
    """Grid of snapshot box m only, read from its offset in vol_nearwall.xyz (no full read)."""
    from tke_io import volume_spec
    boxes = volume_spec(run)['nearwall'][2]
    n = lambda bx: (bx[2] - bx[1] + 1) * (bx[4] - bx[3] + 1) * (bx[6] - bx[5] + 1)
    off = sum(n(bx) for bx in boxes[:m]) * 3
    bx = boxes[m]
    a = np.fromfile(os.path.join(run, 'vol_nearwall.xyz'), '<f8', count=n(bx) * 3, offset=off * 8)
    return a.reshape(bx[6] - bx[5] + 1, bx[4] - bx[3] + 1, bx[2] - bx[1] + 1, 3)


def means_job(run, b, m, bx, suffix, inv_path, mean_path):
    """Batch means on one box (box index ranges of the block) and grad U~; metrics of the box."""
    from fd_ops_f import metrics, grad
    from tke_io_f import read_stat3_cols
    cols = ['rho', 'rhou', 'rhov', 'rhow', 'rhoT', 'p', 'txx', 'tyy', 'tzz', 'txy', 'txz', 'tyz']
    C, meta = read_stat3_cols(run, b, suffix, cols)
    shp = (b['nk'], b['nj'], b['ni'])
    sl = (slice(bx[5] - 1, bx[6]), slice(bx[3] - 1, bx[4]), slice(bx[1] - 1, bx[2]))
    mn = {c: (C[c].reshape(shp) / meta['mean_time'])[sl] for c in cols}
    del C
    X = xyz_box(run, m)
    M = metrics(X)
    np.save(inv_path, M['inv'])
    r = mn['rho']
    U = np.stack([mn['rhou'] / r, mn['rhov'] / r, mn['rhow'] / r], -1)
    G = grad(U, M)
    out = np.empty(r.shape + (len(MEAN_COLS),))
    out[..., 0] = r
    out[..., 1:4] = U
    out[..., 4] = mn['rhoT'] / r
    out[..., 5] = mn['p']
    for q, c in enumerate(['txx', 'tyy', 'tzz', 'txy', 'txz', 'tyz']):
        out[..., 6 + q] = mn[c]
    out[..., 12:21] = G.reshape(r.shape + (9,))
    np.save(mean_path, out)
    return meta['mean_time']


def setup(case, nw):
    import block_pool
    from tke_io import read_volume, volume_spec
    from tke_io_f import load_case
    run, batch = CASES[case]['run'], CASES[case]['batch']
    out, work = paths(case)
    for d in (out, work, os.path.join(work, 'means'), os.path.join(work, 'metrics'), os.path.join(work, 'partial')):
        os.makedirs(d, exist_ok=True)
    boxes = volume_spec(run)['nearwall'][2]
    X = read_volume(run, 'nearwall', xyz=True)
    subs = []
    for m, (bx, x) in enumerate(X):
        k = r3_mask(x)
        if not k.any():
            continue
        kk, jj, ii = np.where(k)
        s = dict(box=m, block=int(bx[0]), k=[int(kk.min()), int(kk.max()) + 1], j=[int(jj.min()), int(jj.max()) + 1],
                 i=[int(ii.min()), int(ii.max()) + 1])
        s['shape'] = [s['k'][1] - s['k'][0], s['j'][1] - s['j'][0], s['i'][1] - s['i'][0]]
        s['n'] = int(np.prod(s['shape']))
        s['r3_points'] = int(k.sum())
        subs.append(s)
    t_end, mean_time = batch_end(run, batch)
    tt = np.loadtxt(os.path.join(run, 'vol_nearwall.time'), ndmin=2)
    recs = [[int(r), float(t)] for r, _, t in tt if t <= t_end * (1 + 1e-12)
            and os.path.exists(os.path.join(run, f'vol_nearwall_{int(r):05d}.bin'))]
    L = dict(case=case, run=run, batch=batch, batch_end_time=t_end, batch_mean_time=mean_time,
             boxes=[list(map(int, b)) for b in boxes], box_points=[int(x[..., 0].size) for _, x in X],
             subboxes=subs, n_sub=int(sum(s['n'] for s in subs)), n_r3=int(sum(s['r3_points'] for s in subs)), region='R3',
             records=recs, records_dropped=int(len(tt) - len(recs)),
             vars={v: dict(dtype=d, scale=sc, unit=u, description=t) for v, (d, sc, u, t) in VARS.items()},
             mean_cols=MEAN_COLS, acc_cols=ACC_COLS, work=work, gas=gas(run))
    json.dump(L, open(os.path.join(out, 'layout.json'), 'w'), indent=1)
    print(f'layout: {len(subs)} sub-boxes, {L["n_sub"] / 1e6:.2f} M points stored ({L["n_r3"] / 1e6:.2f} M in R3, '
          f'{L["n_sub"] / sum(L["box_points"]):.3f} of the box); {len(recs)} records to t = {t_end:.6e} s '
          f'({L["records_dropped"]} dropped)', flush=True)
    _, bl = load_case(run)
    jobs = []
    for m, bx in enumerate(boxes):
        ip = os.path.join(work, 'metrics', f'inv_{m:02d}.npy')
        mp = os.path.join(work, 'means', f'means_{m:02d}.npy')
        if not (os.path.exists(ip) and os.path.exists(mp)):
            jobs.append((m, (run, bl[bx[0]], m, bx, f'_b{batch:03d}', ip, mp)))
    npt = {m: x[..., 0].size for m, (_, x) in enumerate(X)}
    t0 = time.time()
    if not jobs:
        print('means and metrics of every box exist; reused', flush=True)
        return
    for m, mt in block_pool.run(means_job, jobs, lambda m: GB + 900 * npt[m], nw=nw):
        print(f'box {m} means and metrics [{time.time() - t0:.0f}s]', flush=True)


# ---------------------------------------------------------------------------------------------------
# one record
# ---------------------------------------------------------------------------------------------------
def lambda2(G):
    S, W = 0.5 * (G + np.swapaxes(G, -1, -2)), 0.5 * (G - np.swapaxes(G, -1, -2))
    return np.linalg.eigvalsh(S @ S + W @ W)[..., 1]


def process(rec, L, means, invs, acc, write):
    """One record: update acc (whole box), and write the R3 files if write."""
    from fd_ops_f import grad
    from tke_io import read_volume
    gs = L['gas']
    V = read_volume(L['run'], 'nearwall', rec=rec)
    subs = {}
    for s in L['subboxes']:
        subs.setdefault(s['box'], []).append(s)
    parts = {v: [] for v in VARS}
    for m, (bx, q) in enumerate(V):
        M = means[m]
        q = q.astype(np.float64)
        rho, u, T = q[..., 0], q[..., 1:4], q[..., 4]
        rb, Ub, Tb, pb = M[..., 0], M[..., 1:4], M[..., 4], M[..., 5]
        upp = u - Ub
        pp = rho * gs['R'] * T - pb
        G = grad(u, {'inv': np.asarray(invs[m])})                         # (..., a, b) = du_a/dx_b
        g2 = G - M[..., 12:21].reshape(G.shape)                            # gradient of u''
        mu = gs['mu_c1'] * T ** 1.5 / (T + gs['mu_s'])
        div = G[..., 0, 0] + G[..., 1, 1] + G[..., 2, 2]
        tau = mu[..., None, None] * (G + np.swapaxes(G, -1, -2))
        for a in range(3):
            tau[..., a, a] -= 2.0 / 3.0 * mu * div
        for c, (a, b) in enumerate(PAIRS):
            tau[..., a, b] -= M[..., 6 + c]
            if a != b:
                tau[..., b, a] -= M[..., 6 + c]                            # tau' = tau - tau_bar
        A = acc[m]
        for c, (a, b) in enumerate(PAIRS):
            A[..., c] += pp * (g2[..., a, b] + g2[..., b, a])
            A[..., 6 + c] += (np.einsum('...k,...k->...', tau[..., a, :], g2[..., b, :])
                              + np.einsum('...k,...k->...', tau[..., b, :], g2[..., a, :]))
        del tau, mu
        A[..., 12] += rho
        for a in range(3):
            A[..., 13 + a] += rho * u[..., a]
        A[..., 16] += rho * T
        for c, (a, b) in enumerate(PAIRS):
            A[..., 17 + c] += rho * u[..., a] * u[..., b]
        if write:
            for s in subs.get(m, []):
                sl = (slice(*s['k']), slice(*s['j']), slice(*s['i']))
                w = np.sqrt(rho[sl] / rb[sl])
                vals = {'v1': w * upp[sl][..., 0], 'v2': w * upp[sl][..., 1], 'v3': w * upp[sl][..., 2],
                        'Tpp': T[sl] - Tb[sl], 'pp': pp[sl], 'rhop': rho[sl] - rb[sl]}
                for v, a in vals.items():
                    parts[v].append(a.ravel())
        del G, g2
    if write:
        tmp = []
        for v, (dt, sc, _, _) in VARS.items():
            a = np.concatenate(parts[v]) / sc
            if dt == 'float16':
                a = np.clip(a, -65504.0, 65504.0)
            p = var_path(L['case'], rec, v)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            a.astype(dt).tofile(p + '.tmp')
            tmp.append(p)
        for p in tmp:
            os.replace(p + '.tmp', p)


def done_files(case, rec):
    return all(os.path.exists(var_path(case, rec, v)) for v in VARS)


# ---------------------------------------------------------------------------------------------------
# job: a contiguous range of records, sums checkpointed
# ---------------------------------------------------------------------------------------------------
def write_only(rec, L, means):
    """Per-record files only (no gradients, no S1 / S0 sums): for a new stored region when s1/ is final."""
    from tke_io import read_volume
    gs = L['gas']
    V = read_volume(L['run'], 'nearwall', rec=rec)
    parts = {v: [] for v in VARS}
    for s in L['subboxes']:
        sl = (slice(*s['k']), slice(*s['j']), slice(*s['i']))
        q = V[s['box']][1][sl].astype(np.float64)
        M = means[s['box']][sl]
        rho, u, T = q[..., 0], q[..., 1:4], q[..., 4]
        w = np.sqrt(rho / M[..., 0])
        vals = {'v1': w * (u[..., 0] - M[..., 1]), 'v2': w * (u[..., 1] - M[..., 2]), 'v3': w * (u[..., 2] - M[..., 3]),
                'Tpp': T - M[..., 4], 'pp': rho * gs['R'] * T - M[..., 5], 'rhop': rho - M[..., 0]}
        for v, a in vals.items():
            parts[v].append(a.ravel())
    tmp = []
    for v, (dt, sc, _, _) in VARS.items():
        p = var_path(L['case'], rec, v)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        (np.concatenate(parts[v]) / sc).astype(dt).tofile(p + '.tmp')
        tmp.append(p)
    for p in tmp:
        os.replace(p + '.tmp', p)


def job_write(jid, recs, case):
    L = json.load(open(os.path.join(paths(case)[0], 'layout.json')))
    means = [np.load(os.path.join(L['work'], 'means', f'means_{m:02d}.npy'), mmap_mode='r') for m in range(len(L['boxes']))]
    times = []
    for r in recs:
        if done_files(case, r):
            continue
        t0 = time.time()
        write_only(r, L, means)
        times.append(time.time() - t0)
        print(f'job {jid}: record {r} {times[-1]:.1f} s', flush=True)
    return len(recs), (float(np.mean(times)) if times else 0.0)


def job(jid, recs, case, ckpt, tag):
    L = json.load(open(os.path.join(paths(case)[0], 'layout.json')))
    work = L['work']
    nb = len(L['boxes'])
    means = [np.load(os.path.join(work, 'means', f'means_{m:02d}.npy'), mmap_mode='r') for m in range(nb)]
    invs = [np.load(os.path.join(work, 'metrics', f'inv_{m:02d}.npy'), mmap_mode='r') for m in range(nb)]
    pdir = os.path.join(work, 'partial', tag, f'job_{jid:03d}')
    os.makedirs(pdir, exist_ok=True)
    stat = os.path.join(pdir, 'done.json')
    done = json.load(open(stat))['records'] if os.path.exists(stat) else []
    shapes = [tuple(m.shape[:3]) for m in means]
    if done:
        acc = [np.load(os.path.join(pdir, f'acc_{m:02d}.npy')) for m in range(nb)]
    else:
        acc = [np.zeros(s + (len(ACC_COLS),)) for s in shapes]

    def save():
        for m in range(nb):
            np.save(os.path.join(pdir, f'acc_{m:02d}.npy.tmp.npy'), acc[m])
        for m in range(nb):
            os.replace(os.path.join(pdir, f'acc_{m:02d}.npy.tmp.npy'), os.path.join(pdir, f'acc_{m:02d}.npy'))
        json.dump({'records': done}, open(stat + '.tmp', 'w'))
        os.replace(stat + '.tmp', stat)

    times, new = [], 0
    for r in recs:
        if r in done:
            continue
        t0 = time.time()
        process(r, L, [np.asarray(m) for m in means], invs, acc, write=not done_files(case, r))
        done.append(r)
        new += 1
        times.append(time.time() - t0)
        print(f'job {jid}: record {r} {times[-1]:.1f} s', flush=True)
        if new % ckpt == 0:
            save()
    if new:
        save()
    return len(done), (float(np.mean(times)) if times else 0.0)


def finalize(case, tag):
    L = json.load(open(os.path.join(paths(case)[0], 'layout.json')))
    work, out = L['work'], paths(case)[0]
    pbase = os.path.join(work, 'partial', tag)
    jdirs = sorted(os.path.join(pbase, d) for d in os.listdir(pbase) if d.startswith('job_'))
    recs = sorted(r for d in jdirs for r in json.load(open(os.path.join(d, 'done.json')))['records'])
    want = [r for r, _ in L['records']]
    assert len(recs) == len(set(recs)), 'a record is counted twice'
    missing = sorted(set(want) - set(recs))
    os.makedirs(os.path.join(out, 's1'), exist_ok=True)
    for m in range(len(L['boxes'])):
        S = sum(np.load(os.path.join(d, f'acc_{m:02d}.npy')) for d in jdirs)
        np.save(os.path.join(out, 's1', f'sums_{m:02d}.npy'), S)
    json.dump({'records': recs, 'n': len(recs), 'missing': missing, 'cols': ACC_COLS},
              open(os.path.join(out, 's1', 'sums.json'), 'w'))
    print(f'finalize: {len(recs)} records summed, {len(missing)} missing')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('case', choices=sorted(CASES))
    ap.add_argument('--setup', action='store_true')
    ap.add_argument('--finalize', action='store_true')
    ap.add_argument('--rec', type=int, nargs=2)
    ap.add_argument('--nw', type=int, default=8)
    ap.add_argument('--ckpt', type=int, default=25)
    ap.add_argument('--tag', default='main', help='partial-sum folder (test runs use their own, e.g. test1)')
    ap.add_argument('--no-s1', action='store_true', help='per-record files only (s1/ already final)')
    a = ap.parse_args()
    if a.setup:
        return setup(a.case, a.nw)
    if a.finalize:
        return finalize(a.case, a.tag)
    import block_pool
    L = json.load(open(os.path.join(paths(a.case)[0], 'layout.json')))
    recs = [r for r, _ in L['records']]
    if a.rec:
        recs = [r for r in recs if a.rec[0] <= r <= a.rec[1]]
    nw = min(a.nw, len(recs))
    size = (len(recs) + nw - 1) // nw
    chunks = [recs[p:p + size] for p in range(0, len(recs), size)]
    if a.no_s1:
        t0 = time.time()
        cost = 6 * GB + 120 * L['n_sub']          # one snapshot (whole box, float32) + float64 temporaries of the sub-boxes
        print(f'{len(recs)} records in {len(chunks)} write-only jobs, estimated {cost / GB:.1f} GB per job', flush=True)
        for jid, (n, tm) in block_pool.run(job_write, [(q, (q, c, a.case)) for q, c in enumerate(chunks)],
                                           lambda k: cost, nw=nw):
            print(f'job {jid} finished: {n} records, {tm:.1f} s per record [{time.time() - t0:.0f}s]', flush=True)
        return
    pbase = os.path.join(L['work'], 'partial', a.tag)
    if os.path.isdir(pbase) and os.listdir(pbase):
        old = json.load(open(os.path.join(pbase, 'jobs.json')))
        if old != chunks:
            raise SystemExit(f'{pbase} holds partial sums of a different record split; use another --tag or '
                             f'delete it')
    os.makedirs(pbase, exist_ok=True)
    json.dump(chunks, open(os.path.join(pbase, 'jobs.json'), 'w'))
    jobs = [(q, (q, c, a.case, a.ckpt, a.tag)) for q, c in enumerate(chunks)]
    npt = sum(L['box_points'])
    # private memory per job: the sums (float64) + one box's temporaries (record 0 of C50b: 16.4 GB peak RSS, of
    # which ~7.6 GB are the shared, file-backed means and metrics)
    cost = npt * len(ACC_COLS) * 8 + 700 * max(L['box_points'])
    t0 = time.time()
    print(f'{len(recs)} records in {len(jobs)} jobs, estimated {cost / GB:.1f} GB per job', flush=True)
    for jid, (n, tm) in block_pool.run(job, jobs, lambda k: cost, nw=nw):
        print(f'job {jid} finished: {n} records, {tm:.1f} s per record [{time.time() - t0:.0f}s]', flush=True)


if __name__ == '__main__':
    main()
