#!/usr/bin/env python3
"""Multi-resolution DMD of the near-wall snapshots on R3, for viewing modes (PLAN.md; Kutz, Fu & Brunton 2016).
The mu_eff attribution uses SPOD (spod.py, shares.py); mrDMD only finds time-local oscillations to look at.

    python3 mrdmd.py c50b --gram          # temporal Gram matrix X^T W X (all records), chunk by chunk (restartable)
    python3 mrdmd.py c50b --dmd           # POD of the Gram matrix, then mrDMD per gap-free segment -> modes table
    python3 mrdmd.py c50b --project       # spatial modes of the listed mrDMD modes (one more read of the data)

Data and norm as spod.py: x = (v1, v2, v3, T''), weight dV (R3 points) / scale^2, scale U_inf for v and
T0_fs - T0_cool for T''. Method of snapshots: G = X^T W X = V S^2 V^T; POD time coefficients A = S V^T (r x T),
r = modes holding 99.5 % of the energy (at most 400). mrDMD works on A, one gap-free segment at a time (DMD needs a
uniform time step; C50b has gaps after records 367, 737 and 1102). Level l splits the segment into 2^l windows; in
each window exact DMD (rank = min(r, window - 1), 99.9 % of the window energy) gives eigenvalues mu = exp(omega dt);
modes with |Im omega| / 2 pi below 2 cycles per window are kept at that level and their reconstruction is
subtracted before the next level. The last level (window >= 12 records) keeps every mode.
Each kept mode: level, window (records), St = Im(omega) D / (2 pi U_inf) (>= 0, pairs merged), growth rate
Re(omega) D / U_inf, amplitude ||b phi||_W (weighted norm of the mode's mean contribution in its window) and the
POD-space mode. The spatial mode is X V S^-1 phi_pod, computed by --project for the modes in project.json.
Outputs: WORK/<case>/mrdmd/g_c###.npy, OUT/<case>/mrdmd/{pod.npz, modes.npz, modes.txt, phi_<id>.bin}.
"""
import argparse, glob, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from nm_io import layout, paths, D, U_INF  # noqa: E402
from spod import SVARS, SCALE, read_chunk, chunks, weights, blocks  # noqa: E402

CHUNK = 500_000
EFRAC, RMAX = 0.995, 400
WIN_MIN, CYCLES = 12, 2.0


def dirs(case):
    out, work = paths(case)
    return os.path.join(out, 'mrdmd'), os.path.join(work, 'mrdmd')


def loop(case, L, kind, fn):
    so, sw = dirs(case)
    os.makedirs(so, exist_ok=True)
    os.makedirs(sw, exist_ok=True)
    aux = np.load(os.path.join(paths(case)[1], 'spod', 'aux.npy'), mmap_mode='r')
    ch = chunks(L, CHUNK)
    todo = [c for c in range(len(ch)) if not os.path.exists(os.path.join(sw, f'{kind}_c{c:03d}.done'))]
    print(f'{kind}: {len(todo)} of {len(ch)} chunks to do', flush=True)
    if not todo:
        return
    ex = ThreadPoolExecutor(1)
    nxt = ex.submit(read_chunk, case, L, *ch[todo[0]])
    for q, c in enumerate(todo):
        t0 = time.time()
        X = nxt.result()
        tr = time.time() - t0
        if q + 1 < len(todo):
            nxt = ex.submit(read_chunk, case, L, *ch[todo[q + 1]])
        p0, p1 = ch[c]
        fn(c, p0, p1, X, np.asarray(aux[p0:p1], np.float64))
        open(os.path.join(sw, f'{kind}_c{c:03d}.done'), 'w').write('')
        print(f'{kind} chunk {c}: waited {tr:.0f} s for the read, total {time.time() - t0:.0f} s', flush=True)
        del X


def gram(case, L):
    _, sw = dirs(case)

    def fn(c, p0, p1, X, aux):
        w = np.sqrt(weights(aux)).astype(np.float32)                         # (4 P)
        Y = (X.transpose(1, 0, 2).reshape(X.shape[1], -1) * w[None, :]).astype(np.float64)
        np.save(os.path.join(sw, f'g_c{c:03d}.npy'), Y @ Y.T)
    loop(case, L, 'g', fn)


def dmd_window(A, dt, rank_frac=0.999):
    """exact DMD of A (r x n) -> eigenvalues mu, modes Phi (r x k), amplitudes b.
    Rank k <= (n - 1) / 3, so the window is not fitted exactly by many damped modes that cancel; amplitudes minimise
    ||A - Phi diag(b) Vandermonde(mu)||_F over all snapshots of the window (Jovanovic, Schmid & Nichols 2014)."""
    X0, X1 = A[:, :-1], A[:, 1:]
    U, s, Vh = np.linalg.svd(X0, full_matrices=False)
    e = np.cumsum(s ** 2) / np.sum(s ** 2)
    k = int(np.searchsorted(e, rank_frac) + 1)
    k = max(1, min(k, (X0.shape[1]) // 3))
    U, s, Vh = U[:, :k], s[:k], Vh[:k]
    At = U.conj().T @ X1 @ Vh.conj().T / s
    mu, Wt = np.linalg.eig(At)
    Phi = X1 @ Vh.conj().T / s @ Wt
    Vd = mu[:, None] ** np.arange(A.shape[1])[None, :]
    P = (Phi.conj().T @ Phi) * np.conj(Vd @ Vd.conj().T)
    q = np.conj(np.diag(Vd @ A.conj().T @ Phi))
    b = np.linalg.solve(P, q)
    return mu, Phi, b


def mrdmd(A, dt, t0, seg_id, out):
    """A (r x n) for one segment; appends kept modes to out."""
    n = A.shape[1]
    R = A.astype(np.complex128).copy()
    lev = 0
    while True:
        nw = 2 ** lev
        w = n // nw
        if w < WIN_MIN:
            break
        last = (n // (2 ** (lev + 1))) < WIN_MIN
        Rn = R.copy()
        for j in range(nw):
            a, b_ = j * w, (n if j == nw - 1 else (j + 1) * w)
            Aw = R[:, a:b_]
            mu, Phi, amp = dmd_window(Aw, dt)
            om = np.log(mu.astype(complex)) / dt
            fcut = CYCLES / ((b_ - a) * dt)
            keep = np.ones(len(mu), bool) if last else np.abs(om.imag) / (2 * np.pi) <= fcut
            if not keep.any():
                continue
            tt = np.arange(b_ - a) * dt
            rec = Phi[:, keep] @ (amp[keep, None] * np.exp(om[keep, None] * tt[None, :]))
            Rn[:, a:b_] -= rec
            for i in np.where(keep)[0]:
                if om[i].imag < -1e-12 * abs(om[i]):
                    continue                                            # conjugate of a kept mode
                dyn = amp[i] * np.exp(om[i] * tt)
                amp_n = np.linalg.norm(Phi[:, i]) * np.sqrt(np.mean(np.abs(dyn) ** 2)) * (np.sqrt(2) if om[i].imag > 0 else 1)
                out.append(dict(seg=seg_id, level=lev, rec0=int(t0 + a), rec1=int(t0 + b_ - 1),
                                St=float(abs(om[i].imag) / (2 * np.pi) * D / U_INF), growth=float(om[i].real * D / U_INF),
                                amp=float(amp_n), phi=Phi[:, i] * amp[i]))
        R = Rn
        lev += 1
        if last:
            break


def dmd(case, L):
    so, sw = dirs(case)
    fs = sorted(glob.glob(os.path.join(sw, 'g_c*.npy')))
    nch = len(chunks(L, CHUNK))
    assert len(fs) == nch, f'{len(fs)} of {nch} Gram chunks'
    G = sum(np.load(f) for f in fs)
    G = 0.5 * (G + G.T)
    ev, V = np.linalg.eigh(G)
    o = np.argsort(ev)[::-1]
    ev, V = np.maximum(ev[o], 0), V[:, o]
    e = np.cumsum(ev) / ev.sum()
    r = min(int(np.searchsorted(e, EFRAC) + 1), RMAX)
    s = np.sqrt(ev[:r])
    A = s[:, None] * V[:, :r].T                                         # (r, T)
    np.savez(os.path.join(so, 'pod.npz'), ev=ev, V=V[:, :r], r=r)
    print(f'POD: {G.shape[0]} records, r = {r} modes hold {e[r - 1]:.4f} of the energy; mode 1 {ev[0] / ev.sum():.4f}')
    dt, segs, _ = blocks(L)
    dt_D = dt                                                           # seconds
    out = []
    for sid, (a, b) in enumerate(segs):
        if b - a + 1 < 2 * WIN_MIN:
            continue
        mrdmd(A[:, a:b + 1], dt_D, a, sid, out)
    tot = np.mean(np.sum(A ** 2, 0))
    keys = ['seg', 'level', 'rec0', 'rec1', 'St', 'growth', 'amp']
    np.savez(os.path.join(so, 'modes.npz'), **{k: np.array([m[k] for m in out]) for k in keys},
             phi=np.array([m['phi'] for m in out]), energy_ref=tot)
    with open(os.path.join(so, 'modes.txt'), 'w') as fh:
        fh.write(f'# mrDMD modes ({case}): r = {r} POD modes ({e[r - 1]:.3f} of the energy); {len(out)} modes.\n'
                 '# amp^2/E = mean squared norm of the mode in its window / mean energy per record (POD space). DMD modes\n'
                 '# are not orthogonal, so amp^2/E is a size for ranking, not an energy share (values near 1 occur).\n')
        fh.write(f'{"id":>5s} {"seg":>3s} {"lev":>3s} {"records":>11s} {"St":>7s} {"growth":>8s} {"amp^2/E":>8s}\n')
        for i in np.argsort([-m['amp'] for m in out]):
            m = out[i]
            fh.write(f'{i:5d} {m["seg"]:3d} {m["level"]:3d} {m["rec0"]:5d}-{m["rec1"]:<5d} {m["St"]:7.3f} '
                     f'{m["growth"]:8.3f} {m["amp"] ** 2 / tot:8.4f}\n')
    print(open(os.path.join(so, 'modes.txt')).read()[:6000])


def project(case, L):
    """spatial modes X V S^-1 phi for the ids in OUT/<case>/mrdmd/project.json (list of mode ids)."""
    so, sw = dirs(case)
    ids = json.load(open(os.path.join(so, 'project.json')))
    P = np.load(os.path.join(so, 'pod.npz'))
    M = np.load(os.path.join(so, 'modes.npz'))
    s = np.sqrt(P['ev'][:int(P['r'])])
    C = (P['V'] / s[None, :]) @ M['phi'][ids].T                        # (T, nid): x_mode = X C
    n = L['n_sub']
    for i in ids:
        for var in SVARS:
            p = os.path.join(so, f'phi_{i}_{var}.bin')
            if not os.path.exists(p):
                with open(p, 'wb') as fh:
                    fh.truncate(n * 8)

    def fn(c, p0, p1, X, aux):
        for v, var in enumerate(SVARS):
            Y = X[v].T.astype(np.float64) @ C                                # (P, nid)
            for q, i in enumerate(ids):
                mm = np.memmap(os.path.join(so, f'phi_{i}_{var}.bin'), np.complex64, 'r+', shape=(n,))
                mm[p0:p1] = Y[:, q]
                del mm
    loop(case, L, 'proj', fn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('case')
    ap.add_argument('--gram', action='store_true')
    ap.add_argument('--dmd', action='store_true')
    ap.add_argument('--project', action='store_true')
    a = ap.parse_args()
    L = layout(a.case)
    if a.gram:
        gram(a.case, L)
    if a.dmd:
        dmd(a.case, L)
    if a.project:
        project(a.case, L)


if __name__ == '__main__':
    main()
