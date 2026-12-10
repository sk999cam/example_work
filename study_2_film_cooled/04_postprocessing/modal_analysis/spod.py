#!/usr/bin/env python3
"""Joint (v, T'') SPOD of the near-wall snapshots on the stored R3 sub-boxes, and the exact share of every mode
(PLAN.md, Step 3; write_up/framework/paper_maths.tex sec:spod, app:spod).

    python3 spod.py c50b --prep            # per-point means, S*, batch stress, dV, regions -> WORK/<case>/spod/aux.npy
    python3 spod.py c50b --pass1           # cross-spectral matrices M(f) = Q^H W Q / Nb, chunk by chunk (restartable)
    python3 spod.py c50b --eig             # lambda_m(f), Theta(f)
    python3 spod.py c50b --pass2           # modes, group fields, region tables (restartable)
    python3 spod.py c50b --pass2 --chunks 0 0      # one chunk only (test; the Parseval check is printed per chunk)

Data: v_i = (rho/rho_bar)^1/2 u''_i (3) and T'' from reader.py, float32, every stored point (n_sub).
Blocks: N = 128 records, Hann window (periodic), >= 50 % overlap. The record times have gaps at job restarts
(C50b: after records 367, 737, 1102, of 1.92, 1.80, 1.11 record intervals), so no block spans a gap: each gap-free
segment holds ceil((len - N) / (N/2)) + 1 blocks with evenly spaced starts; a segment shorter than N is not used.
FFT scaling: q_hat(f_k) = sqrt(c_k) X_k / (N sqrt(<w^2>)), c_k = 2 for 0 < k < N/2, else 1, so that, per block,
sum_k Re(q_hat_a q_hat_b*) = <w^2 x_a x_b> / <w^2> (Parseval, exact): lambda is variance per frequency bin.
Norm (user 2026-11-05): v / U_inf and T'' / (T0_fs - T0_cool) weighted equally, times cell volume, R3 points only
(stored points outside R3 have weight 0 but get mode values).
SPOD: M(f) = Q(f)^H W Q(f) / Nb (Nb x Nb), M Theta = Theta Lambda, psi = Q Theta Lambda^-1/2 / Nb^1/2, so
sum_m lambda_m psi_m psi_m^H = Q Q^H / Nb exactly at every point, inside or outside R3.
Per point, mode m, frequency f, the stress share is lambda_m Re(psi_a psi_b*) for a, b in (v1, v2, v3, T''):
  10 components: v1v1 v2v2 v3v3 v1v2 v1v3 v2v3 v1T v2T v3T TT   (rho_bar <v_a v_b> = <rho u''_a u''_b> exactly;
  the v T'' terms carry (rho/rho_bar)^1/2 on u'' and are not exactly <rho u'' T''> / rho_bar)
  mu_eff share = -rho_bar R_m:S* / (2 |S*|^2) at strained points (|S*| > 0.05 U/D, as meff_*/compare.py), else 0.
Outputs (OUT/<case>/spod/):
  spod.json                   blocks, frequencies (St = f D / U_inf), bands, mode groups, weights
  lam.npy (nf, Nb), theta.npy (nf, Nb, Nb)       the time coefficient of mode m in block b is sqrt(Nb lam) conj(theta[b, m])
  modes/<var>/psi_f<kk>_m<m>.bin                  complex64 on the stored sub-boxes, leading K modes at every f
  groups/<band>_<mgroup>.bin                      float32 (n_sub, 10): stress components summed over the bins of the
                                                  band and the modes of the group; all groups add up to the windowed
                                                  covariance at every point
  tables.npz                  per (f, m, region): integral of mu_m over the strained volume and of rho_bar x the 10
                              components over the volume (the region's stored points); region constants from --prep
"""
import argparse, glob, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from nm_io import layout, paths, D, U_INF, T0_FS, T0_COOL  # noqa: E402

NFFT = 128
SVARS = ['v1', 'v2', 'v3', 'Tpp']
SCALE = [U_INF, U_INF, U_INF, T0_FS - T0_COOL]
COMP = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3), (3, 3)]
CNAME = ['v1v1', 'v2v2', 'v3v3', 'v1v2', 'v1v3', 'v2v3', 'v1T', 'v2T', 'v3T', 'TT']
MULT = np.array([1, 1, 1, 2, 2, 2], np.float64)   # R:S* with symmetric off-diagonals
SMIN = 0.05 * U_INF / D
ST_ALIAS = 7.45 - 5.0                             # coolant tone St 7.45 aliased by the 5 U/D sampling
BANDS = [('B0', 0.0, 0.2), ('B1', 0.2, 0.6), ('B2', 0.6, 1.2), ('B3', 1.2, 2.6)]
MGROUPS = ['m1', 'm2', 'm3', 'mrest']
K_MODES = 3
AUX = ['rho', 'Sxx', 'Syy', 'Szz', 'Sxy', 'Sxz', 'Syz', 'S2', 'Rxx', 'Ryy', 'Rzz', 'Rxy', 'Rxz', 'Ryz', 'dV', 'r2', 'reg']


def dirs(case):
    out, work = paths(case)
    return os.path.join(out, 'spod'), os.path.join(work, 'spod')


# ---------------------------------------------------------------------------------------------------
# prep: per stored point
# ---------------------------------------------------------------------------------------------------
def prep(case):
    from fd_ops_f import metrics
    from tke_io_f import read_stat3_cols, load_case
    from tke_budget import read_region_boxes
    from reader import xyz_box
    from nm_io import r3_mask
    L = layout(case)
    so, sw = dirs(case)
    os.makedirs(so, exist_ok=True)
    os.makedirs(sw, exist_ok=True)
    run, sfx = L['run'], f'_b{L["batch"]:03d}'
    _, bl = load_case(run)
    regions = read_region_boxes(os.path.join(run, 'regions.txt'))
    assert len(regions) <= 16
    cols = ['rho', 'rhou', 'rhov', 'rhow', 'rhouu', 'rhovv', 'rhoww', 'rhouv', 'rhouw', 'rhovw']
    A = np.lib.format.open_memmap(os.path.join(sw, 'aux.npy'), 'w+', np.float32, (L['n_sub'], len(AUX)))
    p = 0
    for s in L['subboxes']:
        m = s['box']
        bx = L['boxes'][m]
        sl = (slice(*s['k']), slice(*s['j']), slice(*s['i']))
        Mb = np.load(os.path.join(L['work'], 'means', f'means_{m:02d}.npy'), mmap_mode='r')
        Mq = np.asarray(Mb[sl], np.float64)
        G = Mq[..., 12:21].reshape(Mq.shape[:3] + (3, 3))
        S = 0.5 * (G + np.swapaxes(G, -1, -2))
        tr = np.trace(S, axis1=-2, axis2=-1)
        for a in range(3):
            S[..., a, a] -= tr / 3
        Cs, meta = read_stat3_cols(run, bl[bx[0]], sfx, cols)
        bs = (slice(bx[5] - 1, bx[6]), slice(bx[3] - 1, bx[4]), slice(bx[1] - 1, bx[2]))
        g = {c: (Cs[c][bs] / meta['mean_time'])[sl] for c in cols}
        del Cs
        r = g['rho']
        U = [g['rhou'] / r, g['rhov'] / r, g['rhow'] / r]
        X = xyz_box(run, m)
        dV = np.abs(metrics(X)['J'])[sl]
        r2 = r3_mask(X[sl])
        K, J, I = np.meshgrid(np.arange(s['k'][0], s['k'][1]) + bx[5], np.arange(s['j'][0], s['j'][1]) + bx[3],
                              np.arange(s['i'][0], s['i'][1]) + bx[1], indexing='ij')
        reg = np.zeros(K.shape, np.int32)
        for ri, (rn, rboxes) in enumerate(regions):
            for rb in rboxes:
                if rb[0] == bx[0]:
                    reg |= (((I >= rb[1]) & (I <= rb[2]) & (J >= rb[3]) & (J <= rb[4]) & (K >= rb[5]) & (K <= rb[6]))
                            .astype(np.int32) << ri)
        f = np.empty(r.shape + (len(AUX),))
        f[..., 0] = Mq[..., 0]
        for c, (a, b) in enumerate([(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]):
            f[..., 1 + c] = S[..., a, b]
            f[..., 8 + c] = g[['rhouu', 'rhovv', 'rhoww', 'rhouv', 'rhouw', 'rhovw'][c]] / r - U[a] * U[b]
        f[..., 7] = np.einsum('...ij,...ij', S, S)
        f[..., 14], f[..., 15], f[..., 16] = dV, r2, reg
        A[p:p + s['n']] = f.reshape(-1, len(AUX))
        p += s['n']
        print(f'sub-box of box {m}: {s["n"]} points', flush=True)
    A.flush()
    # region constants
    a = np.asarray(A)
    rho, S, S2, R, dV, reg = a[:, 0], a[:, 1:7].astype(np.float64), a[:, 7], a[:, 8:14], a[:, 14], a[:, 16].astype(int)
    strained = S2 > SMIN ** 2
    mu_b = np.where(strained, -rho * (R * S * MULT).sum(1) / (2 * np.maximum(S2, 1e-30)), 0.0)
    rc = {}
    for ri, (rn, _) in enumerate(regions):
        k = (reg >> ri) & 1 == 1
        rc[rn] = dict(V=float(dV[k].sum()), V_r2=float((dV * a[:, 15])[k].sum()), V_strained=float(dV[k & strained].sum()),
                      mu_batch=float((mu_b * dV)[k].sum()),
                      rhoR_batch=[float((rho * R[:, c] * dV)[k].sum()) for c in range(6)])
    json.dump(dict(regions=[rn for rn, _ in regions], constants=rc, aux_cols=AUX), open(os.path.join(so, 'regions.json'), 'w'),
              indent=1)
    print(json.dumps(rc, indent=1))


# ---------------------------------------------------------------------------------------------------
# blocks and frequencies
# ---------------------------------------------------------------------------------------------------
def blocks(L):
    r = np.array(L['records'])
    t = r[:, 1]
    d = np.diff(t)
    dt = float(np.median(d))
    cut = np.where(d > 1.05 * dt)[0]
    segs = np.split(np.arange(len(t)), cut + 1)
    starts = []
    for sg in segs:
        n = len(sg)
        if n < NFFT:
            continue
        nb = int(np.ceil((n - NFFT) / (NFFT / 2))) + 1
        starts += [int(sg[0] + round(x)) for x in np.linspace(0, n - NFFT, nb)]
    return dt, [[int(sg[0]), int(sg[-1])] for sg in segs], starts


def setup_json(case, L):
    so, _ = dirs(case)
    dt, segs, starts = blocks(L)
    nf = NFFT // 2 + 1
    st = np.arange(nf) / (NFFT * dt) * D / U_INF
    dst = st[1]
    band = []
    for k in range(nf):
        if abs(st[k] - ST_ALIAS) <= 2.5 * dst:
            band.append('ALIAS')
            continue
        band.append(next(b for b, lo, hi in BANDS if lo <= st[k] < hi))
    J = dict(nfft=NFFT, dt=dt, segments=segs, block_starts=starts, nb=len(starts), St=st.tolist(), band=band,
             bands=[b for b, _, _ in BANDS] + ['ALIAS'], band_edges=BANDS, St_alias=ST_ALIAS, mgroups=MGROUPS,
             K_modes=K_MODES, vars=SVARS, scale=SCALE, comps=CNAME, smin=SMIN, window='hann (periodic)',
             records_used=int(sum(1 for i in range(len(L['records'])) if any(s <= i < s + NFFT for s in starts))))
    json.dump(J, open(os.path.join(so, 'spod.json'), 'w'), indent=1)
    return J


# ---------------------------------------------------------------------------------------------------
# one chunk of points: read, transform
# ---------------------------------------------------------------------------------------------------
def read_chunk(case, L, p0, p1):
    recs = [int(r) for r, _ in L['records']]
    out = np.empty((len(SVARS), len(recs), p1 - p0), np.float32)
    from nm_io import var_path
    for v, var in enumerate(SVARS):
        for n, rec in enumerate(recs):
            out[v, n] = np.fromfile(var_path(case, rec, var), '<f4', count=p1 - p0, offset=4 * p0)
    return out


def transform(X, J):
    """X (4, nrec, P) -> Q (nf, Nb, 4 P) complex64, scaled (module doc)."""
    import scipy.fft as sf
    from scipy.signal.windows import hann
    w = hann(NFFT, sym=False)
    c = np.full(NFFT // 2 + 1, 2.0)
    c[0] = c[-1] = 1.0
    fac = (np.sqrt(c) / (NFFT * np.sqrt(np.mean(w ** 2)))).astype(np.float32)
    nv, _, P = X.shape
    Q = np.empty((NFFT // 2 + 1, J['nb'], nv * P), np.complex64)
    for b, s in enumerate(J['block_starts']):
        F = sf.rfft(X[:, s:s + NFFT, :] * w[None, :, None].astype(np.float32), axis=1, workers=16)  # (4, nf, P)
        F *= fac[None, :, None]
        Q[:, b, :] = np.transpose(F, (1, 0, 2)).reshape(F.shape[1], nv * P)
    return Q


def chunks(L, size):
    n = L['n_sub']
    return [(p, min(p + size, n)) for p in range(0, n, size)]


def weights(aux):
    w = aux[:, 14] * aux[:, 15]
    return np.concatenate([w / s ** 2 for s in SCALE]).astype(np.float64)


# ---------------------------------------------------------------------------------------------------
# pass 1, eig, pass 2
# ---------------------------------------------------------------------------------------------------
def run_chunks(case, L, J, size, sel, kind, fn):
    _, sw = dirs(case)
    aux = np.load(os.path.join(sw, 'aux.npy'), mmap_mode='r')
    ch = chunks(L, size)
    todo = [c for c in range(len(ch)) if (sel is None or sel[0] <= c <= sel[1])
            and not os.path.exists(os.path.join(sw, f'{kind}_c{c:03d}.done'))]
    print(f'{kind}: {len(todo)} of {len(ch)} chunks of {size} points to do', flush=True)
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
        print(f'{kind} chunk {c} ({p0}-{p1}): waited {tr:.0f} s for the read, total {time.time() - t0:.0f} s', flush=True)
        del X


def pass1(case, L, J, size, sel):
    _, sw = dirs(case)

    def fn(c, p0, p1, X, aux):
        Q = transform(X, J)
        w = weights(aux)
        M = np.empty((Q.shape[0], J['nb'], J['nb']), np.complex128)
        for k in range(Q.shape[0]):
            q = Q[k].astype(np.complex128)
            M[k] = (q * w[None, :]).conj() @ q.T
        np.save(os.path.join(sw, f'p1_c{c:03d}.npy'), M)
    run_chunks(case, L, J, size, sel, 'p1', fn)


def pass1c(case, L, J, size, sel, nthreads=8):
    """As pass1, but the time-segment matrix of each field separately: M_a = Q_a^H W_a Q_a (a = v1, v2, v3, Tpp), so
    that M = sum_a M_a and the matrix of any combination of fields is the sum of its members (comp_spod.py).
    Writes WORK/spod/p1c_c###.npy (4, nf, Nb, Nb) per chunk and, when all chunks exist, OUT/spod/M_comp.npy
    (4, nf, Nb, Nb) complex128 = sum over chunks / Nb, the same normalisation as eig()."""
    so, sw = dirs(case)

    def fn(c, p0, p1, X, aux):
        Q = transform(X, J)                                       # (nf, Nb, 4 P)
        P = p1 - p0
        w = weights(aux).reshape(len(SVARS), P)
        nf = Q.shape[0]
        M = np.empty((len(SVARS), nf, J['nb'], J['nb']), np.complex128)

        def one(k):
            q = Q[k].astype(np.complex128).reshape(J['nb'], len(SVARS), P)
            for a in range(len(SVARS)):
                qa = q[:, a, :]
                M[a, k] = (qa * w[a][None, :]).conj() @ qa.T
        with ThreadPoolExecutor(nthreads) as ex:
            list(ex.map(one, range(nf)))
        np.save(os.path.join(sw, f'p1c_c{c:03d}.npy'), M)
    run_chunks(case, L, J, size, sel, 'p1c', fn)
    n = len(chunks(L, size))
    fs = sorted(glob.glob(os.path.join(sw, 'p1c_c*.npy')))
    if len(fs) == n:
        M = sum(np.load(f) for f in fs) / J['nb']
        np.save(os.path.join(so, 'M_comp.npy'), M)
        print(f'M_comp.npy written ({n} chunks)', flush=True)


QBINS = [1, 2, 7, 17]      # frequency bins whose Fourier coefficients are kept for the mode comparison


def qbin_path(case, k):
    return os.path.join(dirs(case)[1], 'qbins', f'q_f{k:02d}.bin')


def passq(case, L, J, size, sel, kbins=QBINS):
    """Keep the scaled Fourier coefficients of every time segment at the bins kbins: WORK/spod/qbins/q_f##.bin,
    complex64 (Nb, 4, n_sub), same scaling as transform(). Any SPOD mode of any field combination at these bins is
    then psi = Q_S^T theta_S / sqrt(Nb lambda_S) (comp_modes.py), with no further snapshot read."""
    n = L['n_sub']
    os.makedirs(os.path.dirname(qbin_path(case, 0)), exist_ok=True)
    for k in kbins:
        p = qbin_path(case, k)
        if not os.path.exists(p):
            with open(p, 'wb') as fh:
                fh.truncate(J['nb'] * len(SVARS) * n * 8)
    json.dump({'bins': list(kbins), 'St': [J['St'][k] for k in kbins], 'shape': [J['nb'], len(SVARS), n],
               'dtype': 'complex64', 'vars': SVARS, 'scaling': 'spod.transform (Hann, one-sided, per-bin variance)'},
              open(os.path.join(os.path.dirname(qbin_path(case, 0)), 'qbins.json'), 'w'), indent=1)

    def fn(c, p0, p1, X, aux):
        Q = transform(X, J)                                       # (nf, Nb, 4 P)
        for k in kbins:
            mm = np.memmap(qbin_path(case, k), np.complex64, 'r+', shape=(J['nb'], len(SVARS), n))
            mm[:, :, p0:p1] = Q[k].reshape(J['nb'], len(SVARS), p1 - p0)
            mm.flush()
            del mm
    run_chunks(case, L, J, size, sel, 'pq', fn)


def eig(case, L, J, size):
    so, sw = dirs(case)
    n = len(chunks(L, size))
    fs = sorted(glob.glob(os.path.join(sw, 'p1_c*.npy')))
    assert len(fs) == n, f'{len(fs)} of {n} pass-1 chunks'
    M = sum(np.load(f) for f in fs) / J['nb']
    nf = M.shape[0]
    lam = np.empty((nf, J['nb']))
    th = np.empty((nf, J['nb'], J['nb']), np.complex128)
    for k in range(nf):
        Mk = 0.5 * (M[k] + M[k].conj().T)
        e, V = np.linalg.eigh(Mk)
        o = np.argsort(e)[::-1]
        lam[k], th[k] = e[o], V[:, o]
    np.save(os.path.join(so, 'lam.npy'), lam)
    np.save(os.path.join(so, 'theta.npy'), th)
    st = np.array(J['St'])
    print(f'{"St":>6s} {"band":>5s} {"lam1/sum":>8s} {"lam2/sum":>8s} {"sum (weighted variance/bin)":>28s}')
    for k in range(nf):
        s = lam[k].sum()
        print(f'{st[k]:6.3f} {J["band"][k]:>5s} {lam[k, 0] / s:8.3f} {lam[k, 1] / s:8.3f} {s:28.4e}')
    print('min eigenvalue / max:', float(lam.min() / lam.max()))


def pass2(case, L, J, size, sel):
    so, sw = dirs(case)
    lam = np.load(os.path.join(so, 'lam.npy'))
    th = np.load(os.path.join(so, 'theta.npy'))
    nf, nb = lam.shape
    R = json.load(open(os.path.join(so, 'regions.json')))['regions']
    nr = len(R)
    n = L['n_sub']
    gnames = [f'{b}_{g}' for b in J['bands'] for g in MGROUPS]
    os.makedirs(os.path.join(so, 'groups'), exist_ok=True)
    for g in gnames:
        p = os.path.join(so, 'groups', f'{g}.bin')
        if not os.path.exists(p):
            with open(p, 'wb') as fh:
                fh.truncate(n * 10 * 4)
    for var in SVARS:
        os.makedirs(os.path.join(so, 'modes', var), exist_ok=True)
        for k in range(nf):
            for m in range(K_MODES):
                p = os.path.join(so, 'modes', var, f'psi_f{k:02d}_m{m + 1}.bin')
                if not os.path.exists(p):
                    with open(p, 'wb') as fh:
                        fh.truncate(n * 8)
    proj = [th[k] / np.sqrt(nb * np.maximum(lam[k], 1e-300))[None, :] for k in range(nf)]
    gidx = {(J['bands'].index(J['band'][k]), m): J['bands'].index(J['band'][k]) * len(MGROUPS) + min(m, 3)
            for k in range(nf) for m in range(nb)}

    def fn(c, p0, p1, X, aux):
        P = p1 - p0
        Q = transform(X, J)
        rho, S, S2 = aux[:, 0], aux[:, 1:7], aux[:, 7]
        strained = S2 > SMIN ** 2
        fmu = np.where(strained, -rho / (2 * np.maximum(S2, 1e-30)), 0.0)
        reg = aux[:, 16].astype(np.int64)
        Wr = np.stack([((reg >> ri) & 1) * aux[:, 14] for ri in range(nr)], 1)        # dV per region
        Wrr = Wr * rho[:, None]
        T_mu = np.zeros((nf, nb, nr))
        T_c = np.zeros((nf, nb, nr, 10))
        G = np.zeros((len(gnames), P, 10), np.float32)
        for k in range(nf):
            psi = (Q[k].T.astype(np.complex128) @ proj[k]).reshape(4, P, nb)
            for m in range(K_MODES):
                for v, var in enumerate(SVARS):
                    mm = np.memmap(os.path.join(so, 'modes', var, f'psi_f{k:02d}_m{m + 1}.bin'), np.complex64, 'r+',
                                   shape=(n,))
                    mm[p0:p1] = psi[v, :, m]
                    del mm
            C = np.empty((P, nb, 10))
            for q, (a, b) in enumerate(COMP):
                C[..., q] = lam[k][None, :] * (psi[a] * psi[b].conj()).real
            mu = fmu[:, None] * (C[..., :6] * (S * MULT)[:, None, :]).sum(-1)
            T_mu[k] = mu.T @ Wr
            T_c[k] = np.einsum('pmq,pr->mrq', C, Wrr)
            b = J['bands'].index(J['band'][k])
            for m in range(nb):
                G[b * len(MGROUPS) + min(m, 3)] += C[:, m, :].astype(np.float32)
            del psi, C, mu
        for g, name in enumerate(gnames):
            mm = np.memmap(os.path.join(so, 'groups', f'{name}.bin'), np.float32, 'r+', shape=(n, 10))
            mm[p0:p1] = G[g]
            del mm
        # Parseval check at 300 points: sum of all groups = windowed covariance of the blocks
        from scipy.signal.windows import hann
        w2 = hann(NFFT, sym=False) ** 2
        rng = np.random.default_rng(c)
        pts = rng.choice(P, min(300, P), replace=False)
        ref = np.zeros((len(pts), 10))
        for s in J['block_starts']:
            x = X[:, s:s + NFFT, pts].astype(np.float64)
            for q, (a, b) in enumerate(COMP):
                ref[:, q] += (w2[:, None] * x[a] * x[b]).mean(0) / w2.mean()
        ref /= nb
        tot = G[:, pts, :].sum(0)
        scale = np.array([ref[:, [0, 1, 2]].sum(1).max()] * 6 + [np.sqrt(ref[:, [0, 1, 2]].sum(1).max() * ref[:, 9].max())] * 3
                         + [ref[:, 9].max()])
        err = float((np.abs(tot - ref) / scale).max())
        np.savez(os.path.join(sw, f'p2_c{c:03d}.npz'), T_mu=T_mu, T_c=T_c, parseval=err)
        print(f'   chunk {c}: Parseval max error {err:.1e} (float32 sums)', flush=True)
    run_chunks(case, L, J, size, sel, 'p2', fn)
    fs = sorted(glob.glob(os.path.join(sw, 'p2_c*.npz')))
    if len(fs) == len(chunks(L, size)):
        T_mu = sum(np.load(f)['T_mu'] for f in fs)
        T_c = sum(np.load(f)['T_c'] for f in fs)
        par = max(float(np.load(f)['parseval']) for f in fs)
        np.savez(os.path.join(so, 'tables.npz'), mu=T_mu, comps=T_c, regions=np.array(R), comp_names=np.array(CNAME),
                 parseval_max=par)
        print(f'tables.npz written ({len(fs)} chunks), Parseval max error {par:.1e}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('case')
    ap.add_argument('--prep', action='store_true')
    ap.add_argument('--pass1', action='store_true')
    ap.add_argument('--eig', action='store_true')
    ap.add_argument('--pass1c', action='store_true', help='time-segment matrix per field (comp_spod.py)')
    ap.add_argument('--pass2', action='store_true')
    ap.add_argument('--passq', action='store_true', help='keep Fourier coefficients at QBINS (comp_modes.py)')
    ap.add_argument('--chunk', type=int, default=500000)
    ap.add_argument('--chunks', type=int, nargs=2, default=None)
    a = ap.parse_args()
    L = layout(a.case)
    if a.prep:
        prep(a.case)
    J = setup_json(a.case, L)
    if a.prep:
        print(f'blocks: {J["nb"]} (starts {J["block_starts"]}), segments {J["segments"]}, records used '
              f'{J["records_used"]} of {len(L["records"])}; St step {J["St"][1]:.4f}, alias bins '
              f'{[k for k, b in enumerate(J["band"]) if b == "ALIAS"]}')
    if a.pass1:
        pass1(a.case, L, J, a.chunk, a.chunks)
    if a.eig:
        eig(a.case, L, J, a.chunk)
    if a.pass1c:
        pass1c(a.case, L, J, a.chunk, a.chunks)
    if a.pass2:
        pass2(a.case, L, J, a.chunk, a.chunks)
    if a.passq:
        passq(a.case, L, J, a.chunk, a.chunks)


if __name__ == '__main__':
    main()
