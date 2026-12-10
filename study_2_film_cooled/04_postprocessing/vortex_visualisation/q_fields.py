#!/usr/bin/env python3
"""Stage 1 of the Q-criterion video (PLAN.md): Q, u/U and the coolant fraction for every near-wall snapshot.

    python3 q_fields.py [--run RUN] [--out DIR] [--test] [--rec A B] [--every N] [--nw 8] [--chunk 16] [--force]
    python3 q_fields.py --check [--rec R]          # exact-field test, then Q against a 2nd-order hand computation

Input: RUN/vol_nearwall_<rec>.bin (float32 rho, u, v, w, T per box), vol_nearwall.xyz, .time,
volumes.txt (tke_io.read_volume). Output in DIR (default Tank /mnt/Tank/DNS/analysis/q_video_c50b/):
  grid.npz         per box n: x_<n> (nk, nj, ni, 3) float32 [m], plus the box list
  walls.npz        no-slip faces of the boxes (plate, hole walls) as structured surfaces w_<m> (n1, n2, 3)
  metrics/inv_<n>.npy   d(i, j, k)/d(x, y, z) per box (fd_ops_f.metrics, float64), computed once
  fields/q_<rec>.npz    Q [s^-2] and Rx [1/s] float32, u/U and theta float16, the boxes concatenated in box order
                        (C order each); Rx = streamwise Rortex (q_mean.swirl_rortex), 404 MB per record
  times.txt        rec, time [s], t U/D

Definitions:
  Q = -1/2 du_a/dx_b du_b/dx_a, from the full velocity gradient by the solver's own operator on each box
      (fd_ops_f: Tam & Webb interior, SBP rows at the box faces). Box faces inside a block get SBP rows
      instead of the interior stencil: visualisation only, Q there is not used for any number.
  theta = (T0_fs - T0) / (T0_fs - T0_cool), T0 = T + |u|^2 / (2 cp): 0 free stream, 1 pure coolant.
Q is dimensional [s^-2] (user, 2026-11-05), float32 (values reach ~1e10 s^-2 in the hole). u/U uses U = 86.28 m/s.
Independent check (2026-11-05, record 5): against VTK's vtkGradientFilter Q-criterion (2nd order) on boxes 1, 9
and 19, correlation 0.996-0.999, median ratio 1.02-1.06, sign agreement 98.6-99.5 %.
Records run as jobs of --chunk records in block_pool (fresh process per job, memory guard); finished
records are skipped unless --force, so the stage can be restarted.
"""
import argparse, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'dns', 'python'))
from tke_io import read_volume, volume_spec, CP  # noqa: E402

RUN = '/mnt/Tank/DNS/film_cooling/C50b_BR15'
OUT = '/mnt/Tank/DNS/analysis/q_video_c50b'
U_INF, D = 86.28, 0.00775
T0_FS, T0_COOL = 300.0, 199.02
GB = 1 << 30


def nrec(run):
    return sum(1 for f in os.listdir(run) if f.startswith('vol_nearwall_') and f.endswith('.bin'))


# ---------------------------------------------------------------------------------------------------
# once: grid, walls, metrics, times
# ---------------------------------------------------------------------------------------------------
def wall_faces(boxes_q, boxes_x):
    """No-slip faces: face points where rho u, rho v, rho w are all exactly 0. On the hole blocks only
    the part below the plate is wall, so a face is cut to its rows (along k) that are wall everywhere."""
    out = []
    for (bx, q), (_, x) in zip(boxes_q, boxes_x):
        m = np.abs(q[..., 1:4]).max(-1) == 0
        faces = {'k0': (m[0], x[0]), 'k1': (m[-1], x[-1]), 'j0': (m[:, 0], x[:, 0]), 'j1': (m[:, -1], x[:, -1]),
                 'i0': (m[:, :, 0], x[:, :, 0]), 'i1': (m[:, :, -1], x[:, :, -1])}
        for name, (fm, fx) in faces.items():
            if fm.mean() < 0.2:            # edges only (a block edge touches a wall)
                continue
            if name[0] in 'ij':            # (nk, n) face: keep the k rows that are wall along their length
                rows = np.where(fm.all(1))[0]
                if len(rows) < 2:
                    continue
                fx = fx[rows[0]:rows[-1] + 1]
            out.append((bx[0], name, fx.astype(np.float32)))
    return out


def metrics_job(n, xn, path):
    from fd_ops_f import metrics
    M = metrics(xn.astype(np.float64))
    np.save(path, M['inv'])
    return path


def prepare(run, out, nw):
    import block_pool
    os.makedirs(os.path.join(out, 'metrics'), exist_ok=True)
    os.makedirs(os.path.join(out, 'fields'), exist_ok=True)
    X = read_volume(run, 'nearwall', xyz=True)
    boxes = [bx for bx, _ in X]
    if not os.path.exists(os.path.join(out, 'grid.npz')):
        np.savez(os.path.join(out, 'grid.npz'), boxes=np.array(boxes),
                 **{f'x_{bx[0]}': x.astype(np.float32) for bx, x in X})
        print('wrote grid.npz', flush=True)
    if not os.path.exists(os.path.join(out, 'walls.npz')):
        W = wall_faces(read_volume(run, 'nearwall', rec=0), X)
        np.savez(os.path.join(out, 'walls.npz'), names=np.array([f'{n} {f}' for n, f, _ in W]),
                 **{f'w_{m}': fx for m, (_, _, fx) in enumerate(W)})
        print(f'wrote walls.npz: {len(W)} faces ' + ', '.join(f'{n} {f} {fx.shape[:2]}' for n, f, fx in W), flush=True)
    jobs = [(bx[0], (bx[0], x, os.path.join(out, 'metrics', f'inv_{bx[0]}.npy')))
            for bx, x in X if not os.path.exists(os.path.join(out, 'metrics', f'inv_{bx[0]}.npy'))]
    if jobs:
        npt = {bx[0]: x[..., 0].size for bx, x in X}
        for n, _ in block_pool.run(metrics_job, jobs, lambda n: 1 * GB + 400 * npt[n], nw=nw):
            print(f'metrics box {n} done', flush=True)
    tf = os.path.join(out, 'times.txt')
    if not os.path.exists(tf):
        a = np.loadtxt(os.path.join(run, 'vol_nearwall.time'), ndmin=2)
        np.savetxt(tf, np.c_[a[:, 0], a[:, 2], a[:, 2] * U_INF / D], fmt=['%6d', '%.10e', '%.4f'],
                   header='rec  time [s]  t U/D')
    return boxes


# ---------------------------------------------------------------------------------------------------
# per record
# ---------------------------------------------------------------------------------------------------
def fields_box(q, inv):
    """Q [s^-2], u/U, theta on one box from the snapshot q (nk, nj, ni, 5). The snapshots hold the
    primitive variables rho, u, v, w, T (solver/stats_design.md), not the conserved ones."""
    from fd_ops_f import grad
    P = q.astype(np.float64)
    u = P[..., 1:4]
    from q_mean import swirl_rortex
    G = grad(u, {'inv': inv})                               # (..., a, b) = d u_a / d x_b
    Q = -0.5 * np.einsum('...ab,...ba->...', G, G)          # s^-2
    Rx = swirl_rortex(G)[2]                                 # streamwise Rortex [1/s] (q_mean.swirl_rortex)
    del G
    T0 = P[..., 4] + 0.5 * (u * u).sum(-1) / CP
    th = (T0_FS - T0) / (T0_FS - T0_COOL)
    return (Q.astype(np.float32), (u[..., 0] / U_INF).astype(np.float16), th.astype(np.float16),
            Rx.astype(np.float32))


def records_job(recs, run, out, force):
    inv = None
    done = []
    for r in recs:
        path = os.path.join(out, 'fields', f'q_{r:05d}.npz')
        if os.path.exists(path) and not force:
            continue
        if inv is None:
            boxes = [bx for bx in volume_spec(run)['nearwall'][2]]
            inv = [np.load(os.path.join(out, 'metrics', f'inv_{bx[0]}.npy'), mmap_mode='r') for bx in boxes]
        t0 = time.time()
        V = read_volume(run, 'nearwall', rec=r)
        parts = [fields_box(q, np.asarray(m)) for (_, q), m in zip(V, inv)]
        del V
        tmp = path[:-4] + '.tmp.npz'
        np.savez(tmp, Q=np.concatenate([p[0].ravel() for p in parts]),
                 u=np.concatenate([p[1].ravel() for p in parts]),
                 theta=np.concatenate([p[2].ravel() for p in parts]),
                 Rx=np.concatenate([p[3].ravel() for p in parts]))
        os.replace(tmp, path)
        done.append((r, time.time() - t0))
    return done


# ---------------------------------------------------------------------------------------------------
# check 1: an exact field on the real grid; check 2: Q at interior points against central differences
# ---------------------------------------------------------------------------------------------------
def check_exact(out):
    """u = (-W y + s z, W x, 0): Q = W^2 exactly. Linear in x, y, z, so the stencil and the metrics must
    reproduce it to round-off at every point, faces included."""
    W, s = 3.0 * U_INF / D, 5.0 * U_INF / D
    worst = 0.0
    for bx, x in read_volume(RUN, 'nearwall', xyz=True):
        q = np.zeros(x.shape[:3] + (5,))
        q[..., 0], q[..., 4] = 1.0, 300.0
        q[..., 1] = -W * x[..., 1] + s * x[..., 2]
        q[..., 2] = W * x[..., 0]
        Q = fields_box(q, np.load(os.path.join(out, 'metrics', f'inv_{bx[0]}.npy')))[0].astype(np.float64)
        e = np.abs(Q / W ** 2 - 1)
        print(f'  box {bx[0]:2d}: max relative error {e.max():.1e}, points > 1 %: {(e > 1e-2).sum()}')
        worst = max(worst, e.max())
    print(f'check 1, exact field Q = W^2 = {W ** 2:.3e} s^-2: max relative error {worst:.1e} over all boxes '
          f'(float32 storage: 1e-7)')


def check(run, out, rec):
    check_exact(out)
    X = read_volume(run, 'nearwall', xyz=True)
    V = read_volume(run, 'nearwall', rec=rec)
    F = np.load(os.path.join(out, 'fields', f'q_{rec:05d}.npz'))['Q'].astype(np.float64)
    rng = np.random.default_rng(1)
    off, rows = 0, []
    for (bx, x), (_, q) in zip(X, V):
        nk, nj, ni = x.shape[:3]
        Fb = F[off:off + nk * nj * ni].reshape(nk, nj, ni)
        off += nk * nj * ni
        P = q.astype(np.float64)
        for _ in range(20):
            k, j, i = (rng.integers(10, n - 10) for n in (nk, nj, ni))
            c = lambda f, ax: [(f[k + 1, j, i] - f[k - 1, j, i]) / 2, (f[k, j + 1, i] - f[k, j - 1, i]) / 2,
                               (f[k, j, i + 1] - f[k, j, i - 1]) / 2][ax]
            dX = np.array([[c(x[..., a], ax) for ax in (2, 1, 0)] for a in range(3)])     # dx_a / d(i, j, k)
            du = np.array([[c(P[..., 1 + a], ax) for ax in (2, 1, 0)] for a in range(3)])  # du_a / d(i, j, k)
            G = du @ np.linalg.inv(dX)
            qh = -0.5 * np.einsum('ab,ba->', G, G)
            rows.append((bx[0], qh, Fb[k, j, i]))
    a = np.array(rows)
    big = np.abs(a[:, 1]) > (U_INF / D) ** 2
    rel = np.abs(a[big, 2] - a[big, 1]) / np.abs(a[big, 1])
    print(f'check 2, rec {rec}: {len(a)} random interior points, {big.sum()} with |Q| > (U/D)^2 = {(U_INF / D) ** 2:.2e} s^-2 '
          f'(information: the 2nd-order stencil differs from the solver stencil at unresolved scales)')
    print(f'  relative difference stage vs 2nd-order hand computation: median {np.median(rel):.3f}, '
          f'90th percentile {np.percentile(rel, 90):.3f}')
    print(f'  sign agreement (all points): {(np.sign(a[:, 1]) == np.sign(a[:, 2])).mean():.3f}')
    for n, qh, qs in a[big][:10]:
        print(f'  box {int(n):2d}  hand {qh:+.4e}  stage {qs:+.4e} s^-2')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=RUN)
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--test', action='store_true', help='first 10 records only')
    ap.add_argument('--rec', type=int, nargs='+')
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--nw', type=int, default=8)
    ap.add_argument('--chunk', type=int, default=16)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    if a.check:
        return check(a.run, a.out, a.rec[0] if a.rec else 0)
    import block_pool
    t0 = time.time()
    prepare(a.run, a.out, a.nw)
    n = nrec(a.run)
    r0, r1 = (0, 10) if a.test else ((a.rec[0], a.rec[1] + 1) if a.rec else (0, n))
    recs = list(range(r0, min(r1, n), a.every))
    chunks = [recs[p:p + a.chunk] for p in range(0, len(recs), a.chunk)]
    jobs = [(c[0], (c, a.run, a.out, a.force)) for c in chunks]
    print(f'{len(recs)} records in {len(jobs)} jobs [{time.time() - t0:.0f}s]', flush=True)
    for key, done in block_pool.run(records_job, jobs, lambda k: 6 * GB, nw=a.nw):
        if done:
            print(f'records {done[0][0]}-{done[-1][0]} done, {np.mean([d[1] for d in done]):.1f} s/record '
                  f'[{time.time() - t0:.0f}s]', flush=True)
    print(f'done [{time.time() - t0:.0f}s]')


if __name__ == '__main__':
    main()
