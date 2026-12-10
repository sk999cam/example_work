#!/usr/bin/env python3
"""length_scales.py means, parallel and faster (speed_up_postprocessing.md): the same outputs from
the same numbers, bit for bit (check: tke_test/R1, section 7). The scales are length_scales.py's
own scales_block (with tke_budget.budget_block), called from here; the report and pictures are
length_scales.py's code, copied from it verbatim (report() below, between the marks).

usage: python3 length_scales_pf.py means RUN (--set S | --batch N | --batches N0 N1) [--case C]
           [--out DIR] [--nw N] [--threads T] [--mem-gb G]
       python3 length_scales_pf.py planes RUN [--planes z010 z050 z100] [--t0 T] [--out DIR] [--nw N]
       (probes: length_scales.py; one small sampler, nothing to gain)

What changed against length_scales.py means, and why (as tke_budget_pf.py):
  - derivatives: fd_ops_f (Numba, bit-equal) patched into fd_ops and tke_budget in each worker;
  - stat3: only the 58 columns used, read in chunks as contiguous arrays;
  - blocks in block_pool workers (largest first, fresh process each, memory-gated);
  - planes: no whole-case Sampler with 10 float64 fields of every block; plane cells located
    once per mesh (plane_locate.py) and only the plane corner values come back;
  - region sums, maxima and histograms come back per box and are added in length_scales.py's
    order (block, region, box), so the floating-point sums are the same.

What changed against length_scales.py planes, and why (integrity first):
  - length_scales.py read each z-plane sampler whole (20.7 GB each on C50b) and then made a
    Q[keep] copy, a t >= t0 copy and a float32 fluctuation array: ~60-80 GB at once, enough to
    take this 125 GB machine down. Here each plane is streamed record by record in two passes
    (mean; then variance and the correlation numerators), ~0.6 GB whatever the length;
  - same numbers, bit for bit: every statistic there is a mean over time, axis 0, which numpy
    adds record after record in time order (checked for these shapes, float32 and float64,
    section 7), and the passes here add the same records in the same order in the same dtype;
  - the planes in block_pool workers, one job per plane.
"""
import argparse, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import block_pool  # noqa: E402
import length_scales as ls  # noqa: E402
import plane_locate as pl_  # noqa: E402
import tke_budget_pf as tbp  # noqa: E402
from tke_io_f import load_case, grid, read_points, sampler_list  # noqa: E402

D, PITCH = ls.D, ls.PITCH
KEYS = ['L_eps', 'eta', 'lam', 'Re_lam', 'Delta_eta', 'h_eta']
PLANE_F = KEYS + ['k', 'lam_ux', 'lam_uy', 'lam_uz']        # length_scales.py's pl fields, in order
HB = {'Delta_eta': np.linspace(0, 8, 161), 'h_eta': np.linspace(0, 40, 201)}
# scales_block reads budget_block's columns and the 9 squared velocity gradients
COLS = tbp.COLS + ['ux2', 'uy2', 'uz2', 'vx2', 'vy2', 'vz2', 'wx2', 'wy2', 'wz2']
# worker peak RSS: 7.09 GB on C50b block 7 (5.36 M points, VmHWM) = 1323 B/point all in
# (section 7); +15 % -> 1550. --batches N0 > 0 also holds the second set of the 58 columns
# (+464 B/point): (1323 + 464) x 1.15 -> 2100. BASE on top keeps small blocks covered.
BASE = 1.0 * block_pool.GB
PER_POINT = {'one': 1550, 'two': 2100}


def work(run, case, b, mode, arg, boxes, kp, sp):
    """Worker for one block: what length_scales.run_means takes from it, per box and per block."""
    import fd_ops, fd_ops_f, tke_budget as tb
    fd_ops.metrics, fd_ops.grad = fd_ops_f.metrics, fd_ops_f.grad              # bit-equal (N1)
    tb.metrics, tb.grad, tb.div_ = fd_ops_f.metrics, fd_ops_f.grad, fd_ops_f.div
    C, mt = tbp.sums(run, b, mode, arg, COLS)
    X = grid(case, b)
    f = ls.scales_block(tbp._Cols(C), mt, X)
    del C
    block_pool.free()
    reg = []
    for rn, bxs in boxes:                                    # as run_means, one box at a time
        for bx in bxs:
            sl = np.s_[bx[5] - 1:bx[6], bx[3] - 1:bx[4], bx[1] - 1:bx[2]]
            dV = np.where(f['bad'][sl], 0.0, f['dV'][sl])
            s = {'V': dV.sum()}
            for n in KEYS:
                s[n] = np.nansum(f[n][sl] * dV)
                s[n + '_max'] = float(np.nanmax(f[n][sl]))
            h = {}
            for n, e in HB.items():
                v = f[n][sl]
                ok = np.isfinite(v)
                h[n] = np.histogram(np.clip(v[ok], e[0], e[-1] - 1e-9), e, weights=dV[ok])[0]
            reg.append((rn, s, h))
    ok = np.isfinite(f['Delta_eta'])
    dom = {n: np.histogram(np.clip(f[n][ok], e[0], e[-1] - 1e-9), e, weights=f['dV'][ok])[0] for n, e in HB.items()}
    nbad, npts = int(f['bad'].sum()), int((f['dV'] > 0).sum())
    plate = {'g': X[kp], 'hole': b['hole'], **{n: f[n][kp] for n in ('Delta_eta', 'h_eta', 'eta')}}
    parts = [pl_.take(s[b['n']], {n: f[n] for n in names}) for s, names in sp]
    line = (f"  block {b['n']:2d} {b['zone']:12s} eta min {np.nanmin(f['eta']) * 1e6:.2f} um, "
            f"Delta/eta max {np.nanmax(f['Delta_eta']):.2f}, Re_lambda max {np.nanmax(f['Re_lam']):.0f}")
    return line, reg, dom, nbad, npts, plate, parts


def report(a, out, label, acc, hist, hb, keys, nbad, npts, plate, pl):
    """length_scales.run_means after its block loop, verbatim (with plot_field answered by the
    assembled planes, plane_locate.plot_field_stand_in)."""
    # ---- copied from length_scales.py run_means, unchanged ----
    with open(os.path.join(out, 'length_regions.txt'), 'w') as fh:
        fh.write(f'# length_scales.py means {a.run} {label}; volume-weighted means (max); lengths in um\n')
        fh.write(f'{"region":14s} ' + ' '.join(f'{n:>20s}' for n in keys) + '\n')
        for rn, v in acc.items():
            V = v['V'] or 1.0
            cells = []
            for n in keys:
                s = 1e6 if n in ('L_eps', 'eta', 'lam') else 1.0
                cells.append(f'{v[n] / V * s:10.3g} ({v[n + "_max"] * s:7.3g})')
            fh.write(f'{rn:14s} ' + ' '.join(f'{c:>20s}' for c in cells) + '\n')
        fh.write(f'# points with eps <= 0 (no eta, left out): {nbad} of {npts} ({100 * nbad / max(npts, 1):.4f} %)\n')
        fh.write('# volume fraction of each region with Delta/eta (h_max/eta) above 1, 2, 3, 5:\n')
        for rn, hh in hist.items():
            cells = []
            for n in ('Delta_eta', 'h_eta'):
                e, w = hb[n], hh[n]
                tot = w.sum() or 1.0
                cells.append(' '.join(f'{100 * w[e[:-1] >= t].sum() / tot:5.1f}%' for t in (1, 2, 3, 5)))
            fh.write(f'#   {rn:14s} Delta/eta {cells[0]}   h_max/eta {cells[1]}\n')
    print(open(os.path.join(out, 'length_regions.txt')).read())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from plot_field import Sampler, plane_y0
    sm = Sampler(pl, list(pl[0]['f']))
    Xp, Zp, r = plane_y0(sm, list(pl[0]['f']), -3 * D, 12 * D, -2.5 * D, 3 * D, n=900)
    np.savez_compressed(os.path.join(out, 'length_planes.npz'), X=Xp, Z=Zp, **{n: v.astype(np.float32) for n, v in r.items()})
    for fn, items in (('L01_resolution', [('Delta_eta', 'Δ/η', (0, 6)), ('h_eta', 'h_max/η', (0, 12)),
                                          ('eta', 'η (µm)', None), ('Re_lam', 'Re_λ', None)]),
                      ('L02_lengths', [('L_eps', 'L_ε = k^1.5/ε (mm)', None), ('lam', 'λ (mm)', None),
                                       ('lam_ux', 'λ_u,x (mm)', None), ('lam_uz', 'λ_u,z (mm)', None)])):
        fig, axs = plt.subplots(2, 2, figsize=(13, 6.5))
        for ax, (n, lab, rng) in zip(axs.ravel(), items):
            C = r[n] * (1e6 if n == 'eta' else 1e3 if n.startswith(('L_', 'lam')) else 1.0)
            lo, hi = rng if rng else (np.nanpercentile(C, 1), np.nanpercentile(C, 99))
            mm = ax.pcolormesh(Xp / D, Zp / D, C, shading='auto', cmap='viridis', vmin=lo, vmax=hi)
            ax.set_aspect('equal'); ax.set_title(lab, fontsize=9); fig.colorbar(mm, ax=ax, shrink=0.8)
        fig.suptitle(f'centre plane y = 0, {label}')
        fig.tight_layout(); fig.savefig(os.path.join(out, fn + '.png'), dpi=110); plt.close(fig)
    from plot_field import plane_x
    res = [('Delta_eta', 'Δ/η, Δ = cell volume^(1/3)', (0, 4)), ('h_eta', 'h_max/η, largest cell edge', (0, 12))]
    cmap = plt.get_cmap('turbo')
    # L03: the whole centre plane
    Xw, Zw, rw = plane_y0(sm, ['Delta_eta', 'h_eta'], -15 * D, 25 * D, -3.5 * D, 5 * D, n=1400)
    fig, axs = plt.subplots(2, 1, figsize=(15, 8))
    for ax, (n, lab, (lo, hi)) in zip(axs, res):
        mm = ax.pcolormesh(Xw / D, Zw / D, rw[n], shading='auto', cmap=cmap, vmin=lo, vmax=hi)
        ax.contour(Xw / D, Zw / D, rw[n], [1, 2], colors=['w', 'k'], linewidths=0.6)
        ax.set_aspect('equal'); ax.set_ylabel('z/D'); ax.set_title(lab + '   (contours: 1 white, 2 black)', fontsize=10)
        fig.colorbar(mm, ax=ax, shrink=0.8)
    axs[-1].set_xlabel('x/D')
    fig.suptitle(f'grid spacing / local Kolmogorov length η = (ν³/ε)^¼, centre plane y = 0, {label}')
    fig.tight_layout(); fig.savefig(os.path.join(out, 'L03_resolution_centreplane.png'), dpi=110); plt.close(fig)
    # L04: cross planes
    xs = (1, 5, 10, 20)
    fig, axs = plt.subplots(2, len(xs), figsize=(4.2 * len(xs), 6.5))
    for c, xd in enumerate(xs):
        Y, Z, rx = plane_x(sm, ['Delta_eta', 'h_eta'], xd * D, z1=4 * D, n=300)
        for r_, (n, lab, (lo, hi)) in enumerate(res):
            ax = axs[r_, c]
            mm = ax.pcolormesh(Y / D, Z / D, rx[n], shading='auto', cmap=cmap, vmin=lo, vmax=hi)
            ax.contour(Y / D, Z / D, rx[n], [1, 2], colors=['w', 'k'], linewidths=0.6)
            ax.set_aspect('equal'); ax.invert_xaxis(); ax.set_title(f'{lab.split(",")[0]}, x/D = {xd}', fontsize=9)
            ax.set_xlabel('y/D'); ax.set_ylabel('z/D')
            fig.colorbar(mm, ax=ax, shrink=0.7)
    fig.suptitle(f'cross planes (looking upstream), {label}')
    fig.tight_layout(); fig.savefig(os.path.join(out, 'L04_resolution_cross_planes.png'), dpi=110); plt.close(fig)
    # L05: the plate plane (k = ktip; the hole exit plane included)
    fig, axs = plt.subplots(3, 1, figsize=(15, 9.5))
    for ax, (n, lab, rng) in zip(axs, res + [('eta', 'η (µm) at the wall', None)]):
        lo, hi = rng if rng else (20, 150)
        for d in plate:
            C = d[n] * (1e6 if n == 'eta' else 1.0)
            mm = ax.pcolormesh(d['g'][..., 0] / D, d['g'][..., 1] / D, C, shading='gouraud', cmap=cmap, vmin=lo, vmax=hi)
        ax.set_xlim(-15, 25); ax.set_ylim(-PITCH / 2 / D, PITCH / 2 / D)
        ax.set_aspect('equal'); ax.set_ylabel('y/D'); ax.set_title(lab + ' (wall cells)', fontsize=10)
        fig.colorbar(mm, ax=ax, shrink=0.8)
    axs[-1].set_xlabel('x/D')
    fig.suptitle(f'plate plane z = 0, {label}')
    fig.tight_layout(); fig.savefig(os.path.join(out, 'L05_resolution_plate.png'), dpi=110); plt.close(fig)
    # L06: volume distributions
    fig, axs = plt.subplots(1, 2, figsize=(14, 5))
    for ax, (n, lab, _) in zip(axs, res):
        e = hb[n]
        for rn, hh in hist.items():
            w = hh[n]
            if w.sum() == 0:
                continue
            ax.plot(e[1:], np.cumsum(w) / w.sum(), lw=2.5 if rn == 'domain' else 1.2,
                    color='k' if rn == 'domain' else None, label=rn)
        ax.set_xlabel(lab); ax.set_ylabel('volume fraction with a smaller value'); ax.grid(alpha=0.3)
        ax.set_ylim(0, 1); ax.legend(fontsize=8)
    axs[0].set_xlim(0, 6); axs[1].set_xlim(0, 30)
    fig.suptitle(f'cumulative volume distribution, per region and the whole domain (buffers excluded), {label}')
    fig.tight_layout(); fig.savefig(os.path.join(out, 'L06_resolution_distribution.png'), dpi=110); plt.close(fig)
    np.savez_compressed(os.path.join(out, 'length_hist.npz'), **{f'{rn}_{n}': hh[n] for rn, hh in hist.items() for n in hh},
                        **{f'edges_{n}': e for n, e in hb.items()})
    print(f'output in {out}')
    # ---- end of the copy ----


# ------------------------------------------------------------------ planes (streamed)
REC_CHUNK = 256 << 20                                        # bytes of records per read


def _records(path, dt, npts, recs):
    """The records recs (ascending) of a sampler file, one (npts, 5) array at a time, read in
    chunks of consecutive records."""
    rb = npts * 5 * np.dtype(dt).itemsize
    per = max(1, REC_CHUNK // rb)
    recs = list(recs)
    q = 0
    with open(path, 'rb') as fh:
        while q < len(recs):
            r0 = recs[q]
            r1 = min(r0 + per, recs[-1] + 1)
            fh.seek(r0 * rb)
            a = np.fromfile(fh, dt, (r1 - r0) * npts * 5).reshape(r1 - r0, npts, 5)
            while q < len(recs) and recs[q] < r1:
                yield a[recs[q] - r0]
                q += 1
            del a


def job_plane(run, nm, t0, shape):
    """length_scales.run_planes for one plane, streamed: (lines, res entry) or ('skip', records)."""
    sl = {s_[0]: s_ for s_ in sampler_list(run)}[nm]
    ib, _ = read_points(os.path.join(run, sl[3]))
    npts = len(ib)
    dt = '<f4' if sl[2] == 4 else '<f8'
    path = os.path.join(run, f'samp_{nm}.bin')
    # the records read_sampler keeps (latest of a repeated record index, within the file), in order
    nrec = os.path.getsize(path) // np.dtype(dt).itemsize // (npts * 5)
    tt = np.loadtxt(os.path.join(run, f'samp_{nm}.time'), ndmin=2)
    last = {}
    for r_, s_, t_ in zip(tt[:, 0].astype(int), tt[:, 1].astype(int), tt[:, 2]):
        last[r_] = (s_, t_)
    keep = [r_ for r_ in sorted(last) if r_ < nrec]
    t = np.array([last[r_][1] for r_ in keep])
    use = [r_ for r_, k_ in zip(keep, t >= (t0 or 0.0)) if k_]
    nt = len(use)
    nx, ny = shape
    if nt < 4:
        return 'skip', nt
    ny -= 1                                                  # the repeated periodic y end dropped
    view = lambda rec: rec.reshape(nx, ny + 1, 5)[:, :-1, 1:5]    # Q[..., 1:5] of one record  # noqa: E731
    # pass 1: the time mean, as Q[..., 1:5].mean(0): the first record, then each added in turn
    acc = None
    for rec in _records(path, dt, npts, use):
        v = view(rec)
        acc = v.copy() if acc is None else acc.__iadd__(v)
    mean = acc / nt
    del acc
    jy = {'y0': ny // 2, 'y1': ny // 2 + int(round(1.0 / 0.02))}
    xs = np.arange(-2.0, 24.0 + 1e-9, 0.5)
    sel = [(yl, j0, x0, int(round((x0 + 3.0) / 0.02))) for yl, j0 in jy.items() for x0 in xs]
    half = np.arange(ny // 2)
    # pass 2: the variance (F ** 2).mean(0) and the numerators (F[...] * f0[:, None]).mean(0)
    s2, sx, syp, sym = None, {}, {}, {}
    for rec in _records(path, dt, npts, use):
        F = view(rec) - mean
        s2 = F ** 2 if s2 is None else s2.__iadd__(F ** 2)
        for yl, j0, x0, i0 in sel:
            f0 = F[i0, j0]
            px = F[i0:, j0] * f0[None]
            pp = F[i0, (j0 + half) % ny] * f0[None]
            pm = F[i0, (j0 - half) % ny] * f0[None]
            k = (yl, x0)
            if k in sx:
                sx[k] += px; syp[k] += pp; sym[k] += pm
            else:
                sx[k], syp[k], sym[k] = px, pp, pm
    var = s2 / nt
    x = np.linspace(-3.0, 25.0, nx)
    dxy = 0.02 * D
    lines = []
    for yl, j0, x0, i0 in sel:                               # as run_planes, from the means
        k = (yl, x0)
        rx = (sx[k] / nt) / np.sqrt(np.maximum(var[i0:, j0] * var[i0, j0], 1e-30))
        Lx = [ls.int_len(rx[:, c], dxy) for c in range(4)]
        jj = (j0 + half) % ny
        jm = (j0 - half) % ny
        ry = 0.5 * ((syp[k] / nt) / np.sqrt(np.maximum(var[i0, jj] * var[i0, j0], 1e-30))
                    + (sym[k] / nt) / np.sqrt(np.maximum(var[i0, jm] * var[i0, j0], 1e-30)))
        Ly = [ls.int_len(ry[:, c], dxy) for c in range(4)]
        lines.append((nm, yl, x0, Lx, Ly, np.sqrt(var[i0, j0])))
    return lines, {'x': x, 'rms': np.sqrt(var).astype(np.float32)}


def report_planes(a, out, res, lines):
    """length_scales.run_planes after its plane loop, verbatim."""
    # ---- copied from length_scales.py run_planes, unchanged ----
    with open(os.path.join(out, 'planes_lengths.txt'), 'w') as fh:
        fh.write('# length_scales.py planes: integral lengths (mm) to the first zero; Lx downstream of x0 at y;\n'
                 '# Ly spanwise from y (both sides averaged, periodic)\n')
        fh.write(f'{"plane":6s} {"y":3s} {"x/D":>5s} ' + ' '.join(f'{"Lx_" + c:>7s}' for c in 'uvwT')
                 + ' ' + ' '.join(f'{"Ly_" + c:>7s}' for c in 'uvwT') + ' ' + ' '.join(f'{c + "rms":>7s}' for c in 'uvwT') + '\n')
        for nm, yl, x0, Lx, Ly, rms in lines:
            fh.write(f'{nm:6s} {yl:3s} {x0:5.1f} ' + ' '.join(f'{v * 1e3:7.3f}' for v in Lx) + ' '
                     + ' '.join(f'{v * 1e3:7.3f}' for v in Ly) + ' ' + ' '.join(f'{v:7.3f}' for v in rms) + '\n')
    np.savez_compressed(os.path.join(out, 'planes_corr.npz'), **{f'{k}_{kk}': vv for k, v in res.items() for kk, vv in v.items()})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    for nm in a.planes:
        L = [(x0, Lx[0], Ly[0]) for n_, yl, x0, Lx, Ly, _ in lines if n_ == nm and yl == 'y0']
        if L:
            L = np.array(L)
            axs[0].plot(L[:, 0], L[:, 1] / D, 'o-', ms=3, label=nm)
            axs[1].plot(L[:, 0], L[:, 2] / D, 'o-', ms=3, label=nm)
    for ax, t_ in zip(axs, ("L_x of u' (y = 0) / D", "L_y of u' / D")):
        ax.set_xlabel('x/D'); ax.set_title(t_); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'C01_integral_lengths.png'), dpi=120); plt.close(fig)
    print(f'output in {out}')
    # ---- end of the copy ----


def run_planes(a):
    out = a.out or os.path.join(a.run, 'plane_lengths')
    os.makedirs(out, exist_ok=True)
    info = json.load(open(os.path.join(a.run, 'tke_inputs.json')))['samplers']
    jobs = [(nm, (a.run, nm, a.t0, info[nm]['shape'])) for nm in a.planes]
    got = dict(block_pool.run(job_plane, jobs, lambda nm: 1.5 * block_pool.GB,
                              nw=a.nw or block_pool.default_nw(a.run)))
    res, lines = {}, []
    for nm in a.planes:                                      # run_planes' order
        r = got[nm]
        if r[0] == 'skip':
            print(f'{nm}: {r[1]} records, skipped'); continue
        lines += r[0]
        res[nm] = r[1]
    report_planes(a, out, res, lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    m = sub.add_parser('means')
    m.add_argument('run')
    g = m.add_mutually_exclusive_group(required=True)
    g.add_argument('--set', choices=['A', 'B'])
    g.add_argument('--batch', type=int)
    g.add_argument('--batches', type=int, nargs=2)
    m.add_argument('--case')
    m.add_argument('--out')
    m.add_argument('--nw', type=int, help='blocks at once (default by storage, block_pool.default_nw)')
    m.add_argument('--threads', type=int, help='threads per worker (default cores / nw)')
    m.add_argument('--mem-gb', type=float, help='cap on the summed worker memory estimates')
    q = sub.add_parser('planes')
    q.add_argument('run'); q.add_argument('--planes', nargs='+', default=['z010', 'z050', 'z100'])
    q.add_argument('--t0', type=float); q.add_argument('--out')
    q.add_argument('--nw', type=int, help='planes at once (default by storage, block_pool.default_nw)')
    a = ap.parse_args()
    if a.mode == 'planes':
        return run_planes(a)
    case = a.case or a.run
    label = f'set{a.set}' if a.set else (f'b{a.batch:03d}' if a.batch is not None else f'b{a.batches[0]:03d}-{a.batches[1]:03d}')
    mode, arg = ('set', a.set) if a.set else (('batch', a.batch) if a.batch is not None else ('batches', a.batches))
    out = a.out or os.path.join(a.run, f'lengths_{label}')
    os.makedirs(out, exist_ok=True)
    info, blocks = load_case(case)
    kp = info['ktip'] - 1
    regions = tbp.tb.read_region_boxes(os.path.join(case, 'regions.txt'))
    bl = [blocks[n] for n in sorted(blocks)]
    # the planes run_means samples, with the fields it takes from each
    planes = [pl_.plane('y0', case, bl, -3 * D, 12 * D, -2.5 * D, 3 * D, n=900),
              pl_.plane('y0', case, bl, -15 * D, 25 * D, -3.5 * D, 5 * D, n=1400)]
    planes += [pl_.plane('x', case, bl, xd * D, z1=4 * D, n=300) for xd in (1, 5, 10, 20)]
    pnames = [PLANE_F] + [['Delta_eta', 'h_eta']] * 5
    pl_.release()
    sp = [pl_.split(P) for P in planes]
    jobs = []
    for nb, b in blocks.items():
        boxes = [(rn, [bx for bx in bxs if bx[0] == nb]) for rn, bxs in regions]
        jobs.append((nb, (a.run, case, b, mode, arg, boxes, kp, [({nb: s[nb]}, nm) for s, nm in zip(sp, pnames)])))
    npt = {b['n']: b['nk'] * b['nj'] * b['ni'] for b in bl}
    pp = PER_POINT['two' if mode == 'batches' and arg[0] > 0 else 'one']
    res = {}
    for nb, r in block_pool.run(work, jobs, lambda n: BASE + pp * npt[n],
                                nw=a.nw or block_pool.default_nw(a.run), threads=a.threads, mem_gb=a.mem_gb):
        res[nb] = r
        print(r[0], flush=True)
    keys, hb = KEYS, HB
    acc = {rn: {'V': 0.0, **{n: 0.0 for n in keys}, **{n + '_max': 0.0 for n in keys}} for rn, _ in regions}
    hist = {rn: {n: np.zeros(len(e) - 1) for n, e in hb.items()} for rn in ['domain'] + [r[0] for r in regions]}
    nbad, npts, plate = 0, 0, []
    for nb in blocks:                                        # run_means' order: block, region, box
        _, reg, dom, nb_bad, nb_pts, pla, _ = res[nb]
        for rn, s, h in reg:
            acc[rn]['V'] += s['V']
            for n in keys:
                acc[rn][n] += s[n]
                acc[rn][n + '_max'] = max(acc[rn][n + '_max'], s[n + '_max'])
            for n in hb:
                hist[rn][n] += h[n]
        for n in hb:
            hist['domain'][n] += dom[n]
        nbad += nb_bad; npts += nb_pts
        plate.append(pla)
    vals = [pl_.assemble(P, [res[nb][6][q] for nb in blocks], nm) for q, (P, nm) in enumerate(zip(planes, pnames))]
    res = None
    block_pool.free()
    with pl_.plot_field_stand_in(planes, vals):
        report(a, out, label, acc, hist, hb, keys, nbad, npts, plate, [{'f': dict.fromkeys(PLANE_F)}])
    block_pool.free()


if __name__ == '__main__':
    main()
