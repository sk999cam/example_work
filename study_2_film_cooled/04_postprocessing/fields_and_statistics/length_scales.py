#!/usr/bin/env python3
"""Length and time scales from a 4dns_cpu_eff_tke.f90 run.

usage:
  python3 length_scales.py means  RUN (--set S | --batch N | --batches N0 N1) [--case C] [--out DIR]
  python3 length_scales.py probes RUN [--t0 T] [--out DIR]          (signals linearly detrended)
  python3 length_scales.py planes RUN [--planes z010 z050 z100] [--t0 T] [--out DIR]

means  (istats = 3 sums; dissipation from tke_budget.budget_block):
  eps_m = eps/rho, nu = mu/rho;  L_eps = k^1.5/eps_m;  eta = (nu^3/eps_m)^(1/4)
  lambda = sqrt(10 nu k/eps_m) (isotropic Taylor), Re_lambda = sqrt(2k/3) lambda/nu
  lambda_ij = sqrt(R_ii / <(du_i'/dx_j)^2>) per component; <(du_i'/dx_j)^2> = <(du_i/dx_j)^2> -
  (d<u_i>/dx_j)^2 (Reynolds), R_ii Favre (no Reynolds <u_i'^2> is accumulated; the difference is
  O(rho'/rho) in the coolant)
  Delta = |J|^(1/3) (cell volume), h_max = the largest edge at the point; Delta/eta, h_max/eta
  -> length_regions.txt (volume-weighted mean and extremes per region, % of volume with Delta/eta and
  h_max/eta above 1, 2, 3, 5), length_planes.npz, length_hist.npz;
  L01/L02 centre plane near the hole, L03 whole centre plane, L04 cross planes x/D 1, 5, 10, 20, L05 plate
  plane (wall cells), L06 cumulative volume distributions of Delta/eta and h_max/eta per region.
  Points with eps <= 0 have no eta and are left out (counted in length_regions.txt).
probes (samp_probes): per probe, u v w T means/rms, the integral time scale (autocorrelation to its
  first zero), Taylor length U*T_int, the frequency spectra (Welch); convection velocity from
  the cross-correlation peak between successive x stations at the same y, z
  -> probes_scales.txt, probes_spectra.npz, P01-P02 PNGs
planes (z-planes every 0.1 D/U): two-point correlations of u', v', w', T' along x and along y
  (periodic, full pitch) from y = 0 and y/D = 1, for x/D every 0.5; integral lengths to the first
  zero -> planes_lengths.txt, planes_corr.npz, C01 PNG
--t0 drops samples before t0 (s), e.g. the flush.
"""
import argparse, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tke_io import load_case, grid, read_stat3, read_sampler, IDX  # noqa: E402

D, U_INF = 0.00775, 86.2812
PITCH = 6 * D  # plot_field.S


# ------------------------------------------------------------------ means
def edge_max(g):
    h = np.zeros(g.shape[:3])
    for ax in range(3):
        e = np.linalg.norm(np.diff(g, axis=ax), axis=-1)
        for pad in ((1, 0), (0, 1)):
            pw = [(0, 0)] * 3
            pw[ax] = pad
            h = np.maximum(h, np.pad(e, pw, mode='edge'))
    return h


def scales_block(S, mt, X):
    from tke_budget import budget_block
    from fd_ops import metrics, grad
    f = budget_block(S, mt, X)
    m = lambda n: S[..., IDX[n]] / mt  # noqa: E731
    r, k = f['rho'], np.maximum(f['k'], 1e-30)
    nu = f['mu'] / r
    em = np.maximum(f['eps'], 1e-30) / r
    out = {'k': k, 'eps_m': em, 'nu': nu}
    out['L_eps'] = k ** 1.5 / em
    out['eta'] = (nu ** 3 / em) ** 0.25
    out['lam'] = np.sqrt(10.0 * nu * k / em)
    out['Re_lam'] = np.sqrt(2.0 * k / 3.0) * out['lam'] / nu
    gur = grad(np.stack([m('u'), m('v'), m('w')], -1), metrics(X))
    names = [['ux2', 'uy2', 'uz2'], ['vx2', 'vy2', 'vz2'], ['wx2', 'wy2', 'wz2']]
    Rii = [m('rhouu') / r - f['U'][..., 0] ** 2, m('rhovv') / r - f['U'][..., 1] ** 2,
           m('rhoww') / r - f['U'][..., 2] ** 2]
    for i, c in enumerate('uvw'):
        for j, d in enumerate('xyz'):
            g2 = np.maximum(m(names[i][j]) - gur[..., i, j] ** 2, 1e-30)
            out[f'lam_{c}{d}'] = np.sqrt(np.maximum(Rii[i], 0.0) / g2)
    out['Delta'] = f['dV'] ** (1.0 / 3.0)
    out['h_max'] = edge_max(X)
    out['Delta_eta'] = out['Delta'] / out['eta']
    out['h_eta'] = out['h_max'] / out['eta']
    # eps <= 0 (a few points where the budget's dissipation is not positive, e.g. at the hole exit plane):
    # no Kolmogorov scale there; NaN, counted in 'bad'
    bad = ~(f['eps'] > 0)
    for n in ('L_eps', 'eta', 'lam', 'Re_lam', 'Delta_eta', 'h_eta'):
        out[n] = np.where(bad, np.nan, out[n])
    for n in out:
        out[n] = np.where(f['buf'], np.nan, out[n])
    out['dV'] = np.where(f['buf'], 0.0, f['dV'])
    out['bad'] = bad & ~f['buf']
    return out


def run_means(a):
    from tke_budget import sums_for, read_region_boxes
    case = a.case or a.run
    label = f'set{a.set}' if a.set else (f'b{a.batch:03d}' if a.batch is not None else f'b{a.batches[0]:03d}-{a.batches[1]:03d}')
    out = a.out or os.path.join(a.run, f'lengths_{label}')
    os.makedirs(out, exist_ok=True)
    info, blocks = load_case(case)
    kp = info['ktip'] - 1
    regions = read_region_boxes(os.path.join(case, 'regions.txt'))
    keys = ['L_eps', 'eta', 'lam', 'Re_lam', 'Delta_eta', 'h_eta']
    acc = {rn: {'V': 0.0, **{n: 0.0 for n in keys}, **{n + '_max': 0.0 for n in keys}} for rn, _ in regions}
    # volume histograms of Delta/eta and h_max/eta: whole domain and per region
    hb = {'Delta_eta': np.linspace(0, 8, 161), 'h_eta': np.linspace(0, 40, 201)}
    hist = {rn: {n: np.zeros(len(e) - 1) for n, e in hb.items()} for rn in ['domain'] + [r[0] for r in regions]}
    nbad, npts = 0, 0
    pl, plate = [], []
    for nb, b in blocks.items():
        S, meta = sums_for(a.run, b, a)
        X = grid(case, b)
        f = scales_block(S, meta['mean_time'], X)
        del S
        for rn, boxes in regions:
            for bx in boxes:
                if bx[0] != nb:
                    continue
                sl = np.s_[bx[5] - 1:bx[6], bx[3] - 1:bx[4], bx[1] - 1:bx[2]]
                dV = np.where(f['bad'][sl], 0.0, f['dV'][sl])
                acc[rn]['V'] += dV.sum()
                for n in keys:
                    acc[rn][n] += np.nansum(f[n][sl] * dV)
                    acc[rn][n + '_max'] = max(acc[rn][n + '_max'], float(np.nanmax(f[n][sl])))
                for n, e in hb.items():
                    v = f[n][sl]
                    ok = np.isfinite(v)
                    hist[rn][n] += np.histogram(np.clip(v[ok], e[0], e[-1] - 1e-9), e, weights=dV[ok])[0]
        ok = np.isfinite(f['Delta_eta'])
        for n, e in hb.items():
            hist['domain'][n] += np.histogram(np.clip(f[n][ok], e[0], e[-1] - 1e-9), e, weights=f['dV'][ok])[0]
        nbad += int(f['bad'].sum()); npts += int((f['dV'] > 0).sum())
        plate.append({'g': X[kp], 'hole': b['hole'], **{n: f[n][kp] for n in ('Delta_eta', 'h_eta', 'eta')}})
        pl.append({'g': X, 'b': b, 'f': {n: f[n] for n in keys + ['k', 'lam_ux', 'lam_uy', 'lam_uz']}})
        print(f"  block {nb:2d} {b['zone']:12s} eta min {np.nanmin(f['eta']) * 1e6:.2f} um, "
              f"Delta/eta max {np.nanmax(f['Delta_eta']):.2f}, Re_lambda max {np.nanmax(f['Re_lam']):.0f}", flush=True)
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


# ------------------------------------------------------------------ probes
def acorr(x):
    x = x - x.mean()
    n = len(x)
    F = np.fft.rfft(x, 2 * n)
    c = np.fft.irfft(F * np.conj(F))[:n]
    return c / c[0] if c[0] > 0 else c


def int_scale(c, dt):
    z = np.nonzero(c <= 0)[0]
    n = z[0] if len(z) else len(c)
    return float(np.trapz(c[:n], dx=dt))


def run_probes(a):
    from scipy.signal import welch
    out = a.out or os.path.join(a.run, 'probes_scales')
    os.makedirs(out, exist_ok=True)
    t, st, Q = read_sampler(a.run, 'probes')
    keep = t >= (a.t0 or 0.0)
    t, Q = t[keep], Q[keep]
    if len(t) < 64:
        raise SystemExit(f'probes: only {len(t)} records after t0')
    dt = float(np.median(np.diff(t)))
    info = json.load(open(os.path.join(a.run, 'tke_inputs.json')))['samplers']['probes']
    labels, xyz = info['labels'], np.array(info['xyz_D_requested'])
    rows, spec = [], {}
    from scipy.signal import detrend
    for p in range(Q.shape[1]):
        mu_ = Q[:, p, 1:5].mean(0)
        u = detrend(Q[:, p, 1:5], axis=0) + mu_          # linear drift removed
        sd = u.std(0)
        Tint = [int_scale(acorr(u[:, c]), dt) for c in range(4)]
        Umag = abs(mu_[0]) if abs(mu_[0]) > 1 else np.linalg.norm(mu_[:3])
        rows.append((labels[p], xyz[p], mu_, sd, Tint, Umag * Tint[0]))
        f, P = welch(u - mu_, fs=1.0 / dt, nperseg=min(len(t), 2048), axis=0)
        spec[labels[p]] = P
    spec['f'] = f
    # convection velocity: successive x stations at the same (y, z) among the wake/jet probes
    conv = []
    key = {}
    for p, lab in enumerate(labels):
        key.setdefault((round(xyz[p, 1], 3), round(xyz[p, 2], 3)), []).append(p)
    for (y, z), ps in key.items():
        ps = sorted(ps, key=lambda q: xyz[q, 0])
        for p0, p1 in zip(ps[:-1], ps[1:]):
            dx = (xyz[p1, 0] - xyz[p0, 0]) * D
            a0, a1 = detrend(Q[:, p0, 1]), detrend(Q[:, p1, 1])
            n = len(a0)
            cc = np.fft.irfft(np.conj(np.fft.rfft(a0, 2 * n)) * np.fft.rfft(a1, 2 * n))[:n]
            # search lags for 0.2 U .. 2 U only; a peak on the search edge means no convection found
            l0 = max(1, int(dx / (2.0 * U_INF) / dt)); l1 = min(n - 1, int(dx / (0.2 * U_INF) / dt) + 1)
            if l1 <= l0 + 1:
                continue
            lag = l0 + int(np.argmax(cc[l0:l1]))
            norm = np.sqrt((a0 ** 2).sum() * (a1 ** 2).sum()) or 1.0
            uc = dx / (lag * dt) if l0 < lag < l1 - 1 else np.nan
            conv.append((labels[p0], labels[p1], uc, cc[lag] / norm))
    with open(os.path.join(out, 'probes_scales.txt'), 'w') as fh:
        fh.write(f'# length_scales.py probes {a.run}: {len(t)} records, dt {dt:.4e} s, '
                 f't {t[0]:.4e}-{t[-1]:.4e} s ({(t[-1] - t[0]) * U_INF / D:.1f} D/U)\n')
        fh.write(f'{"probe":22s} {"x/D":>6s} {"y/D":>5s} {"z/D":>6s} {"U":>7s} {"urms":>6s} {"vrms":>6s} '
                 f'{"wrms":>6s} {"Trms":>6s} {"Tu_us":>8s} {"Tv_us":>8s} {"Tw_us":>8s} {"TT_us":>8s} {"Lu_mm":>7s}\n')
        for lab, x, mu_, sd, Ti, L in rows:
            fh.write(f'{lab:22s} {x[0]:6.2f} {x[1]:5.2f} {x[2]:6.2f} {mu_[0]:7.2f} {sd[0]:6.2f} {sd[1]:6.2f} '
                     f'{sd[2]:6.2f} {sd[3]:6.2f} ' + ' '.join(f'{v * 1e6:8.2f}' for v in Ti) + f' {L * 1e3:7.3f}\n')
        fh.write('\n# convection velocity of u\' between successive x stations (cross-correlation peak)\n')
        for l0, l1, uc, rho in conv:
            fh.write(f'{l0:22s} -> {l1:22s} Uc {uc:8.2f} m/s ({uc / U_INF:5.2f} U)  peak corr {rho:5.2f}\n')
    np.savez_compressed(os.path.join(out, 'probes_spectra.npz'), **spec)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    for lab in ('bl x-2.3 z0.1', 'jet x1 z0.5', 'wake x5 y0 z0.25', 'wake x10 y0 z0.5', 'hole s-1.25 c'):
        if lab in spec:
            axs[0].loglog(f[1:] * D / U_INF, spec[lab][1:, 0], label=lab)
            axs[1].loglog(f[1:] * D / U_INF, spec[lab][1:, 3], label=lab)
    for ax, t_ in zip(axs, ("u' spectrum (m$^2$/s$^2$/Hz)", "T' spectrum (K$^2$/Hz)")):
        ax.set_xlabel('f D/U'); ax.set_title(t_); ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'P01_spectra.png'), dpi=120); plt.close(fig)
    print(open(os.path.join(out, 'probes_scales.txt')).read()[:3000])
    print(f'output in {out}')


# ------------------------------------------------------------------ planes
def run_planes(a):
    out = a.out or os.path.join(a.run, 'plane_lengths')
    os.makedirs(out, exist_ok=True)
    info = json.load(open(os.path.join(a.run, 'tke_inputs.json')))['samplers']
    res = {}
    lines = []
    for nm in a.planes:
        t, st, Q = read_sampler(a.run, nm)
        keep = t >= (a.t0 or 0.0)
        Q = Q[keep]
        nx, ny = info[nm]['shape']
        Q = Q.reshape(len(Q), nx, ny, 5)[:, :, :-1]          # drop the repeated periodic y end
        ny -= 1
        if len(Q) < 4:
            print(f'{nm}: {len(Q)} records, skipped'); continue
        x = np.linspace(-3.0, 25.0, nx)
        dxy = 0.02 * D
        F = Q[..., 1:5] - Q[..., 1:5].mean(0)             # u' v' w' T'
        var = (F ** 2).mean(0)                               # (nx, ny, 4)
        jy = {'y0': ny // 2, 'y1': ny // 2 + int(round(1.0 / 0.02))}
        xs = np.arange(-2.0, 24.0 + 1e-9, 0.5)
        for yl, j0 in jy.items():
            for x0 in xs:
                i0 = int(round((x0 + 3.0) / 0.02))
                # streamwise, one-sided downstream separations within the plane
                f0 = F[:, i0, j0]                                     # (nt, 4)
                rx = (F[:, i0:, j0] * f0[:, None]).mean(0) / np.sqrt(np.maximum(var[i0:, j0] * var[i0, j0], 1e-30))
                Lx = [int_len(rx[:, c], dxy) for c in range(4)]
                # spanwise from y: both directions (periodic), averaged
                jj = (j0 + np.arange(ny // 2)) % ny
                jm = (j0 - np.arange(ny // 2)) % ny
                ry = 0.5 * ((F[:, i0, jj] * f0[:, None]).mean(0) / np.sqrt(np.maximum(var[i0, jj] * var[i0, j0], 1e-30))
                            + (F[:, i0, jm] * f0[:, None]).mean(0) / np.sqrt(np.maximum(var[i0, jm] * var[i0, j0], 1e-30)))
                Ly = [int_len(ry[:, c], dxy) for c in range(4)]
                lines.append((nm, yl, x0, Lx, Ly, np.sqrt(var[i0, j0])))
        res[nm] = {'x': x, 'rms': np.sqrt(var).astype(np.float32)}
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


def int_len(r, dx):
    z = np.nonzero(r <= 0)[0]
    n = z[0] if len(z) else len(r)
    return float(np.trapz(r[:n], dx=dx))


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
    p = sub.add_parser('probes')
    p.add_argument('run'); p.add_argument('--t0', type=float); p.add_argument('--out')
    q = sub.add_parser('planes')
    q.add_argument('run'); q.add_argument('--planes', nargs='+', default=['z010', 'z050', 'z100'])
    q.add_argument('--t0', type=float); q.add_argument('--out')
    a = ap.parse_args()
    {'means': run_means, 'probes': run_probes, 'planes': run_planes}[a.mode](a)


if __name__ == '__main__':
    main()
