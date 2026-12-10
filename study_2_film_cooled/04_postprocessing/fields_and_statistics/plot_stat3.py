#!/usr/bin/env python3
"""First look at the istats = 3 means of a run: plate effectiveness and centre-plane fields.

usage: python3 plot_stat3.py RUN [--set A|B | --batch N] [--case CASE] [--out DIR]

RUN holds stat3_<n>.<S> and stat3_time_<S>.txt (or, with --batch N, the cumulative sums at batch N,
stat3_<n>_bNNN, and stat3_batches.txt); CASE (default RUN) holds case_info.json, grid_<n>
and input_cpu.txt. Writes into DIR (default RUN/stat3_<S> or RUN/stat3_bNNN):
  M01_plate_eta.png     mean eta = (T0_inf - <T>) / (T0_inf - T0_cool) on the plate (k = ktip),
                        top view, and its lateral (area-weighted) average against x/D
  M02_centreplane.png   y = 0: <T>, Favre k / U_inf^2, T_rms = sqrt(<T^2> - <T>^2), <u>
  eta_lateral.txt       x/D, lateral mean eta (bins of 0.1 D; every plate cell is split into SUB x SUB bilinear
                        sub-points carrying its area, so a bin takes the exact span share of each cell: binning
                        the grid points alone aliased the curved O-H grid (x/D 2-10) into a fixed zigzag)
The 7-7-7 laterally averaged eta (Schroeder & Thole 2014, ETA_CAzeroStudies maps, same x origin as
the DNS, averaged over their 3 pitches) at DR 1.5, BR 1.5, low and high FST, and the STAR RANS on the
same mesh (rans_50M_Lm25b_BR15_FST_ZPG, post_run1/wall_plate.csv, the same eta definition, faces
averaged per y and weighted by their share of the span as starccm/python/bl_post.py) are overlaid.
"""
import argparse, os, sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_field as pf  # noqa: E402
from tke_io import load_case, read_stat3, IDX  # noqa: E402

D, S = pf.D, pf.S
U_INF = 86.2812
RUNLAB = {'C50b_BR15': 'LES 50M (C50b)', 'C100b_BR15': 'DNS 100M (C100b)', 'C193b_BR15': 'DNS 193M (C193b)'}
DU = D / U_INF
ETA = '/mnt/Tank/777_Film_Cooling_Database/ETA_CAzeroStudies'
EXP = [('lowFST_DR1p5_M1p5__id727', 'experiment BR 1.5, low FST (Tu 0.5 %)', 'tab:blue', '-'),
       ('highFST_DR1p5_M1p5__id637', 'experiment BR 1.5, high FST', 'tab:red', '-')]
RANS = ('/mnt/Tank/STARCCM/film_cooling/rans_50M_Lm25b_BR15_FST_ZPG/post_run1/wall_plate.csv',
        'RANS 50M (STAR, same mesh)')


def rans_lateral(edges):
    """Lateral mean eta of the STAR plate faces in x bins (edges in x/D); None if the export is missing."""
    if not os.path.isfile(RANS[0]):
        return None
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'starccm', 'python'))
    from bl_post import read_csv, lateral_mean
    w = read_csv(RANS[0])
    xc, lat = lateral_mean(w['X'] / D, w['Y'] / D, w['eta'], edges)
    return xc, lat


def exp_lateral(tag):
    X = np.loadtxt(os.path.join(ETA, 'x_D.txt'))[0]
    E = np.loadtxt(os.path.join(ETA, f'eta_SmoothHoles_{tag}.txt'))
    return X, np.nanmean(E, axis=0) if np.isfinite(E).any() else None


SUB = 8


def subcell_bin(g, e, edges, s=SUB):
    """Area-weighted sums of e and of the area in x bins (edges in x/D) over the plate cells of one block.
    g (nj, ni, 2) x, y in m; e (nj, ni). Each cell is split into s*s bilinear sub-points of area/s^2."""
    nb = len(edges) - 1
    p = [g[:-1, :-1], g[:-1, 1:], g[1:, :-1], g[1:, 1:]]
    q = [e[:-1, :-1], e[:-1, 1:], e[1:, :-1], e[1:, 1:]]
    d1, d2 = p[3] - p[0], p[2] - p[1]
    area = 0.5 * np.abs(d1[..., 0] * d2[..., 1] - d1[..., 1] * d2[..., 0]) / s ** 2
    num, den = np.zeros(nb), np.zeros(nb)
    for a in (np.arange(s) + 0.5) / s:          # along j
        for b in (np.arange(s) + 0.5) / s:      # along i
            w = [(1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b]
            x = sum(wi * pi[..., 0] for wi, pi in zip(w, p)) / D
            ev = sum(wi * qi for wi, qi in zip(w, q))
            ib = np.digitize(x.ravel(), edges) - 1
            ok = (ib >= 0) & (ib < nb)
            num += np.bincount(ib[ok], (ev * area).ravel()[ok], nb)
            den += np.bincount(ib[ok], area.ravel()[ok], nb)
    return num, den


def means(S_, mt):
    """The few mean fields used here, float32 (nk, nj, ni)."""
    m = {k: S_[..., IDX[k]] / mt for k in ('rho', 'rhou', 'rhov', 'rhow', 'rhouu', 'rhovv', 'rhoww', 'T', 'TT', 'u')}
    r = m['rho']
    k = 0.5 * sum(m[f'rho{c}{c}'] / r - (m[f'rho{c}'] / r) ** 2 for c in 'uvw')
    return {'T': m['T'].astype('f4'), 'k': (k / U_INF ** 2).astype('f4'),
            'Trms': np.sqrt(np.maximum(m['TT'] - m['T'] ** 2, 0)).astype('f4'), 'u': m['u'].astype('f4')}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run')
    ap.add_argument('--set', default='A')
    ap.add_argument('--batch', type=int, help='cumulative sums at batch N instead of a set')
    ap.add_argument('--case')
    ap.add_argument('--out')
    a = ap.parse_args()
    case = a.case or a.run
    suffix, label = (f'_b{a.batch:03d}', f'batch {a.batch}') if a.batch else ('.' + a.set, f'set {a.set}')
    out = a.out or os.path.join(a.run, 'stat3' + (suffix if a.batch else '_' + a.set))
    os.makedirs(out, exist_ok=True)
    info, bl = load_case(case)
    kp = info['ktip'] - 1
    blocks = []
    mt = None
    for n in sorted(bl):
        b = bl[n]
        S_, meta = read_stat3(a.run, b, suffix)
        mt = meta['mean_time']
        f = means(S_, mt)
        del S_
        g = np.fromfile(os.path.join(case, f'grid_{n}'), '<f8').reshape(b['nk'], b['nj'], b['ni'], 3)
        f['eta'] = ((pf.T0_FS - f['T']) / (pf.T0_FS - pf.T0_COOL)).astype('f4')
        blocks.append(dict(b=b, g=g, f=f))
        print(f'block {n} read', flush=True)
    tag = (f'{os.path.basename(os.path.abspath(a.run))} stat3 {label}: sampled {mt:.3e} s = '
           f'{mt / DU:.1f} D/U = {mt / DU / 40:.2f} FT')
    print(tag)

    # ---- plate: map and lateral average (tip blocks only: hole blocks at k = ktip are the exit plane)
    fig, ax = plt.subplots(2, 1, figsize=(15, 9), gridspec_kw=dict(height_ratios=[1.0, 0.9]))
    edges = np.arange(-6, 25.05, 0.1)
    num, den = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)
    for d in blocks:
        g, e = d['g'][kp], d['f']['eta'][kp]
        m = ax[0].pcolormesh(g[..., 0] / D, g[..., 1] / D, e, shading='gouraud', cmap='jet', vmin=0, vmax=0.6)
        if d['b']['hole']:
            continue
        n_, d_ = subcell_bin(g[..., :2], e.astype('f8'), edges)
        num += n_; den += d_
    ax[0].set_xlim(-6, 25); ax[0].set_ylim(-3, 3); ax[0].set_aspect('equal')
    ax[0].set_xlabel('x/D'); ax[0].set_ylabel('y/D'); ax[0].set_title('mean η on the plate', fontsize=10)
    plt.colorbar(m, ax=ax[0], label='η', shrink=0.8)
    xc = 0.5 * (edges[1:] + edges[:-1])
    lat = np.where(den > 0, num / np.maximum(den, 1e-300), np.nan)
    np.savetxt(os.path.join(out, 'eta_lateral.txt'), np.c_[xc, lat], fmt='%.4f', header='x/D eta_lateral')
    if os.path.isdir(ETA):
        for etag, lab, c, ls in EXP:
            xe, le = exp_lateral(etag)
            ax[1].plot(xe, le, color=c, ls=ls, lw=1.2, label=lab)
    r = rans_lateral(edges)
    if r is not None:
        g = np.isfinite(r[1]) & (r[0] < 24.5)
        ax[1].plot(r[0][g], r[1][g], color='tab:purple', lw=1.5, label=RANS[1])
        np.savetxt(os.path.join(out, 'eta_lateral_rans.txt'), np.c_[r[0], r[1]], fmt='%.4f',
                   header='x/D eta_lateral (STAR RANS 50M)')
    good = np.isfinite(lat) & (xc < 24.5)
    ax[1].plot(xc[good], lat[good], 'k-', lw=2, label=f'{RUNLAB.get(os.path.basename(os.path.abspath(a.run)), os.path.basename(os.path.abspath(a.run)))} mean, BR ≈ 1.53, {mt / DU:.1f} D/U')
    ax[1].legend(fontsize=8, loc='upper right')
    ax[1].set_xlim(-6, 25); ax[1].set_ylim(0, None); ax[1].grid(alpha=0.3)
    ax[1].set_xlabel('x/D'); ax[1].set_ylabel('lateral mean η')
    sel = (xc > 0) & (xc < 20)
    ax[1].set_title(f'lateral average; area mean over x/D 0..20: {np.nanmean(lat[sel]):.4f}', fontsize=10)
    fig.suptitle(tag, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'M01_plate_eta.png'), dpi=130)
    plt.close(fig)

    # ---- centre plane
    print('building the sampler ...', flush=True)
    names = ['T', 'k', 'Trms', 'u']
    sm = pf.Sampler(blocks, names)
    X, Z, F = pf.plane_y0(sm, names, -6 * D, 22 * D, -3.5 * D, 4 * D, n=1400)
    fig, ax = plt.subplots(4, 1, figsize=(15, 16))
    spec = {'T': ('<T> (K)', 'coolwarm', 199, 300), 'k': ('k / U∞²  (Favre)', 'magma', 0, 0.03),
            'Trms': ('T_rms (K)', 'magma', 0, 25), 'u': ('<u> (m/s)', 'jet', -10, 100)}
    for axx, nm in zip(ax, names):
        lab, cm, lo, hi = spec[nm]
        m = axx.pcolormesh(X / D, Z / D, F[nm], shading='auto', cmap=cm, vmin=lo, vmax=hi)
        axx.set_aspect('equal'); axx.set_xlim(-6, 22); axx.set_ylim(-3.5, 4)
        axx.set_ylabel('z/D'); axx.set_title(lab, fontsize=10)
        plt.colorbar(m, ax=axx, label=lab, shrink=0.8)
    ax[-1].set_xlabel('x/D')
    fig.suptitle(tag + ', centre plane y = 0', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'M02_centreplane.png'), dpi=120)
    plt.close(fig)
    print('wrote', out)


if __name__ == '__main__':
    main()
