#!/usr/bin/env python3
"""Mean in-plane / secondary velocity with streamlines on the PIV-style planes, from the istats = 3 sums.

usage: python3 plot_stat3_planes.py RUN [--set A|B | --batch N] [--case CASE] [--x 1 5 10] [--out DIR]

The Reynolds means <u>, <v>, <w> (stat3 'u', 'v', 'w', as a PIV measures them) are interpolated onto
  - the centre plane y = 0 (x/D -6..20, z/D -3.5..4, the hole included): colour <w>/U_inf, streamlines
    of (<u>, <w>);
  - cross planes x/D = 1, 5, 10 by default (one pitch, z/D 0..3, +y to the right): colour
    |(<v>, <w>)|/U_inf, streamlines of the secondary velocity (<v>, <w>).
Points in the solid are blank. Writes into DIR (default RUN/stat3_<S>/ or RUN/stat3_bNNN/):
  V01_centreplane_uw.png, V02_crossplanes_vw.png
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
DU = D / U_INF


def stream(ax, X, Y, U, V, density):
    """Streamlines of (U, V) on a uniform grid; NaN (solid) set to 0 so lines end at the wall."""
    U, V = np.nan_to_num(U), np.nan_to_num(V)
    ax.streamplot(X[0], Y[:, 0], U, V, color='k', linewidth=0.6, density=density, arrowsize=0.7,
                  broken_streamlines=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run')
    ap.add_argument('--set', default='B')
    ap.add_argument('--batch', type=int, help='cumulative sums at batch N instead of a set')
    ap.add_argument('--case')
    ap.add_argument('--x', type=float, nargs='+', default=[1.0, 5.0, 10.0])
    ap.add_argument('--out')
    a = ap.parse_args()
    case = a.case or a.run
    suffix, label = (f'_b{a.batch:03d}', f'batch {a.batch}') if a.batch else ('.' + a.set, f'set {a.set}')
    out = a.out or os.path.join(a.run, 'stat3' + (suffix if a.batch else '_' + a.set))
    os.makedirs(out, exist_ok=True)
    info, bl = load_case(case)
    blocks, mt = [], None
    for n in sorted(bl):
        b = bl[n]
        S_, meta = read_stat3(a.run, b, suffix)
        mt = meta['mean_time']
        f = {c: (S_[..., IDX[c]] / mt).astype('f4') for c in 'uvw'}
        del S_
        g = np.fromfile(os.path.join(case, f'grid_{n}'), '<f8').reshape(b['nk'], b['nj'], b['ni'], 3)
        blocks.append(dict(b=b, g=g, f=f))
        print(f'block {n} read', flush=True)
    tag = (f'{os.path.basename(os.path.abspath(a.run))} stat3 {label}: sampled {mt:.3e} s = '
           f'{mt / DU:.1f} D/U = {mt / DU / 40:.2f} FT')
    print(tag, flush=True)
    sm = pf.Sampler(blocks, list('uvw'))

    # ---- centre plane: (<u>, <w>)
    X, Z, F = pf.plane_y0(sm, list('uvw'), -6 * D, 20 * D, -3.5 * D, 4 * D, n=1300)
    fig, ax = plt.subplots(1, 1, figsize=(16, 5.6))
    m = ax.pcolormesh(X / D, Z / D, F['w'] / U_INF, shading='auto', cmap='RdBu_r', vmin=-0.3, vmax=0.3)
    stream(ax, X / D, Z / D, F['u'], F['w'], density=(4.0, 1.4))
    ax.set_aspect('equal'); ax.set_xlim(-6, 20); ax.set_ylim(-3.5, 4)
    ax.set_xlabel('x/D'); ax.set_ylabel('z/D')
    ax.set_title('centre plane y = 0: <w>/U∞ (colour), streamlines of (<u>, <w>)', fontsize=10)
    plt.colorbar(m, ax=ax, label='<w> / U∞', shrink=0.8)
    fig.suptitle(tag, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'V01_centreplane_uw.png'), dpi=150)
    plt.close(fig)

    # ---- cross planes: secondary velocity (<v>, <w>)
    fig, ax = plt.subplots(1, len(a.x), figsize=(5.2 * len(a.x) + 1.2, 3.9), squeeze=False)
    ax = ax[0]
    for axx, xd in zip(ax, a.x):
        Y, Z, F = pf.plane_x(sm, list('uvw'), xd * D, z1=3 * D, n=600)
        mag = np.hypot(F['v'], F['w']) / U_INF
        m = axx.pcolormesh(Y / D, Z / D, mag, shading='auto', cmap='viridis', vmin=0, vmax=0.25)
        stream(axx, Y / D, Z / D, F['v'], F['w'], density=1.6)
        axx.set_aspect('equal'); axx.set_xlim(-3, 3); axx.set_ylim(0, 3)
        axx.set_xlabel('y/D'); axx.set_title(f'x/D = {xd:g}', fontsize=10)
        print(f'x/D {xd:g}: max |(v, w)|/U {np.nanmax(mag):.3f}', flush=True)
    ax[0].set_ylabel('z/D')
    fig.colorbar(m, ax=list(ax), label='|(<v>, <w>)| / U∞', shrink=0.85)
    fig.suptitle(tag + ': secondary velocity (+y to the right)', fontsize=10)
    fig.savefig(os.path.join(out, 'V02_crossplanes_vw.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('wrote', out)


if __name__ == '__main__':
    main()
