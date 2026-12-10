#!/usr/bin/env python3
"""plot_stat3_planes.py, parallel and faster (speed_up_postprocessing.md): the same pictures from
the same numbers, bit for bit (check: identical PNGs on tke_test/R1, section 7).

usage: python3 plot_stat3_planes_pf.py RUN [--set A|B | --batch N] [--case CASE] [--x 1 5 10] [--out DIR]
           [--nw N] [--threads T] [--mem-gb G]

What changed against plot_stat3_planes.py, and why:
  - per block, only <u>, <v>, <w> are read (tke_io_f.read_stat3_cols, chunked): the old script
    held each block's whole 74/77-column array (13 GB for C193b block 1) to keep 3 columns;
  - no whole-case Sampler: the plane cells are located once per mesh on the grid alone and
    cached (plane_locate.py); each block worker returns only the values at its plane corners, so
    the u, v, w of all blocks and the k-d tree over all points are never in memory together;
  - blocks run in block_pool workers (--nw, default by storage: Tank 3, Elements 1), largest first,
    each in a fresh process, started only when its memory fits (block_pool.py).
The picture code below is plot_stat3_planes.py's, unchanged.
"""
import argparse, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import block_pool  # noqa: E402
import plane_locate as pl  # noqa: E402
from tke_io_f import load_case, read_stat3_cols  # noqa: E402

D, S = 0.00775, 6 * 0.00775
U_INF = 86.2812
DU = D / U_INF
# peak RSS of one worker: the interpreter with numpy/numba/scipy (~0.4 GB measured), one read chunk
# (2^19 points x 77 x 8 B = 0.32 GB), u v w as float64 columns and float32 copies (36 B/point) and
# the plane corner values (small). Checked against the measured peaks (section 7).
BASE, PER_POINT = 0.8 * block_pool.GB, 40


def work(run, b, suffix, sp):
    """Worker for one block: (sampled time, [corner values for each plane])."""
    C, meta = read_stat3_cols(run, b, suffix, list('uvw'))
    mt = meta['mean_time']
    f = {c: (C[c] / mt).astype('f4') for c in 'uvw'}     # as plot_stat3_planes: (S[..., i] / mt).astype('f4')
    del C
    return mt, [pl.take(s[b['n']], f) for s in sp]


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
    ap.add_argument('--nw', type=int, help='blocks at once (default by storage, block_pool.default_nw)')
    ap.add_argument('--threads', type=int, help='threads per worker (default cores / nw)')
    ap.add_argument('--mem-gb', type=float, help='cap on the summed worker memory estimates')
    a = ap.parse_args()
    case = a.case or a.run
    suffix, label = (f'_b{a.batch:03d}', f'batch {a.batch}') if a.batch else ('.' + a.set, f'set {a.set}')
    out = a.out or os.path.join(a.run, 'stat3' + (suffix if a.batch else '_' + a.set))
    os.makedirs(out, exist_ok=True)
    info, bl = load_case(case)
    blocks = [bl[n] for n in sorted(bl)]

    planes = [pl.plane('y0', case, blocks, -6 * D, 20 * D, -3.5 * D, 4 * D, n=1300)]
    planes += [pl.plane('x', case, blocks, xd * D, z1=3 * D, n=600) for xd in a.x]
    pl.release()
    sp = [pl.split(P) for P in planes]
    jobs = [(b['n'], (a.run, b, suffix, [{b['n']: s[b['n']]} for s in sp])) for b in blocks]
    npt = {b['n']: b['nk'] * b['nj'] * b['ni'] for b in blocks}
    parts, mts = [[] for _ in planes], {}
    for n, (mt, pp) in block_pool.run(work, jobs, lambda n: BASE + PER_POINT * npt[n],
                                      nw=a.nw or block_pool.default_nw(a.run), threads=a.threads,
                                      mem_gb=a.mem_gb):
        mts[n] = mt
        for q, part in enumerate(pp):
            parts[q].append(part)
        print(f'block {n} read', flush=True)
    mt = mts[blocks[-1]['n']]                                # the old script kept the last block's
    if len(set(mts.values())) != 1:
        print(f'warning: blocks have different sampled times {sorted(set(mts.values()))}')
    tag = (f'{os.path.basename(os.path.abspath(a.run))} stat3 {label}: sampled {mt:.3e} s = '
           f'{mt / DU:.1f} D/U = {mt / DU / 40:.2f} FT')
    print(tag, flush=True)
    res = [pl.assemble(P, parts[q], list('uvw')) for q, P in enumerate(planes)]
    del parts
    block_pool.free()

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # ---- centre plane: (<u>, <w>)
    X, Z, F = planes[0]['X'], planes[0]['Y'], res[0]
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
    block_pool.free()

    # ---- cross planes: secondary velocity (<v>, <w>)
    fig, ax = plt.subplots(1, len(a.x), figsize=(5.2 * len(a.x) + 1.2, 3.9), squeeze=False)
    ax = ax[0]
    for q, (axx, xd) in enumerate(zip(ax, a.x)):
        Y, Z, F = planes[q + 1]['X'], planes[q + 1]['Y'], res[q + 1]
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
    block_pool.free()
    print('wrote', out)


if __name__ == '__main__':
    main()
