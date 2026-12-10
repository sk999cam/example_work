#!/usr/bin/env python3
"""Mach number in the centreline plane sampler (samp_cl), one PNG per record, then a GIF.

    python3 plot_cl_movie.py RUN_DIR [--out DIR] [--vmax 0.45] [--every 1] [--np 24] [--fps 12] [--no-ext]
                             [--with-T [--tmin 190 --tmax 300]]

The cl sampler covers x/D -3..25, z/D 0..3 at y = 0 (1401 x 195 points, z fastest); the full plane is
shown. Where the run also has the cl_ext sampler (make_cl_ext.py: samp_cl_ext.bin and cl_ext_grid.npz,
from C50b job 6), the frame is the combined plane x/D -6..25, z/D -3.5..5 with the hole interior;
cl_ext records are matched to cl records by time (the step count restarts in every job), and a cl record without one shows that part grey. M = |u| / sqrt(gamma R T) from the recorded rho u v w T (gas from input_cpu.txt). Each frame
carries t U/D, the solver step and t (ms) in the top right corner. Records repeated after a crash
restart are dropped (as tke_io.read_sampler). Frames: <out>/cl_mach_NNNNN.png in time order;
movie: <out>/cl_mach.gif (out: RUN_DIR/hist_samp_cl by default). With --with-T the temperature is shown below
the Mach number: cl_mach_T_NNNNN.png and cl_mach_T.gif. With cl_ext the raster is clipped to the exact hole outline at
y = 0 (plane_outline.py, cached as RUN_DIR/cl_outline.npy) and the outline drawn as a thin line, so the hole walls are
straight; the sampled values are unchanged (--no-outline: the raw staircase).
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tke_io import read_points, sampler_list  # noqa: E402
import plot_field as pf  # noqa: E402
from plot_cvp import plane_xyz  # noqa: E402
import plane_outline  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
from scipy.ndimage import distance_transform_edt  # noqa: E402

D, U = 7.75e-3, 86.2812
NX, NZ = 1401, 195
G = {}


def tkey(t):
    """Record key: the time in ns (the solver step restarts at 0 in every job)."""
    return int(round(t * 1e9))


def records(run):
    """(record index, step, time) per kept record, in time order."""
    tt = np.loadtxt(os.path.join(run, 'samp_cl.time'), ndmin=2)
    last = {}
    for r, s, t in zip(tt[:, 0].astype(int), tt[:, 1].astype(int), tt[:, 2]):
        last[r] = (s, t)
    npts = G['npts']
    nrec = os.path.getsize(os.path.join(run, 'samp_cl.bin')) // (npts * 5 * 4)
    return [(r, *last[r]) for r in sorted(last) if r < nrec]


def fields(path, npts, r):
    """Mach number and T of record r."""
    q = np.asarray(np.memmap(path, '<f4', 'r', offset=r * npts * 20, shape=(npts, 5)), np.float64)
    return {'M': np.sqrt(q[:, 1]**2 + q[:, 2]**2 + q[:, 3]**2) / np.sqrt(G['gam'] * G['R'] * q[:, 4]),
            'T': q[:, 4]}


def frame(args):
    i, (r, step, t) = args
    if 'ext' in G:
        e = G['ext']
        F = {k: np.full(len(G['X']) * len(G['Z']), np.nan) for k in G['vars']}
        f = fields(G['bin'], G['npts'], r)
        for k in G['vars']:
            F[k][e['icl']] = f[k]
        if tkey(t) in e['recs']:
            f = fields(e['bin'], len(e['iext']), e['recs'][tkey(t)])
            for k in G['vars']:
                F[k][e['iext']] = f[k]
        for v in F.values():                       # nearest value a few pixels past the walls, cut by the clip
            v[G['fill'][0]] = v[G['fill'][1]]
        F = {k: np.ma.masked_invalid(v.reshape(len(G['X']), len(G['Z']))) for k, v in F.items()}
    else:
        f = fields(G['bin'], G['npts'], r)
        F = {k: f[k].reshape(NX, NZ) for k in G['vars']}
    h = 2.6 if 'ext' not in G else 4.4
    nv = len(G['vars'])
    fig, axs = plt.subplots(nv, 1, figsize=(16, h * nv - 0.4 * (nv - 1)), squeeze=False)  # stacked: the plane is wide
    for ax, k in zip(axs[:, 0], G['vars']):
        cmap, lo, hi, lab = {'M': ('viridis', 0, G['vmax'], 'Mach'),
                             'T': ('coolwarm', G['tmin'], G['tmax'], 'T (K)')}[k]
        ax.set_facecolor('0.75')
        pc = ax.pcolormesh(G['X'], G['Z'], F[k].T, cmap=cmap, vmin=lo, vmax=hi, shading='auto', rasterized=True)
        if 'outline' in G:      # hole walls as straight vector edges (presentation/pictures W4)
            ax.add_patch(Polygon(G['poly'], closed=True, fc='0.75', ec='k', lw=G['lw'], joinstyle='round',
                                 antialiased=True, zorder=3))
        ax.set_aspect('equal')
        ax.set_xlim(G['X'].min(), G['X'].max())
        ax.set_ylim(G['Z'].min(), G['Z'].max())
        ax.set_xlabel('x/D')
        ax.set_ylabel('z/D')
        fig.colorbar(pc, ax=ax, pad=0.01, fraction=0.02, label=lab)
    what = ' and '.join({'M': 'Mach', 'T': 'T'}[k] for k in G['vars'])
    axs[0, 0].set_title(f"{G['name']}: {what}, centreline plane y = 0", fontsize=10, loc='left')
    axs[0, 0].set_title(f"t U/D = {t * U / D:6.2f}   step {step}   t = {t * 1e3:.4f} ms", fontsize=10,
                        loc='right', family='monospace')
    fig.tight_layout()
    fn = os.path.join(G['out'], f"cl_{G['tag']}_{i:05d}.png")
    fig.savefig(fn, dpi=110 * G['ss'])
    if G['ss'] > 1:     # supersampled: box-filter down to the 110-dpi frame (anti-aliases every edge)
        from PIL import Image
        im = Image.open(fn).convert('RGB')
        im.resize((im.width // G['ss'], im.height // G['ss']), Image.Resampling.BOX).save(fn)
    plt.close(fig)
    return fn


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run')
    ap.add_argument('--out')
    ap.add_argument('--vmax', type=float, default=0.45)
    ap.add_argument('--every', type=int, default=1, help='use every n-th record')
    ap.add_argument('--np', type=int, default=24)
    ap.add_argument('--fps', type=float, default=12)
    ap.add_argument('--with-T', action='store_true', help='temperature below the Mach number (cl_mach_T_*)')
    ap.add_argument('--tmin', type=float, default=190.0)
    ap.add_argument('--tmax', type=float, default=300.0)
    ap.add_argument('--lw', type=float, default=0.8, help='outline width (pt)')
    ap.add_argument('--ss', type=int, default=1, help='render at ss x dpi and downsample (anti-aliasing)')
    ap.add_argument('--no-outline', action='store_true', help='raw sampled staircase at the hole walls')
    ap.add_argument('--no-ext', action='store_true', help='cl only, even if cl_ext exists')
    a = ap.parse_args()
    out = a.out or os.path.join(a.run, 'hist_samp_cl')
    os.makedirs(out, exist_ok=True)
    gam, cp, *_ = pf.deck_gas(a.run)
    pfile = {s[0]: s[3] for s in sampler_list(a.run)}['cl']
    ib, _ = read_points(os.path.join(a.run, pfile))
    assert len(ib) == NX * NZ, f'cl has {len(ib)} points, expected {NX * NZ}'
    xyz = plane_xyz(a.run, 'cl', (NX, NZ))
    G.update(bin=os.path.join(a.run, 'samp_cl.bin'), npts=len(ib), gam=gam, R=cp * (gam - 1) / gam,
             X=xyz[:, 0, 0] / D, Z=xyz[0, :, 2] / D,  # rows at fixed x, columns at fixed z
             vmax=a.vmax, out=out, vars=['M', 'T'] if a.with_T else ['M'], ss=a.ss,
             tag='mach_T' if a.with_T else 'mach', tmin=a.tmin, tmax=a.tmax,
             name=os.path.basename(os.path.abspath(a.run)))
    gfile, ebin = os.path.join(a.run, 'cl_ext_grid.npz'), os.path.join(a.run, 'samp_cl_ext.bin')
    if not a.no_ext and os.path.exists(gfile) and os.path.exists(ebin):
        g = np.load(gfile)
        et = np.loadtxt(os.path.join(a.run, 'samp_cl_ext.time'), ndmin=2)
        nrec = os.path.getsize(ebin) // (len(g['iext']) * 20)
        recs_e = {tkey(t): int(r) for r, t in zip(et[:, 0], et[:, 2]) if r < nrec}
        G.update(X=g['x'], Z=g['z'], ext=dict(icl=g['icl'], iext=g['iext'], bin=ebin, recs=recs_e))
        print(f'cl_ext: {len(recs_e)} records', flush=True)
        if not a.no_outline:
            nx, nz = len(g['x']), len(g['z'])
            have = np.zeros(nx * nz, bool)
            have[g['icl']] = have[g['iext']] = True
            d, (ii, jj) = distance_transform_edt(~have.reshape(nx, nz), return_indices=True)
            m = (d > 0) & (d <= 3)
            P = plane_outline.outline(a.run) / D
            G.update(fill=(np.flatnonzero(m), (ii * nz + jj)[m]), outline=P,
                     poly=plane_outline.solid_polygon(P, g['x'][0], g['x'][-1], g['z'][0] - 1.0), lw=a.lw)
    recs = records(a.run)[::a.every]
    print(f'{len(recs)} records, t U/D {recs[0][2] * U / D:.2f}-{recs[-1][2] * U / D:.2f}', flush=True)
    with Pool(a.np) as p:
        files = p.map(frame, list(enumerate(recs)), chunksize=4)
    from PIL import Image
    ims = [Image.open(f).convert('RGB') for f in files]
    pal = ims[len(ims) // 2].quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    ims = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in ims]
    gif = os.path.join(out, f"cl_{G['tag']}.gif")
    ims[0].save(gif, save_all=True, append_images=ims[1:], duration=int(1000 / a.fps), loop=0, optimize=False)
    print(f'wrote {len(files)} frames and {gif} ({os.path.getsize(gif) / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
