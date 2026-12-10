#!/usr/bin/env python3
"""Mach number in a plane sampler, one PNG per record, then a GIF (plot_cl_movie.py for any plane).

    python3 plot_samp_movie.py RUN_DIR NAME [NAME ...] [--vmax 0.45] [--every 1] [--np 24] [--fps 12]
                               [--with-T [--tmin 190 --tmax 300]]

NAME: piv_cl, piv_x4, x4, x10, z000 (from job 6), z010, z050, z100 (to job 5) (cl: plot_cl_movie.py, which adds cl_ext).
The plane's requested points (make_tke_inputs.plane / exp_plane, x/D y/D z/D) give the grid; each
plane is shown whole, on its two varying coordinates:
  x4, x10, piv_x4   y/D (span) against z/D        z010, z050, z100   x/D against y/D
  piv_cl            x/D against z/D (the Schroeder PIV window)
Points the solver does not sample (in solids: piv_cl, piv_x4) stay grey; they are matched to the grid
by their sampled position. M = |u| / sqrt(gamma R T); t U/D, the step and t (ms) top right.
Records repeated after a crash restart are dropped. Where the run has <name>_ext (make_x_ext.py:
samp_<name>_ext.bin + <name>_ext_grid.npz, x4 / x10 from C50b job 6), the frame is the combined plane
to z/D 5; ext records are matched by time (the step count restarts in every job), a record without one shows the band grey. Out: RUN_DIR/hist_samp_<name>/<name>_mach_NNNNN.png
and <name>_mach.gif. With --with-T the temperature is shown as well (wide planes: below the Mach number,
cross planes: beside it): <name>_mach_T_NNNNN.png and <name>_mach_T.gif.
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tke_io import read_points, sampler_list  # noqa: E402
import plot_field as pf  # noqa: E402
import make_tke_inputs as mt  # noqa: E402

D, U = 7.75e-3, 86.2812
LABEL = {'x4': 'cross plane x/D = 4', 'x10': 'cross plane x/D = 10', 'piv_x4': 'PIV cross plane x/D = 4',
         'z010': 'wall-parallel plane z/D = 0.1', 'z050': 'wall-parallel plane z/D = 0.5',
         'z100': 'wall-parallel plane z/D = 1', 'z000': 'wall plane z/D = 0', 'piv_cl': 'PIV centreline plane y = 0'}
G = {}
VARS = {'M': lambda q, g: np.sqrt(q[:, 1]**2 + q[:, 2]**2 + q[:, 3]**2) / np.sqrt(g['gam'] * g['R'] * q[:, 4]),
        'T': lambda q, g: q[:, 4]}
STYLE = {'M': lambda g: ('viridis', 0, g['vmax'], 'Mach'),
         'T': lambda g: ('coolwarm', g['tmin'], g['tmax'], 'T (K)')}


def point_xyz(run, pfile):
    """(npts, 3) sampled positions, trilinear in the grid as the solver samples."""
    info = json.load(open(os.path.join(run, 'case_info.json')))
    shapes = {b['n']: (b['nk'], b['nj'], b['ni']) for b in info['blocks']}
    ib, w = read_points(os.path.join(run, pfile))
    xyz = np.zeros((len(ib), 3))
    for nb in np.unique(ib[:, 0]):
        g = np.fromfile(os.path.join(run, f'grid_{nb}')).reshape(*shapes[nb], 3)
        m = ib[:, 0] == nb
        i, j, k = ib[m, 1] - 1, ib[m, 2] - 1, ib[m, 3] - 1
        acc = 0
        for c in (0, 1):
            for bb in (0, 1):
                for aa in (0, 1):
                    wt = (np.where(aa, w[m, 0], 1 - w[m, 0]) * np.where(bb, w[m, 1], 1 - w[m, 1])
                          * np.where(c, w[m, 2], 1 - w[m, 2]))
                    acc = acc + wt[:, None] * g[k + c, j + bb, i + aa]
        xyz[m] = acc
    return xyz


def requested(run, name):
    """Requested points (n, 3) in D and the plane shape, as make_tke_inputs.py made them."""
    meta = json.load(open(os.path.join(run, 'tke_inputs.json')))['samplers'].get(name)
    if meta is None:  # added after tke_inputs.json (z000): the same plane rule
        info = json.load(open(os.path.join(run, 'case_info.json')))
        return mt.plane(name, 0.02, info['span'] / D)
    if name.startswith('piv'):
        P, shp = mt.exp_plane(meta['source'])
    else:
        info = json.load(open(os.path.join(run, 'case_info.json')))
        P, shp = mt.plane(name, 0.02, info['span'] / D)
    assert list(shp) == list(meta['shape']), (shp, meta['shape'])
    return P, shp


def records(run, name, npts):
    tt = np.loadtxt(os.path.join(run, f'samp_{name}.time'), ndmin=2)
    last = {}
    for r, s, t in zip(tt[:, 0].astype(int), tt[:, 1].astype(int), tt[:, 2]):
        last[r] = (s, t)
    nrec = os.path.getsize(os.path.join(run, f'samp_{name}.bin')) // (npts * 20)
    return [(r, *last[r]) for r in sorted(last) if r < nrec]


def tkey(t):
    """Record key: the time in ns (the solver step restarts at 0 in every job)."""
    return int(round(t * 1e9))


def frame(args):
    i, (r, step, t) = args
    q = np.asarray(np.memmap(G['bin'], '<f4', 'r', offset=r * G['npts'] * 20, shape=(G['npts'], 5)), np.float64)
    F = {k: np.full(G['A'].size, np.nan) for k in G['vars']}
    for k in G['vars']:
        F[k][G['idx']] = VARS[k](q, G)
    e = G.get('ext')
    if e and tkey(t) in e['recs']:
        q = np.asarray(np.memmap(e['bin'], '<f4', 'r', offset=e['recs'][tkey(t)] * len(e['iext']) * 20,
                                 shape=(len(e['iext']), 5)), np.float64)
        for k in G['vars']:
            F[k][e['iext']] = VARS[k](q, G)
    nv = len(G['vars'])
    # wide planes (cl, z planes): one above the other; cross planes: side by side
    fig, axs = plt.subplots(nv if G['wide'] else 1, 1 if G['wide'] else nv, figsize=G['figsize'], squeeze=False)
    for ax, k in zip(axs.flat, G['vars']):
        M = np.ma.masked_invalid(F[k].reshape(G['A'].shape))
        cmap, lo, hi, lab = STYLE[k](G)
        ax.set_facecolor('0.75')
        pc = ax.pcolormesh(G['A'], G['B'], M, cmap=cmap, vmin=lo, vmax=hi, shading='auto', rasterized=True)
        ax.set_aspect('equal')
        ax.set_xlim(G['A'].min(), G['A'].max())
        ax.set_ylim(G['B'].min(), G['B'].max())
        ax.set_xlabel(G['labels'][0])
        ax.set_ylabel(G['labels'][1])
        fig.colorbar(pc, ax=ax, pad=0.01, fraction=0.03 if G['wide'] else 0.046, label=lab)
    what = ' and '.join({'M': 'Mach', 'T': 'T'}[k] for k in G['vars'])
    axs.flat[0].set_title(f"{G['run']}: {what}, {LABEL.get(G['name'], G['name'])}", fontsize=9, loc='left')
    stamp = f"t U/D = {t * U / D:6.2f}   step {step}   t = {t * 1e3:.4f} ms"
    axs.flat[-1 if not G['wide'] else 0].set_title(stamp, fontsize=9 if G['wide'] else 8, loc='right',
                                                   family='monospace')
    fig.tight_layout()
    fn = os.path.join(G['out'], f"{G['name']}_{G['tag']}_{i:05d}.png")
    fig.savefig(fn, dpi=110)
    plt.close(fig)
    return fn


def plane_setup(run, name, no_ext=False):
    """Display grid of a plane sampler: A, B (2-D, the two varying coordinates in D), idx (sampled point n ->
    flat grid node), ext (the <name>_ext band: bin, iext, recs by time key) or None, axis labels, npts."""
    pfile = {s[0]: s[3] for s in sampler_list(run)}[name]
    P, shp = requested(run, name)
    xyz = point_xyz(run, pfile) / D
    npts = len(xyz)
    info = json.load(open(os.path.join(run, 'case_info.json')))
    span = info['span'] / D
    # match sampled points to the requested grid (y folded into the span as make_tke_inputs did)
    ymin = xyz[:, 1].min()
    Pf = P.copy()
    Pf[:, 1] = ymin + np.mod(Pf[:, 1] - ymin, span)
    xf = xyz.copy()
    xf[:, 1] = ymin + np.mod(xf[:, 1] - ymin, span)
    if npts == len(P):
        idx = np.arange(npts)
        dist = np.linalg.norm(xf - Pf, axis=1)
    else:
        dist, idx = cKDTree(Pf).query(xf)
    assert dist.max() < 1e-4, f'{name}: sampled points {dist.max():.2e} D from the grid'
    assert len(np.unique(idx)) == npts, f'{name}: two points on one grid node'
    ax_ = np.argsort(np.ptp(P, axis=0))[::-1][:2]          # the two varying coordinates
    a0, a1 = sorted(ax_)                                      # x before y before z
    Pg = P.reshape(*shp, 3)
    A, B = Pg[..., a0], Pg[..., a1]
    ext = None
    gfile, ebin = os.path.join(run, f'{name}_ext_grid.npz'), os.path.join(run, f'samp_{name}_ext.bin')
    if not no_ext and os.path.exists(gfile) and os.path.exists(ebin):
        # combined grid with the <name>_ext band (make_x_ext.py): base point n -> ibase[n]
        g = np.load(gfile)
        A, B = np.meshgrid(g['a'], g['b'], indexing='ij')
        idx = g['ibase'][idx]
        et = np.loadtxt(os.path.join(run, f'samp_{name}_ext.time'), ndmin=2)
        nrec = os.path.getsize(ebin) // (len(g['iext']) * 20)
        ext = dict(bin=ebin, iext=g['iext'], recs={tkey(t): int(r) for r, t in zip(et[:, 0], et[:, 2]) if r < nrec})
        print(f'{name}_ext: {len(ext["recs"])} records', flush=True)
    return dict(A=A, B=B, idx=idx, ext=ext, labels=['xyz'[a0] + '/D', 'xyz'[a1] + '/D'], npts=npts, nreq=len(P))


def movie(run, name, a, gam, cp):
    pl = plane_setup(run, name, a.no_ext)
    A, B, idx, ext, npts = pl['A'], pl['B'], pl['idx'], pl['ext'], pl['npts']
    w, h = np.ptp(A), np.ptp(B)
    wide = w / h > 3
    figsize = (16, max(2.4, 16 * h / w + 1.0)) if wide else (8, 8 * h / w * 0.9 + 1.4)
    vars_ = ['M', 'T'] if a.with_T else ['M']
    if a.with_T:
        figsize = (figsize[0], 2 * figsize[1] - 0.6) if wide else (2 * figsize[0] - 0.8, figsize[1])
    tag = 'mach_T' if a.with_T else 'mach'
    out = os.path.join(run, f'hist_samp_{name}')
    os.makedirs(out, exist_ok=True)
    G.clear()
    G.update(bin=os.path.join(run, f'samp_{name}.bin'), npts=npts, gam=gam, R=cp * (gam - 1) / gam, idx=idx,
             A=A, B=B, labels=pl['labels'], figsize=figsize, wide=wide, vmax=a.vmax,
             vars=vars_, tag=tag, tmin=a.tmin, tmax=a.tmax,
             out=out, name=name, run=os.path.basename(os.path.abspath(run)), ext=ext)
    recs = records(run, name, npts)[::a.every]
    print(f'{name}: {npts} of {pl["nreq"]} points, {len(recs)} records, t U/D '
          f'{recs[0][2] * U / D:.2f}-{recs[-1][2] * U / D:.2f}', flush=True)
    with Pool(a.np) as p:
        files = p.map(frame, list(enumerate(recs)), chunksize=4)
    from PIL import Image
    ims = [Image.open(f).convert('RGB') for f in files]
    pal = ims[len(ims) // 2].quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    ims = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in ims]
    gif = os.path.join(out, f'{name}_{tag}.gif')
    ims[0].save(gif, save_all=True, append_images=ims[1:], duration=int(1000 / a.fps), loop=0)
    print(f'{name}: wrote {len(files)} frames and {gif} ({os.path.getsize(gif) / 1e6:.1f} MB)', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run')
    ap.add_argument('names', nargs='+')
    ap.add_argument('--vmax', type=float, default=0.45)
    ap.add_argument('--every', type=int, default=1, help='use every n-th record')
    ap.add_argument('--np', type=int, default=24)
    ap.add_argument('--fps', type=float, default=12)
    ap.add_argument('--with-T', action='store_true', help='temperature next to the Mach number (<name>_mach_T_*)')
    ap.add_argument('--tmin', type=float, default=190.0)
    ap.add_argument('--tmax', type=float, default=300.0)
    ap.add_argument('--no-ext', action='store_true', help='base plane only, even if <name>_ext exists')
    a = ap.parse_args()
    gam, cp, *_ = pf.deck_gas(a.run)
    for name in a.names:
        movie(a.run, name, a, gam, cp)


if __name__ == '__main__':
    main()
