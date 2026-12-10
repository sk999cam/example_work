#!/usr/bin/env python3
"""Old against new 50M mesh: statistics and pictures.

    python3 compare_meshes.py OLD.cgns NEW.cgns OUTDIR [--jumps OLD.json NEW.json]

Writes into OUTDIR:
  stats.json                 per-block dims, points, min edge, max growth, displacement
  fig1_plate_cellsize.png    plate plane (k = plate), cell size, whole domain
  fig2_plate_hole.png        plate plane mesh lines around the hole (y > 0 half)
  fig3_plate_cd25.png        close-up of the col-dom-2/5 face at x/D 0.54
  fig4_lines.png             cell size along index lines crossing the changed interfaces
  fig5_hole_section.png      metering-hole cross-section (k = 230) mesh lines
  fig6_jumps.png             worst spacing jump per interface (needs --jumps)

Indices are CGNS 1-based; arrays are stored (nk, nj, ni). col-dom blocks: k = 1 at the top,
k = 173 on the plate. Hole blocks: k = 173 on the plate, k > 173 down the hole.
"""
import argparse, json, os, sys

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'coarsning', 'python'))
from coarsen.cgnsio import read_topology  # noqa: E402

D = 7.75e-3
KPLATE = 173   # rans_50M_Lm25b's plate plane; per mesh: kplate(f)
KHOLE = 230    # rans_50M_Lm25b's metering-hole plane (z/D ~ -0.6); per mesh: khole(f)
ZHOLE = None   # z of that plane, set from the first (reference) mesh


def kplate(f):
    """Plate plane of this mesh: the last k plane of the col-dom blocks (k = 1 at the top)."""
    return f['Base/col-dom-1/GridCoordinates/CoordinateZ/ data'].shape[0]


def khole(f):
    """Hole-block k plane nearest the reference mesh's KHOLE plane in z."""
    z = np.asarray(f['Base/hole-core/GridCoordinates/CoordinateZ/ data'][:, 0, 0])
    return int(np.argmin(np.abs(z - ZHOLE))) + 1


def plane(f, zn, k):
    """(nj, ni, 3) points of plane k (1-based)."""
    g = f[f'Base/{zn}/GridCoordinates']
    return np.stack([g[f'Coordinate{c}'][' data'][k - 1] for c in 'XYZ'], axis=-1)


def block(f, zn):
    g = f[f'Base/{zn}/GridCoordinates']
    return np.stack([g[f'Coordinate{c}'][' data'][...] for c in 'XYZ'], axis=-1)


def block_stats(P):
    """Min edge and max adjacent-cell growth along each index direction (i, j, k)."""
    out = {}
    for name, ax in (('i', 2), ('j', 1), ('k', 0)):
        h = np.linalg.norm(np.diff(P, axis=ax), axis=-1)
        a = np.take(h, np.arange(h.shape[ax] - 1), axis=ax)
        b = np.take(h, np.arange(1, h.shape[ax]), axis=ax)
        g = np.maximum(a / b, b / a)
        out[f'min_edge_{name}'] = float(h.min())
        out[f'max_growth_{name}'] = float(g.max())
    return out


def stats(fo, fn, zo, zn_):
    rows = {}
    for zn in zn_:
        Po, Pn = block(fo, zn), block(fn, zn)
        r = dict(dims_old=list(zo[zn].dims[:3]), dims_new=list(zn_[zn].dims[:3]),
                 old=block_stats(Po), new=block_stats(Pn))
        if Po.shape == Pn.shape:
            d = np.linalg.norm(Pn - Po, axis=-1)
            r['max_move'] = float(d.max())
            r['frac_moved'] = float((d > 1e-12).mean())
        rows[zn] = r
        print(f'{zn:11s} {str(r["dims_old"]):16s} -> {str(r["dims_new"]):16s} '
              f'min edge {r["old"]["min_edge_i"] * 1e6:6.1f}/{r["old"]["min_edge_j"] * 1e6:6.1f}'
              f' -> {r["new"]["min_edge_i"] * 1e6:6.1f}/{r["new"]["min_edge_j"] * 1e6:6.1f} um'
              + (f'  moved {r["max_move"] * 1e6:8.2f} um ({r["frac_moved"] * 100:4.1f} %)'
                 if 'max_move' in r else '  re-distributed'), flush=True)
    return rows


def cellsize(P):
    """sqrt(cell area) of a (nj, ni, 3) plane, at cell centres."""
    a = P[1:, 1:] - P[:-1, :-1]
    b = P[1:, :-1] - P[:-1, 1:]
    return np.sqrt(0.5 * np.linalg.norm(np.cross(a, b), axis=-1))


def mesh_lines(ax, P, step=1, **kw):
    x, y = P[..., 0] / D, P[..., 1] / D
    segs = [np.c_[x[j, :], y[j, :]] for j in range(0, x.shape[0], step)] + \
           [np.c_[x[:, i], y[:, i]] for i in range(0, x.shape[1], step)]
    segs += [np.c_[x[-1, :], y[-1, :]], np.c_[x[:, -1], y[:, -1]]]
    ax.add_collection(LineCollection(segs, **kw))


def chain(planes, zones, names, target):
    """Points along one index line crossing blocks names[0] -> names[1] -> ...
    Starts in names[0] at the face point (with names[1]) nearest `target` (x, y in D)."""
    out = []
    end = None
    for n, zn in enumerate(names):
        P = planes[zn]
        nxt = names[n + 1] if n + 1 < len(names) else None
        prv = names[n - 1] if n > 0 else None
        if nxt:
            c = next(c for c in zones[zn].conns if c.donor == nxt)
        else:
            c = next(c for c in zones[zn].conns if c.donor == prv)
        d = c.normal
        if end is None:
            fi = c.lo[d] - 1
            face = P[:, fi, :] if d == 0 else P[fi, :, :]
            t = int(np.argmin(np.hypot(face[:, 0] / D - target[0], face[:, 1] / D - target[1])))
        else:
            dist = np.linalg.norm(P - end, axis=-1)
            jj, ii = np.unravel_index(np.argmin(dist), dist.shape)
            t = jj if d == 0 else ii
        line = P[t, :, :] if d == 0 else P[:, t, :]
        if end is not None and np.linalg.norm(line[0] - end) > np.linalg.norm(line[-1] - end):
            line = line[::-1]
        if end is None and c.lo[d] == 1:
            line = line[::-1]                     # run towards the face with names[1]
        out.append(line if not out else line[1:])
        end = line[-1]
    L = np.concatenate(out)
    ds = np.linalg.norm(np.diff(L, axis=0), axis=-1)
    s = np.concatenate([[0], np.cumsum(ds)])
    bounds = np.cumsum([len(o) for o in out])[:-1] - 1
    return L, s, ds, bounds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('old')
    ap.add_argument('new')
    ap.add_argument('out')
    ap.add_argument('--jumps', nargs=2)
    ap.add_argument('--no-stats', action='store_true')
    ap.add_argument('--labels', nargs=2, default=['old: rans_50M_Lm25 (C50)', 'new: rans_50M_Lm25b (C50b)'])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    zo, zn_ = read_topology(a.old), read_topology(a.new)
    fo, fn = h5py.File(a.old, 'r'), h5py.File(a.new, 'r')
    names = list(zn_)
    tags = tuple(a.labels)

    if not a.no_stats:
        S = stats(fo, fn, zo, zn_)
        json.dump(S, open(os.path.join(a.out, 'stats.json'), 'w'), indent=1)

    global ZHOLE
    ZHOLE = float(fo['Base/hole-core/GridCoordinates/CoordinateZ/ data'][KHOLE - 1, 0, 0])
    kp, kh = [kplate(f) for f in (fo, fn)], [khole(f) for f in (fo, fn)]
    print(f'plate planes k = {kp}, hole planes k = {kh} (z/D {ZHOLE / D:.3f})', flush=True)
    pl = [{z: plane(f, z, k) for z in names} for f, k in zip((fo, fn), kp)]
    tops = [{z: zz[z] for z in names} for zz in (zo, zn_)]

    # fig1: plate cell size
    fig, axs = plt.subplots(2, 1, figsize=(16, 7.5), constrained_layout=True)
    for ax, P, t in zip(axs, pl, tags):
        for z in names:
            h = cellsize(P[z])
            m = ax.pcolormesh(P[z][..., 0] / D, P[z][..., 1] / D, np.log10(h * 1e6), vmin=1.0, vmax=3.3, cmap='turbo',
                              shading='flat', rasterized=True)
            for e in (P[z][0], P[z][-1], P[z][:, 0], P[z][:, -1]):
                ax.plot(e[:, 0] / D, e[:, 1] / D, 'k-', lw=0.4)
        ax.set_aspect('equal')
        ax.set_xlim(-15, 25); ax.set_ylim(-3, 3)
        ax.set_title(f'{t}: plate plane, log10 sqrt(cell area) [µm]')
        ax.set_ylabel('y/D')
    axs[1].set_xlabel('x/D')
    fig.colorbar(m, ax=axs, shrink=0.8, label='log10 cell size (µm)')
    fig.savefig(os.path.join(a.out, 'fig1_plate_cellsize.png'), dpi=150)
    plt.close(fig)

    # fig1b: zoom of cell size around the hole
    fig, axs = plt.subplots(1, 2, figsize=(16, 5.6), constrained_layout=True)
    for ax, P, t in zip(axs, pl, tags):
        for z in names:
            h = cellsize(P[z])
            m = ax.pcolormesh(P[z][..., 0] / D, P[z][..., 1] / D, np.log10(h * 1e6), vmin=1.0,
                              vmax=3.0, cmap='turbo', shading='flat', rasterized=True)
            for e in (P[z][0], P[z][-1], P[z][:, 0], P[z][:, -1]):
                ax.plot(e[:, 0] / D, e[:, 1] / D, 'k-', lw=0.5)
        ax.set_aspect('equal'); ax.set_xlim(-3.5, 4.5); ax.set_ylim(-3, 3)
        ax.set_title(t); ax.set_xlabel('x/D'); ax.set_ylabel('y/D')
    fig.colorbar(m, ax=axs, shrink=0.8, label='log10 sqrt(cell area) on the plate (µm)')
    fig.savefig(os.path.join(a.out, 'fig1b_plate_cellsize_hole.png'), dpi=150)
    plt.close(fig)

    # fig2/3: mesh lines
    for fname, xl, yl, step, lw in (('fig2_plate_hole.png', (-3.2, 4.2), (0, 3.05), 2, 0.25),
                                    ('fig3_plate_cd25.png', (0.0, 1.1), (1.75, 2.55), 1, 0.4)):
        fig, axs = plt.subplots(1, 2, figsize=(17, 4.6 if step == 2 else 6.4),
                                constrained_layout=True)
        for ax, P, t in zip(axs, pl, tags):
            for z in names:
                col = {'col-dom-5': 'tab:red', 'col-dom-2': 'tab:blue', 'col-dom-1': 'tab:blue',
                       'col-dom-3': 'tab:blue'}.get(z, 'tab:green' if z.startswith('hole') else 'k')
                mesh_lines(ax, P[z], step=step, colors=col, linewidths=lw)
            ax.set_aspect('equal'); ax.set_xlim(*xl); ax.set_ylim(*yl)
            ax.set_xlabel('x/D'); ax.set_ylabel('y/D')
            ax.set_title(f'{t}' + ('  (every 2nd line)' if step == 2 else '  (every line)'))
        fig.suptitle('plate plane: collar blocks col-dom-1/2/3 blue, col-dom-5 red, hole blocks green')
        fig.savefig(os.path.join(a.out, fname), dpi=170)
        plt.close(fig)

    # fig4: 1-D lines
    cases = [
        ('spanwise at x/D 0.54 (plate): hole core → O-block → collar → col-dom-5 → periodic',
         ['hole-core', 'hole-jp', 'col-dom-2', 'col-dom-5'], (0.54, 0.0), KPLATE, 'y'),
        ('spanwise at x/D 2.0 (plate): O-block → collar → col-dom-5 → periodic',
         ['hole-jp', 'col-dom-2', 'col-dom-5'], (2.0, 1.0), KPLATE, 'y'),
        ('streamwise at y/D 2.5 (plate): inlet → col-dom-16 → 8 → 5 → 11 → 13 → exit',
         ['col-dom-16', 'col-dom-8', 'col-dom-5', 'col-dom-11', 'col-dom-13'], (-15, 2.5), KPLATE,
         'x'),
        ('metering hole, k = 230 (z/D ≈ −0.6): wall → O-block (hole-jp) → core',
         ['hole-jp', 'hole-core'], (0.0, 1.0), KHOLE, 's'),
    ]
    fig, axs = plt.subplots(len(cases), 1, figsize=(13, 3.4 * len(cases)), constrained_layout=True)
    for ax, (title, chainn, tgt, k, coord) in zip(axs, cases):
        for P0, t, st, f, zz in zip(pl, tags, ('o-', 's-'), (fo, fn), (zo, zn_)):
            planes = P0 if k == KPLATE else {z: plane(f, z, khole(f)) for z in chainn}
            L, s, ds, bnd = chain(planes, zz, chainn, tgt)
            xc = {'x': L[:-1, 0] / D, 'y': L[:-1, 1] / D, 's': s[:-1] / D}[coord]
            xm = 0.5 * (xc + {'x': L[1:, 0] / D, 'y': L[1:, 1] / D, 's': s[1:] / D}[coord])
            ax.semilogy(xm, ds * 1e6, st, ms=2.2, lw=0.8, label=t)
            for b in bnd:
                ax.axvline({'x': L[b, 0], 'y': L[b, 1], 's': s[b]}[coord] / D, c='0.6', lw=0.6,
                           ls='--')
        ax.set_title(title, fontsize=10)
        ax.set_ylabel('cell length (µm)')
        ax.set_xlabel({'x': 'x/D', 'y': 'y/D', 's': 'distance from the wall / D'}[coord])
        ax.grid(alpha=0.3, which='both')
        ax.legend(fontsize=8)
    fig.savefig(os.path.join(a.out, 'fig4_lines.png'), dpi=140)
    plt.close(fig)

    # fig5: hole section
    holes = [z for z in names if z.startswith('hole')]
    fig, axs = plt.subplots(2, 2, figsize=(15, 12), constrained_layout=True)
    for col, (f, t) in enumerate(zip((fo, fn), tags)):
        for row, (xl, yl) in enumerate((((-1.8, 1.3), (-1.0, 1.0)), ((0.35, 1.2), (0.0, 0.75)))):
            ax = axs[row, col]
            for z in holes:
                mesh_lines(ax, plane(f, z, khole(f)), step=1,
                           colors='tab:green' if z != 'hole-core' else 'k',
                           linewidths=0.3 if row == 0 else 0.6)
            ax.set_aspect('equal'); ax.set_xlim(*xl); ax.set_ylim(*yl)
            ax.set_xlabel('x/D'); ax.set_ylabel('y/D')
            ax.set_title(f'{t}: hole blocks, plane k = {khole(f)}' + ('' if row == 0 else ' (zoom)'))
    fig.suptitle('metering hole cross-section: O-blocks green, core black')
    fig.savefig(os.path.join(a.out, 'fig5_hole_section.png'), dpi=150)
    plt.close(fig)

    if a.jumps:
        J = [json.load(open(p)) for p in a.jumps]
        key = lambda r: tuple(sorted([(r['a'], r['fa']), (r['b'], r['fb'])]))
        # a block pair can have several connections (hole blocks: 3 k ranges); keep the worst
        worst = []
        for rows in J:
            w = {}
            for r in rows:
                w[key(r)] = max(w.get(key(r), 0.0), r['ratio'])
            worst.append(w)
        top = sorted(worst[0], key=lambda k: -worst[0][k])[:30]
        lab = ['/'.join(n for n, _ in k) for k in top]
        vo = [worst[0][k] for k in top]
        vn = [worst[1].get(k, np.nan) for k in top]
        rows = top
        fig, ax = plt.subplots(figsize=(13, 6.5), constrained_layout=True)
        xx = np.arange(len(rows))
        ax.bar(xx - 0.2, vo, 0.4, label=tags[0], color='tab:red')
        ax.bar(xx + 0.2, vn, 0.4, label=tags[1], color='tab:blue')
        ax.axhline(1.5, c='k', ls='--', lw=0.8, label='1.5 (target)')
        ax.set_xticks(xx); ax.set_xticklabels(lab, rotation=70, ha='right', fontsize=8)
        ax.set_ylabel('worst first-cell spacing ratio across the face')
        ax.set_title('interface spacing jumps: worst per block pair, the 30 worst in the old mesh')
        ax.legend()
        fig.savefig(os.path.join(a.out, 'fig6_jumps.png'), dpi=140)
        plt.close(fig)


if __name__ == '__main__':
    main()
