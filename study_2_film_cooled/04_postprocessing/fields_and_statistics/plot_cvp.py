#!/usr/bin/env python3
"""Counter-rotating vortex pair (CVP) in the cross-stream planes x/D = 4 and 10.

    python3 plot_cvp.py RUN_DIR [--t0 TUD] [--t1 TUD] [--out DIR] [--no-rans]

The plane samplers x4 and x10 (samp_x4/x10.bin; 301 y x 195 z points over one pitch, z/D 0..3) are
averaged over t U/D in [t0, t1] (default: the last 8 D/U recorded). From the mean u v w T:
  - streamwise vorticity omega_x = dw/dy - dv/dz (on the sampler grid);
  - per half-pitch (y < 0, y > 0), above z/D 0.1 (outside the wall layer): the circulation of each
    sign, Gamma = integral of omega_x dA, the omega_x-weighted centre (y, z) of the dominant sign,
    and the peak |omega_x| D/U;
  - eta = (T0_inf - T) / (T0_inf - T0_cool) from the static T (as plot_field.py).
A single record is shown too: the instantaneous field is turbulent, the CVP is a mean-flow feature.
With the RANS start field ('init', the RANS 50M mapped onto the DNS grid; --no-rans skips it), the
same quantities from the steady RANS at the same points, for comparison.
Writes <out>/C01_cvp_planes.png and prints a table (out: RUN_DIR/pictures_cvp by default).
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tke_io import read_sampler, read_points, sampler_list  # noqa: E402
import plot_field as pf  # noqa: E402

D, U = 7.75e-3, 86.2812
NY, NZ = 301, 195


def plane_xyz(run, name, shape=(NY, NZ)):
    """Sampler point coordinates (shape + (3,)), trilinear in the grid as the solver samples."""
    import json
    info = json.load(open(os.path.join(run, 'case_info.json')))
    shapes = {b['n']: (b['nk'], b['nj'], b['ni']) for b in info['blocks']}
    pfile = {s[0]: s[3] for s in sampler_list(run)}[name]
    ib, w = read_points(os.path.join(run, pfile))
    xyz = np.zeros((len(ib), 3))
    for nb in np.unique(ib[:, 0]):
        G = np.fromfile(os.path.join(run, f'grid_{nb}')).reshape(*shapes[nb], 3)
        m = ib[:, 0] == nb
        i, j, k = ib[m, 1] - 1, ib[m, 2] - 1, ib[m, 3] - 1
        acc = 0
        for c in (0, 1):
            for bb in (0, 1):
                for aa in (0, 1):
                    wt = (np.where(aa, w[m, 0], 1 - w[m, 0]) * np.where(bb, w[m, 1], 1 - w[m, 1])
                          * np.where(c, w[m, 2], 1 - w[m, 2]))
                    acc = acc + wt[:, None] * G[k + c, j + bb, i + aa]
        xyz[m] = acc
    xyz = xyz.reshape(*shape, 3)
    # the row on the periodic side y = +S/2 is located in the block at -S/2 (same data, periodic):
    # unwrap it, or the y spacing there is -S (negative areas, wrong gradients)
    S = 6 * D
    for j in range(1, shape[0]):
        while xyz[j, 0, 1] < xyz[j - 1, 0, 1] - 0.5 * S:
            xyz[j, :, 1] += S
    return xyz


def omega_x(Y, Z, v, w):
    """dw/dy - dv/dz on the (NY, NZ) plane grid (y uniform, z stretched)."""
    dwdy = np.gradient(w, Y[:, 0], axis=0)
    dvdz = np.gradient(v, Z[0, :], axis=1)
    return dwdy - dvdz


def cvp_metrics(Y, Z, om, zmin=0.1 * D):
    """Per half-pitch: circulation of each sign, centre and peak of the dominant sign."""
    dA = np.gradient(Y[:, 0])[:, None] * np.gradient(Z[0, :])[None, :]
    out = {}
    for half, m in (('y<0', Y < 0), ('y>0', Y > 0)):
        m = m & (Z > zmin)
        o = np.where(m, om, 0.0)
        gp = (np.clip(o, 0, None) * dA).sum() / (U * D)
        gn = (np.clip(o, None, 0) * dA).sum() / (U * D)
        dom = np.clip(o, 0, None) if gp > -gn else -np.clip(o, None, 0)
        s = dom.sum()
        yc = (dom * Y).sum() / s / D if s > 0 else np.nan
        zc = (dom * Z).sum() / s / D if s > 0 else np.nan
        out[half] = dict(Gpos=gp, Gneg=gn, yc=yc, zc=zc, peak=np.abs(o).max() * D / U,
                         sign='+' if gp > -gn else '-')
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run')
    ap.add_argument('--t0', type=float)
    ap.add_argument('--t1', type=float)
    ap.add_argument('--out')
    ap.add_argument('--no-rans', action='store_true')
    a = ap.parse_args()
    out = a.out or os.path.join(a.run, 'pictures_cvp')
    os.makedirs(out, exist_ok=True)
    gam, cp, *_ = pf.deck_gas(a.run)
    cv = cp / gam

    planes = {}
    for name in ('x4', 'x10'):
        t, s, Q = read_sampler(a.run, name)
        tud = t * U / D
        t1 = a.t1 if a.t1 is not None else tud[-1]
        t0 = a.t0 if a.t0 is not None else t1 - 8.0
        k = (tud >= t0) & (tud <= t1)
        xyz = plane_xyz(a.run, name)
        Y, Z = xyz[..., 1], xyz[..., 2]

        def prim(q):
            rho = q[..., 0]
            u, v, w = q[..., 1], q[..., 2], q[..., 3]
            return dict(u=u, v=v, w=w, T=q[..., 4], rho=rho)
        # the sampler records rho u v w T (primitive)
        M = Q[k].astype(np.float64).mean(axis=0).reshape(NY, NZ, 5)
        I = Q[np.where(k)[0][-1]].astype(np.float64).reshape(NY, NZ, 5)
        mean, inst = prim(M), prim(I)
        for f in (mean, inst):
            f['eta'] = (pf.T0_FS - f['T']) / (pf.T0_FS - pf.T0_COOL)
            f['om'] = omega_x(Y, Z, f['v'], f['w'])
        planes[name] = dict(Y=Y, Z=Z, mean=mean, inst=inst, n=int(k.sum()), t0=t0, t1=t1,
                            x=xyz[..., 0].mean() / D)

    if not a.no_rans:
        print('RANS start field: loading and building the sampler ...', flush=True)
        info, blocks = pf.load(a.run, 'init')
        for d in blocks:
            d['f'] = pf.derived(d['q'], gam, cp)
        sm = pf.Sampler(blocks, ['u', 'v', 'w', 'T', 'eta'])
        for name, P in planes.items():
            pts = np.stack([np.full(P['Y'].size, P['x'] * D), P['Y'].ravel(), P['Z'].ravel()], axis=1)
            r = sm.sample(pts, ['u', 'v', 'w', 'T', 'eta'])
            f = {kk: r[kk].reshape(NY, NZ) for kk in r}
            f['om'] = omega_x(P['Y'], P['Z'], np.nan_to_num(f['v']), np.nan_to_num(f['w']))
            P['rans'] = f

    cols = [('inst', 'DNS one record'), ('mean', 'DNS mean')] + ([] if a.no_rans else [('rans', 'RANS (start field)')])
    fig, ax = plt.subplots(2, len(cols), figsize=(5.2 * len(cols), 7.6), squeeze=False)
    print(f"{'plane':5s} {'field':5s} {'half':4s} {'Gamma+/UD':>9s} {'Gamma-/UD':>9s} {'sign':>4s} "
          f"{'yc/D':>6s} {'zc/D':>6s} {'peak wx D/U':>11s}")
    for r, (name, P) in enumerate(planes.items()):
        Y, Z = P['Y'] / D, P['Z'] / D
        for c, (key, title) in enumerate(cols):
            f = P[key]
            A = ax[r, c]
            lim = 2.0 if key != 'inst' else 6.0
            pc = A.pcolormesh(Y, Z, f['om'] * D / U, cmap='RdBu_r', vmin=-lim, vmax=lim, shading='auto')
            A.contour(Y, Z, f['eta'], levels=[0.1, 0.3, 0.5], colors='k', linewidths=0.8)
            sy, sz = slice(None, None, 10), slice(None, None, 8)
            A.quiver(Y[sy, sz], Z[sy, sz], f['v'][sy, sz], f['w'][sy, sz], scale=150, width=0.003, color='0.25')
            A.set_aspect('equal')
            A.set_xlim(-3, 3)
            A.set_ylim(0, 3)
            A.set_title(f"x/D {P['x']:.0f}: {title}", fontsize=9)
            if c == 0:
                A.set_ylabel('z/D')
            if r == 1:
                A.set_xlabel('y/D')
            fig.colorbar(pc, ax=A, shrink=0.7, label='ω_x D/U')
            if key != 'inst':
                mt = cvp_metrics(P['Y'], P['Z'], np.nan_to_num(f['om']))
                for half, v in mt.items():
                    print(f"{name:5s} {key:5s} {half:4s} {v['Gpos']:9.3f} {v['Gneg']:9.3f} {v['sign']:>4s} "
                          f"{v['yc']:6.2f} {v['zc']:6.2f} {v['peak']:11.2f}")
                    A.plot(v['yc'], v['zc'], 'k+', ms=10)
    P = planes['x4']
    fig.suptitle(f"{os.path.basename(os.path.abspath(a.run))}: CVP, ω_x (colour), (v, w) (arrows), "
                 f"η 0.1/0.3/0.5 (black); mean over t U/D {P['t0']:.1f}-{P['t1']:.1f} ({P['n']} records)",
                 fontsize=10)
    fig.tight_layout()
    fn = os.path.join(out, 'C01_cvp_planes.png')
    fig.savefig(fn, dpi=130)
    print('wrote', fn)


if __name__ == '__main__':
    main()
