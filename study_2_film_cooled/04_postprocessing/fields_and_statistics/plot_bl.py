#!/usr/bin/env python3
"""Span-averaged boundary layer of a 4DNS field over the whole plate, like starccm/python/bl_post.py
(fig_bl_whole_domain) and compare_set.py (fig_bl) for the RANS.

usage: python3 plot_bl.py RUN_DIR [--set A|B|init] [--out DIR] [--ref RUN_DIR:SET] [--dx 0.25]

Above the plate every block's k-lines (k = 1..173, k = 173 the plate z = 0) are vertical with the
same z distribution, so the span average is taken on the grid itself: each plate point carries its
column, weighted by its share of the plate area (a quarter of each cell it touches, so the points
shared by two blocks are not counted twice), and binned in x (width --dx D) over the whole pitch.
Per x bin, from the span-averaged profiles <u>, <rho u>, <p>, <p0>:
  U_I(z):   inviscid reference velocity (Griffin, Fu & Moin 2021): isentropic from <p>(z) and the
            freestream total state (p0_ref = <p0> over z = 4..6 D, T0 300 K). Far smoother than <u>
            under the inflow turbulence (pressure scales with u'^2), and it follows the jet blockage.
  delta99:  first height where <u>/U_I reaches 0.99, or its first local maximum above 0.97 if that
            comes first (in one field the inflow turbulence leaves <u> within ~2 % of U_I above the
            layer); U_e, rho_e = U_I, rho_I there
  delta*, theta: compressible, against U_I(z), rho_I(z), integrated to z_e = 1.5 delta99;
            H = delta*/theta, Re_theta = rho_e U_e theta / mu_e
  cf = <tau_w,x> / (0.5 rho_e U_e^2), tau_w,x = mu_w du/dz at the wall (second order, one-sided),
            averaged over the wall points only (the hole exit is left out)
This is one instantaneous field: the span average over one pitch still carries the turbulence.
--ref adds the same quantities of another field (default: the start field mapped from the RANS,
'.:init', when flo2_<n> exists).

Grey: the hole opening; hatched: the inlet and exit buffers (first / last 20 points), where the
solver relaxes the flow (the exit buffer takes the wall shear down over x/D 21.5-25).
Writes P14_bl_span_averaged.png (span-averaged u map with delta99 and z_e; U_e, delta99/delta*/theta,
H, Re_theta, cf, u/U_e profiles against x/D) and bl_span_averaged.csv into --out
(default RUN_DIR/pictures_<set>).
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from plot_field import D, deck_gas, derived, load

KP = 172                         # plate plane (0-based), k = 0 the top; set from case_info ktip on load
HOLE = (-1.01, 2.37)             # hole opening on the centreline, x/D
PROFILES = (-12, -6, -2, 3, 5, 10, 15, 20, 24)


def plate_area(g):
    """Plate area per grid point: a quarter of each cell it touches."""
    p = g[..., :2]
    d1 = p[1:, 1:] - p[:-1, :-1]
    d2 = p[1:, :-1] - p[:-1, 1:]
    a = 0.5 * np.abs(d1[..., 0] * d2[..., 1] - d1[..., 1] * d2[..., 0])
    w = np.zeros(p.shape[:2])
    for sj in (slice(1, None), slice(None, -1)):
        for si in (slice(1, None), slice(None, -1)):
            w[sj, si] += 0.25 * a
    return w


def span_average(blocks, gam, cp, mu_ref, tref, mu_s, dx):
    """Per x bin: z, <u>(z), <rho>(z), <rho u>(z), <tau_w,x> over the wall points, bin centres."""
    edges = np.arange(-15.0, 25.0 + 1e-9, dx) * D
    nb = len(edges) - 1
    z = blocks[0]['g'][KP::-1, 0, 0, 2]                     # wall upward
    nz = len(z)
    su, sr, sru, sp, sp0 = (np.zeros((nz, nb)) for _ in range(5))
    tw, tww = np.zeros(nb), np.zeros(nb)
    for d in blocks:
        g = d['g'][KP]
        f = derived(d['q'][:KP + 1], gam, cp)
        rho = d['q'][KP::-1, ..., 0].reshape(nz, -1)
        u = f['u'][::-1].reshape(nz, -1)
        pp = f['p'][::-1].reshape(nz, -1)
        p0 = (pp * (1 + 0.5 * (gam - 1) * f['Mach'][::-1].reshape(nz, -1) ** 2) ** (gam / (gam - 1)))
        w = plate_area(g).ravel()
        ib = np.digitize(g[..., 0].ravel(), edges) - 1
        ok = (ib >= 0) & (ib < nb)
        ib, w = ib[ok], w[ok]
        for kk in range(nz):
            su[kk] += np.bincount(ib, w * u[kk, ok], nb)
            sr[kk] += np.bincount(ib, w * rho[kk, ok], nb)
            sru[kk] += np.bincount(ib, w * rho[kk, ok] * u[kk, ok], nb)
            sp[kk] += np.bincount(ib, w * pp[kk, ok], nb)
            sp0[kk] += np.bincount(ib, w * p0[kk, ok], nb)
        # wall shear at the wall points (no-slip: u = v = w = 0 at the plate)
        T = f['T'][KP].ravel()[ok]
        mu = mu_ref * (T / tref) ** 1.5 * (tref + mu_s) / (T + mu_s)
        z1, z2 = z[1], z[2]
        dudz = (u[1, ok] * z2 ** 2 - u[2, ok] * z1 ** 2) / (z1 * z2 * (z2 - z1))
        wall = ((f['u'][KP] == 0) & (f['v'][KP] == 0) & (f['w'][KP] == 0)).ravel()[ok]
        tw += np.bincount(ib, w * wall * mu * dudz, nb)
        tww += np.bincount(ib, w * wall, nb)
    W = np.zeros(nb)
    for d in blocks:
        g = d['g'][KP]
        ib = np.digitize(g[..., 0].ravel(), edges) - 1
        ok = (ib >= 0) & (ib < nb)
        W += np.bincount(ib[ok], plate_area(g).ravel()[ok], nb)
    with np.errstate(invalid='ignore', divide='ignore'):
        return dict(xc=0.5 * (edges[1:] + edges[:-1]), z=z, u=su / W, rho=sr / W, ru=sru / W, p=sp / W, p0=sp0 / W,
                    tau=tw / tww)


def bl_params(s, mu_ref, tref, mu_s, gam, cp, t0_ref=300.0):
    """Edge from the inviscid reference velocity U_I(z) (Griffin, Fu & Moin 2021, JFM 925 A15):
    the isentropic velocity from the span-averaged static pressure <p>(z) and the freestream total
    state (p0_ref = <p0> averaged over z = 4..6 D in the bin, T0 = 300 K). delta99 is the first
    height where <u>/U_I reaches 0.99; U_e, rho_e = U_I, rho_I there. delta*, theta are integrated
    to z_e = 1.5 delta99 with U_I(z), rho_I(z) as the local reference (so a non-uniform freestream,
    jet blockage or the free-stream turbulence above the layer do not count as deficit)."""
    z = s['z']
    nb = len(s['xc'])
    rg = cp - cp / gam
    keys = ('ze', 'ue', 'rhoe', 'd99', 'dstar', 'theta', 'H', 'Re_theta', 'cf')
    r = {k: np.full(nb, np.nan) for k in keys}
    zr = (z > 4 * D) & (z < 6 * D)
    for i in range(nb):
        u, ru, p = s['u'][:, i], s['ru'][:, i], s['p'][:, i]
        if not np.isfinite(u).all():
            continue
        p0r = s['p0'][zr, i].mean()
        m2 = np.maximum(2 / (gam - 1) * ((p0r / p) ** ((gam - 1) / gam) - 1), 0.0)
        TI = t0_ref / (1 + 0.5 * (gam - 1) * m2)
        UI = np.sqrt(m2 * gam * rg * TI)
        rhoI = p / (rg * TI)
        q = u / UI
        # 0.99 crossing, or the first local maximum of <u>/U_I above 0.97 if that comes first: in a
        # single field the inflow turbulence leaves the span average within ~2 % of U_I above the layer
        hit = np.nonzero(q >= 0.99)[0]
        pk = np.nonzero((q[1:-1] >= 0.97) & (q[1:-1] >= q[:-2]) & (q[1:-1] > q[2:]))[0] + 1
        if not len(hit) and not len(pk):
            continue
        if len(pk) and (not len(hit) or pk[0] < hit[0]):
            d99 = z[pk[0]]
        else:
            i99 = hit[0]
            if i99 == 0:
                continue
            d99 = np.interp(0.99, [q[i99 - 1], q[i99]], [z[i99 - 1], z[i99]])
        ue, rhoe, te = (np.interp(d99, z, v) for v in (UI, rhoI, TI))
        m = z <= 1.5 * d99
        fl = ru[m] / (rhoI[m] * UI[m])
        dstar = np.trapz(1 - fl, z[m])
        theta = np.trapz(fl * (1 - q[m]), z[m])
        mue = mu_ref * (te / tref) ** 1.5 * (tref + mu_s) / (te + mu_s)
        r['ze'][i], r['ue'][i], r['rhoe'][i], r['d99'][i] = 1.5 * d99, ue, rhoe, d99
        r['dstar'][i], r['theta'][i], r['H'][i] = dstar, theta, dstar / theta
        r['Re_theta'][i] = rhoe * ue * theta / mue
        r['cf'][i] = s['tau'][i] / (0.5 * rhoe * ue ** 2)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run')
    ap.add_argument('--set', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--ref', default=None)
    ap.add_argument('--dx', type=float, default=0.25)
    a = ap.parse_args()
    rset = a.set or open(os.path.join(a.run, 'restart_latest.txt')).read().strip()
    out = a.out or os.path.join(a.run, f'pictures_{rset}')
    os.makedirs(out, exist_ok=True)
    gam, cp, mu_ref, tref, mu_s = deck_gas(a.run)
    ref = a.ref
    if ref is None and rset != 'init' and os.path.exists(os.path.join(a.run, 'flo2_1')):
        ref = '.:init' if os.path.abspath(a.run) == os.path.abspath('.') else f'{a.run}:init'

    bufs = []

    def one(run, s):
        info, blocks = load(run, s)
        global KP
        KP = info['ktip'] - 1
        if not bufs:
            xall = np.concatenate([d['g'][KP, ..., 0].ravel() for d in blocks])
            ux = [np.unique(np.round(d['g'][KP, ..., 0], 7)) for d in blocks]
            xin = max(u[19] for d, u in zip(blocks, ux) if d['b']['n'] in info['inlet_chain'])
            xex = max(u[-20] for u in ux if u[-1] > xall.max() - 1e-7)
            bufs.extend([(xall.min() / D, xin / D), (xex / D, xall.max() / D)])
        sa = span_average(blocks, gam, cp, mu_ref, tref, mu_s, a.dx)
        return sa, bl_params(sa, mu_ref, tref, mu_s, gam, cp)

    sa, r = one(a.run, rset)
    tag = f"{os.path.basename(os.path.abspath(a.run))} set {rset}"
    if rset != 'init':
        tag += f", t = {float(open(os.path.join(a.run, f'time_{rset}.txt')).readline()):.3e} s"
    rr = None
    if ref:
        rrun, rs = ref.rsplit(':', 1)
        _, rr = one(rrun, rs)
        rlab = 'start field (RANS 50M mapped)' if rs == 'init' else ref

    xd = sa['xc'] / D
    with open(os.path.join(out, 'bl_span_averaged.csv'), 'w') as f:
        keys = ('ze', 'ue', 'd99', 'dstar', 'theta', 'H', 'Re_theta', 'cf')
        f.write('xD,' + ','.join(keys) + '\n')
        for i in range(len(xd)):
            f.write(f'{xd[i]:.3f},' + ','.join(f'{r[k][i]:.6g}' for k in keys) + '\n')

    fig = plt.figure(figsize=(15, 16))
    gs = fig.add_gridspec(4, 2, height_ratios=[1.1, 1, 1, 1])
    am = fig.add_subplot(gs[0, :])
    zm = sa['z'] < 3 * D
    X, Z = np.meshgrid(xd, sa['z'][zm] / D)
    c = am.pcolormesh(X, Z, sa['u'][zm], shading='auto', cmap='jet')
    am.plot(xd, r['d99'] / D, 'w-', lw=1.2, label='δ99')
    am.plot(xd, r['ze'] / D, 'w--', lw=0.8, label='z_e = 1.5 δ99 (integration limit)')
    for b in bufs:
        am.axvspan(*b, fc='none', ec='w', hatch='//', lw=0)
    am.set_xlim(-15, 25)
    am.set_ylim(0, 3)
    am.set_ylabel('z/D')
    am.set_title('span-averaged u (m/s) over the pitch, z < 3 D', fontsize=10)
    am.legend(fontsize=8, loc='upper left')
    plt.colorbar(c, ax=am, label='<u> (m/s)', pad=0.01)
    ax = np.array([[fig.add_subplot(gs[i, j]) for j in range(2)] for i in range(1, 4)])

    def line(a_, k, scale=1.0, **kw):
        for rx, lab, st in ((r, 'DNS ' + rset, '-'), (rr, rlab if rr else None, '--')):
            if rx is None:
                continue
            a_.plot(xd, rx[k] * scale, st, lw=1.2 if st == '-' else 1.0, c=kw.get('c', 'C0' if st == '-' else '0.4'),
                    label=kw.get('label', lab))

    line(ax[0, 0], 'ue')
    ax[0, 0].set_ylabel('U_e = U_I(δ99) (m/s)')
    for k, cc, lab in (('d99', 'C0', 'δ99'), ('dstar', 'C1', 'δ*'), ('theta', 'C2', 'θ')):
        ax[0, 1].plot(xd, r[k] * 1e3, '-', c=cc, label=lab)
        if rr:
            ax[0, 1].plot(xd, rr[k] * 1e3, '--', c=cc, lw=0.9)
    ax[0, 1].set_ylabel('thickness (mm)   (dashed: ' + (rlab if rr else '') + ')')
    line(ax[1, 0], 'H')
    ax[1, 0].axhline(2.59, c='k', ls=':', lw=0.8)
    ax[1, 0].axhline(1.4, c='k', ls='-.', lw=0.8)
    ax[1, 0].text(-14.5, 2.63, 'laminar 2.59', fontsize=8)
    ax[1, 0].text(-14.5, 1.44, 'turbulent ~1.4', fontsize=8)
    ax[1, 0].set_ylim(1.0, 3.5)
    ax[1, 0].set_ylabel('H = δ*/θ')
    line(ax[1, 1], 'Re_theta')
    ax[1, 1].axhline(180, c='r', ls='--', lw=0.8, label='target 180 at the hole')
    ax[1, 1].set_ylabel('Re_θ')
    line(ax[2, 0], 'cf', 1e3)
    ax[2, 0].plot(xd, 0.441 / r['Re_theta'] * 1e3, ':', c='k', lw=0.8, label='laminar 0.441/Re_θ')
    ax[2, 0].plot(xd, 0.024 * r['Re_theta'] ** -0.25 * 1e3, '-.', c='k', lw=0.8,
                  label='turbulent 0.024 Re_θ^-1/4')
    ax[2, 0].axhline(0, c='k', lw=0.5)
    ax[2, 0].set_ylabel('cf ×1e3 (span-averaged τ_w,x)')
    cm = plt.get_cmap('viridis')
    for n, x0 in enumerate(PROFILES):
        i = np.argmin(np.abs(xd - x0))
        if np.isfinite(r['ue'][i]):
            ax[2, 1].plot(sa['u'][:, i] / r['ue'][i], sa['z'] / D, c=cm(n / (len(PROFILES) - 1)),
                          label=f'x/D = {xd[i]:.1f}')
    ax[2, 1].set_ylim(0, 3)
    ax[2, 1].set_xlabel('<u>/U_e')
    ax[2, 1].set_ylabel('z/D')
    ax[2, 1].set_title('span-averaged u profiles', fontsize=10)
    for a_ in ax.flat:
        a_.grid(alpha=0.3)
        a_.legend(fontsize=7)
    for a_ in list(ax[:, 0]) + list(ax[:2, 1]):
        a_.axvspan(*HOLE, color='0.85', zorder=0)
        for b in bufs:
            a_.axvspan(*b, fc='none', ec='0.6', hatch='//', lw=0, zorder=0)
        a_.set_xlim(-15, 25)
    ax[2, 0].set_xlabel('x/D   (grey: hole opening; hatched: inlet/exit buffers)')
    ax[1, 1].set_xlabel('x/D')
    fig.suptitle(tag + f': span-averaged boundary layer (one instantaneous field, bins {a.dx} D)', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'P14_bl_span_averaged.png'), dpi=130)
    plt.close(fig)

    for x0 in (-12, -6, -2, 5, 10, 20, 24):
        i = np.argmin(np.abs(xd - x0))
        line_ = f"x/D {xd[i]:6.2f}: U_e {r['ue'][i]:6.2f}  d99 {r['d99'][i]*1e3:5.2f} mm  H {r['H'][i]:.2f}  " \
                f"Re_theta {r['Re_theta'][i]:5.0f}  cf {r['cf'][i]*1e3:6.3f}e-3"
        if rr:
            line_ += f"   | ref H {rr['H'][i]:.2f}  Re_theta {rr['Re_theta'][i]:5.0f}  cf {rr['cf'][i]*1e3:6.3f}e-3"
        print(line_)
    print('wrote', os.path.join(out, 'P14_bl_span_averaged.png'))


if __name__ == '__main__':
    main()
