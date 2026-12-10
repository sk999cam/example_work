#!/usr/bin/env python3
"""Pictures of a 4DNS flow field, like starccm/macros/PostProcess.java's scenes.

usage: python3 plot_field.py RUN_DIR [--set A|B|init] [--out DIR] [--ref RUN_DIR:SET]

RUN_DIR holds case_info.json, input_cpu.txt and grid_<n> (or links to them). The field is the
restart set named in restart_latest.txt (default), set A/B (flo2_<n>.S + nod2_<n>.S, any
decomposition), or 'init' (block-natural flo2_<n>, e.g. the field mapped from the RANS).
--ref adds difference plots (this field minus the reference) on the centreline.

Pictures (PNG, into --out, default RUN_DIR/pictures_<set>):
  P01 eta on the plate plane z = 0 (whole plate, near field), the exit included
  P02 T, P03 u, P06 Mach, P11 p on the centre plane y = 0 (hole, near field, whole domain)
  P13 T0 (total temperature) on the centre plane, 290-310 K: above 300 K only by unsteady
      energy separation (and the solver's error)
  P08 eta and P12 secondary velocity on cross planes x/D = 1, 5, 10 (looking upstream)
  P10 wall shear x on the plate
  D02/D11 change in T and p from --ref on the centre plane
eta = (300 - T) / (300 - 199.02), T0 of the freestream and of the coolant, as in STAR (Reports.java).
The plate plane is grid plane k = ktip (case_info.json: 173 on the 50M, 275 on the 193M) in every block; the plane sections are sampled
in the grid cells that contain them (trilinear; points in no cell, outside the hole below the
plate, are blank).
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

D = 0.00775
S = 6 * D
T0_FS, T0_COOL = 300.0, 199.02


def deck_gas(run):
    for ln in open(os.path.join(run, 'input_cpu.txt')):
        t = ln.split()
        if len(t) == 6:
            try:
                gam, cp, mu_ref, tref, mu_s, _ = map(float, t)
                if 1.0 < gam < 2.0:
                    return gam, cp, mu_ref, tref, mu_s
            except ValueError:
                pass
    raise SystemExit('no gas line in input_cpu.txt')


def load(run, rset):
    """Block-natural arrays per block: grid (nk, nj, ni, 3), q (nk, nj, ni, 5)."""
    info = json.load(open(os.path.join(run, 'case_info.json')))
    out = []
    for b in info['blocks']:
        shp = (b['nk'], b['nj'], b['ni'])
        g = np.fromfile(os.path.join(run, f"grid_{b['n']}")).reshape(*shp, 3)
        if rset == 'init':
            q = np.fromfile(os.path.join(run, f"flo2_{b['n']}")).reshape(*shp, 5)
        else:
            f = np.fromfile(os.path.join(run, f"flo2_{b['n']}.{rset}")).reshape(-1, 5)
            nd = np.fromfile(os.path.join(run, f"nod2_{b['n']}.{rset}"), '<i4').reshape(-1, 3) - 1
            q = np.full((*shp, 5), np.nan)
            q[nd[:, 2], nd[:, 1], nd[:, 0]] = f
            assert np.isfinite(q).all(), f"block {b['n']}: points missing from the restart set"
        out.append(dict(b=b, g=g, q=q))
    return info, out


def derived(q, gam, cp):
    cv = cp / gam
    rg = cp - cv
    rho = q[..., 0]
    u, v, w = (q[..., i] / rho for i in (1, 2, 3))
    T = (q[..., 4] / rho - 0.5 * (u * u + v * v + w * w)) / cv
    p = rho * rg * T
    mach = np.sqrt(u * u + v * v + w * w) / np.sqrt(gam * rg * T)
    eta = (T0_FS - T) / (T0_FS - T0_COOL)
    T0 = T + 0.5 * (u * u + v * v + w * w) / cp
    return dict(u=u, v=v, w=w, T=T, p=p, Mach=mach, eta=eta, T0=T0)


def spacing(g):
    """Largest grid edge at each point (for the solid mask below the plate)."""
    h = np.zeros(g.shape[:3])
    for ax in range(3):
        e = np.linalg.norm(np.diff(g, axis=ax), axis=-1)
        pad = [(0, 0)] * 3
        pad[ax] = (1, 0)
        h = np.maximum(h, np.pad(e, pad, mode='edge'))
        pad[ax] = (0, 1)
        h = np.maximum(h, np.pad(e, pad, mode='edge'))
    return h


class Sampler:
    """Sampling of point fields at arbitrary points: each point is located in the hexahedral grid
    cell that contains it (Newton inversion of the trilinear map, among the cells around its
    nearest grid points) and the field is interpolated trilinearly there. Points in no cell
    (below the plate outside the hole) give NaN. This follows the hole walls exactly; the earlier
    inverse-distance weighting of the 8 nearest points drew all of them from one axial grid plane
    in the hole (long thin cells), which banded the field and left teeth along the walls."""

    def __init__(self, blocks, fields):
        self.g = [d['g'] for d in blocks]
        self.shape = [d['g'].shape[:3] for d in blocks]
        self.off = np.cumsum([0] + [int(np.prod(sh)) for sh in self.shape])
        self.xyz = np.concatenate([d['g'].reshape(-1, 3) for d in blocks])
        self.h = np.concatenate([spacing(d['g']).ravel() for d in blocks])
        self.f = {k: np.concatenate([d['f'][k].ravel() for d in blocks]) for k in fields}
        self.tree = cKDTree(self.xyz)

    def _cell_of(self, idx):
        """Cell (block, k0, j0, i0) with the grid point idx as its lowest corner, clipped: (n, 4)."""
        b = np.searchsorted(self.off, idx, side='right') - 1
        loc = idx - self.off[b]
        sh = np.array(self.shape)[b]                       # (n, 3) nk nj ni
        k, r = np.divmod(loc, sh[:, 1] * sh[:, 2])
        j, i = np.divmod(r, sh[:, 2])
        return np.stack([b, np.clip(k, 0, sh[:, 0] - 2), np.clip(j, 0, sh[:, 1] - 2),
                         np.clip(i, 0, sh[:, 2] - 2)], axis=1)

    def _corners(self, cell):
        """Global point indices of the 8 corners of each cell (m, 8), order (dk, dj, di)."""
        b, k, j, i = cell.T
        sh = np.array(self.shape)[b]
        base = self.off[b]
        out = np.empty((len(cell), 8), int)
        c = 0
        for dk in (0, 1):
            for dj in (0, 1):
                for di in (0, 1):
                    out[:, c] = base + ((k + dk) * sh[:, 1] + (j + dj)) * sh[:, 2] + (i + di)
                    c += 1
        return out

    @staticmethod
    def _weights(s):
        """Trilinear weights (m, 8) and their derivatives (m, 8, 3) at local coordinates s (m, 3)
        = (xi_i, xi_j, xi_k), corner order (dk, dj, di)."""
        w = np.empty((len(s), 8)); dw = np.empty((len(s), 8, 3))
        c = 0
        for dk in (0, 1):
            fk, gk = (s[:, 2], 1.0) if dk else (1 - s[:, 2], -1.0)
            for dj in (0, 1):
                fj, gj = (s[:, 1], 1.0) if dj else (1 - s[:, 1], -1.0)
                for di in (0, 1):
                    fi, gi = (s[:, 0], 1.0) if di else (1 - s[:, 0], -1.0)
                    w[:, c] = fi * fj * fk
                    dw[:, c, 0] = gi * fj * fk
                    dw[:, c, 1] = fi * gj * fk
                    dw[:, c, 2] = fi * fj * gk
                    c += 1
        return w, dw

    def _newton(self, cell, P, it=8):
        """Local coordinates of P in each cell (unbounded, so a point outside says where to go)."""
        cor = self._corners(cell)
        X = self.xyz[cor]
        s = np.full((len(cell), 3), 0.5)
        for _ in range(it):
            w, dw = self._weights(s)
            r = np.einsum('mc,mcx->mx', w, X) - P
            J = np.einsum('mcd,mcx->mxd', dw, X)
            s = np.clip(s - np.linalg.solve(J, r[..., None])[..., 0], -50, 50)
        return cor, s

    def locate(self, pts, nnear=8, walk=40, tol=1e-3, chunk=200000):
        """Corner indices (n, 8) and trilinear weights (n, 8) of the cell holding each point, by a
        cell walk from the cells of its nearest grid points (the hole cells are long and skewed,
        so the holding cell can be several lateral cells from the nearest point); found (n,)
        False where no walk ends inside a cell."""
        n = len(pts)
        corners = np.zeros((n, 8), int)
        weights = np.zeros((n, 8))
        found = np.zeros(n, bool)
        for a in range(0, n, chunk):
            p = pts[a:a + chunk]
            fnd = found[a:a + chunk]                           # views into the outputs
            cor_, w_ = corners[a:a + chunk], weights[a:a + chunk]
            dist, near = self.tree.query(p, k=nnear, workers=-1)
            fnd_skip = dist[:, 0] > 2 * self.h[near[:, 0]]     # in the solid, far from any cell
            fnd[fnd_skip] = True                               # (cleared again below)
            for q in range(nnear):
                rows = np.nonzero(~fnd)[0]
                if not len(rows):
                    break
                self._walk(p, rows, near.reshape(len(p), nnear)[rows, q], walk, tol, cor_, w_, fnd)
            # a walk stops at a block edge, and the nearest few points can all lie in the block
            # across an interface: start the rest from the nearest point of each other block close by
            rest = np.nonzero(~fnd)[0]
            if len(rest):
                _, nb = self.tree.query(p[rest], k=64, workers=-1)
                blk = np.searchsorted(self.off, nb, side='right') - 1
                for q in range(1, 64):
                    new_blk = np.all(blk[:, q:q + 1] != blk[:, :q], axis=1)
                    rows = new_blk & ~fnd[rest]
                    if rows.any():
                        self._walk(p, rest[rows], nb[rows, q], walk, tol, cor_, w_, fnd)
            fnd[fnd_skip] = False
        return corners, weights, found

    def _walk(self, p, rows, start, walk, tol, corners, weights, found):
        """Cell walk for the points p[rows] from the cells of the grid points start."""
        cell = self._cell_of(start)
        for _ in range(walk):
            cor, s = self._newton(cell, p[rows])
            inside = np.all((s >= -tol) & (s <= 1 + tol), axis=1)
            if inside.any():
                w, _ = self._weights(np.clip(s[inside], 0, 1))
                g = rows[inside]
                corners[g], weights[g], found[g] = cor[inside], w, True
            keep = ~inside
            if not keep.any():
                return
            rows, cell, s = rows[keep], cell[keep], s[keep]
            sh = np.array(self.shape)[cell[:, 0]]
            step = np.floor(s).astype(int)[:, ::-1]            # (dk, dj, di)
            new = cell.copy()
            new[:, 1:] = np.clip(cell[:, 1:] + np.clip(step, -8, 8), 0, sh - 2)
            moved = np.any(new != cell, axis=1)                # stuck at a block edge
            rows, cell = rows[moved], new[moved]
            if not len(rows):
                return

    def sample(self, pts, names, k=None):
        cor, w, found = self.locate(np.asarray(pts, float))
        res = {}
        for nm in names:
            v = (self.f[nm][cor] * w).sum(axis=1)
            v[~found] = np.nan
            res[nm] = v
        return res


def plane_y0(sm, names, x0, x1, z0, z1, n=900):
    nx = n
    nz = max(int(n * (z1 - z0) / (x1 - x0)), 50)
    X, Z = np.meshgrid(np.linspace(x0, x1, nx), np.linspace(z0, z1, nz))
    pts = np.stack([X.ravel(), np.zeros(X.size), Z.ravel()], axis=1)
    r = sm.sample(pts, names)
    return X, Z, {k: v.reshape(X.shape) for k, v in r.items()}


def plane_x(sm, names, x, z1=0.028, n=500):
    Y, Z = np.meshgrid(np.linspace(-S / 2, S / 2, n), np.linspace(0, z1, int(n * z1 / S)))
    pts = np.stack([np.full(Y.size, x), Y.ravel(), Z.ravel()], axis=1)
    r = sm.sample(pts, names)
    return Y, Z, {k: v.reshape(Y.shape) for k, v in r.items()}


LABEL = {'|v,w|': '|(v, w)| (m/s)', 'T': 'T (K)', 'u': 'u (m/s)', 'Mach': 'Mach', 'p': 'p (Pa)', 'eta': 'η',
         'T0': 'T0 (K)', 'dT': 'ΔT (K)', 'dp': 'Δp (Pa)', 'tau_x': 'τ_x (Pa)'}
RANGE = {'T': (199.0, 300.0), 'T0': (290.0, 310.0), 'eta': (0.0, 0.6), 'tau_x': (-5.0, 30.0)}
CMAP = {'T0': 'RdBu_r', 'dT': 'RdBu_r', 'dp': 'RdBu_r', 'tau_x': 'viridis'}


def show(ax, X, Y, C, name, title):
    lo, hi = RANGE.get(name, (np.nanmin(C), np.nanmax(C)))
    if name.startswith('d'):
        a = np.nanmax(np.abs(C)) or 1.0
        lo, hi = -a, a
    m = ax.pcolormesh(X / D, Y / D, C, shading='auto', cmap=CMAP.get(name, 'jet'), vmin=lo, vmax=hi)
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=10)
    plt.colorbar(m, ax=ax, label=LABEL.get(name, name), shrink=0.8)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--set', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--ref', default=None, help='RUN_DIR:SET for difference plots')
    a = ap.parse_args()
    rset = a.set or open(os.path.join(a.run, 'restart_latest.txt')).read().strip()
    out = a.out or os.path.join(a.run, f'pictures_{rset}')
    os.makedirs(out, exist_ok=True)
    gam, cp, mu_ref, tref, mu_s = deck_gas(a.run)
    info, blocks = load(a.run, rset)
    tag = f"{os.path.basename(os.path.abspath(a.run))} set {rset}"
    if rset != 'init':
        tl = open(os.path.join(a.run, f'time_{rset}.txt')).readline().strip()
        tag += f", t = {float(tl):.3e} s"
    for d in blocks:
        d['f'] = derived(d['q'], gam, cp)
    names = ['T', 'u', 'Mach', 'p', 'eta', 'v', 'w', 'T0']
    if a.ref:
        rrun, rs = a.ref.rsplit(':', 1)
        _, rblocks = load(rrun, rs)
        for d, r in zip(blocks, rblocks):
            fr = derived(r['q'], gam, cp)
            d['f']['dT'] = d['f']['T'] - fr['T']
            d['f']['dp'] = d['f']['p'] - fr['p']
        names += ['dT', 'dp']
    print('building the sampler ...', flush=True)
    sm = Sampler(blocks, names)

    def save(fig, name):
        fig.suptitle(tag, fontsize=9)
        fig.savefig(os.path.join(out, name + '.png'), dpi=150, bbox_inches='tight')
        plt.close(fig)
        print('wrote', name)

    # ---- plate plane (k = ktip in every block): eta, wall shear
    kp = info['ktip'] - 1
    for name, rng, fname in (('eta', None, 'P01_eta_plate'), ('tau_x', None, 'P10_wall_shear_x_plate')):
        for view, (x0, x1), suffix in (('whole', (-15 * D, 25 * D), ''), ('near', (-2 * D, 8 * D), '_near')):
            fig, ax = plt.subplots(figsize=(13, 3.6) if view == 'whole' else (9, 4.6))
            for d in blocks:
                g = d['g'][kp]
                if name == 'eta':
                    C = d['f']['eta'][kp]
                else:
                    f, ga = d['f'], d['g']
                    T = f['T'][kp]
                    mu = mu_ref * (T / tref) ** 1.5 * (tref + mu_s) / (T + mu_s)
                    dz = ga[kp - 1, ..., 2] - ga[kp, ..., 2]
                    C = mu * (f['u'][kp - 1] - f['u'][kp]) / dz
                    wall = (f['u'][kp] == 0) & (f['v'][kp] == 0) & (f['w'][kp] == 0)
                    C = np.where(wall, C, np.nan)
                lo, hi = RANGE[name]
                m = ax.pcolormesh(g[..., 0] / D, g[..., 1] / D, C, shading='gouraud',
                                  cmap=CMAP.get(name, 'jet'), vmin=lo, vmax=hi)
            ax.set_xlim(x0 / D, x1 / D)
            ax.set_ylim(-3, 3)
            ax.set_aspect('equal')
            ax.set_xlabel('x/D')
            ax.set_ylabel('y/D')
            ax.set_title(('plate η (z = 0, the hole exit included)' if name == 'eta'
                          else 'plate wall shear τ_x (first point above the wall)'), fontsize=10)
            plt.colorbar(m, ax=ax, label=LABEL[name], shrink=0.8)
            save(fig, fname + suffix)

    # ---- centre plane y = 0
    views = {'hole': (-6.5 * D, 3.2 * D, -3.6 * D, 1.2 * D),
             'near': (-1.5 * D, 12 * D, -0.5 * D, 4.5 * D),
             'domain': (-15 * D, 25 * D, -3.4 * D, 10 * D)}
    cnames = [('T', 'P02_Temperature_centreline'), ('u', 'P03_Velocity_x_centreline'),
              ('Mach', 'P06_Mach_centreline'), ('p', 'P11_Pressure_centreline'),
              ('T0', 'P13_T0_centreline')]
    if a.ref:
        cnames += [('dT', 'D02_dT_centreline'), ('dp', 'D11_dp_centreline')]
    for v, (x0, x1, z0, z1) in views.items():
        X, Z, r = plane_y0(sm, [c for c, _ in cnames], x0, x1, z0, z1,
                           n=1400 if v == 'domain' else 900)
        for c, fname in cnames:
            fig, ax = plt.subplots(figsize=(13, 4.5) if v == 'domain' else (9, 5))
            show(ax, X, Z, r[c], c, f'centre plane y = 0: {LABEL[c]}' +
                 (f' (minus {a.ref})' if c.startswith('d') else ''))
            ax.set_xlabel('x/D')
            ax.set_ylabel('z/D')
            save(fig, f'{fname}_{v}')

    # ---- cross planes, looking upstream (y axis reversed, as seen from downstream)
    for xd in (1, 5, 10):
        Y, Z, r = plane_x(sm, ['eta', 'v', 'w'], xd * D)
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
        show(ax[0], Y, Z, r['eta'], 'eta', f'η at x/D = {xd} (looking upstream)')
        sp = np.hypot(r['v'], r['w'])
        show(ax[1], Y, Z, sp, '|v,w|', f'secondary velocity at x/D = {xd}')
        ax[1].streamplot(Y[0] / D, Z[:, 0] / D, np.nan_to_num(r['v']), np.nan_to_num(r['w']),
                         color='k', density=1.2, linewidth=0.5, arrowsize=0.6)
        for x in ax:
            x.invert_xaxis()
            x.set_xlabel('y/D')
            x.set_ylabel('z/D')
        save(fig, f'P08_eta_x_D={xd}')
    print('pictures in', out)


if __name__ == '__main__':
    main()
