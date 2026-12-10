#!/usr/bin/env python3
"""Favre TKE budget and T''^2 budget from the istats = 3 sums of 4dns_cpu_eff_tke.f90.

usage: python3 tke_budget.py RUN (--set A|B | --batch N | --batches N0 N1) [--case CASE]
           [--out DIR] [--fields] [--no-planes]

  --set S          cumulative sums stat3_<n>.S (all the sampled time so far)
  --batch N        cumulative sums at batch N (stat3_<n>_bNNN)
  --batches N0 N1  the mean over the time between batches N0 and N1 (difference of the sums;
                   N0 = 0 means from the start), e.g. one flow-through
CASE holds case_info.json and grid_<n> (default RUN). Output in DIR (default
RUN/budget_<label>): budget_regions.txt (volume integrals per region of regions.txt, W and
K^2 kg/s), budget_planes.npz + PNGs (centre plane y = 0, cross-planes x/D = 1, 4, 10), and with
--fields budget_<n>.npz per block (float32, all terms).

TKE, k = R_ii / 2 with rho R_ij = <rho u''_i u''_j> (Favre, u'' = u - U, U = <rho u>/<rho>):
  0 = -C + P + Tt + Tp + Tv + PD - eps + M + Res          (Res holds d(rho k)/dt and errors)
  C   = d(rho U_j k)/dx_j                                  mean convection
  P   = -rho R_ij dU_i/dx_j                                production
  Tt  = -d/dx_j <rho u''_i u''_i u''_j>/2                  turbulent transport
  Tp  = -d<p' u''_j>/dx_j                                  pressure transport
  Tv  = d<tau'_ij u''_i>/dx_j                              viscous diffusion
  PD  = <p' du''_k/dx_k>                                   pressure-dilatation
  eps = <tau'_ij du''_i/dx_j> = <Phi> - <tau_ij> d<u_i>/dx_j   dissipation (W/m^3)
  M   = <u''_i> (d<tau_ij>/dx_j - d<p>/dx_i)               mass-flux terms
T''^2 (theta = ~T''^2, from rho cv DT/Dt = -p div u + Phi - div q; W/m^3 / cv -> K^2 kg/m^3/s):
  0 = -Cth + Pth + Tth + Dth - chi + PWth + VHth + Resth
  Cth = d(rho U_j theta/2)/dx_j,  Pth = -<rho u''_j T''> dT~/dx_j,
  Tth = -d/dx_j <rho u''_j T''^2>/2,  Dth = -(1/cv) d<T'' q_j>/dx_j,
  chi = -(1/cv) <q_j dT''/dx_j> (>= 0),  PWth = -(1/cv) <T'' p div u>,  VHth = (1/cv) <T'' Phi>
Gradients: fd_ops (the solver's operator and metrics), per block. The solver zeroes tau and q in
the inlet and exit buffers; points with all mean tau = 0 are masked (NaN, not integrated). Block
faces carry the interface caveat (tau and q averaged there, gradients not); chi on block faces is
taken from the first interior point. Check (1-sample run, all fluctuations zero): every term
vanishes to 1e-12 of its scale in block interiors.
"""
import argparse, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tke_io import load_case, grid, read_stat3, IDX, CP, CV  # noqa: E402
from fd_ops import metrics, grad, volume  # noqa: E402

D = 0.00775
TKE = ['C', 'P', 'Tt', 'Tp', 'Tv', 'PD', 'eps', 'M', 'Res']
TH = ['Cth', 'Pth', 'Tth', 'Dth', 'chi', 'PWth', 'VHth', 'Resth']
MEANS = ['rho', 'k', 'theta', 'T', 'U', 'mu']


def div_(F, Mt):
    return sum(grad(F[..., m], Mt)[..., m] for m in range(3))


def budget_block(S, mt, X):
    """All terms on one block from its sums S (nk, nj, ni, 74) and sampled time mt."""
    m = lambda n: S[..., IDX[n]] / mt  # noqa: E731
    Mt = metrics(X)
    r = m('rho')
    U = np.stack([m('rhou'), m('rhov'), m('rhow')], -1) / r[..., None]
    ur = np.stack([m('u'), m('v'), m('w')], -1)                 # Reynolds <u_i>
    upp = ur - U                                               # <u''_i>
    rR = np.empty(r.shape + (3, 3))                            # rho R_ij
    for (a, b), n in {(0, 0): 'rhouu', (1, 1): 'rhovv', (2, 2): 'rhoww', (0, 1): 'rhouv',
                      (0, 2): 'rhouw', (1, 2): 'rhovw'}.items():
        rR[..., a, b] = rR[..., b, a] = m(n) - r * U[..., a] * U[..., b]
    k = 0.5 * np.trace(rR, axis1=-2, axis2=-1) / r
    p = m('p')
    tau = np.empty(r.shape + (3, 3))
    for (a, b), n in {(0, 0): 'txx', (1, 1): 'tyy', (2, 2): 'tzz', (0, 1): 'txy', (0, 2): 'txz',
                      (1, 2): 'tyz'}.items():
        tau[..., a, b] = tau[..., b, a] = m(n)
    buf = np.all(tau.reshape(tau.shape[:3] + (9,)) == 0.0, -1)
    gU = grad(U, Mt)                                           # [..., i, j] = dU_i/dx_j
    gur = grad(ur, Mt)
    out = {}
    out['C'] = div_(r[..., None] * U * k[..., None], Mt)
    out['P'] = -np.einsum('...ij,...ij', rR, gU)
    q2u = np.stack([m('rhoq2u'), m('rhoq2v'), m('rhoq2w')], -1)
    U2 = np.einsum('...i,...i', U, U)
    Ft = 0.5 * (q2u - (r * U2)[..., None] * U - 2.0 * (r * k)[..., None] * U
                - 2.0 * np.einsum('...ij,...i', rR, U))
    out['Tt'] = -div_(Ft, Mt)
    pu = np.stack([m('pu'), m('pv'), m('pw')], -1) - p[..., None] * ur
    out['Tp'] = -div_(pu, Mt)
    tu = np.stack([m('tau_u_x'), m('tau_u_y'), m('tau_u_z')], -1) - np.einsum('...ij,...i', tau, ur)
    out['Tv'] = div_(tu, Mt)
    out['PD'] = m('pdiv') - p * np.trace(gur, axis1=-2, axis2=-1)
    out['eps'] = m('phi') - np.einsum('...ij,...ij', tau, gur)
    dtau = np.stack([div_(tau[..., i, :], Mt) for i in range(3)], -1)
    out['M'] = np.einsum('...i,...i', upp, dtau - grad(p, Mt))
    out['Res'] = (-out['C'] + out['P'] + out['Tt'] + out['Tp'] + out['Tv'] + out['PD'] - out['eps']
                  + out['M'])
    # T''^2
    Tf = m('rhoT') / r
    th = m('rhoTT') / r - Tf ** 2
    gT = grad(Tf, Mt)
    uT = np.stack([m('rhouT'), m('rhovT'), m('rhowT')], -1) - (r * Tf)[..., None] * U   # <rho u'' T''>
    q = np.stack([m('qx'), m('qy'), m('qz')], -1)
    out['Cth'] = div_(0.5 * (r * th)[..., None] * U, Mt)
    out['Pth'] = -np.einsum('...j,...j', uT, gT)
    uTT = (np.stack([m('rhouTT'), m('rhovTT'), m('rhowTT')], -1) - (r * Tf ** 2)[..., None] * U
           - (r * th)[..., None] * U - 2.0 * Tf[..., None] * uT)
    out['Tth'] = -div_(0.5 * uTT, Mt)
    Tq = np.stack([m('qxT'), m('qyT'), m('qzT')], -1) - Tf[..., None] * q                # <T'' q_j>
    out['Dth'] = -div_(Tq, Mt) / CV
    out['chi'] = -(m('q.gradT') - np.einsum('...j,...j', q, gT)) / CV
    # on block faces the solver's q is averaged across the interface (or zero at an adiabatic
    # wall) while grad T is not: <q.gradT> there is not consistent; take the first interior value
    for ax in range(3):
        c = np.moveaxis(out['chi'], ax, 0)
        c[0], c[-1] = c[1], c[-2]
    out['PWth'] = -(m('Tpdiv') - Tf * m('pdiv')) / CV
    out['VHth'] = (m('Tphi') - Tf * m('phi')) / CV
    out['Resth'] = (-out['Cth'] + out['Pth'] + out['Tth'] + out['Dth'] - out['chi'] + out['PWth']
                    + out['VHth'])
    for n in TKE + TH:
        out[n][buf] = np.nan
    out.update({'rho': r, 'k': k, 'theta': th, 'T': Tf, 'U': U, 'dV': volume(Mt), 'buf': buf})
    T_ = m('T')
    out['mu'] = 0.00025 * (296.296296 + 110.4) / 296.296296 ** 1.5 * T_ ** 1.5 / (T_ + 110.4)
    return out


def read_region_boxes(path):
    toks = open(path).read().split()
    nreg, p, out = int(toks[0]), 2, []
    for _ in range(nreg):
        name, nbox = toks[p], int(toks[p + 1]); p += 2
        out.append((name, [tuple(int(t) for t in toks[p + 7 * q:p + 7 * q + 7]) for q in range(nbox)]))
        p += 7 * nbox
    return out


def sums_for(run, b, a):
    if a.set:
        return read_stat3(run, b, f'.{a.set}')
    if a.batch is not None:
        return read_stat3(run, b, f'_b{a.batch:03d}')
    n0, n1 = a.batches
    S1, m1 = read_stat3(run, b, f'_b{n1:03d}')
    if n0 == 0:
        return S1, m1
    S0, m0 = read_stat3(run, b, f'_b{n0:03d}')
    return S1 - S0, {'mean_time': m1['mean_time'] - m0['mean_time']}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run')
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--set', choices=['A', 'B'])
    g.add_argument('--batch', type=int)
    g.add_argument('--batches', type=int, nargs=2)
    ap.add_argument('--case')
    ap.add_argument('--out')
    ap.add_argument('--fields', action='store_true')
    ap.add_argument('--no-planes', action='store_true')
    a = ap.parse_args()
    case = a.case or a.run
    label = f'set{a.set}' if a.set else (f'b{a.batch:03d}' if a.batch is not None else f'b{a.batches[0]:03d}-{a.batches[1]:03d}')
    out = a.out or os.path.join(a.run, f'budget_{label}')
    os.makedirs(out, exist_ok=True)
    _, blocks = load_case(case)
    regions = read_region_boxes(os.path.join(case, 'regions.txt')) if os.path.exists(os.path.join(case, 'regions.txt')) else []
    names = TKE + TH
    reg = {n: dict.fromkeys(['V', 'K', 'TH'] + names, 0.0) for n, _ in regions}
    keep = ['k', 'theta', 'rho', 'mu'] + names
    pl_blocks = []
    mt = None
    for nb, b in blocks.items():
        S, meta = sums_for(a.run, b, a)
        mt = meta['mean_time']
        X = grid(case, b)
        f = budget_block(S, mt, X)
        del S
        for rn, boxes in regions:
            for bx in boxes:
                if bx[0] != nb:
                    continue
                sl = np.s_[bx[5] - 1:bx[6], bx[3] - 1:bx[4], bx[1] - 1:bx[2]]
                dV = np.where(f['buf'][sl], 0.0, f['dV'][sl])
                reg[rn]['V'] += dV.sum()
                reg[rn]['K'] += np.nansum((f['rho'] * f['k'])[sl] * dV)
                reg[rn]['TH'] += np.nansum((f['rho'] * f['theta'])[sl] * dV)
                for n in names:
                    reg[rn][n] += np.nansum(f[n][sl] * dV)
        if a.fields:
            np.savez(os.path.join(out, f'budget_{nb}.npz'), **{n: f[n].astype(np.float32) for n in keep},
                     U=f['U'].astype(np.float32))
        if not a.no_planes:
            pl_blocks.append({'g': X, 'b': b, 'f': {n: f[n] for n in keep}})
        print(f"  block {nb:2d} {b['zone']:12s} k max {np.nanmax(f['k']):.3g} m2/s2, "
              f"P max {np.nanmax(f['P']):.3g}, eps max {np.nanmax(f['eps']):.3g} W/m3", flush=True)
        del f
    with open(os.path.join(out, 'budget_regions.txt'), 'w') as fh:
        fh.write(f'# tke_budget.py {a.run} {label}: sampled time {mt:.6e} s; volume integrals\n'
                 f'# TKE terms (W): {" ".join(TKE)}; T2 terms (K^2 kg/s): {" ".join(TH)}\n')
        fh.write(f'{"region":14s} {"V(m3)":>10s} {"rho k V(J)":>11s} ' + ' '.join(f'{n:>10s}' for n in TKE)
                 + f' {"Res/eps":>8s} {"rhoth V":>10s} ' + ' '.join(f'{n:>10s}' for n in TH) + f' {"Res/chi":>8s}\n')
        for rn, v in reg.items():
            fh.write(f'{rn:14s} {v["V"]:10.3e} {v["K"]:11.3e} ' + ' '.join(f'{v[n]:10.3e}' for n in TKE)
                     + f' {v["Res"] / (abs(v["eps"]) or 1):8.2f} {v["TH"]:10.3e} '
                     + ' '.join(f'{v[n]:10.3e}' for n in TH) + f' {v["Resth"] / (abs(v["chi"]) or 1):8.2f}\n')
    print(open(os.path.join(out, 'budget_regions.txt')).read())
    if not a.no_planes:
        planes(pl_blocks, out, label, mt)
    print(f'output in {out}')


def planes(pl_blocks, out, label, mt):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from plot_field import Sampler, plane_y0, plane_x
    keep = list(pl_blocks[0]['f'])
    sm = Sampler(pl_blocks, keep)
    res = {}
    X, Z, r = plane_y0(sm, keep, -3 * D, 12 * D, -2.5 * D, 3 * D, n=900)
    res['cl'] = (X, Z, r)
    for xd in (1, 4, 10):
        Y, Z2, r2 = plane_x(sm, keep, xd * D, z1=2.5 * D, n=400)
        res[f'x{xd}'] = (Y, Z2, r2)
    np.savez_compressed(os.path.join(out, 'budget_planes.npz'),
                        **{f'{pn}_{n}': v[2][n].astype(np.float32) for pn, v in res.items() for n in keep},
                        **{f'{pn}_X': v[0] for pn, v in res.items()}, **{f'{pn}_Z': v[1] for pn, v in res.items()})
    X, Z, r = res['cl']
    for title, terms, fn in (('TKE budget (W/m$^3$)', ['P', 'eps', 'C', 'Tt', 'Tp', 'Tv', 'PD', 'M', 'Res'], 'B01_tke_centreplane'),
                             ("T''$^2$ budget (K$^2$ kg/m$^3$/s)", ['Pth', 'chi', 'Cth', 'Tth', 'Dth', 'PWth', 'VHth', 'Resth'], 'B02_theta_centreplane')):
        fig, axs = plt.subplots(5, 2, figsize=(13, 13))
        lim = np.nanpercentile(np.abs(np.concatenate([r[t].ravel() for t in terms[:2]])), 99.5) or 1.0
        for ax, t in zip(axs.ravel(), ['k' if fn.startswith('B01') else 'theta'] + terms):
            C = r[t]
            if t in ('k', 'theta'):
                mm = ax.pcolormesh(X / D, Z / D, C, shading='auto', cmap='viridis')
            else:
                mm = ax.pcolormesh(X / D, Z / D, C, shading='auto', cmap='RdBu_r', vmin=-lim, vmax=lim)
            ax.set_aspect('equal'); ax.set_title(t, fontsize=9)
            fig.colorbar(mm, ax=ax, shrink=0.8)
        fig.suptitle(f'{title}, centre plane y = 0, {label} (sampled {mt:.3e} s)')
        fig.tight_layout(); fig.savefig(os.path.join(out, fn + '.png'), dpi=110); plt.close(fig)


if __name__ == '__main__':
    main()
