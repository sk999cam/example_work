#!/usr/bin/env python3
"""Probe spectra against the local grid cut-off: is the filter (sf) over- or under-damping?

usage: python3 probe_spectra.py RUN [--data DIR] [--t0 TUD] [--t1 TUD] [--out DIR] [--nseg TUD]

RUN holds the deck (case_info.json, grid_<n>, samplers.txt, samp_points_probes.bin,
tke_inputs.json); --data the folder with samp_probes.bin/.time if not RUN (e.g. RUN/flush_samplers).
Over t U/D [t0, t1] (one job: uniform sampling every 10 steps) per probe:
  - Welch PSD (Hann, segments of --nseg D/U, 50 % overlap, linear detrend) of u', v', w', T';
  - Taylor's hypothesis along the local mean velocity: k = 2 pi f / |U|, E(k) = PSD(f) |U| / (2 pi);
  - Delta: the grid spacing along the mean-flow direction s at the probe's cell,
    Delta = 1 / |J^-1 s| (J = the cell's three edge vectors), so the cut-offs are the same kDelta
    for every probe: 2 Delta -> kDelta = pi, 4 Delta -> pi/2, 6 Delta -> pi/3;
  - sampling Nyquist kN Delta = pi Delta / (|U| dt_s).
Groups (probe labels in tke_inputs.json):
  hole        in-hole probes (s = -5 .. -1.25 D)
  near        hole exit, jet shear layer, near wake: jet x/D 0, 1, 2 (z/D 0.25-1.5), wake x/D 3 (y/D 0, 1;
              z/D 0.25-1)
  downstream  wake x/D 5, 7.5, 10, y/D 0 and 1, z/D 0.25-1
  far         wake x/D 15, 20 (same y, z): the streamwise Delta there is ~1.2 mm (0.15 D), 5x the x/D 5-10 one
The coolant-turbulence refresh (every --nturb-cool steps) puts a tone at f0 = 1/(nturb_cool dt) (82.9 kHz on
C50b) and its harmonics into the hole and, as sound, downstream: those bins are replaced by a log-interpolation
of their neighbours before the spectra are converted, so the tone is not read as a pile-up.
The group spectrum is the mean of the probes' E(k)/(var Delta) (unit area over kDelta), on a
common kDelta axis. Writes S01_spectra_<group>.png (u, v, w, T panels, probes thin, mean thick,
-5/3 line, cut-offs, the group's lowest Nyquist), S02_coolant_tone.png (raw frequency PSD of u' and p' at
hole, jet, wake and freestream probes, the tone and harmonics marked), spectra_summary.txt (per probe: U, Delta, kN Delta,
the log slope of E over 12..6, 6..4 and 4..2 Delta) and spectra.npz.
Verdict by the shape near the cut-off: an early drop ahead of 6 Delta = over-damped; a flattening or
pile-up at 2-4 Delta = under-damped; a clean roll-off inside 2-6 Delta = the filter is about right.
"""
import argparse, json, os, sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tke_io import load_case, grid, read_points, read_sampler  # noqa: E402

D = 0.00775
U_INF = 86.2812


def groups(lab):
    def zf(l):
        return float(l.split('z')[-1])
    g = {'hole': [l for l in lab if l.startswith('hole')],
         'near': [l for l in lab if (l.startswith('jet x') and 0.25 <= zf(l) <= 1.5)
                  or (l.startswith('wake x3 ') and (' y0 ' in l or ' y1 ' in l) and 0.25 <= zf(l) <= 1.0)],
         'downstream': [l for l in lab if l.split()[1] in ('x5', 'x7.5', 'x10') and l.startswith('wake')
                        and (' y0 ' in l or ' y1 ' in l) and 0.25 <= zf(l) <= 1.0],
         'far': [l for l in lab if l.split()[1] in ('x15', 'x20') and l.startswith('wake')
                 and (' y0 ' in l or ' y1 ' in l) and 0.25 <= zf(l) <= 1.0]}
    return g


def cell_delta(case, blocks, ib, s):
    """Grid spacing along unit vector s at each probe's cell (block, i, j, k 1-based lower corner)."""
    out = np.zeros(len(ib))
    for bn in np.unique(ib[:, 0]):
        G = grid(case, blocks[bn])
        for p in np.nonzero(ib[:, 0] == bn)[0]:
            i, j, k = ib[p, 1] - 1, ib[p, 2] - 1, ib[p, 3] - 1
            c = G[k:k + 2, j:j + 2, i:i + 2]                       # (2, 2, 2, 3) as (k, j, i)
            ei = (c[:, :, 1] - c[:, :, 0]).reshape(-1, 3).mean(0)
            ej = (c[:, 1, :] - c[:, 0, :]).reshape(-1, 3).mean(0)
            ek = (c[1] - c[0]).reshape(-1, 3).mean(0)
            J = np.column_stack([ei, ej, ek])
            out[p] = 1.0 / np.linalg.norm(np.linalg.solve(J, s[p]))
        del G
    return out


TONE_PROBES = [('hole s-3.75 c', 'hole s = -3.75 D, centre'), ('hole s-2.5 c', 'hole s = -2.5 D, centre'),
               ('hole s-1.25 c', 'hole s = -1.25 D, centre (near the exit)'), ('jet x1 z0.5', 'jet x/D 1, z/D 0.5'),
               ('wake x10 y0 z0.25', 'wake x/D 10, z/D 0.25'), ('fs x-10', 'freestream x/D -10'),
               ('fs x10', 'freestream x/D 10')]


def tone_figure(Q, L, fs, f0, nper, out, case):
    """S02: raw (un-notched) frequency PSD of u' and p' (p = rho R T) at a few probes, with the coolant-refresh
    tone f0 and its harmonics marked; the tone's strength over the local median level is printed."""
    from scipy.ndimage import median_filter
    fig, ax = plt.subplots(len(TONE_PROBES), 2, figsize=(13, 2.3 * len(TONE_PROBES)), sharex=True)
    print(f'coolant-refresh tone f0 = {f0 / 1e3:.1f} kHz: PSD at f0 / running median (u, p)')
    for r, (l, ttl) in enumerate(TONE_PROBES):
        if l not in L:
            continue
        p = L[l]
        sig = {'u': Q[:, p, 1], 'p': Q[:, p, 0] * 287.0 * Q[:, p, 4]}
        rat = []
        for c, nm in enumerate(('u', 'p')):
            f, P = welch(sig[nm], fs=fs, nperseg=nper, detrend='linear')
            A = ax[r, c]
            A.semilogy(f / 1e3, P, lw=0.5, color='k')
            for h in range(1, int(f[-1] / f0) + 1):
                A.axvline(h * f0 / 1e3, color='r', lw=0.6, alpha=0.6 if h == 1 else 0.3)
            j = np.argmin(abs(f - f0))
            rat.append(P[j - 2:j + 3].max() / median_filter(P, 101)[j])
            A.set_xlim(0, 400)
            A.set_title(f"{ttl}: {nm}'  (f0 peak / local median {rat[-1]:.0f}x)", fontsize=8)
            A.set_ylabel('m2/s2/Hz' if nm == 'u' else 'Pa2/Hz', fontsize=8)
        print(f'  {l:20s} u {rat[0]:7.0f}x   p {rat[1]:7.0f}x')
    for A in ax[-1]:
        A.set_xlabel('f (kHz)')
    fig.suptitle(f'{case}: raw probe PSD (no notch); red: coolant-refresh tone f0 = {f0 / 1e3:.1f} kHz '
                 '= 1/(nturb_cool dt) and harmonics')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'S02_coolant_tone.png'), dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run')
    ap.add_argument('--data')
    ap.add_argument('--t0', type=float, default=70.0)
    ap.add_argument('--t1', type=float, default=1e9)
    ap.add_argument('--nseg', type=float, default=16.0, help='Welch segment length in D/U')
    ap.add_argument('--nturb-cool', type=int, default=700,
                    help='coolant-turbulence refresh interval (steps): its tone f0 and harmonics are notched')
    ap.add_argument('--every', type=int, default=10, help='probe sampling interval (steps)')
    ap.add_argument('--out')
    a = ap.parse_args()
    out = a.out or os.path.join(a.run, 'spectra')
    os.makedirs(out, exist_ok=True)

    t, st, Q = read_sampler(a.run, 'probes', a.data)
    tU = t * U_INF / D
    m = (tU >= a.t0) & (tU <= a.t1)
    t, st, Q = t[m], st[m], Q[m]
    dts = np.diff(t)
    if np.any(np.diff(st) <= 0) or dts.max() > 1.01 * np.median(dts):
        raise SystemExit('the window crosses a job start or a gap: choose t0/t1 inside one job')
    dt_s = np.median(dts)
    fs = 1.0 / dt_s
    f0 = 1.0 / (a.nturb_cool * dt_s / a.every) if a.nturb_cool > 0 else 0.0
    info = json.load(open(os.path.join(a.run, 'tke_inputs.json')))['samplers']['probes']
    lab = info['labels']
    _, blocks = load_case(a.run)
    ib, _ = read_points(os.path.join(a.run, 'samp_points_probes.bin'))

    Um = Q[:, :, 1:4].mean(0)                                      # (npts, 3)
    Umag = np.linalg.norm(Um, axis=1)
    s = Um / Umag[:, None]
    dl = cell_delta(a.run, blocks, ib, s)
    kN = np.pi * dl / (Umag * dt_s)                                # Nyquist in k Delta

    nper = int(round(a.nseg * D / U_INF / dt_s))
    print(f'{len(t)} records, t U/D {tU[m][0]:.2f}-{tU[m][-1]:.2f}, dt_s {dt_s:.4e} s, '
          f'Welch segments {nper} samples ({a.nseg} D/U)')
    kd = np.logspace(-3, np.log10(np.pi * 2.5), 400)               # common k Delta axis
    names = ['u', 'v', 'w', 'T']
    G = groups(lab)
    L = {l: i for i, l in enumerate(lab)}
    spec, rows = {}, []

    def slope(kx, E, a_, b_):
        mm = (kx >= a_) & (kx <= b_) & (E > 0)
        return np.polyfit(np.log(kx[mm]), np.log(E[mm]), 1)[0] if mm.sum() > 3 else np.nan

    for gname, ls in G.items():
        ps = [L[l] for l in ls]
        fig, ax = plt.subplots(2, 2, figsize=(12, 9))
        means = []
        for c, nm in enumerate(names):
            A = ax.flat[c]
            acc = []
            for p in ps:
                x = Q[:, p, 1 + c] if c < 3 else Q[:, p, 4]
                f, P = welch(x, fs=fs, nperseg=nper, detrend='linear')
                f, P = f[1:], P[1:]
                if f0 > 0:                                         # notch the forcing tone + harmonics
                    df = f[1] - f[0]
                    bad = np.zeros(len(f), bool)
                    for h in range(1, int(f[-1] / f0) + 1):
                        bad |= abs(f - h * f0) <= 2.5 * df
                    P = np.where(bad, np.exp(np.interp(f, f[~bad], np.log(P[~bad]))), P)
                k = 2 * np.pi * f / Umag[p]
                E = P * Umag[p] / (2 * np.pi)
                kx = k * dl[p]
                Ei = np.interp(np.log(kd), np.log(kx), E / x.var() / dl[p], left=np.nan, right=np.nan)
                Ei[kd > kN[p]] = np.nan
                acc.append(Ei)
                A.loglog(kx, E / x.var() / dl[p], lw=0.4, alpha=0.35)
                spec[f'{gname}/{lab[p]}/{nm}'] = np.vstack([kx, E])
                if c == 0:
                    rows.append((gname, lab[p], Umag[p], dl[p], kN[p]))
                if c < 4:
                    rows_s = (slope(kx, E, np.pi / 6, np.pi / 3), slope(kx, E, np.pi / 3, np.pi / 2),
                              slope(kx, E, np.pi / 2, np.pi))
                    spec[f'{gname}/{lab[p]}/{nm}/slopes'] = np.array(rows_s)
            Em = np.nanmean(np.array(acc), 0)
            means.append(Em)
            A.loglog(kd, Em, 'k', lw=2, label="group mean")
            # -5/3 through the mean at kDelta = 0.1
            j = np.argmin(abs(kd - 0.1))
            if np.isfinite(Em[j]):
                A.loglog(kd, Em[j] * (kd / 0.1) ** (-5 / 3), 'r--', lw=1, label='-5/3')
            for lam, cl in ((6, 'g'), (4, 'orange'), (2, 'm')):
                A.axvline(2 * np.pi / lam, color=cl, ls=':', lw=1.2, label=f'{lam} Delta')
            A.axvline(kN[ps].min(), color='k', ls='-.', lw=0.8, label='Nyquist (lowest in group)')
            A.set_title(f"{nm}'", fontsize=10)
            A.set_xlabel('k Delta  (Taylor, k = 2 pi f / |U|)')
            A.set_ylabel('E(k) / (var Delta)')
            A.set_xlim(1e-3, np.pi * 2.5)
            A.grid(True, which='both', alpha=0.2)
        ax.flat[0].legend(fontsize=7)
        fig.suptitle(f'{os.path.basename(os.path.abspath(a.run))}: probe spectra, group "{gname}" '
                     f'({len(ps)} probes), t U/D {a.t0:.0f}-{tU[m][-1]:.0f}; '
                     f'Delta {dl[ps].min() * 1e6:.0f}-{dl[ps].max() * 1e6:.0f} um')
        fig.tight_layout()
        fig.savefig(os.path.join(out, f'S01_spectra_{gname}.png'), dpi=120)
        plt.close(fig)
        spec[f'{gname}/mean'] = np.vstack([kd] + means)

    with open(os.path.join(out, 'spectra_summary.txt'), 'w') as fh:
        fh.write(f'# probe_spectra.py {a.run}: t U/D {a.t0}-{tU[m][-1]:.1f}, dt_s {dt_s:.4e} s\n')
        fh.write('# slopes: d ln E / d ln k over 12D..6D (kDelta pi/6..pi/3), 6D..4D (pi/3..pi/2), 4D..2D (pi/2..pi);'
                 ' -5/3 = -1.67\n')
        if f0 > 0:
            fh.write(f'# coolant forcing tone f0 = {f0 / 1e3:.1f} kHz and harmonics notched (+-2.5 bins)\n')
        fh.write(f'{"group":11s} {"probe":20s} {"|U|":>6s} {"Delta_um":>8s} {"kN_Delta":>8s} '
                 + ' '.join(f'{n}:12-6D {n}:6-4D {n}:4-2D' for n in names) + '\n')
        for g, l, U, d_, kn in rows:
            sl = ' '.join(' '.join(f'{v:6.2f}' for v in spec[f'{g}/{l}/{n}/slopes']) for n in names)
            fh.write(f'{g:11s} {l:20s} {U:6.1f} {d_ * 1e6:8.1f} {kn:8.2f} {sl}\n')
        for g, ls in G.items():
            ps = [L[l] for l in ls]
            Mn = spec[f'{g}/mean']
            fh.write(f'# group {g}: Nyquist kN Delta min {kN[ps].min():.2f} (2 Delta = 3.14); '
                     + ' '.join(f'{n} mean slope 12-6D {slope(Mn[0], Mn[1 + c], np.pi / 6, np.pi / 3):.2f} '
                                f'6-4D {slope(Mn[0], Mn[1 + c], np.pi / 3, np.pi / 2):.2f} '
                                f'4-2D {slope(Mn[0], Mn[1 + c], np.pi / 2, np.pi):.2f};'
                                for c, n in enumerate(names)) + '\n')
    if f0 > 0:
        tone_figure(Q, L, fs, f0, nper, out, os.path.basename(os.path.abspath(a.run)))
    np.savez_compressed(os.path.join(out, 'spectra.npz'), **{k.replace('/', '|'): v for k, v in spec.items()})
    print(open(os.path.join(out, 'spectra_summary.txt')).read())


if __name__ == '__main__':
    main()
