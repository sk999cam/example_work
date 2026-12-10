#!/usr/bin/env python3
"""Where the probes are: the probe_spectra.py groups on the flow field.

usage: python3 plot_probe_map.py RUN [--set A|B] [--out DIR]

RUN holds the deck, a restart set and tke_inputs.json (probe labels and requested positions).
Writes into DIR (default RUN/spectra):
  S00_probe_map.png   (1) centre plane y = 0, T from the restart set, x/D -6..22, z/D -3.5..3, with the
                          probes on y = 0 (the off-plane ones are in the top view);
                      (2) the same, zoomed on the hole and x/D <= 5, with the probe labels;
                      (3) top view: eta on the plate with every probe at its (x, y).
Colours: the probe_spectra.py groups (hole, near, downstream, far); probes in no group are grey.
"""
import argparse, json, os, sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_field as pf  # noqa: E402
from probe_spectra import groups  # noqa: E402

D = pf.D
COL = {'hole': 'tab:purple', 'near': 'tab:red', 'downstream': 'tab:orange', 'far': 'tab:green'}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run')
    ap.add_argument('--set')
    ap.add_argument('--out')
    a = ap.parse_args()
    rset = a.set or open(os.path.join(a.run, 'restart_latest.txt')).read().strip()
    out = a.out or os.path.join(a.run, 'spectra')
    os.makedirs(out, exist_ok=True)
    info = json.load(open(os.path.join(a.run, 'tke_inputs.json')))['samplers']['probes']
    lab, P = info['labels'], np.array(info['xyz_D_requested'])
    gl = {l: g for g, ls in groups(lab).items() for l in ls}

    gam, cp, *_ = pf.deck_gas(a.run)
    info, blocks = pf.load(a.run, rset)
    for d in blocks:
        d['f'] = pf.derived(d['q'], gam, cp)
    print('building the sampler ...', flush=True)
    sm = pf.Sampler(blocks, ['T'])
    X, Z, F = pf.plane_y0(sm, ['T'], -6 * D, 22 * D, -3.5 * D, 3 * D, n=1400)
    Xz, Zz, Fz = pf.plane_y0(sm, ['T'], -5 * D, 5 * D, -3.2 * D, 2.2 * D, n=900)
    kp = info['ktip'] - 1                       # plate plane (0-based)

    fig = plt.figure(figsize=(16, 15))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.25, 1.0])

    def probes(ax, plane, label=False):
        for p, l in enumerate(lab):
            g = gl.get(l)
            c = COL.get(g, '0.5')
            x, y, z = P[p]
            if plane == 'side':
                if abs(y) > 1e-6:                                  # off-plane: top view only
                    continue
                ax.plot(x, z, 'o', ms=6 if g else 3, mfc=c, mec='k', mew=0.6, zorder=5)
                if label and g and x <= 5:
                    ax.annotate(l.replace('hole ', '').replace('jet ', '').replace('wake ', ''), (x, z),
                                xytext=(4, 2), textcoords='offset points', fontsize=6.5, color='k', zorder=6)
            else:
                ax.plot(x, y, 'o', ms=5 if g else 3, mfc=c, mec='k', mew=0.5, zorder=5)

    ax = fig.add_subplot(gs[0])
    m = ax.pcolormesh(X / D, Z / D, F['T'], shading='auto', cmap='coolwarm', vmin=199, vmax=300)
    probes(ax, 'side')
    ax.set_xlim(-6, 22); ax.set_ylim(-3.5, 3)
    ax.set_aspect('equal'); ax.set_xlabel('x/D'); ax.set_ylabel('z/D')
    ax.set_title(f'centre plane y = 0, T (set {rset}): the probes on y = 0 (the off-plane ones, hole y/D +-0.3 and '
                 'wake y/D 1, are in the top view)', fontsize=10)
    plt.colorbar(m, ax=ax, label='T (K)', shrink=0.8)

    ax = fig.add_subplot(gs[1])
    m = ax.pcolormesh(Xz / D, Zz / D, Fz['T'], shading='auto', cmap='coolwarm', vmin=199, vmax=300)
    probes(ax, 'side', label=True)
    ax.set_xlim(-5, 5); ax.set_ylim(-3.2, 2.2)
    ax.set_aspect('equal'); ax.set_xlabel('x/D'); ax.set_ylabel('z/D')
    ax.set_title('zoom: hole and x/D <= 5, labels of the probes in the spectra groups', fontsize=10)
    plt.colorbar(m, ax=ax, label='T (K)', shrink=0.8)

    ax = fig.add_subplot(gs[2])
    for d in blocks:
        g = d['g'][kp]
        m = ax.pcolormesh(g[..., 0] / D, g[..., 1] / D, d['f']['eta'][kp], shading='gouraud', cmap='jet',
                          vmin=0, vmax=1)
    probes(ax, 'top')
    ax.set_xlim(-12, 22); ax.set_ylim(-3, 3)
    ax.set_aspect('equal'); ax.set_xlabel('x/D'); ax.set_ylabel('y/D')
    ax.set_title('top view: eta on the plate (instantaneous) with every probe at its (x, y); '
                 'probes at the same (x, y) and different z overlap', fontsize=10)
    plt.colorbar(m, ax=ax, label='eta', shrink=0.8)

    hs = [plt.Line2D([], [], marker='o', ls='', mfc=c, mec='k', label=g) for g, c in COL.items()]
    hs.append(plt.Line2D([], [], marker='o', ls='', mfc='0.5', mec='k', ms=4, label='other probes'))
    fig.legend(handles=hs, loc='upper right', ncol=5, fontsize=9, title='probe_spectra.py groups')
    fig.suptitle(f'{os.path.basename(os.path.abspath(a.run))}: probe positions', y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(out, 'S00_probe_map.png'), dpi=130)
    plt.close(fig)
    print('wrote', os.path.join(out, 'S00_probe_map.png'))


if __name__ == '__main__':
    main()
