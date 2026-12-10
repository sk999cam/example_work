"""Analyse the MN5 4DNS scaling results the same way as the 3DNS sheets.

Inputs
  ../results/scaling_results.csv           collect_times.py output from MN5
  ../Scaling and Mesh Refinemet.xlsx        3DNS ARCHER2 / Isambard sheets (read only)

Outputs (all in ../results)
  scaling_MN5_4dns.xlsx   'MN5 4DNS' sheet in the layout of the ARCHER2/Isambard
                          sheets, with live formulas: top table, per-ntasks
                          blocks, strong scaling from SLOPE/INTERCEPT fits at an
                          editable target nijk; 'runs' sheet with every repeat;
                          'comparison' sheet with the refitted 3DNS numbers
  figs/weak_efficiency.png, figs/cost_per_cell.png, figs/strong_scaling.png

Method (as in the 3DNS sheets)
  weak scaling      E_weak(n, k) = t(216, k) / t(n, k), fixed load k^3 per rank
  cost per cell     sec * ntasks / (iter * nijk)
  strong scaling    for each ntasks, a straight-line fit t = a * nijk + b through
                    the kernels, evaluated at the target nijk; speedup and
                    E_strong relative to 216 ranks. The 3DNS sheets used fit
                    coefficients rounded to one significant figure; here all
                    three machines are refitted at full precision on the same
                    target so the curves compare like for like.
"""
import csv
import os

import numpy as np
import openpyxl
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
XLSX_3DNS = os.path.join(HERE, '..', 'Scaling and Mesh Refinemet.xlsx')

NT = [216, 1728, 4096, 8000, 13824, 17576]
K = [32, 48, 64, 80, 96]
TARGET = 11400 * 343 * 684          # ARCHER2 strong-scaling target (2.67e9 cells)

# reference categorical palette, fixed order (slots 1-5), plus ink tokens
SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4']
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
MARKERS = ['o', 's', '^', 'D', 'v']


def load_mn5():
    t, runs = {}, {}
    with open(os.path.join(RES, 'scaling_results.csv')) as f:
        for r in csv.DictReader(f):
            key = (int(r['ntasks']), int(r['k']))
            t[key] = float(r['sec_iter'])
            runs[key] = [float(x) for x in r['runs'].split()]
    return t, runs


def load_3dns(sheet):
    """sec/iter from the top table of a 3DNS sheet: rows 18-29, kernel columns."""
    wb = openpyxl.load_workbook(XLSX_3DNS, data_only=True, read_only=True)
    ws = wb[sheet]
    ntasks = [ws.cell(r, 4).value for r in range(2, 14)]
    cols = {32: 5, 48: 11, 64: 17, 80: 23, 96: 29}
    t = {}
    for i, r in enumerate(range(18, 30)):
        for k, c in cols.items():
            v = ws.cell(r, c).value
            if isinstance(v, (int, float)):
                t[(int(ntasks[i]), k)] = float(v)
    wb.close()
    return t


def strong(t, target=TARGET):
    """Per-ntasks linear fit through the kernels; returns {ntasks: (a, b, n_pts, t_target)}."""
    out = {}
    for n in sorted({n for n, _ in t}):
        ks = sorted(k for m, k in t if m == n)
        if len(ks) < 2:
            continue
        x = np.array([n * k ** 3 for k in ks], float)
        y = np.array([t[(n, k)] for k in ks])
        a, b = np.polyfit(x, y, 1)
        out[n] = (a, b, len(ks), a * target + b)
    return out


def style(ax):
    ax.set_facecolor(SURF)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def rank_axis(ax):
    ax.set_xscale('log')
    ax.set_xticks(NT)
    ax.set_xticklabels([str(n) for n in NT], rotation=45, ha='right')
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel('MPI ranks')


def figures(t, refs):
    os.makedirs(os.path.join(RES, 'figs'), exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.labelcolor': INK, 'text.color': INK})

    # weak-scaling efficiency
    fig, ax = plt.subplots(figsize=(6.4, 4.2), facecolor=SURF)
    style(ax)
    for i, k in enumerate(K):
        e = [t[(216, k)] / t[(n, k)] for n in NT]
        ax.plot(NT, e, color=SERIES[i], lw=2, marker=MARKERS[i], ms=6,
                mec=SURF, mew=1.2, label=f'{k}³ per rank')
    rank_axis(ax)
    ax.set_ylim(0.8, 1.01)
    ax.set_ylabel('weak-scaling efficiency  t(216) / t(n)')
    ax.set_title('4DNS weak scaling on MN5 GPP (fixed load per rank)', fontsize=11, loc='left')
    ax.legend(frameon=False, fontsize=9, loc='lower left')
    fig.tight_layout()
    fig.savefig(os.path.join(RES, 'figs', 'weak_efficiency.png'), dpi=200)
    plt.close(fig)

    # cost per cell-step
    fig, ax = plt.subplots(figsize=(6.4, 4.2), facecolor=SURF)
    style(ax)
    for i, k in enumerate(K):
        c = [t[(n, k)] * 1e6 / k ** 3 for n in NT]
        ax.plot(NT, c, color=SERIES[i], lw=2, marker=MARKERS[i], ms=6,
                mec=SURF, mew=1.2, label=f'{k}³ per rank')
    rank_axis(ax)
    ax.set_ylabel('core-µs per cell per step')
    ax.set_title('4DNS cost per cell-step on MN5 GPP', fontsize=11, loc='left')
    ax.legend(frameon=False, fontsize=9, loc='upper left')
    fig.tight_layout()
    fig.savefig(os.path.join(RES, 'figs', 'cost_per_cell.png'), dpi=200)
    plt.close(fig)

    # strong-scaling efficiency, MN5 4DNS vs refitted 3DNS, two baselines
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.2), facecolor=SURF, sharey=True)
    sets = [('MN5 4DNS', strong(t))] + [(name, strong(r)) for name, r in refs]
    for ax, ref, title in [(axs[0], 216, 'relative to 216 ranks (extrapolated baseline)'),
                           (axs[1], 4096, 'relative to 4096 ranks (no extrapolation)')]:
        style(ax)
        for i, (name, s_) in enumerate(sets):
            ns = [n for n in NT if n in s_ and n >= ref]
            e = [s_[ref][3] * ref / (s_[n][3] * n) for n in ns]
            ax.plot(ns, e, color=SERIES[i], lw=2, marker=MARKERS[i], ms=6,
                    mec=SURF, mew=1.2, label=name)
        ax.axhline(1.0, color=INK2, lw=1, ls='--')
        rank_axis(ax)
        ax.set_title(title, fontsize=10, loc='left')
    axs[0].set_ylim(0.5, 1.05)
    axs[0].set_ylabel('strong-scaling efficiency')
    axs[0].legend(frameon=False, fontsize=9, loc='lower left')
    fig.suptitle(f'Strong scaling at {TARGET / 1e9:.2f}e9 cells, from per-ntasks fits '
                 '(3DNS sheets refitted at full precision)', fontsize=11, x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(os.path.join(RES, 'figs', 'strong_scaling.png'), dpi=200)
    plt.close(fig)


def workbook(t, runs, refs):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = 'MN5 4DNS'
    bold = Font(bold=True)

    # niproc table (rows 1-7), as in the 3DNS sheets
    for c, h in enumerate(['niproc', 'njproc', 'nkproc', 'ntasks', 'nnodes'], 1):
        ws.cell(1, c, h).font = bold
    for i, n in enumerate(NT):
        r = 2 + i
        nip = round((n * 64) ** (1 / 3))
        ws.cell(r, 1, nip)
        ws.cell(r, 2, f'=A{r}/8')
        ws.cell(r, 3, f'=B{r}')
        ws.cell(r, 4, f'=A{r}*B{r}*C{r}')
        ws.cell(r, 5, f'=D{r}/112')

    # top table (rows 10-17): one block of 6 columns per kernel
    r0 = 10
    for j, k in enumerate(K):
        c = 1 + 6 * j
        ws.cell(r0, c, 'Kernel size').font = bold
        ws.cell(r0, c + 1, k)
        for m, h in enumerate(['ni', 'nj', 'nk', 'nijk', 'sec/iter']):
            ws.cell(r0 + 1, c + m, h).font = bold
        kc = f'${get_column_letter(c + 1)}${r0}'
        for i, n in enumerate(NT):
            r = r0 + 2 + i
            ws.cell(r, c, f'=$A{2 + i}*{kc}')
            ws.cell(r, c + 1, f'=$B{2 + i}*{kc}')
            ws.cell(r, c + 2, f'=$C{2 + i}*{kc}')
            ws.cell(r, c + 3, f'={get_column_letter(c)}{r}*{get_column_letter(c + 1)}{r}'
                              f'*{get_column_letter(c + 2)}{r}')
            ws.cell(r, c + 4, t[(n, k)])

    # per-ntasks blocks (rows 20-27): nijk, sec/iter, sec/(iter*nijk),
    # sec*ntasks/(iter*nijk), E vs 32^3 kernel
    r1 = 20
    for i, n in enumerate(NT):
        c = 1 + 6 * i
        ws.cell(r1, c, 'ntasks:').font = bold
        ws.cell(r1, c + 1, f'=D{2 + i}')
        for m, h in enumerate(['nijk', 'sec/iter', 'sec/(iter*nijk)',
                               'sec*ntasks/(iter*nijk)', 'E_k (vs 32^3)']):
            ws.cell(r1 + 1, c + m, h).font = bold
        nt = f'${get_column_letter(c + 1)}${r1}'
        for j, k in enumerate(K):
            r = r1 + 2 + j
            src_c = 1 + 6 * j
            src_r = r0 + 2 + i
            L = get_column_letter
            ws.cell(r, c, f'={L(src_c + 3)}{src_r}')
            ws.cell(r, c + 1, f'={L(src_c + 4)}{src_r}')
            ws.cell(r, c + 2, f'={L(c + 1)}{r}/{L(c)}{r}')
            ws.cell(r, c + 3, f'={L(c + 2)}{r}*{nt}')
            ws.cell(r, c + 4, f'=${L(c + 3)}${r1 + 2}/{L(c + 3)}{r}')

    # weak-scaling efficiency (rows 30-37): t(216,k)/t(n,k)
    r2 = 30
    ws.cell(r2, 1, 'Weak-scaling efficiency t(216,k)/t(n,k)').font = bold
    ws.cell(r2 + 1, 1, 'ntasks').font = bold
    for j, k in enumerate(K):
        ws.cell(r2 + 1, 2 + j, k).font = bold
    for i, n in enumerate(NT):
        r = r2 + 2 + i
        ws.cell(r, 1, f'=D{2 + i}')
        for j, k in enumerate(K):
            col = get_column_letter(1 + 6 * j + 4)
            ws.cell(r, 2 + j, f'={col}${r0 + 2}/{col}{r0 + 2 + i}')

    # strong scaling (rows 40-48): fits through the kernels at the target nijk
    r3 = 40
    ws.cell(r3, 1, 'nijk (target)').font = bold
    ws.cell(r3, 2, TARGET)
    ws.cell(r3, 3, '<- edit; 11400*343*684 is the ARCHER2 target')
    for m, h in enumerate(['ntasks', 'slope a', 'intercept b', 'sec/iter', 'sec/(iter*nijk)',
                           'sec*ntasks/(iter*nijk)', 'E_strong', 'scaleup', 'speedup', 'ideal']):
        ws.cell(r3 + 2, 1 + m, h).font = bold
    for i, n in enumerate(NT):
        r = r3 + 3 + i
        blk = 1 + 6 * i
        L = get_column_letter
        xs = f'{L(blk)}{r1 + 2}:{L(blk)}{r1 + 6}'
        ys = f'{L(blk + 1)}{r1 + 2}:{L(blk + 1)}{r1 + 6}'
        ws.cell(r, 1, f'=D{2 + i}')
        ws.cell(r, 2, f'=SLOPE({ys},{xs})')
        ws.cell(r, 3, f'=INTERCEPT({ys},{xs})')
        ws.cell(r, 4, f'=B{r}*$B${r3}+C{r}')
        ws.cell(r, 5, f'=D{r}/$B${r3}')
        ws.cell(r, 6, f'=E{r}*A{r}')
        ws.cell(r, 7, f'=$F${r3 + 3}/F{r}')
        ws.cell(r, 8, f'=A{r}/$A${r3 + 3}')
        ws.cell(r, 9, f'=$D${r3 + 3}/D{r}')
        ws.cell(r, 10, f'=H{r}')
    ws.cell(r3 + 10, 1, 'Note: at 216 and 1728 ranks the target load per rank (12.4M and '
                        '1.5M cells) is beyond the tested kernels (up to 0.88M), so those '
                        'two points are extrapolated, as in the 3DNS sheets.')

    # repeats
    wr = wb.create_sheet('runs')
    for c, h in enumerate(['ntasks', 'k', 'nodes', 'run1', 'run2', 'run3', 'mean',
                           'spread %'], 1):
        wr.cell(1, c, h).font = bold
    r = 2
    for n in NT:
        for k in K:
            v = runs[(n, k)]
            wr.cell(r, 1, n)
            wr.cell(r, 2, k)
            wr.cell(r, 3, -(-n // 112))
            for m, x in enumerate(v):
                wr.cell(r, 4 + m, x)
            wr.cell(r, 7, f'=AVERAGE(D{r}:F{r})')
            wr.cell(r, 8, f'=(MAX(D{r}:F{r})-MIN(D{r}:F{r}))/G{r}*100')
            r += 1

    # comparison (values)
    wc = wb.create_sheet('comparison')
    wc.cell(1, 1, f'Strong scaling at nijk = {TARGET} (full-precision per-ntasks fits)').font = bold
    for m, h in enumerate(['machine / code', 'ntasks', 'fit points', 'sec/iter', 'speedup',
                           'ideal', 'E_strong (vs 216)', 'E_strong (vs 4096)',
                           'target cells per rank'], 1):
        wc.cell(2, m, h).font = bold
    r = 3
    for name, s in [('MN5 GPP 4DNS', strong(t))] + [(nm, strong(rr)) for nm, rr in refs]:
        base = s[216][3]
        for n in NT:
            if n not in s:
                continue
            a, b, npts, tt = s[n]
            e4096 = s[4096][3] * 4096 / (tt * n) if n >= 4096 else None
            for m, v in enumerate([name, n, npts, tt, base / tt, n / 216,
                                   base / tt / (n / 216), e4096, TARGET / n], 1):
                wc.cell(r, m, v)
            r += 1
    wc.cell(r + 1, 1, 'E_strong (vs 216) extrapolates the fit to 12.4M cells per rank at 216 '
                      'and 1.5M at 1728, beyond the tested kernels (max 0.88M). From 4096 '
                      'ranks up the target load per rank is inside the tested range, so '
                      'E_strong (vs 4096) needs no extrapolation.')
    out = os.path.join(RES, 'scaling_MN5_4dns.xlsx')
    wb.save(out)
    return out


def main():
    t, runs = load_mn5()
    refs = [('ARCHER2 3DNS', load_3dns('scaling Archer2')),
            ('Isambard 3DNS', load_3dns('scaling Isambard'))]
    figures(t, refs)
    out = workbook(t, runs, refs)

    print('weak-scaling efficiency t(216,k)/t(n,k)')
    print('ntasks ' + ' '.join(f'{k:>7}' for k in K))
    for n in NT:
        print(f'{n:6d} ' + ' '.join(f'{t[(216, k)] / t[(n, k)]:7.3f}' for k in K))
    print(f'\nstrong scaling at {TARGET:.4g} cells')
    for name, s in [('MN5 4DNS', strong(t))] + [(nm, strong(rr)) for nm, rr in refs]:
        base = s[216][3]
        print(name + ': ' + ', '.join(f'{n}: E={base / s[n][3] / (n / 216):.3f}'
                                      for n in NT if n in s))
        print('    vs 4096: ' + ', '.join(f'{n}: {s[4096][3] * 4096 / (s[n][3] * n):.3f}'
                                         for n in NT if n in s and n >= 4096))
    print('wrote', os.path.normpath(out), 'and figs/')


if __name__ == '__main__':
    main()
