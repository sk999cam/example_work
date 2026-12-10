#!/usr/bin/env python3
"""tke_budget.py, parallel and faster (speed_up_postprocessing.md): the same outputs from the same
numbers, bit for bit (check: tke_test/R1, section 7). The budget terms, region boxes and picture
code are tke_budget.py's own functions, called from here, not copies.

usage: python3 tke_budget_pf.py RUN (--set A|B | --batch N | --batches N0 N1) [--case CASE]
           [--out DIR] [--fields] [--no-planes] [--nw N] [--threads T] [--mem-gb G]
Outputs as tke_budget.py (budget_regions.txt, budget_planes.npz, B01/B02 PNGs, --fields npz).

What changed against tke_budget.py, and why:
  - derivatives: fd_ops_f (Numba; grad/div ~70x faster, bit-equal), patched into tke_budget's
    namespace inside each worker process only (budget_block itself unchanged);
  - stat3: only the 51 columns budget_block uses, read in chunks as contiguous arrays
    (tke_io_f.read_stat3_cols): no whole 74/77-column block array, no strided column gathers;
  - blocks in block_pool workers (largest first, fresh process each, memory-gated), --nw default
    by storage;
  - planes: no whole-case Sampler holding 21 float64 fields of every block (~9 GB on C50b,
    ~33 GB on C193b, plus its concatenated copies): cells located once per mesh on the grid and
    cached (plane_locate.py), workers return only the values at the plane corners;
  - region integrals: workers return each box's sums; they are added here in tke_budget.py's
    order (block, region, box), so the floating-point sums are the same.
"""
import argparse, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import block_pool  # noqa: E402
import plane_locate as pl  # noqa: E402
import tke_budget as tb  # noqa: E402
from tke_io_f import load_case, grid, read_stat3_cols, IDX  # noqa: E402

D = tb.D
# the stat3 quantities budget_block reads (m(name) there); one it reads that is not here raises
# KeyError in _Cols, so a change in budget_block cannot silently use a wrong column
COLS = ['rho', 'rhou', 'rhov', 'rhow', 'u', 'v', 'w', 'rhouu', 'rhovv', 'rhoww', 'rhouv', 'rhouw',
        'rhovw', 'p', 'txx', 'tyy', 'tzz', 'txy', 'txz', 'tyz', 'rhoq2u', 'rhoq2v', 'rhoq2w',
        'pu', 'pv', 'pw', 'tau_u_x', 'tau_u_y', 'tau_u_z', 'pdiv', 'phi', 'rhoT', 'rhoTT',
        'rhouT', 'rhovT', 'rhowT', 'qx', 'qy', 'qz', 'rhouTT', 'rhovTT', 'rhowTT', 'qxT', 'qyT',
        'qzT', 'q.gradT', 'Tpdiv', 'Tphi', 'T']
# worker peak RSS: 6.73 GB on C50b block 7 (5.36 M points) = 1256 B/point all in (section 7);
# +15 % margin -> 1450. --batches N0 > 0 holds a second set of the 49 columns (+392 B/point)
# while subtracting: (1256 + 392) x 1.15 -> 1900. BASE on top keeps small blocks covered.
BASE = 1.0 * block_pool.GB
PER_POINT = {'one': 1450, 'two': 1900}


class _Cols:
    """Stands in for the (nk, nj, ni, 74) sums S in budget_block: S[..., IDX[name]] -> column."""

    def __init__(self, C):
        self.C = C
        self.name = {IDX[k]: k for k in C}

    def __getitem__(self, key):
        e, i = key
        assert e is Ellipsis, key
        return self.C[self.name[i]]


def sums(run, b, mode, arg, cols=COLS):
    """Columns cols and sampled time, as tke_budget.sums_for (S1 - S0 per column for --batches)."""
    if mode == 'set':
        C, m = read_stat3_cols(run, b, f'.{arg}', cols)
        return C, m['mean_time']
    if mode == 'batch':
        C, m = read_stat3_cols(run, b, f'_b{arg:03d}', cols)
        return C, m['mean_time']
    n0, n1 = arg
    C1, m1 = read_stat3_cols(run, b, f'_b{n1:03d}', cols)
    if n0 == 0:
        return C1, m1['mean_time']
    C0, m0 = read_stat3_cols(run, b, f'_b{n0:03d}', cols)
    for k in cols:
        C1[k] = C1[k] - C0[k]                      # as S1 - S0 there, element by element
        del C0[k]
    return C1, m1['mean_time'] - m0['mean_time']


def work(run, case, b, mode, arg, boxes, fields_dir, sp, keep):
    """Worker for one block: (block line, mt, [(rn, box sums)] in tke_budget's order, plane parts)."""
    import fd_ops_f
    tb.metrics, tb.grad, tb.div_ = fd_ops_f.metrics, fd_ops_f.grad, fd_ops_f.div   # bit-equal (N1)
    nb = b['n']
    C, mt = sums(run, b, mode, arg)
    X = grid(case, b)
    f = tb.budget_block(_Cols(C), mt, X)
    del C, X
    block_pool.free()
    names = tb.TKE + tb.TH
    reg = []
    for rn, bxs in boxes:                          # as tke_budget.main's loop, one box at a time
        for bx in bxs:
            sl = np.s_[bx[5] - 1:bx[6], bx[3] - 1:bx[4], bx[1] - 1:bx[2]]
            dV = np.where(f['buf'][sl], 0.0, f['dV'][sl])
            s = {'V': dV.sum(), 'K': np.nansum((f['rho'] * f['k'])[sl] * dV),
                 'TH': np.nansum((f['rho'] * f['theta'])[sl] * dV)}
            for n in names:
                s[n] = np.nansum(f[n][sl] * dV)
            reg.append((rn, s))
    if fields_dir:
        np.savez(os.path.join(fields_dir, f'budget_{nb}.npz'), **{n: f[n].astype(np.float32) for n in keep},
                 U=f['U'].astype(np.float32))
    parts = [pl.take(s[nb], {n: f[n] for n in keep}) for s in sp]
    line = (f"  block {nb:2d} {b['zone']:12s} k max {np.nanmax(f['k']):.3g} m2/s2, "
            f"P max {np.nanmax(f['P']):.3g}, eps max {np.nanmax(f['eps']):.3g} W/m3")
    return line, mt, reg, parts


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
    ap.add_argument('--nw', type=int, help='blocks at once (default by storage, block_pool.default_nw)')
    ap.add_argument('--threads', type=int, help='threads per worker (default cores / nw)')
    ap.add_argument('--mem-gb', type=float, help='cap on the summed worker memory estimates')
    a = ap.parse_args()
    case = a.case or a.run
    label = f'set{a.set}' if a.set else (f'b{a.batch:03d}' if a.batch is not None else f'b{a.batches[0]:03d}-{a.batches[1]:03d}')
    mode, arg = ('set', a.set) if a.set else (('batch', a.batch) if a.batch is not None else ('batches', a.batches))
    out = a.out or os.path.join(a.run, f'budget_{label}')
    os.makedirs(out, exist_ok=True)
    _, blocks = load_case(case)
    regions = tb.read_region_boxes(os.path.join(case, 'regions.txt')) if os.path.exists(os.path.join(case, 'regions.txt')) else []
    names = tb.TKE + tb.TH
    keep = ['k', 'theta', 'rho', 'mu'] + names
    bl = [blocks[n] for n in sorted(blocks)]
    planes = []
    if not a.no_planes:                            # tke_budget.planes' planes and resolutions
        planes = [pl.plane('y0', case, bl, -3 * D, 12 * D, -2.5 * D, 3 * D, n=900)]
        planes += [pl.plane('x', case, bl, xd * D, z1=2.5 * D, n=400) for xd in (1, 4, 10)]
        pl.release()
    sp = [pl.split(P) for P in planes]
    jobs = []
    for nb, b in blocks.items():
        boxes = [(rn, [bx for bx in bxs if bx[0] == nb]) for rn, bxs in regions]
        jobs.append((nb, (a.run, case, b, mode, arg, boxes, out if a.fields else None,
                          [{nb: s[nb]} for s in sp], keep)))
    npt = {b['n']: b['nk'] * b['nj'] * b['ni'] for b in bl}
    pp = PER_POINT['two' if mode == 'batches' and arg[0] > 0 else 'one']
    res = {}
    for nb, r in block_pool.run(work, jobs, lambda n: BASE + pp * npt[n],
                                nw=a.nw or block_pool.default_nw(a.run), threads=a.threads, mem_gb=a.mem_gb):
        res[nb] = r
        print(r[0], flush=True)
    reg = {n: dict.fromkeys(['V', 'K', 'TH'] + names, 0.0) for n, _ in regions}
    for nb in blocks:                              # tke_budget.main's order: block, region, box
        for rn, s in res[nb][2]:
            for k, v in s.items():
                reg[rn][k] += v
    mt = res[list(blocks)[-1]][1]
    with open(os.path.join(out, 'budget_regions.txt'), 'w') as fh:
        fh.write(f'# tke_budget.py {a.run} {label}: sampled time {mt:.6e} s; volume integrals\n'
                 f'# TKE terms (W): {" ".join(tb.TKE)}; T2 terms (K^2 kg/s): {" ".join(tb.TH)}\n')
        fh.write(f'{"region":14s} {"V(m3)":>10s} {"rho k V(J)":>11s} ' + ' '.join(f'{n:>10s}' for n in tb.TKE)
                 + f' {"Res/eps":>8s} {"rhoth V":>10s} ' + ' '.join(f'{n:>10s}' for n in tb.TH) + f' {"Res/chi":>8s}\n')
        for rn, v in reg.items():
            fh.write(f'{rn:14s} {v["V"]:10.3e} {v["K"]:11.3e} ' + ' '.join(f'{v[n]:10.3e}' for n in tb.TKE)
                     + f' {v["Res"] / (abs(v["eps"]) or 1):8.2f} {v["TH"]:10.3e} '
                     + ' '.join(f'{v[n]:10.3e}' for n in tb.TH) + f' {v["Resth"] / (abs(v["chi"]) or 1):8.2f}\n')
    print(open(os.path.join(out, 'budget_regions.txt')).read())
    if not a.no_planes:
        parts = [[res[nb][3][q] for nb in blocks] for q in range(len(planes))]
        for nb in res:
            res[nb] = res[nb][:3]
        vals = [pl.assemble(P, parts[q], keep) for q, P in enumerate(planes)]
        del parts
        block_pool.free()
        # tke_budget.planes itself (npz + pictures), its Sampler and plane_* answered by the
        # assembled planes (plane_locate.plot_field_stand_in); it only reads the field names
        with pl.plot_field_stand_in(planes, vals):
            tb.planes([{'f': dict.fromkeys(keep)}], out, label, mt)
        block_pool.free()
    print(f'output in {out}')


if __name__ == '__main__':
    main()
