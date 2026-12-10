"""Collect sec/iter from the MN5 scaling runs and average the repeats.

For every scaling_<niproc>_<k>/run*/ below the given directory (default
../cases), the newest 4dns_*.out is read for:
  - 'Total time per step (s) =' : mean over all timed steps (the 3DNS metric)
  - 'Set-up time (s) ='         : MPI_INIT to the start of the timed loop
  - 'step_time n t' lines       : elapsed time after every 10 steps (recorded
                                  in memory, printed after the loop), used for
                                  the time per step after --skip warm-up steps

Writes <dir>/scaling_results.csv, one row per case:
  case niproc k ntasks nijk nruns sec_iter sec_iter_min sec_iter_max
  spread_pct sec_iter_steady setup_s runs

sec_iter is the average of the repeats' 'Total time per step'.
spread_pct = (max - min) / mean * 100; a large spread points to node or
network noise, so rerun that case.

Usage:
    python3 collect_times.py [dir] [--skip 20]
"""
import argparse
import csv
import glob
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
P_TOTAL = re.compile(r'Total time per step \(s\) =\s*([0-9.Ee+-]+)')
P_SETUP = re.compile(r'Set-up time \(s\) =\s*([0-9.Ee+-]+)')
P_STEP = re.compile(r'step_time\s+(\d+)\s+([0-9.Ee+-]+)')


def parse_run(run_dir, skip):
    outs = sorted(glob.glob(os.path.join(run_dir, '4dns_*.out')), key=os.path.getmtime)
    if not outs:
        return None
    total = setup = None
    steps = []
    with open(outs[-1], errors='replace') as f:
        for line in f:
            m = P_TOTAL.search(line)
            if m:
                total = float(m.group(1))
            m = P_SETUP.search(line)
            if m:
                setup = float(m.group(1))
            m = P_STEP.search(line)
            if m:
                steps.append((int(m.group(1)), float(m.group(2))))
    if total is None:
        return None
    steady = None
    after = [s for s in steps if s[0] >= skip]
    if len(after) >= 2:
        (n0, t0), (n1, t1) = after[0], after[-1]
        steady = (t1 - t0) / (n1 - n0)
    return total, steady, setup


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def fmt(x, f='{:.6g}'):
    return '' if x is None else f.format(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir', nargs='?', default=os.path.join(HERE, '..', 'cases'))
    ap.add_argument('--skip', type=int, default=20, help='warm-up steps excluded from sec_iter_steady')
    args = ap.parse_args()
    rows = []
    for case_dir in sorted(glob.glob(os.path.join(args.dir, 'scaling_*_*'))):
        case = os.path.basename(case_dir)
        _, nip, k = case.split('_')
        nip, k = int(nip), int(k)
        ntasks = nip * (nip // 8) ** 2
        res = [parse_run(r, args.skip) for r in sorted(glob.glob(os.path.join(case_dir, 'run*')))]
        res = [r for r in res if r is not None]
        tot = [r[0] for r in res]
        if tot:
            m = mean(tot)
            spread = (max(tot) - min(tot)) / m * 100.0
        else:
            m = spread = None
        rows.append([case, nip, k, ntasks, ntasks * k ** 3, len(tot),
                     fmt(m), fmt(min(tot) if tot else None), fmt(max(tot) if tot else None),
                     fmt(spread, '{:.1f}'), fmt(mean([r[1] for r in res])),
                     fmt(mean([r[2] for r in res]), '{:.3g}'),
                     ' '.join(f'{t:.6g}' for t in tot)])
    out = os.path.join(args.dir, 'scaling_results.csv')
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['case', 'niproc', 'k', 'ntasks', 'nijk', 'nruns', 'sec_iter',
                    'sec_iter_min', 'sec_iter_max', 'spread_pct', 'sec_iter_steady',
                    'setup_s', 'runs'])
        w.writerows(rows)
    for r in rows:
        print(f'{r[0]:<16} runs={r[5]} sec_iter={r[6]:<10} steady={r[10]:<10} '
              f'spread={r[9]}% setup={r[11]}s')
    print('wrote', os.path.normpath(out))


if __name__ == '__main__':
    main()
