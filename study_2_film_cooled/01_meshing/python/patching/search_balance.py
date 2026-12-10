#!/usr/bin/env python3
"""Tune the free class counts of a config for the 4DNS load balance at a few node counts.

    python3 search_balance.py CONFIG.yaml --cores-per-node 128 --nodes 26 28 30
        [--classes col-dom-1:j col-dom-13:j col-dom-16:j col-dom-7:j] [--up 0.3] [--workers 16]

As for rans_50M_Lm25 (coarsning/docs/log.md): the counts of a few classes outside the busiest
blocks are raised so they fill ranks the busiest blocks leave idle. Counts only go up, from the
config's value to at most (1 + up) times it, so the mesh never gets coarser than the family.
Objective: the mean over the target node counts of max points per rank (the time per step),
relative to the starting config; ties go to more points. Coordinate search with steps of 16, 8,
4, 2, 1 points, candidates evaluated in parallel. A candidate that the coarsening tool cannot
build (e.g. a `graded` class that can't be filled) is skipped.
Prints every accepted step and the final `--set` arguments; write them into the config as
`N: ..., fixed: [.., N]`.
"""
import argparse, json, os, sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tune_balance as T     # noqa: E402

A = None
TPL = None


def cost(counts):
    """(objective parts per node count, points) for {class: N}, or None."""
    sets = [f'{k}={v}' for k, v in counts.items()]
    try:
        _, _, dims, _, bad = T.evaluate(A.config, sets)
    except Exception:
        return None
    if bad:
        return None
    blocks, cls, ktip, nk_hole = T.blocks_for(dims, TPL)
    total = sum(d['ni'] * d['nj'] * d['nk'] for d in blocks.values())
    loads = []
    for n in A.nodes:
        t = n * A.cores_per_node
        try:
            d = T.fast_decompose(blocks, cls, ktip, nk_hole, int(t * (1 - A.ranks_tol)), t,
                              TPL['min_pts'], TPL['buf_pts'], 1)
        except SystemExit:
            return None
        loads.append((d['max_load'], d['ranks'], d['efficiency']))
    return loads, total


def score(res, base):
    loads, total = res
    return sum(l[0] / b[0] for l, b in zip(loads, base[0])) / len(loads), -total


def main():
    global A, TPL
    ap = argparse.ArgumentParser()
    ap.add_argument('config')
    ap.add_argument('--cores-per-node', type=int, required=True)
    ap.add_argument('--nodes', type=int, nargs='+', required=True)
    ap.add_argument('--classes', nargs='+',
                    default=['col-dom-1:j', 'col-dom-13:j', 'col-dom-16:j', 'col-dom-7:j'])
    ap.add_argument('--up', type=float, default=0.3)
    ap.add_argument('--ranks-tol', type=float, default=0.1)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--out')
    A = ap.parse_args()
    TPL = json.load(open(os.path.join(HERE, '..', 'data', 'dns_block_template.json')))
    cfg, rows, dims, tot, bad = T.evaluate(A.config, [])
    byname = {r['name']: r['N'] for r in rows.values()}
    cur = {c: byname[c] for c in A.classes}
    lo = dict(cur)
    hi = {c: int(cur[c] * (1 + A.up)) for c in cur}
    base = cost(cur)
    best = score(base, base)
    print(f'start {cur}: points {base[1]:,}; per nodes {A.nodes}: '
          + ', '.join(f'max {l[0]:,} ranks {l[1]} eff {l[2]:.3f}' for l in base[0]), flush=True)
    log = [dict(counts=dict(cur), loads=base[0], points=base[1], score=best[0])]
    with Pool(A.workers) as pool:
        for step in (16, 8, 4, 2, 1):
            improved = True
            while improved:
                improved = False
                cands = []
                for c in A.classes:
                    for s in (step, -step):
                        q = dict(cur)
                        q[c] += s
                        if lo[c] <= q[c] <= hi[c]:
                            cands.append(q)
                res = pool.map(cost, cands)
                ok = [(score(r, base), q, r) for q, r in zip(cands, res) if r is not None]
                if not ok:
                    continue
                s, q, r = min(ok, key=lambda x: x[0])
                if s < best:
                    best, cur = s, q
                    improved = True
                    print(f'step {step:2d}: {cur} -> rel max load {s[0]:.4f}, points {-s[1]:,}; '
                          + ', '.join(f'{l[0]:,}/{l[1]}/{l[2]:.3f}' for l in r[0]), flush=True)
                    log.append(dict(counts=dict(cur), loads=r[0], points=r[1], score=s[0]))
    print('final --set ' + ' '.join(f'{k}={v}' for k, v in cur.items()))
    if A.out:
        json.dump(log, open(A.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
