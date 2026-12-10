#!/usr/bin/env python3
"""4DNS load balance of a coarsening config, from its block sizes only (no mesh built).

    python3 tune_balance.py CONFIG.yaml --cores-per-node 112 --nodes 8 10 12 14 16
        [--set CLASS=N ...] [--ranks-tol 0.1] [--steps-per-ft 260000 --us-per-pt 3.2]

The block topology, rotations and index classes of the 4DNS decomposition are the same for the
whole mesh family; they are read from data/dns_block_template.json (taken from rans_50M_Lm25b with
dns/python/make_dns_case.py). The block sizes come from the config (coarsen Session, < 1 s), with
--set overriding a class count (as `N` with `fixed: [N]` in the config). For every node count the
make_dns_case.py decomposer is run on a rank window [cores*(1-tol), cores]. Printed per node count:
ranks, efficiency (mean/max points per rank), max points per rank, and, with --us-per-pt, the
estimated s/step on the busiest rank and node-h per flow-through.
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..', '..', '..')
sys.path.insert(0, os.path.join(ROOT, 'meshing', 'coarsning', 'python'))
sys.path.insert(0, os.path.join(ROOT, 'dns', 'python'))
from coarsen import config as C          # noqa: E402
from coarsen.session import Session      # noqa: E402
import make_dns_case as M                # noqa: E402


def blocks_for(dims, tpl):
    blocks = {}
    for b, t in tpl['blocks'].items():
        ni, nj, nk = dims[t['zone']]
        ni, nj = M.rot_dims(ni, nj, t['rot'])
        blocks[b] = dict(ni=ni, nj=nj, nk=nk, hole=t['hole'], inlet=t['inlet'], exit=t['exit'])
    cls = []
    for members in tpl['classes']:
        ns = {blocks[b]['ni' if ax == 'i' else 'nj'] for b, ax in members}
        if len(ns) != 1:
            raise SystemExit(f'class {members}: point counts {ns}')
        cls.append(dict(members=[tuple(m) for m in members], n=ns.pop()))
    hole = [d['nk'] for d in blocks.values() if d['hole']]
    col = [d['nk'] for d in blocks.values() if not d['hole']]
    return blocks, cls, col[0], hole[0]


def fast_decompose(blocks, cls, ktip, nk_hole, ranks_lo, ranks_hi, min_pts, buf_pts, seed=1):
    """make_dns_case.decompose with an O(blocks) evaluate: same search, same random sequence,
    same result. The busiest rank of a block is max(si) * max(sj) * max(kk) and the block's
    summed load is sum(si) * sum(sj) * sum(kk), so the per-rank loop is not needed."""
    import random
    import numpy as np
    rng = random.Random(seed)
    cidx = {}
    for c, cl in enumerate(cls):
        for m in cl['members']:
            cidx[m] = c
    need_buf = {cidx[(b, 'i')] for b, d in blocks.items() if d['inlet'] or d['exit']}
    blist = [(cidx[(b, 'i')], cidx[(b, 'j')], d['hole']) for b, d in blocks.items()]

    def evaluate(npc, ntip, nkh):
        kh = M.ksplit(nk_hole, ktip, ntip, nkh)
        if min(kh) < min_pts:
            return None
        kt = kh[:ntip]
        sp = []
        for c, cl in enumerate(cls):
            s = M.split_4dns(cl['n'], npc[c])
            if s is None or min(s) < min(min_pts, cl['n']) or \
                    (c in need_buf and (s[0] < min(buf_pts, cl['n']) or s[-1] < min(buf_pts, cl['n']))):
                return None
            sp.append((max(s), sum(s), len(s)))
        kk = {True: (max(kh), sum(kh), len(kh)), False: (max(kt), sum(kt), len(kt))}
        nr = mx = sm = 0
        for ci, cj, hole in blist:
            a, b, k = sp[ci], sp[cj], kk[hole]
            mx = max(mx, a[0] * b[0] * k[0])
            sm += a[1] * b[1] * k[1]
            nr += a[2] * b[2] * k[2]
        return nr, mx, sm

    total = sum(d['ni'] * d['nj'] * d['nk'] for d in blocks.values())
    best = None
    for ntip in range(1, 41):
        ck = (ktip - 1) / ntip
        if ck < min_pts - 1:
            break
        base_nkh = ntip + max(1, round((nk_hole - ktip) / ck))
        for nkh in range(max(ntip + 1, base_nkh - 1), base_nkh + 2):
            for L in np.linspace(max(ck * 0.5, min_pts), ck * 2.5, 12):
                npc = [max(1, round((cl['n'] - 1) / L)) for cl in cls]
                r = evaluate(npc, ntip, nkh)
                if r is None:
                    continue

                def score(rr):
                    nr, mx, _ = rr
                    pen = 0 if ranks_lo <= nr <= ranks_hi else 1e3 * min(abs(nr - ranks_lo), abs(nr - ranks_hi))
                    return nr * mx / total + pen
                s = score(r)
                for _ in range(400):               # local search
                    q = list(npc)
                    c = rng.randrange(len(cls))
                    q[c] = max(1, q[c] + rng.choice((-1, 1)))
                    rq = evaluate(q, ntip, nkh)
                    if rq is not None and score(rq) <= s:
                        npc, r, s = q, rq, score(rq)
                if best is None or s < best[0]:
                    best = (s, list(npc), ntip, nkh, r)
    if best is None:
        M.fail('no decomposition found (min points per rank too large?)')
    s, npc, ntip, nkh, (nr, mx, sm) = best
    if not ranks_lo <= nr <= ranks_hi:
        M.fail(f'best decomposition has {nr} ranks, outside {ranks_lo}..{ranks_hi}')
    return dict(npc=npc, ntip=ntip, nkh=nkh, ranks=nr, max_load=mx, mean_load=sm / nr,
                efficiency=sm / nr / mx, cidx=cidx)


def evaluate(cfg_path, sets):
    cfg = C.load(cfg_path)
    for s in sets:
        name, n = s.split('=')
        ov = dict(cfg['classes'].get(name, {}))
        ov['N'] = int(n)
        ov['fixed'] = sorted(set(ov.get('fixed', [])) | {'N'})
        cfg['classes'][name] = ov
    sess = Session(cfg)
    rows, dims, tot = sess.evaluate()
    bad = [r for r in rows.values() if r['error']]
    return cfg, rows, dims, tot, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config')
    ap.add_argument('--cores-per-node', type=int, required=True)
    ap.add_argument('--nodes', type=int, nargs='+', required=True)
    ap.add_argument('--set', nargs='*', default=[])
    ap.add_argument('--ranks-tol', type=float, default=0.1)
    ap.add_argument('--steps-per-ft', type=float)
    ap.add_argument('--us-per-pt', type=float)
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    tpl = json.load(open(os.path.join(HERE, '..', 'data', 'dns_block_template.json')))
    cfg, rows, dims, tot, bad = evaluate(a.config, a.set)
    for r in bad:
        print(f'ERROR class {r["name"]}: {r["error"]}')
    blocks, cls, ktip, nk_hole = blocks_for(dims, tpl)
    total = sum(d['ni'] * d['nj'] * d['nk'] for d in blocks.values())
    print(f'{os.path.basename(a.config)} {" ".join(a.set)}: {total:,} points, {tot["cells"]:,} cells; '
          f'ktip {ktip}, hole nk {nk_hole}')
    print('classes: ' + ', '.join(f'{c["members"][0][0]}:{c["members"][0][1]} {c["n"]}' for c in cls))
    print(f'{"nodes":>5} {"cores":>6} {"ranks":>6} {"eff":>6} {"max pts":>9} {"mean":>9}'
          + (f' {"s/step":>7} {"h/FT":>6} {"node-h/FT":>9}' if a.us_per_pt else ''))
    out = []
    for n in a.nodes:
        t = n * a.cores_per_node
        try:
            d = fast_decompose(blocks, cls, ktip, nk_hole, int(t * (1 - a.ranks_tol)), t,
                            tpl['min_pts'], tpl['buf_pts'], a.seed)
        except SystemExit as e:
            print(f'{n:5d} {t:6d}   none ({e})')
            continue
        line = (f'{n:5d} {t:6d} {d["ranks"]:6d} {d["efficiency"]:6.3f} {d["max_load"]:9,d} '
                f'{d["mean_load"]:9,.0f}')
        rec = dict(nodes=n, ranks=d['ranks'], eff=d['efficiency'], max_load=d['max_load'])
        if a.us_per_pt and a.steps_per_ft:
            sps = d['max_load'] * a.us_per_pt * 1e-6
            hft = sps * a.steps_per_ft / 3600
            line += f' {sps:7.3f} {hft:6.1f} {hft * n:9.0f}'
            rec.update(s_step=sps, h_ft=hft, nodeh_ft=hft * n)
        print(line, flush=True)
        out.append(rec)
    return out


if __name__ == '__main__':
    main()
