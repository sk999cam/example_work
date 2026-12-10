"""
4DNS load balancing for the plate-plane blocks (plan section 6).

How 4dns_cpu.f90 decomposes, verified at lines 1520-1580:

    niguess = (nib / niproc) + 1          ! integer division
    ip /= niproc :  is = (ip-1)*(niguess-1)+1 ,  ie = ip*(niguess-1)+1
    ip == niproc :  is = (ip-1)*(niguess-1)+1 ,  ie = nib

So every rank but the last holds niguess points, and the last one absorbs
whatever is left. Perfect balance needs the last chunk to match, i.e.

    nib = niproc*(niguess-1) + 1          <=>   (nib - 1) % niproc == 0

Under that condition integer division gives niguess = c+1 where
c = (nib-1)/niproc, and the last rank lands on exactly c+1 points too.
The same holds in j and k. So the rule is

    n - 1  divisible by  nproc        in each direction

which, written per-rank, is  n - 1 = nproc * c  for a chosen chunk c.

Because equivalence classes already force counts to be shared between
blocks, this constraint lives on the CLASSES, not on individual blocks.

Machine defaults are MN5 GPP (112 cores/node). Ranks per core is left
adjustable because the production machine is not settled.
"""

import math
from collections import defaultdict

CORES_PER_NODE = {"mn5_gpp": 112, "archer2": 128}


def round_up_divisible(n, c):
    """Smallest m >= n with (m-1) % c == 0. Load balance may only push up."""
    if c <= 0:
        return n
    rem = (n - 1) % c
    return n if rem == 0 else n + (c - rem)


def divisors(n):
    out = set()
    for i in range(1, int(math.isqrt(n)) + 1):
        if n % i == 0:
            out.add(i)
            out.add(n // i)
    return sorted(out)


def domain_axis_classes(model):
    """
    Map each domain to the classes governing its two directions.

    A structured domain's edges come back in boundary order, so edge 1
    spans the first dimension and edge 2 the second (verified on dom-1:
    dims 80 54 with edge dims 80/54/80/54).
    """
    out = {}
    for dn, d in model.doms.items():
        e = d["edges"]
        if len(e) != 4:
            continue
        ci = model.class_of.get(e[0]["cons"][0]["con"])
        cj = model.class_of.get(e[1]["cons"][0]["con"])
        out[dn] = (ci, cj, tuple(d["dims"]))
    return out


def check_counts(model, counts, chunk_i, chunk_j):
    """Per-domain divisibility under a count vector. Returns rows + summary."""
    axes = domain_axis_classes(model)
    rows = []
    for dn, (ci, cj, dims) in sorted(axes.items()):
        ni, nj = counts[ci], counts[cj]
        oki = (ni - 1) % chunk_i == 0
        okj = (nj - 1) % chunk_j == 0
        rows.append(dict(dom=dn, ni=ni, nj=nj, ci=ci, cj=cj,
                         niproc=(ni - 1) // chunk_i if oki else None,
                         njproc=(nj - 1) // chunk_j if okj else None,
                         ok_i=oki, ok_j=okj))
    return rows


def suggest_counts(model, counts, chunk_i, chunk_j, lock_free_only=True):
    """
    Round each class up to the next value satisfying the chunk rule.

    A class can appear as an i axis in one domain and a j axis in another,
    in which case it must satisfy BOTH chunks; the lcm covers that. Locked
    classes are reported but never changed.
    """
    axes = domain_axis_classes(model)
    need = defaultdict(set)
    for _, (ci, cj, _) in axes.items():
        need[ci].add(chunk_i)
        need[cj].add(chunk_j)

    out = list(counts)
    notes = []
    for cid, chunks in sorted(need.items()):
        c = 1
        for ch in chunks:
            c = c * ch // math.gcd(c, ch)
        tgt = round_up_divisible(counts[cid], c)
        locked = cid in model.locked
        if len(chunks) > 1:
            notes.append(f"class {cid} is an i axis and a j axis; "
                         f"needs lcm{sorted(chunks)} = {c}")
        if tgt != counts[cid]:
            if locked and lock_free_only:
                notes.append(f"class {cid} LOCKED at {counts[cid]}, "
                             f"would need {tgt} for chunk {c} "
                             f"-- not changed")
            else:
                out[cid] = tgt
    return out, notes


def decomposition(model, counts, nk, chunk_i, chunk_j, chunk_k,
                  cores_per_node=112, ranks_per_core=1):
    """Total ranks and node fit for a candidate dimensioning."""
    axes = domain_axis_classes(model)
    if (nk - 1) % chunk_k != 0:
        nkproc = None
    else:
        nkproc = (nk - 1) // chunk_k

    total_ranks = 0
    total_pts = 0
    per_block = []
    ok = nkproc is not None
    for dn, (ci, cj, _) in sorted(axes.items()):
        ni, nj = counts[ci], counts[cj]
        if (ni - 1) % chunk_i or (nj - 1) % chunk_j or nkproc is None:
            ok = False
            per_block.append((dn, ni, nj, None, None, None, None))
            continue
        nip, njp = (ni - 1) // chunk_i, (nj - 1) // chunk_j
        r = nip * njp * nkproc
        total_ranks += r
        total_pts += ni * nj * nk
        per_block.append((dn, ni, nj, nip, njp, nkproc, r))

    ranks_per_node = cores_per_node * ranks_per_core
    nodes = total_ranks / ranks_per_node if ranks_per_node else float("nan")
    return dict(ok=ok, per_block=per_block, total_ranks=total_ranks,
                total_points=total_pts, nkproc=nkproc,
                ranks_per_node=ranks_per_node, nodes=nodes,
                nodes_ceil=math.ceil(nodes) if total_ranks else 0,
                idle=math.ceil(nodes) * ranks_per_node - total_ranks
                if total_ranks else 0,
                pts_per_rank=total_pts / total_ranks if total_ranks else 0)


def report(model, counts, nk, chunk, machine="mn5_gpp", ranks_per_core=1):
    ci, cj, ck = chunk
    cpn = CORES_PER_NODE.get(machine, 112)
    d = decomposition(model, counts, nk, ci, cj, ck, cpn, ranks_per_core)
    print(f"  chunk {ci}x{cj}x{ck} cells   nk {nk}   "
          f"{machine} ({cpn} cores/node, {ranks_per_core} rank/core)")
    if not d["ok"]:
        bad = [b[0] for b in d["per_block"] if b[3] is None]
        print(f"    NOT BALANCED -- {len(bad)} blocks fail divisibility"
              f"{' (nk too)' if d['nkproc'] is None else ''}: "
              f"{', '.join(bad[:6])}{' ...' if len(bad) > 6 else ''}")
        return d
    print(f"    ranks {d['total_ranks']:>8d}   nodes {d['nodes']:8.2f} "
          f"-> {d['nodes_ceil']:4d}   idle ranks {d['idle']:5d}")
    print(f"    points {d['total_points']/1e6:8.1f} M   "
          f"per rank {d['pts_per_rank']/1e3:7.1f} k")
    return d
