#!/usr/bin/env python3
"""Which class ends meet across each interface, and the end spacings a config gives them.

    python3 class_ends.py CONFIG.yaml

For each class: id, config name, N, distribution, spacing at its lo and hi end (on the
mean reference line), and for each end the classes on the other side of the faces it
touches. Use it to set matching end spacings in a coarsening config.
"""
import os, sys
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'coarsning', 'python'))
from coarsen import config as C          # noqa: E402
from coarsen.session import Session      # noqa: E402
from coarsen.topology import Segment     # noqa: E402

sess = Session(C.load(sys.argv[1]))
rows, dims, tot = sess.evaluate()
where = {m.seg: (c.id, m.reversed) for c in sess.cls for m in c.members}


def seg_at(zn, d, idx):
    """Segment along d that ends at index idx, and whether idx is its canonical hi end."""
    pts = sess.bp[zn][d]
    for a, b in zip(pts[:-1], pts[1:]):
        if idx in (a, b):
            cid, rev = where[Segment(zn, d, a, b)]
            hi = (idx == b) != rev
            return cid, 'hi' if hi else 'lo'
    return None


meet = defaultdict(set)
for zn, z in sess.zones.items():
    for c in z.conns:
        d = c.normal
        dd = abs(c.transform[d]) - 1
        A = seg_at(zn, d, c.lo[d])
        B = seg_at(c.donor, dd, c.dlo[dd])
        if A and B:
            meet[A].add((B, f'{zn}/{c.donor}'))
for zn, z in sess.zones.items():
    for b in z.bcs:
        if b.family.startswith('periodic'):
            A = seg_at(zn, b.normal, b.lo[b.normal])
            meet[A].add((('periodic', ''), zn))

print(f'{sys.argv[1]}: {tot["points"]:,} points, {tot["cells"]:,} cells')
for i, r in rows.items():
    spec = r['spec']
    sp = spec.get('kind', spec.get('mode'))
    print(f'class {i:2d} {r["name"]:<22} N {r["N"]:4d} (old {r["n_old"]:4d}) {sp:<9} L {r["L"]*1e3:7.2f} mm  '
          f'd_lo {r.get("d_lo", 0)*1e6:7.1f}  d_hi {r.get("d_hi", 0)*1e6:7.1f} um  max {r.get("d_max", 0)*1e6:7.1f}  growth {r.get("growth", 0):.3f}')
    for end in ('lo', 'hi'):
        others = sorted({(o, e) for (o, e), _ in meet.get((i, end), set())}, key=str)
        if others:
            txt = ', '.join(f'{o}.{e}' + (f' ({rows[o]["d_" + e]*1e6:.0f} um)' if isinstance(o, int) else '') for o, e in others)
            print(f'      {end} end meets: {txt}')
