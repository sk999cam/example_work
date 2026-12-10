"""Phase 3: print the segment equivalence classes of a CGNS mesh.

usage: python run_classes.py FILE
"""
import sys
from collections import Counter

from coarsen.cgnsio import read_topology
from coarsen.topology import classes


def group(zone):
    return "col" if zone.startswith("col-") else "hole"


def main(path):
    zones = read_topology(path)
    cls, bp = classes(zones)
    print("breakpoints (non-trivial):")
    for zn, dirs in bp.items():
        for d, pts in enumerate(dirs):
            if len(pts) > 2:
                print(f"  {zn:10s} {'ijk'[d]}: {pts}")
    print(f"\n{len(cls)} classes")
    print(f"{'id':>3} {'N_old':>5} {'#mem':>4}  {'dir types':22s} {'wall':28s} members")
    for c in cls:
        types = Counter(f"{group(m.seg.zone)}:{'ijk'[m.seg.d]}" for m in c.members)
        tstr = " ".join(f"{t}x{n}" for t, n in sorted(types.items()))
        wstr = " ".join(f"{e}={','.join(sorted(f))}" for e, f in sorted(c.wall.items())) or "-"
        mem = " ".join(f"{m.seg.zone.replace('col-dom-', 'c').replace('hole-', 'h')}"
                       f".{'ijk'[m.seg.d]}{'' if (m.seg.a, m.seg.b) == (1, zones[m.seg.zone].dims[m.seg.d]) else f'[{m.seg.a}:{m.seg.b}]'}"
                       f"{'~' if m.reversed else ''}" for m in c.members)
        print(f"{c.id:>3} {c.n:>5} {len(c.members):>4}  {tstr:22s} {wstr:28s} {mem}")


if __name__ == "__main__":
    main(sys.argv[1])
