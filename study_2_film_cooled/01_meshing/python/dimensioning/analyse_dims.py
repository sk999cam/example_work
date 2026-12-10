"""
Analyse the exported dimensioning state (plan steps 2 and 4).

Reads ../artifacts/dims.json, written by pointwise/dump_dims.glf.

Step 2 -- equivalence classes
    Structured domains force opposite edges to equal dimension, and shared
    connectors propagate that between domains. Union-find over connectors,
    unioning the two opposite edges of every domain, yields the integer
    degrees of freedom. In Pointwise a structured domain's four edges come
    back in boundary order, so edges 1&3 and 2&4 are the opposite pairs
    (verified on dom-1: dims 80 54, edges 80/54/80/54).

Step 4 -- resolution check
    Per-connector cell spacings straight from the grid points, converted to
    wall units with l_v from utau_estimate.py, plus growth ratios and the
    spacing jump across every shared node.

Usage:
    python3 analyse_dims.py
    python3 analyse_dims.py --selftest
"""

import json
import math
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
DIMS = os.path.join(HERE, os.pardir, "artifacts", "dims.json")

# ---- flow state, from utau_estimate.py -----------------------------------
D_PHYS   = 7.75e-3
LV_OVER_D = 4.9454e-3          # binding (peak-cf) state
LV        = LV_OVER_D * D_PHYS  # 38.33 um

TARGETS = {"dx_plus": 10.0, "dy_plus": 5.0}
GROWTH_MAX = 1.10
JUMP_MAX   = 1.20

# Classes containing any of these are locked at their current values.
LOCKED = {
    "footprint": ["con-5-split-1", "con-5-split-2", "con-5-split-3", "con-5-split-4"],
    "collar":    ["con-5-split-5", "con-5-split-6", "con-5-split-7", "con-5-split-8"],
    "radials":   ["con-5", "con-6", "con-7", "con-8"],
}


class UnionFind:
    def __init__(self):
        self.parent = {}

    def add(self, x):
        self.parent.setdefault(x, x)

    def find(self, x):
        self.add(x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:       # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

    def classes(self):
        out = defaultdict(list)
        for x in self.parent:
            out[self.find(x)].append(x)
        return out


def build_classes(domains):
    """Union opposite edges of every domain. Returns (UnionFind, warnings)."""
    uf = UnionFind()
    warn = []
    for dname, d in domains.items():
        edges = d["edges"]
        if len(edges) != 4:
            warn.append(f"{dname}: {len(edges)} edges, expected 4 - skipped")
            continue
        cons = []
        for e in edges:
            names = [c["con"] for c in e["cons"]]
            for n in names:
                uf.add(n)
            cons.append(names)
        for a, b in ((0, 2), (1, 3)):          # opposite pairs
            if len(cons[a]) == 1 and len(cons[b]) == 1:
                uf.union(cons[a][0], cons[b][0])
            else:
                warn.append(
                    f"{dname}: edges {a+1}/{b+1} have "
                    f"{len(cons[a])}/{len(cons[b])} connectors; "
                    f"multi-connector edges constrain only the edge total, "
                    f"not individual connectors - not unioned")
    return uf, warn


def seg_lengths(xyz):
    out = []
    for i in range(1, len(xyz)):
        dx = xyz[i][0] - xyz[i - 1][0]
        dy = xyz[i][1] - xyz[i - 1][1]
        dz = xyz[i][2] - xyz[i - 1][2]
        out.append(math.sqrt(dx * dx + dy * dy + dz * dz))
    return out


def growth(seg):
    """Max of adjacent-cell ratio, always >= 1."""
    g = 1.0
    for i in range(1, len(seg)):
        a, b = seg[i - 1], seg[i]
        if a > 0 and b > 0:
            g = max(g, a / b, b / a)
    return g


def endpoint_key(p, tol=1e-9):
    return (round(p[0] / tol), round(p[1] / tol), round(p[2] / tol))


def main():
    if not os.path.exists(DIMS):
        print(f"{DIMS} not found.")
        print("Run pointwise/dump_dims.glf in Pointwise first.")
        return 1

    data = json.load(open(DIMS))
    cons = data["connectors"]
    doms = data["domains"]

    print("=" * 74)
    print(f"LOADED  {len(doms)} domains, {len(cons)} connectors")
    print("=" * 74)

    # ---------------------------------------------------- step 2: classes
    uf, warn = build_classes(doms)
    for w in warn:
        print(f"  WARNING  {w}")

    classes = uf.classes()
    locked_roots = {}
    for label, names in LOCKED.items():
        for n in names:
            if n in uf.parent:
                locked_roots.setdefault(uf.find(n), []).append(label)

    print()
    print("=" * 74)
    print(f"EQUIVALENCE CLASSES: {len(classes)}")
    print("=" * 74)
    ordered = sorted(classes.items(),
                     key=lambda kv: (-len(kv[1]), sorted(kv[1])[0]))
    class_id = {}
    for i, (root, members) in enumerate(ordered):
        class_id[root] = i
        dims = sorted({cons[m]["dim"] for m in members if m in cons})
        lock = sorted(set(locked_roots.get(root, [])))
        tag = f"LOCKED ({', '.join(lock)})" if lock else "free"
        flag = "" if len(dims) == 1 else "   <-- INCONSISTENT"
        print(f"\n  class {i:2d}  dim {dims if len(dims)>1 else dims[0]}"
              f"   {len(members)} connectors   {tag}{flag}")
        for m in sorted(members):
            c = cons.get(m)
            if not c:
                print(f"      {m:<24} (not in connector list)")
                continue
            sub = f"  subcons {c['subcons']}" if c["subcons"] > 1 else ""
            print(f"      {m:<24} dim {c['dim']:<5} "
                  f"len {c['length']*1e3:8.3f} mm{sub}")

    n_free = sum(1 for r, _ in ordered if r not in locked_roots)
    print()
    print(f"  {len(classes)} classes, {len(locked_roots)} locked, "
          f"{n_free} free integer degrees of freedom")

    # ------------------------------------------ break points must go first
    broken = {n: c for n, c in cons.items() if c["subcons"] > 1}
    if broken:
        print()
        print("=" * 74)
        print("BREAK POINTS -- delete these before re-dimensioning")
        print("=" * 74)
        for n, c in sorted(broken.items()):
            print(f"  {n:<24} dim {c['dim']:<5} {c['subcons']} subconnectors")
        print("  Grid > Distribute > Break Points > Delete All, and untick")
        print("  'Keep Break Points' in Defaults, or points split across")
        print("  hidden subconnectors (the fan-shaped distribution bug).")

    # ------------------------------------------------- step 4: resolution
    print()
    print("=" * 74)
    print(f"SPACING, in wall units   (l_v = {LV*1e6:.2f} um, l_v/D = {LV_OVER_D:.4e})")
    print("=" * 74)
    print(f"  {'connector':<24} {'dim':>5} {'min+':>8} {'max+':>8} "
          f"{'mean+':>8} {'growth':>7}  class")
    print("  " + "-" * 72)
    worst_growth = (1.0, "")
    for n in sorted(cons):
        c = cons[n]
        seg = seg_lengths(c["xyz"])
        if not seg:
            continue
        g = growth(seg)
        if g > worst_growth[0]:
            worst_growth = (g, n)
        cid = class_id.get(uf.find(n), -1)
        flag = "  <" if g > GROWTH_MAX else ""
        print(f"  {n:<24} {c['dim']:>5} {min(seg)/LV:8.2f} {max(seg)/LV:8.2f} "
              f"{(sum(seg)/len(seg))/LV:8.2f} {g:7.3f}  {cid:>5}{flag}")

    # ------------------------------------------------- interface jumps
    print()
    print("=" * 74)
    print("SPACING JUMPS AT SHARED NODES")
    print("=" * 74)
    at_node = defaultdict(list)
    for n in sorted(cons):
        c = cons[n]
        seg = seg_lengths(c["xyz"])
        if not seg:
            continue
        at_node[endpoint_key(c["xyz"][0])].append((n, "begin", seg[0]))
        at_node[endpoint_key(c["xyz"][-1])].append((n, "end", seg[-1]))

    jumps = []
    for key, items in at_node.items():
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                (na, ea, sa), (nb, eb, sb) = items[i], items[j]
                if sa <= 0 or sb <= 0:
                    continue
                jumps.append((max(sa / sb, sb / sa), na, ea, nb, eb))
    jumps.sort(reverse=True)
    print(f"  {len(at_node)} shared nodes, {len(jumps)} connector pairs")
    print()
    print(f"  {'ratio':>7}  {'connector A':<24} {'connector B':<24}")
    print("  " + "-" * 60)
    shown = [j for j in jumps if j[0] > JUMP_MAX]
    for r, na, ea, nb, eb in (shown[:25] if shown else jumps[:10]):
        mark = "  <" if r > JUMP_MAX else ""
        print(f"  {r:7.3f}  {na+'('+ea+')':<24} {nb+'('+eb+')':<24}{mark}")
    print()
    print(f"  {len(shown)} of {len(jumps)} pairs exceed the "
          f"{JUMP_MAX:.2f} target")

    print()
    print("=" * 74)
    print("SUMMARY")
    print("=" * 74)
    print(f"  equivalence classes     {len(classes)} "
          f"({n_free} free, {len(locked_roots)} locked)")
    print(f"  connectors with breaks  {len(broken)}")
    print(f"  worst growth ratio      {worst_growth[0]:.3f} on {worst_growth[1]}")
    print(f"  worst spacing jump      {jumps[0][0]:.3f} "
          f"({jumps[0][1]} / {jumps[0][3]})" if jumps else "")
    ij = sum(d["dims"][0] * d["dims"][1] for d in doms.values())
    print(f"  plate-plane points      {ij/1e6:.3f} M (sum over domains)")
    return 0


def selftest():
    """Two domains sharing one connector: classes must merge across them."""
    def dom(e1, e2, e3, e4):
        return {"dims": [0, 0], "cells": 0, "edges": [
            {"index": i + 1, "dim": 0, "cons": [{"con": c, "orient": "Same"}]}
            for i, c in enumerate([e1, e2, e3, e4])]}

    domains = {
        # A: edges a/b/c/b2  -> union(a,c) and union(b,b2)
        "A": dom("a", "b", "c", "b2"),
        # B shares connector c, so its opposite edge d joins {a,c}
        "B": dom("c", "e", "d", "e2"),
    }
    uf, warn = build_classes(domains)
    cls = {frozenset(v) for v in uf.classes().values()}
    expect = {frozenset({"a", "c", "d"}),
              frozenset({"b", "b2"}),
              frozenset({"e", "e2"})}
    ok = cls == expect and not warn
    print("union-find selftest:", "PASS" if ok else "FAIL")
    if not ok:
        print("  got     ", sorted(sorted(c) for c in cls))
        print("  expected", sorted(sorted(c) for c in expect))
        print("  warnings", warn)
    # multi-connector edge must warn, not silently mis-union
    d2 = {"M": {"dims": [0, 0], "cells": 0, "edges": [
        {"index": 1, "dim": 0, "cons": [{"con": "p", "orient": "Same"},
                                        {"con": "q", "orient": "Same"}]},
        {"index": 2, "dim": 0, "cons": [{"con": "r", "orient": "Same"}]},
        {"index": 3, "dim": 0, "cons": [{"con": "s", "orient": "Same"}]},
        {"index": 4, "dim": 0, "cons": [{"con": "t", "orient": "Same"}]}]}}
    _, w2 = build_classes(d2)
    ok2 = len(w2) == 1 and "not unioned" in w2[0]
    print("multi-connector warn:", "PASS" if ok2 else "FAIL", w2)
    return 0 if (ok and ok2) else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    sys.exit(main())
