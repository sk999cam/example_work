"""
Slot-based spacing model -- replaces the node-based one in dims_model.

WHY THIS EXISTS
---------------
The node model gave every shared node ONE spacing, used by every connector
meeting there. But a corner carries an i-spacing and a j-spacing, and those
are generally different. Forcing them equal pushes the two opposite edges
of a block apart, and TFI then produces a skewed interior: the Cartesian
inlet/exit blocks stopped being orthogonal H-meshes even though their
boundaries are perfect rectangles. Measured mismatch on dom-13..18 was
12-40%.

THE FIX
-------
Spacing lives on a SLOT = (connector, end), not on a node. Two slots are
tied together when the structure demands it:

  1. OPPOSITE EDGES. A structured domain's edges come back in boundary
     order A->B->C->D, so e1 and e3 are the i-pair and e2 and e4 the
     j-pair. For TFI to be orthogonal the two edges of a pair must carry
     the SAME distribution in the parallel sense, so
         e1.start ~ e3.end     e1.end ~ e3.start
         e2.start ~ e4.end     e2.end ~ e4.start
     using edge-relative ends, which means honouring each connector's
     orientation ("Same" or "Opposite") within its edge.

  2. COLLINEAR CONTINUATION. Two connectors meeting at a node whose
     tangents are anti-parallel continue the same grid line, so their
     adjacent cells must match or the line has a spacing jump. Detected
     geometrically from the outgoing tangents.

Constraint 1 restores orthogonality. Constraint 2 keeps the interface
jumps at 1.0. Applying both and letting union-find merge them gives one
value per independent spacing degree of freedom.
"""

import math
from collections import defaultdict

import numpy as np

import dims_model as dm

COLLINEAR_DEG = 25.0      # tangents within this of anti-parallel -> same line


class Slots:
    def __init__(self, model, collinear=True, orthogonal=True):
        self.m = model
        uf = dm.UnionFind()
        self.warn = []

        # ---- 1. opposite edges of every domain
        if orthogonal:
            for dn, d in model.doms.items():
                e = d["edges"]
                if len(e) != 4:
                    self.warn.append(f"{dn}: {len(e)} edges, skipped")
                    continue
                ends = []
                ok = True
                for ed in e:
                    if len(ed["cons"]) != 1:
                        ok = False
                        break
                    c = ed["cons"][0]
                    nm, orient = c["con"], c.get("orient", "Same")
                    # edge-relative start/end, honouring orientation
                    if orient == "Opposite":
                        ends.append(((nm, "end"), (nm, "begin")))
                    else:
                        ends.append(((nm, "begin"), (nm, "end")))
                if not ok:
                    self.warn.append(f"{dn}: multi-connector edge, skipped")
                    continue
                for a, b in ((0, 2), (1, 3)):
                    uf.union(ends[a][0], ends[b][1])
                    uf.union(ends[a][1], ends[b][0])

        # ---- 2. collinear continuation at shared nodes
        self.collinear_pairs = []
        if collinear:
            tang = {}
            for nm, c in model.cons.items():
                x = np.array(c["xyz"])
                tb = x[1] - x[0]
                te = x[-2] - x[-1]
                tang[(nm, "begin")] = tb / (np.linalg.norm(tb) or 1)
                tang[(nm, "end")] = te / (np.linalg.norm(te) or 1)
            cos_lim = math.cos(math.radians(180.0 - COLLINEAR_DEG))
            for nid, items in model.nodes.items():
                for i in range(len(items)):
                    for j in range(i + 1, len(items)):
                        a = (items[i][0], items[i][1])
                        b = (items[j][0], items[j][1])
                        # both tangents point away from the node; collinear
                        # continuation means they are nearly opposite
                        c = float(np.dot(tang[a], tang[b]))
                        if c <= cos_lim:
                            uf.union(a, b)
                            self.collinear_pairs.append((a, b, c))

        self.uf = uf
        for nm in model.cons:
            uf.find((nm, "begin"))
            uf.find((nm, "end"))
        groups = defaultdict(list)
        for s in uf.parent:
            groups[uf.find(s)].append(s)
        self.groups = {k: sorted(v) for k, v in groups.items()}
        self.slot_class = {s: i for i, (k, v) in
                           enumerate(sorted(self.groups.items(),
                                            key=lambda kv: (-len(kv[1]), kv[1][0])))
                           for s in v}
        self.n_classes = len(self.groups)

    # ------------------------------------------------------------ spacing
    def initial(self, counts, q=-2.0):
        """One value per slot class: generalised mean of member means."""
        acc = defaultdict(list)
        for (nm, end), cid in self.slot_class.items():
            n = self.m.class_count(counts, nm)
            acc[cid].append(self.m.length[nm] / max(n - 1, 1))
        out = {}
        for cid, v in acc.items():
            v = np.array(v)
            out[cid] = (float(np.exp(np.mean(np.log(v)))) if q == 0
                        else float(np.mean(v ** q) ** (1.0 / q)))
        return out

    def spacings(self, vals):
        """Slot-class values -> per-connector (begin, end)."""
        return {nm: (vals[self.slot_class[(nm, "begin")]],
                     vals[self.slot_class[(nm, "end")]])
                for nm in self.m.cons}

    def evaluate(self, counts, vals):
        sp = self.spacings(vals)
        rows = {}
        for nm in self.m.cons:
            n = self.m.class_count(counts, nm)
            L = self.m.length[nm]
            sb, se = sp[nm]
            d, g, ab, ae, mono = dm.dist_metrics(n, L, sb, se)
            rows[nm] = dict(n=n, L=L, req_b=sb, req_e=se, act_b=ab, act_e=ae,
                            growth=g, mono=mono,
                            dmin=float(d.min()) if mono and len(d) else float("nan"),
                            dmax=float(d.max()) if mono and len(d) else float("nan"))
        return rows

    # ------------------------------------------------------------- checks
    def orthogonality(self, rows):
        """Worst opposite-edge distribution mismatch, per domain."""
        worst = []
        for dn, d in self.m.doms.items():
            e = d["edges"]
            if len(e) != 4 or any(len(x["cons"]) != 1 for x in e):
                continue
            ends = []
            for ed in e:
                c = ed["cons"][0]
                nm, o = c["con"], c.get("orient", "Same")
                r = rows[nm]
                ends.append((r["req_e"], r["req_b"]) if o == "Opposite"
                            else (r["req_b"], r["req_e"]))
            w = 0.0
            for a, b in ((0, 2), (1, 3)):
                w = max(w, abs(ends[a][0] / ends[b][1] - 1),
                        abs(ends[a][1] / ends[b][0] - 1))
            worst.append((w, dn))
        worst.sort(reverse=True)
        return worst

    def jumps(self, rows):
        return self.m.jumps(rows)


def solve(slots, counts, p=8.0, w_target=1.0, dxplus_target=10.0,
          sweeps=40, tol=1e-6):
    """
    Coordinate descent over the slot-class values.

    Only a handful of independent values remain once the structural unions
    are applied, so this is fast and the same fixed start always gives the
    same answer. Jumps along grid lines and opposite-edge matching are both
    exact by construction, so the objective is growth (power mean, never a
    hard max) plus a penalty for exceeding the wall-unit cap.
    """
    vals = slots.initial(counts, q=-2.0)
    cap = dxplus_target * dm.LV
    members = defaultdict(set)
    for (nm, _), cid in slots.slot_class.items():
        members[cid].add(nm)

    def cost(cid, x):
        old = vals[cid]
        vals[cid] = x
        tot = 0.0
        sp = slots.spacings(vals)
        for nm in members[cid]:
            n = slots.m.class_count(counts, nm)
            sb, se = sp[nm]
            d, g, ab, ae, mono = dm.dist_metrics(n, slots.m.length[nm], sb, se)
            if not mono or not math.isfinite(g):
                tot += 1e6
                continue
            tot += max(g - 1.0, 0.0) ** p
            tot += w_target * max(float(d.max()) / cap - 1.0, 0.0) ** 2
        vals[cid] = old
        return tot

    phi = (math.sqrt(5.0) - 1.0) / 2.0
    order = sorted(vals)
    for sweep in range(sweeps):
        moved = 0.0
        for cid in order:
            c = vals[cid]
            a, b = math.log(c / 5.0), math.log(c * 5.0)
            x1, x2 = b - phi * (b - a), a + phi * (b - a)
            f1, f2 = cost(cid, math.exp(x1)), cost(cid, math.exp(x2))
            for _ in range(24):
                if f1 < f2:
                    b, x2, f2 = x2, x1, f1
                    x1 = b - phi * (b - a)
                    f1 = cost(cid, math.exp(x1))
                else:
                    a, x1, f1 = x1, x2, f2
                    x2 = a + phi * (b - a)
                    f2 = cost(cid, math.exp(x2))
                if b - a < 1e-5:
                    break
            new = math.exp(0.5 * (a + b))
            moved = max(moved, abs(math.log(new / c)))
            vals[cid] = new
        if moved < tol:
            break
    return vals, sweep + 1
