"""
Choose the free ij-plane class counts (plan section 3).

Replaces the by-eye counts with ones driven by two resolution criteria,
taking whichever binds at each location.

  1. WALL UNITS. The ij plane is the wall plane, so every cell in it is a
     wall cell. Dx+ <= 10 streamwise, Dy+ <= 5 spanwise.

  2. FREESTREAM TURBULENCE. The plate plane is extruded in k, so the ij
     spacing at a station also sets Dx and Dy in the freestream above it.
     Coarsening the far field therefore risks damping the inflow turbulence
     before it convects to the hole. For DNS the requirement is to resolve
     to the Kolmogorov scale. With eps ~ u'^3/Lambda and nu = U D/Re_D,

         eta/D = ( (Lambda/D) / (Re_D^3 * Tu^3) )^(1/4)

     and the grid must satisfy Delta <= ETA_FACTOR * eta. A second, weaker
     check keeps Delta below Lambda/LAMBDA_DIV so the energy-containing
     eddies are carried, not just the dissipative ones.

The profile is "option 2": hold the near-hole band fine and let the far
field relax to the target, subject to the FST floor.

Locked classes (footprint, collar, radials) are never changed.

Usage:
    python3 dimension_ij.py                        report only
    python3 dimension_ij.py --write                also write dims_out.*
    python3 dimension_ij.py --tu 0.05 --lambda 2.2
"""

import argparse
import math
import os
import sys
from collections import defaultdict

import numpy as np

import dims_model as dm
import slot_model as sm
import export_dims

HERE = os.path.dirname(os.path.abspath(__file__))

RE_D = 1506.3          # from utau_estimate.py, dimensionless route

# clustering profile, in D from the hole centre
R_NEAR, R_FAR = 5.0, 12.0
DXP_NEAR, DXP_FAR = 5.0, 10.0      # streamwise Dx+ near / far
DYP_NEAR, DYP_FAR = 4.0, 5.0       # spanwise   Dy+ near / far

ETA_FACTOR = 2.0       # Delta <= ETA_FACTOR * eta
LAMBDA_DIV = 15.0      # Delta <= Lambda / LAMBDA_DIV


def eta_over_D(Re_D, tu, lam_D):
    return (lam_D / (Re_D ** 3 * tu ** 3)) ** 0.25


def classify(model):
    """Per connector: running direction and distance from the hole, in D."""
    import json
    cons = json.load(open(os.path.join(HERE, os.pardir, "artifacts", "dims.json")))["connectors"]
    info = {}
    for nm, c in cons.items():
        a = np.array(c["xyz"])
        ex, ey = np.ptp(a[:, 0]), np.ptp(a[:, 1])
        # Distance from the hole must be measured at the ARC midpoint, not
        # the index midpoint. Once a connector is clustered those differ,
        # so an index midpoint makes this function depend on the very
        # distribution it is helping to choose -- re-running the
        # dimensioner on its own output then drifts the counts instead of
        # converging. Cumulative chord length is distribution-independent.
        seg = np.linalg.norm(np.diff(a, axis=0), axis=1)
        cum = np.concatenate(([0.0], np.cumsum(seg)))
        mid = np.array([np.interp(0.5 * cum[-1], cum, a[:, k])
                        for k in range(3)])
        info[nm] = dict(
            dirn="x" if ex > ey else "y",
            r=float(np.hypot(mid[0], mid[1])) / dm.D_PHYS,
            L=c["length"],
        )
    return info


def target_plus(r, near, far):
    """Smooth ramp from the near-hole value to the far-field value."""
    if r <= R_NEAR:
        return near
    if r >= R_FAR:
        return far
    t = (r - R_NEAR) / (R_FAR - R_NEAR)
    return near + (far - near) * 0.5 * (1.0 - math.cos(math.pi * t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tu", type=float, default=0.05,
                    help="freestream turbulence intensity (0.05 = 5%%)")
    ap.add_argument("--lam", type=float, default=2.2,
                    help="integral length scale Lambda/D "
                         "(2.2 = Schroeder & Thole measured)")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    m = dm.Model()
    S = sm.Slots(m)                 # orthogonality + collinear continuation
    info = classify(m)
    col, perp = collinear_pairs(m)
    counts0 = [m.count0[g[0]] for g in m.classes]

    eta_D = eta_over_D(RE_D, a.tu, a.lam)
    fst_D = ETA_FACTOR * eta_D                  # spacing cap, in D
    lam_cap_D = a.lam / LAMBDA_DIV
    wall_D_per_plus = dm.LV_OVER_D              # one wall unit, in D

    print("=" * 74)
    print("RESOLUTION CRITERIA")
    print("=" * 74)
    print(f"  Re_D {RE_D:.0f}   Tu {a.tu*100:.1f}%   Lambda/D {a.lam:.2f}")
    print(f"  l_v/D            {wall_D_per_plus:.5f}   ({dm.LV*1e6:.1f} um)")
    print(f"  eta/D            {eta_D:.5f}   ({eta_D*dm.D_PHYS*1e6:.1f} um)"
          f"   = {eta_D/wall_D_per_plus:.1f} wall units")
    print(f"  FST cap  {ETA_FACTOR}*eta  {fst_D:.5f} D  -> "
          f"{1/fst_D:5.1f} pts/D  (= Dx+ {fst_D/wall_D_per_plus:.1f})")
    print(f"  Lambda/{LAMBDA_DIV:.0f} cap     {lam_cap_D:.5f} D  -> "
          f"{1/lam_cap_D:5.1f} pts/D")
    print(f"  wall cap Dx+{DXP_FAR:.0f}     "
          f"{DXP_FAR*wall_D_per_plus:.5f} D  -> "
          f"{1/(DXP_FAR*wall_D_per_plus):5.1f} pts/D")
    binding = min(fst_D, lam_cap_D, DXP_FAR * wall_D_per_plus)
    which = ("FST (eta)" if binding == fst_D else
             "Lambda" if binding == lam_cap_D else "wall units")
    print(f"  -> far-field binding constraint: {which}"
          f"   ({1/binding:.1f} pts/D)")
    # Tu at which the FST cap drops below the wall cap
    wall_cap = DXP_FAR * wall_D_per_plus
    tu_cross = (a.lam / (RE_D ** 3 * (wall_cap / (2 * ETA_FACTOR / 2)) ** 4)) ** (1.0 / 3.0)
    tu_cross = (a.lam * (2 * ETA_FACTOR) ** 4 / (RE_D ** 3 * (wall_cap * 2) ** 4)) ** (1.0/3.0)
    tu_cross = (a.lam / RE_D ** 3 * (ETA_FACTOR / wall_cap) ** 4) ** (1.0 / 3.0)
    print(f"  FST overtakes wall units above Tu = {tu_cross*100:.1f}%"
          f"   (this case: {a.tu*100:.1f}%)")

    # ---------------------------------------------------- choose counts
    counts = list(counts0)
    detail = defaultdict(list)
    for cid, members in enumerate(m.classes):
        if cid in m.locked:
            continue
        need = 1
        for nm in members:
            f = info[nm]
            near, far = ((DXP_NEAR, DXP_FAR) if f["dirn"] == "x"
                         else (DYP_NEAR, DYP_FAR))
            tp = target_plus(f["r"], near, far)
            cap_D = min(tp * wall_D_per_plus, fst_D, lam_cap_D)
            n = int(math.ceil(f["L"] / dm.D_PHYS / cap_D)) + 1
            detail[cid].append((nm, f["dirn"], f["r"], tp, n))
            need = max(need, n)
        counts[cid] = need

    # The count fixes the MEAN spacing, but node matching stretches the
    # interior, so peak spacing lands above target. Iterate: wherever a
    # connector's coarsest cell exceeds its own cap, raise that class and
    # re-solve, until every connector is inside its target.
    caps = {}
    for cid, members in enumerate(m.classes):
        for nm in members:
            f = info[nm]
            near, far = ((DXP_NEAR, DXP_FAR) if f["dirn"] == "x"
                         else (DYP_NEAR, DYP_FAR))
            tp = target_plus(f["r"], near, far)
            caps[nm] = min(tp * wall_D_per_plus, fst_D, lam_cap_D) * dm.D_PHYS

    for it in range(40):
        vals = S.initial(counts, q=-2.0)
        rows = S.evaluate(counts, vals)
        worst = defaultdict(float)
        for nm in m.cons:
            cid = m.class_of[nm]
            if cid in m.locked:
                continue
            worst[cid] = max(worst[cid], rows[nm]["dmax"] / caps[nm])
        if not worst or max(worst.values()) <= 1.001:
            break
        for cid, ratio in worst.items():
            if ratio > 1.001:
                counts[cid] = max(counts[cid] + 1,
                                  int(math.ceil((counts[cid] - 1) * ratio)) + 1)
    print()
    print(f"  converged in {it+1} iterations "
          f"(counts raised until every cell meets its own cap)")

    print()
    print("=" * 74)
    print("FREE CLASS COUNTS")
    print("=" * 74)
    print(f"  {'class':>5} {'dir':>4} {'was':>6} {'now':>6} {'change':>8}   driving connector")
    for cid in sorted(detail):
        drv = max(detail[cid], key=lambda t: t[4])
        print(f"  {cid:>5} {drv[1]:>4} {counts0[cid]:>6} {counts[cid]:>6} "
              f"{counts[cid]/counts0[cid]:7.2f}x   {drv[0]} "
              f"(r={drv[2]:.1f}D, target d+{drv[3]:.1f})")
    for cid in sorted(m.locked):
        print(f"  {cid:>5} {'--':>4} {counts0[cid]:>6} {counts[cid]:>6} "
              f"{'LOCKED':>8}")

    # ------------------------------------------------------- evaluate
    print()
    print("=" * 74)
    print("RESULT")
    print("=" * 74)
    for lbl, cc in (("before", counts0), ("after", counts)):
        vals = S.initial(cc, q=-2.0)
        rows = S.evaluate(cc, vals)
        cj = worst_ratio(rows, col)
        orth = S.orthogonality(rows)[0]
        pts = 0
        for dn, d in m.doms.items():
            e = d["edges"]
            ci = m.class_of[e[0]["cons"][0]["con"]]
            cj = m.class_of[e[1]["cons"][0]["con"]]
            pts += cc[ci] * cc[cj]
        dmax = max(r["dmax"] for r in rows.values()) / dm.LV
        # FST check: is any cell coarser than the eta cap?
        worst_fst = max(r["dmax"] for r in rows.values()) / dm.D_PHYS / fst_D
        print(f"  {lbl:<7} points {pts/1e6:6.3f} M   grid-line jump {cj:6.4f}   "
              f"orth {orth[0]*100:5.2f}%   "
              f"growth {max(r['growth'] for r in rows.values()):6.4f}   "
              f"max d+ {dmax:5.2f}   FST {worst_fst:4.2f}x")

    vals = S.initial(counts, q=-2.0)
    rows = S.evaluate(counts, vals)
    print()
    print("  coarsest cells after (vs the FST cap):")
    worst = sorted(m.cons, key=lambda nm: -rows[nm]["dmax"])[:6]
    for nm in worst:
        r = rows[nm]
        print(f"    {nm:<24} d+ {r['dmax']/dm.LV:5.2f}   "
              f"{r['dmax']/dm.D_PHYS/fst_D:5.2f} x FST cap   "
              f"{'OK' if r['dmax']/dm.D_PHYS <= fst_D else 'OVER FST CAP'}")

    if a.write:
        meta, entries = build_export(m, S, counts, rows, col)
        export_dims.write_json(meta, entries)
        export_dims.write_tcl(meta, entries)
        print()
        print("  wrote dims_out.json and dims_out.tcl")
        print("  next: run pointwise/apply_dims_dry.glf")
    else:
        print()
        print("  (report only -- pass --write to update dims_out.*)")
    return 0


def collinear_pairs(m, deg=155.0):
    """Split node pairs into same-grid-line and perpendicular.

    Only the collinear ones are spacing jumps. A perpendicular pair at a
    corner compares a Dx cell with a Dy cell, which is aspect ratio, and
    with Dx+<=10 against Dy+<=5 that ratio SHOULD be about 2.
    """
    tang = {}
    for nm, c in m.cons.items():
        x = np.array(c["xyz"])
        for e, v in (("begin", x[1] - x[0]), ("end", x[-2] - x[-1])):
            tang[(nm, e)] = v / (np.linalg.norm(v) or 1)
    col, perp = [], []
    for nid, items in m.nodes.items():
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a = (items[i][0], items[i][1])
                b = (items[j][0], items[j][1])
                ang = math.degrees(math.acos(
                    max(-1.0, min(1.0, float(np.dot(tang[a], tang[b]))))))
                (col if ang > deg else perp).append((a, b, ang))
    return col, perp


def worst_ratio(rows, sel):
    w = 0.0
    for a, b, _ in sel:
        sa = rows[a[0]]["act_b" if a[1] == "begin" else "act_e"]
        sb = rows[b[0]]["act_b" if b[1] == "begin" else "act_e"]
        if sa > 0 and sb > 0:
            w = max(w, sa / sb, sb / sa)
    return w


def build_export(m, S, counts, rows, col):
    import datetime
    entries = []
    for nm in sorted(m.cons):
        r = rows[nm]
        cid = m.class_of[nm]
        entries.append(dict(
            connector=nm, class_id=cid, locked=cid in m.locked,
            dimension=r["n"], distribution="Tanh",
            begin_spacing=r["req_b"], end_spacing=r["req_e"],
            slot_begin=S.slot_class[(nm, "begin")],
            slot_end=S.slot_class[(nm, "end")],
            length=r["L"], predicted_growth=r["growth"],
            predicted_dmin=r["dmin"], predicted_dmax=r["dmax"]))
    meta = dict(
        written=datetime.datetime.now().isoformat(timespec="seconds"),
        spacing_source="dimension_ij.py, slot model "
                       "(orthogonality + collinear), clustered + FST floor",
        n_connectors=len(entries), n_classes=len(m.classes),
        n_nodes=len(m.nodes), lv=dm.LV, lv_over_D=dm.LV_OVER_D, D=dm.D_PHYS,
        worst_gridline_jump=worst_ratio(rows, col),
        n_collinear_pairs=len(col),
        worst_orthogonality_err=S.orthogonality(rows)[0][0],
        worst_growth=max(r["growth"] for r in rows.values()),
        max_dplus=max(r["dmax"] for r in rows.values()) / dm.LV,
        counts_per_class={str(i): counts[i] for i in range(len(counts))},
        note="begin/end spacing are ACTUAL first/last cell sizes in metres")
    return meta, entries


if __name__ == "__main__":
    sys.exit(main())
