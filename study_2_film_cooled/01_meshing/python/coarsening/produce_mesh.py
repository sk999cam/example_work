"""Phase 8: produce, check, write and re-verify a coarse mesh.

usage: python produce_mesh.py CONFIG.yaml [--tag NAME] [--plot3d] [--no-write]
Writes data/NAME.cgns (and data/NAME.x), data/report_NAME.txt/.json.
Refuses to write if any 1-to-1 interface mismatch is non-zero.
"""
import argparse
import json
import os
import sys
import time

import h5py
import numpy as np

from coarsen import checks
from coarsen import config as C
from coarsen.cgnsio import read_topology
from coarsen.produce import build_coarse, write_cgns, write_plot3d
from coarsen.session import DATA, Session

RENAME = {"plate_walll": "plate_wall", "resivoir_inlet": "reservoir_inlet"}


class Report:
    def __init__(self):
        self.lines, self.data, self.t0 = [], {}, time.time()

    def __call__(self, s=""):
        print(s, flush=True)
        self.lines.append(s)

    def stamp(self):
        return f"[{time.time() - self.t0:.0f}s]"


def run_checks(out, zones, mesh, fine_zones, fine_mesh, cfg, kreg, labels, baseline):
    res = {}
    worst, rows = checks.interface_mismatch(zones, mesh)
    nz = sum(r[4] == 0.0 for r in rows)
    out(f"interface match: {len(rows)} patches, {nz} bit-identical, worst {worst:.3e} m "
        f"{out.stamp()}")
    res["interface_worst"] = worst

    sh, dmax, na, nb = checks.periodic_match(zones, mesh, "periodic_ym", "periodic_yp")
    out(f"periodic: shift {sh.round(6).tolist()} m, {na} vs {nb} pts, "
        f"max NN distance {dmax:.2e} m")
    res["periodic_max"] = dmax

    out("\nwall first-cell edge length vs d1:")
    ws = checks.wall_spacing(zones, mesh)
    res["wall_spacing"] = {}
    for fam, rs in ws.items():
        d1 = cfg["wall_d1"][fam]
        mn, mx = min(r[2] for r in rs), max(r[4] for r in rs)
        me = np.mean([r[3] for r in rs])
        out(f"  {fam:12s} d1 {d1*1e6:6.1f} um: min {mn*1e6:6.1f}  mean {me*1e6:6.1f}  "
            f"max {mx*1e6:6.1f} um   ratio {mn/d1:.2f}-{mx/d1:.2f}")
        res["wall_spacing"][fam] = (d1, mn, me, mx)

    if fine_zones is not None:
        out(f"\nwall fidelity (coarse wall points to fine wall surface) {out.stamp()}")
        wf = checks.wall_fidelity_all(fine_zones, fine_mesh, zones, mesh)
        for fam, zn, bn, n, mx, me in wf:
            if fam != "plate_walll":
                out(f"  {fam:12s} {zn:10s} {bn:18s} {n:7d} pts  max {mx*1e6:8.4f} um  "
                    f"mean {me*1e6:8.4f} um")
        pl = [r for r in wf if r[0] == "plate_walll"]
        out(f"  plate_walll  ({len(pl)} patches)  max {max(r[4] for r in pl)*1e6:8.4f} um")
        res["wall_fidelity_max"] = max(r[4] for r in wf)

    out(f"\nquality (coarse | fine baseline) {out.stamp()}")
    out(f"  {'zone':10s} {'region':>9s} {'cells':>9s} {'amin':>11s} {'skew mx':>11s} "
        f"{'skew av':>11s} {'AR max':>13s} {'sJ min':>11s} {'neg':>4s} {'max growth':>16s}")
    q = checks.quality(zones, mesh, kreg)
    res["quality"] = {}
    for (zn, ka, kb), r in q.items():
        lab = labels[(zn, ka, kb)]
        b = baseline.get(f"{zn}|{lab}", {})
        g = max(r["growth"])
        gb = max(b["growth"]) if b else float("nan")
        out(f"  {zn:10s} {lab:>9s} {r['cells']:>9,d} {r['amin']:5.1f}|{b.get('amin', np.nan):5.1f} "
            f"{r['skew_max']:5.3f}|{b.get('skew_max', np.nan):5.3f} "
            f"{r['skew_mean']:5.3f}|{b.get('skew_mean', np.nan):5.3f} "
            f"{r['ar_max']:6.1f}|{b.get('ar_max', np.nan):6.1f} "
            f"{r['sj_min']:5.3f}|{b.get('sj_min', np.nan):5.3f} {r['nneg']:>4d} "
            f"{g:7.2f}|{gb:7.2f}")
        res["quality"][f"{zn}|{lab}"] = r
    nneg = sum(r["nneg"] for r in q.values())
    out(f"negative/zero Jacobian cells: {nneg}")
    res["nneg"] = nneg
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--tag")
    ap.add_argument("--plot3d", action="store_true")
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    tag = a.tag or os.path.splitext(os.path.basename(a.config))[0]
    ok, _ = produce(C.load(a.config), tag, write=not a.no_write, plot3d=a.plot3d)
    return 0 if ok else 1


def produce(cfg, tag, write=True, plot3d=False, sess=None, out=None):
    """Build, check and (if clean) write data/<tag>.cgns. Returns (ok, results)."""
    out = out or Report()
    sess = sess or Session(cfg)
    sess.cfg = cfg
    out(f"config {tag}  source {sess.src}  order {cfg['order']}")
    out(f"resampling {out.stamp()}")
    coarse, czones, newbp = build_coarse(sess, progress=out)
    tot = checks.totals(czones)
    out(f"\ntotals: {tot['blocks']} blocks, {tot['points']:,} points, {tot['cells']:,} cells, "
        f"STAR-CCM+ ~{tot['mem_gb'][0]:.0f}-{tot['mem_gb'][1]:.0f} GB")

    fine_bp = sess.bp
    kreg, labels = {}, {}
    for zn in czones:
        fk = fine_bp[zn][2]
        ck = [newbp[zn][2][k] for k in fk]
        kreg[zn] = ck
        for (fa, fb), (ca, cb) in zip(zip(fk[:-1], fk[1:]), zip(ck[:-1], ck[1:])):
            labels[(zn, ca, cb)] = f"{fa}-{fb}"
    bpath = os.path.join(DATA, "checks_fine_stage9.json")
    baseline = json.load(open(bpath))["quality"] if os.path.exists(bpath) else {}

    res = run_checks(out, czones, coarse, sess.zones, sess.mesh, cfg, kreg, labels, baseline)
    res["totals"] = tot
    ok = res["interface_worst"] == 0.0 and res["nneg"] == 0
    if not ok:
        out("\n!! interface mismatch or invalid cells: NOT writing the mesh")
    elif write:
        dst = os.path.join(DATA, f"{tag}.cgns")
        out(f"\nwriting {dst} {out.stamp()}")
        write_cgns(sess.src, dst + ".tmp", czones, coarse, rename=RENAME)
        os.replace(dst + ".tmp", dst)
        out(f"  {os.path.getsize(dst)/1e6:.0f} MB {out.stamp()}")

        out("\nre-reading the written file")
        rz = read_topology(dst)
        rf = h5py.File(dst, "r")
        rmesh = {zn: [rf[f"Base/{zn}/GridCoordinates/Coordinate{c}/ data"] for c in "XYZ"]
                 for zn in rz}
        same_topo = all(
            rz[zn].dims == czones[zn].dims
            and [(b.name, b.lo, b.hi, RENAME.get(b.family, b.family)) for b in czones[zn].bcs]
            == [(b.name, b.lo, b.hi, b.family) for b in rz[zn].bcs]
            and [(c.name, c.lo, c.hi, c.dlo, c.dhi, c.transform, c.donor) for c in czones[zn].conns]
            == [(c.name, c.lo, c.hi, c.dlo, c.dhi, c.transform, c.donor) for c in rz[zn].conns]
            for zn in czones) and set(rz) == set(czones)
        same_xyz = all(np.array_equal(rmesh[zn][c][...], coarse[zn][c])
                       for zn in czones for c in range(3))
        fams = sorted(k for k in rf["Base"] if rf[f"Base/{k}"].attrs.get("label") == b"Family_t")
        out(f"  topology identical: {same_topo}; coordinates bit-identical: {same_xyz}")
        out(f"  families: {fams}")
        w2, _ = checks.interface_mismatch(rz, rmesh)
        out(f"  interface match from file: worst {w2:.3e} m")
        res["reread"] = dict(topology=same_topo, coords=same_xyz, interface=w2, families=fams)

        if plot3d:
            p3 = os.path.join(DATA, f"{tag}.x")
            write_plot3d(p3, coarse, list(czones))
            out(f"\nPLOT3D {p3}  {os.path.getsize(p3)/1e6:.0f} MB")
    out(f"\ndone {out.stamp()}")
    with open(os.path.join(DATA, f"report_{tag}.txt"), "w") as fh:
        fh.write("\n".join(out.lines) + "\n")
    with open(os.path.join(DATA, f"report_{tag}.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    return ok, res


if __name__ == "__main__":
    sys.exit(main())
