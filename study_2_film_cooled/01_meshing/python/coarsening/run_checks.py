"""Phase 5: full check report on a CGNS mesh.

usage: python run_checks.py FILE --tag NAME [--zones Z1,Z2,...]
Writes data/checks_NAME.txt and data/checks_NAME.json (next to python/).
Hole blocks are split into k-regions at their k breakpoints.
"""
import argparse
import json
import os
import time

import h5py

from coarsen import checks
from coarsen.cgnsio import read_topology
from coarsen.topology import breakpoints

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--zones", default="")
    a = ap.parse_args()

    zones = read_topology(a.file)
    bp = breakpoints(zones)
    if a.zones:
        keep = a.zones.split(",")
        zones = {k: v for k, v in zones.items() if k in keep}
    f = h5py.File(a.file, "r")
    mesh = {zn: [f[f"Base/{zn}/GridCoordinates/Coordinate{c}/ data"] for c in "XYZ"]
            for zn in zones}
    lines, t0 = [], time.time()

    def out(s=""):
        print(s, flush=True)
        lines.append(s)

    out(f"checks: {a.file}")
    tot = checks.totals(zones)
    out(f"totals: {tot['blocks']} blocks, {tot['points']:,} points, {tot['cells']:,} cells, "
        f"STAR-CCM+ memory ~{tot['mem_gb'][0]:.0f}-{tot['mem_gb'][1]:.0f} GB")

    worst, rows = float("nan"), []
    if not a.zones:          # a subset has dangling connections
        worst, rows = checks.interface_mismatch(zones, mesh)
        nz = sum(r[4] == 0.0 for r in rows)
        out(f"interface match: {len(rows)} patches, {nz} bit-identical, worst {worst:.3e} m")

    out("\nwall first-cell edge length (um): family  zone  bc  min  mean  max")
    ws = checks.wall_spacing(zones, mesh)
    for fam, rs in ws.items():
        for zn, bn, mn, me, mx in rs:
            out(f"  {fam:12s} {zn:10s} {bn:18s} {mn*1e6:8.2f} {me*1e6:8.2f} {mx*1e6:8.2f}")

    out(f"\nquality per block / k-region  [{time.time()-t0:.0f}s]")
    hdr = (f"  {'zone':10s} {'k-range':>9s} {'cells':>11s} {'amin':>6s} {'amax':>6s} "
           f"{'skew mx':>7s} {'skew av':>7s} {'AR max':>8s} {'sJ min':>7s} {'neg':>4s} "
           f"{'gr i':>5s} {'gr j':>5s} {'gr k':>5s}")
    out(hdr)
    kreg = {zn: bp[zn][2] for zn in zones if len(bp[zn][2]) > 2}

    def prog(zn, ka, kb, r):
        out(f"  {zn:10s} {f'{ka}-{kb}':>9s} {r['cells']:>11,d} {r['amin']:6.1f} {r['amax']:6.1f} "
            f"{r['skew_max']:7.3f} {r['skew_mean']:7.3f} {r['ar_max']:8.1f} {r['sj_min']:7.3f} "
            f"{r['nneg']:>4d} {r['growth'][0]:5.2f} {r['growth'][1]:5.2f} {r['growth'][2]:5.2f}"
            f"   [{time.time()-t0:.0f}s]")

    q = checks.quality(zones, mesh, kreg, progress=prog)
    nneg = sum(r["nneg"] for r in q.values())
    out(f"\nnegative/zero Jacobian cells: {nneg}")
    out(f"done in {time.time()-t0:.0f}s")

    base = os.path.join(DATA, f"checks_{a.tag}")
    with open(base + ".txt", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(base + ".json", "w") as fh:
        json.dump(dict(totals=tot, interface=dict(worst=worst, rows=rows),
                       wall_spacing=ws,
                       quality={f"{k[0]}|{k[1]}-{k[2]}": v for k, v in q.items()}),
                  fh, indent=1)


if __name__ == "__main__":
    main()
