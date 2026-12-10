"""Read-only CGNS/HDF5 inspector (Phase 2).

usage: python inspect_cgns.py FILE [--tree DEPTH]
"""
import argparse
import sys

import h5py
import numpy as np


def label(g):
    return g.attrs.get("label", b"").decode().strip("\x00")


def data(g):
    if " data" not in g:
        return None
    return g[" data"][()]


def text(g):
    d = data(g)
    return "" if d is None else bytes(d.astype(np.uint8)).decode().strip("\x00 ")


def children(g, lab):
    return [(k, g[k]) for k in g if isinstance(g[k], h5py.Group) and label(g[k]) == lab]


def tree(g, depth, indent=0):
    if indent > depth:
        return
    for k in g:
        if isinstance(g[k], h5py.Group):
            c = g[k]
            d = c.get(" data")
            shp = "" if d is None else f" {d.dtype}{d.shape}"
            print("  " * indent + f"{k}  [{label(c)}]{shp}")
            tree(c, depth, indent + 1)


def rng(g):
    # CGNS PointRange stored Fortran order; h5py shows (2, 3): rows begin/end
    return data(g).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--tree", type=int, default=-1)
    a = ap.parse_args()
    f = h5py.File(a.file, "r")
    if a.tree >= 0:
        tree(f, a.tree)
        return
    for bname, base in children(f, "CGNSBase_t"):
        print(f"Base {bname}: cell/phys dim {data(base).tolist()}")
        fams = children(base, "Family_t")
        for fn, fg in fams:
            bcs = children(fg, "FamilyBC_t")
            t = text(bcs[0][1]) if bcs else "-"
            print(f"  Family {fn}: {t}")
        zones = children(base, "Zone_t")
        tot = 0
        for zn, z in zones:
            size = data(z)
            gc = z["GridCoordinates"]
            cx = gc["CoordinateX"][" data"]
            npts = int(np.prod(size[0] if size.shape[0] == 3 else size[:, 0]))
            tot += npts
            print(f"\nZone {zn}  type={text(z['ZoneType'])}  size(h5)={size.tolist()}  "
                  f"X{cx.shape} {cx.dtype}  npts={npts:,}")
            for cn, c in children(z.get("ZoneBC", z), "BC_t"):
                fam = text(c["FamilyName"]) if "FamilyName" in c else "-"
                print(f"  BC  {cn:12s} {text(c):14s} fam={fam:14s} PR={rng(c['PointRange'])}")
            for cn, c in children(z.get("ZoneGridConnectivity", z), "GridConnectivity1to1_t"):
                print(f"  1to1 {cn:18s} donor={text(c):14s} PR={rng(c['PointRange'])} "
                      f"PRD={rng(c['PointRangeDonor'])} T={data(c['Transform']).tolist()}")
            other = children(z.get("ZoneGridConnectivity", z), "GridConnectivity_t")
            if other:
                print(f"  !! {len(other)} non-1to1 GridConnectivity nodes")
        print(f"\n{len(zones)} zones, {tot:,} points")


if __name__ == "__main__":
    sys.exit(main())
