"""Read CGNS/HDF5 structured topology into coarsen.topology objects.

Layout confirmed on stage9_export.cgns (Phase 2): zone size is (3, 3) with
rows (vertex, cell, rind) and columns (i, j, k); coordinate arrays are
stored (nk, nj, ni); PointRange is [[begin i,j,k], [end i,j,k]].
"""
import h5py
import numpy as np

from .topology import BC, Conn, Zone


def _label(g):
    return g.attrs.get("label", b"").decode().strip("\x00")


def _data(g):
    return g[" data"][()] if " data" in g else None


def _text(g):
    d = _data(g)
    return "" if d is None else bytes(d.astype(np.uint8)).decode().strip("\x00 ")


def _children(g, lab):
    return [(k, g[k]) for k in g if isinstance(g[k], h5py.Group) and _label(g[k]) == lab]


def _range(g):
    lo, hi = _data(g).tolist()
    return tuple(int(x) for x in lo), tuple(int(x) for x in hi)


def read_topology(path, base="Base"):
    with h5py.File(path, "r") as f:
        b = f[base]
        famtype = {}
        for fn, fg in _children(b, "Family_t"):
            fb = _children(fg, "FamilyBC_t")
            famtype[fn] = _text(fb[0][1]) if fb else ""
        zones = {}
        for zn, z in _children(b, "Zone_t"):
            dims = tuple(int(x) for x in _data(z)[0])
            zone = Zone(zn, dims)
            for cn, c in _children(z["ZoneBC"], "BC_t") if "ZoneBC" in z else []:
                fam = _text(c["FamilyName"]) if "FamilyName" in c else ""
                t = _text(c)
                if t == "FamilySpecified":
                    t = famtype.get(fam, t)
                zone.bcs.append(BC(cn, *_range(c["PointRange"]), family=fam, bctype=t))
            zgc = z["ZoneGridConnectivity"] if "ZoneGridConnectivity" in z else None
            for cn, c in _children(zgc, "GridConnectivity1to1_t") if zgc else []:
                lo, hi = _range(c["PointRange"])
                dlo, dhi = _range(c["PointRangeDonor"])
                tr = tuple(int(x) for x in _data(c["Transform"]))
                zone.conns.append(Conn(cn, lo, hi, donor=_text(c), dlo=dlo, dhi=dhi,
                                       transform=tr))
            zones[zn] = zone
    return zones
