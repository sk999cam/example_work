"""Phase 8: build the coarse mesh from a config, and write CGNS / PLOT3D.

CGNS output is clone-and-modify (plan 3.8): the source HDF5 tree is copied
node by node in creation order, with its attributes and link-creation-order
tracking, except that
  - zone size arrays get the new vertex and cell counts,
  - GridCoordinates data arrays are replaced by the coarse coordinates,
  - PointRange / PointRangeDonor are mapped through the breakpoint map,
  - family names are renamed (node names and FamilyName strings).
"""
import time

import h5py
import numpy as np

from .resample import build, class_xi, resample_zone
from .topology import BC, Conn, Zone


# ------------------------------------------------------------------ build
def coarse_topology(zones, newbp, dims):
    """New Zone objects with patch ranges mapped old -> new."""
    def m(zn, p):
        return tuple(newbp[zn][d][p[d]] for d in range(3))

    out = {}
    for zn, z in zones.items():
        nz = Zone(zn, dims[zn])
        nz.bcs = [BC(b.name, m(zn, b.lo), m(zn, b.hi), family=b.family, bctype=b.bctype)
                  for b in z.bcs]
        nz.conns = [Conn(c.name, m(zn, c.lo), m(zn, c.hi), donor=c.donor,
                         dlo=m(c.donor, c.dlo), dhi=m(c.donor, c.dhi), transform=c.transform)
                    for c in z.conns]
        out[zn] = nz
    return out


def build_coarse(sess, progress=print):
    """Resample every zone. Returns (coarse mesh, coarse zones, newbp)."""
    rows, _, _ = sess.evaluate()
    bad = {i: r["error"] for i, r in rows.items() if r["error"]}
    if bad:
        raise ValueError(f"config has errors: {bad}")
    xi = {i: r["xi"] for i, r in rows.items()}
    axes, newbp, porder = build(sess.zones, sess.cls, sess.bp, xi, sess.cfg["order"])
    dims = {zn: tuple(len(axes[zn][d][0]) for d in range(3)) for zn in sess.zones}
    coarse, t0 = {}, time.time()
    for n, zn in enumerate(sess.zones, 1):
        coarse[zn] = resample_zone(sess.mesh[zn], axes[zn], porder[zn])
        progress(f"  [{n:2d}/{len(sess.zones)}] {zn:10s} {sess.zones[zn].dims} -> {dims[zn]}"
                 f"   {time.time() - t0:5.1f}s")
    return coarse, coarse_topology(sess.zones, newbp, dims), newbp


# ------------------------------------------------------------ CGNS writer
def _str_data(s):
    return np.frombuffer(s.encode(), dtype=np.int8).copy()


def _attr(g, key):
    return bytes(g.attrs.get(key, b"")).rstrip(b"\0").decode()


def _label(g):
    return _attr(g, "label")


def write_cgns(src, dst, czones, coarse, rename=None):
    """Clone src into dst with the coarse sizes, coordinates and ranges."""
    rename = rename or {}

    def copy_attrs(s, d, newname=None):
        # Keep the source HDF5 type: CGNS name/label/type are fixed-size
        # (33/33/3) null-padded strings. h5py's default writes exact-length
        # strings with no terminator, which STAR-CCM+'s CGNS reader overruns.
        for k in s.attrs:
            sa = s.attrs.get_id(k)
            tid = sa.get_type()
            v = s.attrs[k]
            if k == "name" and newname is not None:
                v = np.bytes_(newname)
            if tid.get_class() == h5py.h5t.STRING:
                arr = np.array(v, dtype=f"S{tid.get_size()}")
            else:
                arr = np.asarray(v, dtype=sa.dtype)
            h5py.h5a.create(d.id, k.encode(), tid, sa.get_space()).write(arr)

    def copy_group(s, d, path):
        for name in s:                                  # creation order
            obj = s[name]
            if isinstance(obj, h5py.Dataset):
                data = obj[()]
                data = _patch_data(s, path, data)
                d.create_dataset(name, data=data, dtype=obj.dtype)
                copy_attrs(obj, d[name])
                continue
            tracked = obj.id.get_create_plist().get_link_creation_order() != 0
            new = rename.get(name, name) if _label(obj) == "Family_t" else name
            g = d.create_group(new, track_order=tracked)
            copy_attrs(obj, g, new if new != name else None)
            copy_group(obj, g, path + [(new, _label(obj))])

    def _patch_data(sgrp, path, data):
        lab = _label(sgrp)
        zone = next((n for n, l in path if l == "Zone_t"), None)
        if lab == "Zone_t":
            ni, nj, nk = czones[zone].dims
            out = np.array(data)
            out[0], out[1] = (ni, nj, nk), (ni - 1, nj - 1, nk - 1)
            return out
        # path[-1] is sgrp itself, path[-2] its parent
        if lab == "DataArray_t" and path[-2][1] == "GridCoordinates_t":
            c = "XYZ".index(_attr(sgrp, "name")[-1])
            return coarse[zone][c]
        if lab == "IndexRange_t":
            owner, olab = path[-2]
            which = "donor" if _attr(sgrp, "name") == "PointRangeDonor" else "own"
            z = czones[zone]
            if olab == "BC_t":
                p = next(b for b in z.bcs if b.name == owner)
                lo, hi = p.lo, p.hi
            elif olab == "GridConnectivity1to1_t":
                p = next(c for c in z.conns if c.name == owner)
                lo, hi = (p.dlo, p.dhi) if which == "donor" else (p.lo, p.hi)
            else:
                raise ValueError(f"IndexRange under {olab} not handled")
            return np.array([lo, hi], dtype=data.dtype)
        if lab in ("FamilyName_t", "Descriptor_t") or \
                (lab == "DataArray_t" and data.dtype == np.int8):
            s = bytes(np.asarray(data).astype(np.uint8)).decode(errors="replace").rstrip("\0 ")
            if s in rename:
                return _str_data(rename[s])
        return data

    with h5py.File(src, "r") as s, h5py.File(dst, "w") as d:
        copy_attrs(s, d)
        copy_group(s, d, [])


# ---------------------------------------------------------- PLOT3D writer
def write_plot3d(path, coarse, order):
    """Multi-block 3D whole grid, Fortran unformatted, double, no iblank."""
    def rec(fh, arr):
        b = np.ascontiguousarray(arr).tobytes()
        n = np.array([len(b)], dtype="<i4").tobytes()
        fh.write(n + b + n)

    with open(path, "wb") as fh:
        rec(fh, np.array([len(order)], dtype="<i4"))
        rec(fh, np.array([coarse[z][0].shape[::-1] for z in order], dtype="<i4"))
        for z in order:
            # storage (nk, nj, ni) is already i-fastest in memory
            rec(fh, np.concatenate([coarse[z][c].astype("<f8").ravel() for c in range(3)]))
