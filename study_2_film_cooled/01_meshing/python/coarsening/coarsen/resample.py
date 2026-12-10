"""Fractional-index resampling with fixed-weight stencils (plan 3.2).

Each class has one array xi of fractional fine indices (canonical
direction, 0-based within the segment). A stencil turns xi into rows of
(indices, weights) that depend only on xi. Reversed members use the
mirrored indices with the *same* weights in the *same* order, so both sides
of an interface do identical floating-point operations on identical fine
data. The passes over a block's three axes run in an order keyed by class
id, and resample() checks every interface sees the same in-face order, so
shared faces come out bit-identical.

Coordinate arrays are in CGNS/HDF5 storage order (nk, nj, ni): direction d
is numpy axis 2 - d.
"""
import numpy as np

from . import distrib
from .topology import Segment


# ---------------------------------------------------------------- stencils
def stencil(xi, n, order="linear"):
    """Rows of (idx, w) for positions xi in [0, n-1]. Integer xi -> one-hot."""
    xi = np.asarray(xi, float)
    M = len(xi)
    if order == "cubic" and n >= 4:
        S = 4
        base = np.clip(np.floor(xi).astype(int) - 1, 0, n - 4)
        t = xi - base
        w = np.stack([-(t - 1) * (t - 2) * (t - 3) / 6, t * (t - 2) * (t - 3) / 2,
                      -t * (t - 1) * (t - 3) / 2, t * (t - 1) * (t - 2) / 6], axis=1)
        idx = base[:, None] + np.arange(4)[None, :]
    elif order in ("linear", "cubic"):
        S = 2
        i0 = np.clip(np.floor(xi).astype(int), 0, n - 2)
        t = xi - i0
        w = np.stack([1.0 - t, t], axis=1)
        idx = np.stack([i0, i0 + 1], axis=1)
    else:
        raise ValueError(f"unknown order {order!r}")
    exact = xi == np.round(xi)
    idx[exact] = np.round(xi[exact]).astype(int)[:, None]
    w[exact] = 0.0
    w[exact, 0] = 1.0
    assert idx.shape == (M, S)
    return idx, w


# ---------------------------------------------------------- reference line
def _lines(mesh, seg, max_lines):
    """(nlines, n, 3) lines along seg, strided over the other two axes."""
    X = mesh[seg.zone]
    ax = 2 - seg.d
    shape = X[0].shape
    sl = []
    for a in range(3):
        if a == ax:
            sl.append(slice(seg.a - 1, seg.b))
        else:
            step = max(1, (shape[a] - 1) // (max_lines - 1))
            sl.append(slice(0, shape[a], step))
    P = np.stack([np.asarray(c[tuple(sl)]) for c in X], axis=-1)
    P = np.moveaxis(P, ax, -2)
    return P.reshape(-1, seg.n, 3)


def ref_arclength(cl, mesh, max_lines=48):
    """Mean cumulative arc length over the class's lines, canonical direction.

    Returns (S, info): S (n,) with S[0] = 0, and the spread of line lengths
    and end spacings across members.
    """
    cums = []
    for m in cl.members:
        P = _lines(mesh, m.seg, max_lines)
        ds = np.linalg.norm(np.diff(P, axis=1), axis=2)
        if m.reversed:
            ds = ds[:, ::-1]
        cums.append(np.concatenate([np.zeros((len(ds), 1)), np.cumsum(ds, axis=1)], axis=1))
    C = np.concatenate(cums)
    S = C.mean(axis=0)
    L = C[:, -1]
    d0, d1 = C[:, 1] - C[:, 0], C[:, -1] - C[:, -2]
    info = dict(nlines=len(C), L=S[-1], Lmin=L.min(), Lmax=L.max(),
                d0=(d0.min(), d0.max()), d1=(d1.min(), d1.max()))
    return S, info


def class_xi(cl, spec, N_new, mesh=None, ref=None):
    """Fractional fine indices (canonical) for a class, and a report dict.

    ref: optional precomputed ref_arclength(cl, mesh) result.
    """
    n = cl.n
    if N_new < 2 or (N_new < 3 and n > 2):
        raise ValueError(f"class {cl.id}: N_new={N_new} too small")
    if spec.get("mode", "preserve") == "preserve":
        xi = np.linspace(0.0, n - 1, N_new)
        info = {}
    else:
        S, info = ref if ref is not None else ref_arclength(cl, mesh)
        info = dict(info)
        # `length`: keep only the first `length` m from the lo end (truncation)
        L = float(spec.get("length", S[-1]))
        if not 0.0 < L <= S[-1]:
            raise ValueError(f"class {cl.id}: length {L:g} outside (0, {S[-1]:g}]")
        s = distrib.make(spec, N_new, L)
        xi = np.interp(s, S, np.arange(n, dtype=float))
        info["s"] = s
    xi[0] = 0.0
    if "length" not in spec:
        xi[-1] = n - 1
    if np.any(np.diff(xi) <= 0):
        raise ValueError(f"class {cl.id}: xi not strictly increasing")
    return xi, info


# ------------------------------------------------------------ axis assembly
def build(zones, cls, bp, xi, order="linear"):
    """Per-zone, per-direction stencils and the old->new breakpoint map.

    xi: {class id: canonical xi array}. Returns (axes, newbp, pass_order)
    with axes[zone][d] = (idx, w), newbp[zone][d] = {old bp: new index}
    (both 1-based), pass_order[zone] = directions in pass order.
    """
    where = {m.seg: (c, m.reversed) for c in cls for m in c.members}
    canon = {c.id: stencil(xi[c.id], c.n, order) for c in cls}
    axes, newbp, porder = {}, {}, {}
    for zn, z in zones.items():
        axes[zn], newbp[zn], keys = [], [], []
        for d in range(3):
            pts = bp[zn][d]
            rows_i, rows_w, nb, key = [], [], {pts[0]: 1}, []
            for a, b in zip(pts[:-1], pts[1:]):
                c, rev = where[Segment(zn, d, a, b)]
                key.append(c.id)
                ci, cw = canon[c.id]
                if rev:
                    ii, ww = (b - 1) - ci[::-1], cw[::-1]
                else:
                    ii, ww = (a - 1) + ci, cw
                if rows_i:
                    ii, ww = ii[1:], ww[1:]
                rows_i.append(ii)
                rows_w.append(ww)
                nb[b] = sum(len(r) for r in rows_i)
            axes[zn].append((np.concatenate(rows_i), np.concatenate(rows_w)))
            newbp[zn].append(nb)
            keys.append((min(key), d))
        porder[zn] = [d for _, d in sorted(keys)]
    _check_pass_order(zones, porder)
    return axes, newbp, porder


def _check_pass_order(zones, porder):
    for zn, z in zones.items():
        for c in z.conns:
            n = c.normal
            d1, d2 = [d for d in range(3) if d != n]
            first = porder[zn].index(d1) < porder[zn].index(d2)
            e1, e2 = abs(c.transform[d1]) - 1, abs(c.transform[d2]) - 1
            if first != (porder[c.donor].index(e1) < porder[c.donor].index(e2)):
                raise ValueError(f"pass order differs across {zn} -> {c.donor}; "
                                 "faces would not be bit-identical")


# ---------------------------------------------------------------- resample
def apply_pass(X, ax, idx, w):
    shape = [1, 1, 1]
    shape[ax] = len(idx)
    out = w[:, 0].reshape(shape) * np.take(X, idx[:, 0], axis=ax)
    for s in range(1, idx.shape[1]):
        out = out + w[:, s].reshape(shape) * np.take(X, idx[:, s], axis=ax)
    return out


def resample_zone(coords, axes_z, porder_z):
    """coords: 3 arrays (or h5py datasets) in storage order. Returns 3 arrays."""
    out = []
    for c in coords:
        X = np.asarray(c[...], dtype=np.float64)
        for d in porder_z:
            idx, w = axes_z[d]
            X = apply_pass(X, 2 - d, idx, w)
        out.append(X)
    return out
