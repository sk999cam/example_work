#!/usr/bin/env python3
"""Exact outline of the fluid region in the centre plane y = 0, from the grid (presentation/pictures W4).

The hole walls (wall_below faces of the hole blocks, k >= ktip), the reservoir face (last k of the hole
blocks) and the plate (last k of the other blocks) are cut with y = 0 and chained end to end into one
polyline (x, z) in metres, from upstream to downstream. Pictures clip the sampled raster to the polygon
(fluid_polygon) and draw the polyline as a thin line, so the hole walls are straight vector edges instead of
a pixel staircase; the field values are not changed.

    python3 plane_outline.py RUN_DIR [OUT.npy]     # writes RUN_DIR/cl_outline.npy by default

outline(run) reads the cached file if it is there, else builds it (grids are read through memmap, only the
index box of the cells crossing y = 0 of each block).
"""
import json
import os
import sys

import numpy as np


def box_y0(g):
    """Index box (k, j, i) of the cells that straddle y = 0, padded by one cell; None if none."""
    y = g[..., 1]
    corners = [y[a:y.shape[0] - 1 + a, b:y.shape[1] - 1 + b, c:y.shape[2] - 1 + c]
               for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    cut = (np.minimum.reduce(corners) <= 0) & (np.maximum.reduce(corners) >= 0)
    if not cut.any():
        return None
    idx = np.nonzero(cut)
    return [(max(int(i.min()) - 1, 0), min(int(i.max()) + 3, n)) for i, n in zip(idx, g.shape[:3])]


def face_curve(g, axis, side):
    """Cut of one face (axis 0 = k, 1 = j, 2 = i; side 0 / -1) of a sub-block with y = 0: (n, 2) x, z or None."""
    idx = [slice(None)] * 3
    idx[axis] = side
    G = g[tuple(idx)]
    y = G[..., 1]
    best = None
    for ax in (1, 0):            # crossings on edges along ax, one point per index of the other axis
        ya = np.moveaxis(y, ax, -1)
        Ga = np.moveaxis(G, ax, -2)
        cross = (ya[:, :-1] * ya[:, 1:] <= 0) & ~((ya[:, :-1] == 0) & (ya[:, 1:] == 0))
        rows = np.nonzero(cross.any(axis=1))[0]
        if best is None or len(rows) > len(best[0]):
            first = cross[rows].argmax(axis=1)
            y0, y1 = ya[rows, first], ya[rows, first + 1]
            t = np.where(y1 != y0, -y0 / np.where(y1 != y0, y1 - y0, 1), 0.0)
            P = Ga[rows, first] * (1 - t)[:, None] + Ga[rows, first + 1] * t[:, None]
            best = (rows, P[:, [0, 2]])
    return best[1] if len(best[0]) > 1 else None


def wall_curves(run):
    info = json.load(open(os.path.join(run, 'case_info.json')))
    ktip = min(b['nk'] for b in info['blocks'] if not b['hole']) - 1
    out = []
    for b in info['blocks']:
        nk, nj, ni = b['nk'], b['nj'], b['ni']
        gm = np.memmap(os.path.join(run, f"grid_{b['n']}"), '<f8', 'r', shape=(nk, nj, ni, 3))
        box = box_y0(gm)
        if box is None:
            continue
        (k0, k1), (j0, j1), (i0, i1) = box
        g = np.asarray(gm[k0:k1, j0:j1, i0:i1])
        if k1 == nk:                                  # reservoir (hole) / plate (others)
            c = face_curve(g, 0, -1)
            if c is not None:
                out.append(c)
        if not b['hole']:
            continue
        gs = g[max(ktip - k0, 0):]
        for fc, (ax, full, lim) in dict(im=(2, i0 == 0, 0), ip=(2, i1 == ni, -1),
                                        jm=(1, j0 == 0, 0), jp=(1, j1 == nj, -1)).items():
            e = b['faces'][fc]
            if isinstance(e, dict) and e.get('wall_below') and full:
                c = face_curve(gs, ax, lim)
                if c is not None:
                    out.append(c)
    return out


def chain(curves, tol=1e-6):
    """Join the polylines end to end into one, starting at the smallest-x end."""
    pl = [c.copy() for c in curves if len(c) > 1]
    start = min(range(len(pl)), key=lambda i: min(pl[i][0][0], pl[i][-1][0]))
    p = pl.pop(start)
    if p[-1][0] < p[0][0]:
        p = p[::-1]
    out, cur = [p], p[-1]
    while pl:
        d = [min(np.hypot(*(q[0] - cur)), np.hypot(*(q[-1] - cur))) for q in pl]
        i = int(np.argmin(d))
        if d[i] > tol:
            break
        q = pl.pop(i)
        if np.hypot(*(q[0] - cur)) > np.hypot(*(q[-1] - cur)):
            q = q[::-1]
        out.append(q[1:])
        cur = q[-1]
    return np.concatenate(out)


def outline(run, path=None):
    """(n, 2) chained outline x, z in metres, cached in RUN_DIR/cl_outline.npy."""
    path = path or os.path.join(run, 'cl_outline.npy')
    if os.path.exists(path):
        return np.load(path)
    P = chain(wall_curves(run))
    np.save(path, P)
    return P


def fluid_polygon(P, x0, x1, top):
    """Closed polygon of the fluid region: the outline, extended past the view in x and closed over the top."""
    P = np.vstack([[min(P[0, 0], x0) - 1.0, P[0, 1]], P, [max(P[-1, 0], x1) + 1.0, P[-1, 1]]])
    return np.vstack([P, [P[-1, 0], top], [P[0, 0], top]])


def solid_polygon(P, x0, x1, bottom):
    """Closed polygon of the solid below the outline (plate and hole walls), to draw over the field: a filled
    patch is anti-aliased by Agg, a clip path is not."""
    P = np.vstack([[min(P[0, 0], x0) - 1.0, P[0, 1]], P, [max(P[-1, 0], x1) + 1.0, P[-1, 1]]])
    return np.vstack([P, [P[-1, 0], bottom], [P[0, 0], bottom]])


if __name__ == '__main__':
    run = sys.argv[1]
    P = outline(run, sys.argv[2] if len(sys.argv) > 2 else None)
    D = 7.75e-3
    print(f'{len(P)} points, x/D {P[:, 0].min() / D:.3f}..{P[:, 0].max() / D:.3f}, '
          f'z/D {P[:, 1].min() / D:.3f}..{P[:, 1].max() / D:.3f}')
