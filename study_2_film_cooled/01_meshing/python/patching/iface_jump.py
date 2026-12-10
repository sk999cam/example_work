#!/usr/bin/env python3
"""Spacing jumps across block interfaces of a structured CGNS mesh.

For every 1-to-1 connection, and for the periodic pair, compare the first-cell
spacing normal to the face on the two sides, point by point:
    ratio = max(h_a / h_b, h_b / h_a)
A large jump degrades the solution at the interface. Also reports the first-to-second cell growth just inside
each face (a kink in the last cells of a class, e.g. col-dom-5 4.7e-5 -> 3.4e-5).

    python3 iface_jump.py MESH.cgns [--top 30] [--json OUT.json]
    python3 iface_jump.py --config CONFIG.yaml ...   (builds the mesh in memory)

Indices are CGNS 1-based (i, j, k); arrays are stored (nk, nj, ni).
"""
import argparse, json, os, sys

import h5py
import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'coarsning', 'python'))
from coarsen.cgnsio import read_topology  # noqa: E402

D = 7.75e-3


def layers(coords, d, idx, inward, lo, hi):
    """Points on the face plane d = idx and the next two planes inward, over the
    face range lo..hi (1-based, other directions). Returns (3, n_a, n_b, 3) with the
    two in-face axes in increasing i, j, k order."""
    out = []
    for s in range(3):
        sl = [None] * 3
        for e in range(3):
            if e == d:
                sl[e] = slice(idx - 1 + inward * s, idx + inward * s)
            else:
                sl[e] = slice(min(lo[e], hi[e]) - 1, max(lo[e], hi[e]))
        st = (sl[2], sl[1], sl[0])
        P = np.stack([np.asarray(c[st]) for c in coords], axis=-1)   # (nk, nj, ni, 3)
        P = np.squeeze(P, axis=2 - d)
        out.append(P)
    return np.stack(out)


def side(coords, dims, d, idx, lo, hi):
    inward = 1 if idx == 1 else -1
    L = layers(coords, d, idx, inward, lo, hi)
    h1 = np.linalg.norm(L[1] - L[0], axis=-1)
    h2 = np.linalg.norm(L[2] - L[1], axis=-1)
    return L[0], h1, h2


def face_index_grid(lo, hi, d):
    """1-based (i, j, k) of every face point, in the storage order of `layers`."""
    rng = [np.arange(min(lo[e], hi[e]), max(lo[e], hi[e]) + 1) for e in range(3)]
    K, J, I = np.meshgrid(rng[2], rng[1], rng[0], indexing='ij')
    G = np.stack([I, J, K], axis=-1)
    return np.squeeze(G, axis=2 - d)


def analyse(zones, mesh):
    rows, done = [], set()
    for zn, z in zones.items():
        for c in z.conns:
            key = tuple(sorted([(zn, tuple(np.minimum(c.lo, c.hi)), tuple(np.maximum(c.lo, c.hi))),
                               (c.donor, tuple(np.minimum(c.dlo, c.dhi)), tuple(np.maximum(c.dlo, c.dhi)))]))
            if key in done:
                continue
            done.add(key)
            d = c.normal
            Pa, ha, ga = side(mesh[zn], z.dims, d, c.lo[d], c.lo, c.hi)
            G = face_index_grid(c.lo, c.hi, d).reshape(-1, 3)
            dd = abs(c.transform[d]) - 1
            dz = zones[c.donor]
            Pb, hb, gb = side(mesh[c.donor], dz.dims, dd, c.dlo[dd], c.dlo, c.dhi)
            Gb = face_index_grid(c.dlo, c.dhi, dd).reshape(-1, 3)
            # donor index of each zone face point
            di = np.empty_like(G)
            for e in range(3):
                t = c.transform[e]
                di[:, abs(t) - 1] = c.dlo[abs(t) - 1] + np.sign(t) * (G[:, e] - c.lo[e])
            look = {tuple(g): n for n, g in enumerate(Gb)}
            ib = np.array([look[tuple(g)] for g in di])
            pa, pb = Pa.reshape(-1, 3), Pb.reshape(-1, 3)[ib]
            assert np.abs(pa - pb).max() < 1e-9, (zn, c.name)
            ha, hb = ha.reshape(-1), hb.reshape(-1)[ib]
            ga, gb = ga.reshape(-1) / ha, gb.reshape(-1)[ib] / hb
            r = np.maximum(ha / hb, hb / ha)
            a = int(r.argmax())
            rows.append(dict(a=zn, fa='ijk'[d] + ('min' if c.lo[d] == 1 else 'max'), b=c.donor,
                             fb='ijk'[dd] + ('min' if c.dlo[dd] == 1 else 'max'),
                             ratio=float(r.max()), ratio_p99=float(np.percentile(r, 99)),
                             ratio_mean=float(r.mean()),
                             at_xyzD=(pa[a] / D).round(3).tolist(), at_ijk=G[a].tolist(),
                             h_a=float(ha[a]), h_b=float(hb[a]),
                             kink=float(max(np.max(np.maximum(ga, 1 / ga)), np.max(np.maximum(gb, 1 / gb))))))
    return rows


def periodic(zones, mesh, fa='periodic_ym', fb='periodic_yp'):
    P, H = {}, {}
    for fam in (fa, fb):
        pts, hs = [], []
        for zn, z in zones.items():
            for b in z.bcs:
                if b.family == fam:
                    d = b.normal
                    Pf, h, _ = side(mesh[zn], z.dims, d, b.lo[d], b.lo, b.hi)
                    pts.append(Pf.reshape(-1, 3))
                    hs.append(h.reshape(-1))
        P[fam], H[fam] = np.concatenate(pts), np.concatenate(hs)
    shift = P[fb].mean(0) - P[fa].mean(0)
    shift[np.abs(shift) < 1e-6] = 0.0
    dist, ix = cKDTree(P[fb]).query(P[fa] + shift)
    r = np.maximum(H[fa] / H[fb][ix], H[fb][ix] / H[fa])
    a = int(r.argmax())
    return dict(a=fa, fa='', b=fb, fb='', ratio=float(r.max()), ratio_p99=float(np.percentile(r, 99)),
                ratio_mean=float(r.mean()), at_xyzD=(P[fa][a] / D).round(3).tolist(), at_ijk=[],
                h_a=float(H[fa][a]), h_b=float(H[fb][ix[a]]), kink=float('nan'), match=float(dist.max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mesh', nargs='?')
    ap.add_argument('--config')
    ap.add_argument('--top', type=int, default=30)
    ap.add_argument('--json')
    a = ap.parse_args()
    if a.config:
        from coarsen import config as C
        from coarsen.session import Session
        from coarsen.produce import build_coarse
        sess = Session(C.load(a.config))
        coarse, zones, _ = build_coarse(sess, progress=lambda s: None)
        mesh = coarse
        title = a.config
    else:
        zones = read_topology(a.mesh)
        f = h5py.File(a.mesh, 'r')
        mesh = {zn: [f[f'Base/{zn}/GridCoordinates/Coordinate{c}/ data'] for c in 'XYZ'] for zn in zones}
        title = a.mesh
    rows = analyse(zones, mesh)
    try:
        rows.append(periodic(zones, mesh))
    except (KeyError, ValueError):
        pass
    rows.sort(key=lambda r: -r['ratio'])
    print(f'{title}: {len(rows)} interfaces (1-to-1 + periodic)')
    print(f'{"ratio":>6} {"p99":>5} {"mean":>5}  {"zone a":<11}{"face":<5} {"zone b":<12}{"face":<5}'
          f' {"h_a (um)":>9} {"h_b (um)":>9}  {"kink":>5}  at x/D, y/D, z/D')
    for r in rows[:a.top]:
        print(f'{r["ratio"]:6.2f} {r["ratio_p99"]:5.2f} {r["ratio_mean"]:5.2f}  {r["a"]:<11}{r["fa"]:<5} '
              f'{r["b"]:<12}{r["fb"]:<5} {r["h_a"] * 1e6:9.1f} {r["h_b"] * 1e6:9.1f}  {r["kink"]:5.2f}  '
              f'{r["at_xyzD"]}')
    if a.json:
        json.dump(rows, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
