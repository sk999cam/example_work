#!/usr/bin/env python3
"""Actual end spacings of every class member in a CGNS mesh (all lines on a few k planes).

    python3 member_ends.py MESH.cgns CONFIG.yaml [k-fraction ...]

The config gives the classes (from its source mesh topology); the mesh must share that
topology (a coarse mesh made from the config, or the source itself).
"""
import os, sys
import h5py, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'coarsning', 'python'))
from coarsen.cgnsio import read_topology      # noqa: E402
from coarsen.topology import classes          # noqa: E402

mesh_path, cfg_path = sys.argv[1], sys.argv[2]
fr = [float(x) for x in sys.argv[3:]] or [0.0, 0.5, 0.99]
zones = read_topology(mesh_path)
cls, bp = classes(zones)
f = h5py.File(mesh_path, 'r')
for c in cls:
    print(f'class {c.id:2d} n {c.n}')
    for m in c.members:
        s = m.seg
        if s.d == 2:
            continue
        X = [f[f'Base/{s.zone}/GridCoordinates/Coordinate{q}/ data'] for q in 'XYZ']
        nk = zones[s.zone].dims[2]
        ks = sorted({min(nk - 1, int(x * (nk - 1))) for x in fr})
        lo, hi, L = [], [], []
        for k in ks:
            P = np.stack([np.asarray(q[k]) for q in X], -1)    # (nj, ni, 3)
            P = P[:, s.a - 1:s.b] if s.d == 0 else np.swapaxes(P[s.a - 1:s.b], 0, 1)
            ds = np.linalg.norm(np.diff(P, axis=1), axis=-1)    # (lines, n-1)
            if m.reversed:
                ds = ds[:, ::-1]
            lo.append(ds[:, 0]); hi.append(ds[:, -1]); L.append(ds.sum(1))
        lo, hi, L = (np.concatenate(v) * 1e6 for v in (lo, hi, L))
        print(f'   {s.zone:<11}{"ijk"[s.d]} {"rev" if m.reversed else "   "}  L {L.min()/1e3:6.2f}-{L.max()/1e3:6.2f} mm'
              f'   lo {lo.min():6.1f}-{lo.max():6.1f}   hi {hi.min():6.1f}-{hi.max():6.1f} um')
