"""Shared state for the planner CLI and the GUI: topology, classes,
cached reference lines, and the evaluation of a config."""
import os

import h5py
import numpy as np

from . import config as C
from .cgnsio import read_topology
from .resample import class_xi, ref_arclength
from .topology import classes

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")


class Session:
    def __init__(self, cfg):
        self.cfg = cfg
        self.src = C.source_path(cfg)
        self.zones = read_topology(self.src)
        self.cls, self.bp = classes(self.zones)
        self.h5 = h5py.File(self.src, "r")
        self.mesh = {zn: [self.h5[f"Base/{zn}/GridCoordinates/Coordinate{c}/ data"]
                          for c in "XYZ"] for zn in self.zones}
        self.refs = self._refs()

    def _refs(self):
        """Reference lines per class, cached in data/refs_<source>.npz."""
        tag = os.path.splitext(os.path.basename(self.src))[0]
        path = os.path.join(DATA, f"refs_{tag}.npz")
        keys = [C.seg_key(c.members[0].seg) for c in self.cls]
        if os.path.exists(path) and os.path.getmtime(path) > os.path.getmtime(self.src):
            z = np.load(path, allow_pickle=True)
            if list(z["keys"]) == keys:
                return {c.id: (z[f"S{c.id}"], z["info"][c.id]) for c in self.cls}
        refs = {c.id: ref_arclength(c, self.mesh) for c in self.cls}
        np.savez(path, keys=np.array(keys), info=np.array([refs[c.id][1] for c in self.cls]),
                 **{f"S{c.id}": refs[c.id][0] for c in self.cls})
        return refs

    def evaluate(self):
        """Resolve the config and compute xi, per-class stats and totals."""
        res, names = C.resolve(self.cfg, self.cls)
        out = {}
        for c in self.cls:
            N, spec = res[c.id]
            S = self.refs[c.id][0]
            row = dict(id=c.id, name=names[c.id], type=C.class_type(c), n_old=c.n, N=N,
                       spec=spec, wall=c.wall, members=len(c.members), L=S[-1])
            try:
                xi, _ = class_xi(c, spec, N, ref=self.refs[c.id])
                # physical positions on the reference line (linear in fine index)
                s = np.interp(xi, np.arange(c.n), S)
                ds = np.diff(s)
                row.update(xi=xi, s=s, d_lo=ds[0], d_hi=ds[-1], d_max=ds.max(),
                           growth=float(np.max(np.maximum(ds[1:] / ds[:-1], ds[:-1] / ds[1:])))
                           if len(ds) > 1 else 1.0, error=None)
            except ValueError as e:
                row.update(error=str(e))
            out[c.id] = row
        counts = {i: r["N"] for i, r in out.items()}
        dims = C.new_dims(self.zones, self.cls, self.bp, counts)
        pts, cells = C.totals(dims)
        return out, dims, dict(points=pts, cells=cells, mem=(cells * 1e-6, cells * 1.5e-6))
