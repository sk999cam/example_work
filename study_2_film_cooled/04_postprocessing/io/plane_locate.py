#!/usr/bin/env python3
"""Plane sampling for the *_p / *_pf scripts without holding the whole case's fields
(speed_up_postprocessing.md, M1-M3): the same numbers as plot_field.Sampler, bit for bit.

plot_field.Sampler.sample(pts) = locate(pts) (corner indices, trilinear weights, found: from the
GRID only) and then (f[cor] * w).sum(axis=1). The old scripts built it from every block's grid AND
fields (C193b: 195 M points; the fields of all blocks in memory at once). Here:
  1. locate() runs once per mesh and plane on the grids alone, with plot_field.Sampler's own
     code (GridSampler only builds its arrays without the duplicate copies), and is cached on
     disk: the k-d tree over all grid points is not rebuilt on every run;
  2. each block worker takes the field values at the corners in its block (corner_values);
  3. assemble() puts them back in the (n, 8) order and sums as Sampler.sample does.

    P = plane('y0', CASE, blocks, -3 * D, 12 * D, -2.5 * D, 3 * D, n=900)   # before the pool
    sp = split(P)                                    # {block n: (pos, loc)}, small, for the workers
    part = take(sp[n], {'k': k, ...})                # in the worker of block n
    F = assemble(P, [parts of all blocks], ['k', ...])                    # {'k': (nz, nx)}
"""
import hashlib, inspect, os

import numpy as np
from scipy.spatial import cKDTree

import block_pool
import plot_field as pf
from block_pool import free

CACHE_VERSION = 1
# peak of the main process while the grid sampler is built and planes located: VmHWM 3.55 GB for
# the 54.4 M points of C50b = 65 B/point (section 7); +15 % -> 75. C193b (195 M): ~14.6 GB.
GRID_BYTES_PER_POINT = 75


class GridSampler(pf.Sampler):
    """plot_field.Sampler on the grids only. xyz is filled block by block into one array and the
    per-block grids are views of it (Sampler concatenates copies); h per block as Sampler does.
    locate() is Sampler's, unchanged."""

    def __init__(self, case, blocks):
        shp = [(b['nk'], b['nj'], b['ni']) for b in blocks]
        self.shape = shp
        self.off = np.cumsum([0] + [int(np.prod(s)) for s in shp])
        self.xyz = np.empty((self.off[-1], 3))
        self.g, h = [], []
        for b, s, o in zip(blocks, shp, self.off):
            g = self.xyz[o:o + int(np.prod(s))].reshape(*s, 3)
            g[...] = np.fromfile(os.path.join(case, f"grid_{b['n']}")).reshape(*s, 3)
            self.g.append(g)
            h.append(pf.spacing(g).ravel())
        self.h = np.concatenate(h)
        del h
        self.f = {}
        self.tree = cKDTree(self.xyz)


class _Rec:
    """Stand-in sampler that records the points plot_field.plane_* asks for."""

    def sample(self, pts, names):
        self.pts = np.asarray(pts, float)
        return {}


def _key(case, blocks, pts):
    h = hashlib.sha1()
    h.update(f'v{CACHE_VERSION}'.encode())
    h.update(inspect.getsource(pf.Sampler).encode())          # a change in locate() invalidates
    h.update(inspect.getsource(pf.spacing).encode())
    for b in blocks:
        st = os.stat(os.path.join(case, f"grid_{b['n']}"))
        h.update(f"{b['n']} {b['nk']} {b['nj']} {b['ni']} {st.st_size} {st.st_mtime_ns}".encode())
    h.update(pts.tobytes())
    return h.hexdigest()[:16]


def plane(kind, case, blocks, *args, cache=None, log=print, **kw):
    """Points, mesh and located corners of plot_field.plane_y0 ('y0') or plane_x ('x') with
    those arguments: dict X, Y (meshgrid as returned there), pts, cor, w, found. The points are
    plot_field's own (a recording sampler is passed to it). Cached in cache (default
    $PLANE_LOCATE_CACHE or ~/.cache/plane_locate: not in the data folders, which may be shared or
    read-only) under a hash of the grid files (block sizes, file size, mtime), the points and
    Sampler's source: the same grid and plane find the same file, any change a new one."""
    rec = _Rec()
    fn = {'y0': pf.plane_y0, 'x': pf.plane_x}[kind]
    A, B, _ = fn(rec, [], *args, **kw)
    pts = rec.pts
    blocks = sorted(blocks, key=lambda b: b['n'])
    cache = cache or os.environ.get('PLANE_LOCATE_CACHE', os.path.expanduser('~/.cache/plane_locate'))
    path = os.path.join(cache, f'{kind}_{_key(case, blocks, pts)}.npz')
    if os.path.exists(path):
        z = np.load(path)
        cor, w, found = z['cor'], z['w'], z['found']
        log(f'plane {kind} {args}: {len(pts)} points, located (cache {os.path.basename(path)})')
    else:
        global _GS
        if _GS is None or _GS[0] != case:
            need = GRID_BYTES_PER_POINT * sum(b['nk'] * b['nj'] * b['ni'] for b in blocks)
            if block_pool.mem_available() - need < block_pool.RESERVE:
                raise MemoryError(f'plane_locate: the grid sampler of {case} needs ~{need / block_pool.GB:.1f} GB, '
                                  f'{block_pool.mem_available() / block_pool.GB:.1f} GB available '
                                  f'(reserve {block_pool.RESERVE / block_pool.GB:.0f} GB): not started')
            log(f'plane_locate: k-d tree over the grid of {case} (once per mesh; cached after; '
                f'~{need / block_pool.GB:.1f} GB)')
            _GS = (case, GridSampler(case, blocks))
        cor, w, found = _GS[1].locate(pts)
        try:
            os.makedirs(cache, exist_ok=True)
            np.savez(path + '.tmp.npz', cor=cor, w=w, found=found)
            os.replace(path + '.tmp.npz', path)
        except OSError as e:
            log(f'plane_locate: cache not written ({e})')
        log(f'plane {kind} {args}: {len(pts)} points, located, {int(found.sum())} in cells')
    off = np.cumsum([0] + [b['nk'] * b['nj'] * b['ni'] for b in blocks])
    return {'kind': kind, 'args': args, 'kw': kw, 'X': A, 'Y': B, 'pts': pts, 'cor': cor, 'w': w,
            'found': found, 'off': off, 'order': [b['n'] for b in blocks]}


_GS = None


def release():
    """Drop the grid sampler (call before starting the block pool)."""
    global _GS
    _GS = None
    free()


def split(P):
    """{block n: (pos, loc)}: the positions in P['cor'].ravel() of the corners in block n and
    their flat indices in that block. Workers get only their own block's (not the whole plane)."""
    c = P['cor'].ravel()
    out = {}
    for i, n in enumerate(P['order']):
        lo, hi = P['off'][i], P['off'][i + 1]
        pos = np.nonzero((c >= lo) & (c < hi))[0]
        out[n] = (pos, c[pos] - lo)
    return out


def take(sp_n, fields):
    """(pos, {name: values at the corners}) for one block: fields {name: (nk, nj, ni) array}."""
    pos, loc = sp_n
    return pos, {k: np.asarray(v).ravel()[loc] for k, v in fields.items()}


class plot_field_stand_in:
    """For running an old script's own picture code (which calls plot_field.Sampler, plane_y0 and
    plane_x) on assembled planes: `with plot_field_stand_in(planes, values): old_planes(...)`.
    plane_y0 / plane_x return the assembled plane whose kind and arguments match the call
    exactly, and raise on any other; plot_field is restored afterwards."""

    def __init__(self, planes, values):
        self.table = {(P['kind'], tuple(P['args']), tuple(sorted(P['kw'].items()))): (P['X'], P['Y'], v)
                      for P, v in zip(planes, values)}

    def _get(self, kind, args, kw):
        key = (kind, tuple(args), tuple(sorted(kw.items())))
        if key not in self.table:
            raise KeyError(f'plot_field_stand_in: no assembled plane {key}')
        return self.table[key]

    def __enter__(self):
        import sys
        import types
        self.saved = sys.modules.get('plot_field')
        sys.modules['plot_field'] = types.SimpleNamespace(
            Sampler=lambda blocks, fields: None,
            plane_y0=lambda sm, names, *a, **k: self._get('y0', a, k),
            plane_x=lambda sm, names, *a, **k: self._get('x', a, k))
        return self

    def __exit__(self, *exc):
        import sys
        sys.modules['plot_field'] = self.saved
        return False


def assemble(P, parts, names):
    """{name: plane array (shape of P['X'])} from the corner_values of every block, as
    Sampler.sample: (f[cor] * w).sum(axis=1), NaN where no cell holds the point."""
    n8 = P['cor'].size
    out = {}
    for nm in names:
        dt = np.result_type(*[vals[nm].dtype for _, vals in parts])
        g = np.zeros(n8, dt)
        have = np.zeros(n8, bool)
        for pos, vals in parts:
            g[pos] = vals[nm]
            have[pos] = True
        if not have.all():
            raise ValueError(f'plane {P["kind"]}: {int((~have).sum())} corners in no block part')
        v = (g.reshape(P['cor'].shape) * P['w']).sum(axis=1)
        v[~P['found']] = np.nan
        out[nm] = v.reshape(P['X'].shape)
    return out
