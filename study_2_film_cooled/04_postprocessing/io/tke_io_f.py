#!/usr/bin/env python3
"""tke_io.py made faster and lighter on memory (speed_up_postprocessing.md, M5 and N2). Everything
in tke_io is re-exported, so `from tke_io_f import *` replaces `from tke_io import *`.

    C, meta = read_stat3_cols(RUN, b, '_b006', ['rho', 'rhou', ...])   # {name: (nk, nj, ni)}
    F = restart_field(RUN, b, 'B')                                       # as tke_io, Numba scatter

read_stat3_cols: stat3_<n> is point-major (all 74/77 sums of a point together), so a column
S[..., i] of tke_io.read_stat3's array is a stride-616-byte gather over the whole block, and a
script that takes 51 columns walks the block 51 times (3.4 s of 11.3 s for tke_budget on C50b
block 2, section 7). Here the file is read in chunks of CHUNK points and each chunk is split into
contiguous columns, so the point-major array (3.2 GB on C50b block 7, 13 GB on C193b block 1) is
never held whole: peak memory is the columns asked for plus one chunk. The values are the same
doubles (a copy, no arithmetic).
"""
import os

import numba as nb
import numpy as np

from tke_io import *  # noqa: F401,F403  (the readers and constants not changed here)
from tke_io import IDX, NTK, NTK_LES

# 2^22 points x 77 doubles = 2.6 GB would defeat the purpose; 2^19 points x 77 x 8 B = 323 MB per
# chunk: small against a block (3.2-13 GB), and large enough that the per-call cost of np.fromfile
# is negligible against the ~100-430 MB/s of Tank (section 7)
CHUNK = 1 << 19


def stat3_meta(run, n, suffix):
    """Sampled time etc. of stat3_<n><suffix>, as tke_io.read_stat3 returns it."""
    if suffix.startswith('.'):
        L = open(os.path.join(run, f'stat3_time_{suffix[1]}.txt')).read().split()
        return {'mean_time': float(L[0]), 'samples': int(L[1]), 'batches': int(L[2])}
    nb_ = int(suffix[2:])
    for line in open(os.path.join(run, 'stat3_batches.txt')):
        f = line.split()
        if int(f[0]) == nb_:
            return {'mean_time': float(f[1]), 'time': float(f[2]), 'nstep': int(f[3]), 'samples': int(f[4])}
    return {}


def stat3_ncol(run, b, suffix):
    """Columns per point in stat3_<n><suffix> (74, or 77 with if_LES 1), from the file size."""
    npt = b['nk'] * b['nj'] * b['ni']
    size = os.path.getsize(os.path.join(run, f'stat3_{b["n"]}{suffix}')) // 8
    assert size in (NTK * npt, NTK_LES * npt), f'stat3_{b["n"]}{suffix}: {size} doubles'
    return size // npt


def read_stat3_cols(run, b, suffix, names):
    """{name: (nk, nj, ni) float64} for the stat3 quantities names (tke_io.STAT3 names) of block b,
    and the meta of tke_io.read_stat3. S[..., IDX[name]] of read_stat3, without its whole array."""
    n, shp = b['n'], (b['nk'], b['nj'], b['ni'])
    npt = shp[0] * shp[1] * shp[2]
    ncol = stat3_ncol(run, b, suffix)
    cols = [IDX[c] for c in names]
    for c, i in zip(names, cols):
        if i >= ncol:
            raise KeyError(f'stat3_{n}{suffix} has {ncol} columns, no {c} (if_LES 1 runs only)')
    out = {c: np.empty(npt) for c in names}
    with open(os.path.join(run, f'stat3_{n}{suffix}'), 'rb') as fh:
        for p0 in range(0, npt, CHUNK):
            m = min(CHUNK, npt - p0)
            a = np.fromfile(fh, '<f8', m * ncol)
            if a.size != m * ncol:
                raise IOError(f'stat3_{n}{suffix}: short read at point {p0}')
            a = a.reshape(m, ncol)
            for c, i in zip(names, cols):
                out[c][p0:p0 + m] = a[:, i]
            del a
    return {c: v.reshape(shp) for c, v in out.items()}, stat3_meta(run, n, suffix)


@nb.njit(cache=True)
def _scatter(F, q, idx):
    # serial on purpose: a point listed twice gets the last value, as numpy's fancy assignment,
    # where a parallel loop would keep either; the copy is ~50 ms per 5 M points anyway
    for p in range(q.shape[0]):
        for c in range(5):
            F[idx[p, 2], idx[p, 1], idx[p, 0], c] = q[p, c]


def restart_field(run, b, rset):
    """Block-natural (nk, nj, ni, 5) conserved field from flo2_<n>.<S> + nod2_<n>.<S>: tke_io's
    reorder as a compiled loop (N2, as fill_arrays_numba_3d in 3DNS_FP/functions.py), the same
    copy of the same doubles. Points not in the set stay NaN, as there."""
    n, ni, nj, nk = b['n'], b['ni'], b['nj'], b['nk']
    q = np.fromfile(os.path.join(run, f'flo2_{n}.{rset}'), '<f8').reshape(-1, 5)
    idx = np.fromfile(os.path.join(run, f'nod2_{n}.{rset}'), '<i4').reshape(-1, 3) - 1
    # tke_io's fancy indexing raises on an index outside the block; a Numba loop would write
    # outside the array instead, so check first
    if len(idx) and ((idx.min(0) < 0).any() or (idx.max(0) >= (ni, nj, nk)).any()):
        raise IndexError(f'nod2_{n}.{rset}: point index outside block {n} ({ni} x {nj} x {nk})')
    F = np.full((nk, nj, ni, 5), np.nan)
    _scatter(F, q, idx)
    return F
