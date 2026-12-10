#!/usr/bin/env python3
"""4DNS restart on one mesh -> 4DNS initial field on another mesh of the same block topology.

usage: python3 dns_to_dns.py SRC_CASE TARGET_CASE [--set A|B|init] [--out DIR] [--workers N]
       python3 dns_to_dns.py SRC_CASE TARGET_CASE --test analytic   (no field files read)

SRC_CASE and TARGET_CASE are make_dns_case.py decks (grid_<n>, case_info.json). The source
field is the restart set --set of SRC_CASE: flo2_<n>.A + nod2_<n>.A as the solver writes them
(per-rank records, (i, j, k) of every record in nod2), or the block-natural flo2_<n> of a cold
start (--set init). Blocks are matched by CGNS zone name, so the block numbering and the
rotations may differ between the decks.

Interpolation (meshing/patching/mapping_100M_219M.md, section 3): geometric and per block. Every
target point is located in the source block of the same zone: a k-d tree on the source points
gives a start cell, then Newton on the trilinear map of the hexahedron, hopping to the
neighbouring cell when a local coordinate leaves [0, 1]. The conserved variables (rho, rho u,
rho v, rho w, Et) are interpolated trilinearly in that cell. Points outside the source block
(block faces, by round-off) are clamped to the face; the clamp distance is reported.
Shared points (1-to-1 interfaces, the periodic seam) are made identical afterwards: every
target point with the same coordinates (or the same coordinates shifted by the span) takes the
mean of its copies.

Writes, as dns/python/rans_to_dns.py does: flo2_<n> (nk, nj, ni, 5) float64 block-natural,
nod2_<n> (nk, nj, ni, 3) int32, and time.txt as a cold start (time 0, counters 0, nturb 2, so
the inflow box starts from plane 2: every mesh has its own box). input_cpu.txt of the target
must have irestart = 1.

Checks printed: per block, the worst location residual and clamp distance, min/max of rho, T;
mass flux through the inlet face, the hole exit plane (k = ktip of the hole blocks) and the exit
face, source against target. With --test analytic the source field is a smooth function of
(x, y, z) and the target error against the function is printed instead (no files written).
"""
import argparse, json, os, sys, time

import numpy as np
from scipy.spatial import cKDTree

CP, GAM = 1005.0, 1.4
RG = CP * (GAM - 1) / GAM
INLET = ('col-dom-16', 'col-dom-17', 'col-dom-18')
EXIT = ('col-dom-13', 'col-dom-14', 'col-dom-15')
CHUNK = 2_000_000


def load_info(case):
    info = json.load(open(os.path.join(case, 'case_info.json')))
    return info, {b['zone']: b for b in info['blocks']}


def grid(case, b):
    return np.fromfile(os.path.join(case, f'grid_{b["n"]}'), '<f8').reshape(b['nk'], b['nj'], b['ni'], 3)


def field(case, b, rset):
    n, ni, nj, nk = b['n'], b['ni'], b['nj'], b['nk']
    if rset == 'init':
        return np.fromfile(os.path.join(case, f'flo2_{n}'), '<f8').reshape(nk, nj, ni, 5)
    q = np.fromfile(os.path.join(case, f'flo2_{n}.{rset}'), '<f8').reshape(-1, 5)
    idx = np.fromfile(os.path.join(case, f'nod2_{n}.{rset}'), '<i4').reshape(-1, 3) - 1
    F = np.full((nk, nj, ni, 5), np.nan)
    F[idx[:, 2], idx[:, 1], idx[:, 0]] = q
    if np.isnan(F[..., 0]).any():
        sys.exit(f'dns_to_dns: block {n} ({b["zone"]}): restart set {rset} does not cover every point')
    return F


SPAN = None


def analytic(P):
    """Smooth test field on (x, y, z), five components; periodic in y over the span like a real
    field, so the seam averaging is tested too."""
    x, z = P[..., 0] / 7.75e-3, P[..., 2] / 7.75e-3
    y = 2 * np.pi * P[..., 1] / SPAN
    return np.stack([1 + 0.1 * np.sin(0.7 * x) * np.cos(y), 50 * np.tanh(z), 3 * np.sin(x + y),
                     np.cos(0.5 * z) * x, 1e5 * (1 + 0.01 * x * np.sin(2 * y) * z / 50)], -1)


def trilin(G, c, xi):
    """Trilinear value of G (nk, nj, ni, m) at cells c (n, 3 as k, j, i) and local xi (n, 3)."""
    k, j, i = c[:, 0], c[:, 1], c[:, 2]
    a, b, d = xi[:, 0:1], xi[:, 1:2], xi[:, 2:3]
    out = 0
    for dk in (0, 1):
        for dj in (0, 1):
            for di in (0, 1):
                w = (a if dk else 1 - a) * (b if dj else 1 - b) * (d if di else 1 - d)
                out = out + w * G[k + dk, j + dj, i + di]
    return out


def jac(G, c, xi):
    """d x / d (xi_k, xi_j, xi_i) at (c, xi): (n, 3, 3), columns per local direction."""
    k, j, i = c[:, 0], c[:, 1], c[:, 2]
    a, b, d = xi[:, 0:1], xi[:, 1:2], xi[:, 2:3]
    J = np.zeros((len(c), 3, 3))
    for dk in (0, 1):
        for dj in (0, 1):
            for di in (0, 1):
                P = G[k + dk, j + dj, i + di]
                wa, wb, wd = (a if dk else 1 - a), (b if dj else 1 - b), (d if di else 1 - d)
                sa, sb, sd = (1 if dk else -1), (1 if dj else -1), (1 if di else -1)
                J[:, :, 0] += sa * wb * wd * P
                J[:, :, 1] += wa * sb * wd * P
                J[:, :, 2] += wa * wb * sd * P
    return J


def locate(Gs, tree, Pt, iters=40):
    """Cells and local coordinates of points Pt in the structured block Gs (nk, nj, ni, 3)."""
    nk, nj, ni = Gs.shape[:3]
    hi = np.array([nk - 2, nj - 2, ni - 2])
    _, v = tree.query(Pt, workers=-1)
    c = np.stack(np.unravel_index(v, (nk, nj, ni)), -1)
    xi = np.zeros((len(Pt), 3))
    # vertex v is a corner of cell c: put c below it where possible, xi at that corner
    for e in range(3):
        top = c[:, e] > hi[e]
        c[top, e] = hi[e]
        xi[top, e] = 1.0
    active = np.ones(len(Pt), bool)
    for _ in range(iters):
        ia = np.nonzero(active)[0]
        if not len(ia):
            break
        ca, xa = c[ia], xi[ia]
        r = Pt[ia] - trilin(Gs, ca, xa)
        dx = np.linalg.solve(jac(Gs, ca, xa), r[..., None])[..., 0]
        xa = xa + dx
        # hop cells only when clearly outside (a point on a cell face would otherwise hop
        # back and forth on round-off); a hop blocked by the block boundary leaves xi outside
        # [0, 1] and that point is clamped below
        sh = np.where((xa > 1 + 1e-9) | (xa < -1e-9), np.floor(xa), 0).astype(int)
        cn = np.clip(ca + sh, 0, hi)
        xa = xa - (cn - ca)
        c[ia], xi[ia] = cn, xa
        done = (np.abs(dx).max(1) < 1e-10) & np.all(cn == ca, 1)
        active[ia[done]] = False
    clamp = np.clip(xi, 0.0, 1.0)
    dist = np.linalg.norm(trilin(Gs, c, clamp) - Pt, axis=1)
    return c, clamp, dist, int(active.sum())


def plane_flux(P, Q, axis):
    """sum over quads of (rho u . n) A, with the quad area vector from its diagonals; the sign
    is taken along +axis (0 = x, 2 = z)."""
    a = P[1:, 1:] - P[:-1, :-1]
    b = P[1:, :-1] - P[:-1, 1:]
    A = 0.5 * np.cross(a, b)
    m = 0.25 * (Q[1:, 1:, 1:4] + Q[:-1, :-1, 1:4] + Q[1:, :-1, 1:4] + Q[:-1, 1:, 1:4])
    f = np.sum(m * A, -1)
    s = np.sign(A[..., axis].sum())
    return float(np.sum(f) * s)


def mass_fluxes(case, blocks, ktip, F_of):
    out = {'inlet': 0.0, 'exit': 0.0, 'hole exit plane': 0.0}
    for zn, b in blocks.items():
        if not (zn in INLET or zn in EXIT or b['hole']):
            continue
        G, F = grid(case, b), F_of(zn)
        if zn in INLET:
            out['inlet'] += plane_flux(G[:, :, 0], F[:, :, 0], 0)
        if zn in EXIT:
            out['exit'] += plane_flux(G[:, :, -1], F[:, :, -1], 0)
        if b['hole']:
            out['hole exit plane'] += plane_flux(G[ktip - 1], F[ktip - 1], 2)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('src')
    ap.add_argument('dst')
    ap.add_argument('--set', default='A', choices=['A', 'B', 'init'])
    ap.add_argument('--out')
    ap.add_argument('--test', choices=['analytic'])
    a = ap.parse_args()
    out = a.out or a.dst
    t0 = time.time()
    si, sb = load_info(a.src)
    di, db = load_info(a.dst)
    if set(sb) != set(db):
        sys.exit(f'dns_to_dns: different blocks: {sorted(set(sb) ^ set(db))}')
    global SPAN
    span_s, span_d = si['span'], di['span']
    SPAN = span_d
    if abs(span_s - span_d) > 1e-9:
        sys.exit(f'dns_to_dns: different spans {span_s} {span_d}')
    test = a.test == 'analytic'
    if not test:
        os.makedirs(out, exist_ok=True)

    res = {}
    print(f'{"zone":11s} {"src":>16s} {"dst":>16s} {"points":>11s} {"unconv":>6s} {"clamp max m":>11s} '
          + (f'{"err max":>10s}' if test else f'{"rho min":>8s} {"rho max":>8s} {"T min":>6s} {"T max":>6s}')
          + '   [s]')
    for zn in sorted(db, key=lambda z: db[z]['n']):
        bs, bd = sb[zn], db[zn]
        Gs = grid(a.src, bs)
        Fs = analytic(Gs) if test else field(a.src, bs, a.set)
        Gd = grid(a.dst, bd)
        tree = cKDTree(Gs.reshape(-1, 3))
        Pt = Gd.reshape(-1, 3)
        Q = np.empty((len(Pt), 5))
        worst, unconv = 0.0, 0
        for s in range(0, len(Pt), CHUNK):
            c, xi, dist, nu = locate(Gs, tree, Pt[s:s + CHUNK])
            Q[s:s + CHUNK] = trilin(Fs, c, xi)
            worst, unconv = max(worst, float(dist.max())), unconv + nu
        res[zn] = Q
        line = (f'{zn:11s} {str(Gs.shape[:3]):>16s} {str(Gd.shape[:3]):>16s} {len(Pt):11,d} {unconv:6d} '
                f'{worst:11.2e}')
        if test:
            err = np.abs(Q - analytic(Pt)).max(0) / np.abs(analytic(Pt)).max(0)
            line += f' {err.max():10.2e}'
        else:
            ro = Q[:, 0]
            ke = 0.5 * (Q[:, 1] ** 2 + Q[:, 2] ** 2 + Q[:, 3] ** 2) / ro
            T = (Q[:, 4] - ke) * (GAM - 1) / (ro * RG)
            line += f' {ro.min():8.4f} {ro.max():8.4f} {T.min():6.1f} {T.max():6.1f}'
        print(line + f'   [{time.time() - t0:.0f}]', flush=True)
        del tree, Gs, Fs

    # shared points: same coordinates (or shifted by the span) -> mean of the copies
    allP, owners = [], []
    for zn in res:
        P = grid(a.dst, db[zn]).reshape(-1, 3)
        allP.append(P)
        owners.append(np.full(len(P), list(res).index(zn)))
    allP = np.concatenate(allP)
    off = np.cumsum([0] + [len(res[z]) for z in res])
    allQ = np.concatenate([res[z] for z in res])
    key = allP.copy()
    ymax = allP[:, 1].max()
    seam = np.abs(key[:, 1] - ymax) < 1e-9
    key[seam, 1] -= span_d
    tree = cKDTree(key)
    pairs = tree.query_pairs(1e-10, output_type='ndarray')
    if len(pairs):
        # union of copies: average over connected groups
        import scipy.sparse as sp
        import scipy.sparse.csgraph as cg
        n = len(key)
        g = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
        ncomp, lab = cg.connected_components(g, directed=False)
        cnt = np.bincount(lab)
        multi = cnt[lab] > 1
        sums = np.zeros((ncomp, 5))
        np.add.at(sums, lab[multi], allQ[multi])
        mean = (sums / np.maximum(cnt, 1)[:, None])[lab[multi]]
        dev = np.abs(allQ[multi] - mean) / np.maximum(np.abs(allQ).max(0), 1e-300)
        sm = seam[multi]
        allQ[multi] = mean
        print(f'shared points: {multi.sum():,} copies in {int((cnt > 1).sum()):,} groups; largest '
              f'copy difference before averaging (relative to each variable\'s max): '
              f'interfaces {dev[~sm].max() if (~sm).any() else 0:.2e}, '
              f'periodic seam {dev[sm].max() if sm.any() else 0:.2e}')
    for z, s0, s1 in zip(res, off[:-1], off[1:]):
        res[z] = allQ[s0:s1]

    if test:
        err = max(float((np.abs(res[z] - analytic(grid(a.dst, db[z]).reshape(-1, 3))).max(0)
                         / np.abs(analytic(grid(a.dst, db[z]).reshape(-1, 3))).max(0)).max()) for z in res)
        print(f'analytic test: worst relative error {err:.2e} [{time.time() - t0:.0f}s]')
        return

    fs = mass_fluxes(a.src, sb, si['ktip'], lambda z: field(a.src, sb[z], a.set))
    fd = mass_fluxes(a.dst, db, di['ktip'],
                     lambda z: res[z].reshape(db[z]['nk'], db[z]['nj'], db[z]['ni'], 5))
    print(f'{"mass flux kg/s":16s} {"source":>11s} {"target":>11s} {"change":>8s}')
    for k in fs:
        print(f'{k:16s} {fs[k]:11.6f} {fd[k]:11.6f} {100 * (fd[k] / fs[k] - 1):7.3f} %')

    for z in res:
        b = db[z]
        n, ni, nj, nk = b['n'], b['ni'], b['nj'], b['nk']
        res[z].astype('<f8').tofile(os.path.join(out, f'flo2_{n}'))
        K, J, I = np.meshgrid(np.arange(1, nk + 1), np.arange(1, nj + 1), np.arange(1, ni + 1), indexing='ij')
        np.stack([I, J, K], -1).astype('<i4').tofile(os.path.join(out, f'nod2_{n}'))
    open(os.path.join(out, 'time.txt'), 'w').write('0.0\n0\n0\n2\n0\n0\n')
    stale = os.path.join(out, 'restart_latest.txt')
    if os.path.exists(stale):
        os.remove(stale)
        print('removed restart_latest.txt (the solver reads flo2_<n>, nod2_<n>, time.txt)')
    print(f'written to {out} [{time.time() - t0:.0f}s]; check input_cpu.txt has irestart = 1')


if __name__ == '__main__':
    main()
