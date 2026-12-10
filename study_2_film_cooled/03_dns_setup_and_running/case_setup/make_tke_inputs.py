#!/usr/bin/env python3
"""Statistics inputs for 4dns_cpu_eff_tke.f90 (solver/stats_design.md) for one 4DNS deck.

usage: python3 make_tke_inputs.py CASE [--out DIR] --dt DT [--h 2.0] [--xvol -3 15]
           [--t-start T] [--probe-int 10] [--plane-dU 0.1] [--vol-dU 0.1] [--reg-int 20]
           [--batch-ft 1.0] [--plane-res 0.02] [--no-volumes] [--no-planes] [--exp DIR]

Writes into DIR (default CASE):
  samplers.txt + samp_points_<name>.bin   probes, profiles and planes (points located here)
  regions.txt                             region index boxes for the TKE time series
  volumes.txt                             3-D snapshot boxes (in-hole + layer z <= h D)
  stat3.txt                               istats = 3 batch interval (sampled seconds)
  tke_inputs.json                         what was made: point sets, coordinates, masks

Intervals are in steps, from --dt (the run's time step; C50b 1.747e-8 s, 100M/193M 1.32e-8 s).
One D/U = D / U_inf = 89.8 us; one flow-through (FT) = 40 D/U.

Coordinates: DNS x streamwise, y spanwise (periodic over the pitch S), z wall-normal, origin
at the hole-centreline breakout. The 7-7-7 database (Schroeder 2015) uses x streamwise,
y vertical, z lateral with the same origin: (x, y, z)_exp = (x, z, y)_DNS.

Sampler point sets (the solver writes rho, u, v, w, T per point):
  probes     ~170 points every --probe-int steps (float64): upstream BL rakes, in-hole axis
             stations, the breakout and jet shear layer, x/D 3-20 rakes on and off the
             centreline, freestream
  bl_m2p3    approach BL profile at x/D = -2.3 (LDV station), every --probe-int steps (float64)
  piv_cl     Schroeder PIV centreline plane, on the experiment's own grid
  piv_x4     Schroeder stereo-PIV crossplane x/D = 4, on the experiment's grid
  cl         centreline plane y = 0, x/D -3..25, z/D 0..3 (near-wall clustered)
  x4, x10    crossplanes x/D = 4 and 10 (thermal-rake stations), full pitch, z/D 0..3
  z010, z050, z100   wall-parallel planes z/D = 0.1, 0.5, 1, x/D -3..25, full pitch
Planes every --plane-dU D/U, float32. Points outside the fluid (below the plate, in the
wall) are dropped; tke_inputs.json records which.
"""
import argparse, json, os, sys, time

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dns_to_dns import trilin, jac  # noqa: E402

D = 0.00775
U_INF = 86.2812
DU = D / U_INF
FT = 40 * DU
ALPHA = np.radians(30.0)
EXP = '/mnt/Tank/777_Film_Cooling_Database'
TOL = 1e-7          # m: a point counts as located if the trilinear map hits it this closely


def locate(Gs, tree, Pt, iters=40):
    """dns_to_dns.locate, guarded for degenerate cells (singular Jacobian, e.g. the collapsed
    cells at the hole centreline): such points stop where they are and are counted as not
    located in that cell (their distance stays large)."""
    nk, nj, ni = Gs.shape[:3]
    hi = np.array([nk - 2, nj - 2, ni - 2])
    _, v = tree.query(Pt, workers=-1)
    c = np.stack(np.unravel_index(v, (nk, nj, ni)), -1)
    xi = np.zeros((len(Pt), 3))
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
        J = jac(Gs, ca, xa)
        det = np.linalg.det(J)
        good = np.isfinite(det) & (np.abs(det) > 1e-30)
        dx = np.zeros_like(xa)
        if good.any():
            dx[good] = np.linalg.solve(J[good], r[good][..., None])[..., 0]
        xa = xa + dx
        sh = np.where((xa > 1 + 1e-9) | (xa < -1e-9), np.floor(np.nan_to_num(xa)), 0).astype(int)
        cn = np.clip(ca + sh, 0, hi)
        xa = xa - (cn - ca)
        c[ia], xi[ia] = cn, xa
        done = ((np.abs(dx).max(1) < 1e-10) & np.all(cn == ca, 1)) | ~good
        active[ia[done]] = False
    clamp = np.clip(np.nan_to_num(xi), 0.0, 1.0)
    dist = np.linalg.norm(trilin(Gs, c, clamp) - Pt, axis=1)
    return c, clamp, dist, int(active.sum())


def load_case(case):
    info = json.load(open(os.path.join(case, 'case_info.json')))
    return info, info['blocks']


def grid(case, b):
    return np.fromfile(os.path.join(case, f'grid_{b["n"]}'), '<f8').reshape(b['nk'], b['nj'], b['ni'], 3)


# ---------------------------------------------------------------- point sets (DNS coords, /D)
def probes():
    P, lab = [], []
    zs_bl = [0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5]
    for x in (-10.0, -5.0, -2.3):
        for z in zs_bl:
            P.append((x, 0.0, z)); lab.append(f'bl x{x:g} z{z:g}')
    # in the hole: along the metering axis (s from the breakout, s = -6 at the reservoir face,
    # junction metering/diffuser at s = -3.5), centre and +-0.3 D across in y and in the
    # (x, z) plane
    ax = np.array([np.cos(ALPHA), 0.0, np.sin(ALPHA)])
    nrm = np.array([-np.sin(ALPHA), 0.0, np.cos(ALPHA)])
    for s in (-5.0, -3.75, -2.5, -1.25):
        for d, off in (('c', 0 * ax), ('y+', np.array([0, 0.3, 0])), ('y-', np.array([0, -0.3, 0])),
                       ('n+', 0.3 * nrm), ('n-', -0.3 * nrm)):
            P.append(tuple(s * ax + off)); lab.append(f'hole s{s:g} {d}')
    for x in (0.0, 1.0, 2.0):
        for z in (0.1, 0.25, 0.5, 0.75, 1.0, 1.5):
            P.append((x, 0.0, z)); lab.append(f'jet x{x:g} z{z:g}')
    for x in (3.0, 5.0, 7.5, 10.0, 15.0, 20.0):
        for y in (0.0, 1.0, 3.0):
            for z in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0):
                P.append((x, y, z)); lab.append(f'wake x{x:g} y{y:g} z{z:g}')
    for x in (-10.0, 0.0, 10.0, 20.0):
        P.append((x, 0.0, 8.0)); lab.append(f'fs x{x:g}')
    return np.array(P), lab


def zprof(n_fine=60, z_fine=0.3, dz=0.02, z_top=3.0):
    """z/D 0..z_top: n_fine points geometric to z_fine, then uniform dz."""
    zf = z_fine * (np.geomspace(1, 51, n_fine) - 1) / 50
    zc = np.arange(z_fine + dz, z_top + 1e-9, dz)
    return np.concatenate([zf, zc])


def bl_profile():
    z = zprof(n_fine=50, z_fine=0.5, dz=0.05, z_top=4.0)
    return np.stack([np.full_like(z, -2.3), np.zeros_like(z), z], -1)


def exp_plane(sub):
    """Schroeder PIV grid -> DNS coords /D (x, y, z) = (x, z, y)_exp."""
    d = os.path.join(EXP, 'PIV_CAzeroStudies', sub)
    if sub.startswith('CL'):
        xe, ye = np.loadtxt(os.path.join(d, 'x_D.txt')), np.loadtxt(os.path.join(d, 'y_D.txt'))
        P = np.stack([xe, np.zeros_like(xe), ye], -1)
    else:
        ye, ze = np.loadtxt(os.path.join(d, 'y_D.txt')), np.loadtxt(os.path.join(d, 'z_D.txt'))
        P = np.stack([np.full_like(ye, 4.0), ze, ye], -1)
    return P.reshape(-1, 3), list(P.shape[:2])


def plane(kind, res, span_D):
    z = zprof(dz=res)
    if kind == 'cl':
        x = np.arange(-3.0, 25.0 + 1e-9, res)
        X, Z = np.meshgrid(x, z, indexing='ij')
        P = np.stack([X, np.zeros_like(X), Z], -1)
    elif kind.startswith('x'):
        y = np.arange(-span_D / 2, span_D / 2 + 1e-9, res)
        Y, Z = np.meshgrid(y, z, indexing='ij')
        P = np.stack([np.full_like(Y, float(kind[1:])), Y, Z], -1)
    else:  # z-planes
        x = np.arange(-3.0, 25.0 + 1e-9, res)
        y = np.arange(-span_D / 2, span_D / 2 + 1e-9, res)
        X, Y = np.meshgrid(x, y, indexing='ij')
        P = np.stack([X, Y, np.full_like(X, int(kind[1:]) / 100)], -1)
    return P.reshape(-1, 3), list(P.shape[:2])


# ---------------------------------------------------------------- locating
def locate_points(case, blocks, Pm, span):
    """block, (i, j, k) lower corner (1-based), weights (wi, wj, wk) for points Pm (m);
    unlocated points get block 0."""
    n = len(Pm)
    blk = np.zeros(n, int)
    ijk = np.zeros((n, 3), int)
    w = np.zeros((n, 3))
    best = np.full(n, np.inf)
    for b in blocks:
        G = grid(case, b)
        lo, hi = G.reshape(-1, 3).min(0) - 1e-6, G.reshape(-1, 3).max(0) + 1e-6
        cand = np.nonzero(np.all((Pm >= lo) & (Pm <= hi), 1) & (blk == 0))[0]
        if not len(cand):
            continue
        tree = cKDTree(G.reshape(-1, 3))
        c, xi, dist, _ = locate(G, tree, Pm[cand])
        ok = dist < TOL
        sel = cand[ok]
        blk[sel] = b['n']
        ijk[sel] = c[ok][:, ::-1] + 1          # (k, j, i) 0-based -> (i, j, k) 1-based
        w[sel] = xi[ok][:, ::-1]
        best[cand] = np.minimum(best[cand], dist)
        del tree, G
    return blk, ijk, w, best


def write_points(path, blk, ijk, w):
    with open(path, 'wb') as fh:
        np.array([len(blk)], '<i4').tofile(fh)
        np.column_stack([blk, ijk]).astype('<i4').tofile(fh)
        w.astype('<f8').tofile(fh)


# ---------------------------------------------------------------- boxes
def mask_box(G, m):
    """index bounding box (1-based, inclusive) of the True points of m (nk, nj, ni)."""
    if not m.any():
        return None
    kk, jj, ii = np.nonzero(m)
    return (ii.min() + 1, ii.max() + 1, jj.min() + 1, jj.max() + 1, kk.min() + 1, kk.max() + 1)


CA, SA = np.cos(ALPHA), np.sin(ALPHA)
# region bounds in x/D, y/D, z/D (s = distance along the metering axis from the breakout;
# metering/diffuser junction at s = -3.5 D)
REGIONS = {
    'hole_metering': lambda x, y, z: (z < 0) & (x * CA + z * SA < -3.5),
    'hole_diffuser': lambda x, y, z: (z < 0) & (x * CA + z * SA >= -3.5),
    'exit': lambda x, y, z: (z >= 0) & (z <= 0.5) & (x >= -2) & (x <= 2) & (np.abs(y) <= 1.5),
    'near_jet_0_3': lambda x, y, z: (z >= 0) & (z <= 2) & (x >= 0) & (x <= 3) & (np.abs(y) <= 1.5),
    'wake_3_10': lambda x, y, z: (z >= 0) & (z <= 2) & (x >= 3) & (x <= 10),
    'wake_10_25': lambda x, y, z: (z >= 0) & (z <= 2) & (x >= 10),
    'upstream_bl': lambda x, y, z: (z >= 0) & (z <= 1.5) & (x <= -3),
    'freestream': lambda x, y, z: (z >= 4),
}


def region_boxes(case, blocks, ktip):
    """Physical regions -> index boxes per block. Returns {name: [(blk, box)]}, fidelity."""
    regions = REGIONS
    out = {r: [] for r in regions}
    fid = {r: [0, 0] for r in regions}
    for b in blocks:
        G = grid(case, b) / D
        x, y, z = G[..., 0], G[..., 1], G[..., 2]
        for r, f in regions.items():
            m = f(x, y, z)
            bx = mask_box(G, m)
            if bx is None:
                continue
            out[r].append((b['n'], bx))
            nbox = (bx[1] - bx[0] + 1) * (bx[3] - bx[2] + 1) * (bx[5] - bx[4] + 1)
            fid[r][0] += int(m.sum())
            fid[r][1] += nbox
    return out, fid


def volume_boxes(case, blocks, ktip, h, x0, x1):
    """in-hole (whole hole blocks below the layer top) + layer z <= h D, x/D in [x0, x1]."""
    out = []
    npts = 0
    for b in blocks:
        G = grid(case, b) / D
        zc = G[:, 0, 0, 2] if not b['hole'] else G[:ktip, 0, 0, 2]
        # k = 1 is the top; the layer is k >= k_h (z <= h)
        kh = int(np.nonzero(zc <= h + 1e-9)[0].min()) + 1
        if b['hole']:
            bx = (1, b['ni'], 1, b['nj'], kh, b['nk'])
        else:
            pl = G[ktip - 1]
            m = (pl[..., 0] >= x0) & (pl[..., 0] <= x1)
            if not m.any():
                continue
            jj, ii = np.nonzero(m)
            bx = (ii.min() + 1, ii.max() + 1, jj.min() + 1, jj.max() + 1, kh, b['nk'])
        out.append((b['n'], bx))
        npts += (bx[1] - bx[0] + 1) * (bx[3] - bx[2] + 1) * (bx[5] - bx[4] + 1)
    return out, npts


def main():
    global EXP
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('case')
    ap.add_argument('--out')
    ap.add_argument('--dt', type=float, required=True)
    ap.add_argument('--h', type=float, default=2.0, help='snapshot layer height, D (user 2026-10-13: 2D)')
    ap.add_argument('--xvol', type=float, nargs=2, default=[-3.0, 15.0])
    ap.add_argument('--t-start', type=float, default=0.0, help='snapshots from this solver time, s')
    ap.add_argument('--probe-int', type=int, default=10)
    ap.add_argument('--plane-dU', type=float, default=0.1)
    ap.add_argument('--vol-dU', type=float, default=0.1)
    ap.add_argument('--reg-int', type=int, default=20)
    ap.add_argument('--batch-ft', type=float, default=1.0)
    ap.add_argument('--plane-res', type=float, default=0.02)
    ap.add_argument('--no-volumes', action='store_true')
    ap.add_argument('--no-planes', action='store_true')
    ap.add_argument('--exp', default=EXP)
    a = ap.parse_args()
    EXP = a.exp
    out = a.out or a.case
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    info, blocks = load_case(a.case)
    ktip, span = info['ktip'], info['span']
    ymin = min(float(grid(a.case, b)[..., 1].min()) for b in blocks if not b['hole'])
    plane_int = max(1, int(round(a.plane_dU * DU / a.dt)))
    vol_int = max(1, int(round(a.vol_dU * DU / a.dt)))
    print(f'dt {a.dt:.4e} s: 1 D/U = {DU / a.dt:.0f} steps; planes every {plane_int}, '
          f'snapshots every {vol_int}, probes every {a.probe_int} steps')

    sets = [('probes', a.probe_int, 8, *probes())]
    sets.append(('bl_m2p3', a.probe_int, 8, bl_profile(), None))
    if not a.no_planes:
        for nm, sub in (('piv_cl', 'CLplane_SmoothHoles_DR1p5_M1p5_TuLow'),
                        ('piv_x4', 'Crossp04D_SmoothHoles_DR1p5_M1p5_TuLow')):
            if os.path.isdir(os.path.join(EXP, 'PIV_CAzeroStudies', sub)):
                P, shp = exp_plane(sub)
                sets.append((nm, plane_int, 4, P, {'shape': shp, 'source': sub}))
            else:
                print(f'  {nm}: {sub} not found, skipped')
        for nm in ('cl', 'x4', 'x10', 'z010', 'z050', 'z100'):
            P, shp = plane(nm, a.plane_res, span / D)
            sets.append((nm, plane_int, 4, P, {'shape': shp}))

    meta = {'dt': a.dt, 'D': D, 'U_inf': U_INF, 'samplers': {}}
    lines = []
    for nm, itv, nbytes, P, extra in sets:
        Pm = P * D
        # periodic in y: fold into the mesh's span
        Pm[:, 1] = ymin + np.mod(Pm[:, 1] - ymin, span)
        blk, ijk, w, best = locate_points(a.case, blocks, Pm, span)
        ok = blk > 0
        pf = f'samp_points_{nm}.bin'
        write_points(os.path.join(out, pf), blk[ok], ijk[ok], w[ok])
        lines.append(f'{nm} {itv} {nbytes} {pf}')
        ent = {'interval': itv, 'nbytes': nbytes, 'npts': int(ok.sum()), 'requested': len(P),
               'located': ok.tolist() if len(P) <= 5000 else None,
               'xyz_D_requested': P.tolist() if len(P) <= 5000 else None}
        if isinstance(extra, list):
            ent['labels'] = [l for l, o in zip(extra, ok) if o]
            ent['dropped'] = [l for l, o in zip(extra, ok) if not o]
        elif isinstance(extra, dict):
            ent.update(extra)
            np.save(os.path.join(out, f'samp_points_{nm}_mask.npy'), ok)
        meta['samplers'][nm] = ent
        rec = ok.sum() * 5 * nbytes
        print(f'  {nm:8s} {ok.sum():8,d} of {len(P):8,d} points located, every {itv:5d} steps, '
              f'{rec / 1e6:8.2f} MB/record, {rec * FT / (itv * a.dt) / 1e9:7.2f} GB/FT   '
              f'[{time.time() - t0:.0f}s]', flush=True)
        if isinstance(extra, list) and (~ok).any():
            print(f'           dropped: {[l for l, o in zip(extra, ok) if not o]}')
    with open(os.path.join(out, 'samplers.txt'), 'w') as fh:
        fh.write(f'{len(lines)}\n' + '\n'.join(lines) + '\n')

    regs, fid = region_boxes(a.case, blocks, ktip)
    with open(os.path.join(out, 'regions.txt'), 'w') as fh:
        fh.write(f'{len(regs)} {a.reg_int}\n')
        for r, bl in regs.items():
            fh.write(f'{r} {len(bl)}\n')
            for n, bx in bl:
                fh.write(f'{n} ' + ' '.join(str(v) for v in bx) + '\n')
    meta['regions'] = {r: {'boxes': len(regs[r]), 'points_in_bounds': fid[r][0],
                           'points_in_boxes': fid[r][1]} for r in regs}
    print('  regions (points inside the bounds / in the index boxes):')
    for r in regs:
        print(f'     {r:14s} {len(regs[r]):3d} boxes  {fid[r][0]:11,d} / {fid[r][1]:11,d}')

    if not a.no_volumes:
        vb, npts = volume_boxes(a.case, blocks, ktip, a.h, *a.xvol)
        with open(os.path.join(out, 'volumes.txt'), 'w') as fh:
            fh.write('1\n')
            fh.write(f'nearwall {vol_int} {a.t_start:.10e} {len(vb)}\n')
            for n, bx in vb:
                fh.write(f'{n} ' + ' '.join(str(v) for v in bx) + '\n')
        per = npts * 20
        meta['volume'] = {'h_D': a.h, 'x_D': a.xvol, 'interval': vol_int, 't_start': a.t_start,
                          'points': int(npts), 'bytes_per_snapshot': int(per)}
        print(f'  volume nearwall: {npts:,} points, {per / 1e9:.2f} GB per snapshot, every '
              f'{vol_int} steps: {per * FT / (vol_int * a.dt) / 1e12:.3f} TB/FT')
    open(os.path.join(out, 'stat3.txt'), 'w').write(f'{a.batch_ft * FT:.10e}\n')
    json.dump(meta, open(os.path.join(out, 'tke_inputs.json'), 'w'), indent=1,
              default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print(f'written to {out} [{time.time() - t0:.0f}s]')


if __name__ == '__main__':
    main()
