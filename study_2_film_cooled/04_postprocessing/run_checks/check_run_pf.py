#!/usr/bin/env python3
"""check_run.py, parallel and faster (speed_up_postprocessing.md): the same checks with the same
numbers and the same report (check: identical output on tke_test/R1, section 7).

usage: python3 check_run_pf.py RUN [--set A|B] [--init] [--nw N] [--threads T] [--mem-gb G]

What changed against check_run.py, and why:
  - the restart fields of all blocks are not held together (C193b: 7.8 GB): each block's job
    compares its own sampler points and 3-D snapshot boxes with its field and returns the numbers;
  - a sampler is read only when its last record is at the set (decided from samp_<name>.time and
    the file size, as read_sampler does), and then in chunks of records: check_run.py read whole
    samplers (20.7 GB each for samp_z*** on C50b) into memory, also those it then skipped;
  - stat3 batch files are checked for finite values in chunks, one job per file (181 GB on C50b,
    each file was held whole before);
  - stat3 set: contiguous columns (tke_io_f), tke_io.stat3_means itself on them;
  - all of it in block_pool workers (largest first, memory-gated, fresh process each);
  - the report is printed afterwards, in check_run.py's order and words.
"""
import argparse, glob, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import block_pool  # noqa: E402
import check_run as cr  # noqa: E402
from check_run import check, skip, set_time, D, U_INF, P_INF, T0_INF  # noqa: E402,F401
from tke_io_f import (load_case, stat3_means, read_points, sampler_list, read_regions, volume_spec,  # noqa: E402
                      restart_field, conserved_to_prim, read_stat3_cols, stat3_ncol, stat3_meta, STAT3,
                      CHUNK)

GB = block_pool.GB
# worker peak RSS models, B/point all in, measured on C50b block 7 (VmHWM, section 7) + 15 %:
#   restart 131 B/point, 168 with --init; a block holding a 3-D snapshot box also holds its grid
#   (24 B/point) and the box's float64 differences (~120 B per box point): 168 + 24 + 120 = 312
#   -> 360; stat3 1405 B/point (74 columns; 77 with if_LES 1 add 48) -> 1453 x 1.15 -> 1700.
#   A batch file job is ~0.42 GB whatever the block (one read chunk).
COST = {'restart': 360, 'stat3': 1700}
CHUNK_BYTES = 256 << 20                          # record chunks for the sampler scan


class _Cols:
    """Stands in for the (nk, nj, ni, ncol) sums in tke_io.stat3_means: shape and S[..., i]."""

    def __init__(self, C, shape):
        self.C, self.shape = C, shape
        self.name = {STAT3.index(k): k for k in C}

    def __getitem__(self, key):
        e, i = key
        assert e is Ellipsis, key
        return self.C[self.name[i]]


# ------------------------------------------------------------------ jobs (worker processes)
def job_restart(R, b, S, init, samp, vols):
    """Check 1 for block b, and checks 4 and 5 on its points: the numbers check_run.py takes."""
    nb = b['n']
    Q = restart_field(R, b, S)
    out = {'missing': int(np.isnan(Q[..., 0]).sum())}
    P = conserved_to_prim(Q)
    del Q
    out['rmin'], out['rmax'] = np.nanmin(P[..., 0]), np.nanmax(P[..., 0])
    out['Tmin'], out['Tmax'] = np.nanmin(P[..., 4]), np.nanmax(P[..., 4])
    out['umax'] = float(np.nanmax(np.linalg.norm(P[..., 1:4], axis=-1)))
    out['fin'] = bool(np.isfinite(P).all())
    if init:
        I = conserved_to_prim(np.fromfile(os.path.join(R, f'flo2_{nb}'), '<f8')
                              .reshape(b['nk'], b['nj'], b['ni'], 5))
        out['worst'] = (
            float(np.nanmax(np.abs(P[..., 0] - I[..., 0]) / I[..., 0])),
            float(np.nanmax(np.abs(P[..., 4] - I[..., 4]))),
            float(np.nanmax(np.linalg.norm(P[..., 1:4] - I[..., 1:4], axis=-1))))
        del I
    # check 4: trilinear in this block's field at its sampler points, as check_run.py
    out['samp'] = {}
    for nm, (pos, ibm, wm) in samp.items():
        i, j, k = ibm[:, 1] - 1, ibm[:, 2] - 1, ibm[:, 3] - 1
        acc = 0
        for c in (0, 1):
            for bb in (0, 1):
                for aa in (0, 1):
                    wt = (np.where(aa, wm[:, 0], 1 - wm[:, 0]) * np.where(bb, wm[:, 1], 1 - wm[:, 1])
                          * np.where(c, wm[:, 2], 1 - wm[:, 2]))
                    acc = acc + wt[:, None] * P[k + c, j + bb, i + aa]
        out['samp'][nm] = (pos, acc)
    # check 5: this block's boxes of the 3-D snapshots (xyz against the grid, the snapshot
    # against the field), read at their offsets in the files
    out['vol'] = {}
    G = None
    for name, boxes in vols.items():
        wx, w1 = 0.0, 0.0
        for bx, xyz_off, xyz_path, bin_off, bin_path in boxes:
            shp = (bx[6] - bx[5] + 1, bx[4] - bx[3] + 1, bx[2] - bx[1] + 1)
            n = shp[0] * shp[1] * shp[2]
            if xyz_path:
                if G is None:
                    G = np.fromfile(os.path.join(R, f'grid_{nb}'), '<f8').reshape(b['nk'], b['nj'], b['ni'], 3)
                X = np.fromfile(xyz_path, '<f8', n * 3, offset=xyz_off * 8).reshape(*shp, 3)
                wx = max(wx, float(np.abs(X - G[bx[5] - 1:bx[6], bx[3] - 1:bx[4], bx[1] - 1:bx[2]]).max()))
            if bin_path:
                V = np.fromfile(bin_path, '<f4', n * 5, offset=bin_off * 4).reshape(*shp, 5)
                sub = P[bx[5] - 1:bx[6], bx[3] - 1:bx[4], bx[1] - 1:bx[2]]
                w1 = max(w1, float(np.max(np.abs(V - sub) / np.abs(sub).max((0, 1, 2)))))
        out['vol'][name] = (wx, w1)
    return out


def job_stat3(R, b, S):
    """Check 3 on the set's sums of block b: the per-block numbers of check_run.py."""
    ncol = stat3_ncol(R, b, f'.{S}')
    C, meta = read_stat3_cols(R, b, f'.{S}', STAT3[:ncol])
    out = {'fin': all(bool(np.isfinite(c).all()) for c in C.values()), 'meta': meta}
    M = stat3_means(_Cols(C, (b['nk'], b['nj'], b['ni'], ncol)), meta['mean_time'])
    del C
    out['kmin'] = float((M['k'] / (0.5 * np.einsum('...i,...i', M['U'], M['U']) + 1)).min())
    phi = M['phi']
    out['phimin'] = float(phi.min() / phi.max())
    neg = np.argwhere(phi < -1e-2 * phi.max())
    out['nneg'] = len(neg)
    out['where'] = [(b['zone'], *(neg[q][::-1] + 1)) for q in range(min(len(neg), 3))]
    out['Tv'] = float((M['TT_favre'] / M['T_favre'] ** 2).min())
    return out


def job_batch(R, b, k):
    """Batch file stat3_<n>_b<k>: all finite (in chunks) and a sampled time, as check_run.py."""
    suffix = f'_b{k}'
    ncol = stat3_ncol(R, b, suffix)                # read_stat3's size check
    npt = b['nk'] * b['nj'] * b['ni']
    fin = True
    with open(os.path.join(R, f'stat3_{b["n"]}{suffix}'), 'rb') as fh:
        for p0 in range(0, npt, CHUNK):
            m = min(CHUNK, npt - p0)
            a = np.fromfile(fh, '<f8', m * ncol)
            fin &= a.size == m * ncol and bool(np.isfinite(a).all())
            del a
    return fin and stat3_meta(R, b['n'], suffix).get('mean_time', 0) > 0


def job_sampler(path, dt, npts, keep):
    """All kept records finite (in chunks of records) and the last kept record, as read_sampler's
    Q[keep]: (finite, Q[keep][-1])."""
    rb = npts * 5 * np.dtype(dt).itemsize
    per = max(1, CHUNK_BYTES // rb)
    keep = np.asarray(keep)
    fin = True
    with open(path, 'rb') as fh:
        for r0 in range(0, int(keep[-1]) + 1, per):
            r1 = min(r0 + per, int(keep[-1]) + 1)
            sel = keep[(keep >= r0) & (keep < r1)] - r0
            if not len(sel):
                continue
            fh.seek(r0 * rb)
            a = np.fromfile(fh, dt, (r1 - r0) * npts * 5).reshape(r1 - r0, npts, 5)
            fin &= bool(np.isfinite(a[sel]).all())
            del a
    last = np.fromfile(path, dt, npts * 5, offset=int(keep[-1]) * rb).reshape(npts, 5)
    return fin, last


def work(kind, args):
    return {'restart': job_restart, 'stat3': job_stat3, 'batch': job_batch, 'sampler': job_sampler}[kind](*args)


# ------------------------------------------------------------------ main
def sampler_records(R, nm, npts, nbytes):
    """t, step, keep of read_sampler, from the .time file and the size of the .bin (no data read)."""
    dt = '<f4' if nbytes == 4 else '<f8'
    nrec = os.path.getsize(os.path.join(R, f'samp_{nm}.bin')) // np.dtype(dt).itemsize // (npts * 5)
    tt = np.loadtxt(os.path.join(R, f'samp_{nm}.time'), ndmin=2)
    rec, step, t = tt[:, 0].astype(int), tt[:, 1].astype(int), tt[:, 2]
    last = {}
    for r_, s_, t_ in zip(rec, step, t):
        last[r_] = (s_, t_)
    keep = [r_ for r_ in sorted(last) if r_ < nrec]
    return (np.array([last[r_][1] for r_ in keep]), np.array([last[r_][0] for r_ in keep]), keep, dt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run')
    ap.add_argument('--set')
    ap.add_argument('--init', action='store_true')
    ap.add_argument('--nw', type=int, help='jobs at once (default by storage, block_pool.default_nw)')
    ap.add_argument('--threads', type=int, help='threads per worker (default cores / nw)')
    ap.add_argument('--mem-gb', type=float, help='cap on the summed worker memory estimates')
    a = ap.parse_args()
    R = a.run
    S = a.set or open(os.path.join(R, 'restart_latest.txt')).read().split()[0]
    _, blocks = load_case(R)
    tS = set_time(R, S)
    npt = {nb: b['ni'] * b['nj'] * b['nk'] for nb, b in blocks.items()}

    # ---- what to read, decided as check_run.py decides it, before any data is read
    samplers = []                                  # (nm, itv, nbytes, pf, status)
    samp_jobs, samp_pts = {}, {}
    for nm, itv, nbytes, pf in sampler_list(R):
        if not os.path.exists(os.path.join(R, f'samp_{nm}.bin')):
            samplers.append((nm, itv, nbytes, pf, ('nobin',)))
            continue
        ib, w = read_points(os.path.join(R, pf))
        t, st, keep, dt = sampler_records(R, nm, len(ib), nbytes)
        if abs(t[-1] - tS) > 1e-3 * (t[1] - t[0] if len(t) > 1 else tS):
            samplers.append((nm, itv, nbytes, pf, ('late', t[-1])))
            continue
        samplers.append((nm, itv, nbytes, pf, ('check', len(ib), len(keep))))
        samp_jobs[nm] = (os.path.join(R, f'samp_{nm}.bin'), dt, len(ib), keep)
        samp_pts[nm] = (ib, w)
    vols = []                                      # (name, status...)
    vol_boxes = {nb: {} for nb in blocks}
    for name, (itv, t0, boxes) in volume_spec(R).items():
        files = sorted(glob.glob(os.path.join(R, f'vol_{name}_*.bin')))
        if not files:
            vols.append((name, 'nofiles'))
            continue
        tt = np.loadtxt(os.path.join(R, f'vol_{name}.time'), ndmin=2)
        rec = int(os.path.basename(files[-1])[-9:-4])
        trec = tt[tt[:, 0] == rec, 2][-1]
        xyz_ok = os.path.getsize(os.path.join(R, f'vol_{name}.xyz')) == os.path.getsize(files[-1]) // 20 * 24
        at_set = not abs(trec - tS) > 1e-3 * (tt[-1, 2] - tt[-2, 2] if len(tt) > 1 else tS)
        vols.append((name, 'files', xyz_ok, at_set, rec, trec, len(files)))
        px = pb = 0
        for bx in boxes:
            n = (bx[2] - bx[1] + 1) * (bx[4] - bx[3] + 1) * (bx[6] - bx[5] + 1)
            vol_boxes[bx[0]].setdefault(name, []).append(
                (bx, px, os.path.join(R, f'vol_{name}.xyz') if xyz_ok else None,
                 pb, os.path.join(R, f'vol_{name}_{rec:05d}.bin') if at_set else None))
            px += n * 3
            pb += n * 5
    have = [nb for nb in blocks if os.path.exists(os.path.join(R, f'stat3_{nb}.{S}'))]
    bat = sorted(glob.glob(os.path.join(R, 'stat3_*_b[0-9][0-9][0-9]')))

    # ---- jobs
    jobs, cost = [], {}
    for nb, b in blocks.items():
        sp = {}
        for nm, (ib, w) in samp_pts.items():
            msk = ib[:, 0] == nb
            if msk.any():
                sp[nm] = (np.nonzero(msk)[0], ib[msk], w[msk])
        jobs.append((('restart', nb), ('restart', (R, b, S, a.init, sp, vol_boxes[nb]))))
        cost[('restart', nb)] = block_pool.GB + COST['restart'] * npt[nb]
    for nb in have:
        jobs.append((('stat3', nb), ('stat3', (R, blocks[nb], S))))
        cost[('stat3', nb)] = block_pool.GB + COST['stat3'] * npt[nb]
    for f in bat:
        nb, k = os.path.basename(f)[6:].split('_b')
        jobs.append((('batch', f), ('batch', (R, blocks[int(nb)], k))))
        cost[('batch', f)] = block_pool.GB + CHUNK * 77 * 8
    for nm, args in samp_jobs.items():
        jobs.append((('sampler', nm), ('sampler', args)))
        cost[('sampler', nm)] = block_pool.GB + 2 * CHUNK_BYTES
    print(f'run {R}: set {S}, t = {tS:.6e} s')
    res = dict(block_pool.run(work, jobs, cost.get, nw=a.nw or block_pool.default_nw(R), threads=a.threads,
                              mem_gb=a.mem_gb, log=lambda m: print(m, file=sys.stderr, flush=True)))

    # ---- the report, as check_run.py prints it
    print('1. restart set')
    rr = [res[('restart', nb)] for nb in blocks]
    missing = sum(r['missing'] for r in rr)
    rmin, rmax = min(np.inf, *[r['rmin'] for r in rr]), max(0, *[r['rmax'] for r in rr])
    Tmin, Tmax = min(np.inf, *[r['Tmin'] for r in rr]), max(0, *[r['Tmax'] for r in rr])
    umax = max(0, *[r['umax'] for r in rr])
    npts = sum(npt.values())
    check(f'every point present ({npts:,} in {len(blocks)} blocks)', missing == 0, f'{missing} missing')
    check('finite', all(r['fin'] for r in rr))
    check('ranges physical', rmin > 0 and 150 < Tmin and Tmax < 320 and umax < 200,
          f'rho {rmin:.4f}-{rmax:.4f} kg/m3, T {Tmin:.1f}-{Tmax:.1f} K, |u| <= {umax:.1f} m/s')
    if a.init:
        worst = {blocks[nb]['zone']: res[('restart', nb)]['worst'] for nb in blocks}
        print('      largest change from the start field (block: rel rho, |dT| K, |du| m/s):')
        for nb, (dr, dT, du) in sorted(worst.items(), key=lambda x: -x[1][1])[:5]:
            print(f'        {str(nb):12s} {dr:.2e}  {dT:6.2f}  {du:6.2f}')

    print('2. mass flows (monitor_dns.dat)')
    p = os.path.join(R, 'monitor_dns.dat')
    if os.path.exists(p):
        m = np.loadtxt(p, ndmin=2)
        last = m[-1]
        T_inf = T0_INF - 0.5 * U_INF ** 2 / 1005.0
        mref = P_INF / (287.0 * T_inf) * U_INF * np.pi * D ** 2 / 4
        print(f'      step {int(last[0])}: inlet {last[3]:.5f}, coolant {last[4]:.4e}, exit {last[5]:.5f} kg/s, '
              f'(in+cool-out)/out {last[6] * 100:.2f} %, BR {last[4] / mref:.4f}')
        check('mass flows finite and positive', bool(np.isfinite(m).all() and (m[:, 3:6] > 0).all()))
        drift = np.abs(m[-1, 4] / m[0, 4] - 1)
        print(f'      coolant mass flow change over the job: {drift * 100:.2f} %')
    else:
        skip('mass flows', 'monitor_dns.dat missing')

    print(f'3. istats = 3 sums, set {S}')
    if have:
        kmin, phimin, Tv, fin, mt, nneg, where = np.inf, 0.0, np.inf, True, None, 0, []
        for nb in have:
            r = res[('stat3', nb)]
            fin &= r['fin']
            mt = r['meta']
            kmin = min(kmin, r['kmin'])
            phimin = min(phimin, r['phimin'])
            nneg += r['nneg']
            where += r['where']
            Tv = min(Tv, r['Tv'])
        check(f'stat3 present for {len(have)} of {len(blocks)} blocks', len(have) == len(blocks))
        check('sums finite', fin)
        print(f'      sampled time {mt["mean_time"]:.4e} s, {mt["samples"]} samples, {mt["batches"]} batches')
        check('Favre k >= 0 (relative to KE)', kmin > -1e-12, f'min {kmin:.1e}')
        check('mean Phi >= -1e-2 max(Phi) except at isolated points (< 1e-6 of all)', nneg < 1e-6 * npts,
              f'min/max {phimin:.1e}, {nneg} points' + (f' e.g. {where[:3]} (zone, i, j, k)' if where else ''))
        check('Favre T variance >= 0', Tv > -1e-12, f'min {Tv:.1e}')
        if bat:
            check(f'{len(bat)} batch files finite with a sampled time', all(res[('batch', f)] for f in bat))
    else:
        skip('stat3', f'no stat3_<n>.{S}')

    print(f'4. samplers against set {S}')
    for nm, itv, nbytes, pf, st in samplers:
        if st[0] == 'nobin':
            skip(f'sampler {nm}', 'samp_*.bin not downloaded')
            continue
        if st[0] == 'late':
            skip(f'sampler {nm}', f'last record at t = {st[1]:.4e}, not the set')
            continue
        fin, last = res[('sampler', nm)]
        off = np.zeros(last.shape)
        for nb in blocks:
            if nm in res[('restart', nb)]['samp']:
                pos, acc = res[('restart', nb)]['samp'][nm]
                off[pos] = acc
        rel = np.max(np.abs(last - off) / np.maximum(np.abs(off).max(0), 1e-300))
        tol = 1e-12 if nbytes == 8 else 1e-6
        check(f'sampler {nm} ({st[1]} points, {st[2]} records, every {itv} steps)',
              fin and rel < tol, f'max rel diff {rel:.1e}')

    print(f'5. 3-D snapshots against set {S}')
    for v in vols:
        name = v[0]
        if v[1] == 'nofiles':
            skip(f'volume {name}', 'no snapshots')
            continue
        _, _, xyz_ok, at_set, rec, trec, nfiles = v
        mine = [res[('restart', nb)]['vol'][name] for nb in blocks if name in res[('restart', nb)]['vol']]
        if not xyz_ok:
            check(f'{name} xyz matches the snapshot size', False,
                  f'vol_{name}.xyz is from another volumes.txt: delete it on the cluster (rewritten at the next start)')
        else:
            wx = max([0.0] + [x for x, _ in mine])
            check(f'{name} xyz equals the grid', wx == 0.0, f'max diff {wx:.1e} m')
        if not at_set:
            skip(f'volume {name}', f'last snapshot at t = {trec:.4e}, not the set')
            continue
        w1 = max([0.0] + [y for _, y in mine])
        check(f'{name} snapshot {rec} ({nfiles} files) equals the set', w1 < 1e-6, f'max rel diff {w1:.1e}')

    print('6. regions')
    if os.path.exists(os.path.join(R, 'regions.dat')):
        rg = read_regions(R)
        d = rg['data']
        check(f'{len(d)} records finite, V and Phi > 0', bool(np.isfinite(d).all() and (d[:, :, 0] > 0).all()
                                                          and (d[:, :, 4] > 0).all()))
        for r, nm in enumerate(rg['names']):
            print(f'      {nm:14s} V {d[0, r, 0]:.3e} m3  K_ref/KE first {d[0, r, 2] / d[0, r, 5]:.2e} '
                  f'last {d[-1, r, 2] / d[-1, r, 5]:.2e}  Phi {d[-1, r, 4]:.3e} W')
    else:
        skip('regions', 'regions.dat missing')
    print(f'\n{sum(cr.RES)} of {len(cr.RES)} checks passed')
    sys.exit(0 if all(cr.RES) else 1)


if __name__ == '__main__':
    main()
