#!/usr/bin/env python3
"""Checks of a downloaded 4dns_cpu_eff_tke.f90 run (smoke test or production job).

usage: python3 check_run.py RUN [--set A|B] [--init]

RUN holds the deck (case_info.json, grid_<n>, input_cpu.txt or links) and the job's outputs.
--set: the restart set written at the end of the job (default: restart_latest.txt).
--init: also compare with the block-natural start field flo2_<n> (first job / smoke).

  1. restart set: every point present, finite, ranges of rho, T, |u|; change from the start
  2. monitor_dns.dat: mass flows (inlet, coolant, exit), BR
  3. stat3 cumulative sums of the set (when present): sampled time, finite, Favre k >= 0,
     T'' variance >= 0, Phi; batches stat3_<n>_bNNN present for any block
  4. samplers whose last record is at the set's step: equal to the restart field (trilinear)
  5. the last 3-D snapshot, if at the set's step: equal to the restart field; xyz = grid
  6. regions.dat: finite, V and Phi > 0, K_ref
Missing outputs are reported and skipped (e.g. files not downloaded).
"""
import argparse, glob, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tke_io import (load_case, read_stat3, stat3_means, read_sampler, read_points, sampler_list,
                    read_regions, read_volume, volume_spec, restart_field, conserved_to_prim)  # noqa

D, U_INF, P_INF, T0_INF = 0.00775, 86.2812, 76596.2261553659, 300.0
RES = []


def check(name, ok, detail=''):
    RES.append(ok)
    print(f'  [{"PASS" if ok else "FAIL"}] {name}' + (f': {detail}' if detail else ''))


def skip(name, why):
    print(f'  [skip] {name}: {why}')


def set_time(run, s):
    return float(open(os.path.join(run, f'time_{s}.txt')).read().split()[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run')
    ap.add_argument('--set')
    ap.add_argument('--init', action='store_true')
    a = ap.parse_args()
    R = a.run
    S = a.set or open(os.path.join(R, 'restart_latest.txt')).read().split()[0]
    _, blocks = load_case(R)
    tS = set_time(R, S)
    print(f'run {R}: set {S}, t = {tS:.6e} s')

    print('1. restart set')
    F, worst, missing = {}, {}, 0
    rmin, rmax, Tmin, Tmax, umax = np.inf, 0, np.inf, 0, 0
    for nb, b in blocks.items():
        Q = restart_field(R, b, S)
        missing += int(np.isnan(Q[..., 0]).sum())
        P = conserved_to_prim(Q)
        F[nb] = P
        rmin, rmax = min(rmin, np.nanmin(P[..., 0])), max(rmax, np.nanmax(P[..., 0]))
        Tmin, Tmax = min(Tmin, np.nanmin(P[..., 4])), max(Tmax, np.nanmax(P[..., 4]))
        umax = max(umax, float(np.nanmax(np.linalg.norm(P[..., 1:4], axis=-1))))
        if a.init:
            I = conserved_to_prim(np.fromfile(os.path.join(R, f'flo2_{nb}'), '<f8')
                                  .reshape(b['nk'], b['nj'], b['ni'], 5))
            worst[b['zone']] = (
                float(np.nanmax(np.abs(P[..., 0] - I[..., 0]) / I[..., 0])),
                float(np.nanmax(np.abs(P[..., 4] - I[..., 4]))),
                float(np.nanmax(np.linalg.norm(P[..., 1:4] - I[..., 1:4], axis=-1))))
    npts = sum(b['ni'] * b['nj'] * b['nk'] for b in blocks.values())
    check(f'every point present ({npts:,} in {len(blocks)} blocks)', missing == 0, f'{missing} missing')
    fin = all(np.isfinite(P).all() for P in F.values())
    check('finite', fin)
    check('ranges physical', rmin > 0 and 150 < Tmin and Tmax < 320 and umax < 200,
          f'rho {rmin:.4f}-{rmax:.4f} kg/m3, T {Tmin:.1f}-{Tmax:.1f} K, |u| <= {umax:.1f} m/s')
    if a.init:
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
    have = [nb for nb in blocks if os.path.exists(os.path.join(R, f'stat3_{nb}.{S}'))]
    if have:
        kmin, phimin, Tv, fin, mt, nneg, where = np.inf, 0.0, np.inf, True, None, 0, []
        for nb in have:
            St, meta = read_stat3(R, blocks[nb], f'.{S}')
            fin &= bool(np.isfinite(St).all())
            mt = meta
            M = stat3_means(St, meta['mean_time'])
            kmin = min(kmin, float((M['k'] / (0.5 * np.einsum('...i,...i', M['U'], M['U']) + 1)).min()))
            # Phi = tau:grad u with tau averaged across block/rank interfaces (sendreceive_visco)
            # and the gradients not: isolated negative points at wall/interface corners
            phi = M['phi']
            phimin = min(phimin, float(phi.min() / phi.max()))
            neg = np.argwhere(phi < -1e-2 * phi.max())
            nneg += len(neg)
            where += [(blocks[nb]['zone'], *(neg[q][::-1] + 1)) for q in range(min(len(neg), 3))]
            Tv = min(Tv, float((M['TT_favre'] / M['T_favre'] ** 2).min()))
            del St, M
        check(f'stat3 present for {len(have)} of {len(blocks)} blocks', len(have) == len(blocks))
        check('sums finite', fin)
        print(f'      sampled time {mt["mean_time"]:.4e} s, {mt["samples"]} samples, {mt["batches"]} batches')
        check('Favre k >= 0 (relative to KE)', kmin > -1e-12, f'min {kmin:.1e}')
        check('mean Phi >= -1e-2 max(Phi) except at isolated points (< 1e-6 of all)', nneg < 1e-6 * npts,
              f'min/max {phimin:.1e}, {nneg} points' + (f' e.g. {where[:3]} (zone, i, j, k)' if where else ''))
        check('Favre T variance >= 0', Tv > -1e-12, f'min {Tv:.1e}')
        bat = sorted(glob.glob(os.path.join(R, 'stat3_*_b[0-9][0-9][0-9]')))
        if bat:
            ok = True
            for f in bat:
                nb, k = os.path.basename(f)[6:].split('_b')
                Sb, mb = read_stat3(R, blocks[int(nb)], f'_b{k}')
                ok &= bool(np.isfinite(Sb).all()) and mb.get('mean_time', 0) > 0
            check(f'{len(bat)} batch files finite with a sampled time', ok)
    else:
        skip('stat3', f'no stat3_<n>.{S}')

    print(f'4. samplers against set {S}')
    step_S = None
    for nm, itv, nbytes, pf in sampler_list(R):
        if not os.path.exists(os.path.join(R, f'samp_{nm}.bin')):
            skip(f'sampler {nm}', 'samp_*.bin not downloaded')
            continue
        t, st, Q = read_sampler(R, nm)
        if abs(t[-1] - tS) > 1e-3 * (t[1] - t[0] if len(t) > 1 else tS):
            skip(f'sampler {nm}', f'last record at t = {t[-1]:.4e}, not the set')
            continue
        step_S = st[-1]
        ib, w = read_points(os.path.join(R, pf))
        off = np.zeros(Q[-1].shape)
        for nb in np.unique(ib[:, 0]):
            msk = ib[:, 0] == nb
            i, j, k = ib[msk, 1] - 1, ib[msk, 2] - 1, ib[msk, 3] - 1
            acc = 0
            for c in (0, 1):
                for bb in (0, 1):
                    for aa in (0, 1):
                        wt = (np.where(aa, w[msk, 0], 1 - w[msk, 0]) * np.where(bb, w[msk, 1], 1 - w[msk, 1])
                              * np.where(c, w[msk, 2], 1 - w[msk, 2]))
                        acc = acc + wt[:, None] * F[nb][k + c, j + bb, i + aa]
            off[msk] = acc
        rel = np.max(np.abs(Q[-1] - off) / np.maximum(np.abs(off).max(0), 1e-300))
        tol = 1e-12 if nbytes == 8 else 1e-6
        check(f'sampler {nm} ({len(ib)} points, {len(Q)} records, every {itv} steps)',
              bool(np.isfinite(Q).all()) and rel < tol, f'max rel diff {rel:.1e}')

    print(f'5. 3-D snapshots against set {S}')
    for name, (itv, t0, _) in volume_spec(R).items():
        files = sorted(glob.glob(os.path.join(R, f'vol_{name}_*.bin')))
        if not files:
            skip(f'volume {name}', 'no snapshots')
            continue
        tt = np.loadtxt(os.path.join(R, f'vol_{name}.time'), ndmin=2)
        rec = int(os.path.basename(files[-1])[-9:-4])
        trec = tt[tt[:, 0] == rec, 2][-1]
        # the solver writes vol_<name>.xyz only when it is missing: a file left from an older volumes.txt stays
        # (C50b job 6: a 14 Oct xyz with 25.4 M points for 33.7 M-point snapshots), so check it on every run
        xyz = read_volume(R, name, xyz=True) if os.path.getsize(os.path.join(R, f'vol_{name}.xyz')) == \
            os.path.getsize(files[-1]) // 20 * 24 else None
        if xyz is None:
            check(f'{name} xyz matches the snapshot size', False,
                  f'vol_{name}.xyz is from another volumes.txt: delete it on the cluster (rewritten at the next start)')
        else:
            wx = 0.0
            for bx, X in xyz:
                nb = bx[0]
                G = np.fromfile(os.path.join(R, f'grid_{nb}'), '<f8').reshape(blocks[nb]['nk'], blocks[nb]['nj'], blocks[nb]['ni'], 3)
                wx = max(wx, float(np.abs(X - G[bx[5] - 1:bx[6], bx[3] - 1:bx[4], bx[1] - 1:bx[2]]).max()))
            check(f'{name} xyz equals the grid', wx == 0.0, f'max diff {wx:.1e} m')
        # within 1e-3 of the snapshot interval (as the samplers): 1e-3 * t let snapshot 367 of C50b job 6,
        # 954 steps before set B, pass as 'at the set' and fail the comparison
        if abs(trec - tS) > 1e-3 * (tt[-1, 2] - tt[-2, 2] if len(tt) > 1 else tS):
            skip(f'volume {name}', f'last snapshot at t = {trec:.4e}, not the set')
            continue
        w1 = 0.0
        for bx, V in read_volume(R, name, rec=rec):
            sub = F[bx[0]][bx[5] - 1:bx[6], bx[3] - 1:bx[4], bx[1] - 1:bx[2]]
            w1 = max(w1, float(np.max(np.abs(V - sub) / np.abs(sub).max((0, 1, 2)))))
        check(f'{name} snapshot {rec} ({len(files)} files) equals the set', w1 < 1e-6, f'max rel diff {w1:.1e}')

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
    print(f'\n{sum(RES)} of {len(RES)} checks passed')
    sys.exit(0 if all(RES) else 1)


if __name__ == '__main__':
    main()
