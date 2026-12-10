"""L1f check (dns/plan.md): does 4DNS apply inflow_turb.dat at the right inlet points?

usage: python3 check_inlet_dns.py RUN_DIR

RUN_DIR is a 4DNS run directory after a run with aturb > 0 (input_cpu.txt, case_info.json,
inlet_bl.txt, grid_<n>, inflow_turb.dat and a restart set: restart_latest.txt -> flo2_<n>.<X>,
time_<X>.txt). On the inlet face (i = 1) of each inlet block, the velocity minus the laminar
target (inlet_bl.txt u(z), v = w = 0) is compared with the box the solver interpolates at the
restart time:
  plane(nturb - 1) + (plane(nturb) - plane(nturb - 1)) * turb_time, times aturb,
indexed as the solver indexes it (stacked j = j + offset of the block in the chain). The inlet is
stiff (lwave_in), so the two should agree closely. The same comparison with the box shifted by
one point in j or k, or one plane in time, must be clearly worse: that catches a shift, a
flipped block or a wrong plane order.
"""
import json
import os
import sys

import numpy as np


def corr(a, b):
    a = a.ravel() - a.mean()
    b = b.ravel() - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def main():
    run = sys.argv[1]
    info = json.load(open(os.path.join(run, 'case_info.json')))
    blocks = {b['n']: b for b in info['blocks']}
    lines = open(os.path.join(run, 'input_cpu.txt')).read().split('\n')
    bc = next(t for t in (ln.split() for ln in lines) if len(t) == 12)
    aturb, lturb, ilength = float(bc[6]), float(bc[7]), int(bc[8])
    tag = open(os.path.join(run, 'restart_latest.txt')).read().strip()
    tf = [ln.strip() for ln in open(os.path.join(run, f'time_{tag}.txt'))]
    nturb, turb_time = int(tf[3]), float(tf[6])
    nk, njin = blocks[info['inlet_chain'][0]]['nk'], info['njin']
    box = np.memmap(os.path.join(run, 'inflow_turb.dat'), '<f8', 'r').reshape(ilength, nk, njin, 3)
    bl = np.loadtxt(os.path.join(run, 'inlet_bl.txt'), skiprows=1)
    print(f'restart {tag}: time {float(tf[0]):.4e} s, nturb {nturb}, turb_time {turb_time:.4f}; '
          f'aturb {aturb}, lturb {lturb}, ilength {ilength}')

    def target(nt, tt):
        p0 = (nt - 2) % ilength
        p1 = (nt - 1) % ilength
        return aturb * (box[p0] + (box[p1] - box[p0]) * tt)

    cases = {'as solver': target(nturb, turb_time),
             'plane - 1': target(nturb - 1, turb_time),
             'plane + 1': target(nturb + 1, turb_time)}
    meas = np.zeros((nk, njin, 3))
    filled = np.zeros((nk, njin), bool)
    off = 0
    for n in info['inlet_chain']:
        b = blocks[n]
        q = np.fromfile(os.path.join(run, f'flo2_{n}.{tag}'), '<f8').reshape(b['nk'], b['nj'], b['ni'], 5)[:, :, 0]
        g = np.fromfile(os.path.join(run, f'grid_{n}'), '<f8').reshape(b['nk'], b['nj'], b['ni'], 3)[:, :, 0]
        vel = q[..., 1:4] / q[..., :1]
        vel[..., 0] -= np.interp(g[..., 2], bl[:, 0], bl[:, 1])
        meas[:, off:off + b['nj']] = vel
        filled[:, off:off + b['nj']] = True
        off += b['nj'] - 1
    assert filled.all()
    fs = cases['as solver'][..., 0].std(axis=1) > 0  # rows the box drives (above the damping)
    inner = slice(2, -2)  # keep away from the top and plate rows and the periodic ends

    print(f'{"compared with":14s} {"corr u":>7} {"corr v":>7} {"corr w":>7}  rms(meas)/rms(box) u v w')
    for name, t in list(cases.items()) + [
            ('j shifted +1', np.roll(cases['as solver'], 1, axis=1)),
            ('k shifted +1', np.roll(cases['as solver'], 1, axis=0))]:
        m, tt = meas[fs][inner], t[fs][inner]
        c = [corr(m[..., i], tt[..., i]) for i in range(3)]
        r = [m[..., i].std() / tt[..., i].std() for i in range(3)]
        print(f'{name:14s} {c[0]:7.3f} {c[1]:7.3f} {c[2]:7.3f}  {r[0]:.3f} {r[1]:.3f} {r[2]:.3f}')
    # scans: box position (planes, continuous), j shift and k shift; the peak is what was applied
    m = meas[fs][inner]

    def at(pos):  # pos: 1-based plane position, plane(floor) + frac
        p0 = int(np.floor(pos))
        return target(p0 + 1, pos - p0)

    def score(t):
        tt = t[fs][inner]
        return np.mean([corr(m[..., i], tt[..., i]) for i in (1, 2)])
    expect = nturb - 1 + turb_time  # position the time file says (planes nturb-1, nturb)
    pos = np.arange(1.0, 8.0001, 0.05)
    sc = [score(at(p)) for p in pos]
    best = pos[int(np.argmax(sc))]
    print(f'position scan (corr of v, w): best plane position {best:.2f} (corr {max(sc):.3f}); '
          f'the time file says {expect:.2f}')
    tb = at(best)
    for name, ax in (('j', 1), ('k', 0)):
        sh = list(range(-6, 7))
        c = [score(np.roll(tb, s_, axis=ax)) for s_ in sh]
        print(f'{name} shift scan: best {sh[int(np.argmax(c))]:+d} (corr ' + ' '.join(f'{x:.3f}' for x in c) + ')')
    t = tb
    print(f'per inlet block at the best position (corr u, v, w):')
    off = 0
    for n in info['inlet_chain']:
        nj = blocks[n]['nj']
        m, tt = meas[fs][:, off:off + nj], t[fs][:, off:off + nj]
        print(f'  block {n:3d} j {off + 1}-{off + nj}: '
              + ' '.join(f'{corr(m[..., i], tt[..., i]):.3f}' for i in range(3)))
        off += nj - 1
    seam = np.abs(meas[:, 0] - meas[:, -1]).max()
    print(f'periodic ends (stacked j 1 and {njin}): max velocity difference {seam:.2e} m/s')


if __name__ == '__main__':
    main()
