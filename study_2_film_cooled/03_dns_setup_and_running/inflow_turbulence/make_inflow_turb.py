"""Inflow-turbulence box for a 4DNS deck (dns/inflow_turb/plan.md).

usage: python3 make_inflow_turb.py CASE_DIR [--tu 0.055] [--led 0.012] [--dg 2.5e-4] [--nper 8]
                                   [--threads 28] [--tag NAME] [--no-write]

CASE_DIR is a make_dns_case.py deck with its grid files (the Tank case directory). The box is made
with the 3DNS_FP method: the synthetic-turbulence generator turbInGrid_p (src/turbinGrid_p.f;
Karman-Pao spectrum, fixed seed) samples the field on a grid made of the stacked 4DNS inlet face
repeated upstream every dg. The modes are rounded to the periods S (span) and nper * S (stream),
so the box is exactly periodic across the span and where the solver repeats it.
Fluctuations are damped below the inlet delta99 (cosine ramp to 1 at 1.5 delta99, as the RANS
inlet TI profile).

Writes CASE_DIR/inflow_turb.dat in the read_turbin_plane order (plane, k, stacked j; u v w as
stream doubles) and prints the make_dns_case.py arguments, with the aturb that scales the measured
freestream Tu to the target (the box itself is the generator output, the same for every mesh).
The generator's work files go to /mnt/Tank/DNS/inflow_turb/<case>/<tag>/, the statistics and
figures to dns/inflow_turb/<case>/<tag>/. The physical parameters do not depend on the mesh, so
every mesh gets the same turbulence, sampled at its own inlet points.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'src')
TANK = '/mnt/Tank/DNS/inflow_turb'


def fail(msg):
    sys.exit(f'make_inflow_turb: {msg}')


def deck_inlet(case):
    """vref, static inlet T, exit p and the viscosity from input_cpu.txt (the lines make_dns_case.py writes)."""
    gas = bc = None
    for line in open(os.path.join(case, 'input_cpu.txt')):
        t = line.split()
        if len(t) == 6 and gas is None:
            try:
                v = [float(x) for x in t]
            except ValueError:
                continue
            if abs(v[0] - 1.4) < 1e-9 and abs(v[1] - 1005.0) < 1e-9:
                gas = v
        if len(t) == 12 and bc is None:
            try:
                bc = [float(x) for x in t]
            except ValueError:
                pass
    if gas is None or bc is None:
        fail('gas line (gam cp mu_ref tin mu_s pr) or inlet line (12 tokens) not found in input_cpu.txt')
    gam, cp, mu_ref, tin = gas[:4]
    pexit, vref = bc[2], bc[3]
    rg = cp * (gam - 1) / gam
    ro = pexit / (rg * tin)  # as make_dns_case.py (nu for the inlet profile)
    return dict(vref=vref, tin=tin, pexit=pexit, mu_ref=mu_ref, rho=ro, nu=mu_ref / ro)


def stacked_face(case, info):
    """(nk, njin, 3) inlet face in the solver's stacked-j order (readin: njin, j_inlet_now)."""
    blocks = {b['n']: b for b in info['blocks']}
    chain = info['inlet_chain']
    nk = {blocks[n]['nk'] for n in chain}
    if len(nk) != 1:
        fail(f'inlet blocks have different nk: {nk}')
    nk = nk.pop()
    njin = sum(blocks[n]['nj'] for n in chain) - (len(chain) - 1)
    if njin != info['njin']:
        fail(f'njin {njin} != case_info njin {info["njin"]}')
    face = np.full((nk, njin, 3), np.nan)
    off = 0
    for n in chain:
        b = blocks[n]
        g = np.fromfile(os.path.join(case, f'grid_{n}'), '<f8').reshape(b['nk'], b['nj'], b['ni'], 3)
        f = g[:, :, 0, :]
        if off > 0:
            gap = np.abs(face[:, off] - f[:, 0]).max()
            if gap > 1e-12:
                fail(f'inlet block {n}: first j row is {gap:.2e} m from the previous block\'s last row')
        face[:, off:off + b['nj']] = f
        off += b['nj'] - 1
    x, y = face[..., 0], face[..., 1]
    if np.ptp(x) > 1e-10:
        fail(f'inlet face not at constant x (spread {np.ptp(x):.2e} m)')
    dy = np.diff(y, axis=1)
    if not (np.all(dy < 0) or np.all(dy > 0)):
        fail('stacked inlet y is not monotone')
    per = np.abs(y[:, 0] - y[:, -1])
    if np.abs(per - info['span']).max() > 1e-10:
        fail(f'stacked inlet face spans {per.min()}..{per.max()}, not the period {info["span"]}')
    if np.ptp(face[..., 2], axis=1).max() > 1e-10:
        fail('inlet k rows are not at constant z')
    return face


def delta99(case):
    bl = np.loadtxt(os.path.join(case, 'inlet_bl.txt'), skiprows=1)
    z, u = bl[:, 0], bl[:, 1]
    return float(z[np.argmax(u >= 0.99 * u[-1])])


def damping(z, d99):
    """0 below delta99, cosine ramp to 1 at 1.5 delta99 (the RANS tiProfile)."""
    s = np.clip((z - d99) / (0.5 * d99), 0.0, 1.0)
    return 0.5 * (1.0 - np.cos(np.pi * s))


def build(exe_dir):
    exe = os.path.join(exe_dir, 'turbInGrid_p')
    srcs = [os.path.join(SRC, 'turbinGrid_p.f'), os.path.join(SRC, 'fmm-fzero.f90')]
    if os.path.exists(exe) and all(os.path.getmtime(exe) > os.path.getmtime(s) for s in srcs):
        return exe
    subprocess.run(['gfortran', '-fdefault-real-8', '-O3', '-fopenmp', '-c'] + srcs[::-1], cwd=exe_dir, check=True)
    subprocess.run(['gfortran', '-fopenmp', '-o', 'turbInGrid_p', 'turbinGrid_p.o', 'fmm-fzero.o'],
                   cwd=exe_dir, check=True)
    return exe


def integral_scale(r, q, axis):
    """Integral of the normalised autocorrelation of q along a periodic, uniform axis, to the first zero."""
    f = np.fft.rfft(q - q.mean(axis=axis, keepdims=True), axis=axis)
    ac = np.fft.irfft(np.abs(f) ** 2, n=q.shape[axis], axis=axis)
    ac = np.moveaxis(ac, axis, 0).reshape(q.shape[axis], -1).mean(1)
    ac /= ac[0]
    nz = np.argmax(ac <= 0) or len(ac) // 2
    return float(np.trapz(ac[:nz], dx=r)), ac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('case')
    ap.add_argument('--tu', type=float, default=0.055, help='turbulence intensity u\'/vref')
    ap.add_argument('--led', type=float, default=0.012, help='generator length scale k^1.5/eps (m)')
    ap.add_argument('--dg', type=float, default=2.5e-4, help='spectrum cut-off pi/dg and plane spacing (m)')
    ap.add_argument('--nper', type=int, default=8, help='box length in spans')
    ap.add_argument('--nmodes', type=int, default=10000)
    ap.add_argument('--threads', type=int, default=28)
    ap.add_argument('--tag', default='box')
    ap.add_argument('--no-write', action='store_true', help='statistics only, no inflow_turb.dat')
    a = ap.parse_args()
    t0 = time.time()

    case = os.path.abspath(a.case)
    name = os.path.basename(case.rstrip('/'))
    info = json.load(open(os.path.join(case, 'case_info.json')))
    work = os.path.join(TANK, name, a.tag)
    rep = os.path.join(HERE, name, a.tag)
    os.makedirs(work, exist_ok=True)
    os.makedirs(rep, exist_ok=True)

    st = deck_inlet(case)
    d99 = delta99(case)
    face = stacked_face(case, info)
    nk, njin = face.shape[:2]
    S = float(info['span'])
    Lx = a.nper * S
    nplanes = int(round(Lx / a.dg))
    dx = Lx / nplanes
    xin = float(face[0, 0, 0])
    print(f'{name}: inlet x {xin:.5f} m, nk {nk}, njin {njin}, span {S}, delta99 {d99 * 1e3:.3f} mm')
    print(f'inlet: vref {st["vref"]} m/s, T {st["tin"]:.3f} K, rho {st["rho"]:.4f}, nu {st["nu"]:.4e} m2/s')

    u1 = a.tu * st['vref']
    k = 1.5 * u1 ** 2
    eps = k ** 1.5 / a.led
    eta = (st['nu'] ** 3 / eps) ** 0.25
    print(f'Tu {a.tu}, u\' {u1:.3f} m/s, Led {a.led}, Re_L {np.sqrt(k) * a.led / st["nu"]:.0f}, '
          f'eta {eta * 1e6:.0f} um, dg {a.dg * 1e3:.3f} mm (dg/eta {a.dg / eta:.2f})')
    print(f'box: {a.nper} spans = {Lx:.4f} m, {nplanes} planes at {dx * 1e3:.4f} mm, '
          f'{nplanes * nk * njin / 1e6:.1f} M points, repeats every {Lx / st["vref"] * 1e3:.2f} ms')

    # sampling grid: plane n at x_in - (n - 1) dx (it enters after plane n - 1); turbInGrid order i, j, k
    gname = os.path.join(work, 'grid_turb')
    fyz = np.ascontiguousarray(face.transpose(1, 0, 2))  # (njin, nk, 3)
    with open(gname, 'wb') as fo:
        for n in range(nplanes):
            p = fyz.copy()
            p[..., 0] = xin - n * dx
            p.astype('<f8').tofile(fo)
    with open(os.path.join(work, 'turbin_params_grid.txt'), 'w') as fo:
        fo.write(f'grid_turb\n{nplanes}, {njin}, {nk}\n{a.dg!r}\n{S!r}\n{a.nmodes}\n{st["nu"]!r}\n'
                 f'{a.tu!r}, {st["vref"]!r}\n-1, {a.led!r}\nturb_raw.dat\n{Lx!r}, {S!r}\n')
    exe = build(work)
    print(f'generator: {exe}, {a.threads} threads [{time.time() - t0:.0f}s]', flush=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads))
    with open(os.path.join(work, 'out'), 'w') as fo:
        subprocess.run([exe], cwd=work, env=env, stdout=fo, stderr=subprocess.STDOUT, check=True)
    print(f'generator done [{time.time() - t0:.0f}s]', flush=True)
    os.remove(gname)

    raw = np.fromfile(os.path.join(work, 'turb_raw.dat'), '<f8').reshape(nplanes, njin, nk, 3)
    z = face[:, 0, 2]
    fs = z > 1.5 * d99

    # ---- statistics of the undamped box in the freestream (z > 1.5 delta99)
    q = raw[:, :, fs, :]
    rms = q.std(axis=(0, 1, 2)) / st['vref']
    mean = q.mean(axis=(0, 1, 2)) / st['vref']
    seam_y = float(np.abs(raw[:, 0] - raw[:, -1]).max())
    wrap = float(np.abs(raw[0] - raw[-1]).mean())
    step = float(np.abs(np.diff(raw[:64], axis=0)).mean())
    L11x, acx = integral_scale(dx, q[..., ::4, 0], 0)  # u along x (longitudinal)
    L22x, _ = integral_scale(dx, q[..., ::4, 1], 0)  # v along x (transverse)
    # v along y (longitudinal): periodic interpolation onto a uniform y row
    y = face[0, :-1, 1]  # point njin is point 1
    ny = 512
    yu = y.min() + np.arange(ny) * S / ny
    sub = q[::8, :-1, ::4, 1]
    vu = np.empty((sub.shape[0], ny, sub.shape[2]))
    for i in range(sub.shape[0]):
        for kk in range(sub.shape[2]):
            vu[i, :, kk] = np.interp(yu, y, sub[i, :, kk], period=S)
    L22y, _ = integral_scale(S / ny, vu, 1)
    stats = dict(case=name, tag=a.tag, tu=a.tu, led=a.led, dg=a.dg, nper=a.nper, nmodes=a.nmodes,
                 nplanes=nplanes, dx=dx, Lx=Lx, nk=nk, njin=njin, delta99=d99, nu=st['nu'], vref=st['vref'],
                 eta=eta, Tu_uvw=rms.tolist(), mean_uvw=mean.tolist(), L11_x=L11x, L22_x=L22x, L22_y=L22y,
                 seam_y_max=seam_y, wrap_step_mean=wrap, plane_step_mean=step,
                 lturb=dx, ilength=nplanes, aturb=round(a.tu / float(rms.mean()), 4))
    print(f'freestream Tu u v w {rms.round(4)} (mean {rms.mean():.4f}), mean velocity {mean.round(5)}; '
          f'aturb {stats["aturb"]} gives Tu {a.tu}')
    print(f'L11 (u along x) {L11x * 1e3:.2f} mm, L22 (v along x) {L22x * 1e3:.2f} mm, '
          f'L22 (v along y) {L22y * 1e3:.2f} mm')
    print(f'span seam max {seam_y:.2e} m/s; stream wrap step {wrap:.3f} vs plane step {step:.3f} m/s')

    # ---- figures
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    damp = damping(z, d99)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    prof = raw[::4].std(axis=(0, 1)) / st['vref'] * 100
    for c, lab in enumerate('uvw'):
        ax[0].plot(prof[:, c] * damp, z * 1e3, label=f"{lab}' (damped)")
    ax[0].axhline(d99 * 1e3, color='k', lw=0.6, ls='--')
    ax[0].axhline(1.5 * d99 * 1e3, color='k', lw=0.6, ls=':')
    ax[0].set_xlabel('rms / vref (%)')
    ax[0].set_ylabel('z (mm)')
    ax[0].set_ylim(0, 25)
    ax[0].legend()
    ax[0].set_title('rms profile (dashed: delta99, dotted: 1.5 delta99)')
    r = np.arange(len(acx)) * dx * 1e3
    ax[1].plot(r[:len(r) // 2], acx[:len(r) // 2])
    ax[1].axhline(0, color='k', lw=0.5)
    ax[1].set_xlabel('r_x (mm)')
    ax[1].set_ylabel('f(r) of u along x')
    ax[1].set_xlim(0, 10 * L11x * 1e3)
    ax[1].set_title(f'L11 = {L11x * 1e3:.2f} mm')
    uu = q[..., ::4, 0]
    E = (np.abs(np.fft.rfft(uu, axis=0)) ** 2).reshape(uu.shape[0] // 2 + 1, -1).mean(1)
    kx = 2 * np.pi * np.arange(len(E)) / Lx
    ax[2].loglog(kx[1:], E[1:])
    kref = kx[len(kx) // 20:len(kx) // 4]
    ax[2].loglog(kref, E[len(kx) // 20] * (kref / kref[0]) ** (-5 / 3), 'k--', lw=0.7, label='-5/3')
    ax[2].axvline(1 / L11x, color='g', lw=0.6, label='1/L11')
    ax[2].axvline(2 * np.pi / (0.0155), color='0.5', lw=0.6, label='2pi/D')
    ax[2].set_ylim(E[1:].max() * 1e-8, E[1:].max() * 3)
    ax[2].set_xlabel('k_x (1/m)')
    ax[2].set_ylabel('E11(k_x) (arb.)')
    ax[2].legend()
    fig.suptitle(f'{name} {a.tag}: Tu {a.tu}, Led {a.led} m, dg {a.dg} m, {a.nper} spans')
    fig.tight_layout()
    fig.savefig(os.path.join(rep, 'box_stats.png'), dpi=110)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.pcolormesh(face[..., 1] * 1e3, face[..., 2] * 1e3, (raw[0, :, :, 0].T * damp[:, None]) / st['vref'],
                  cmap='RdBu_r', vmin=-3 * a.tu, vmax=3 * a.tu, shading='nearest')
    ax.set_aspect('equal')
    ax.set_xlabel('y (mm)')
    ax.set_ylabel('z (mm)')
    ax.set_title("u'/vref on plane 1 (damped)")
    fig.tight_layout()
    fig.savefig(os.path.join(rep, 'plane1_u.png'), dpi=110)
    plt.close('all')

    json.dump(stats, open(os.path.join(rep, 'stats.json'), 'w'), indent=1)
    for f in ('turbin_params_grid.txt', 'out'):
        subprocess.run(['cp', os.path.join(work, f), os.path.join(rep, f)], check=True)

    if not a.no_write:
        # ---- damp and write in read_turbin_plane order: plane, k, stacked j, (u, v, w)
        out = os.path.join(case, 'inflow_turb.dat')
        with open(out, 'wb') as fo:
            for n in range(nplanes):
                (raw[n] * damp[None, :, None]).transpose(1, 0, 2).astype('<f8').tofile(fo)
        size = os.path.getsize(out)
        if size != 24 * nk * njin * nplanes:
            fail(f'{out}: {size} bytes, expected {24 * nk * njin * nplanes}')
        print(f'wrote {out} ({size / 1e9:.2f} GB)')
        print(f'make_dns_case.py: --aturb {stats["aturb"]} --lturb {dx!r} --ilength {nplanes}')
        os.remove(os.path.join(work, 'turb_raw.dat'))
    print(f'done [{time.time() - t0:.0f}s]')


if __name__ == '__main__':
    main()
