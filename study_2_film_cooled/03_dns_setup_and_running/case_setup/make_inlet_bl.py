#!/usr/bin/env python3
"""Blasius inlet profile for 4DNS: writes inlet_bl.txt (z, u, T0, p0).

Same laminar Blasius layer as the STAR cases (starccm/python/blasius_inlet.py,
Re_theta 130 at the inlet, growing to ~180 at the hole), but the edge state is
the DNS one: U_e = vref, T0 = Toin, p0_e = poin (what the 4DNS inlet imposes),
and nu_e from the Sutherland law the solver uses. T0 is constant across the
layer and the static pressure uniform, as in the STAR profile.

    python3 make_inlet_bl.py OUT [--re-theta 130] [--vref 86.2812] [--toin 300]
        [--poin 80000] [--mu-ref 2.5e-4 --t-ref 296.296 --mu-s 110.4]
        [--z-top 0.08] [--dx-hole 0.115475]

Rows: z (m, height above the plate), u (m/s), T0 (K), p0 (Pa, absolute).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'starccm', 'python'))
from blasius_inlet import blasius  # noqa: E402  (same ODE solution as the STAR profile)

GAM, CP = 1.4, 1005.0
R = CP * (GAM - 1) / GAM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--re-theta', type=float, default=130.0)
    ap.add_argument('--vref', type=float, default=86.2812)
    ap.add_argument('--toin', type=float, default=300.0)
    ap.add_argument('--poin', type=float, default=80000.0)
    ap.add_argument('--mu-ref', type=float, default=2.5e-4)
    ap.add_argument('--t-ref', type=float, default=296.296)
    ap.add_argument('--mu-s', type=float, default=110.4)
    ap.add_argument('--z-top', type=float, default=0.08, help='last row, above the domain top')
    ap.add_argument('--dx-hole', type=float, default=14.9 * 0.00775, help='inlet to hole distance (m)')
    a = ap.parse_args()

    ue = a.vref
    te = a.toin - ue ** 2 / (2 * CP)
    pe = a.poin * (te / a.toin) ** (GAM / (GAM - 1))
    mu_e = a.mu_ref * (te / a.t_ref) ** 1.5 * (a.t_ref + a.mu_s) / (te + a.mu_s)
    nu = mu_e / (pe / (R * te))
    x_v = (a.re_theta / 0.664) ** 2 * nu / ue
    scale = np.sqrt(nu * x_v / ue)

    eta, fp = blasius()
    z = np.concatenate([eta * scale, [a.z_top]])
    u = ue * np.concatenate([fp, [1.0]])
    t = a.toin - u ** 2 / (2 * CP)
    p0 = pe * (a.toin / t) ** (GAM / (GAM - 1))
    keep = np.unique(np.concatenate([np.arange(0, len(z) - 1, 25), [len(z) - 2, len(z) - 1]]))

    with open(a.out, 'w') as f:
        f.write(f'{len(keep)}\n')
        for i in keep:
            f.write(f'{z[i]:.10e} {u[i]:.10e} {a.toin:.10e} {p0[i]:.10e}\n')
    re_x_hole = (x_v + a.dx_hole) * ue / nu
    print(f'edge: U_e {ue:.3f} m/s, T_e {te:.3f} K, p_e {pe:.1f} Pa, mu_e {mu_e:.4e}, nu_e {nu:.4e}')
    print(f'virtual origin {x_v * 1e3:.1f} mm upstream of the inlet; delta99 at inlet {4.91 * scale * 1e3:.2f} mm')
    print(f'Re_theta: inlet {a.re_theta:.0f}, at +{a.dx_hole * 1e3:.1f} mm (Blasius) {0.664 * np.sqrt(re_x_hole):.1f}')
    print(f'{len(keep)} rows -> {os.path.abspath(a.out)}')


if __name__ == '__main__':
    main()
