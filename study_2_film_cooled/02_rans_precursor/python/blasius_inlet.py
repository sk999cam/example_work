"""Blasius total-pressure profile for the freestream stagnation inlet.

The inlet is a stagnation inlet, so the approach boundary layer is imposed as
a total-pressure profile p0(z) = p_e (1 + (g-1)/2 M(z)^2)^(g/(g-1)) with
u(z) = U_e f'(eta), eta = z sqrt(U_e / (nu x_v)), T0 = 300 K constant
(adiabatic laminar layer at M 0.24), static pressure uniform across the layer.
The virtual origin x_v gives Re_theta = RE_THETA_IN at the inlet; a laminar
layer then grows to ~180 at the hole, 15D downstream.

Edge state at the inlet from the converged rans_5M run (inlet Mach 0.2412).
Writes starccm/macros/blasius_inlet.csv: z (m), p0 (Pa gauge, ref 76596.2 Pa).

usage: python blasius_inlet.py [Re_theta_inlet]     (default 130)
"""
import os
import sys

import numpy as np

GAM, CP = 1.4, 1005.0
R = CP * (GAM - 1) / GAM
MU = 2.5e-4
P0, T0 = 80000.0, 300.0          # freestream total (abs)
P_REF = 76596.2                  # reference pressure
M_E = 0.2412                     # inlet edge Mach, converged rans_5M
D = 0.00775
X_INLET, X_HOLE = -14.9 * D, 0.0
Z_TOP = 0.08                     # above the domain top (0.0775 m)

HERE = os.path.dirname(os.path.abspath(__file__))


def blasius(eta_max=10.0, n=20001):
    """f''' + f f''/2 = 0, f(0) = f'(0) = 0, f'(inf) = 1 (RK4, f''(0) = 0.332057)."""
    eta = np.linspace(0, eta_max, n)
    h = eta[1] - eta[0]
    y = np.array([0.0, 0.0, 0.332057336])
    out = np.empty((n, 3))

    def rhs(v):
        return np.array([v[1], v[2], -0.5 * v[0] * v[2]])

    for i in range(n):
        out[i] = y
        k1 = rhs(y)
        k2 = rhs(y + h / 2 * k1)
        k3 = rhs(y + h / 2 * k2)
        k4 = rhs(y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return eta, out[:, 1]


def main(re_theta_in):
    te = T0 / (1 + (GAM - 1) / 2 * M_E ** 2)
    pe = P0 / (1 + (GAM - 1) / 2 * M_E ** 2) ** (GAM / (GAM - 1))
    ue = M_E * np.sqrt(GAM * R * te)
    nu = MU / (pe / (R * te))
    x_v = (re_theta_in / 0.664) ** 2 * nu / ue          # Blasius: Re_theta = 0.664 sqrt(Re_x)
    scale = np.sqrt(nu * x_v / ue)                      # z = eta * scale

    eta, fp = blasius()
    z = np.concatenate([eta * scale, [Z_TOP]])
    fp = np.concatenate([fp, [1.0]])
    u = ue * fp
    t = T0 - u ** 2 / (2 * CP)
    m = u / np.sqrt(GAM * R * t)
    p0 = pe * (1 + (GAM - 1) / 2 * m ** 2) ** (GAM / (GAM - 1))

    # thin the table: every point near the wall, coarser outside the layer
    keep = np.unique(np.concatenate([np.arange(0, len(z), 25), [len(z) - 2, len(z) - 1]]))
    path = os.path.join(HERE, os.pardir, "macros", "blasius_inlet.csv")
    with open(path, "w") as f:
        f.write("z,p0\n")
        for i in keep:
            f.write(f"{z[i]:.9e},{p0[i] - P_REF:.6f}\n")

    re_x_hole = (x_v + (X_HOLE - X_INLET)) * ue / nu
    d99 = 4.91 * scale
    print(f"edge: M {M_E}, U_e {ue:.2f} m/s, T_e {te:.2f} K, p_e {pe:.1f} Pa abs, nu {nu:.4e}")
    print(f"virtual origin {x_v * 1e3:.1f} mm upstream of the inlet; delta99 at inlet {d99 * 1e3:.2f} mm")
    print(f"Re_theta: inlet {re_theta_in:.0f}, hole (Blasius) {0.664 * np.sqrt(re_x_hole):.0f}")
    print(f"p0 gauge: wall {p0[0] - P_REF:.1f} Pa, edge {p0[-1] - P_REF:.1f} Pa; {len(keep)} rows -> {os.path.abspath(path)}")


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 130.0)
