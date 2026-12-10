"""
u_tau and resolution targets for the 7-7-7 plate-plane mesh.

Plan step 3. Produces the viscous length scale at the hole, and from it the
points-per-D that each wall-unit target implies.

FLOW CONDITIONS
---------------
Taken from ../case_params.txt (one level up from python/). The decisive result is that Re_D follows
from a DIMENSIONLESS pair given there:

    Re_D = Re_theta_hole / (theta/D) = 180.2 / 0.11963 = 1506

with theta/D obtained from  D/d99 = 1.11008  and the Blasius ratio
d99/theta = 7.53. This is independent of the physical hole diameter, so it
holds whether D is the 4.847 mm of case_params.txt or the 7.75 mm of the
mesh being built. Cross-checked against nu = mu_ref_base/roin, which gives
Re_D = 1506.02 -- agreement to 0.02%.

Other consistency checks on case_params.txt, all passing:
    Re_theta_inlet  = 0.664*sqrt(Rex_inlet) = 150.00   (stated 150)
    d99/theta inlet = 0.0136364/0.00181091  =   7.530  (Blasius 7.53)
    x_hole - x_inlet = 0.273057 (norm)                 (xtrip = 0.272727)

So the hole sits exactly at the trip station and at the Mach peak, and the
approach layer is LAMINAR Blasius from the inlet (Re_theta = 150) to the
hole (Re_theta = 180.2), where tripMode 4 with rtrip = D/2 transitions it.

    M_in = 0.25, T0 = 300 K, p0 = 80 kPa, v_in = 86.28 m/s
    BR = 1, DR = 1.5  ->  VR = BR/DR = 0.667

NOTE VR < 1. A low-momentum jet produces a weaker cf spike than the VR=1.5
case, so the PEAK_CF_FACTOR below is likely conservative. It remains the
single largest lever on the point counts and should be replaced with a
measured value from the first run.

BENCHMARK, FOR REFERENCE ONLY
-----------------------------
Schroeder & Thole, J. Turbomach. 144(12) 121003 (2022), Table 3:
a TRIPPED TURBULENT approach layer at Re_theta = 670, H = 1.45,
theta/D = 0.14, u_tau = 0.5 m/s at U_inf = 10 m/s, Re_tau = 315.
Bin & Yang's DNS matches those conditions. This case is a different,
lower-Re regime with a laminar approach, so their PHYSICAL spacings do not
transfer. Their wall-unit targets do, since Delta+ is Re-independent.
"""

import numpy as np

# ---- from case_params.txt ------------------------------------------------
RE_THETA_HOLE   = 180.2
D_OVER_D99_HOLE = 1.11008
RE_THETA_INLET  = 150.0
M_IN, BR, DR    = 0.25, 1.0, 1.5

# ---- mesh geometry, from the dimensioning plan ---------------------------
D       = 7.75e-3
X_INLET, X_EXIT, SPAN = -15.0, 25.0, 6.0

# ---- design knobs --------------------------------------------------------
TARGETS = {"dx_plus": 10.0, "dy_plus": 5.0, "dz_plus": 1.0}
PEAK_CF_FACTOR  = 2.5     # cf multiplier at the hole/jet vs the flat plate
RE_THETA_DOWN   = 300.0   # turbulent state downstream of the trip

BLASIUS_D99_OVER_THETA = 5.0 / 0.664      # 7.530


def cf_blasius(Re_theta):
    """Laminar. cf = 0.664/sqrt(Re_x), Re_theta = 0.664 sqrt(Re_x)."""
    return 0.664 ** 2 / Re_theta


def cf_turbulent(Re_theta):
    """cf = 0.024 Re_theta^-1/4."""
    return 0.024 * Re_theta ** -0.25


def lv_over_D(Re_D, cf):
    return 1.0 / (Re_D * np.sqrt(cf / 2.0))


def derive_Re_D():
    d99_over_D   = 1.0 / D_OVER_D99_HOLE
    theta_over_D = d99_over_D / BLASIUS_D99_OVER_THETA
    return RE_THETA_HOLE / theta_over_D, theta_over_D, d99_over_D


def main():
    Re_D, theta_over_D, d99_over_D = derive_Re_D()

    print("=" * 74)
    print("DERIVED FLOW STATE AT THE HOLE")
    print("=" * 74)
    print(f"  Re_theta at hole       {RE_THETA_HOLE:10.1f}")
    print(f"  d99/D                  {d99_over_D:10.5f}")
    print(f"  theta/D                {theta_over_D:10.5f}")
    print(f"  Re_D                   {Re_D:10.1f}   <- dimensionless route")
    print(f"  M_in                   {M_IN:10.2f}")
    print(f"  BR / DR / VR           {BR:5.2f} /{DR:5.2f} /{BR/DR:6.3f}")

    states = {
        "approach": ("laminar approach, Re_th=%.0f" % RE_THETA_HOLE,
                     cf_blasius(RE_THETA_HOLE)),
        "down":     ("turbulent, Re_th=%.0f downstream" % RE_THETA_DOWN,
                     cf_turbulent(RE_THETA_DOWN)),
        "peak":     ("x%.1f peak cf at hole/jet" % PEAK_CF_FACTOR,
                     cf_turbulent(RE_THETA_DOWN) * PEAK_CF_FACTOR ** 2),
    }

    print()
    print("=" * 74)
    print("VISCOUS LENGTH BY STATE")
    print("=" * 74)
    print(f"  {'state':<34} {'cf':>10} {'u_tau/U':>8} {'l_v/D':>10} {'l_v[um]':>9}")
    print("  " + "-" * 72)
    for _, (name, cf) in states.items():
        L = lv_over_D(Re_D, cf)
        print(f"  {name:<34} {cf:10.4e} {np.sqrt(cf/2):8.4f} "
              f"{L:10.4e} {L*D*1e6:9.2f}")

    L = lv_over_D(Re_D, states["peak"][1])
    print()
    print("=" * 74)
    print(f"POINT COUNTS ON THE BINDING STATE ({states['peak'][0]})")
    print("=" * 74)
    for name, tgt in TARGETS.items():
        print(f"  {name:<9} <= {tgt:5.1f}  ->  {1.0/(tgt*L):8.1f} pts/D"
              f"   (spacing {tgt*L*D*1e6:8.2f} um = {tgt*L:.5f} D)")

    nx = (X_EXIT - X_INLET) / (TARGETS["dx_plus"] * L)
    ny = SPAN / (TARGETS["dy_plus"] * L)
    print()
    print(f"  uniform-spacing plate plane (upper bound, no stretching):")
    print(f"    ni ~ {nx:7.0f} over {X_EXIT-X_INLET:.0f}D")
    print(f"    nj ~ {ny:7.0f} over {SPAN:.0f}D")
    print(f"    ni*nj ~ {nx*ny/1e6:5.2f} M")
    for nk in (150, 200, 250, 300):
        print(f"    with nk = {nk:3d}  ->  {nx*ny*nk/1e6:7.1f} M points total")

    print()
    print("  sensitivity to the peak-cf factor (the largest single lever):")
    print(f"    {'factor':>7} {'l_v/D':>10} {'pts/D @dx+10':>13} {'ni*nj [M]':>11}")
    for f in (1.0, 1.5, 2.0, 2.5, 3.0):
        Lf = lv_over_D(Re_D, cf_turbulent(RE_THETA_DOWN) * f ** 2)
        nxf = (X_EXIT - X_INLET) / (TARGETS["dx_plus"] * Lf)
        nyf = SPAN / (TARGETS["dy_plus"] * Lf)
        print(f"    {f:7.1f} {Lf:10.4e} {1.0/(TARGETS['dx_plus']*Lf):13.1f}"
              f" {nxf*nyf/1e6:11.2f}")

    print()
    print("=" * 74)
    print("CAVEATS")
    print("=" * 74)
    print(f"  - PEAK_CF_FACTOR = {PEAK_CF_FACTOR} is a PLACEHOLDER and dominates the")
    print("    totals. VR = 0.67 here, so it is probably conservative. Replace it")
    print("    with a measured peak cf from the first 4DNS run.")
    print("  - M = 0.25: compressibility on wall units is ~1%. Ignored.")
    print("  - 4th-order Tam & Webb tolerates slightly coarser spacing than a")
    print("    2nd-order scheme, but is more sensitive to SPACING JUMPS.")
    print("  - Final proof is the Delta/eta map, which needs a solution.")


if __name__ == "__main__":
    main()
