"""Boundary-layer and film-cooling post-processing of a STAR-CCM+ RANS case.

Reads the CSVs written by macros/PostProcess.java into starccm/<case>/post/:
  bl_c_xD<x>.csv   wall-normal probe on the centreline (y = 0)
  bl_m_xD<x>.csv   wall-normal probe at mid-pitch (y = 0.485 S), downstream only
  wall_plate.csv   plate faces: eta, wall shear x, y+, T, rho

Per station: the boundary-layer edge z_e is the outermost height where |du/dz|
is still above 0.1 % of its wall value, plus 0.25 mm; U_e = u(z_e). The
freestream is not uniform (inlet development, jet blockage: ~1 % over the probe),
so taking U_e at the probe top would bias delta99 and theta. Then delta99,
compressible displacement and momentum thickness (delta*, theta, integrated
0..z_e), H = delta*/theta,
Re_theta, cf and u_tau from the plate wall shear nearest the station.
State check: cf and H against laminar (Blasius) and turbulent correlations.

usage: python bl_post.py <case> [post folder]    e.g. python bl_post.py rans_5M post_BR117
Writes <post>/bl_summary.csv, <post>/bl_summary.md and <post>/fig_*.png.
fig_bl_whole_domain.png: development over the whole plate, centreline and
mid-pitch. The laminar reference uses the virtual origin that matches Re_theta
at the first station (so it holds for a Blasius inlet profile too).
"""
import csv
import glob
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

D = 0.00775          # metering hole diameter (m)
S = 6 * D            # pitch (m)
MU = 2.5e-4          # Pa s, constant (case_params.txt)
T0_FS, T0_C = 300.0, 199.02
RE_THETA_TARGET = 180.0
KAPPA, B = 0.41, 5.0

HERE = os.path.dirname(os.path.abspath(__file__))


def read_csv(path):
    with open(path) as f:
        r = csv.reader(f)
        head = next(r)
        rows = np.array([[float(v) for v in row] for row in r])
    cols = {}
    for i, h in enumerate(head):
        key = re.sub(r"\s*\(.*\)$", "", h).strip()
        cols[key] = rows[:, i]
    return cols


def station(path, wall):
    p = read_csv(path)
    order = np.argsort(p["Z"])
    z = p["Z"][order]
    u = p["Velocity[i]"][order]
    rho = p["Density"][order]
    T = p["Temperature"][order]
    k = p["Turbulent Kinetic Energy"][order]
    tvr = p["Turbulent Viscosity Ratio"][order]
    x, y = p["X"][0], p["Y"][0]

    # boundary-layer edge: the outermost height where |du/dz| is still above
    # 0.1 % of its wall value, plus 0.25 mm. Searching down from the top keeps
    # the outer edge of a jet-affected profile (two shear layers) as the edge.
    g = np.abs(np.gradient(u, z))
    thr = 1e-3 * g[:3].max()
    span = max(1, int(round(2.5e-4 / (z[1] - z[0]))))
    above = np.nonzero(g >= thr)[0]
    ie = min(len(z) - 1, above.max() + span) if len(above) else len(z) - 1
    ze = z[ie]
    ue, rhoe = u[ie], rho[ie]
    i99 = np.argmax(u >= 0.99 * ue) if np.any(u >= 0.99 * ue) else len(u) - 1
    # interpolate the 0.99 crossing
    if i99 > 0:
        z99 = np.interp(0.99 * ue, [u[i99 - 1], u[i99]], [z[i99 - 1], z[i99]])
    else:
        z99 = z[0]
    m = z <= ze
    f = rho[m] * u[m] / (rhoe * ue)
    dstar = np.trapz(1 - f, z[m])
    theta = np.trapz(f * (1 - u[m] / ue), z[m])

    # wall shear: plate faces within half a cell of the probe's y, nearest x
    sel = np.abs(wall["Y"] - y) < 0.004
    j = np.argmin(np.hypot(wall["X"][sel] - x, wall["Y"][sel] - y))
    tw = wall["Wall Shear Stress[i]"][sel][j]
    rhow = wall["Density"][sel][j]
    cf = tw / (0.5 * rhoe * ue ** 2)
    utau = np.sqrt(abs(tw) / rhow)

    return dict(name=os.path.basename(path)[:-4], x=x, y=y, xD=x / D,
                z=z, u=u, rho=rho, T=T, k=k, tvr=tvr, ze=ze,
                ue=ue, rhoe=rhoe, overshoot=u.max() / ue,
                d99=z99, dstar=dstar, theta=theta, H=dstar / theta,
                Re_theta=rhoe * ue * theta / MU, cf=cf, tw=tw, utau=utau, rhow=rhow,
                kmax=k[z <= max(z99, 1e-4)].max(), tvrmax=tvr[z <= max(z99, 1e-4)].max())


def binned(x, v, edges, stat=np.mean):
    out = np.full(len(edges) - 1, np.nan)
    idx = np.digitize(x, edges) - 1
    for i in range(len(out)):
        m = idx == i
        if m.any():
            out[i] = stat(v[m])
    return 0.5 * (edges[1:] + edges[:-1]), out


DOWNSTREAM_PROFILES = (3, 5, 10, 15, 20, 24)    # x/D columns in fig_downstream_profiles


def lateral_mean(x, y, v, edges):
    """Spanwise-weighted mean of v in each x bin: faces at one y are averaged,
    then each y is weighted by its share of the span (the plate mesh is finer
    near the hole, so a plain face mean over-weights the jet core)."""
    out = np.full(len(edges) - 1, np.nan)
    idx = np.digitize(x, edges) - 1
    for i in range(len(out)):
        m = idx == i
        if m.sum() < 3:
            continue
        yy = np.round(y[m], 7)
        uy, inv = np.unique(yy, return_inverse=True)
        vy = np.bincount(inv, v[m]) / np.bincount(inv)
        wy = np.gradient(uy) if len(uy) > 1 else np.ones(1)
        out[i] = np.sum(vy * wy) / np.sum(wy)
    return 0.5 * (edges[1:] + edges[:-1]), out


def main(case, folder="post"):
    post = os.path.join(HERE, os.pardir, case, folder)
    wall = read_csv(os.path.join(post, "wall_plate.csv"))
    x_in = wall["X"].min()                       # inlet (uniform-flow origin)

    up = sorted((station(p, wall) for p in glob.glob(os.path.join(post, "bl_c_xD-*.csv"))),
                key=lambda s: s["x"])
    dn_c = sorted((station(p, wall) for p in glob.glob(os.path.join(post, "bl_c_xD[0-9]*.csv"))),
                  key=lambda s: s["x"])
    mid = sorted((station(p, wall) for p in glob.glob(os.path.join(post, "bl_m_xD*.csv"))),
                 key=lambda s: s["x"])
    dn_m = [s for s in mid if s["x"] > 0]
    allst = up + dn_c + [s for s in mid if s["x"] <= 0] + dn_m

    # ---------------------------------------------------------------- tables
    keys = ["name", "xD", "ze", "ue", "d99", "dstar", "theta", "H", "Re_theta", "cf", "utau",
            "kmax", "tvrmax", "overshoot"]
    with open(os.path.join(post, "bl_summary.csv"), "w") as f:
        f.write(",".join(keys) + "\n")
        for s in allst:
            f.write(",".join(str(s[k]) for k in keys) + "\n")

    def lam_cf(rt):
        return 0.441 / rt                         # Blasius: cf = 0.441 / Re_theta

    def turb_cf(rt):
        return 0.024 * rt ** -0.25                # as in dimensioning/utau_estimate.py

    # Re_theta at the hole: extrapolate the upstream trend to x = 0
    xs = np.array([s["x"] for s in up])
    rts = np.array([s["Re_theta"] for s in up])
    fit = np.polyfit(xs[-4:], rts[-4:], 1)
    rt_hole = np.polyval(fit, 0.0)

    lines = ["# Boundary layer summary: " + case, "",
             f"Inlet (plate start) x = {x_in:.4f} m = {x_in / D:.1f} D. "
             f"U_e at the last upstream station {up[-1]['ue']:.2f} m/s.", "",
             f"**Re_theta at the hole (x = 0, linear extrapolation of x/D = -6..-2): "
             f"{rt_hole:.0f}** (target {RE_THETA_TARGET:.0f}); "
             f"at x/D = -2: {up[-1]['Re_theta']:.0f}.", "",
             "| station | x/D | z_e mm | U_e m/s | δ99 mm | δ* mm | θ mm | H | Re_θ | cf ×1e3 | "
             "cf_lam ×1e3 | cf_turb ×1e3 | k_max/U_e² ×1e3 | ν_t/ν max |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in allst:
        lines.append(
            f"| {s['name']} | {s['xD']:.0f} | {s['ze'] * 1e3:.1f} | {s['ue']:.2f} | {s['d99'] * 1e3:.2f} | "
            f"{s['dstar'] * 1e3:.3f} | {s['theta'] * 1e3:.3f} | {s['H']:.2f} | "
            f"{s['Re_theta']:.0f} | {s['cf'] * 1e3:.3f} | {lam_cf(s['Re_theta']) * 1e3:.3f} | "
            f"{turb_cf(s['Re_theta']) * 1e3:.3f} | {s['kmax'] / s['ue'] ** 2 * 1e3:.3f} | "
            f"{s['tvrmax']:.1f} |")
    lines += ["", "Laminar (Blasius): H = 2.59, cf = 0.441/Re_θ. Turbulent: H ≈ 1.4, "
              "cf = 0.024 Re_θ^-1/4. Downstream centreline profiles pass through the jet, "
              "so their δ99/H describe the jet-affected layer, not a canonical boundary layer."]
    with open(os.path.join(post, "bl_summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---------------------------------------------------------- development
    xD_up = np.array([s["xD"] for s in up])
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    a = ax[0, 0]
    a.plot(xD_up, [s["d99"] * 1e3 for s in up], "o-", label="δ99 (RANS)")
    xx = np.linspace(x_in + 1e-4, 0, 200)
    rex = up[-1]["rhoe"] * up[-1]["ue"] * (xx - x_in) / MU
    a.plot(xx / D, 5.0 * (xx - x_in) / np.sqrt(rex) * 1e3, "--", label="laminar 5x/√Re_x")
    a.plot(xx / D, 0.37 * (xx - x_in) * rex ** -0.2 * 1e3, ":", label="turbulent 0.37x Re_x^-0.2")
    a.set_ylabel("δ99 (mm)")
    a.legend(fontsize=8)
    a = ax[0, 1]
    a.plot(xD_up, [s["dstar"] * 1e3 for s in up], "o-", label="δ*")
    a.plot(xD_up, [s["theta"] * 1e3 for s in up], "s-", label="θ")
    a.set_ylabel("thickness (mm)")
    a.legend(fontsize=8)
    a = ax[1, 0]
    a.plot(xD_up, [s["H"] for s in up], "o-")
    a.axhline(2.59, ls="--", c="k", lw=0.8)
    a.axhline(1.4, ls=":", c="k", lw=0.8)
    a.text(xD_up[0], 2.52, "laminar 2.59", fontsize=8)
    a.text(xD_up[0], 1.43, "turbulent ~1.4", fontsize=8)
    a.set_ylabel("H = δ*/θ")
    a = ax[1, 1]
    a.plot(xD_up, rts, "o-", label="Re_θ")
    a.plot([xD_up[-4], 0], np.polyval(fit, [xs[-4], 0]), "--", c="C0", lw=0.8)
    a.plot(0, rt_hole, "o", mfc="none", c="C0", label=f"extrapolated to hole: {rt_hole:.0f}")
    a.axhline(RE_THETA_TARGET, ls="--", c="r", lw=0.8, label="target 180")
    a.set_ylabel("Re_θ")
    a.legend(fontsize=8)
    for a in ax.flat:
        a.set_xlabel("x/D")
        a.grid(alpha=0.3)
    fig.suptitle(f"{case}: approach boundary layer development (centreline, upstream of hole)")
    fig.tight_layout()
    fig.savefig(os.path.join(post, "fig_bl_development.png"), dpi=130)

    # ---------------------------------------------------------------- state
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    a = ax[0]
    rt = np.linspace(20, 600, 200)
    a.loglog(rt, lam_cf(rt), "--k", lw=0.8, label="laminar 0.441/Re_θ")
    a.loglog(rt, turb_cf(rt), ":k", lw=0.8, label="turbulent 0.024 Re_θ^-1/4")
    a.loglog(rts, [s["cf"] for s in up], "o-", label="RANS upstream")
    for s in up:
        a.annotate(f"{s['xD']:.0f}", (s["Re_theta"], s["cf"]), fontsize=7)
    a.set_xlabel("Re_θ")
    a.set_ylabel("cf")
    a.legend(fontsize=8)
    a.set_title("skin friction vs Re_θ (labels: x/D)")
    a = ax[1]
    a.plot(xD_up, [s["tvrmax"] for s in up], "o-")
    a.set_xlabel("x/D")
    a.set_ylabel("max ν_t/ν in the boundary layer")
    a.set_title("eddy viscosity in the approach layer")
    a = ax[2]
    a.plot(xD_up, [s["kmax"] / s["ue"] ** 2 * 1e3 for s in up], "o-")
    a.set_xlabel("x/D")
    a.set_ylabel("max k/U_e² ×1e3")
    a.set_title("peak TKE in the approach layer")
    for a in ax.flat:
        a.grid(alpha=0.3, which="both")
    fig.suptitle(f"{case}: boundary layer state")
    fig.tight_layout()
    fig.savefig(os.path.join(post, "fig_bl_state.png"), dpi=130)

    # ------------------------------------------------------------- profiles
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    cmap = plt.get_cmap("viridis")
    for i, s in enumerate(up):
        c = cmap(i / max(1, len(up) - 1))
        lab = f"x/D={s['xD']:.0f}"
        ax[0].plot(s["u"] / s["ue"], s["z"] * 1e3, c=c, label=lab)
        zp = s["z"] * s["utau"] * s["rhow"] / MU
        ax[1].semilogx(zp[1:], s["u"][1:] / s["utau"], c=c, label=lab)
        ax[2].plot(s["k"] / s["ue"] ** 2 * 1e3, s["z"] * 1e3, c=c, label=lab)
    zp = np.logspace(-1, 3, 200)
    ax[1].semilogx(zp, zp, "--k", lw=0.8, label="u⁺ = z⁺")
    ax[1].semilogx(zp[zp > 10], np.log(zp[zp > 10]) / KAPPA + B, ":k", lw=0.8, label="log law")
    ax[0].set_xlabel("u/U_e"); ax[0].set_ylabel("z (mm)"); ax[0].set_ylim(0, 6)
    ax[1].set_xlabel("z⁺"); ax[1].set_ylabel("u⁺"); ax[1].set_xlim(0.3, 300); ax[1].set_ylim(0, 30)
    ax[2].set_xlabel("k/U_e² ×1e3"); ax[2].set_ylabel("z (mm)"); ax[2].set_ylim(0, 6)
    for a in ax:
        a.grid(alpha=0.3, which="both")
    ax[0].legend(fontsize=7)
    fig.suptitle(f"{case}: approach boundary layer profiles (centreline)")
    fig.tight_layout()
    fig.savefig(os.path.join(post, "fig_bl_profiles_upstream.png"), dpi=130)

    # ------------------------------------------------- whole domain development
    whole_domain(case, post, up + dn_c, mid, x_in)

    # ----------------------------------------------- downstream: jet vs mid-pitch
    pick = lambda lst: [s for s in lst if round(s["xD"]) in DOWNSTREAM_PROFILES]
    pc, pm = pick(dn_c), pick(dn_m)
    n = len(pc)
    fig, ax = plt.subplots(3, n, figsize=(3.2 * n, 10), sharey=True)
    for j, (c, m) in enumerate(zip(pc, pm)):
        for s, ls, lab in ((c, "-", "centreline"), (m, "--", "mid-pitch")):
            th = (T0_FS - s["T"]) / (T0_FS - T0_C)
            ax[0, j].plot(s["u"] / s["ue"], s["z"] * 1e3, ls, label=lab)
            ax[1, j].plot(s["k"] / s["ue"] ** 2 * 1e3, s["z"] * 1e3, ls, label=lab)
            ax[2, j].plot(th, s["z"] * 1e3, ls, label=lab)
        ax[0, j].set_title(f"x/D = {c['xD']:.0f}")
        ax[0, j].set_xlabel("u/U_e"); ax[1, j].set_xlabel("k/U_e² ×1e3"); ax[2, j].set_xlabel("(T0∞−T)/(T0∞−T0c)\n(static T: freestream ≈ 0.037)")
        for a in ax[:, j]:
            a.grid(alpha=0.3)
            a.set_ylim(0, 25)
    for a in ax[:, 0]:
        a.set_ylabel("z (mm)")
    ax[0, 0].legend(fontsize=8)
    fig.suptitle(f"{case}: downstream profiles, through the jet (centreline) and between jets (mid-pitch)")
    fig.tight_layout()
    fig.savefig(os.path.join(post, "fig_downstream_profiles.png"), dpi=110)

    # ------------------------------------------------------------- wall: eta, cf, y+
    xw, yw = wall["X"], wall["Y"]
    edges = np.arange(x_in, xw.max() + 1e-9, 0.25 * D)
    xc, eta_lat = lateral_mean(xw, yw, wall["eta"], edges)
    cl = np.abs(yw) < 0.15 * D
    mp = np.abs(np.abs(yw) - 0.5 * S) < 0.15 * D
    _, eta_cl = binned(xw[cl], wall["eta"][cl], edges)
    rho_e, ue = up[-1]["rhoe"], up[-1]["ue"]
    _, cf_cl = binned(xw[cl], wall["Wall Shear Stress[i]"][cl] / (0.5 * rho_e * ue ** 2), edges)
    _, cf_mp = binned(xw[mp], wall["Wall Shear Stress[i]"][mp] / (0.5 * rho_e * ue ** 2), edges)
    _, yp_max = binned(xw, wall["Wall Y+"], edges, np.max)

    fig, ax = plt.subplots(3, 1, figsize=(11, 11), sharex=True)
    x_te = xw[(np.abs(yw) < 0.15 * D) & (xw > 0)].min()   # first plate face downstream of the hole
    m = (xc > x_te) & np.isfinite(eta_lat) & np.isfinite(eta_cl)
    ax[0].plot(xc[m] / D, eta_cl[m], label="centreline")
    ax[0].plot(xc[m] / D, eta_lat[m], label="laterally averaged (from hole trailing edge)")
    ax[0].set_ylabel("adiabatic effectiveness η")
    ax[0].legend()
    f1, f2 = np.isfinite(cf_cl), np.isfinite(cf_mp)
    ax[1].plot(xc[f1] / D, cf_cl[f1] * 1e3, label="centreline")
    ax[1].plot(xc[f2] / D, cf_mp[f2] * 1e3, label="mid-pitch")
    ax[1].axhline(0, c="k", lw=0.6)
    ax[1].set_ylabel("cf ×1e3 (from τ_w,x)")
    ax[1].legend()
    f3 = np.isfinite(yp_max)
    ax[2].plot(xc[f3] / D, yp_max[f3])
    ax[2].axhline(1, ls="--", c="r", lw=0.8)
    ax[2].set_ylabel("max wall y⁺ (plate)")
    ax[2].set_xlabel("x/D")
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle(f"{case}: plate quantities")
    fig.tight_layout()
    fig.savefig(os.path.join(post, "fig_plate.png"), dpi=130)
    print("figures written to", os.path.abspath(post))


def whole_domain(case, post, cl, mid, x_in):
    """delta99, delta*/theta, H, Re_theta, cf, turbulence vs x/D over the plate."""
    hole = (-1.01, 2.37)                                  # hole opening on the centreline, x/D
    fig, ax = plt.subplots(3, 2, figsize=(14, 12), sharex=True)
    series = (("centreline (through the jet)", cl, "C0"), ("mid-pitch (between jets)", mid, "C1"))
    for label, st, c in series:
        ok = [s for s in st if s["ze"] < 0.039]            # an edge was found below the probe top
        xd = np.array([s["xD"] for s in ok])
        g = lambda k: np.array([s[k] for s in ok])
        # split the centreline at the hole so the line does not bridge it
        seg = [xd < hole[0], xd > hole[1]] if st is cl else [np.ones_like(xd, bool)]
        for i, m in enumerate(seg):
            kw = dict(c=c, label=label if i == 0 else None)
            ax[0, 0].plot(xd[m], g("d99")[m] * 1e3, "o-", ms=3, **kw)
            ax[0, 1].plot(xd[m], g("theta")[m] * 1e3, "o-", ms=3, **kw)
            ax[0, 1].plot(xd[m], g("dstar")[m] * 1e3, "--", c=c, lw=1)
            ax[1, 0].plot(xd[m], g("H")[m], "o-", ms=3, **kw)
            ax[1, 1].plot(xd[m], g("Re_theta")[m], "o-", ms=3, **kw)
            ax[2, 0].plot(xd[m], g("cf")[m] * 1e3, "o-", ms=3, **kw)
            ax[2, 1].plot(xd[m], g("tvrmax")[m], "o-", ms=3, **kw)
            ax[2, 0].plot(xd[m], 0.441 / g("Re_theta")[m] * 1e3, ":", c=c, lw=1)
            ax[2, 0].plot(xd[m], 0.024 * g("Re_theta")[m] ** -0.25 * 1e3, "-.", c=c, lw=0.8)
        bad = [s for s in st if s["ze"] >= 0.039]
        if bad:
            ax[0, 0].plot([s["xD"] for s in bad], [0] * len(bad), "x", c=c,
                          label="no edge found (jet)")

    # laminar reference from the virtual origin matching the first mid-pitch station
    s0 = mid[0]
    nu = MU / s0["rhoe"]
    x0 = s0["x"] - (s0["Re_theta"] / 0.664) ** 2 * nu / s0["ue"]
    xx = np.linspace(s0["x"], 25 * D, 300)
    rex = s0["ue"] * (xx - x0) / nu
    ax[0, 0].plot(xx / D, 5.0 * (xx - x0) / np.sqrt(rex) * 1e3, "k:", lw=1,
                  label=f"Blasius, virtual origin x/D = {x0 / D:.1f}")
    ax[1, 1].plot(xx / D, 0.664 * np.sqrt(rex), "k:", lw=1, label="Blasius")
    ax[1, 1].axhline(RE_THETA_TARGET, c="r", ls="--", lw=0.8, label="target 180 at hole")
    ax[1, 0].axhline(2.59, c="k", ls=":", lw=0.8)
    ax[1, 0].axhline(1.4, c="k", ls="-.", lw=0.8)
    ax[1, 0].text(-14, 2.62, "laminar 2.59", fontsize=8)
    ax[1, 0].text(-14, 1.33, "turbulent ~1.4", fontsize=8)
    ax[1, 0].set_ylim(1.0, 3.5)
    ax[2, 0].axhline(0, c="k", lw=0.6)
    ax[2, 0].text(-14, 0.3, "dotted: laminar 0.441/Re_θ   dash-dot: turbulent 0.024 Re_θ^-1/4",
                  fontsize=8)

    ax[0, 0].set_ylabel("δ99 (mm)")
    ax[0, 1].set_ylabel("θ (mm, solid)   δ* (mm, dashed)")
    ax[1, 0].set_ylabel("H = δ*/θ")
    ax[1, 1].set_ylabel("Re_θ")
    ax[2, 0].set_ylabel("cf ×1e3")
    ax[2, 1].set_ylabel("max ν_t/ν in the layer")
    for a in ax.flat:
        a.axvspan(*hole, color="0.85", zorder=0)
        a.grid(alpha=0.3)
    for a in ax[2]:
        a.set_xlabel("x/D   (grey: hole opening)")
    ax[0, 0].legend(fontsize=8)
    ax[1, 1].legend(fontsize=8)
    fig.suptitle(f"{case}: boundary layer development over the whole plate")
    fig.tight_layout()
    fig.savefig(os.path.join(post, "fig_bl_whole_domain.png"), dpi=130)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "rans_5M",
         sys.argv[2] if len(sys.argv) > 2 else "post")
