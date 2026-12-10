"""Unsteady analysis of the URANS line time series (macros/Unsteady.java).

Input: the `timeseries/` folder written next to the sim on CSD3, files
ts_lines_ts_<time step>.csv (u v w T p k omega and X Y Z on every line point),
one per sample. Points are matched across files by their coordinates.

Lines (as Unsteady.java):
  wall-normal  z = 0..3D (94 points) at x/D in XD, centreline y = 0 ("c") and
               mid-pitch y = 0.485 S ("m")
  streamwise   x/D -10..24 (137 points): centreline z 0.5D and 1D, mid-pitch
               z 0.1D and 0.5D

Per wall-normal line, written to <out>/profile_<c|m>_xD<n>.csv and plotted:
  U, u_rms, v_rms, w_rms, T_rms, uw (resolved)
  k_res = (u'^2 + v'^2 + w'^2)/2, k_mod = <k> (model), k_tot = k_res + k_mod
  T_int  integral time scale of u' (autocorrelation integrated to its first zero)
  L_taylor = U * T_int (Taylor's hypothesis; blank where U <= 0)
  L_z    wall-normal integral scale of u' from two-point correlations along
         the line (mean of the upward and downward integrals to the first zero)
  L_mod  sqrt(k_mod) / (0.09 <omega>), the model's length scale
  f_peak peak of the premultiplied u' spectrum
Per streamwise line (<out>/streamwise_<name>.csv): U, k_res, k_tot, L_x from
spatial two-point correlations of u' (downstream integral to the first zero)
and the convection velocity U_c = dx / (time lag of the peak cross-correlation
between points 1D apart).
Spectra (Welch) of u' and w' at z/D 0.1, 0.25, 0.5, 1 against St = f D / U_inf.
Statistical convergence: k_res and T_int from the first and second halves of
the record (summary.md).
RANS comparison (--rans <case>/post_run1): RANS k profiles (PostProcess.java
line CSVs bl_<c|m>_xD<n>.csv) overlaid on k_res / k_mod / k_tot.

usage: python urans_timeseries.py <timeseries dir> <out dir> [--rans <post dir>] [--every N]
       python urans_timeseries.py --selftest
"""
import csv
import glob
import os
import re
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

D = 0.00775                  # m, metering hole diameter
S = 6 * D                    # m, pitch
Y_MID = 0.485 * S            # m, mid-pitch line (as PostProcess.java)
U_INF = 86.2812              # m/s
DT = 2.0e-6                  # s, URANS time step
BETA_STAR = 0.09
XD = [-10, -5, -3, -2, 3, 5, 7, 10, 15, 20]
Z_WALL = np.linspace(0, 3 * D, 94)
X_STREAM = np.linspace(-10 * D, 24 * D, 137)
STREAM = {"c_z0.5D": (0.0, 0.5 * D), "c_z1D": (0.0, 1.0 * D),
          "m_z0.1D": (Y_MID, 0.1 * D), "m_z0.5D": (Y_MID, 0.5 * D)}
SPEC_Z = [0.1, 0.25, 0.5, 1.0]
VARS = ["u", "v", "w", "T", "p", "k", "omega"]
COLS = ["Velocity[i]", "Velocity[j]", "Velocity[k]", "Temperature", "Pressure",
        "Turbulent Kinetic Energy", "Specific Dissipation Rate"]
TOL = 1e-6                   # m, coordinate matching


# ----------------------------------------------------------------- loading
def load(ts_dir, every=1):
    files = glob.glob(os.path.join(ts_dir, "*_ts_*.csv"))
    step = {f: int(re.search(r"_(\d+)\.csv$", f).group(1)) for f in files}
    files = sorted(files, key=step.get)[::every]
    if len(files) < 2:
        raise SystemExit(f"need at least 2 time-series files in {ts_dir}, found {len(files)}")
    steps = np.array([step[f] for f in files])
    with open(files[0]) as f:
        head = next(csv.reader(f))
    names = [h.split(" (")[0] for h in head]
    vi = [names.index(c) for c in COLS]
    xi = [names.index(c) for c in ("X", "Y", "Z")]
    first = np.loadtxt(files[0], delimiter=",", skiprows=1)
    xyz, keep = np.unique(np.round(first[:, xi] / TOL).astype(np.int64), axis=0, return_index=True)
    xyz = xyz * TOL
    data = np.empty((len(files), len(xyz), len(VARS)))
    for n, f in enumerate(files):
        a = np.loadtxt(f, delimiter=",", skiprows=1)
        key, idx = np.unique(np.round(a[:, xi] / TOL).astype(np.int64), axis=0, return_index=True)
        if len(key) != len(xyz) or not np.array_equal(key * TOL, xyz):
            raise SystemExit(f"{f}: point set differs from {files[0]}")
        data[n] = a[idx][:, vi]
    dt = DT * np.median(np.diff(steps))
    return steps, dt, xyz, data


def index_of(xyz, pts):
    """Indices of the points pts (n, 3) in xyz; -1 where absent."""
    out = np.full(len(pts), -1)
    for i, p in enumerate(pts):
        d = np.abs(xyz - p).max(axis=1)
        j = np.argmin(d)
        if d[j] < 5 * TOL:
            out[i] = j
    return out


# ----------------------------------------------------------------- statistics
def autocorr_scale(x, dt):
    """Integral time scale of x (time along axis 0): autocorrelation to its first zero."""
    x = x - x.mean(axis=0)
    n = x.shape[0]
    f = np.fft.rfft(x, 2 * n, axis=0)
    r = np.fft.irfft(f * np.conj(f), axis=0)[:n]
    r = r / np.where(r[0] > 0, r[0], np.nan)
    out = np.full(x.shape[1:], np.nan)
    for j in np.ndindex(out.shape):
        rj = r[(slice(None),) + j]
        if not np.isfinite(rj[0]):
            continue
        z = np.where(rj <= 0)[0]
        m = z[0] if len(z) else n
        out[j] = np.trapz(rj[:m], dx=dt)
    return out


def spatial_scale(up, coord, direction):
    """Integral scale along a line from two-point correlations of up (time, points).
    direction +1: integrate from each point towards larger coord, -1: smaller."""
    up = up - up.mean(axis=0)
    var = (up ** 2).mean(axis=0)
    n = up.shape[1]
    out = np.full(n, np.nan)
    for i in range(n):
        if var[i] <= 0:
            continue
        js = range(i, n) if direction > 0 else range(i, -1, -1)
        r, c = [], []
        for j in js:
            if var[j] <= 0:
                break
            rho = (up[:, i] * up[:, j]).mean() / np.sqrt(var[i] * var[j])
            r.append(rho)
            c.append(abs(coord[j] - coord[i]))
            if rho <= 0:
                break
        if len(r) > 1:
            out[i] = np.trapz(np.clip(r, 0, None), c)
    return out


def convection_velocity(up, coord, dt, sep=D):
    """U_c from the lag of the peak cross-correlation between points sep apart."""
    up = up - up.mean(axis=0)
    n = up.shape[0]
    out = np.full(up.shape[1], np.nan)
    for i in range(up.shape[1]):
        j = np.argmin(np.abs(coord - (coord[i] + sep)))
        if j == i or abs(coord[j] - coord[i] - sep) > 0.3 * sep:
            continue
        a, b = up[:, i], up[:, j]
        if a.std() == 0 or b.std() == 0:
            continue
        cc = signal.correlate(b, a, mode="full", method="fft")
        lags = np.arange(-n + 1, n)
        pos = lags > 0
        if not pos.any():
            continue
        k = np.argmax(cc[pos])
        lag = lags[pos][k]
        # sub-sample peak by a parabola through the neighbours
        kk = np.where(pos)[0][k]
        if 0 < kk < len(cc) - 1:
            y0, y1, y2 = cc[kk - 1], cc[kk], cc[kk + 1]
            den = y0 - 2 * y1 + y2
            lag = lag + (0.5 * (y0 - y2) / den if den != 0 else 0)
        out[i] = (coord[j] - coord[i]) / (lag * dt)
    return out


def point_stats(d, dt):
    """Statistics per point of d (time, points, VARS)."""
    m = d.mean(axis=0)
    f = d - m
    var = (f ** 2).mean(axis=0)
    st = {"U": m[:, 0], "W": m[:, 2], "Tm": m[:, 3],
          "u_rms": np.sqrt(var[:, 0]), "v_rms": np.sqrt(var[:, 1]), "w_rms": np.sqrt(var[:, 2]),
          "T_rms": np.sqrt(var[:, 3]), "uw": (f[:, :, 0] * f[:, :, 2]).mean(axis=0),
          "k_res": 0.5 * var[:, :3].sum(axis=1), "k_mod": m[:, 5], "omega": m[:, 6]}
    st["k_tot"] = st["k_res"] + st["k_mod"]
    st["T_int"] = autocorr_scale(d[:, :, 0], dt)
    st["L_taylor"] = np.where(st["U"] > 0, st["U"] * st["T_int"], np.nan)
    st["L_mod"] = np.sqrt(np.clip(st["k_mod"], 0, None)) / (BETA_STAR * np.where(st["omega"] > 0, st["omega"], np.nan))
    return st


def peak_frequency(x, dt):
    x = x - x.mean(axis=0)
    nper = min(len(x), 1024)
    fr, p = signal.welch(x, fs=1 / dt, nperseg=nper, axis=0)
    pm = fr[:, None] * p
    k = np.argmax(pm[1:], axis=0) + 1
    out = fr[k]
    out[x.std(axis=0) == 0] = np.nan
    return out


# ----------------------------------------------------------------- analysis
def analyse(ts_dir, out, rans=None, every=1):
    os.makedirs(out, exist_ok=True)
    steps, dt, xyz, data = load(ts_dir, every)
    nt = len(steps)
    t_rec = nt * dt
    print(f"{nt} samples, dt {dt:.3g} s, record {t_rec * 1e3:.3f} ms "
          f"({t_rec * U_INF / (40 * D):.2f} flow-throughs), {len(xyz)} points")
    st = point_stats(data, dt)
    half = nt // 2
    st1 = point_stats(data[:half], dt) if half > 8 else None
    st2 = point_stats(data[half:], dt) if half > 8 else None
    st["f_peak"] = peak_frequency(data[:, :, 0], dt)

    summary = [f"# URANS time-series analysis\n",
               f"- source `{ts_dir}`: {nt} samples, time steps {steps[0]}-{steps[-1]}, "
               f"sample dt {dt:.3g} s, record {t_rec * 1e3:.3f} ms "
               f"({t_rec * U_INF / (40 * D):.2f} flow-throughs), {len(xyz)} points\n"]

    # ---- wall-normal lines
    keys = ["U", "u_rms", "v_rms", "w_rms", "T_rms", "uw", "k_res", "k_mod", "k_tot",
            "T_int", "L_taylor", "L_z", "L_mod", "f_peak"]
    profiles = {}
    for side, y in (("c", 0.0), ("m", Y_MID)):
        for xd in XD:
            pts = np.column_stack([np.full_like(Z_WALL, xd * D), np.full_like(Z_WALL, y), Z_WALL])
            idx = index_of(xyz, pts)
            ok = idx >= 0
            if not ok.any():
                continue
            ii = idx[ok]
            z = Z_WALL[ok]
            uprime = data[:, ii, 0]
            lz = np.nanmean([spatial_scale(uprime, z, +1), spatial_scale(uprime, z, -1)], axis=0)
            prof = {"z/D": z / D}
            for kname in keys:
                prof[kname] = lz if kname == "L_z" else st[kname][ii]
            if st1 is not None:
                prof["k_res_1st_half"] = st1["k_res"][ii]
                prof["k_res_2nd_half"] = st2["k_res"][ii]
            profiles[(side, xd)] = prof
            name = f"profile_{side}_xD{xd}.csv"
            with open(os.path.join(out, name), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(list(prof))
                for r in zip(*prof.values()):
                    w.writerow([f"{v:.6g}" for v in r])

    # ---- streamwise lines
    stream = {}
    for name, (y, z) in STREAM.items():
        pts = np.column_stack([X_STREAM, np.full_like(X_STREAM, y), np.full_like(X_STREAM, z)])
        idx = index_of(xyz, pts)
        ok = idx >= 0
        if not ok.any():
            continue
        ii = idx[ok]
        x = X_STREAM[ok]
        uprime = data[:, ii, 0]
        row = {"x/D": x / D, "U": st["U"][ii], "k_res": st["k_res"][ii], "k_tot": st["k_tot"][ii],
               "L_x": spatial_scale(uprime, x, +1), "L_taylor": st["L_taylor"][ii],
               "U_c": convection_velocity(uprime, x, dt)}
        stream[name] = row
        with open(os.path.join(out, f"streamwise_{name}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(list(row))
            for r in zip(*row.values()):
                w.writerow([f"{v:.6g}" for v in r])

    # ---- figures
    rans_k = read_rans(rans) if rans else {}
    for side, label in (("c", "centreline"), ("m", "mid-pitch")):
        fig_profiles(out, profiles, side, label, rans_k)
        fig_scales(out, profiles, side, label)
        fig_spectra(out, xyz, data, dt, side, label)
    if stream:
        fig_stream(out, stream)

    # ---- summary
    summary.append("\n## Wall-normal lines: peak resolved k and its convergence\n\n"
                   "| line | x/D | max k_res (J/kg) at z/D | max k_mod | k_res/k_tot at that z | "
                   "T_int (us) | L_taylor/D | L_z/D | L_mod/D | f_peak St | k_res 1st/2nd half |\n"
                   "|---|---|---|---|---|---|---|---|---|---|---|\n")
    for (side, xd), p in sorted(profiles.items()):
        j = int(np.nanargmax(p["k_res"])) if np.isfinite(p["k_res"]).any() else 0
        h = (f"{p['k_res_1st_half'][j]:.3g} / {p['k_res_2nd_half'][j]:.3g}"
             if "k_res_1st_half" in p else "-")
        summary.append(
            f"| {side} | {xd} | {p['k_res'][j]:.3g} at {p['z/D'][j]:.2f} | {np.nanmax(p['k_mod']):.3g} | "
            f"{p['k_res'][j] / p['k_tot'][j]:.2f} | {p['T_int'][j] * 1e6:.3g} | "
            f"{p['L_taylor'][j] / D:.3g} | {p['L_z'][j] / D:.3g} | {p['L_mod'][j] / D:.3g} | "
            f"{p['f_peak'][j] * D / U_INF:.3g} | {h} |\n")
    if stream:
        summary.append("\n## Streamwise lines (medians over x/D 0..24)\n\n"
                       "| line | U_c/U_inf | L_x/D | L_taylor/D |\n|---|---|---|---|\n")
        for name, r in stream.items():
            sel = r["x/D"] >= 0
            summary.append(f"| {name} | {np.nanmedian(r['U_c'][sel]) / U_INF:.3f} | "
                           f"{np.nanmedian(r['L_x'][sel]) / D:.3g} | "
                           f"{np.nanmedian(r['L_taylor'][sel]) / D:.3g} |\n")
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.writelines(summary)
    print("".join(summary))
    return profiles, stream


def read_rans(post):
    """RANS k profiles from PostProcess.java line CSVs (bl_<side>_xD<n>.csv)."""
    out = {}
    for side in ("c", "m"):
        for xd in XD:
            f = os.path.join(post, f"bl_{side}_xD{xd}.csv")
            if not os.path.exists(f):
                continue
            with open(f) as fh:
                head = [h.split(" (")[0] for h in next(csv.reader(fh))]
            a = np.loadtxt(f, delimiter=",", skiprows=1)
            z = a[:, head.index("Z")]
            k = a[:, head.index("Turbulent Kinetic Energy")]
            o = np.argsort(z)
            out[(side, xd)] = (z[o] / D, k[o])
    return out


def grid(n):
    c = 5
    return plt.subplots(int(np.ceil(n / c)), c, figsize=(3.2 * c, 3.0 * int(np.ceil(n / c))),
                        squeeze=False)


def fig_profiles(out, profiles, side, label, rans_k):
    keys = [k for k in sorted(profiles) if k[0] == side]
    if not keys:
        return
    fig, ax = grid(len(keys))
    for a, key in zip(ax.flat, keys):
        p = profiles[key]
        a.plot(p["k_res"], p["z/D"], label="URANS resolved")
        a.plot(p["k_mod"], p["z/D"], label="URANS modelled")
        a.plot(p["k_tot"], p["z/D"], "k", label="URANS total")
        if key in rans_k:
            a.plot(rans_k[key][1], rans_k[key][0], "r--", label="RANS")
        a.set_title(f"{label} x/D = {key[1]}")
        a.set_ylim(0, 3)
        a.set_xlabel("k (J/kg)")
        a.set_ylabel("z/D")
    ax.flat[0].legend(fontsize=7)
    for a in ax.flat[len(keys):]:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"fig_k_{side}.png"), dpi=110)
    plt.close(fig)


def fig_scales(out, profiles, side, label):
    keys = [k for k in sorted(profiles) if k[0] == side]
    if not keys:
        return
    fig, ax = grid(len(keys))
    for a, key in zip(ax.flat, keys):
        p = profiles[key]
        a.plot(p["L_taylor"] / D, p["z/D"], label="L_x Taylor (U T_int)")
        a.plot(p["L_z"] / D, p["z/D"], label="L_z two-point")
        a.plot(p["L_mod"] / D, p["z/D"], "--", label="model sqrt(k)/(0.09 omega)")
        a.set_title(f"{label} x/D = {key[1]}")
        a.set_ylim(0, 3)
        a.set_xlabel("L/D")
        a.set_ylabel("z/D")
    ax.flat[0].legend(fontsize=7)
    for a in ax.flat[len(keys):]:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"fig_lengthscales_{side}.png"), dpi=110)
    plt.close(fig)


def fig_spectra(out, xyz, data, dt, side, label):
    y = 0.0 if side == "c" else Y_MID
    fig, ax = grid(len(XD))
    nper = min(data.shape[0], 1024)
    for a, xd in zip(ax.flat, XD):
        for zd in SPEC_Z:
            i = index_of(xyz, np.array([[xd * D, y, np.interp(zd * D, Z_WALL, Z_WALL)]]))[0]
            if i < 0:
                zz = Z_WALL[np.argmin(np.abs(Z_WALL - zd * D))]
                i = index_of(xyz, np.array([[xd * D, y, zz]]))[0]
            if i < 0:
                continue
            x = data[:, i, 0] - data[:, i, 0].mean()
            if x.std() == 0:
                continue
            fr, p = signal.welch(x, fs=1 / dt, nperseg=nper)
            a.loglog(fr[1:] * D / U_INF, (fr * p)[1:], label=f"z/D {zd}")
        a.set_title(f"{label} x/D = {xd}")
        a.set_xlabel("St = f D / U_inf")
        a.set_ylabel("f E_uu(f)")
    ax.flat[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"fig_spectra_{side}.png"), dpi=110)
    plt.close(fig)


def fig_stream(out, stream):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for name, r in stream.items():
        ax[0].plot(r["x/D"], r["k_res"], label=name)
        ax[1].plot(r["x/D"], r["L_x"] / D, label=f"{name} two-point")
        ax[1].plot(r["x/D"], r["L_taylor"] / D, ":", label=f"{name} Taylor")
        ax[2].plot(r["x/D"], r["U_c"] / U_INF, label=name)
    ax[0].set_ylabel("k_res (J/kg)")
    ax[1].set_ylabel("L_x / D")
    ax[2].set_ylabel("U_c / U_inf")
    for a in ax:
        a.set_xlabel("x/D")
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_streamwise.png"), dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------- self-test
def selftest():
    """Synthetic frozen turbulence u' = s(t - x/U_c) with s an AR(1) process of
    integral time scale T0, on the real line geometry; checks T_int, L_x and U_c."""
    rng = np.random.default_rng(1)
    T0, Uc, nt, every = 40e-6, 60.0, 6000, 2
    dt = DT * every
    pts = []
    for y in (0.0, Y_MID):
        for xd in XD:
            pts += [[xd * D, y, z] for z in Z_WALL]
    for y, z in STREAM.values():
        pts += [[x, y, z] for x in X_STREAM]
    pts = np.unique(np.round(np.array(pts) / TOL).astype(np.int64), axis=0) * TOL
    # AR(1) on a fine time grid long enough to cover the convective delays
    fine = dt / 4
    nshift = int(np.ceil((34 * D / Uc) / fine)) + 10
    phi = np.exp(-fine / T0)
    e = rng.standard_normal(nt * 4 + nshift)
    s = signal.lfilter([np.sqrt(1 - phi ** 2)], [1, -phi], e)
    with tempfile.TemporaryDirectory() as tmp:
        tsd = os.path.join(tmp, "timeseries")
        os.makedirs(tsd)
        delay = ((pts[:, 0] + 10 * D) / Uc / fine).astype(int)
        head = ",".join(f'"{c}"' for c in COLS) + ',"X (m)","Y (m)","Z (m)"'
        for n in range(nt):
            i0 = nshift + 4 * n - delay
            u = Uc + 5.0 * s[i0]
            rows = np.column_stack([u, 0 * u, 0.5 * s[i0], 0 * u + 290, 0 * u, 0 * u + 1.0,
                                    0 * u + 1e4, pts])
            np.savetxt(os.path.join(tsd, f"ts_lines_ts_{5400 + every * n}.csv"), rows,
                       delimiter=",", header=head, comments="", fmt="%.9g")
        prof, stream = analyse(tsd, os.path.join(tmp, "out"))
    p = prof[("c", 5)]
    t_int = np.nanmedian(p["T_int"])
    lx = np.nanmedian(stream["c_z0.5D"]["L_x"][stream["c_z0.5D"]["x/D"] < 10])
    uc = np.nanmedian(stream["c_z0.5D"]["U_c"])
    k = np.nanmedian(p["k_res"])
    checks = [("T_int", t_int, T0), ("L_x", lx, Uc * T0), ("U_c", uc, Uc),
              ("k_res", k, 0.5 * (25 + 0.25))]
    ok = True
    print("\nself-test (expected vs recovered):")
    for name, got, want in checks:
        good = abs(got - want) < 0.15 * abs(want)
        ok &= good
        print(f"  {name:6s} {want:.4g} vs {got:.4g}  {'ok' if good else 'FAIL'}")
    print("self-test", "passed" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--selftest"]:
        sys.exit(0 if selftest() else 1)
    if len(args) < 2:
        sys.exit(__doc__)
    rans = args[args.index("--rans") + 1] if "--rans" in args else None
    every = int(args[args.index("--every") + 1]) if "--every" in args else 1
    analyse(args[0], args[1], rans, every)
