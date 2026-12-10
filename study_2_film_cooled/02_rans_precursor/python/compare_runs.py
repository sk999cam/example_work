"""Compare post-processed runs of one case: eta, Re_theta, H and cf along the plate.

usage: python compare_runs.py <case> <folder:label> [<folder:label> ...]
  e.g. python compare_runs.py rans_5M "post_run1:run 1, uniform inlet" \
           "post_run2:run 2" "post_run3:run 3"
Reads <folder>/wall_plate.csv and <folder>/bl_summary.csv (run bl_post.py first).
Writes the figure to the last folder: fig_compare_runs.png, or with
--out <folder> (from starccm/) into that folder instead. Folders of other cases
are given relative to <case>, e.g. ../rans_5M_FST_ZPG/post_run1.
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bl_post import D, S, HERE, RE_THETA_TARGET, read_csv, binned, lateral_mean


def main(case, runs, out_dir=None):
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    for folder, label in runs:
        post = os.path.join(HERE, os.pardir, case, folder)
        w = read_csv(os.path.join(post, "wall_plate.csv"))
        x, y = w["X"], w["Y"]
        edges = np.arange(x.min(), x.max() + 1e-9, 0.25 * D)
        xc, lat = lateral_mean(x, y, w["eta"], edges)
        cl = np.abs(y) < 0.15 * D
        _, cen = binned(x[cl], w["eta"][cl], edges)
        x_te = x[cl & (x > 0)].min()
        m = (xc > x_te) & np.isfinite(lat) & np.isfinite(cen)
        line, = ax[0, 0].plot(xc[m] / D, cen[m], label=label)
        ax[0, 0].plot(xc[m] / D, lat[m], "--", c=line.get_color())

        rows = list(csv.DictReader(open(os.path.join(post, "bl_summary.csv"))))
        mid = sorted((r for r in rows if "_m_" in r["name"] or
                      (r["name"].startswith("bl_c_xD-"))), key=lambda r: float(r["xD"]))
        # one value per x: prefer mid-pitch, fall back to the upstream centreline
        by_x = {}
        for r in mid:
            xd = round(float(r["xD"]))
            if xd not in by_x or "_m_" in r["name"]:
                by_x[xd] = r
        xs = sorted(by_x)
        g = lambda k: np.array([float(by_x[v][k]) for v in xs])
        ax[0, 1].plot(xs, g("Re_theta"), "o-", ms=3, c=line.get_color(), label=label)
        ax[1, 0].plot(xs, g("H"), "o-", ms=3, c=line.get_color(), label=label)
        ax[1, 1].plot(xs, g("cf") * 1e3, "o-", ms=3, c=line.get_color(), label=label)

    ax[0, 0].set_ylabel("η (solid: centreline, dashed: laterally averaged)")
    ax[0, 1].axhline(RE_THETA_TARGET, c="r", ls="--", lw=0.8, label="target 180")
    ax[0, 1].set_ylabel("Re_θ")
    ax[1, 0].axhline(2.59, c="k", ls=":", lw=1.0, label="laminar (Blasius) H = 2.59")
    ax[1, 0].axhline(1.4, c="k", ls="-.", lw=1.0, label="turbulent H ≈ 1.4")
    ax[1, 0].set_ylabel("H")
    ax[1, 1].set_ylabel("cf ×1e3")
    for a in ax.flat:
        a.axvspan(-1.01, 2.37, color="0.88", zorder=0)
        a.set_xlabel("x/D")
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    ax[0, 1].set_title("boundary layer: mid-pitch, and centreline upstream where mid-pitch is missing",
                       fontsize=9)
    fig.suptitle(f"{case}: run comparison")
    fig.tight_layout()
    out = os.path.join(HERE, os.pardir, *((out_dir,) if out_dir else (case, runs[-1][0])),
                       "fig_compare_runs.png")
    fig.savefig(out, dpi=130)
    print("wrote", os.path.abspath(out))


if __name__ == "__main__":
    args = sys.argv[2:]
    out_dir = None
    if "--out" in args:
        i = args.index("--out")
        out_dir = args[i + 1]
        del args[i:i + 2]
    main(sys.argv[1], [tuple(a.split(":", 1)) for a in args], out_dir)
