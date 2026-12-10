"""Convergence check of one or more cases from monitor CSVs (macros/ExportPlots.java).

For each case: residual histories, BR (coolant mass flow / 3.664e-3 kg/s),
plate eta and inlet Mach against iteration, and a table of
  - residual drop from its maximum (orders of magnitude),
  - residual trend over the last WINDOW iterations (decades per 1000 iterations),
  - monitor change over the last WINDOW iterations (relative).

usage: python convergence.py <case>/<folder> [<case>/<folder> ...] [--ref <case>/<folder>]
  e.g. python convergence.py rans_20M/convergence_1008 rans_50M/convergence_1008
Writes fig_convergence.png and convergence.md into each folder.
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MDOT_BR1 = 3.664e-3
WINDOW = 1000
RESIDUALS = ["Continuity", "X-momentum", "Y-momentum", "Z-momentum", "Energy", "Tke", "Sdr",
             "Intermittency", "ReTheta_t"]
MONITORS = {"BR": ("mdot_coolant_Monitor", lambda v: np.abs(v) / MDOT_BR1),
            "eta_plate": ("eta_plate_Monitor", lambda v: v),
            "mach_inlet": ("mach_inlet_Monitor", lambda v: v),
            "mdot_inlet": ("mdot_inlet_Monitor", lambda v: np.abs(v))}


def load(path):
    if not os.path.exists(path):
        return None, None
    with open(path) as f:
        r = csv.reader(f)
        next(r)
        a = np.array([[float(x) for x in row] for row in r if row])
    return a[:, 0], a[:, 1]


def analyse(folder):
    d = os.path.join(HERE, os.pardir, folder)
    case = folder.split("/")[0]
    res = {n: load(os.path.join(d, f"monitor_{n}.csv")) for n in RESIDUALS}
    res = {n: v for n, v in res.items() if v[0] is not None}
    mon = {k: load(os.path.join(d, f"monitor_{f}.csv")) for k, (f, _) in MONITORS.items()}
    it_last = int(max(v[0][-1] for v in res.values()))

    rows = []
    for n, (it, r) in res.items():
        tail = it > it[-1] - WINDOW
        slope = np.polyfit(it[tail], np.log10(np.maximum(r[tail], 1e-300)), 1)[0] * 1000
        rows.append((n, r[-1], np.log10(r.max() / r[-1]), slope))
    mrows = []
    for k, (f, fn) in MONITORS.items():
        it, v = mon[k]
        if it is None:
            continue
        v = fn(v)
        tail = it > it[-1] - WINDOW
        rel = (v[tail].max() - v[tail].min()) / abs(v[-1])
        drift = (v[-1] - v[tail][0]) / abs(v[-1])
        mrows.append((k, v[-1], rel, drift))
    return dict(case=case, folder=d, res=res, mon=mon, it=it_last, rows=rows, mrows=mrows)


def main(folders):
    cases = [analyse(f) for f in folders]
    for c in cases:
        fig, ax = plt.subplots(2, 2, figsize=(15, 9))
        for n, (it, r) in c["res"].items():
            ax[0, 0].semilogy(it, r, lw=0.9, label=n)
        ax[0, 0].set_title("residuals")
        ax[0, 0].legend(fontsize=7, ncol=2)
        for a, k, lab in ((ax[0, 1], "BR", "BR = |ṁ_c| / 3.664e-3"),
                          (ax[1, 0], "eta_plate", "plate-averaged η"),
                          (ax[1, 1], "mach_inlet", "inlet Mach")):
            it, v = c["mon"][k]
            if it is None:
                continue
            v = MONITORS[k][1](v)
            a.plot(it, v, lw=1)
            a.set_title(lab)
            # zoom on the last 40 % so the settling is visible
            m = it > it[-1] * 0.6
            lo, hi = v[m].min(), v[m].max()
            pad = max(hi - lo, 1e-6 * abs(hi)) * 0.5
            a.set_ylim(lo - pad, hi + pad)
            a.set_xlim(it[-1] * 0.6, it[-1] * 1.01)
        if c["mon"]["BR"][0] is not None:
            ax[0, 1].axhline(1.0, c="r", ls="--", lw=0.8)
        for a in ax.flat:
            a.set_xlabel("iteration")
            a.grid(alpha=0.3, which="both")
        fig.suptitle(f"{c['case']}: convergence at iteration {c['it']} (monitor panels: last 40 %)")
        fig.tight_layout()
        fig.savefig(os.path.join(c["folder"], "fig_convergence.png"), dpi=120)

        lines = [f"# {c['case']} convergence at iteration {c['it']}", "",
                 f"Trend and changes over the last {WINDOW} iterations.", "",
                 "| residual | current | drop from max (decades) | trend (decades / 1000 it) |",
                 "|---|---|---|---|"]
        lines += [f"| {n} | {v:.2e} | {drop:.1f} | {s:+.2f} |" for n, v, drop, s in c["rows"]]
        lines += ["", "| monitor | current | max−min in window (rel.) | drift over window (rel.) |",
                  "|---|---|---|---|"]
        lines += [f"| {k} | {v:.5g} | {rel:.1e} | {dr:+.1e} |" for k, v, rel, dr in c["mrows"]]
        open(os.path.join(c["folder"], "convergence.md"), "w").write("\n".join(lines) + "\n")
        print("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
