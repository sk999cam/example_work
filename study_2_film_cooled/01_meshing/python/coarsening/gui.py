"""Phase 7: coarsening GUI (matplotlib) on top of a config file.

usage: python gui.py CONFIG.yaml [--png OUT.png]
--png renders one frame without opening a window (for checking the layout).

Edits change the in-memory config; "Save" writes YAML (comments are not
kept, so the default target is <config>_gui.yaml). "Run checks" builds the
coarse mesh in memory and runs the full check suite; "Write CGNS" also saves
the config to the save-as path and writes data/<save-as name>.cgns.
"""
import argparse
import os

import matplotlib

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--png")
args = ap.parse_args()
if args.png:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.widgets import Button, RadioButtons, Slider, TextBox  # noqa: E402

from coarsen import config as C  # noqa: E402
from coarsen.session import Session  # noqa: E402


def spec_str(sp):
    if sp["mode"] == "preserve":
        return "preserve"
    return " ".join([sp["kind"]] + [f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}"
                                   for k, v in sp.items() if k not in ("mode", "kind")])


def parse_spec(text):
    tok = text.split()
    if not tok or tok[0] == "preserve":
        return {"mode": "preserve"}
    out = {"kind": tok[0]}
    for t in tok[1:]:
        k, v = t.split("=")
        out[k] = v if k == "end" else float(v)
    return out


class App:
    COLS = ["id", "name", "type", "N old", "N", "distribution", "L mm",
            "d lo um", "d hi um", "d max mm", "grow", "wall"]

    def __init__(self, sess, cfg_path):
        self.s, self.cfg_path, self.sel = sess, cfg_path, 0
        self.w = {}                      # keep every widget referenced
        self.fig = plt.figure(figsize=(18, 10))
        self.fig.canvas.manager.set_window_title("mesh coarsening") if not args.png else None
        self.ax_tab = self.fig.add_axes([0.01, 0.40, 0.62, 0.58])
        self.ax_tab.axis("off")
        self.ax_prev = self.fig.add_axes([0.68, 0.55, 0.30, 0.40])
        self.ax_info = self.fig.add_axes([0.66, 0.30, 0.33, 0.20])
        self.ax_info.axis("off")
        self._widgets()
        self.update()

    # ------------------------------------------------------------ widgets
    def _widgets(self):
        cfg, fig, w = self.s.cfg, self.fig, self.w
        labels = {"plate": "f plate-plane", "fs_k": "f freestream k",
                  "hole_xs": "f hole x-section", "hole_ax": "f hole axis"}
        for n, t in enumerate(C.TYPES):
            ax = fig.add_axes([0.10, 0.33 - 0.04 * n, 0.30, 0.025])
            sl = Slider(ax, labels[t], 1.0, 8.0, valinit=float(cfg["f"][t]), valstep=0.25)
            sl.on_changed(lambda v, t=t: self._set_f(t, v))
            w[f"f_{t}"] = sl
        for n, fam in enumerate(cfg["wall_d1"]):
            ax = fig.add_axes([0.52, 0.33 - 0.04 * n, 0.08, 0.03])
            tb = TextBox(ax, f"d1 {fam} [m] ", initial=f"{cfg['wall_d1'][fam]:g}")
            tb.on_submit(lambda txt, fam=fam: self._set_d1(fam, txt))
            w[f"d1_{fam}"] = tb
        ax = fig.add_axes([0.52, 0.21, 0.08, 0.07])
        ro = RadioButtons(ax, ["linear", "cubic"], active=["linear", "cubic"].index(cfg["order"]))
        ro.on_clicked(self._set_order)
        w["order"] = ro

        # selected-class editor
        y = 0.12
        w["prev"] = Button(fig.add_axes([0.01, y, 0.04, 0.035]), "< prev")
        w["prev"].on_clicked(lambda e: self._select(self.sel - 1))
        w["next"] = Button(fig.add_axes([0.055, y, 0.04, 0.035]), "next >")
        w["next"].on_clicked(lambda e: self._select(self.sel + 1))
        w["id"] = TextBox(fig.add_axes([0.13, y, 0.03, 0.035]), "class ", initial="0")
        w["id"].on_submit(lambda t: self._select(int(t)))
        w["N"] = TextBox(fig.add_axes([0.19, y, 0.04, 0.035]), "N ", initial="")
        w["spec"] = TextBox(fig.add_axes([0.28, y, 0.22, 0.035]), "distribution ", initial="")
        w["set"] = Button(fig.add_axes([0.51, y, 0.05, 0.035]), "Set")
        w["set"].on_clicked(self._set_class)
        w["clear"] = Button(fig.add_axes([0.565, y, 0.06, 0.035]), "Clear override")
        w["clear"].on_clicked(self._clear_class)
        fig.text(0.01, 0.085, "distribution: preserve | uniform | tanh1 d0=4e-5 end=lo|hi | "
                 "tanh2 d0=.. d1=.. | geom d0=.. ratio=1.15 end=..   (blank N: from f)",
                 fontsize=8, color="0.3")

        # file / action row
        y = 0.025
        base = os.path.splitext(self.cfg_path)[0] + "_gui.yaml"
        w["path"] = TextBox(fig.add_axes([0.06, y, 0.30, 0.035]), "save as ", initial=base)
        w["save"] = Button(fig.add_axes([0.37, y, 0.05, 0.035]), "Save")
        w["save"].on_clicked(self._save)
        for n, (lab, write, p3) in enumerate([("Run checks", False, False),
                                              ("Write CGNS", True, False),
                                              ("Write CGNS+PLOT3D", True, True)]):
            b = Button(fig.add_axes([0.45 + 0.085 * n, y, 0.08, 0.035]), lab)
            b.on_clicked(lambda e, write=write, p3=p3: self._produce(write, p3))
            w[lab] = b
        self.status = fig.text(0.01, 0.075 - 0.07, "", fontsize=9, color="C3")

    # ------------------------------------------------------------ callbacks
    def _set_f(self, t, v):
        self.s.cfg["f"][t] = float(v)
        self.update()

    def _set_d1(self, fam, txt):
        try:
            self.s.cfg["wall_d1"][fam] = float(txt)
        except ValueError:
            return self._msg(f"bad d1 {txt!r}")
        self.update()

    def _set_order(self, lab):
        self.s.cfg["order"] = lab
        self.update()

    def _select(self, i):
        self.sel = int(i) % len(self.s.cls)
        self.update()

    def _set_class(self, _):
        name = self.rows[self.sel]["name"]
        try:
            ov = parse_spec(self.w["spec"].text)
            if ov == {"mode": "preserve"} and not self.rows[self.sel]["wall"]:
                ov = {}
            if self.w["N"].text.strip():
                ov["N"] = int(self.w["N"].text)
        except ValueError as e:
            return self._msg(f"bad input: {e}")
        self.s.cfg.setdefault("classes", {})
        self.s.cfg["classes"] = self.s.cfg["classes"] or {}
        self.s.cfg["classes"][name] = ov
        self.update()

    def _clear_class(self, _):
        (self.s.cfg.get("classes") or {}).pop(self.rows[self.sel]["name"], None)
        self.update()

    def _save(self, _):
        path = self.w["path"].text
        C.save(self.s.cfg, path)
        self._msg(f"saved {path}")

    def _produce(self, write, plot3d):
        """Full build + checks (+ write). Progress goes to the terminal; the
        config is saved first so the mesh is reproducible from it."""
        from produce_mesh import Report, produce
        path = self.w["path"].text
        tag = os.path.splitext(os.path.basename(path))[0]
        if write:
            C.save(self.s.cfg, path)
        self._msg(f"{'writing' if write else 'checking'} {tag} ... (progress in terminal)")
        plt.pause(0.05)
        rep = Report()
        ok, res = produce(self.s.cfg, tag, write=write, plot3d=plot3d, sess=self.s, out=rep)
        ws = res["wall_spacing"]
        self._msg(f"{tag}: {'OK' if ok else 'FAILED'}  interface {res['interface_worst']:.1e} m, "
                  f"neg cells {res['nneg']}, wall d1 " +
                  ", ".join(f"{f} {v[1]*1e6:.0f}-{v[3]*1e6:.0f}um" for f, v in ws.items()) +
                  (f"  -> data/{tag}.cgns" if write and ok else ""))

    def _msg(self, t):
        self.status.set_text(t)
        self.fig.canvas.draw_idle()

    # ------------------------------------------------------------ drawing
    def update(self):
        self.rows, self.dims, tot = self.s.evaluate()
        self._table()
        self._preview()
        r = self.rows[self.sel]
        self.w["id"].set_val(str(self.sel)) if self.w["id"].text != str(self.sel) else None
        self.w["N"].set_val(str(r["N"]))
        self.w["spec"].set_val(spec_str(r["spec"]))
        self.ax_info.clear()
        self.ax_info.axis("off")
        lines = [f"points  {tot['points']:>13,}", f"cells   {tot['cells']:>13,}",
                 f"STAR-CCM+ memory ~{tot['mem'][0]:.0f}-{tot['mem'][1]:.0f} GB"]
        big = sorted(self.dims.items(),
                     key=lambda kv: -np.prod([n - 1 for n in kv[1]]))[:4]
        lines += ["largest blocks:"] + [f"  {z:11s} {d[0]}x{d[1]}x{d[2]}" for z, d in big]
        self.ax_info.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=10)
        self.status.set_text("; ".join(f"class {i}: {x['error']}"
                                       for i, x in self.rows.items() if x["error"]))
        self.fig.canvas.draw_idle()

    def _table(self):
        self.ax_tab.clear()
        self.ax_tab.axis("off")
        cells, colors = [], []
        for i, r in self.rows.items():
            wall = ",".join(f"{e}:{'/'.join(sorted(f))}" for e, f in r["wall"].items())
            if r["error"]:
                num = ["ERR"] * 5
            else:
                num = [f"{r['L']*1e3:.2f}", f"{r['d_lo']*1e6:.1f}", f"{r['d_hi']*1e6:.1f}",
                       f"{r['d_max']*1e3:.3f}", f"{r['growth']:.2f}"]
            cells.append([str(i), r["name"], r["type"], str(r["n_old"]), str(r["N"]),
                          spec_str(r["spec"])] + num + [wall])
            bg = "#ffd0d0" if r["error"] else ("#d8e8ff" if i == self.sel else "white")
            colors.append([bg] * len(self.COLS))
        t = self.ax_tab.table(cellText=cells, colLabels=self.COLS, cellColours=colors,
                              loc="upper left", cellLoc="left")
        t.auto_set_font_size(False)
        t.set_fontsize(8.5)
        t.auto_set_column_width(list(range(len(self.COLS))))
        t.scale(1, 1.45)

    def _preview(self):
        ax, r, c = self.ax_prev, self.rows[self.sel], self.s.cls[self.sel]
        ax.clear()
        S = self.s.refs[self.sel][0]
        ax.semilogy(0.5 * (S[1:] + S[:-1]) / S[-1], np.diff(S) * 1e6, "-", color="0.6",
                    lw=1, label=f"fine ({c.n} pts)")
        if not r["error"]:
            s = r["s"]
            ax.semilogy(0.5 * (s[1:] + s[:-1]) / s[-1], np.diff(s) * 1e6, "o-", ms=3,
                        color="C0", label=f"coarse ({r['N']} pts)")
        ax.set_xlabel("s / L along the reference line (canonical direction)")
        ax.set_ylabel("spacing [um]")
        info = self.s.refs[self.sel][1]
        ax.set_title(f"class {self.sel}: {r['name']}  ({r['members']} members, "
                     f"L {info['Lmin']*1e3:.2f}-{info['Lmax']*1e3:.2f} mm)", fontsize=10)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)


if __name__ == "__main__":
    app = App(Session(C.load(args.config)), args.config)
    if args.png:
        app._select(2)
        app.fig.savefig(args.png, dpi=90)
    else:
        plt.show()
