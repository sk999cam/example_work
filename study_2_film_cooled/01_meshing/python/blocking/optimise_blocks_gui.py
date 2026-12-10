#!/usr/bin/env python3
"""
Interactive blocking optimiser for the 7-7-7 film-cooling plate-plane mesh.

The eight geometric parameters of the blocking

    x1, x2          streamwise position of the outer vertical cuts
    xe_up, xe_dn    where the corner rays meet the spanwise boundary
    ye_up, ye_dn    where the laterals meet the outer cuts
    k, kh           curvature of the rays and of the laterals

are chosen by the optimiser, not by hand. The sliders control the
objective it minimises, so you steer what "good" means rather than
where each line goes:

    J = w_max * softmax(skew) + w_mean * mean(skew)
        + w_ar * penalty(aspect ratio above target)
        + fold penalty

Skew is equiangle skew in [0, 1], 0 = perfect, measured on a coarse
transfinite-interpolation mesh of the eight shape-sensitive blocks
(4 petals + 4 corner blocks). The cells exist only to score the
blocking - the export is block boundaries, nothing meshed.

Buttons:  Optimise  runs the minimiser and redraws
          Save      writes blocks.txt for build_blocks.glf

Input : layout.txt   (from dump_layout.glf)
Output: blocks.txt
"""

import os
import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, CheckButtons

# ----------------------------------------------------------------------

D = 0.00775

NQ = 26                  # TFI resolution while optimising
NQ_FINAL = 40            # resolution for the reported quality
MARGIN = 0.4 * D         # keep the cuts this clear of the collar

# Data files live in the meshing directory (the parent of python/), located
# from this script's own path so the run does not depend on the cwd.
BASEDIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INFILE = os.path.join(BASEDIR, "artifacts", "layout.txt")
OUTFILE = os.path.join(BASEDIR, "artifacts", "blocks.txt")

# ----------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------


def load_layout(path):
    groups, label, cur = {}, None, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("#"):
                if label and cur:
                    groups.setdefault(label, []).append(np.array(cur))
                    cur = []
                label = line[1:].strip()
            elif not line:
                if cur:
                    groups.setdefault(label, []).append(np.array(cur))
                    cur = []
            else:
                cur.append([float(v) for v in line.split()])
    if label and cur:
        groups.setdefault(label, []).append(np.array(cur))
    return groups


g = load_layout(INFILE)
dom = [p[:, :2] for p in g["domain"]]
foot = [p[:, :2] for p in g["footprint"]]
collar = [p[:, :2] for p in g["collar"]]
radials = [p[:, :2] for p in g["radials"]]
ZPLANE = float(g["footprint"][0][0, 2])

alld = np.vstack(dom)
XMIN, XMAX = alld[:, 0].min(), alld[:, 0].max()
YMIN, YMAX = alld[:, 1].min(), alld[:, 1].max()

cc = np.vstack(collar).mean(axis=0)

corners, rdir = [], []
for r in radials:
    a, b = (r[0], r[-1]) if np.linalg.norm(r[-1] - cc) > np.linalg.norm(r[0] - cc) \
        else (r[-1], r[0])
    corners.append(b)
    v = b - a
    rdir.append(v / np.linalg.norm(v))
corners = np.array(corners)
rdir = np.array(rdir)

xmid = corners[:, 0].mean()
IDX = {}
for i, c in enumerate(corners):
    IDX[("up" if c[0] < xmid else "dn", "hi" if c[1] >= 0 else "lo")] = i
C = {k: corners[i] for k, i in IDX.items()}
T = {k: rdir[i] for k, i in IDX.items()}

XIN_UP = 0.5 * (C[("up", "hi")][0] + C[("up", "lo")][0])
XIN_DN = 0.5 * (C[("dn", "hi")][0] + C[("dn", "lo")][0])
YIN_UP = 0.5 * (abs(C[("up", "hi")][1]) + abs(C[("up", "lo")][1]))
YIN_DN = 0.5 * (abs(C[("dn", "hi")][1]) + abs(C[("dn", "lo")][1]))


def collar_segment(p, q):
    best, bestd = None, 1e30
    for s in collar:
        d1 = np.linalg.norm(s[0] - p) + np.linalg.norm(s[-1] - q)
        d2 = np.linalg.norm(s[-1] - p) + np.linalg.norm(s[0] - q)
        if d1 < bestd:
            best, bestd = s, d1
        if d2 < bestd:
            best, bestd = s[::-1], d2
    return best


# ----------------------------------------------------------------------
# Curves
# ----------------------------------------------------------------------


def hermite(p0, t0, p1, t1, k, n=60):
    L = np.linalg.norm(p1 - p0) * k
    u = np.linspace(0.0, 1.0, n)[:, None]
    return ((2 * u**3 - 3 * u**2 + 1) * p0
            + (u**3 - 2 * u**2 + u) * (t0 * L)
            + (-2 * u**3 + 3 * u**2) * p1
            + (u**3 - u**2) * (t1 * L))


def line(p0, p1, n=2):
    u = np.linspace(0.0, 1.0, n)[:, None]
    return (1 - u) * np.asarray(p0, float) + u * np.asarray(p1, float)


def resample(c, n):
    seg = np.linalg.norm(np.diff(c, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= 0:
        return np.repeat(c[:1], n, axis=0)
    sn = np.linspace(0.0, s[-1], n)
    return np.column_stack([np.interp(sn, s, c[:, 0]),
                            np.interp(sn, s, c[:, 1])])


def unpack(p):
    return dict(x1=p[0], x2=p[1], xe_up=p[2], xe_dn=p[3],
                ye_up=p[4], ye_dn=p[5], k=p[6], kh=p[7])


def curves(p):
    q = unpack(p)
    out = {}
    for side, xc, ye in (("up", q["x1"], q["ye_up"]),
                         ("dn", q["x2"], q["ye_dn"])):
        tx = np.array([-1.0, 0.0]) if side == "up" else np.array([1.0, 0.0])
        for lv, sgn in (("hi", 1.0), ("lo", -1.0)):
            c = C[(side, lv)]
            p1 = np.array([xc, sgn * ye])
            out[("lat", side, lv)] = (
                line(c, p1, 40) if q["kh"] <= 0.01
                else hermite(c, T[(side, lv)], p1, tx, q["kh"]))
    for side, xe in (("up", q["xe_up"]), ("dn", q["xe_dn"])):
        for lv, yb in (("hi", YMAX), ("lo", YMIN)):
            c = C[(side, lv)]
            p1 = np.array([xe, yb])
            t1 = np.array([0.0, 1.0 if lv == "hi" else -1.0])
            out[("ray", side, lv)] = (
                line(c, p1, 40) if q["k"] <= 0.01
                else hermite(c, T[(side, lv)], p1, t1, q["k"]))
    return out


def blocks(p):
    q = unpack(p)
    cv = curves(p)
    B = [
        [collar_segment(C[("up", "hi")], C[("up", "lo")]),
         cv[("lat", "up", "lo")],
         line([q["x1"], -q["ye_up"]], [q["x1"], q["ye_up"]], 40),
         cv[("lat", "up", "hi")][::-1]],
        [collar_segment(C[("dn", "hi")], C[("dn", "lo")]),
         cv[("lat", "dn", "lo")],
         line([q["x2"], -q["ye_dn"]], [q["x2"], q["ye_dn"]], 40),
         cv[("lat", "dn", "hi")][::-1]],
        [collar_segment(C[("up", "hi")], C[("dn", "hi")]),
         cv[("ray", "dn", "hi")],
         line([q["xe_dn"], YMAX], [q["xe_up"], YMAX], 40),
         cv[("ray", "up", "hi")][::-1]],
        [collar_segment(C[("up", "lo")], C[("dn", "lo")]),
         cv[("ray", "dn", "lo")],
         line([q["xe_dn"], YMIN], [q["xe_up"], YMIN], 40),
         cv[("ray", "up", "lo")][::-1]],
    ]
    for side, xc, ye, xe in (("up", q["x1"], q["ye_up"], q["xe_up"]),
                             ("dn", q["x2"], q["ye_dn"], q["xe_dn"])):
        for lv, yb, sgn in (("hi", YMAX, 1.0), ("lo", YMIN, -1.0)):
            B.append([cv[("lat", side, lv)],
                      line([xc, sgn * ye], [xc, yb], 40),
                      line([xc, yb], [xe, yb], 40),
                      cv[("ray", side, lv)][::-1]])
    return B


# ----------------------------------------------------------------------
# TFI and quality
# ----------------------------------------------------------------------


def tfi(edges, n):
    e = [resample(np.asarray(x, float), n) for x in edges]
    for i in range(1, 4):
        if np.linalg.norm(e[i][0] - e[i - 1][-1]) > \
           np.linalg.norm(e[i][-1] - e[i - 1][-1]):
            e[i] = e[i][::-1]
    bottom, right, top, left = e[0], e[1], e[2][::-1], e[3][::-1]
    u = np.linspace(0, 1, n)[:, None, None]
    v = np.linspace(0, 1, n)[None, :, None]
    p00, p10, p01, p11 = bottom[0], bottom[-1], top[0], top[-1]
    return ((1 - v) * bottom[:, None, :] + v * top[:, None, :]
            + (1 - u) * left[None, :, :] + u * right[None, :, :]
            - ((1 - u) * (1 - v) * p00 + u * (1 - v) * p10
               + (1 - u) * v * p01 + u * v * p11))


def skew_and_ar(grid):
    p00, p10 = grid[:-1, :-1], grid[1:, :-1]
    p11, p01 = grid[1:, 1:], grid[:-1, 1:]
    quad = [p00, p10, p11, p01]
    angs = []
    for i in range(4):
        a = quad[(i - 1) % 4] - quad[i]
        b = quad[(i + 1) % 4] - quad[i]
        cos = np.sum(a * b, axis=-1) / np.maximum(
            np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-30)
        angs.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    angs = np.stack(angs)
    skew = np.maximum((angs.max(axis=0) - 90.0) / 90.0,
                      (90.0 - angs.min(axis=0)) / 90.0)
    d1 = np.linalg.norm(p10 - p00, axis=-1)
    d2 = np.linalg.norm(p01 - p00, axis=-1)
    ar = np.maximum(d1, d2) / np.maximum(np.minimum(d1, d2), 1e-30)
    cross = ((p10 - p00)[..., 0] * (p01 - p00)[..., 1]
             - (p10 - p00)[..., 1] * (p01 - p00)[..., 0])
    worst = (np.sign(cross.mean()) * cross).min() / (np.abs(cross).mean() + 1e-30)
    return skew, ar, worst


def evaluate(pm, n=NQ):
    smax, armax, worst, allsk = 0.0, 0.0, 1e30, []
    for edges in blocks(pm):
        grid = tfi(edges, n)
        sk, ar, w = skew_and_ar(grid)
        smax = max(smax, float(sk.max()))
        allsk.append(sk.ravel())
        armax = max(armax, float(np.percentile(ar, 99)))
        worst = min(worst, w)
    sk = np.concatenate(allsk)
    soft = float(np.mean(sk ** 8) ** 0.125)
    return smax, float(sk.mean()), armax, worst, soft


def to_m(p):
    return np.array([p[0] * D, p[1] * D, p[2] * D, p[3] * D,
                     p[4] * D, p[5] * D, p[6], p[7]])


def objective(shape):
    p = full(shape)
    smax, smean, armax, worst, soft = evaluate(to_m(p))
    pen = 0.0
    ar_pen = max(0.0, armax - s_art.val) / max(s_art.val, 1e-6)
    fold_pen = 20.0 * max(0.0, 0.05 - worst)
    return (s_wmax.val * soft + s_wmean.val * smean
            + s_war.val * ar_pen + fold_pen + pen)


# Only the six SHAPE parameters are optimised. x1 and x2 are a physical
# choice - how much of the domain runs at hole resolution - and are set
# by their own sliders. Optimising them is meaningless: skew always
# improves by pushing the cuts further out, so the minimiser just runs
# them to the bounds and the weights stop mattering.
SHAPE0 = np.array([XIN_UP / D, XIN_DN / D,
                   YIN_UP / D, YIN_DN / D, 0.45, 0.45])

state = {"shape": SHAPE0.copy()}


def shape_bounds():
    x1, x2 = s_x1.val, s_x2.val
    return [(x1, x2),                       # ray end, upstream
            (x1, x2),                       # ray end, downstream
            (0.2, YMAX / D * 0.95),         # lateral end height, upstream
            (0.2, YMAX / D * 0.95),         # lateral end height, downstream
            (0.0, 0.85),                    # ray curvature
            (0.0, 0.85)]                    # lateral curvature


def full(shape):
    """Assemble the eight-parameter vector from the six shape values."""
    return np.array([s_x1.val, s_x2.val, shape[0], shape[1],
                     shape[2], shape[3], shape[4], shape[5]])

# ----------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(13, 6))
plt.subplots_adjust(bottom=0.40)


def draw():
    p = full(state["shape"])
    pm = to_m(p)
    q = unpack(pm)
    cv = curves(pm)
    ax.clear()

    if chk.get_status()[0]:
        for edges in blocks(pm):
            grid = tfi(edges, 22)
            for i in range(grid.shape[0]):
                ax.plot(grid[i, :, 0] * 1e3, grid[i, :, 1] * 1e3,
                        "-", color="0.85", lw=0.3)
            for j in range(grid.shape[1]):
                ax.plot(grid[:, j, 0] * 1e3, grid[:, j, 1] * 1e3,
                        "-", color="0.85", lw=0.3)

    for c in cv.values():
        ax.plot(c[:, 0] * 1e3, c[:, 1] * 1e3, "-", color="tab:green", lw=1.2)
    for xc in (q["x1"], q["x2"]):
        ax.plot([xc * 1e3, xc * 1e3], [YMIN * 1e3, YMAX * 1e3],
                "-", color="tab:green", lw=1.2)
    for side, xc in (("up", q["x1"]), ("dn", q["x2"])):
        for lv in ("hi", "lo"):
            ye = cv[("lat", side, lv)][-1, 1]
            xb = XMIN if side == "up" else XMAX
            ax.plot([xc * 1e3, xb * 1e3], [ye * 1e3, ye * 1e3],
                    "-", color="tab:green", lw=1.2)

    for a in dom:
        ax.plot(a[:, 0] * 1e3, a[:, 1] * 1e3, "-", color="0.3", lw=1.0)
    for a in foot:
        ax.plot(a[:, 0] * 1e3, a[:, 1] * 1e3, "-", color="tab:blue", lw=1.4)
    for a in collar:
        ax.plot(a[:, 0] * 1e3, a[:, 1] * 1e3, "-", color="tab:red", lw=1.4)
    for a in radials:
        ax.plot(a[:, 0] * 1e3, a[:, 1] * 1e3, "-", color="tab:red", lw=0.9)

    smax, smean, armax, worst, _ = evaluate(pm, NQ_FINAL)
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    ax.set_xlabel("mm")
    ax.set_title(
        f"max skew {smax:.3f}   mean {smean:.3f}   ar99 {armax:.2f}   "
        f"fold margin {worst:.3f}\n"
        f"x1 {p[0]:.2f}D  x2 {p[1]:.2f}D   ray ends {p[2]:.2f}D, {p[3]:.2f}D   "
        f"lat ends {p[4]:.2f}D, {p[5]:.2f}D   k {p[6]:.2f}  kh {p[7]:.2f}",
        fontsize=10)
    fig.canvas.draw_idle()


s_x1 = Slider(plt.axes([0.12, 0.30, 0.55, 0.022]), "x1  [D]",
              XMIN / D * 0.9, (XIN_UP - MARGIN) / D,
              valinit=max(XMIN / D * 0.9, -5.0), valstep=0.05)
s_x2 = Slider(plt.axes([0.12, 0.265, 0.55, 0.022]), "x2  [D]",
              (XIN_DN + MARGIN) / D, XMAX / D * 0.9,
              valinit=min(XMAX / D * 0.9, 5.0), valstep=0.05)

s_wmax = Slider(plt.axes([0.12, 0.23, 0.55, 0.022]), "w max skew",
                0.0, 3.0, valinit=1.0, valstep=0.05)
s_wmean = Slider(plt.axes([0.12, 0.19, 0.55, 0.022]), "w mean skew",
                 0.0, 3.0, valinit=0.5, valstep=0.05)
s_war = Slider(plt.axes([0.12, 0.15, 0.55, 0.022]), "w aspect",
               0.0, 2.0, valinit=0.15, valstep=0.01)
s_art = Slider(plt.axes([0.12, 0.11, 0.55, 0.022]), "aspect target",
               1.5, 15.0, valinit=4.0, valstep=0.25)

chk = CheckButtons(plt.axes([0.78, 0.10, 0.13, 0.07]), ["show cells"], [False])
chk.on_clicked(lambda _l: draw())
for _s in (s_x1, s_x2):
    _s.on_changed(lambda _v: draw())

status = fig.text(0.12, 0.05, "ready", fontsize=10, color="0.25")


def _optimise_from(start, tag):
    status.set_text("optimising...")
    status.set_color("0.25")
    fig.canvas.draw_idle()
    fig.canvas.flush_events()
    bnds = shape_bounds()
    start = np.clip(start, [b[0] for b in bnds], [b[1] for b in bnds])
    res = minimize(objective, start, method="Powell", bounds=bnds,
                   options={"maxiter": 2000, "xtol": 1e-3, "ftol": 1e-4})
    state["shape"] = res.x
    draw()
    smax, smean, _, worst, _ = evaluate(to_m(full(res.x)), NQ_FINAL)
    status.set_text(f"{tag}: {res.nfev} evaluations   "
                    f"max skew {smax:.3f}   mean {smean:.3f}")
    status.set_color("tab:green" if worst > 0 else "tab:red")
    fig.canvas.draw_idle()


def run_opt(_):
    # Always restart from the same blocking, so a given set of weights
    # gives the same answer however you arrived at them. Use Refine to
    # continue from the current result instead.
    _optimise_from(SHAPE0.copy(), "optimised")


def run_refine(_):
    _optimise_from(state["shape"].copy(), "refined")


def run_reset(_):
    state["shape"] = SHAPE0.copy()
    draw()
    status.set_text("reset to the starting blocking")
    status.set_color("0.25")
    fig.canvas.draw_idle()


def run_save(_):
    pm = to_m(full(state["shape"]))
    q = unpack(pm)
    cv = curves(pm)
    path = os.path.abspath(OUTFILE)
    with open(path, "w") as f:
        f.write("# x1 x2 xin_up xin_dn yin_up yin_dn (metres)\n")
        f.write(f"{q['x1']:.12e} {q['x2']:.12e} {XIN_UP:.12e} "
                f"{XIN_DN:.12e} {YIN_UP:.12e} {YIN_DN:.12e}\n\n")
        f.write("# plane z\n")
        f.write(f"{ZPLANE:.12e}\n\n")
        f.write("# laterals (one polyline each, blank-separated)\n")
        for key in (("lat", "up", "hi"), ("lat", "up", "lo"),
                    ("lat", "dn", "hi"), ("lat", "dn", "lo")):
            tail = np.array([[XMIN if key[1] == "up" else XMAX,
                              cv[key][-1, 1]]])
            for pt in np.vstack([cv[key], tail]):
                f.write(f"{pt[0]:.12e} {pt[1]:.12e} {ZPLANE:.12e}\n")
            f.write("\n")
        f.write("# rays (one polyline each, blank-separated)\n")
        for key in (("ray", "up", "hi"), ("ray", "up", "lo"),
                    ("ray", "dn", "hi"), ("ray", "dn", "lo")):
            for pt in cv[key]:
                f.write(f"{pt[0]:.12e} {pt[1]:.12e} {ZPLANE:.12e}\n")
            f.write("\n")
    print(f"wrote {path}")
    status.set_text(f"wrote {path}")
    status.set_color("tab:green")
    fig.canvas.draw_idle()


btn_opt = Button(plt.axes([0.12, 0.015, 0.13, 0.045]), "Optimise")
btn_refine = Button(plt.axes([0.27, 0.015, 0.13, 0.045]), "Refine")
btn_save = Button(plt.axes([0.42, 0.015, 0.13, 0.045]), "Save")
btn_reset = Button(plt.axes([0.57, 0.015, 0.13, 0.045]), "Reset")
btn_opt.on_clicked(run_opt)
btn_refine.on_clicked(run_refine)
btn_save.on_clicked(run_save)
btn_reset.on_clicked(run_reset)

draw()
plt.show()
