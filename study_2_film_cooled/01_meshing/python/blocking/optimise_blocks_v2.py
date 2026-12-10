#!/usr/bin/env python3
"""
Blocking optimiser for the 7-7-7 film-cooling plate-plane mesh.

Topology (17 blocks): 4 collar + 4 petals + 8 Cartesian + 1 hole.

The key constraint is node valence at the collar corners. Exactly four
edges meet there - two collar segments, the radial, and ONE outward
curve - so the 90 degree ideal is reachable. An earlier version ran a
lateral AND a ray out of each corner, making the node 5-valent, which
floors equiangle skew at 0.2 and in practice gave 0.79.

Construction lines:
    two vertical cuts at x1, x2, spanning the full domain height
    two horizontal cuts at +/- yb, only outboard of x1 and x2
    four outward curves, collar corner -> inner box corner (x1|x2, +/-yb)

Free parameters (optimised):
    yb_up, yb_dn    span position of the inner box corners
    k               curvature of the outward curves
    a               how much of the radial direction the curve leaves on

x1 and x2 are fixed by the user - they are a physical choice about how
much domain runs at hole resolution, and optimising them is degenerate
because skew always improves by pushing them further out.

Quality bands used for the defaults (Fluent / standard practice):
    equiangle skew   0.00-0.25 excellent   0.25-0.50 very good
                     0.50-0.80 good        0.80-0.94 acceptable
    aspect ratio     up to 10:1 routine in boundary layers

Target here is max skew < 0.5 and mean < 0.10, which is stricter than
the general CFD guidance because this is a DNS.

Input : layout.txt   (from dump_layout.glf)
Output: blocks.txt   (for build_blocks.glf)
"""

import os
import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, CheckButtons

# ----------------------------------------------------------------------

D = 0.00775

X1_D = -5.0              # fixed, in units of D
X2_D = 5.0

NQ = 28                  # TFI resolution while optimising
NQ_FINAL = 48

SKEW_GOOD = 0.25         # band edges, used for the readout colour
SKEW_OK = 0.50

import os as _os
_BASEDIR = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
INFILE  = _os.path.join(_BASEDIR, "artifacts", "layout.txt")
OUTFILE = _os.path.join(_BASEDIR, "artifacts", "blocks.txt")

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

KEYS = [("up", "hi"), ("up", "lo"), ("dn", "hi"), ("dn", "lo")]

YIN_UP = 0.5 * (abs(C[("up", "hi")][1]) + abs(C[("up", "lo")][1]))
YIN_DN = 0.5 * (abs(C[("dn", "hi")][1]) + abs(C[("dn", "lo")][1]))

X1 = X1_D * D
X2 = X2_D * D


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


def box_corner(key, yb_up, yb_dn):
    side, lv = key
    x = X1 if side == "up" else X2
    y = (yb_up if side == "up" else yb_dn) * D * (1.0 if lv == "hi" else -1.0)
    return np.array([x, y])


def outward(key, yb_up, yb_dn, k, a):
    """Curve from a collar corner to its inner box corner.

    Start tangent blends between the radial direction (a = 1) and the
    straight chord (a = 0); that blend is what sets the angle at the
    collar, which is the one thing that actually moves the skew there.
    """
    p0 = C[key]
    p1 = box_corner(key, yb_up, yb_dn)
    chord = p1 - p0
    chord = chord / np.linalg.norm(chord)
    t0 = a * T[key] + (1.0 - a) * chord
    n0 = np.linalg.norm(t0)
    t0 = chord if n0 < 1e-12 else t0 / n0

    # Arrive HORIZONTALLY at the box corner. Three other edges meet there
    # - the vertical cut going up, the same cut going down, and the
    # horizontal cut going outward - so the curve has to come in along
    # +/- x for all four wedges to be 90 degrees. Arriving along the
    # chord instead splits that node unevenly and was worth 0.8 skew.
    t1 = np.array([1.0, 0.0]) if key[0] == "up" else np.array([-1.0, 0.0])

    return hermite(p0, t0, p1, t1, max(k, 0.05))


def curves(prm):
    yb_up, yb_dn, k, a = prm
    return {key: outward(key, yb_up, yb_dn, k, a) for key in KEYS}


def blocks(prm):
    yb_up, yb_dn, k, a = prm
    cv = curves(prm)
    bc = {key: box_corner(key, yb_up, yb_dn) for key in KEYS}

    B = [
        # four petals: collar segment + two outward curves + a cut line
        [collar_segment(C[("up", "hi")], C[("up", "lo")]),
         cv[("up", "lo")],
         line(bc[("up", "lo")], bc[("up", "hi")], 40),
         cv[("up", "hi")][::-1]],
        [collar_segment(C[("dn", "hi")], C[("dn", "lo")]),
         cv[("dn", "lo")],
         line(bc[("dn", "lo")], bc[("dn", "hi")], 40),
         cv[("dn", "hi")][::-1]],
        [collar_segment(C[("up", "hi")], C[("dn", "hi")]),
         cv[("dn", "hi")],
         line(bc[("dn", "hi")], bc[("up", "hi")], 40),
         cv[("up", "hi")][::-1]],
        [collar_segment(C[("up", "lo")], C[("dn", "lo")]),
         cv[("dn", "lo")],
         line(bc[("dn", "lo")], bc[("up", "lo")], 40),
         cv[("up", "lo")][::-1]],
    ]

    # the four Cartesian blocks that touch the inner box corners; these
    # are rectangles, but including them keeps the aspect-ratio term
    # honest about what yb does to the outer strips
    for key in KEYS:
        p = bc[key]
        yb = YMAX if key[1] == "hi" else YMIN
        xo = XMIN if key[0] == "up" else XMAX
        B.append([line([p[0], p[1]], [p[0], yb], 40),
                  line([p[0], yb], [xo, yb], 40),
                  line([xo, yb], [xo, p[1]], 40),
                  line([xo, p[1]], [p[0], p[1]], 40)])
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


def evaluate(prm, n=NQ, shaped_only=True):
    """Quality over the shape-sensitive blocks (the four petals)."""
    bl = blocks(prm)
    if shaped_only:
        bl = bl[:4]
    smax, armax, worst, allsk = 0.0, 0.0, 1e30, []
    for edges in bl:
        grid = tfi(edges, n)
        sk, ar, w = skew_and_ar(grid)
        smax = max(smax, float(sk.max()))
        allsk.append(sk.ravel())
        armax = max(armax, float(np.percentile(ar, 99)))
        worst = min(worst, w)
    sk = np.concatenate(allsk)
    soft = float(np.mean(sk ** 8) ** 0.125)
    return smax, float(sk.mean()), armax, worst, soft


def objective(prm):
    smax, smean, armax, worst, soft = evaluate(prm)
    ar_pen = max(0.0, armax - s_art.val) / max(s_art.val, 1e-6)
    fold_pen = 20.0 * max(0.0, 0.05 - worst)
    return (s_wmax.val * soft + s_wmean.val * smean
            + s_war.val * ar_pen + fold_pen)


BOUNDS = [(0.3, YMAX / D * 0.9),     # yb upstream
          (0.3, YMAX / D * 0.9),     # yb downstream
          (0.05, 1.2),               # curvature (0 would be a straight
                                     # chord, which cannot meet both
                                     # tangency conditions)
          (0.0, 1.0)]                # radial-direction blend

P0 = np.clip(np.array([YIN_UP / D * 1.4, YIN_DN / D * 1.4, 0.35, 0.6]),
             [b[0] for b in BOUNDS], [b[1] for b in BOUNDS])

state = {"p": P0.copy()}

# ----------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(13, 6))
plt.subplots_adjust(bottom=0.32)


def draw():
    prm = state["p"]
    cv = curves(prm)
    bc = {key: box_corner(key, prm[0], prm[1]) for key in KEYS}
    ax.clear()

    if chk.get_status()[0]:
        for edges in blocks(prm)[:4]:
            grid = tfi(edges, 22)
            for i in range(grid.shape[0]):
                ax.plot(grid[i, :, 0] * 1e3, grid[i, :, 1] * 1e3,
                        "-", color="0.85", lw=0.3)
            for j in range(grid.shape[1]):
                ax.plot(grid[:, j, 0] * 1e3, grid[:, j, 1] * 1e3,
                        "-", color="0.85", lw=0.3)

    for xc in (X1, X2):
        ax.plot([xc * 1e3, xc * 1e3], [YMIN * 1e3, YMAX * 1e3],
                "-", color="tab:green", lw=1.2)
    for key in KEYS:
        c = cv[key]
        ax.plot(c[:, 0] * 1e3, c[:, 1] * 1e3, "-", color="tab:green", lw=1.2)
        p = bc[key]
        xo = XMIN if key[0] == "up" else XMAX
        ax.plot([p[0] * 1e3, xo * 1e3], [p[1] * 1e3, p[1] * 1e3],
                "-", color="tab:green", lw=1.2)

    for a in dom:
        ax.plot(a[:, 0] * 1e3, a[:, 1] * 1e3, "-", color="0.3", lw=1.0)
    for a in foot:
        ax.plot(a[:, 0] * 1e3, a[:, 1] * 1e3, "-", color="tab:blue", lw=1.4)
    for a in collar:
        ax.plot(a[:, 0] * 1e3, a[:, 1] * 1e3, "-", color="tab:red", lw=1.4)
    for a in radials:
        ax.plot(a[:, 0] * 1e3, a[:, 1] * 1e3, "-", color="tab:red", lw=0.9)

    smax, smean, armax, worst, _ = evaluate(prm, NQ_FINAL)
    band = ("excellent" if smax < SKEW_GOOD else
            "very good" if smax < SKEW_OK else
            "good" if smax < 0.80 else "acceptable")
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    ax.set_xlabel("mm")
    ax.set_title(
        f"max skew {smax:.3f} ({band})   mean {smean:.3f}   "
        f"ar99 {armax:.2f}   fold margin {worst:.3f}\n"
        f"x1 {X1_D:.1f}D  x2 {X2_D:.1f}D   yb {prm[0]:.2f}D, {prm[1]:.2f}D   "
        f"k {prm[2]:.2f}   radial blend {prm[3]:.2f}", fontsize=10)
    fig.canvas.draw_idle()


s_wmax = Slider(plt.axes([0.12, 0.215, 0.55, 0.022]), "w max skew",
                0.0, 3.0, valinit=1.0, valstep=0.05)
s_wmean = Slider(plt.axes([0.12, 0.175, 0.55, 0.022]), "w mean skew",
                 0.0, 3.0, valinit=0.5, valstep=0.05)
s_war = Slider(plt.axes([0.12, 0.135, 0.55, 0.022]), "w aspect",
               0.0, 2.0, valinit=0.20, valstep=0.01)
s_art = Slider(plt.axes([0.12, 0.095, 0.55, 0.022]), "aspect target",
               1.5, 15.0, valinit=6.0, valstep=0.25)

chk = CheckButtons(plt.axes([0.78, 0.10, 0.13, 0.06]), ["show cells"], [False])
chk.on_clicked(lambda _l: draw())

status = fig.text(0.12, 0.045, "ready", fontsize=10, color="0.25")


def _opt(start, tag):
    status.set_text("optimising...")
    status.set_color("0.25")
    fig.canvas.draw_idle()
    fig.canvas.flush_events()
    res = minimize(objective, start, method="Powell", bounds=BOUNDS,
                   options={"maxiter": 4000, "xtol": 1e-4, "ftol": 1e-5})
    state["p"] = res.x
    draw()
    smax, smean, _, worst, _ = evaluate(res.x, NQ_FINAL)
    status.set_text(f"{tag}: {res.nfev} evaluations   "
                    f"max skew {smax:.3f}   mean {smean:.3f}")
    status.set_color("tab:green" if worst > 0 else "tab:red")
    fig.canvas.draw_idle()


def run_opt(_):
    _opt(P0.copy(), "optimised")


def run_refine(_):
    _opt(state["p"].copy(), "refined")


def run_reset(_):
    state["p"] = P0.copy()
    draw()
    status.set_text("reset")
    status.set_color("0.25")
    fig.canvas.draw_idle()


def run_save(_):
    prm = state["p"]
    cv = curves(prm)
    bc = {key: box_corner(key, prm[0], prm[1]) for key in KEYS}
    path = os.path.abspath(OUTFILE)
    with open(path, "w") as f:
        f.write("# x1 x2 yb_up yb_dn (metres)\n")
        f.write(f"{X1:.12e} {X2:.12e} "
                f"{prm[0]*D:.12e} {prm[1]*D:.12e}\n\n")
        f.write("# plane z\n")
        f.write(f"{ZPLANE:.12e}\n\n")
        f.write("# outward curves (one polyline each, blank-separated)\n")
        for key in KEYS:
            for pt in cv[key]:
                f.write(f"{pt[0]:.12e} {pt[1]:.12e} {ZPLANE:.12e}\n")
            f.write("\n")
        f.write("# horizontal cuts (one polyline each, blank-separated)\n")
        for key in KEYS:
            p = bc[key]
            xo = XMIN if key[0] == "up" else XMAX
            f.write(f"{p[0]:.12e} {p[1]:.12e} {ZPLANE:.12e}\n")
            f.write(f"{xo:.12e} {p[1]:.12e} {ZPLANE:.12e}\n\n")
    print(f"wrote {path}")
    status.set_text(f"wrote {path}")
    status.set_color("tab:green")
    fig.canvas.draw_idle()


btn_opt = Button(plt.axes([0.12, 0.012, 0.13, 0.042]), "Optimise")
btn_refine = Button(plt.axes([0.27, 0.012, 0.13, 0.042]), "Refine")
btn_save = Button(plt.axes([0.42, 0.012, 0.13, 0.042]), "Save")
btn_reset = Button(plt.axes([0.57, 0.012, 0.13, 0.042]), "Reset")
btn_opt.on_clicked(run_opt)
btn_refine.on_clicked(run_refine)
btn_save.on_clicked(run_save)
btn_reset.on_clicked(run_reset)

draw()
plt.show()
