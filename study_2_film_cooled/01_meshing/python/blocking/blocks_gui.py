#!/usr/bin/env python3
"""
Block-topology designer for the 7-7-7 film-cooling mesh.

Reads layout.txt (from dump_layout.glf). Sliders place the two vertical
cuts and the two horizontal cuts. Diagonals run from each collar corner
to the nearest corner of the inner box.

Save writes blocks.txt.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button

D = 0.00775
X1_INIT, X2_INIT, YB_INIT = -5.0, 5.0, 2.2
# Data files live in the meshing directory (the parent of python/), located
# from this script's own path so the run does not depend on the cwd.
BASEDIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INFILE = os.path.join(BASEDIR, "artifacts", "layout.txt")
OUTFILE = os.path.join(BASEDIR, "artifacts", "blocks.txt")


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
for k in ("domain", "footprint", "collar", "radials"):
    if k not in g:
        raise SystemExit(f"layout.txt missing '{k}'")

dom = [p[:, :2] for p in g["domain"]]
foot = [p[:, :2] for p in g["footprint"]]
collar = [p[:, :2] for p in g["collar"]]
radials = [p[:, :2] for p in g["radials"]]

alld = np.vstack(dom)
XMIN, XMAX = alld[:, 0].min(), alld[:, 0].max()
YMIN, YMAX = alld[:, 1].min(), alld[:, 1].max()

cpts = np.vstack(collar)
cc = cpts.mean(axis=0)

# collar corner = the end of each radial furthest from the collar centroid
corners = np.array([r[0] if np.linalg.norm(r[0] - cc) > np.linalg.norm(r[-1] - cc)
                    else r[-1] for r in radials])

# The two inner vertical cuts are fixed at the collar corners - the
# points where the radials meet the collar. Averaging each symmetric
# pair guards against round-off between the upper and lower corner.
rdir = []
for r in radials:
    a, b = (r[0], r[-1]) if np.linalg.norm(r[-1] - cc) > np.linalg.norm(r[0] - cc) \
        else (r[-1], r[0])
    v = b - a
    rdir.append(v / np.linalg.norm(v))
rdir = np.array(rdir)

_ord = np.argsort(corners[:, 0])
_up, _dn = corners[_ord[:2]], corners[_ord[-2:]]
XIN_UP, XIN_DN = _up[:, 0].mean(), _dn[:, 0].mean()
YIN_UP = np.abs(_up[:, 1]).mean()   # corner half-height, upstream
YIN_DN = np.abs(_dn[:, 1]).mean()   # corner half-height, downstream


def hermite(p0, t0, p1, t1, k, n=60):
    """Cubic Hermite from p0 to p1 with unit tangents t0, t1.

    k scales the tangent magnitudes: 0 gives a straight line, larger
    values make the curve leave p0 along the radial and arrive at p1
    horizontally, which is what keeps the cells at the collar corner
    from shearing.
    """
    L = np.linalg.norm(p1 - p0) * k
    u = np.linspace(0.0, 1.0, n)[:, None]
    h00 = 2 * u**3 - 3 * u**2 + 1
    h10 = u**3 - 2 * u**2 + u
    h01 = -2 * u**3 + 3 * u**2
    h11 = u**3 - u**2
    return h00 * p0 + h10 * (t0 * L) + h01 * p1 + h11 * (t1 * L)


def laterals(kh, x1, x2, ye_up, ye_dn):
    """Curves from each collar corner out to the outer vertical cut.

    Leaves the collar along the radial direction and arrives horizontal,
    then runs straight on to the domain boundary.
    """
    xmid = 0.5 * (XIN_UP + XIN_DN)
    out = []
    for i, c in enumerate(corners):
        up = c[0] < xmid
        xe = x1 * D if up else x2 * D
        ye = (ye_up if up else ye_dn) * D * (1.0 if c[1] >= 0 else -1.0)
        p1 = np.array([xe, ye])
        t1 = np.array([-1.0, 0.0]) if up else np.array([1.0, 0.0])
        q = np.vstack([c, p1]) if kh <= 0.01 else hermite(c, rdir[i], p1, t1, kh)
        tail = np.array([[XMIN if up else XMAX, ye]])
        out.append(np.vstack([q, tail]))
    return out


def rays(k, xe_up, xe_dn):
    """Curved rays from each collar corner out to the top/bottom boundary.

    Each leaves the collar along the radial direction and arrives at the
    domain boundary vertically, so the cells at the collar corner are not
    sheared by a sudden change of direction.
    """
    xmid = 0.5 * (XIN_UP + XIN_DN)
    out = []
    for i, c in enumerate(corners):
        up = c[1] >= 0.0
        xe = xe_up * D if c[0] < xmid else xe_dn * D
        p1 = np.array([xe, YMAX if up else YMIN])
        t1 = np.array([0.0, 1.0 if up else -1.0])
        if k <= 0.01:
            out.append(np.vstack([c, p1]))
        else:
            out.append(hermite(c, rdir[i], p1, t1, k))
    return out


fig, ax = plt.subplots(figsize=(12, 6))
plt.subplots_adjust(bottom=0.46)


def refresh(_=None):
    x1, x2, k = s_x1.val, s_x2.val, s_k.val
    xe_up, xe_dn = s_xe_up.val, s_xe_dn.val
    ax.clear()

    for p in dom:
        ax.plot(p[:, 0] * 1e3, p[:, 1] * 1e3, "-", color="0.45", lw=1.0)
    for p in foot:
        ax.plot(p[:, 0] * 1e3, p[:, 1] * 1e3, "-", color="tab:blue", lw=1.4)
    for p in collar:
        ax.plot(p[:, 0] * 1e3, p[:, 1] * 1e3, "-", color="tab:red", lw=1.4)
    for p in radials:
        ax.plot(p[:, 0] * 1e3, p[:, 1] * 1e3, "-", color="tab:red", lw=0.9)

    # outer vertical cuts
    for xc in (x1 * D, x2 * D):
        ax.plot([xc * 1e3, xc * 1e3], [YMIN * 1e3, YMAX * 1e3],
                "-", color="tab:green", lw=1.0)

    # lateral curves from the collar corners out to the boundaries
    for q in laterals(s_kh.val, x1, x2, s_ye_up.val, s_ye_dn.val):
        ax.plot(q[:, 0] * 1e3, q[:, 1] * 1e3, "-", color="tab:green", lw=1.0)

    # curved rays from the collar corners to the spanwise boundaries
    for q in rays(k, xe_up, xe_dn):
        ax.plot(q[:, 0] * 1e3, q[:, 1] * 1e3, "-", color="tab:green", lw=1.0)

    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    ax.set_xlabel("mm")
    pad = 6.0 * D * 1e3
    ax.set_xlim(x1 * D * 1e3 - pad, x2 * D * 1e3 + pad)
    ax.set_ylim(YMIN * 1e3 * 1.05, YMAX * 1e3 * 1.05)
    ax.set_title(f"x1 {x1:.2f}D   x2 {x2:.2f}D   curvature {k:.2f}   "
                 f"corners (fixed) {XIN_UP/D:.2f}D, {XIN_DN/D:.2f}D",
                 fontsize=11)
    fig.canvas.draw_idle()


s_x1 = Slider(plt.axes([0.10, 0.250, 0.62, 0.025]), "x1  [D]",
              XMIN / D, -0.5, valinit=X1_INIT, valstep=0.05)
s_x2 = Slider(plt.axes([0.10, 0.213, 0.62, 0.025]), "x2  [D]",
              0.5, XMAX / D, valinit=X2_INIT, valstep=0.05)
s_k = Slider(plt.axes([0.10, 0.176, 0.62, 0.02]), "curvature",
             0.0, 1.5, valinit=0.45, valstep=0.01)
s_xe_up = Slider(plt.axes([0.10, 0.139, 0.62, 0.02]), "ray end up  [D]",
                 XMIN / D, XMAX / D, valinit=XIN_UP / D, valstep=0.05)
s_xe_dn = Slider(plt.axes([0.10, 0.102, 0.62, 0.02]), "ray end dn  [D]",
                 XMIN / D, XMAX / D, valinit=XIN_DN / D, valstep=0.05)

s_kh = Slider(plt.axes([0.10, 0.065, 0.62, 0.018]), "lateral curvature",
              0.0, 1.5, valinit=0.45, valstep=0.01)
s_ye_up = Slider(plt.axes([0.10, 0.028, 0.62, 0.018]), "lat end up  [D]",
                 0.1, YMAX / D * 0.98, valinit=YIN_UP / D, valstep=0.02)
s_ye_dn = Slider(plt.axes([0.10, -0.009, 0.62, 0.018]), "lat end dn  [D]",
                 0.1, YMAX / D * 0.98, valinit=YIN_DN / D, valstep=0.02)

for s in (s_x1, s_x2, s_k, s_xe_up, s_xe_dn, s_kh, s_ye_up, s_ye_dn):
    s.on_changed(refresh)

status = fig.text(0.10, 0.295, "", fontsize=10, color="tab:green")


def save(_):
    x1, x2, k = s_x1.val, s_x2.val, s_k.val
    z = float(np.vstack(g["footprint"])[0, 2])
    path = os.path.abspath(OUTFILE)
    with open(path, "w") as f:
        f.write("# x1 x2 xin_up xin_dn yin_up yin_dn (metres)\n")
        f.write(f"{x1*D:.12e} {x2*D:.12e} {XIN_UP:.12e} {XIN_DN:.12e} "
                f"{YIN_UP:.12e} {YIN_DN:.12e}\n\n")
        f.write("# plane z\n")
        f.write(f"{z:.12e}\n\n")
        f.write("# laterals (one polyline each, blank-separated)\n")
        for q in laterals(s_kh.val, x1, x2, s_ye_up.val, s_ye_dn.val):
            for pt in q:
                f.write(f"{pt[0]:.12e} {pt[1]:.12e} {z:.12e}\n")
            f.write("\n")
        f.write("# rays (one polyline each, blank-separated)\n")
        for q in rays(k, s_xe_up.val, s_xe_dn.val):
            for pt in q:
                f.write(f"{pt[0]:.12e} {pt[1]:.12e} {z:.12e}\n")
            f.write("\n")
    msg = (f"wrote {path}   x1={x1:.2f}D  x2={x2:.2f}D  k={k:.2f}  "
           f"ray ends {s_xe_up.val:.2f}D, {s_xe_dn.val:.2f}D")
    print(msg)
    status.set_text(msg)
    fig.canvas.draw_idle()


btn_save = Button(plt.axes([0.79, 0.10, 0.12, 0.07]), "Save")
btn_save.on_clicked(save)

refresh()
plt.show()
