#!/usr/bin/env python3
"""
Interactive collar curve generator for the 7-7-7 film-cooling O-H topology.

Sliders:
  OFFSET  - radial gap between footprint and collar, in units of D
  DAMPING - how much of the footprint's shape the collar retains.
            Mode n is scaled by damping**n, so the fillet corners fade
            faster than the overall elongation.
              0    -> circle
              1    -> footprint shape retained (band-limited)
              >1   -> shape exaggerated (rarely useful, but available)
  MODES   - number of harmonics kept before damping

Save writes collar.dat (Pointwise segment file).

Input : footprint_pts.txt, domain_pts.txt   (from dump_curves.glf)
Output: collar.dat
"""

import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button

# ----------------------------------------------------------------------

D = 0.00775            # metering diameter [m]

OFFSET_INIT = 0.35     # in units of D
DAMPING_INIT = 0.70
MODES_INIT = 8

N_THETA = 2048         # internal angular resolution
N_OUT = 400            # points written to the segment file

# Data files live in the meshing directory (the parent of python/), located
# from this script's own path so the run does not depend on the cwd.
BASEDIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOOT_FILE = os.path.join(BASEDIR, "artifacts", "footprint_pts.txt")
DOM_FILE = os.path.join(BASEDIR, "artifacts", "domain_pts.txt")
OUTFILE = os.path.join(BASEDIR, "artifacts", "collar.dat")

# ----------------------------------------------------------------------


def load_blocks(path):
    """Read XYZ lines with blank-line separators -> list of arrays."""
    blocks, cur = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                if cur:
                    blocks.append(np.array(cur))
                    cur = []
                continue
            cur.append([float(v) for v in line.split()])
    if cur:
        blocks.append(np.array(cur))
    return blocks


def plane_frame(pts):
    origin = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - origin, full_matrices=False)
    return origin, vt[0], vt[1]


def to_2d(pts, origin, e1, e2):
    q = pts - origin
    return np.column_stack([q @ e1, q @ e2])


def to_3d(uv, origin, e1, e2):
    return origin + np.outer(uv[:, 0], e1) + np.outer(uv[:, 1], e2)


def polar_resample(uv, n_theta=N_THETA):
    """
    Resample the loop on a uniform theta grid about its centroid.

    theta runs on [0, 2*pi), NOT [-pi, pi).  np.fft.rfft treats sample 0
    as phase zero, so sampling on [-pi, pi) puts a (-1)**n sign error on
    every harmonic -- which mirrors the odd modes and flips the shape.
    """
    c = uv.mean(axis=0)
    q = uv - c
    th = np.mod(np.arctan2(q[:, 1], q[:, 0]), 2.0 * np.pi)
    r = np.hypot(q[:, 0], q[:, 1])

    order = np.argsort(th)
    th, r = th[order], r[order]

    # wrap for periodic interpolation
    th_w = np.concatenate([th - 2 * np.pi, th, th + 2 * np.pi])
    r_w = np.concatenate([r, r, r])

    theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    return c, theta, np.interp(theta, th_w, r_w)


def morph(theta, r, damping, n_modes, offset):
    """
    Fourier-filter r(theta) and add a radial offset.

    Mode 0 (mean radius) is always kept - it sets the size.
    Modes 1..n_modes are scaled by damping**n.
    """
    n = len(r)
    coef = np.fft.rfft(r) / n
    out = np.full_like(theta, coef[0].real)
    n_modes = int(round(n_modes))
    for k in range(1, min(n_modes, len(coef) - 1) + 1):
        w = damping ** k
        out += 2.0 * w * (coef[k].real * np.cos(k * theta)
                          - coef[k].imag * np.sin(k * theta))
    return out + offset


def arclength_resample(uv, n_out):
    closed = np.vstack([uv, uv[0]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    s_new = np.linspace(0.0, s[-1], n_out, endpoint=False)
    return np.column_stack([np.interp(s_new, s, closed[:, 0]),
                            np.interp(s_new, s, closed[:, 1])])


def angular_order(uv):
    """Reorder a point cloud into loop order by angle about its centroid.

    The four footprint segments come out of Glyph in list order, not loop
    order, so plotting them raw draws a chord across the shape.
    """
    c = uv.mean(axis=0)
    q = uv - c
    th = np.arctan2(q[:, 1], q[:, 0])
    return uv[np.argsort(th)]


# ----------------------------------------------------------------------
# Load geometry
# ----------------------------------------------------------------------

foot = np.vstack(load_blocks(FOOT_FILE))
origin, e1, e2 = plane_frame(foot)
uv_foot = to_2d(foot, origin, e1, e2)
c, theta, r_foot = polar_resample(uv_foot)

uv_foot_plot = angular_order(uv_foot)
uv_foot_plot = np.vstack([uv_foot_plot, uv_foot_plot[0]])

try:
    uv_dom = [to_2d(b, origin, e1, e2) for b in load_blocks(DOM_FILE)]
except (OSError, ValueError):
    uv_dom = []
    print(f"note: {DOM_FILE} not found - domain outline will not be shown")


def collar_uv(offset_D, damping, n_modes):
    r_c = morph(theta, r_foot, damping, n_modes, offset_D * D)
    uv = c + np.column_stack([r_c * np.cos(theta), r_c * np.sin(theta)])
    return uv, r_c - r_foot


# ----------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 7))
plt.subplots_adjust(bottom=0.30)

for i, b in enumerate(uv_dom):
    ax.plot(b[:, 0] * 1e3, b[:, 1] * 1e3, "-",
            color="0.45", lw=1.0, label="domain" if i == 0 else None)

ax.plot(uv_foot_plot[:, 0] * 1e3, uv_foot_plot[:, 1] * 1e3,
        "-", color="tab:blue", lw=1.6, label="footprint")

uv0, _ = collar_uv(OFFSET_INIT, DAMPING_INIT, MODES_INIT)
(collar_line,) = ax.plot(uv0[:, 0] * 1e3, uv0[:, 1] * 1e3,
                         "-", color="tab:red", lw=1.6, label="collar")

ax.set_aspect("equal")
ax.set_xlabel("mm")
ax.set_ylabel("mm")
ax.grid(alpha=0.25)
ax.legend(loc="upper right")

# zoom on the hole region; pan/zoom with the toolbar to see the full domain
pad = 4.0 * D * 1e3
ax.set_xlim((c[0] * 1e3) - pad, (c[0] * 1e3) + pad)
ax.set_ylim((c[1] * 1e3) - pad, (c[1] * 1e3) + pad)

title = ax.set_title("")


def refresh(_=None):
    off, damp, nm = s_offset.val, s_damping.val, s_modes.val
    uv, gap = collar_uv(off, damp, nm)
    collar_line.set_data(uv[:, 0] * 1e3, uv[:, 1] * 1e3)

    msg = (f"offset {off:.2f}D = {off*D*1e3:.2f} mm     "
           f"damping {damp:.2f}     modes {int(round(nm))}\n"
           f"gap {gap.min()*1e3:.2f} - {gap.max()*1e3:.2f} mm     "
           f"uniformity {gap.min()/gap.max():.2f}")
    if gap.min() <= 0:
        msg += "     ** COLLAR CROSSES FOOTPRINT **"
        collar_line.set_color("tab:orange")
    else:
        collar_line.set_color("tab:red")
    title.set_text(msg)
    fig.canvas.draw_idle()


ax_off = plt.axes([0.13, 0.17, 0.60, 0.03])
ax_dmp = plt.axes([0.13, 0.11, 0.60, 0.03])
ax_mod = plt.axes([0.13, 0.05, 0.60, 0.03])

s_offset = Slider(ax_off, "offset  [D]", 0.05, 1.50,
                  valinit=OFFSET_INIT, valstep=0.01)
s_damping = Slider(ax_dmp, "damping", 0.0, 1.50,
                   valinit=DAMPING_INIT, valstep=0.01)
s_modes = Slider(ax_mod, "modes", 1, 24,
                 valinit=MODES_INIT, valstep=1)

for s in (s_offset, s_damping, s_modes):
    s.on_changed(refresh)


status = fig.text(0.13, 0.235, "", fontsize=10, color="tab:green")


def save(_):
    try:
        uv, gap = collar_uv(s_offset.val, s_damping.val, s_modes.val)
        if gap.min() <= 0:
            status.set_text("refusing to save: collar crosses the footprint")
            status.set_color("tab:red")
            fig.canvas.draw_idle()
            return

        uv = arclength_resample(uv, N_OUT)
        pts3 = to_3d(uv, origin, e1, e2)

        path = os.path.abspath(OUTFILE)
        with open(path, "w") as f:
            for p in pts3:
                f.write(f"{p[0]:.12e} {p[1]:.12e} {p[2]:.12e}\n")
            p = pts3[0]
            f.write(f"{p[0]:.12e} {p[1]:.12e} {p[2]:.12e}\n")

        msg = (f"wrote {path}   offset={s_offset.val:.2f}D  "
               f"damping={s_damping.val:.2f}  "
               f"modes={int(round(s_modes.val))}  "
               f"({len(pts3)+1} pts, closed)")
        print(msg)
        status.set_text(msg)
        status.set_color("tab:green")
    except Exception as exc:                      # noqa: BLE001
        print("save failed:", exc)
        status.set_text(f"save failed: {exc}")
        status.set_color("tab:red")
    fig.canvas.draw_idle()


# Keep a reference. A Button that is not bound to a name gets garbage
# collected and its callback silently stops firing.
btn_save = Button(plt.axes([0.79, 0.09, 0.12, 0.08]), "Save")
btn_save.on_clicked(save)

refresh()
plt.show()
