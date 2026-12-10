"""
Interactive cross-section viewer for inflow_3dns.dat (or inflow_turb.dat).
Uses physical coordinates from read_grid / read_case.
Aspect ratio is equal so turbulence scales are visually correct.

Run from the 3DNS_FP directory:
    python view_turb.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.widgets import Slider, RadioButtons, Button
import sys
import os

# ============================================================
# CONFIG
# ============================================================

CASE_DIR   = '/mnt/Tank/blade_test_param_study/type2_sweep/blade_xtrip02_Mpeak05_xpeak06_ReL278_Mte040_halftrip'
DAT_FILE   = 'inlet_turb/test_turb/inflow_3dns.dat'
NI, NJ, NK = 3500, 252, 540
FILE_ORDER = '3dns'    # '3dns' or 'raw'
V_IN       = 86.281
SPAN_FILE  = f'{CASE_DIR}/span_1.txt'

# ============================================================
# IMPORTS
# ============================================================

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from functions import read_grid, read_case

# ============================================================
# PHYSICAL COORDINATES
# ============================================================

print("Reading grid and case...")
blk  = read_grid(CASE_DIR)
case = read_case(CASE_DIR)

dx       = float(np.mean(blk[0]['x'][1, :] - blk[0]['x'][0, :]))
x0       = float(blk[0]['x'][0, 0])
x_coords = x0 + np.arange(NI) * dx          # (NI,)  streamwise
y_coords = blk[0]['y'][0, :]                 # (NJ,)  pitchwise

span_data = np.genfromtxt(SPAN_FILE, delimiter=None)
z_coords  = span_data[:, 0] if span_data.ndim == 2 else span_data
if len(z_coords) != NK:
    print(f"  WARNING: span file has {len(z_coords)} pts, expected {NK}. Using linspace.")
    z_coords = np.linspace(0, case['solver']['span'], NK)

print(f"  x: [{x_coords[0]*1e3:.2f}, {x_coords[-1]*1e3:.2f}] mm  ({NI} pts)")
print(f"  y: [{y_coords[0]*1e3:.2f}, {y_coords[-1]*1e3:.2f}] mm  ({NJ} pts)")
print(f"  z: [{z_coords[0]*1e3:.2f}, {z_coords[-1]*1e3:.2f}] mm  ({NK} pts)")

# ============================================================
# READ DATA
# ============================================================

def read_raw(path, ni, nj, nk):
    data = np.fromfile(path, dtype=np.float64).reshape(ni, nj, nk, 3)
    return data[..., 0], data[..., 1], data[..., 2]

def read_3dns(path, ni, nj, nk):
    data = np.fromfile(path, dtype=np.float64).reshape(ni, nk, nj, 3)
    u = np.swapaxes(data[..., 0], 1, 2)
    v = np.swapaxes(data[..., 1], 1, 2)
    w = np.swapaxes(data[..., 2], 1, 2)
    return u, v, w

if not os.path.exists(DAT_FILE):
    print(f"File not found: {DAT_FILE}")
    sys.exit(1)

print(f"Reading {DAT_FILE}  ({os.path.getsize(DAT_FILE)/1e9:.2f} GB)...")
if FILE_ORDER == '3dns':
    u, v, w = read_3dns(DAT_FILE, NI, NJ, NK)
else:
    u, v, w = read_raw(DAT_FILE, NI, NJ, NK)

mag = np.sqrt(u**2 + v**2 + w**2)

u_rms = float(np.sqrt(np.mean(u**2)))
v_rms = float(np.sqrt(np.mean(v**2)))
w_rms = float(np.sqrt(np.mean(w**2)))
tke   = 0.5 * (u_rms**2 + v_rms**2 + w_rms**2)
Tu    = np.sqrt(2/3 * tke) / V_IN

print(f"  u_rms={u_rms:.4f}  v_rms={v_rms:.4f}  w_rms={w_rms:.4f} m/s")
print(f"  Tu={Tu*100:.2f}%   iso u/v={u_rms/v_rms:.3f}  u/w={u_rms/w_rms:.3f}  v/w={v_rms/w_rms:.3f}")
print("Launching viewer...")

# ============================================================
# VIEWER
# ============================================================

components  = {'u': u, 'v': v, 'w': w, "|u'|": mag}
comp_labels = ['u', 'v', 'w', "|u'|"]

fig = plt.figure(figsize=(18, 11), facecolor='#1a1a2e')
fig.suptitle(
    f"Turbulence box  |  Tu={Tu*100:.2f}%  |  "
    f"u_rms={u_rms:.3f}  v_rms={v_rms:.3f}  w_rms={w_rms:.3f} m/s  |  "
    f"iso u/v={u_rms/v_rms:.3f}  u/w={u_rms/w_rms:.3f}",
    color='white', fontsize=9, fontfamily='monospace'
)

# Three colour plots on top row, three line profiles on bottom row
gs = gridspec.GridSpec(
    2, 3,
    left=0.06, right=0.98, top=0.92, bottom=0.22,
    wspace=0.4, hspace=0.45
)

ax_jk = fig.add_subplot(gs[0, 0])   # inlet face  z-y   fixed i
ax_ik = fig.add_subplot(gs[0, 1])   # side view   x-z   fixed j
ax_ij = fig.add_subplot(gs[0, 2])   # top view    x-y   fixed k

ax_pi = fig.add_subplot(gs[1, 0])   # profile along x
ax_pj = fig.add_subplot(gs[1, 1])   # profile along y
ax_pk = fig.add_subplot(gs[1, 2])   # profile along z

for ax in [ax_jk, ax_ik, ax_ij, ax_pi, ax_pj, ax_pk]:
    ax.set_facecolor('#0d0d1a')
    ax.tick_params(colors='#aaaacc', labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor('#333355')

CMAP  = 'RdBu_r'
state = {'comp': 'u', 'i': NI // 2, 'j': NJ // 2, 'k': NK // 2}

# Pre-build meshgrids once (coords don't change)
ZZ_jk, YY_jk = np.meshgrid(z_coords, y_coords)   # inlet face:  z horiz, y vert
XX_ik, ZZ_ik = np.meshgrid(x_coords, z_coords)   # side view:   x horiz, z vert
XX_ij, YY_ij = np.meshgrid(x_coords, y_coords)   # top view:    x horiz, y vert

def clim(arr):
    s = 3.0 * float(np.std(arr))
    return -s, s

def fmt_mm(val):
    return f"{val*1e3:.2f} mm"

def update_plots(_=None):
    d      = components[state['comp']]
    comp   = state['comp']
    i0, j0, k0 = state['i'], state['j'], state['k']
    xi, yj, zk = x_coords[i0], y_coords[j0], z_coords[k0]

    # Slices
    plane_jk = d[i0, :, :]          # (NJ, NK)  — inlet face
    plane_ik = d[:, j0, :].T        # (NK, NI)  — side view,  x on horiz
    plane_ij = d[:, :, k0].T        # (NJ, NI)  — top view,   x on horiz

    for ax, plane, XX, YYp, title, xl, yl, vx, vy in [
        (ax_jk, plane_jk, ZZ_jk, YY_jk,
         f"{comp}  inlet face  i={i0}  x={fmt_mm(xi)}", "z (m)", "y (m)", zk, yj),
        (ax_ik, plane_ik, XX_ik, ZZ_ik,
         f"{comp}  side view   j={j0}  y={fmt_mm(yj)}", "x (m)", "z (m)", xi, zk),
        (ax_ij, plane_ij, XX_ij, YY_ij,
         f"{comp}  top view    k={k0}  z={fmt_mm(zk)}", "x (m)", "y (m)", xi, yj),
    ]:
        ax.cla()
        ax.set_facecolor('#0d0d1a')
        lo, hi = clim(plane)
        ax.pcolormesh(XX, YYp, plane, cmap=CMAP, vmin=lo, vmax=hi, shading='auto')
        ax.set_aspect('equal')
        ax.set_title(title, color='#aaaacc', fontsize=7, fontfamily='monospace')
        ax.set_xlabel(xl, color='#aaaacc', fontsize=7)
        ax.set_ylabel(yl, color='#aaaacc', fontsize=7)
        ax.tick_params(colors='#aaaacc', labelsize=6)
        ax.axvline(vx, color='#ffff66', lw=0.7, alpha=0.8)
        ax.axhline(vy, color='#ffff66', lw=0.7, alpha=0.8)

    # Line profiles
    for ax, ydata, xdata, xl, title in [
        (ax_pi, d[:, j0, k0],  x_coords,
         "x (m)", f"{comp} along x   y={fmt_mm(yj)}  z={fmt_mm(zk)}"),
        (ax_pj, d[i0, :, k0],  y_coords,
         "y (m)", f"{comp} along y   x={fmt_mm(xi)}  z={fmt_mm(zk)}"),
        (ax_pk, d[i0, j0, :],  z_coords,
         "z (m)", f"{comp} along z   x={fmt_mm(xi)}  y={fmt_mm(yj)}"),
    ]:
        ax.cla()
        ax.set_facecolor('#0d0d1a')
        ax.plot(xdata, ydata, color='#66aaff', linewidth=0.6)
        ax.axhline(0, color='#445566', linewidth=0.5)
        ax.set_title(title, color='#aaaacc', fontsize=7, fontfamily='monospace')
        ax.set_xlabel(xl, color='#aaaacc', fontsize=7)
        ax.tick_params(colors='#aaaacc', labelsize=6)

    fig.canvas.draw_idle()

# ---- Sliders ----

sl_color = '#2a2a4a'
sl_ax_i  = fig.add_axes([0.15, 0.15, 0.70, 0.022], facecolor=sl_color)
sl_ax_j  = fig.add_axes([0.15, 0.11, 0.70, 0.022], facecolor=sl_color)
sl_ax_k  = fig.add_axes([0.15, 0.07, 0.70, 0.022], facecolor=sl_color)

sl_i = Slider(sl_ax_i, f"i/x  [{x_coords[0]*1e3:.1f}–{x_coords[-1]*1e3:.1f} mm]",
              0, NI-1, valinit=state['i'], valstep=1, color='#4466aa')
sl_j = Slider(sl_ax_j, f"j/y  [{y_coords[0]*1e3:.1f}–{y_coords[-1]*1e3:.1f} mm]",
              0, NJ-1, valinit=state['j'], valstep=1, color='#4466aa')
sl_k = Slider(sl_ax_k, f"k/z  [{z_coords[0]*1e3:.1f}–{z_coords[-1]*1e3:.1f} mm]",
              0, NK-1, valinit=state['k'], valstep=1, color='#4466aa')

for sl in [sl_i, sl_j, sl_k]:
    sl.label.set_color('white');  sl.label.set_fontsize(7)
    sl.valtext.set_color('white'); sl.valtext.set_fontsize(7)

sl_i.on_changed(lambda v: (state.update({'i': int(v)}), update_plots()))
sl_j.on_changed(lambda v: (state.update({'j': int(v)}), update_plots()))
sl_k.on_changed(lambda v: (state.update({'k': int(v)}), update_plots()))

# ---- Component selector ----

radio_ax = fig.add_axes([0.005, 0.07, 0.09, 0.13], facecolor='#1a1a2e')
radio    = RadioButtons(radio_ax, comp_labels, active=0)
for lbl in radio.labels:
    lbl.set_color('white'); lbl.set_fontsize(8)
radio.ax.set_facecolor('#1a1a2e')
radio.on_clicked(lambda lbl: (state.update({'comp': lbl}), update_plots()))

# ---- Print stats button ----

btn_ax = fig.add_axes([0.005, 0.02, 0.09, 0.04], facecolor='#2a2a4a')
btn    = Button(btn_ax, 'Print stats', color='#2a2a4a', hovercolor='#4466aa')
btn.label.set_color('white'); btn.label.set_fontsize(8)

def print_stats(_):
    d  = components[state['comp']]
    i0, j0, k0 = state['i'], state['j'], state['k']
    print(f"\n--- Slice stats ({state['comp']}) ---")
    print(f"  inlet face  i={i0}  x={fmt_mm(x_coords[i0])}: "
          f"mean={np.mean(d[i0,:,:]):.4f}  std={np.std(d[i0,:,:]):.4f}")
    print(f"  side view   j={j0}  y={fmt_mm(y_coords[j0])}: "
          f"mean={np.mean(d[:,j0,:]):.4f}  std={np.std(d[:,j0,:]):.4f}")
    print(f"  top view    k={k0}  z={fmt_mm(z_coords[k0])}: "
          f"mean={np.mean(d[:,:,k0]):.4f}  std={np.std(d[:,:,k0]):.4f}")

btn.on_clicked(print_stats)

update_plots()
plt.show()