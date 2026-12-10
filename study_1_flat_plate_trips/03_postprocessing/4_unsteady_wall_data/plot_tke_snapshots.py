"""
Plot surface TKE for a list of snapshot indices from a single case.

Usage:
    python plot_tke_snapshots.py <case_dir> <idx1> <idx2> ...

Example:
    python plot_tke_snapshots.py /mnt/Tank/blade_test_param_study/blade_xtripnone_... 100 150 200
"""

import sys
import gc
import os
import pickle
import warnings

import numpy as np
import matplotlib.pyplot as plt
from functions import set_mpl_params, read_case, read_flo_uc_mem

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# CLI args
# ---------------------------------------------------------------------------
if len(sys.argv) < 3:
    print(__doc__)
    sys.exit(1)

case_dir   = sys.argv[1]
index_list = [int(x) for x in sys.argv[2:]]
name       = case_dir.rsplit('/', 1)[-1]

cm = set_mpl_params(0.5, grid_on=False)

# ---------------------------------------------------------------------------
# Case properties
# ---------------------------------------------------------------------------
case  = read_case(case_dir)
gamma = case['gas']['gamma']
gm1   = gamma - 1.0
p0    = case['bcs']['Poin']
T0    = case['bcs']['Toin']
cp    = case['gas']['cp']

# ---------------------------------------------------------------------------
# Load pre-computed mean data
# ---------------------------------------------------------------------------
mean_pkl = f"/mnt/Tank/blade_test_param_study/case_mean_data/{name}_case_mean_data.pkl"
with open(mean_pkl, "rb") as f:
    case_mean_data = pickle.load(f)

prop_mean2 = case_mean_data['prop']
geom_mean2 = case_mean_data['geom']
bcs        = case_mean_data['bcs']
total_time = case_mean_data['total_time']
del case_mean_data
gc.collect()

ni, nj = np.shape(prop_mean2[0]['u'])

nu_inlet = bcs['nu_inlet']
mu_inlet = bcs['mu_inlet']
ro_inlet = bcs['ro_inlet']

# ---------------------------------------------------------------------------
# Freestream velocity at yd = 0.018
# ---------------------------------------------------------------------------
yd_fs = 0.018
u_fs  = []
ro_fs = []

for i, _ in enumerate(geom_mean2[0]['x'][:, 0]):
    idx = np.argmin(np.abs(geom_mean2[0]['y'][i, :] - yd_fs))
    if geom_mean2[0]['y'][i, idx] > yd_fs and idx > 0:
        y1, y2   = geom_mean2[0]['y'][i, idx - 1], geom_mean2[0]['y'][i, idx]
        u1, u2   = prop_mean2[0]['u'][i, idx - 1], prop_mean2[0]['u'][i, idx]
        ro1, ro2 = prop_mean2[0]['ro'][i, idx - 1], prop_mean2[0]['ro'][i, idx]
    else:
        y1, y2   = geom_mean2[0]['y'][i, idx], geom_mean2[0]['y'][i, idx + 1]
        u1, u2   = prop_mean2[0]['u'][i, idx], prop_mean2[0]['u'][i, idx + 1]
        ro1, ro2 = prop_mean2[0]['ro'][i, idx], prop_mean2[0]['ro'][i, idx + 1]
    u_fs.append(u1 + (yd_fs - y1) * (u2 - u1) / (y2 - y1))
    ro_fs.append(ro1 + (yd_fs - y1) * (ro2 - ro1) / (y2 - y1))

u_fs  = np.array(u_fs)
ro_fs = np.array(ro_fs)

# ---------------------------------------------------------------------------
# Span / 3-D geometry
# ---------------------------------------------------------------------------
import pandas as pd
span = pd.read_csv(f'{case_dir}/span_1.txt', header=None, delim_whitespace=True)
span = np.array(span.iloc[:, 0])
nk   = len(span)

geom3d = {0: {
    'x': np.repeat(geom_mean2[0]['x'][:, :, np.newaxis], nk, axis=2),
    'y': np.repeat(geom_mean2[0]['y'][:, :, np.newaxis], nk, axis=2),
    'z': np.tile(span[np.newaxis, np.newaxis, :], (ni, nj, 1)),
}}

ufs_2d = np.tile(u_fs[:, None], (1, nk))

# ---------------------------------------------------------------------------
# Slice-time lookup
# ---------------------------------------------------------------------------
data         = np.loadtxt(f'{case_dir}/slice_time.txt')
slice_number = data[:, 0].astype(int)
time_values  = data[:, 1]

# ---------------------------------------------------------------------------
# TKE extraction (same logic as process_file_30, TKE only)
# ---------------------------------------------------------------------------
def extract_tke(idx):
    prop = read_flo_uc_mem(case_dir, idx)

    u_y1 = prop[0]['u'][:, 1, :].todense()
    v_y1 = prop[0]['v'][:, 1, :].todense()
    w_y1 = prop[0]['w'][:, 1, :].todense()

    del prop
    gc.collect()

    Cf = (u_y1 / geom3d[0]['y'][:, 1, :]) * mu_inlet / (0.5 * ro_inlet * ufs_2d**2)

    u_dash = u_y1 - prop_mean2[0]['u'][:, 1, np.newaxis]
    v_dash = v_y1 - prop_mean2[0]['v'][:, 1, np.newaxis]
    w_dash = w_y1

    del u_y1, v_y1, w_y1

    np.square(u_dash, out=u_dash)
    np.square(v_dash, out=v_dash)
    np.square(w_dash, out=w_dash)

    tke  = 0.5 * (u_dash + v_dash + w_dash)
    time = time_values[np.where(slice_number == idx)[0][0]]

    del u_dash, v_dash, w_dash
    gc.collect()

    return tke, Cf, time

# ---------------------------------------------------------------------------
# Figure: nrows=1, ncols=len(index_list)
# ---------------------------------------------------------------------------
ncols  = len(index_list)
width  = 5 * ncols * cm
height = 5 * cm

fig, axs = plt.subplots(1, ncols, figsize=(width, height), sharey=True)
if ncols == 1:
    axs = [axs]

x_surf = geom3d[0]['x'][:, 1, :]
z_surf = geom3d[0]['z'][:, 1, :]

for ax, idx in zip(axs, index_list):
    print(f'Processing snapshot {idx}...')
    tke, Cf, t = extract_tke(idx)

    pcm = ax.pcolormesh(x_surf, z_surf, tke, shading='auto', cmap='jet')
    pcm.set_clim(0, 40)

    if 1==0:
        bub_mask = np.where(Cf < 1e-3, 1.0, np.nan)
        ax.pcolormesh(x_surf, z_surf, bub_mask, shading='auto',
                    cmap='gray', vmin=0, vmax=1)

    ax.set_xlabel(r'$\hat{x}$')
    ax.set_xlim(0.15, 0.95)
    ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))

    x_mid = 0.5 * (x_surf.min() + x_surf.max())
    z_mid = 0.5 * (z_surf.min() + z_surf.max())
    ax.text(x_mid, 5e-2, f't={t:.5f} s', fontsize=8,
            color='white', ha='center', va='center')

    del tke
    gc.collect()

axs[0].set_ylabel(r'$\hat{z}$')

plt.tight_layout(pad=0.5 * cm)

outfile = f"{case_dir}/tke_snapshots_{'_'.join(str(i) for i in index_list)}.png"
fig.savefig(outfile, dpi=400, bbox_inches='tight')
print(f'Saved: {outfile}')
plt.close(fig)
