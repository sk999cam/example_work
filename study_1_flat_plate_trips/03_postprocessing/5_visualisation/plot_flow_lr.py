import numpy as np
from functions import *
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import os

#supress all warnings
import warnings
warnings.filterwarnings("ignore")

cm = set_mpl_params(0.5, grid_on = False)

def report_and_highlight_nans(data, c1, c2, label1, label2, plane_name):
    nan_mask = np.isnan(data)
    n = int(np.sum(nan_mask))
    if n == 0:
        print(f'  [NaN check] {plane_name}: no NaNs found')
        return
    print(f'  [NaN check] {plane_name}: {n} NaN(s) detected')
    idxs = np.argwhere(nan_mask)
    limit = min(n, 50)
    for k in range(limit):
        ix = tuple(idxs[k])
        print(f'    index={list(ix)}  {label1}={c1[ix]:.6g}  {label2}={c2[ix]:.6g}')
    if n > limit:
        print(f'    ... and {n - limit} more NaN locations')
    ax = plt.gca()
    ax.scatter(c1[nan_mask], c2[nan_mask],
               color='red', marker='x', s=40, linewidths=0.8,
               zorder=10, label=f'NaN ({n})')
    ax.legend(fontsize=6, loc='best')

case_dir = '/mnt/Tank/blade_test_param_study/type2_sweep/blade_xtrip02_Mpeak05_xpeak06_ReL278_Mte040_halftrip'
#case_dir = '/mnt/Tank/blade_test_param_study/blade_xtripnone_Mpeak05_xpeak06_ReL278_Mte040'

# Physical coordinates for slice planes
x_slice = 0.4   # x location for yz plane (i=const)
y_slice = 0.0   # y location for xz plane (j=const)
z_slice = 0.0   # z location for xy plane (k=const)

print('Reading Case')
case = read_case_lr(case_dir)
blk = case['blk']
gas = case['gas']

ni, nj = np.shape(blk[0]['x'])
nk = int(np.ceil(case['solver']['nk'] / 2))

i_slice = int(np.argmin(np.abs(blk[0]['x'][:, nj//2] - x_slice)))
j_slice = int(np.argmin(np.abs(blk[0]['y'][ni//2, :] - y_slice)))
print(f'  x_slice={x_slice} -> i={i_slice} (x={blk[0]["x"][i_slice, nj//2]:.4g})')
print(f'  y_slice={y_slice} -> j={j_slice} (y={blk[0]["y"][ni//2, j_slice]:.4g})')

# import trip properties
trip_file = f'{case_dir}/trip.txt'
with open(trip_file, 'r') as file:
    trip = []
    for line in file:
        trip.append([float(value) for value in line.split()])

trip_mode = int(trip[0][1])
x_trip    = trip[0][2]
r_trip    = trip[0][3]
s_trip    = trip[0][4] if len(trip[0]) > 4 else 4 * r_trip  # centre-to-centre spacing

if nk <= 1:
    print('Reading 2D LR flow')
    prop, geom = read_flo_lr(case_dir)

    plt.figure()
    pcm = plt.pcolormesh(geom[0]['x'], geom[0]['y'], prop[0]['mach'][:,:])
    plt.colorbar(pcm)
    plt.axis('equal')
    report_and_highlight_nans(prop[0]['mach'][:,:], geom[0]['x'], geom[0]['y'], 'x', 'y', '2D mach (xy)')
    plt.show()
else:
    span = pd.read_csv('{}/span_1.txt'.format(case_dir), header=None, delim_whitespace=True)
    span = np.array(span.iloc[:,0])
    if len(span) != nk:
        span = span[::2]

    k_slice = int(np.argmin(np.abs(span - z_slice)))
    print(f'  z_slice={z_slice} -> k={k_slice} (z={span[k_slice]:.4g})')

    gam = gas['gamma']
    cp  = gas['cp']
    cv  = cp / gam
    rgas = cp - cv

    # --- xy plane at k = k_slice ---
    print(f'Reading xy plane (k={k_slice})')
    prop_k, geom_k = read_flo_subvolume_lr(
        case_dir, (0, ni-1), (0, nj-1), (k_slice, k_slice)
    )
    u_k = prop_k[0]['u'][:, :, 0]
    v_k = prop_k[0]['v'][:, :, 0]
    w_k = prop_k[0]['w'][:, :, 0]
    T_k = prop_k[0]['T'][:, :, 0]

    print(np.min(u_k), np.max(u_k))
    vel_k = np.sqrt(u_k*u_k + v_k*v_k + w_k*w_k)
    mach_k = vel_k / np.sqrt(gam * rgas * T_k)

    x_k = geom_k[0]['x']
    y_k = geom_k[0]['y']

    vmin = 0
    vmax = 0.3

    plt.figure(figsize=(2*9.5*cm, 4*cm))
    pcm = plt.pcolormesh(x_k, y_k, mach_k, vmin=vmin, vmax=vmax)
    plt.colorbar(pcm)
    plt.xlabel('$\\hat{x}$')
    plt.ylabel('$\\hat{y}$')
    report_and_highlight_nans(mach_k, x_k, y_k, 'x', 'y', f'3D mach xy-plane (k={k_slice})')
    if j_slice < nj:
        plt.plot(x_k[:, j_slice], y_k[:, j_slice], color='C1', ls='--', lw=1, label=f'y={y_slice:.3g} (xz plane)')
    if i_slice < ni:
        plt.plot(x_k[i_slice, :], y_k[i_slice, :], color='C0', ls='--', lw=1, label=f'x={x_slice:.3g} (yz plane)')
    plt.legend(fontsize=6)
    plt.gca().set_aspect('equal')
    plt.tight_layout(pad=0.5)
    case_name = os.path.basename(case_dir.rstrip('/'))
    #plt.savefig(f'figures/flow_lr_slice_y_{case_name}.png', format="png", bbox_inches='tight', dpi=500)
    #plt.show()

    del prop_k, geom_k, u_k, v_k, w_k, T_k, vel_k, mach_k

    # --- xz plane at j = j_slice ---
    print(f'Reading xz plane (j={j_slice})')
    prop_j, geom_j = read_flo_subvolume_lr(
        case_dir, (0, ni-1), (j_slice, j_slice), (0, nk-1)
    )
    u_j = prop_j[0]['u'][:, 0, :]

    x_j = geom_j[0]['x'][:, 0]
    x_j = np.repeat(x_j[:, np.newaxis], nk, axis=1)
    z_j = np.tile(span[np.newaxis, :], (ni, 1))

    print(f"u_j: {u_j.shape}, x_j: {x_j.shape}, z_j: {z_j.shape}, span: {span.shape}, nk: {nk}")
    print(x_j.dtype, z_j.dtype, u_j.dtype)
    plt.figure(figsize=(40, 6))
    pcm = plt.pcolormesh(x_j, z_j, u_j)
    plt.xlabel('x/d')
    plt.ylabel('z/d')
    plt.colorbar(pcm)
    report_and_highlight_nans(u_j, x_j, z_j, 'x', 'z', f'3D u xz-plane (j={j_slice})')
    plt.axhline(span[k_slice], color='C2', ls='--', lw=1, label=f'z={z_slice:.3g} (xy plane)')
    if i_slice < ni:
        plt.axvline(x_j[i_slice, 0], color='C0', ls='--', lw=1, label=f'x={x_slice:.3g} (yz plane)')
    if trip_mode == 2:
        z_nearest = np.round(z_j / s_trip) * s_trip
        in_trip   = (x_j - x_trip)**2 + (z_j - z_nearest)**2 <= r_trip**2
        trip_show = np.ma.masked_where(~in_trip, np.zeros_like(u_j))
        plt.pcolormesh(x_j, z_j, trip_show, cmap='binary_r', vmin=0, vmax=1, zorder=5)
    plt.legend(fontsize=6)
    plt.gca().set_aspect('equal')
    plt.tight_layout(pad=0.5)
    #plt.show()

    del prop_j, geom_j, u_j, x_j, z_j

    # --- yz plane at i = i_slice ---
    print(f'Reading yz plane (i={i_slice})')
    prop_i, geom_i = read_flo_subvolume_lr(
        case_dir, (i_slice, i_slice), (0, nj-1), (0, nk-1)
    )
    u_i = prop_i[0]['u'][0, :, :]

    y_i = geom_i[0]['y'][0, :]
    y_i = np.repeat(y_i[:, np.newaxis], nk, axis=1)
    z_i = np.tile(span[np.newaxis, :], (nj, 1))

    # --- d99 at inlet ---
    y_1d = y_i[:, 0]                    # wall-normal coords, shape (nj,)
    y_wall = y_1d[np.argmin(np.abs(y_1d))]
    d99_vals = []
    for kk in range(nk):
        u_prof = u_i[:, kk]
        if np.any(np.isnan(u_prof)):
            continue
        u_inf = np.max(u_prof)
        target = 0.99 * u_inf
        idx = np.where(u_prof >= target)[0]
        if len(idx) == 0:
            continue
        j1 = idx[0]
        j0 = max(j1 - 1, 0)
        y_99 = float(np.interp(target, u_prof[j0:j1+1], y_1d[j0:j1+1])) if j1 > j0 else float(y_1d[j1])
        d99_vals.append(y_99 - y_wall)
    d99_avg = np.mean(d99_vals) if d99_vals else float('nan')
    print(f'  [d99] x={x_slice:.3g} (i={i_slice}): span-averaged d99 = {d99_avg:.6g}  ({len(d99_vals)}/{nk} valid spanwise stations)')

    plt.figure(figsize=(40, 6))
    pcm = plt.pcolormesh(z_i, y_i, u_i)
    plt.xlabel('z/d')
    plt.ylabel('y/d')
    plt.colorbar(pcm)
    report_and_highlight_nans(u_i, z_i, y_i, 'z', 'y', f'3D u yz-plane (i={i_slice})')
    plt.axvline(span[k_slice], color='C2', ls='--', lw=1, label=f'z={z_slice:.3g} (xy plane)')
    if j_slice < nj:
        plt.axhline(y_i[j_slice, 0], color='C1', ls='--', lw=1, label=f'y={y_slice:.3g} (xz plane)')
    plt.legend(fontsize=6)
    plt.gca().set_aspect('equal')
    plt.tight_layout(pad=0.5)

    del prop_i, geom_i, u_i, y_i, z_i

    # --- spanwise-averaged u at j=-1 (top of domain) vs prescribed freestream ---
    print(f'Reading xz plane (j={nj-1}) for spanwise-averaged freestream')
    prop_t, geom_t = read_flo_subvolume_lr(
        case_dir, (0, ni-1), (nj-1, nj-1), (0, nk-1)
    )
    u_top = prop_t[0]['u'][:, 0, :]          # (ni, nk)
    u_top_avg = np.nanmean(u_top, axis=1)    # spanwise average
    x_top = geom_t[0]['x'][:, 0]

    fs_txt = os.path.join(case_dir, 'freestream.txt')
    fs_data = np.loadtxt(fs_txt, skiprows=1)
    x_set = fs_data[:, 0]
    u_set = fs_data[:, 1]

    plt.figure(figsize=(2*9.5*cm, 6*cm))
    plt.plot(x_top, u_top_avg, color='k', label='DNS ($j=-1$, spanwise avg)')
    plt.plot(x_set, u_set,     color='r', ls='--', lw=0.8, label='prescribed')
    plt.xlabel('$x$ [m]')
    plt.ylabel('$U$ [m/s]')
    plt.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    plt.legend()
    plt.tight_layout(pad=0.5)

    del prop_t, geom_t, u_top

    plt.show()
