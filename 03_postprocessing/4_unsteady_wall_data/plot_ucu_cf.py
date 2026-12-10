import numpy as np
from functions import *
import matplotlib.pyplot as plt
import os
import fnmatch
from scipy.interpolate import interp1d
from matplotlib.ticker import ScalarFormatter
from multiprocessing import Pool
import multiprocessing as mp
from tqdm import tqdm  # Import tqdm for progress bar
import gc  # Import garbage collector to free memory
import sys
from scipy.sparse import csr_matrix
import sparse
from sparse import COO
from matplotlib.colors import LinearSegmentedColormap
import pickle
import time

# White → Green
cmap_wgr = LinearSegmentedColormap.from_list(
    'white_to_green',
    ['#ffffff', '#00ff00']
)

#supress all warnings
import warnings
import json
warnings.filterwarnings("ignore")


cm = set_mpl_params(0.5, grid_on=False)

case_dir = '/mnt/Tank/blade_test_param_study/type2_sweep/blade_xtrip045_Mpeak05_xpeak06_ReL278_Mte040_thirdtrip'
#case_dir = '/mnt/Tank/blade_test_param_study/blade_xtripnone_Mpeak05_xpeak06_ReL278_Mte040'
#case_dir = '/mnt/Tank/blade_test_param_study/blade_extend_trial'

name = case_dir.rsplit('/', 1)[-1]

mean2_list = []
for filename in os.listdir(case_dir):
    if fnmatch.fnmatch(filename, 'mean2_1_*'):
        try:
            mean2_list.append(int(filename[8:]))
        except ValueError:
            pass

nmean = np.array(sorted(mean2_list))



# import trip properties
trip_file = f'{case_dir}/trip.txt'
with open(trip_file, 'r') as file:
    trip = []
    for line in file:
        trip.append([float(value) for value in line.split()])

    xtrip = trip[0][2]
    dtrip = 2 * trip[0][3]

# import case properties
case = read_case(case_dir)

gamma = case['gas']['gamma']
gm1 = gamma - 1.0
p0 = case['bcs']['Poin']
rgas = 287#case['gas']['rgas']
cp = case['gas']['cp']
T0 = case['bcs']['Toin']
pr = case['gas']['pr']

print('Case name:', name)
print('--------------------------------------')
print('Importing mean2 data...')

# import a mean2 file to get grid info
name = case_dir.rsplit('/', 1)[-1]

# Define the input file path
input_file = f"/mnt/Tank/blade_test_param_study/case_mean_data/{name}_case_mean_data.pkl"

with open(input_file, "rb") as f:
    case_mean_data = pickle.load(f)

prop_mean2 = case_mean_data['prop']
geom_mean2 = case_mean_data['geom']
bcs = case_mean_data['bcs']
trip = case_mean_data['trip']
total_time = case_mean_data['total_time']

del case_mean_data
gc.collect()

ni, nj = np.shape(prop_mean2[0]['u'])

#deal with bcs
nu_inlet = bcs['nu_inlet']
mu_inlet = bcs['mu_inlet']
ro_inlet = bcs['ro_inlet']

#deal with trip
ifLEtrip = int(trip[0][0])
if ifLEtrip == 1:
    xtrip = trip[0][2]
    dtrip = trip[0][3]
else:
    xtrip = 'none'
    dtrip = 1


# define freestream velocity
yd_fs = 0.018
u_fs = []
y_fs = []
ro_fs = []

print('Finding freestream properties at yd = {:.4f}'.format(yd_fs))

for i, x in enumerate(geom_mean2[0]['x'][:, 0]):
    idx_closest = np.argmin(np.abs(geom_mean2[0]['y'][i, :] - yd_fs))

    if geom_mean2[0]['y'][i, idx_closest] > yd_fs and idx_closest > 0:
        y1, y2 = geom_mean2[0]['y'][i, idx_closest - 1], geom_mean2[0]['y'][i, idx_closest]
        u1, u2 = prop_mean2[0]['u'][i, idx_closest - 1], prop_mean2[0]['u'][i, idx_closest]
        ro1, ro2 = prop_mean2[0]['ro'][i, idx_closest - 1], prop_mean2[0]['ro'][i, idx_closest]
    else:
        y1, y2 = geom_mean2[0]['y'][i, idx_closest], geom_mean2[0]['y'][i, idx_closest + 1]
        u1, u2 = prop_mean2[0]['u'][i, idx_closest], prop_mean2[0]['u'][i, idx_closest + 1]
        ro1, ro2 = prop_mean2[0]['ro'][i, idx_closest], prop_mean2[0]['ro'][i, idx_closest + 1]

    u_fs.append(u1 + (yd_fs - y1) * (u2 - u1) / (y2 - y1))
    ro_fs.append(ro1 + (yd_fs - y1) * (ro2 - ro1) / (y2 - y1))
    y_fs.append(yd_fs)



ro_fs = np.array(ro_fs)
u_fs = np.array(u_fs)
y_fs = np.array(y_fs)

Re = ro_fs[450] * u_fs[450] * 0.9 / nu_inlet

print('importing span properties')
#import span properties
span = pd.read_csv('{}/span_1.txt'.format(case_dir), header=None, delim_whitespace=True)
span = np.array(span.iloc[:,0])

nk = len(span)

print('making 3D geometry')
#make 3d geometry
geom3d = {0: {'x': np.repeat(geom_mean2[0]['x'][:, :, np.newaxis], nk, axis=2),
                'y': np.repeat(geom_mean2[0]['y'][:, :, np.newaxis], nk, axis=2),
                'z': np.tile(span[np.newaxis, np.newaxis, :], (ni, nj, 1))}}


#make 3d ufs

ufs_2d = u_fs[:, None]     # shape (ni, 1)
ufs_2d = np.tile(ufs_2d, (1, nk))             # shape (ni, nk)

flo2_list = []
for filename in os.listdir(case_dir):
    if fnmatch.fnmatch(filename, 'ucu2_1_*'):
        file_path = os.path.join(case_dir, filename)
        file_creation_time = os.path.getctime(file_path)
        # Check if the file was created before February 1, 2026
        if file_creation_time < time.mktime(time.strptime('2026-02-01', '%Y-%m-%d')):
            try:
                flo2_list.append(int(filename[7:]))
            except ValueError:
                pass

nflo = np.array(sorted(flo2_list))
nflo = nflo[-240:]#[200:440] #[-320:]

print('Number of ucu2 files:', len(nflo))

#open a file called slice_time.txt to read time info
# Load the data
data = np.loadtxt(f'{case_dir}/slice_time.txt')

# Separate columns
slice_number = data[:, 0].astype(int)
time_values = data[:, 1]

# O(1) slice -> time lookup instead of an np.where scan per file
time_lookup = dict(zip(slice_number.tolist(), time_values.tolist()))

# The ucu2 slices can hold fewer spanwise planes than case['solver']['nk'] --
# e.g. slices written before the span was refined. read_flo_uc_mem sizes the
# array from solver nk, so the missing planes come back as zeros and would
# render as an empty band across the top of every contour. Probe one slice and
# keep only the planes that actually carry data.
_probe = read_flo_uc_mem(case_dir, nflo[0])[0]['u'][:, 1, :].todense()
_filled = np.flatnonzero((_probe != 0).any(axis=0))
nk_data = int(_filled[-1]) + 1 if _filled.size else nk
del _probe, _filled
gc.collect()

if nk_data != nk:
    print(f'WARNING: ucu2 slices carry {nk_data} of {nk} spanwise planes '
          f'(solver nk = {nk}); plotting z up to {span[nk_data-1]:.4g}')

k_data = slice(0, nk_data)

# precomputed constants for the wall Cf (avoids redoing the same divides per file)
cf_wall_factor = mu_inlet / (0.5 * ro_inlet * ufs_2d[:, k_data]**2
                             * geom3d[0]['y'][:, 1, k_data])
x_wall = geom3d[0]['x'][:, 1, 0]                # 1D x along the wall
x_wall_2d = geom3d[0]['x'][:, 1, k_data]        # 2D x for pcolormesh
z_wall_2d = geom3d[0]['z'][:, 1, k_data]        # 2D z for pcolormesh

CF_BUB_THRESH = 1e-3   # Cf below this is treated as separated / masked


def cf_wall(i):
    """Wall Cf (ni, nk_data) and the time of slice i. Slices before densifying."""
    prop = read_flo_uc_mem(case_dir, i)
    u_y1 = prop[0]['u'][:, 1, k_data].todense()
    del prop

    Cf = u_y1 * cf_wall_factor
    del u_y1

    return Cf, time_lookup[int(i)]


#print(time_values)
def process_file_0(i):
    prop = read_flo_uc_mem(case_dir, i)

    u = prop[0]['u']
    v = prop[0]['v']
    w = prop[0]['w']


    Cf = (u.todense()[:, 1, :] / geom3d[0]['y'][:, 1, :]) * mu_inlet / (0.5 * ro_inlet * ufs_2d**2)
    time = time_values[np.where(slice_number == i)[0][0]]

    u_dash = u.todense()[:,1,:] - prop_mean2[0]['u'][:, 1, np.newaxis]
    v_dash = v.todense()[:,1,:] - prop_mean2[0]['v'][:, 1, np.newaxis]
    w_dash = w.todense()[:,1,:] - 0#prop_mean2[0]['w'][:, 1, np.newaxis]

    tke = 0.5 * (u_dash**2 + v_dash**2 + w_dash**2)

    del u,v,w, u_dash, v_dash, w_dash
    gc.collect()

    return i, Cf, tke, time

def process_file_00(i):
    prop = read_flo_uc_mem(case_dir, i)

    u = prop[0]['u']
    v = prop[0]['v']
    w = prop[0]['w']

    # Slice first, then densify
    u_y1 = u[:, 1, :].todense()
    v_y1 = v[:, 1, :].todense()
    w_y1 = w[:, 1, :].todense()

    Cf = (u_y1 / geom3d[0]['y'][:, 1, :]) * mu_inlet / (
        0.5 * ro_inlet * ufs_2d**2
    )

    u_dash = u_y1 - prop_mean2[0]['u'][:, 1, np.newaxis]
    v_dash = v_y1 - prop_mean2[0]['v'][:, 1, np.newaxis]
    w_dash = w_y1  # mean = 0

    # In-place TKE
    np.square(u_dash, out=u_dash)
    np.square(v_dash, out=v_dash)
    np.square(w_dash, out=w_dash)

    tke = 0.5 * (u_dash/Re + v_dash + w_dash)

    time = time_values[np.where(slice_number == i)[0][0]]

    del u, v, w, u_y1, v_y1, w_y1, u_dash, v_dash, w_dash
    gc.collect()

    return i, Cf, tke, time

def process_file(i):
    """Reduce one slice to the span-averaged Cf profile + separation indicator."""
    Cf, time = cf_wall(i)

    bub_avg = (Cf < CF_BUB_THRESH).astype(np.int8)   # int8: 8x smaller to pickle back
    # compute spanwise average first (avg over z-direction)
    cf_span_avg = np.nanmean(Cf, axis=1)   # shape (nx_slice,)

    del Cf

    return i, cf_span_avg, bub_avg, time

def process_file_2(i):
    """Cf contour (top) + span-averaged Cf against the global envelope (bottom).

    Needs the globals cf_min / cf_max / cf_mean, which the envelope pass below
    computes (or loads from the cached pkl) before the Pool is forked.
    """
    Cf, time = cf_wall(i)

    Cf_masked = np.ma.masked_less(Cf, CF_BUB_THRESH)
    cf_span_avg = np.nanmean(Cf, axis=1)   # shape (ni,)
    del Cf

    # colormap with the 'bad' (separated) colour set
    cmap = plt.get_cmap('inferno').copy()
    cmap.set_bad('#00ff00')

    fig, axs = plt.subplots(2, figsize=(10*cm, 7*cm), sharex=True)

    pcm = axs[0].pcolormesh(x_wall_2d[:,0:288], z_wall_2d[:,0:288], Cf_masked[:,0:288],
                            shading='auto', cmap=cmap, vmin=0, vmax=0.015,
                            rasterized=True)
    axs[0].set_ylabel('z')

    axs[1].fill_between(x_wall, cf_min, cf_max, color='r', alpha=0.5)
    axs[1].plot(x_wall, cf_max, '--r', alpha=0.5)
    axs[1].plot(x_wall, cf_min, '--r', alpha=0.5)
    axs[1].plot(x_wall, cf_mean, '--k', alpha=0.5)
    axs[1].plot(x_wall, cf_span_avg, '-k')
    axs[1].set_ylabel('$C_f$')
    axs[1].set_xlabel('x')

    for ax in axs:
        ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))

    plt.tight_layout(pad=0.5*cm)

    #add the time to the plot -- axes coords + clipped, so a white label can
    #never sit outside the axes and blow up the bbox_inches='tight' crop
    axs[0].text(0.01, 0.98,
                f'{time:.6f} s',
                transform=axs[0].transAxes,
                fontsize=10,
                color='white',
                clip_on=True,
                verticalalignment='top',
                horizontalalignment='left')

    fig.savefig(f"{case_dir}/ucu2_cf_{i}.png", format="png", bbox_inches='tight')
    plt.close(fig)

    del Cf_masked, pcm, cf_span_avg, fig, axs, cmap

def process_file_3(i):
    prop = read_flo_uc_mem(case_dir, i)

    u = prop[0]['u']
    v = prop[0]['v']
    w = prop[0]['w']
    T = prop[0]['T']

    

    vel_mag = u #np.sqrt(u**2 + v**2 + w**2)
    vel = vel_mag.todense()

    Cf = (vel[:, 1, :] / geom3d[0]['y'][:, 1, :]) * mu_inlet / (0.5 * ro_inlet * ufs_2d**2)

    u_dash = u.todense()[:,1,:] - prop_mean2[0]['u'][:, 1, np.newaxis]
    v_dash = v.todense()[:,1,:] - prop_mean2[0]['v'][:, 1, np.newaxis]
    w_dash = w.todense()[:,1,:] - 0#prop_mean2[0]['w'][:, 1, np.newaxis]

    tke = 0.5 * (u_dash**2 + v_dash**2 + w_dash**2)

    dy = geom3d[0]['y'][:,1,:] #- 0   distance from wall at y=0
    du_dy = u_dash / dy
    dv_dy = v_dash / dy
    dw_dy = w_dash / dy

    epsilon = nu_inlet * (du_dy**2 + dv_dy**2 + dw_dy**2)

    #print(np.mean(epsilon), np.min(epsilon), np.max(epsilon))

    del prop, u, v, w, vel_mag, vel
    gc.collect()

    time = time_values[np.where(slice_number == i)[0][0]]
    #print(i, time)

    # plot Cf
    # create masked array (mask negatives)
    Cf_masked = np.ma.masked_where(Cf < 10e-4, Cf)
    cf_span_avg = np.nanmean(Cf, axis=1)   # shape (nx_slice,)

    # get a copy of the colormap and set the 'bad' color for masked values
    cmap = plt.get_cmap('inferno').copy()
    cmap.set_bad('#00ff00')   # masked values -> white

    fig, axs = plt.subplots(3, figsize=(10*cm, 10*cm), sharex=True)  # Set figure size

    pcm = axs[0].pcolormesh(geom3d[0]['x'][:, 1, :], geom3d[0]['z'][:, 1, :], Cf_masked, shading='auto', cmap=cmap)
    pcm.set_clim(vmin=0, vmax=0.015)
    axs[-1].set_xlabel('x')
    axs[0].set_ylabel('z')
    #cbar = fig.colorbar(pcm, ax=axs[0], label='$C_f$', orientation='horizontal', fraction=1)
    #cbar.formatter.set_powerlimits((0, 0))

    pcm3 = axs[1].pcolormesh(geom3d[0]['x'][:, 1, :], geom3d[0]['z'][:, 1, :], tke, shading='auto', cmap='jet')
    pcm3.set_clim(vmin=0, vmax=20)
    axs[1].set_ylabel('z')

    pcm1 = axs[2].pcolormesh(geom3d[0]['x'][:, 1, :], geom3d[0]['z'][:, 1, :], epsilon, shading='auto', cmap='viridis')
    pcm1.set_clim(vmin=6e5, vmax=15e5)
    axs[2].set_ylabel('z')

    #pcm1 = axs[2].pcolormesh(geom3d[0]['x'][:, 1, :], geom3d[0]['z'][:, 1, :], u_dash, shading='auto', cmap='bwr')
    #pcm1.set_clim(vmin=-10, vmax=10)
    #axs[2].set_ylabel('z')

    #pcm2 = axs[3].pcolormesh(geom3d[0]['x'][:, 1, :], geom3d[0]['z'][:, 1, :], v_dash, shading='auto', cmap='bwr')
    #pcm2.set_clim(vmin=-1, vmax=1)
    #axs[3].set_ylabel('z')

    #set the yaxis on both plots to scientific notation
    axs[0].ticklabel_format(axis='y', style='sci', scilimits=(0,0))
    axs[1].ticklabel_format(axis='y', style='sci', scilimits=(0,0))
    axs[2].ticklabel_format(axis='y', style='sci', scilimits=(0,0))
    #axs[3].ticklabel_format(axis='y', style='sci', scilimits=(0,0))




    plt.tight_layout(pad=0.5*cm)  # Reduce padding

    #add the time to the plot
    axs[0].text(geom3d[0]['x'][0, 1, 0]*1.01, 
             geom3d[0]['z'][0, 1, -1]*0.98, 
             f'{time:.6f} s', 
             fontsize=10,
             color='white', 
             verticalalignment='top', 
             horizontalalignment='left')

    
    

    fig.savefig(f"{case_dir}/ucu2_cf_{i}.png", format="png", bbox_inches='tight')
    #plt.show()

    del Cf, Cf_masked, pcm, cf_span_avg, fig, axs, cmap#, cbar
    gc.collect()

def process_file_30(i):
    prop = read_flo_uc_mem(case_dir, i)

    u = prop[0]['u']
    v = prop[0]['v']
    w = prop[0]['w']

    # ---- slice first, then densify ----
    u_y1 = u[:, 1, :].todense()
    v_y1 = v[:, 1, :].todense()
    w_y1 = w[:, 1, :].todense()

    # ---- Cf ----
    Cf = (u_y1 / geom3d[0]['y'][:, 1, :]) * mu_inlet / (
        0.5 * ro_inlet * ufs_2d**2
    )

    # ---- fluctuations ----
    u_dash = u_y1 - prop_mean2[0]['u'][:, 1, np.newaxis]
    v_dash = v_y1 - prop_mean2[0]['v'][:, 1, np.newaxis]
    w_dash = w_y1   # mean = 0

    # ---- TKE (in-place) ----
    np.square(u_dash, out=u_dash)
    np.square(v_dash, out=v_dash)
    np.square(w_dash, out=w_dash)

    tke = 0.5 * (u_dash + v_dash + w_dash)

    # ---- dissipation ----
    dy = geom3d[0]['y'][:, 1, :]

    du_dy = u_dash / dy
    dv_dy = v_dash / dy
    dw_dy = w_dash / dy

    np.square(du_dy, out=du_dy)
    np.square(dv_dy, out=dv_dy)
    np.square(dw_dy, out=dw_dy)

    epsilon = nu_inlet * (du_dy + dv_dy + dw_dy)

    # ---- cleanup early ----
    del prop, u, v, w
    del u_y1, v_y1, w_y1
    del u_dash, v_dash, w_dash
    del du_dy, dv_dy, dw_dy
    gc.collect()

    # ---- time ----
    time = time_values[np.where(slice_number == i)[0][0]]

    # ---- plotting ----
    Cf_masked = np.ma.masked_where(Cf < 1e-3, Cf)
    cf_span_avg = np.nanmean(Cf, axis=1)

    cmap = plt.get_cmap('inferno').copy()
    cmap.set_bad('#00ff00')

    fig, axs = plt.subplots(3, figsize=(10*cm, 10*cm), sharex=True)

    pcm = axs[0].pcolormesh(
        geom3d[0]['x'][:, 1, :],
        geom3d[0]['z'][:, 1, :],
        Cf_masked,
        shading='auto',
        cmap=cmap
    )
    pcm.set_clim(0, 0.015)

    pcm3 = axs[1].pcolormesh(
        geom3d[0]['x'][:, 1, :],
        geom3d[0]['z'][:, 1, :],
        tke,
        shading='auto',
        cmap='jet'
    )
    pcm3.set_clim(0, 20)

    pcm1 = axs[2].pcolormesh(
        geom3d[0]['x'][:, 1, :],
        geom3d[0]['z'][:, 1, :],
        epsilon,
        shading='auto',
        cmap='viridis'
    )
    pcm1.set_clim(6e5, 15e5)

    for ax in axs:
        ax.set_ylabel('z')
        ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))

    axs[-1].set_xlabel('x')

    axs[0].text(
        geom3d[0]['x'][0, 1, 0]*1.01,
        geom3d[0]['z'][0, 1, -1]*0.98,
        f'{time:.6f} s',
        fontsize=10,
        color='white',
        va='top',
        ha='left'
    )

    plt.tight_layout(pad=0.5*cm)
    fig.savefig(f"{case_dir}/ucu2_cf_{i}.png", dpi=200, bbox_inches='tight')

    del Cf, Cf_masked, tke, epsilon, fig, axs, cmap
    gc.collect()

# bub location processing
if 1 == 0:

    chunk_size = 6
    print('Finding Bubble Location... Using chunk size:', chunk_size)
    print('---------------------------------------')



    cf_avg_all = np.zeros((len(nflo), ni))
    time_hist = []

    bub_avg_mean = []

    for chunk_start in range(0, len(nflo), chunk_size):
        chunk_end = min(chunk_start + chunk_size, len(nflo))
        chunk = nflo[chunk_start:chunk_end]

        print(f'Processing chunk: {chunk_start+1} to {chunk_end}')

        # Using Pool for parallel processing
        with Pool(processes=chunk_size) as pool:
            results = pool.map(process_file, chunk)

        for local_idx, (chunki, cf_span_avg, bub_avg, time) in enumerate(results):
            cf_avg_all[chunk_start + local_idx, :] = cf_span_avg
            bub_avg_mean.append(bub_avg)
            time_hist.append(time)


        del results, chunk_end, chunk, chunki, cf_span_avg, local_idx, bub_avg, time
        gc.collect()


    # for every i in cf_avg_all picxk out max and min avlues and recod in an arry
    cf_max = np.max(cf_avg_all, axis=0)
    cf_min = np.min(cf_avg_all, axis=0)
    cf_mean = np.mean(cf_avg_all, axis=0)


    bub_avg_mean = np.array(bub_avg_mean)
    bub_avg_mean = np.mean(bub_avg_mean, axis=0)

    print(np.shape(bub_avg_mean))

    fig1, axs1 = plt.subplots(1, figsize=(10*cm, 5*cm))  # Set figure size

    pcm1 = axs1.pcolormesh(geom3d[0]['x'][:, 1, :], geom3d[0]['z'][:, 1, :], bub_avg_mean, shading='auto', cmap=cmap_wgr)
    #pcm1.set_clim(vmin=0, vmax=0.015)
    axs1.set_xlabel('x')
    axs1.set_ylabel('z')
    axs1.ticklabel_format(axis='y', style='sci', scilimits=(0,0))

    #cbar1 = fig1.colorbar(pcm1, ax=axs1, label='$t_{bub}/t_{total}$', orientation='vertical', fraction=1)
    #cbar1.formatter.set_powerlimits((0, 0))

    plt.tight_layout(pad=0.5*cm)  # Reduce padding

    fig1.savefig(f"/mnt/Tank/blade_test_param_study/bub_loca/{name}_bub_loca.png", format="png", bbox_inches='tight')
    #plt.show()

    bub_span_avg = np.nanmean(bub_avg_mean, axis=1)
    xpos = geom3d[0]['x'][:,0,0]

    #save to jnson
    # Create a dictionary to store the data
    bub_data = {
        "xpos": xpos.tolist(),
        "bub_span_avg": bub_span_avg.tolist(),
        "cf_avg_all": cf_avg_all.tolist(),
        "time_hist": time_hist
    }

    # Define the output file path
    output_file = f"/mnt/Tank/blade_test_param_study/bub_loca/{name}_bub_data.json"

    # Save the data to a JSON file
    with open(output_file, 'w') as json_file:
        json.dump(bub_data, json_file, indent=4)

    print(f"Data saved to {output_file}")

# st data processing
if 1 == 0:
    chunk_size = 20
    print('st Data Processing... Using chunk size:', chunk_size)
    print('---------------------------------------')


    cf_all = np.zeros((len(nflo), ni, nk))
    tke_all = np.zeros((len(nflo), ni, nk))
    time_hist = []


    for chunk_start in range(0, len(nflo), chunk_size):
        chunk_end = min(chunk_start + chunk_size, len(nflo))
        chunk = nflo[chunk_start:chunk_end]

        print(f'Processing chunk: {chunk_start+1} to {chunk_end}')

        # Using Pool for parallel processing
        with Pool(processes=chunk_size) as pool:
            results = pool.map(process_file_00, chunk)

        for local_idx, (chunki, Cf, tke, time) in enumerate(results):
            cf_all[chunk_start + local_idx, :, :] = Cf
            tke_all[chunk_start + local_idx, :, :] = tke
            time_hist.append(time)

            del chunki, Cf, tke, time
            gc.collect()


        del results, chunk_end, chunk, local_idx
        gc.collect()

    xpos = geom3d[0]['x'][:,0,0]

    # Save to pickle
    # Create a dictionary to store the data
    bub_data = {
        "xpos": xpos,
        "cf_all": cf_all,
        "tke_all": tke_all,
        "time_hist": time_hist
    }

    # Define the output file path
    output_file = f"/mnt/Tank/blade_test_param_study/st_data/{name}_st_data.pkl"

    # Save the data to a pickle file
    with open(output_file, 'wb') as pickle_file:
        pickle.dump(bub_data, pickle_file)

    print(f"Data saved to {output_file}")

# ---------------------------------------------------------------------------
# Cf contour + span-averaged Cf movie.
#
# Pass 1 (envelope) reduces every slice to its span-averaged Cf profile and
# takes the min/max/mean over time -> the global envelope. It is cached, so it
# only has to be rerun when nflo or the case changes.
# Pass 2 (plot) needs those globals to exist, so run pass 1 (or the cache load)
# first in the same session.
# ---------------------------------------------------------------------------
cf_env_file = f"{case_dir}/{name}_cf_envelope.pkl"

# pass 1: global Cf envelope
if 1 == 1:
    if os.path.exists(cf_env_file):
        print(f'Loading cached Cf envelope from {cf_env_file}')
        with open(cf_env_file, 'rb') as f:
            cf_env = pickle.load(f)
        cf_min, cf_max, cf_mean = cf_env['cf_min'], cf_env['cf_max'], cf_env['cf_mean']
        del cf_env
    else:
        chunk_size = 20
        print('Computing global Cf envelope... Using chunk size:', chunk_size)
        print('---------------------------------------')

        cf_avg_all = np.zeros((len(nflo), ni))

        for chunk_start in range(0, len(nflo), chunk_size):
            chunk_end = min(chunk_start + chunk_size, len(nflo))
            chunk = nflo[chunk_start:chunk_end]

            print(f'Processing chunk: {chunk_start+1} to {chunk_end}')

            with Pool(processes=chunk_size) as pool:
                for local_idx, (chunki, cf_span_avg, bub_avg, t) in enumerate(
                        pool.imap(process_file, chunk)):
                    cf_avg_all[chunk_start + local_idx, :] = cf_span_avg

            del chunk, chunk_end, chunki, cf_span_avg, bub_avg, t, local_idx
            gc.collect()

        cf_max = np.max(cf_avg_all, axis=0)
        cf_min = np.min(cf_avg_all, axis=0)
        cf_mean = np.mean(cf_avg_all, axis=0)

        with open(cf_env_file, 'wb') as f:
            pickle.dump({'xpos': x_wall, 'cf_min': cf_min,
                         'cf_max': cf_max, 'cf_mean': cf_mean}, f)

        print(f'Cf envelope saved to {cf_env_file}')

        del cf_avg_all
        gc.collect()

# pass 2: Cf contour + span-averaged Cf line
if 1 == 1:
    chunk_size = 5

    print('Generating Cf pictures... Using chunk size:', chunk_size)
    print('---------------------------------------')

    for chunk_start in range(0, len(nflo), chunk_size):
        chunk_end = min(chunk_start + chunk_size, len(nflo))
        chunk = nflo[chunk_start:chunk_end]

        print(f'Processing chunk: {chunk_start+1} to {chunk_end}')

        with Pool(processes=chunk_size) as pool:
            pool.map(process_file_2, chunk)

        del chunk_end, chunk
        gc.collect()

# pictures
if 1 == 0:
    chunk_size = 20

    print('Generating Pictures... Using chunk size:', chunk_size)
    print('---------------------------------------')

    for chunk_start in range(0, len(nflo), chunk_size):
        chunk_end = min(chunk_start + chunk_size, len(nflo))
        chunk = nflo[chunk_start:chunk_end]

        print(f'Processing chunk: {chunk_start+1} to {chunk_end}')

        # Using Pool for parallel processing
        with Pool(processes=chunk_size) as pool:
            results = pool.map(process_file_30, chunk)

        del results, chunk_end, chunk
        gc.collect()





