import numpy as np
from functions import *
import matplotlib.pyplot as plt
import os
import fnmatch
from scipy.interpolate import interp1d
from matplotlib.ticker import ScalarFormatter
from tqdm import tqdm  # Import tqdm for progress bar
from scipy.interpolate import griddata
from matplotlib.colors import LinearSegmentedColormap
from scipy.interpolate import UnivariateSpline
from scipy.interpolate import make_interp_spline
import gc

#supress all warnings
import warnings
import pickle
warnings.filterwarnings("ignore")

cm = set_mpl_params(0.5)
xtrip_list = ['02', '03', '045']
color_dict = {'02': 'blue', '03': 'red', '045': 'green', 'none': 'black'}
xtrip_dict = {'02': 0.2, '03': 0.3, '045': 0.45, 'none': 'none'}

for ixpos, xtrippos in enumerate(xtrip_list):
    if xtrippos == 'none':
        case = f'blade_test_param_study/blade_xtripnone_Mpeak05_xpeak06_ReL278_Mte040'
    else:
        case = f'blade_test_param_study/type2_sweep/blade_xtrip{xtrippos}_Mpeak05_xpeak06_ReL278_Mte040_halftrip'

    casename = f'/mnt/Tank/{case}'

    name = case.rsplit('/', 1)[-1]

    # Define the input file path
    input_file = f"/mnt/Tank/blade_test_param_study/case_mean_data/{name}_case_mean_data.pkl"
    #print(f"Loading data from: {input_file}")

    with open(input_file, "rb") as f:
        case_mean_data = pickle.load(f)

    prop = case_mean_data['prop']
    geom = case_mean_data['geom']
    bcs = case_mean_data['bcs']
    trip = case_mean_data['trip']
    total_time = case_mean_data['total_time']

    #print(prop[0].keys())

    #deal with bcs
    nu_inlet = bcs['nu_inlet']
    mu_inlet = bcs['mu_inlet']
    ro_inlet = bcs['ro_inlet']

    #deal with trip
    ifLEtrip = int(trip[0][0])
    if ifLEtrip == 1:
        xtrip = trip[0][2]
        dtrip = trip[0][3]
        arg_trip = np.argmin(np.abs(geom[0]['x'][:, 0] - (float(xtrip)+4*float(dtrip))))
    else:
        xtrip = 0#'none'
        dtrip = 1
        arg_trip = 0

    # define freestream velocity
    yd_fs = 0.02
    u_fs = []
    y_fs = []
    ro_fs = []


    for i, x in enumerate(geom[0]['x'][:, 0]):
        idx_closest = np.argmin(np.abs(geom[0]['y'][i, :] - yd_fs))

        if geom[0]['y'][i, idx_closest] > yd_fs and idx_closest > 0:
            y1, y2 = geom[0]['y'][i, idx_closest - 1], geom[0]['y'][i, idx_closest]
            u1, u2 = prop[0]['u'][i, idx_closest - 1], prop[0]['u'][i, idx_closest]
            ro1, ro2 = prop[0]['ro'][i, idx_closest - 1], prop[0]['ro'][i, idx_closest]
        else:
            y1, y2 = geom[0]['y'][i, idx_closest], geom[0]['y'][i, idx_closest + 1]
            u1, u2 = prop[0]['u'][i, idx_closest], prop[0]['u'][i, idx_closest + 1]
            ro1, ro2 = prop[0]['ro'][i, idx_closest], prop[0]['ro'][i, idx_closest + 1]

        u_fs.append(u1 + (yd_fs - y1) * (u2 - u1) / (y2 - y1))
        ro_fs.append(ro1 + (yd_fs - y1) * (ro2 - ro1) / (y2 - y1))
        y_fs.append(yd_fs)

    ro_fs = np.array(ro_fs)
    u_fs = np.array(u_fs)
    y_fs = np.array(y_fs)

    u_ufree = prop[0]['u'] / u_fs.reshape(-1, 1)
    y = geom[0]['y']

    # Find first index where u >= 0.99 along each i
    d99_indices = np.argmax(u_ufree >= 0.99, axis=1)

    # Clip indices to avoid using the first column (for interpolation)
    d99_indices_clip = np.clip(d99_indices, 1, y.shape[1]-1)

    # Values for linear interpolation
    y1 = y[np.arange(y.shape[0]), d99_indices_clip - 1]
    y2 = y[np.arange(y.shape[0]), d99_indices_clip]
    u1 = u_ufree[np.arange(y.shape[0]), d99_indices_clip - 1]
    u2 = u_ufree[np.arange(y.shape[0]), d99_indices_clip]

    # Linear interpolation to get more precise delta_99
    d99 = y1 + (0.99 - u1)*(y2 - y1)/(u2 - u1)


    #read 3d flowfile, get subdomain and save as pkl


    iarg_sucpeak = np.argmin(np.abs(geom[0]['x'][:, 0] - 0.6))
    iarg_start = np.argmin(np.abs(geom[0]['x'][:, 0] - 0.575))
    iarg1 = np.argmin(np.abs(geom[0]['x'][:, 0] - (xtrip+0.05)))
    iarg2 = np.argmin(np.abs(geom[0]['x'][:, 0] - (xtrip+0.075)))
    iarg3 = np.argmin(np.abs(geom[0]['x'][:, 0] - (xtrip+0.1)))
    iarg4 = np.argmin(np.abs(geom[0]['x'][:, 0] - (xtrip+0.125)))
    print(iarg_sucpeak, iarg_start, iarg1, iarg2, iarg3, iarg4)


    #check if subvolume pkl already exists
    output_file = f"/mnt/Tank/blade_test_param_study/subvol/{name}_flo_sub.pkl"
    if os.path.exists(output_file):
        print(f"Subvolume pkl already exists: {output_file}")
        with open(output_file, "rb") as f:
            subvol_data = pickle.load(f)
            flo_sub = subvol_data['flo_sub']
            geom_sub = subvol_data['geom_sub']
            flo_sub1 = subvol_data['flo_sub1']
            geom_sub1 = subvol_data['geom_sub1']
            flo_sub2 = subvol_data['flo_sub2']
            geom_sub2 = subvol_data['geom_sub2']
            flo_sub3 = subvol_data['flo_sub3']
            geom_sub3 = subvol_data['geom_sub3']
    else:
        print(f"Reading 3D flowfile and extracting subvolume for case: {name}")
        flo_sub, geom_sub = read_flo_subvolume(casename, (iarg_start, iarg_sucpeak), (5,80), (0,287))
        flo_sub1, geom_sub1 = read_flo_subvolume(casename, (iarg1, iarg2), (5,80), (0,287))
        flo_sub2, geom_sub2 = read_flo_subvolume(casename, (iarg2, iarg3), (5,80), (0,287))
        flo_sub3, geom_sub3 = read_flo_subvolume(casename, (iarg3, iarg4), (5,80), (0,287))

        #save subdomain as pkl
        output_file = f"/mnt/Tank/blade_test_param_study/subvol/{name}_flo_sub.pkl"
        with open(output_file, "wb") as f:
            pickle.dump({'flo_sub': flo_sub, 'flo_sub1': flo_sub1, 'flo_sub2': flo_sub2, 'flo_sub3': flo_sub3,
                 'geom_sub': geom_sub, 'geom_sub1': geom_sub1, 'geom_sub2': geom_sub2, 'geom_sub3': geom_sub3}, f)


    #make 3d geometry
    #import span properties
    span = pd.read_csv('/mnt/Tank/blade_test_param_study/subvol/span_1.txt', header=None, delim_whitespace=True)
    span = np.array(span.iloc[:,0])
    nk = len(span)

    print('making 3D geometry')
    #make 3d geometry
    geom3d = {0: {'x': np.repeat(geom_sub[0]['x'][:, :, np.newaxis], nk, axis=2),
                    'y': np.repeat(geom_sub[0]['y'][:, :, np.newaxis], nk, axis=2),
                    'z': np.tile(span[np.newaxis, np.newaxis, :], (len(geom_sub[0]['x'][:,0]), len(geom_sub[0]['x'][0,:]), 1))}}

    d99subvol = d99[iarg_start:iarg_sucpeak+1]


    u_dash = flo_sub[0]['u'] - prop[0]['u'][iarg_start:iarg_sucpeak+1, 5:81, np.newaxis]
    v_dash = flo_sub[0]['v'] - prop[0]['v'][iarg_start:iarg_sucpeak+1, 5:81, np.newaxis]

    uv_dash = (u_dash*v_dash)/(u_fs[iarg_start:iarg_sucpeak+1, np.newaxis, np.newaxis])**2

    #using u_ufree as a msk to only consider points within the boundary layer
    mask = u_ufree[iarg_start:iarg_sucpeak+1, 5:81] < 0.99
    uv_dash_masked = np.where(mask[:, :, np.newaxis], v_dash, 0)

    # take an FFT along the span at each (x,y) location to get the dominant spanwise wavelength and its amplitude
    print('taking FFT along span')
    w_fft = np.fft.fft(uv_dash_masked, axis=2)
    w_fft_amp = np.abs(w_fft)
    w_fft_phase = np.angle(w_fft)

    # Average FFT amplitude across all (x,y) locations
    w_fft_amp_avg = np.mean(w_fft_amp, axis=(0, 1))

    spanwise_wavenumbers = np.fft.fftfreq(nk, d=(span[1]-span[0]))

    if 'fig_spectrum' not in locals():
        fig_spectrum, ax_spectrum = plt.subplots(figsize=(9*cm, 8*cm))

    print(geom[0]['x'][iarg_start,0], geom[0]['x'][iarg_sucpeak+1,0])
    ax_spectrum.plot(spanwise_wavenumbers, w_fft_amp_avg, color=color_dict[xtrippos], label='$\\hat{x}_{trip}$='+f"{xtrip_dict[xtrippos]}")

    ax_spectrum.set_xlabel('Spanwise Wavenumber')
    ax_spectrum.set_ylabel('FFT Amplitude (averaged)')

    ax_spectrum.set_xlim(0, 1000)

    subvol_lis = [flo_sub1, flo_sub2, flo_sub3]
    geom_lis = [geom_sub1, geom_sub2, geom_sub3]
    subvol_ranges = [(iarg1, iarg2), (iarg2, iarg3), (iarg3, iarg4)]
    subvol_linestyles = ['-', '--', ':']



    
    fig_spectrum_xpos, ax_spectrum_xpos = plt.subplots(figsize=(6*cm, 6*cm))

    for isub, subvol in enumerate(subvol_lis):
        subgeom = geom_lis[isub]
        # Extract indices from geometry by comparing 3D subgeom x values to 2D geom x values
        # Get x indices directly from the subvolume extraction ranges
        
        x_indices = np.arange(subvol_ranges[isub][0], subvol_ranges[isub][1] + 1)
        
        # Calculate velocity deviations
        u_dash = subvol[0]['u'] - prop[0]['u'][x_indices, 5:81, np.newaxis]
        v_dash = subvol[0]['v'] - prop[0]['v'][x_indices, 5:81, np.newaxis]
        
        # Calculate normalized Reynolds stress
        uv_dash = (u_dash * v_dash) / (u_fs[x_indices, np.newaxis, np.newaxis])**2

        #using u_ufree as a msk to only consider points within the boundary layer
        mask = u_ufree[x_indices, 5:81] < 0.99
        uv_dash_masked = np.where(mask[:, :, np.newaxis], v_dash, 0)

        # take an FFT along the span at each (x,y) location to get the dominant spanwise wavelength and its amplitude
        w_fft = np.fft.fft(uv_dash_masked, axis=2)
        w_fft_amp = np.abs(w_fft)

        # Average FFT amplitude across all (x,y) locations
        w_fft_amp_avg = np.mean(w_fft_amp, axis=(0, 1))

        print(geom[0]['x'][x_indices[0],0], geom[0]['x'][x_indices[-1],0])
        ax_spectrum_xpos.plot(spanwise_wavenumbers, w_fft_amp_avg, linestyle=subvol_linestyles[isub], color=color_dict[xtrippos], label='$\\hat{x}$='+f"{np.mean(geom[0]['x'][x_indices,0]):.3f}")

    ax_spectrum_xpos.set_xlim(0, 1500)
    ax_spectrum_xpos.set_xlabel('Spanwise Wavenumber')
    ax_spectrum_xpos.set_ylabel('FFT Amplitude (averaged)')
    ax_spectrum_xpos.set_ylim(0,8.5e1)
    ax_spectrum_xpos.legend(loc='best', fontsize=10)
    ax_spectrum_xpos.ticklabel_format(axis='y', style='sci', scilimits=(0,0)) 
    fig_spectrum_xpos.tight_layout(pad=0.5)

    fig_spectrum_xpos.savefig(f'figures/fig_spectrum_{xtrippos}.svg', format="svg", bbox_inches='tight')

    del fig_spectrum_xpos, ax_spectrum_xpos
    gc.collect()


ax_spectrum.legend(loc='best', fontsize=10)
ax_spectrum.ticklabel_format(axis='y', style='sci', scilimits=(0,0)) 
fig_spectrum.tight_layout(pad=0.5)

fig_spectrum.savefig(f'figures/fig_spectrum.svg', format="svg", bbox_inches='tight')


plt.show()