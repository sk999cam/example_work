import numpy as np
from functions import *
import matplotlib.pyplot as plt
import os
import fnmatch
from scipy.interpolate import interp1d
from matplotlib.ticker import ScalarFormatter
from multiprocessing import Pool
import multiprocessing as mp
from tqdm import tqdm
import gc
import sys
from scipy.sparse import csr_matrix
import sparse
from sparse import COO
from matplotlib.colors import LinearSegmentedColormap
import pickle
from scipy.ndimage import uniform_filter1d
from scipy.stats import skew
from scipy.signal import find_peaks, peak_prominences, peak_widths
from scipy.signal import savgol_filter
from statsmodels.nonparametric.smoothers_lowess import lowess
from scipy.interpolate import UnivariateSpline

cmap_w = LinearSegmentedColormap.from_list(
    'white_to_white',
    ['#ffffff', '#ffffff']
)

import warnings
import json
warnings.filterwarnings("ignore")

def otsu_threshold_continuous(signal):
    sig = signal[~np.isnan(signal)]
    if len(sig) == 0:
        return 0.0
    
    sorted_sig = np.sort(sig)
    n = len(sorted_sig)
    
    cumsum = np.cumsum(sorted_sig)
    total_sum = cumsum[-1]
    
    indices = np.arange(1, n, dtype=np.float64)
    
    w0 = indices / n
    w1 = 1.0 - w0
    mu0 = cumsum[:-1] / indices
    mu1 = (total_sum - cumsum[:-1]) / (n - indices)
    
    between_var = w0 * w1 * (mu0 - mu1) ** 2
    
    best_idx = np.argmax(between_var)
    return sorted_sig[best_idx]

def otsu_threshold_continuous_log(signal):
    sig = signal[~np.isnan(signal)]
    sig = sig[sig > 0]  # log needs positive values
    if len(sig) == 0:
        return 0.0
    
    log_sig = np.log(sig)
    
    sorted_sig = np.sort(log_sig)
    n = len(sorted_sig)
    
    cumsum = np.cumsum(sorted_sig)
    total_sum = cumsum[-1]
    
    indices = np.arange(1, n, dtype=np.float64)
    
    w0 = indices / n
    w1 = 1.0 - w0
    mu0 = cumsum[:-1] / indices
    mu1 = (total_sum - cumsum[:-1]) / (n - indices)
    
    between_var = w0 * w1 * (mu0 - mu1) ** 2
    
    best_idx = np.argmax(between_var)
    return np.exp(sorted_sig[best_idx])  # convert back from log space

cm = set_mpl_params(0.5, grid_on=False)

triptype_list = ['quattrip', 'tentrips', 'thirdtrip', 'halftrip']
trip_size_list = [0.25, 0.29, 0.33, 0.5]
streak_method = 'time_fraction'  # 'time_fraction' or 'area_ratio'
recalculate_threshold = False  # True to recalculate, False to load saved

threshold_file = '/mnt/Tank/blade_test_param_study/st_data/global_otsu_threshold.pkl'

# Helper to build case list and style dicts for a given triptype
def get_cases_and_styles(triptype):
    casese = [
        f'blade_test_param_study/type2_sweep/blade_xtrip02_Mpeak05_xpeak06_ReL278_Mte040_{triptype}',
        f'blade_test_param_study/type2_sweep/blade_xtrip03_Mpeak05_xpeak06_ReL278_Mte040_{triptype}',
        f'blade_test_param_study/type2_sweep/blade_xtrip045_Mpeak05_xpeak06_ReL278_Mte040_{triptype}',
    ]
    colors = {
        casese[0]: 'blue',
        casese[1]: 'red',
        casese[2]: 'green',
    }
    linestyles = {
        casese[0]: '-',
        casese[1]: '-',
        casese[2]: '-',
    }
    return casese, colors, linestyles

notrip_case = 'blade_test_param_study/blade_xtripnone_Mpeak05_xpeak06_ReL278_Mte040'

# ==================== PASS 1: Collect data for global Otsu threshold ====================
if recalculate_threshold:
    print('='*60)
    print('PASS 1: Collecting data for global Otsu threshold')
    print('='*60)

    all_plotmatrix_for_otsu = []

    for trip_inx, triptype in enumerate(triptype_list):
        casese, colors, linestyles = get_cases_and_styles(triptype)

        for case_idx, case in enumerate(casese):
            # Load st_data
            input_file = f"/mnt/Tank/blade_test_param_study/st_data/{case.split('/')[-1]}_st_data.pkl"
            if not os.path.exists(input_file):
                print(f'  WARNING: {input_file} not found, skipping')
                continue
            with open(input_file, 'rb') as pkl_file:
                st_data = pickle.load(pkl_file)
                xpos = st_data["xpos"]
                tke_all = st_data["tke_all"]
                time_hist = np.array(st_data["time_hist"])
            del st_data
            gc.collect()

            # Load case_mean_data
            input_file2 = f"/mnt/Tank/blade_test_param_study/case_mean_data/{case.split('/')[-1]}_case_mean_data.pkl"
            if not os.path.exists(input_file2):
                print(f'  WARNING: {input_file2} not found, skipping')
                del tke_all
                gc.collect()
                continue
            with open(input_file2, 'rb') as pkl_file2:
                case_mean_data = pickle.load(pkl_file2)
                prop = case_mean_data['prop']
                geom = case_mean_data['geom']
                trip = case_mean_data['trip']
            del case_mean_data
            gc.collect()

            # Get trip info
            ifLEtrip = int(trip[0][0])
            if ifLEtrip == 1:
                xtrip = trip[0][2]
                dtrip = trip[0][3]
            else:
                xtrip = 'none'
                dtrip = 1

            # Compute u_fs
            yd_fs = 0.02
            u_fs = []
            for i, x in enumerate(geom[0]['x'][:, 0]):
                idx_closest = np.argmin(np.abs(geom[0]['y'][i, :] - yd_fs))
                if geom[0]['y'][i, idx_closest] > yd_fs and idx_closest > 0:
                    y1, y2 = geom[0]['y'][i, idx_closest - 1], geom[0]['y'][i, idx_closest]
                    u1, u2 = prop[0]['u'][i, idx_closest - 1], prop[0]['u'][i, idx_closest]
                else:
                    y1, y2 = geom[0]['y'][i, idx_closest], geom[0]['y'][i, idx_closest + 1]
                    u1, u2 = prop[0]['u'][i, idx_closest], prop[0]['u'][i, idx_closest + 1]
                u_fs.append(u1 + (yd_fs - y1) * (u2 - u1) / (y2 - y1))
            u_fs = np.array(u_fs)

            ufs_2d = np.tile(u_fs[:, None], (1, len(time_hist)))
            plotmatrix = np.mean(tke_all[:, :, :288], axis=2) / np.transpose(ufs_2d)**2

            x_mask = (xpos >= 0.1) & (xpos <= 0.6)
            plotmatrix_restricted = plotmatrix[:, x_mask]

            all_plotmatrix_for_otsu.append(plotmatrix_restricted.ravel())

            # Free heavy data
            del tke_all, prop, geom, trip, plotmatrix, plotmatrix_restricted, ufs_2d
            gc.collect()

            print(f'  Pass 1 done: {case}')

    # Also collect no-trip case for the pooled threshold
    print(f'  Collecting no-trip case for threshold...')
    input_file_nt1 = f"/mnt/Tank/blade_test_param_study/st_data/{notrip_case.split('/')[-1]}_st_data.pkl"
    if os.path.exists(input_file_nt1):
        with open(input_file_nt1, 'rb') as pkl_file:
            st_data = pickle.load(pkl_file)
            xpos_tmp = st_data["xpos"]
            tke_all_tmp = st_data["tke_all"]
            time_hist_tmp = np.array(st_data["time_hist"])
        del st_data
        gc.collect()

        input_file_nt2 = f"/mnt/Tank/blade_test_param_study/case_mean_data/{notrip_case.split('/')[-1]}_case_mean_data.pkl"
        with open(input_file_nt2, 'rb') as pkl_file2:
            case_mean_data = pickle.load(pkl_file2)
            prop_tmp = case_mean_data['prop']
            geom_tmp = case_mean_data['geom']
        del case_mean_data
        gc.collect()

        yd_fs = 0.02
        u_fs_tmp = []
        for i, x in enumerate(geom_tmp[0]['x'][:, 0]):
            idx_closest = np.argmin(np.abs(geom_tmp[0]['y'][i, :] - yd_fs))
            if geom_tmp[0]['y'][i, idx_closest] > yd_fs and idx_closest > 0:
                y1, y2 = geom_tmp[0]['y'][i, idx_closest - 1], geom_tmp[0]['y'][i, idx_closest]
                u1, u2 = prop_tmp[0]['u'][i, idx_closest - 1], prop_tmp[0]['u'][i, idx_closest]
            else:
                y1, y2 = geom_tmp[0]['y'][i, idx_closest], geom_tmp[0]['y'][i, idx_closest + 1]
                u1, u2 = prop_tmp[0]['u'][i, idx_closest], prop_tmp[0]['u'][i, idx_closest + 1]
            u_fs_tmp.append(u1 + (yd_fs - y1) * (u2 - u1) / (y2 - y1))
        u_fs_tmp = np.array(u_fs_tmp)

        ufs_2d_tmp = np.tile(u_fs_tmp[:, None], (1, len(time_hist_tmp)))
        plotmatrix_tmp = np.mean(tke_all_tmp[:, :, :288], axis=2) / np.transpose(ufs_2d_tmp)**2

        x_mask_tmp = (xpos_tmp >= 0.1) & (xpos_tmp <= 0.6)
        plotmatrix_restricted_tmp = plotmatrix_tmp[:, x_mask_tmp]

        all_plotmatrix_for_otsu.append(plotmatrix_restricted_tmp.ravel())

        del tke_all_tmp, prop_tmp, geom_tmp, plotmatrix_tmp, plotmatrix_restricted_tmp, ufs_2d_tmp
        gc.collect()
        print(f'  Pass 1 done: {notrip_case}')

    # ==================== GLOBAL OTSU THRESHOLD ====================
    combined = np.concatenate(all_plotmatrix_for_otsu)
    global_thresh = otsu_threshold_continuous_log(combined)
    print(f'\nGlobal Otsu threshold across all {len(all_plotmatrix_for_otsu)} cases: {global_thresh}\n')
    del combined, all_plotmatrix_for_otsu
    gc.collect()

    # Save threshold
    with open(threshold_file, 'wb') as f:
        pickle.dump(global_thresh, f)
    print(f'Threshold saved to {threshold_file}')
else:
    # Load saved threshold
    with open(threshold_file, 'rb') as f:
        global_thresh = pickle.load(f)
    print(f'Loaded saved Otsu threshold: {global_thresh}')

# ==================== COMPUTE NO-TRIP STREAK PROBABILITY & ST DIAGRAM ====================
print('Computing no-trip streak probability...')

input_file_nt = f"/mnt/Tank/blade_test_param_study/st_data/{notrip_case.split('/')[-1]}_st_data.pkl"
with open(input_file_nt, 'rb') as pkl_file:
    st_data = pickle.load(pkl_file)
    xpos_nt = st_data["xpos"]
    cf_all_nt = st_data["cf_all"]
    tke_all_nt = st_data["tke_all"]
    time_hist_nt = np.array(st_data["time_hist"])
del st_data
gc.collect()

input_file2_nt = f"/mnt/Tank/blade_test_param_study/case_mean_data/{notrip_case.split('/')[-1]}_case_mean_data.pkl"
with open(input_file2_nt, 'rb') as pkl_file2:
    case_mean_data = pickle.load(pkl_file2)
    prop_nt = case_mean_data['prop']
    geom_nt = case_mean_data['geom']
del case_mean_data
gc.collect()

yd_fs = 0.02
u_fs_nt = []
for i, x in enumerate(geom_nt[0]['x'][:, 0]):
    idx_closest = np.argmin(np.abs(geom_nt[0]['y'][i, :] - yd_fs))
    if geom_nt[0]['y'][i, idx_closest] > yd_fs and idx_closest > 0:
        y1, y2 = geom_nt[0]['y'][i, idx_closest - 1], geom_nt[0]['y'][i, idx_closest]
        u1, u2 = prop_nt[0]['u'][i, idx_closest - 1], prop_nt[0]['u'][i, idx_closest]
    else:
        y1, y2 = geom_nt[0]['y'][i, idx_closest], geom_nt[0]['y'][i, idx_closest + 1]
        u1, u2 = prop_nt[0]['u'][i, idx_closest], prop_nt[0]['u'][i, idx_closest + 1]
    u_fs_nt.append(u1 + (yd_fs - y1) * (u2 - u1) / (y2 - y1))
u_fs_nt = np.array(u_fs_nt)

ufs_2d_nt = np.tile(u_fs_nt[:, None], (1, len(time_hist_nt)))
T_throughflow_nt = np.trapz(1/u_fs_nt, geom_nt[0]['x'][:, 0])
time_hist_nt = (time_hist_nt - time_hist_nt[0]) / T_throughflow_nt

plotmatrix_nt = np.mean(tke_all_nt[:, :, :288], axis=2) / np.transpose(ufs_2d_nt)**2

# Streak probability
x_mask_nt = (xpos_nt >= 0.215) & (xpos_nt <= 0.6)
notrip_x = xpos_nt[x_mask_nt]
plotmatrix_restricted_nt = plotmatrix_nt[:, x_mask_nt]

ntime_nt, nx_nt = plotmatrix_restricted_nt.shape
notrip_prob_raw = np.zeros(nx_nt)

if streak_method == 'time_fraction':
    for ix in range(nx_nt):
        sig = plotmatrix_restricted_nt[:, ix]
        notrip_prob_raw[ix] = np.nanmean(sig > global_thresh)
elif streak_method == 'area_ratio':
    for ix in range(nx_nt):
        sig = plotmatrix_restricted_nt[:, ix]
        sig_peaks = np.where(sig > global_thresh, sig, 0.0)
        total_area = np.trapz(np.nan_to_num(sig, nan=0.0), time_hist_nt)
        peak_area = np.trapz(sig_peaks, time_hist_nt)
        if total_area > 0:
            notrip_prob_raw[ix] = peak_area / total_area
        else:
            notrip_prob_raw[ix] = 0.0

# Smooth
window_length_nt = min(51, len(notrip_prob_raw) if len(notrip_prob_raw) % 2 == 1 else len(notrip_prob_raw) - 1)
notrip_prob = savgol_filter(notrip_prob_raw, window_length_nt, polyorder=3)
notrip_prob = np.maximum(notrip_prob, 0.0)
notrip_prob = lowess(notrip_prob, notrip_x, frac=0.15, it=3)[:, 1]
notrip_prob = np.clip(notrip_prob, 0, 1)

# No-trip ST diagram
Cf_masked_nt = np.ma.masked_where(np.mean(cf_all_nt[:, :, :288], axis=2) >= 1.2e-3, np.mean(cf_all_nt[:, :, :288], axis=2))

fig_notrip, ax_notrip = plt.subplots(1, 1, figsize=(6*cm, 21.6*cm))
pcm_nt = ax_notrip.pcolormesh(xpos_nt, time_hist_nt, plotmatrix_nt, cmap='jet', shading='auto')
ax_notrip.pcolormesh(xpos_nt, time_hist_nt, Cf_masked_nt, cmap=cmap_w, shading='nearest')
pcm_nt.set_clim(0, 0.00002)
ax_notrip.set_xlim(0.2, 0.9)
ax_notrip.set_xlabel('$\\hat{x}$')
ax_notrip.set_ylabel('$t/T_{throughflow}$')
fig_notrip.tight_layout()
fig_notrip.savefig('/mnt/Tank/blade_test_param_study/st_data/st_data_notrip.png', dpi=300)

# No-trip bubble probability (Cf <= 1.2e-3 in region 0.6 < x < 1.0)
cf_mean_nt = np.mean(cf_all_nt[:, :, :288], axis=2)  # shape (ntime, ni)
x_mask_bub_nt = (xpos_nt >= 0.6) & (xpos_nt <= 1.0)
notrip_x_bub = xpos_nt[x_mask_bub_nt]
cf_bub_nt = cf_mean_nt[:, x_mask_bub_nt]

ntime_bub_nt, nx_bub_nt = cf_bub_nt.shape
notrip_bub_raw = np.zeros(nx_bub_nt)
for ix in range(nx_bub_nt):
    notrip_bub_raw[ix] = np.nanmean(cf_bub_nt[:, ix] <= 1.2e-3)

# Smooth
wl_bub_nt = min(51, len(notrip_bub_raw) if len(notrip_bub_raw) % 2 == 1 else len(notrip_bub_raw) - 1)
notrip_bub = savgol_filter(notrip_bub_raw, wl_bub_nt, polyorder=3)
notrip_bub = np.maximum(notrip_bub, 0.0)
notrip_bub = lowess(notrip_bub, notrip_x_bub, frac=0.15, it=3)[:, 1]
notrip_bub = np.clip(notrip_bub, 0, 1)

del tke_all_nt, cf_all_nt, prop_nt, geom_nt, plotmatrix_nt, plotmatrix_restricted_nt, ufs_2d_nt, Cf_masked_nt, cf_mean_nt, cf_bub_nt
gc.collect()
print(f'No-trip streak probability and bubble probability computed. ST diagram saved.')

# ==================== PASS 2: Compute probability and plot ====================
print('='*60)
print('PASS 2: Computing streak probability and plotting')
print('='*60)

# ST diagrams: 3 columns (tripped cases only)
fig, axs = plt.subplots(len(triptype_list), 3, figsize=(18*cm, 21.6*cm), sharey=True, sharex=True, squeeze=False)
fig_comp_trippos, axs_comp_trippos = plt.subplots(1, 3, figsize=(18*cm, 6*cm), sharey=True, sharex=True, squeeze=False)
fig_comp_tripsize, axs_comp_tripsize = plt.subplots(1, 4, figsize=(18*cm, 6*cm), sharey=True, sharex=True, squeeze=False)
fig_bubble, axs_bubble = plt.subplots(1, 4, figsize=(18*cm, 6*cm), sharey=True, sharex=True, squeeze=False)

for trip_inx, triptype in enumerate(triptype_list):
    casese, colors, linestyles = get_cases_and_styles(triptype)

    for case_idx, case in enumerate(casese):
        casename = f'/mnt/Tank/{case}'
        color = colors[case]
        linestyle = linestyles[case]
        case_number = trip_inx * 3 + case_idx
        trip_size_d99 = trip_size_list[trip_inx]

        # Load st_data
        input_file = f"/mnt/Tank/blade_test_param_study/st_data/{case.split('/')[-1]}_st_data.pkl"
        if not os.path.exists(input_file):
            continue
        with open(input_file, 'rb') as pkl_file:
            st_data = pickle.load(pkl_file)
            xpos = st_data["xpos"]
            cf_all = st_data["cf_all"]
            tke_all = st_data["tke_all"]
            time_hist = np.array(st_data["time_hist"])
        del st_data
        gc.collect()

        # Load case_mean_data
        input_file2 = f"/mnt/Tank/blade_test_param_study/case_mean_data/{case.split('/')[-1]}_case_mean_data.pkl"
        if not os.path.exists(input_file2):
            del tke_all, cf_all
            gc.collect()
            continue
        with open(input_file2, 'rb') as pkl_file2:
            case_mean_data = pickle.load(pkl_file2)
            prop = case_mean_data['prop']
            geom = case_mean_data['geom']
            bcs = case_mean_data['bcs']
            trip = case_mean_data['trip']
            total_time = case_mean_data['total_time']
        del case_mean_data
        gc.collect()

        # Deal with trip
        ifLEtrip = int(trip[0][0])
        if ifLEtrip == 1:
            xtrip = trip[0][2]
            dtrip = trip[0][3]
            arg_trip = np.argmin(np.abs(geom[0]['x'][:, 0] - float(xtrip) + 2*float(dtrip)))
        else:
            xtrip = 'none'
            dtrip = 1
            arg_trip = 0

        # Import span properties
        span = pd.read_csv('/mnt/Tank/{}/span_1.txt'.format(case), header=None, delim_whitespace=True)
        span = np.array(span.iloc[:, 0])
        span_norm = span / dtrip

        # Define freestream velocity
        yd_fs = 0.02
        u_fs = []
        for i, x in enumerate(geom[0]['x'][:, 0]):
            idx_closest = np.argmin(np.abs(geom[0]['y'][i, :] - yd_fs))
            if geom[0]['y'][i, idx_closest] > yd_fs and idx_closest > 0:
                y1, y2 = geom[0]['y'][i, idx_closest - 1], geom[0]['y'][i, idx_closest]
                u1, u2 = prop[0]['u'][i, idx_closest - 1], prop[0]['u'][i, idx_closest]
            else:
                y1, y2 = geom[0]['y'][i, idx_closest], geom[0]['y'][i, idx_closest + 1]
                u1, u2 = prop[0]['u'][i, idx_closest], prop[0]['u'][i, idx_closest + 1]
            u_fs.append(u1 + (yd_fs - y1) * (u2 - u1) / (y2 - y1))
        u_fs = np.array(u_fs)

        ufs_2d = u_fs[:, None]
        ufs_2d = np.tile(ufs_2d, (1, len(time_hist)))

        # Throughflow period
        T_throughflow = np.trapz(1/u_fs, geom[0]['x'][:, 0])

        print(f'Case: {case}')
        print(f'Time offset: {time_hist[0]:.8f}s, Total time: {time_hist[-1]:.8f}s')
        print('')
        time_hist = (time_hist - time_hist[0]) / T_throughflow

        # Spanwise grouping
        kbehind_trips1 = np.where((span_norm >= 0) & (span_norm <= 1))[0]
        kbehind_trips2 = np.where((span_norm >= 3) & (span_norm <= 5))[0]
        kbehind_trips3 = np.where((span_norm >= 7) & (span_norm <= 9))[0]
        kbehind_trips4 = np.where((span_norm >= 11) & (span_norm <= 12))[0]
        kbehind_trips = np.concatenate((kbehind_trips1, kbehind_trips2, kbehind_trips3, kbehind_trips4), axis=0)
        kbehind_trips = kbehind_trips.tolist()
        kinbetween_trips = [i for i in range(len(span_norm[0:288])) if i not in kbehind_trips]

        plotmatrix = np.mean(tke_all[:, :, :288], axis=2) / np.transpose(ufs_2d)**2

        # Normalize plotmatrix
        pm_min = np.nanmin(plotmatrix)
        pm_max = np.nanmax(plotmatrix)
        den = pm_max - pm_min
        if den == 0 or np.isnan(den):
            plotmatrix_norm = plotmatrix - pm_min
        else:
            plotmatrix_norm = (plotmatrix - pm_min) / den

        # Cf mask
        Cf_masked = np.ma.masked_where(np.mean(cf_all[:, :, :288], axis=2) >= 1.2e-3, np.mean(cf_all[:, :, :288], axis=2))

        # ---- Streak probability using global threshold ----
        x_start = float(xtrip) + 0.015

        x_mask = (xpos >= x_start) & (xpos <= 0.6)
        x_restricted = xpos[x_mask]
        plotmatrix_restricted = plotmatrix[:, x_mask]

        ntime, nx = plotmatrix_restricted.shape
        prob_streak = np.zeros(nx)

        if streak_method == 'time_fraction':
            for ix in range(nx):
                sig = plotmatrix_restricted[:, ix]
                prob_streak[ix] = np.nanmean(sig > global_thresh)
        elif streak_method == 'area_ratio':
            for ix in range(nx):
                sig = plotmatrix_restricted[:, ix]
                sig_peaks = np.where(sig > global_thresh, sig, 0.0)

                total_area = np.trapz(np.nan_to_num(sig, nan=0.0), time_hist)
                peak_area = np.trapz(sig_peaks, time_hist)

                if total_area > 0:
                    prob_streak[ix] = peak_area / total_area
                else:
                    prob_streak[ix] = 0.0

        # Smooth with Savitzky-Golay filter
        window_length = min(51, len(prob_streak) if len(prob_streak) % 2 == 1 else len(prob_streak) - 1)
        prob_streak_smooth = savgol_filter(prob_streak, window_length, polyorder=3)
        prob_streak_smooth = np.maximum(prob_streak_smooth, 0.0)

        # Additional smoothing with LOWESS
        prob_streak_smooth = lowess(prob_streak_smooth, x_restricted, frac=0.15, it=3)[:, 1]
        prob_streak_smooth = np.clip(prob_streak_smooth, 0, 1)

        # ---- Bubble probability (Cf <= 1.2e-3) in 0.6 < x < 1.0 ----
        cf_mean = np.mean(cf_all[:, :, :288], axis=2)  # shape (ntime, ni)
        x_mask_bub = (xpos >= 0.6) & (xpos <= 1.0)
        x_bub = xpos[x_mask_bub]
        cf_bub = cf_mean[:, x_mask_bub]

        ntime_bub, nx_bub = cf_bub.shape
        prob_bubble_raw = np.zeros(nx_bub)
        for ix in range(nx_bub):
            prob_bubble_raw[ix] = np.nanmean(cf_bub[:, ix] <= 1.2e-3)

        # Smooth
        wl_bub = min(51, len(prob_bubble_raw) if len(prob_bubble_raw) % 2 == 1 else len(prob_bubble_raw) - 1)
        prob_bubble_smooth = savgol_filter(prob_bubble_raw, wl_bub, polyorder=3)
        prob_bubble_smooth = np.maximum(prob_bubble_smooth, 0.0)
        prob_bubble_smooth = lowess(prob_bubble_smooth, x_bub, frac=0.15, it=3)[:, 1]
        prob_bubble_smooth = np.clip(prob_bubble_smooth, 0, 1)

        # === PLOTTING ===

        # ST diagrams
        roman = to_roman(case_number + 1)

        culp1 = 'blade_test_param_study/type2_sweep/blade_xtrip02_Mpeak05_xpeak06_ReL278_Mte040_tentrips'
        culp2 = 'blade_test_param_study/type2_sweep/blade_xtrip045_Mpeak05_xpeak06_ReL278_Mte040_tentrips'

        ncase, ni, nk = tke_all.shape

        if case == culp1 or case == culp2:
            plotmatrix[0:80, 0:int(ni/2)] = np.nan
            axs[trip_inx, case_idx].text(0.3, 0.5, "No Data", fontsize=10, color='black', ha='center')

        pcm = axs[trip_inx, case_idx].pcolormesh(xpos, time_hist, plotmatrix, cmap='jet', shading='auto')
        axs[trip_inx, case_idx].pcolormesh(xpos, time_hist, Cf_masked, cmap=cmap_w, shading='nearest')
        pcm.set_clim(0, 0.00002)
        axs[trip_inx, case_idx].set_xlim(0.15, 0.95)
        axs[-1, case_idx].set_xlabel('$\\hat{x}$')
        axs[trip_inx, case_idx].text(0.21, 3.5, f"({roman})", fontsize=10, color='white')

        # Probability plots — by trip position (3 columns for 3 trip positions)
        axs_comp_trippos[0, case_idx].plot(x_restricted, prob_streak_smooth, label=f'{trip_size_d99}', color=color, linestyle=linestyle)
        axs_comp_trippos[0, case_idx].set_xlabel('$\\hat{x}$')

        # Probability plots — by trip size (4 columns for 4 trip sizes)
        axs_comp_tripsize[0, trip_inx].plot(x_restricted, prob_streak_smooth, label=case, color=color, linestyle=linestyle)
        axs_comp_tripsize[0, trip_inx].set_xlabel('$\\hat{x}$')
        axs_comp_tripsize[0, trip_inx].set_title('$r_{trip}/ \\delta_{99,in} = $' + f"{trip_size_d99}")

        # Bubble probability plots — by trip size (4 columns for 4 trip sizes)
        axs_bubble[0, trip_inx].plot(x_bub, prob_bubble_smooth, label=case, color=color, linestyle=linestyle)
        axs_bubble[0, trip_inx].set_xlabel('$\\hat{x}$')
        axs_bubble[0, trip_inx].set_title('$r_{trip}/ \\delta_{99,in} = $' + f"{trip_size_d99}")

        # Free heavy data before next case
        del tke_all, cf_all, prop, geom, bcs, trip, plotmatrix, plotmatrix_restricted, Cf_masked, ufs_2d, cf_mean, cf_bub
        gc.collect()

    axs[trip_inx, 0].set_ylabel('$t/T_{throughflow}$')

    # Plot no-trip case on this tripsize subplot (black solid line)
    axs_comp_tripsize[0, trip_inx].plot(notrip_x, notrip_prob, label='no trip', color='k', linestyle='-')

    # Plot no-trip bubble on this bubble subplot (black solid line)
    axs_bubble[0, trip_inx].plot(notrip_x_bub, notrip_bub, label='no trip', color='k', linestyle='-')

    # Plot no-trip case on each trippos subplot (black solid line)
    for col in range(3):
        axs_comp_trippos[0, col].plot(notrip_x, notrip_prob, label='no trip', color='k', linestyle='-')

axs_comp_tripsize[0, 0].set_ylabel('$\\gamma_{streak}$')
axs_comp_tripsize[0, 0].set_ylim(-0.005, 1.005)
axs_comp_tripsize[0, 0].set_xlim(0.2, 0.6)

axs_bubble[0, 0].set_ylabel('$\\gamma_{bubble}$')
axs_bubble[0, 0].set_ylim(-0.005, 1.005)
axs_bubble[0, 0].set_xlim(0.6, 1.0)

fig.tight_layout()
fig_comp_trippos.tight_layout()
fig_comp_tripsize.tight_layout()
fig_bubble.tight_layout()
fig.savefig('/mnt/Tank/blade_test_param_study/st_data/st_data.png', dpi=300)

fig_comp_trippos.savefig('/mnt/Tank/blade_test_param_study/st_data/st_prob_by_trip_position.svg', format='svg')
fig_comp_tripsize.savefig('/mnt/Tank/blade_test_param_study/st_data/st_prob_by_trip_size.svg', format='svg')
fig_bubble.savefig('/mnt/Tank/blade_test_param_study/st_data/bubble_prob_by_trip_size.svg', format='svg')

plt.show()