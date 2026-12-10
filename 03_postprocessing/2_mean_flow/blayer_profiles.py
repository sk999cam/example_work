import numpy as np
from functions import *
import matplotlib.pyplot as plt
import pickle
from matplotlib.ticker import ScalarFormatter
from matplotlib.colors import LinearSegmentedColormap

# Suppress all warnings
import warnings
warnings.filterwarnings("ignore")

cm = set_mpl_params(0.5)

# Transparent → Green
cmap_wgr = LinearSegmentedColormap.from_list(
    'transparent_to_green',
    [(0, (0, 0, 0, 0)), (1, (0, 1, 0, 1))]  # RGBA: (R, G, B, Alpha)
)

# Transparent → Cyan
cmap_cyan = LinearSegmentedColormap.from_list(
    'transparent_to_cyan',
    [(0, (0, 0, 0, 0)), (1, (0, 1, 1, 1))]  # RGBA: (R, G, B, Alpha)
)

triptype_list = ['halftrip']
linestyles = {'notrip': ('-', None, None), 0.2: ('-', 'o', 150), 0.3: ('--', 's', 150), 0.45: ('-.', 'x', 150)}

# Define a mapping for xtrip values to cases
xtrip_mapping = {
    0.2: 'blade_test_param_study/type2_sweep/blade_xtrip02_Mpeak05_xpeak06_ReL278_Mte040_',
    0.3: 'blade_test_param_study/type2_sweep/blade_xtrip03_Mpeak05_xpeak06_ReL278_Mte040_',
    0.45: 'blade_test_param_study/type2_sweep/blade_xtrip045_Mpeak05_xpeak06_ReL278_Mte040_'
}

#read notrip case
notrip_case = 'blade_test_param_study/blade_xtripnone_Mpeak05_xpeak06_ReL278_Mte040'
with open(f"/mnt/Tank/blade_test_param_study/case_mean_data/{notrip_case.rsplit('/', 1)[-1]}_case_mean_data.pkl", "rb") as f:
    notrip_mean_data = pickle.load(f)

notrip_prop = notrip_mean_data['prop']
notrip_geom = notrip_mean_data['geom']
notrip_bcs = notrip_mean_data['bcs']
notrip_trip = notrip_mean_data['trip']

nu_inlet_notrip = notrip_bcs['nu_inlet']
mu_inlet_notrip = notrip_bcs['mu_inlet']
ro_inlet_notrip = notrip_bcs['ro_inlet']

#99 boundary layer thickness for notrip case
yd_fs_notrip = 0.02
u_fs_notrip = []
ro_fs_notrip = []
for i, x in enumerate(notrip_geom[0]['x'][:, 0]):
    idx_closest = np.argmin(np.abs(notrip_geom[0]['y'][i, :] - yd_fs_notrip))

    if notrip_geom[0]['y'][i, idx_closest] > yd_fs_notrip and idx_closest > 0:
        y1, y2 = notrip_geom[0]['y'][i, idx_closest - 1], notrip_geom[0]['y'][i, idx_closest]
        u1, u2 = notrip_prop[0]['u'][i, idx_closest - 1], notrip_prop[0]['u'][i, idx_closest]
        ro1, ro2 = notrip_prop[0]['ro'][i, idx_closest - 1], notrip_prop[0]['ro'][i, idx_closest]
    else:
        y1, y2 = notrip_geom[0]['y'][i, idx_closest], notrip_geom[0]['y'][i, idx_closest + 1]
        u1, u2 = notrip_prop[0]['u'][i, idx_closest], notrip_prop[0]['u'][i, idx_closest + 1]
        ro1, ro2 = notrip_prop[0]['ro'][i, idx_closest], notrip_prop[0]['ro'][i, idx_closest + 1]

    u_fs_notrip.append(u1 + (yd_fs_notrip - y1) * (u2 - u1) / (y2 - y1))
    ro_fs_notrip.append(ro1 + (yd_fs_notrip - y1) * (ro2 - ro1) / (y2 - y1))

ro_fs_notrip = np.array(ro_fs_notrip)
u_fs_notrip = np.array(u_fs_notrip)

# Calculate d99 for the no trip case
u_ufree_notrip = notrip_prop[0]['u'] / u_fs_notrip[:, None]
y_notrip = notrip_geom[0]['y']

# Find first index where u >= 0.99 along each i
d99_indices_notrip = np.array([np.argmax(row >= 0.99) if np.any(row >= 0.99) else len(row) - 1 for row in u_ufree_notrip])

# Clip indices to avoid using the first column (for interpolation)
d99_indices_clip_notrip = np.clip(d99_indices_notrip, 1, y_notrip.shape[1] - 1)



# Values for linear interpolation
y1_notrip = y_notrip[np.arange(y_notrip.shape[0]), d99_indices_clip_notrip - 1]
y2_notrip = y_notrip[np.arange(y_notrip.shape[0]), d99_indices_clip_notrip]
u1_notrip = u_ufree_notrip[np.arange(y_notrip.shape[0]), d99_indices_clip_notrip - 1]
u2_notrip = u_ufree_notrip[np.arange(y_notrip.shape[0]), d99_indices_clip_notrip]

# Linear interpolation to get more precise delta_99
d99_notrip = y1_notrip + (0.99 - u1_notrip) * (y2_notrip - y1_notrip) / (u2_notrip - u1_notrip)

normalized_y_notrip = y_notrip / d99_notrip[:, np.newaxis]

# Calculate U+ and y+ for notrip case
tau_wall_notrip = (notrip_prop[0]['u'][:, 1] / notrip_geom[0]['y'][:, 1]) * mu_inlet_notrip
u_tau_notrip = np.sqrt(tau_wall_notrip / ro_inlet_notrip)
u_tau_notrip_2d = u_tau_notrip[:, None]  # shape (ni, 1)
u_tau_notrip_2d = np.tile(u_tau_notrip_2d, (1, np.shape(notrip_geom[0]['x'])[1]))  # shape (ni, nj)
y_plus_notrip = (notrip_geom[0]['y'] * u_tau_notrip_2d) / nu_inlet_notrip
u_plus_notrip = notrip_prop[0]['u'] / u_tau_notrip_2d

# Set the desired xtrip value
xtrip = 0.2  # Change this value to select a different case

if xtrip not in xtrip_mapping:
    raise ValueError(f"xtrip value {xtrip} is not valid. Choose from {list(xtrip_mapping.keys())}.")

for xtrip_idx, xtrip in enumerate(xtrip_mapping.keys()):
    for triptype in triptype_list:
        case = f"{xtrip_mapping[xtrip]}{triptype}"

        color = {'0.2': 'blue', '0.3': 'red', '0.45': 'green'}[str(xtrip)]
        linestyle = linestyles[xtrip][0]
        mrk = linestyles[xtrip][1]
        mevery = linestyles[xtrip][2]

        casename = f'/mnt/Tank/{case}'
        name = case.rsplit('/', 1)[-1]
        print(f"Processing case: {name}")
        # Define the input file path
        input_file = f"/mnt/Tank/blade_test_param_study/case_mean_data/{name}_case_mean_data.pkl"

        with open(input_file, "rb") as f:
            case_mean_data = pickle.load(f)

        prop = case_mean_data['prop']
        geom = case_mean_data['geom']
        bcs = case_mean_data['bcs']
        trip = case_mean_data['trip']

        nu_inlet = bcs['nu_inlet']
        mu_inlet = bcs['mu_inlet']
        ro_inlet = bcs['ro_inlet']

        ifLEtrip = int(trip[0][0])
        if ifLEtrip == 1:
            xtrip = trip[0][2]
            dtrip = trip[0][3]
        else:
            xtrip = 'none'
            dtrip = 1

        gamma = 1.4
        gm1 = gamma - 1
        p0 = 80000

        # Get isentropic Mach Number
        Mis = np.sqrt(((prop[0]['p'][:, 0] / p0) ** (-gm1 / gamma) - 1) * 2 / gm1)

        # Define freestream velocity
        yd_fs = 0.02
        u_fs = []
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

        ro_fs = np.array(ro_fs)
        u_fs = np.array(u_fs)

        ufs_2d = u_fs[:, None]  # shape (ni, 1)
        ufs_2d = np.tile(ufs_2d, (1, np.shape(geom[0]['x'])[1]))  # shape (ni, nj)

        u_ufree = prop[0]['u'] / ufs_2d
        y = geom[0]['y']

        # Find first index where u >= 0.99 along each i
        d99_indices = np.array([np.argmax(row >= 0.99) if np.any(row >= 0.99) else len(row) - 1 for row in u_ufree])

        # Clip indices to avoid using the first column (for interpolation)
        d99_indices_clip = np.clip(d99_indices, 1, y.shape[1] - 1)

        # Values for linear interpolation
        y1 = y[np.arange(y.shape[0]), d99_indices_clip - 1]
        y2 = y[np.arange(y.shape[0]), d99_indices_clip]
        u1 = u_ufree[np.arange(y.shape[0]), d99_indices_clip - 1]
        u2 = u_ufree[np.arange(y.shape[0]), d99_indices_clip]

        # Linear interpolation to get more precise delta_99
        d99 = y1 + (0.99 - u1) * (y2 - y1) / (u2 - u1)

        # Calculate U+ and y+
        tau_wall = (prop[0]['u'][:, 1] / geom[0]['y'][:, 1]) * mu_inlet
        u_tau = np.sqrt(tau_wall / ro_inlet)

        u_tau_2d = u_tau[:, None]  # shape (ni, 1)
        u_tau_2d = np.tile(u_tau_2d, (1, np.shape(geom[0]['x'])[1]))  # shape (ni, nj)

        y_plus = (geom[0]['y'] * u_tau_2d) / nu_inlet
        u_plus = prop[0]['u'] / u_tau_2d
        normalized_y = geom[0]['y'] / d99[:, np.newaxis]

        # Plotting
        xloc_list = np.linspace(0.2, 0.7, 6)  # 6 locations between 0.1 and 0.9
        xloc_color = ['magenta', 'cyan', 'orange', 'purple', 'brown', 'pink']

        if 'fig' not in locals():
            fig, axes = plt.subplots(1, len(xloc_list), figsize=(2*20*cm, 2*5*cm), sharey=True)
        if 'fig_flo' not in locals():    
            fig_flo, axes1 = plt.subplots(3, 1, figsize=(15*cm, 5*cm))
        if 'fig_ynorm' not in locals():    
            fig_ynorm, axes2 = plt.subplots(1, len(xloc_list), figsize=(2*20*cm, 2*5*cm), sharey=True)
        if 'fig_tnorm_Lt' not in locals():    
            fig_tnorm_Lt, axes3 = plt.subplots(1, len(xloc_list), figsize=(2*20*cm, 2*5*cm), sharey=True)

        mesh1 = axes1[xtrip_idx].pcolormesh(geom[0]['x'], normalized_y, prop[0]['tke']/ufs_2d**2, cmap='inferno')
        mesh1.set_clim(vmin=0, vmax=0.015)
        for xloc_idx, xloc in enumerate(xloc_list):
            color = xloc_color[xloc_idx]
            y_plus_line = np.linspace(0.1, 100, 100)
            u_plus_line = y_plus_line

            arg_x = np.argmin(np.abs(geom[0]['x'][:, 0] - (xloc)))

            axes[xloc_idx].semilogx(y_plus_line, u_plus_line, color='gray', linestyle='--', label='$y^+ = u^+$')
            axes[xloc_idx].semilogx(y_plus_notrip[arg_x, :], u_plus_notrip[arg_x, :], color='black', linestyle='-', label='notrip')
            axes[xloc_idx].semilogx(y_plus[arg_x, :], u_plus[arg_x, :], color=color, linestyle=linestyle)
            axes[xloc_idx].set_xlim(0.1, 1000)
            axes[xloc_idx].set_ylim(0, 40)
            axes[xloc_idx].set_title(f"xloc = {xloc:.3f}")

            axes2[xloc_idx].plot(notrip_prop[0]['tke'][arg_x, :]/ufs_2d[arg_x,:]**2, normalized_y_notrip[arg_x, :], color='black', linestyle='-')
            axes2[xloc_idx].plot(prop[0]['tke'][arg_x, :]/ufs_2d[arg_x,:]**2, normalized_y[arg_x, :], color=color, linestyle=linestyle)
            axes2[xloc_idx].set_ylim(0, 1.1)
            axes2[xloc_idx].set_title(f"xloc = {xloc:.3f}")
            #axes2[xloc_idx].set_xlim(0, 1.1)

            axes3[xloc_idx].plot(notrip_prop[0]['Lt_keps'][arg_x, :], normalized_y_notrip[arg_x, :], color='black', linestyle='-')
            axes3[xloc_idx].plot(prop[0]['Lt_keps'][arg_x, :], normalized_y[arg_x, :], color=color, linestyle=linestyle)
            axes3[xloc_idx].set_ylim(0, 1.1)
            axes3[xloc_idx].set_title(f"xloc = {xloc:.3f}")
            axes3[xloc_idx].set_xlim(0, 0.025)

        
        
            #on axes 1 plot a dashed vertical line at x = xtrip with color 'cyan' and label '$x_{trip}$ =' +f' {xtrip}'
            axes1[xtrip_idx].axvline(x=xloc, color=color, linestyle=linestyle)

            axes[xloc_idx].set_xlabel('$y^+$')
            axes2[xloc_idx].set_xlabel('$tke/U_{\\infty}^2$')
            axes3[xloc_idx].set_xlabel('$L_t$')

        axes1[xtrip_idx].set_ylim(0, 1.1)
        axes[0].set_ylabel('$U^+$')
        axes2[0].set_ylabel('$\\hat{y}/\\delta_{99}$')
        axes3[0].set_ylabel('$\\hat{y}/\\delta_{99}$')


plt.show()
