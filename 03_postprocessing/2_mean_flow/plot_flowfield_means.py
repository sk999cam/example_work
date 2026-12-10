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

#supress all warnings
import warnings
import pickle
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

comparing = 'trip_position'  # 'trip_position' or 'trip_size'

triptype_list = ['halftrip']#'quattrip', 'tentrips', 'thirdtrip', 'halftrip']
#triptype_list = ['quattrip', 'tentrips', 'thirdtrip', 'halftrip']
trip_size_list = [0.25]#, 0.29, 0.33, 0.5]

#triptype_list = ['halftrip']

cases_lis = []

for trip_inx, triptype in enumerate(triptype_list):

    linestyles = {'notrip': ('-', None, None), 'halftrip': ('-',  'o', 150), 'thirdtrip': ('--', 's', 150), 'tentrips': ('-.', 'x', 150), 'quattrip': (':',  'd', 150),}




    #triptype = 'quattrip'  # halftrip, thirdtype, tentrips, quattrip
    if comparing == 'trip_position':
        casese = ['blade_test_param_study/blade_xtripnone_Mpeak05_xpeak06_ReL278_Mte040', f'blade_test_param_study/type2_sweep/blade_xtrip02_Mpeak05_xpeak06_ReL278_Mte040_{triptype}', f'blade_test_param_study/type2_sweep/blade_xtrip03_Mpeak05_xpeak06_ReL278_Mte040_{triptype}', f'blade_test_param_study/type2_sweep/blade_xtrip045_Mpeak05_xpeak06_ReL278_Mte040_{triptype}']
    else:

        if triptype == 'notrip':
            casese = ['blade_test_param_study/blade_xtripnone_Mpeak05_xpeak06_ReL278_Mte040']
        else:
            casese = [f'blade_test_param_study/type2_sweep/blade_xtrip045_Mpeak05_xpeak06_ReL278_Mte040_{triptype}']
        
            trip_size_d99 = trip_size_list[trip_inx]
    colors = {'blade_test_param_study/blade_xtripnone_Mpeak05_xpeak06_ReL278_Mte040':'k', f'blade_test_param_study/type2_sweep/blade_xtrip02_Mpeak05_xpeak06_ReL278_Mte040_{triptype}':'blue', f'blade_test_param_study/type2_sweep/blade_xtrip03_Mpeak05_xpeak06_ReL278_Mte040_{triptype}':'red', f'blade_test_param_study/type2_sweep/blade_xtrip045_Mpeak05_xpeak06_ReL278_Mte040_{triptype}':'green'}


    for case_idx, case in enumerate(casese):
        casename = f'/mnt/Tank/{case}'
        color = colors[case]
        linestyle = linestyles[triptype][0]
        mrk = linestyles[triptype][1]
        mevery = linestyles[triptype][2]
        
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
            print(geom[0]['x'][arg_trip, 0], xtrip, dtrip)
        else:
            xtrip = 'none'
            dtrip = 1
            arg_trip = 0

        # make a 2d array of shape (ni,nj) where if the points fall within the trip region, the value is 1, otherwise 0
        if ifLEtrip == 1:
            x_diff = geom[0]['x'] - float(xtrip)
            y_diff = geom[0]['y']
            trip_region = ((x_diff**2 + y_diff**2) <= float(dtrip)**2).astype(int)
        else:
            trip_region = np.zeros_like(geom[0]['x'])


        

        gamma = 1.4
        gm1 = gamma - 1
        p0 = 80000

        #get isentropic Mach Number

        Mis = np.sqrt(((prop[0]['p'][:,0]/p0)**(-gm1/gamma) - 1)*2/gm1)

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

        dufs_dx = np.gradient(u_fs, geom[0]['x'][:, 0])
        t_accel = 1/dufs_dx

        ufs_2d = u_fs[:, None]     # shape (ni, 1)
        ufs_2d = np.tile(ufs_2d, (1, np.shape(geom[0]['x'])[1])) # shape (ni, nj)

        #Reynolds number at inlet and other scaling parameters
        Re = ro_fs[0]*u_fs[0] * 0.9 / mu_inlet
        Re_exit = ro_fs[-1] * u_fs[-1] * 0.9 / mu_inlet
        delta = Re**(-0.5)*0.9

        #thoughflow period
        T_throughflow = np.trapz(1/u_fs, geom[0]['x'][:, 0])
        num_throughflow = prop[0]['total_time']/T_throughflow

        u_fssq = u_fs**2

        tau_wall = (prop[0]['u'][:, 1] / geom[0]['y'][:, 1]) * mu_inlet
        Cf =  tau_wall/ (0.5 * ro_inlet * u_fs**2)

        tau_wall = np.maximum(tau_wall, 0)  # Ensure tau_wall is not less than 0
        u_star = np.sqrt(tau_wall / ro_inlet)

        dudx,dudy = grad(prop[0]['u'],geom[0]['x'],geom[0]['y'])
        dvdx,dvdy = grad(prop[0]['v'],geom[0]['x'],geom[0]['y'])
        dwdx,dwdy = grad(prop[0]['w'],geom[0]['x'],geom[0]['y'])

        tau_xy = mu_inlet * (dudy + dvdx)/ (0.5 * ro_inlet * ufs_2d**2)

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

        d99_2d = d99[:, None]     # shape (ni, 1)
        d99_2d = np.tile(d99_2d, (1, np.shape(geom[0]['x'])[1])) # shape (ni, nj)

        #normalize x and y axis
        normalized_y = geom[0]['y'] / d99[:, np.newaxis]
        y_plus = u_star[:, np.newaxis] * geom[0]['y'] * ro_inlet / mu_inlet
        u_plus = prop[0]['u'] / u_star[:, np.newaxis]

        #E_dist dirturbance energy
        E_dist = prop[0]['uu']/Re + prop[0]['vv'] + prop[0]['ww']

        # calculate other boundary alyer thickness parameters

        theta_lis = []
        delta_star_lis = []
        total_tke_lis = []
        mean_tke_lis = []
        total_Et_lis = []
        tkeavg_lt_lis = []
        tkeavg_prod_lis = []
        tkeavg_eps_lis = []
        tkeavg_vv_lis = []

        massflux_tke_lis = []
        total_s_lis = []
        massavg_s_lis = []
        massflux_s_lis = []

        for i in range(len(geom[0]['x'][:, 0])):

            inx = d99_indices[i]

            y = geom[0]['y'][i, :inx+1]/delta
            u = prop[0]['u'][i, :inx+1]
            ro = prop[0]['ro'][i, :inx+1]
            tke = prop[0]['tke'][i, :inx+1]/u_fs[i]**2
            Edist = E_dist[i, :inx+1]/u_fs[i]**2#prop[0]['tke'][i, :inx+1]/u_fs[i]**2
            L_t = prop[0]['Lt_keps'][i, :inx+1]/d99[i]
            prod = prop[0]['turb_production'][i, :inx+1]*d99[i]/u_fs[i]**3
            eps = prop[0]['eps'][i, :inx+1]*d99[i]/u_fs[i]**3
            vv = prop[0]['vv'][i, :inx+1]/u_fs[i]**2

            s = prop[0]['s'][i, :inx+1]

            # displacement thickness
            integrand_delta_star = (1 - u / u_fs[i]) * ro / ro_fs[i]
            delta_star = np.trapz(integrand_delta_star, y)
            delta_star_lis.append(delta_star)
            # momentum thickness
            integrand_theta = (u / u_fs[i]) * (1 - u / u_fs[i]) * ro / ro_fs[i]
            theta = np.trapz(integrand_theta, y)
            theta_lis.append(theta)
            #tke
            total_tke = np.trapz(tke, y)
            total_tke_lis.append(total_tke)
            mean_tke_lis.append(total_tke/(d99[i]/delta))
            #E_dist
            total_Et = np.trapz(Edist, y)
            total_Et_lis.append(total_Et/(d99[i]/delta))
            #tke avg Lt
            integrand_tkeavg_lt = tke * L_t
            tkeavg_lt = np.trapz(integrand_tkeavg_lt, y) / np.trapz(tke, y)
            tkeavg_lt_lis.append(tkeavg_lt)
            #avg Lt

            #tke avg prod
            integrand_tkeavg_prod = tke * prod
            tkeavg_prod = np.trapz(integrand_tkeavg_prod, y) / np.trapz(tke, y)
            tkeavg_prod_lis.append(tkeavg_prod)
            #tke avg eps
            integrand_tkeavg_eps = tke * eps
            tkeavg_eps = np.trapz(integrand_tkeavg_eps, y) / np.trapz(tke, y)
            tkeavg_eps_lis.append(tkeavg_eps)
            #tke avg vv
            integrand_tkeavg_vv = tke * vv
            tkeavg_vv = np.trapz(integrand_tkeavg_vv, y) / np.trapz(tke, y)
            tkeavg_vv_lis.append(tkeavg_vv)

        theta = np.array(theta_lis)
        delta_star = np.array(delta_star_lis)
        total_tke = np.array(total_tke_lis)
        mean_tke = np.array(mean_tke_lis)
        total_Et = np.array(total_Et_lis)
        tkeavg_lt = np.array(tkeavg_lt_lis)
        tkeavg_prod = np.array(tkeavg_prod_lis)
        tkeavg_eps = np.array(tkeavg_eps_lis)
        tkeavg_vv = np.array(tkeavg_vv_lis)

        t_turnover = tkeavg_lt*d99 / np.sqrt(tkeavg_vv*u_fs**2)
        nondim_t_turnover = 1/(u_fs*t_turnover)
        net_production = (tkeavg_prod-tkeavg_eps)*d99/u_fs**3

        lamda_theta = ((theta * delta)**2 / (nu_inlet)) * np.gradient(u_fs, geom[0]['x'][:, 0])


        H = delta_star / theta

        

        arg_sep = np.argmin(np.abs(lamda_theta - (-0.09)))
        Cf_sep = Cf[arg_sep]

        arg_reattach = np.where((Cf > Cf_sep) & (geom[0]['x'][:, 0] > geom[0]['x'][arg_sep, 0]))[0][0]

        arg_interface = np.argmin(np.abs(geom[0]['x'][:, 0] - 0.6))
        arg_end = np.argmin(np.abs(geom[0]['x'][:, 0] - 0.9))

        t_strain = 1/prop[0]['s12']
        t_turb = E_dist/prop[0]['eps']

        net_production_smooth = UnivariateSpline(geom[0]['x'][arg_interface:arg_end, 0], (tkeavg_prod[arg_interface:arg_end]-tkeavg_eps[arg_interface:arg_end])*d99[arg_interface:arg_end]/u_fs[arg_interface:arg_end]**3, s=1e-6)


        # plot freestream velocity and acceleration parameter for all cases

        if comparing == 'trip_position':
            row_idx = case_idx
            col_idx = trip_inx 
        elif comparing == 'trip_size':   
            row_idx = trip_inx
            col_idx = case_idx 

        if 'fig_flo' not in locals():
            if comparing == 'trip_position':
                nrows = len(casese)
                ncols = len(triptype_list)
            elif comparing == 'trip_size':   
                nrows = len(triptype_list)
                ncols = len(casese)

            fig_flo, axes1 = plt.subplots(nrows, ncols, sharex=True, sharey='row', figsize=((9.5*5.2/4)*ncols*cm, (3*nrows+1.5)*cm), squeeze=False)
    
        if 'fig_params' not in locals():
            if comparing == 'trip_position':
                nrows = len(casese)
                ncols = len(triptype_list)
            elif comparing == 'trip_size':   
                nrows = len(triptype_list)
                ncols = len(casese)

            fig_params, axes2 = plt.subplots(3, ncols, figsize=((9.5*5.2/4)*ncols*cm, (4*3+1.5)*cm), sharex=True, sharey='row', squeeze=False)

        if 'fig_tke' not in locals():

            if comparing == 'trip_position':
                nrows = len(casese)
                ncols = len(triptype_list)
            elif comparing == 'trip_size':   
                nrows = len(triptype_list)
                ncols = len(casese)

            fig_tke, axes3 = plt.subplots(7, ncols, sharex=True, sharey='row', figsize=(((9.5*5.2/4)*ncols*cm)*1.05, (4*7+1.5)*cm), squeeze=False)
        
        if 'fig_flo_tke' not in locals():
            if comparing == 'trip_position':
                nrows = len(casese)
                ncols = len(triptype_list)
            elif comparing == 'trip_size':   
                nrows = len(triptype_list)
                ncols = len(casese)

            fig_flo_tke, axes4 = plt.subplots(nrows, ncols, sharex=True, sharey='row', figsize=((9.5*5.2/4)*ncols*cm*1.05, (3*nrows+1.5)*cm), squeeze=False)

        if 'fig_flo_bl' not in locals():
            if comparing == 'trip_position':
                nrows = len(casese)
                ncols = len(triptype_list)
            elif comparing == 'trip_size':   
                nrows = len(triptype_list)
                ncols = len(casese)

            fig_flo_bl, axes5 = plt.subplots(nrows, ncols, sharex=True, sharey='row', figsize=((9.5*5.2/4)*ncols*cm*1.05, (3*nrows+1.5)*cm), squeeze=False)

        if 'fig_flo_mu' not in locals():
            if comparing == 'trip_position':
                nrows = len(casese)
                ncols = len(triptype_list)
            elif comparing == 'trip_size':   
                nrows = len(triptype_list)
                ncols = len(casese)

            fig_flo_mu, axes6 = plt.subplots(nrows, ncols, sharex=True, sharey='row', figsize=((9.5*5.2/4)*ncols*cm*1.05, (3*nrows+1.5)*cm), squeeze=False)

        if 'fig_flo_shearshelter' not in locals():
            if comparing == 'trip_position':
                nrows = len(casese)
                ncols = len(triptype_list)
            elif comparing == 'trip_size':   
                nrows = len(triptype_list)
                ncols = len(casese)

            fig_flo_shearshelter, axes7 = plt.subplots(nrows, ncols, sharex=True, sharey='row', figsize=((9.5*5.2/4)*ncols*cm*1.05, (3*nrows+1.5)*cm), squeeze=False)

        if 'fig_flo_Lt' not in locals():
            if comparing == 'trip_position':
                nrows = len(casese)
                ncols = len(triptype_list)
            elif comparing == 'trip_size':   
                nrows = len(triptype_list)
                ncols = len(casese)

            fig_flo_Lt, axes8 = plt.subplots(nrows, ncols, sharex=True, sharey='row', figsize=((9.5*5.2/4)*ncols*cm*1.05, (3*nrows+1.5)*cm), squeeze=False)

        if'fig_flo_interface' not in locals():
            if comparing == 'trip_position':
                nrows = len(casese)
                ncols = len(triptype_list)
            elif comparing == 'trip_size':   
                nrows = len(triptype_list)
                ncols = len(casese)

            fig_flo_interface, axes9 = plt.subplots(1, 5, sharey='row', figsize=((9.5*5.2/4)*cm*2*1.25, (3*2+1.5)*cm), squeeze=False)
        
        if 'fig_flo_Lkol' not in locals():
            if comparing == 'trip_position':
                nrows = len(casese)
                ncols = len(triptype_list)
            elif comparing == 'trip_size':   
                nrows = len(triptype_list)
                ncols = len(casese)

            fig_flo_Lkol, axes10 = plt.subplots(nrows, ncols, sharex=True, sharey='row', figsize=(9*cm,8*cm), squeeze=False)

        if 'fig_chris_comp' not in locals():
            if comparing == 'trip_position':
                nrows = len(casese)
                ncols = len(triptype_list)
            elif comparing == 'trip_size':   
                nrows = len(triptype_list)
                ncols = len(casese)

            fig_chris_comp, axes11 = plt.subplots(1, 1, sharex=True, sharey='row', figsize=(9*cm,8*cm), squeeze=False)

        #normal flow props eg Mach
        mesh = axes1[row_idx,col_idx].pcolormesh(geom[0]['x'], geom[0]['y'], prop[0]['mach'], cmap='inferno')
        axes1[row_idx,col_idx].scatter(geom[0]['x'][arg_interface, 75], geom[0]['y'][arg_interface, 75], color='cyan', marker='o', s=25, label='Trip Position')
        mesh.set_clim(vmin=0, vmax=0.6)          
        axes1[row_idx,0].set_ylabel('$\\hat{y}$')

        # 1D params Cf, H, lamda_theta
        #axes2[3,col_idx].plot(geom[0]['x'][:, 0], lamda_theta, color=color, linestyle=linestyle, label='$x_{trip}$ =' +f' {xtrip}')
        axes2[1,col_idx].plot(geom[0]['x'][:, 0], H, color=color, linestyle=linestyle, label='$x_{trip}$ =' +f' {xtrip}')
        axes2[2,col_idx].plot(geom[0]['x'][:, 0], Cf, color=color, linestyle=linestyle, label='$x_{trip}$ =' +f' {xtrip}')
        axes2[0,col_idx].plot(geom[0]['x'][:, 0], Mis, color=color, linestyle=linestyle, label='$x_{trip}$ =' +f' {xtrip}')
        axes2[-1,col_idx].set_xlim(0.0,1)

        if lamda_theta[arg_sep+1] <= -0.09 and 1==1:
            axes2[1,col_idx].scatter(geom[0]['x'][arg_sep, 0], H[arg_sep], color=color, marker='x', s=25)
            axes2[1,col_idx].scatter(geom[0]['x'][arg_reattach, 0], H[arg_reattach], color=color, marker='o', s=25)

            axes2[2,col_idx].scatter(geom[0]['x'][arg_sep, 0], Cf[arg_sep], color=color, marker='x', s=25)
            axes2[2,col_idx].scatter(geom[0]['x'][arg_reattach, 0], Cf[arg_reattach], color=color, marker='o', s=25)
            
            axes2[0,col_idx].scatter(geom[0]['x'][arg_sep, 0], Mis[arg_sep], color=color, marker='x', s=25, label='Separation Point')
            axes2[0,col_idx].scatter(geom[0]['x'][arg_reattach, 0], Mis[arg_reattach], color=color, marker='o', s=25, label='Reattachment Point')

        # various integrals
        axes3[0,col_idx].plot(geom[0]['x'][:, 0], tkeavg_prod*d99/u_fs**3, color=color, linestyle=linestyle, label='$x_{trip}$ =' +f' {xtrip}')
        axes3[1,col_idx].plot(geom[0]['x'][:, 0], tkeavg_eps*d99/u_fs**3, color=color, linestyle=linestyle, label='$x_{trip}$ =' +f' {xtrip}')
        axes3[2,col_idx].plot(geom[0]['x'][:, 0], (tkeavg_prod-tkeavg_eps)*d99/u_fs**3, color=color, linestyle=linestyle, label='$x_{trip}$ =' +f' {xtrip}')
        axes3[2,col_idx].plot(geom[0]['x'][arg_interface:arg_end, 0], net_production_smooth(geom[0]['x'][arg_interface:arg_end, 0]), color='cyan', linestyle='--', label='Smoothed Net Production')
        axes3[3,col_idx].plot(geom[0]['x'][:, 0], tkeavg_lt, color=color, linestyle=linestyle, label='$x_{trip}$ =' +f' {xtrip}')
        axes3[4,col_idx].plot(geom[0]['x'][:, 0], total_tke, color=color, linestyle=linestyle, label='$x_{trip}$ =' +f' {xtrip}')
        axes3[5,col_idx].plot(geom[0]['x'][:, 0], t_turnover, color=color, linestyle=linestyle, label='$x_{trip}$ =' +f' {xtrip}')
        axes3[6,col_idx].plot(geom[0]['x'][:, 0], nondim_t_turnover, color=color, linestyle=linestyle, label='$x_{trip}$ =' +f' {xtrip}')
        #axes3[5,col_idx].plot(geom[0]['x'][:, 0], t_accel, color=color, linestyle='--', label='Acceleration Time Scale at Separation')
        axes3[-1,col_idx].set_xlim(0.15,0.8)

        # TKE colormap
        mesh4 = axes4[row_idx,col_idx].pcolormesh(geom[0]['x'], normalized_y, E_dist/ufs_2d**2, cmap='inferno')
        mesh4.set_clim(vmin=0, vmax=0.001)
        axes4[row_idx,0].set_ylabel('$\\hat{y}/\\delta_{99}$')
        axes4[row_idx,col_idx].set_ylim(0, 1.1)
        axes4[row_idx,col_idx].set_xlim(0.5, 1)

        # normalized_y colormap
        mesh5 = axes5[row_idx,col_idx].pcolormesh(geom[0]['x'], normalized_y, prop[0]['turb_production']*d99_2d/ufs_2d**3, cmap='inferno')
        mesh5.set_clim(vmin=-0.0005, vmax=0.0015)
        axes5[row_idx,0].set_ylabel('$\\hat{y}/\\delta_{99}$')
        axes5[row_idx,col_idx].set_xlim(0.43, 0.47)
        axes5[row_idx,col_idx].set_ylim(0, 1.1)




        mesh6 = axes6[row_idx,col_idx].pcolormesh(geom[0]['x'], normalized_y, prop[0]['turb_production']/prop[0]['eps'], cmap='bwr')
        mesh6.set_clim(vmin=0, vmax=2)
        axes6[row_idx,0].set_ylabel('$\\hat{y}/\\delta_{99}$')
        axes6[row_idx,col_idx].set_xlim(0.43, 0.47)
        axes6[row_idx,col_idx].set_ylim(0, 1)

        mesh7 = axes7[row_idx,col_idx].pcolormesh(geom[0]['x'], normalized_y, prop[0]['eps']*d99_2d/ufs_2d**3, cmap='inferno')
        mesh7.set_clim(vmin=0, vmax=0.0015)
        axes7[row_idx,0].set_ylabel('$\\hat{y}/\\delta_{99}$')
        axes7[row_idx,col_idx].set_xlim(0.43, 0.47)
        axes7[row_idx,col_idx].set_ylim(0, 1)

        mesh8 = axes8[row_idx,col_idx].pcolormesh(geom[0]['x'], normalized_y, tau_xy, cmap='inferno')
        mesh8.set_clim(vmin=0, vmax=0.006)
        axes8[row_idx,0].set_ylabel('$\\hat{y}/\\delta_{99}$')
        axes8[row_idx,col_idx].set_xlabel('$\\hat{x}$')
        axes8[row_idx,col_idx].set_xlim(0.43, 0.47)
        axes8[row_idx,col_idx].set_ylim(0, 1)


        axes9[0,0].plot(prop[0]['u'][arg_interface, :]/ufs_2d[arg_interface, :], normalized_y[arg_interface, :], color=color, linestyle=linestyle)
        axes9[0,1].plot(prop[0]['tke'][arg_interface, :]/ufs_2d[arg_interface, :], normalized_y[arg_interface, :], color=color, linestyle=linestyle)
        axes9[0,2].plot(prop[0]['turb_production'][arg_interface, :]*d99_2d[arg_interface, :]/ufs_2d[arg_interface, :]**3, normalized_y[arg_interface, :], color=color, linestyle=linestyle)
        axes9[0,3].plot(prop[0]['eps'][arg_interface, :]*d99_2d[arg_interface, :]/ufs_2d[arg_interface, :]**3, normalized_y[arg_interface, :], color=color, linestyle=linestyle)
        axes9[0,4].plot(prop[0]['Lt_keps'][arg_interface, :]/d99_2d[arg_interface, :], normalized_y[arg_interface, :], color=color, linestyle=linestyle)
        

        mesh10 = axes10[row_idx,col_idx].pcolormesh(geom[0]['x'], normalized_y, prop[0]['Lkol']/d99_2d, cmap='inferno')
        mesh10.set_clim(vmin=0, vmax=0.05)
        axes10[row_idx,0].set_ylabel('$\\hat{y}/\\delta_{99}$')
        axes10[row_idx,col_idx].set_xlim(0.1, 0.9)
        axes10[row_idx,col_idx].set_ylim(0, 1)

        #axes11[row_idx,col_idx].plot(geom[0]['x'][:, 0], (total_tke)*(nondim_t_turnover), color=color, linestyle=linestyle, label='$x_{trip}$ =' +f' {xtrip}')

        

        tkeavg_vv_smooth = UnivariateSpline(geom[0]['x'][:, 0], tkeavg_vv, s=1e-6)  # s controls smoothing
        Edist_smooth = UnivariateSpline(geom[0]['x'][:, 0], total_Et, s=1e-6)
        #rate_of_change_smooth = total_tke_smooth.derivative()
        
        print(np.shape(Edist_smooth))
        frac_vdash_growth = np.gradient(np.sqrt(tkeavg_vv_smooth(geom[0]['x'][:, 0])), geom[0]['x'][:, 0]) / np.sqrt(tkeavg_vv)
        frac_Edist_growth = np.gradient(Edist_smooth(geom[0]['x'][:, 0]), geom[0]['x'][:, 0]) / Edist_smooth(geom[0]['x'][:, 0])

        yvar = (tkeavg_prod-tkeavg_eps)*d99/u_fs**3 #frac_vdash_growth

        axes11[0,0].plot(nondim_t_turnover[arg_interface:arg_end], yvar[arg_interface:arg_end], color=color, linestyle=linestyle, label='$x_{trip}$ =' +f' {xtrip} (smoothed)')
        axes11[0,0].scatter(nondim_t_turnover[arg_interface], yvar[arg_interface], color=color, marker='*', s=25, label='x=0.6')
        axes11[0,0].scatter(nondim_t_turnover[arg_sep], yvar[arg_sep], color=color, marker='x', s=25, label='Separation Point')
        axes11[0,0].scatter(nondim_t_turnover[arg_reattach], yvar[arg_reattach], color=color, marker='o', s=25, label='Reattach Point')
        # --- collect data per case in a list before plotting ---
        # store as list of dicts during your per-case loop:
        cases_lis.append({
            'x': geom[0]['x'][:, 0],  # streamwise coordinate array
            'nondim_t': nondim_t_turnover,
            'yvar': yvar,
            'arg_interface': arg_interface,
            'arg_reattach': arg_reattach,
        })

        #plot the line of y_plus = u_plus
        if 1 == 0:
            norm_plus = prop[0]['turb_production']/prop[0]['eps']# y_plus / u_plus
            pluses_equal = np.where((norm_plus >= 0.095) & (norm_plus <= 0.15), 1, 0)
            axes6[row_idx,col_idx].pcolormesh(geom[0]['x'], normalized_y, pluses_equal, cmap=cmap_wgr, linestyles='--')
            

        #plot the hemispherical trip location
        if ifLEtrip == 1:
            hemisphere = plt.Circle((xtrip, 0), dtrip, color='cyan')
            axes1[row_idx,col_idx].add_artist(hemisphere)
            # Plot a semicircle on axes5 at x = xtrip and radius = dtrip

            axes5[row_idx, col_idx].pcolormesh(geom[0]['x'], normalized_y, trip_region, cmap=cmap_cyan)
            axes6[row_idx, col_idx].pcolormesh(geom[0]['x'], normalized_y, trip_region, cmap=cmap_cyan)
            axes7[row_idx, col_idx].pcolormesh(geom[0]['x'], normalized_y, trip_region, cmap=cmap_cyan)
            axes8[row_idx, col_idx].pcolormesh(geom[0]['x'], normalized_y, trip_region, cmap=cmap_cyan)

            #axes5[row_idx, col_idx].text(0.432, 0.66, '$r_{trip}/ \\delta_{99,in} = $' + f"{trip_size_d99}", fontsize=10, color='white')
            #axes8[row_idx, col_idx].text(0.432, 0.66, '$r_{trip}/ \\delta_{99,in} = $' + f"{trip_size_d99}", fontsize=10, color='white')
        #plot boundary layer thickness on plot
        if len(d99) == len(geom[0]['x'][:, 0]) and 1==1:
            axes1[row_idx,col_idx].plot(geom[0]['x'][:, 0], d99, color='cyan', linestyle='--')
            #axes6[row_idx,col_idx].plot(geom[0]['x'][:, 0], d99, color='cyan', linestyle='--')



        print(f'Case: {case}')
        print('Re:', np.round(Re, 0), f'  (u={u_fs[0]:.4f}, ro={ro_fs[0]:.4f}, mu={mu_inlet:.6e})')
        print('Re_exit:', np.round(Re_exit, 0), f'  (u={u_fs[-1]:.4f}, ro={ro_fs[-1]:.4f}, mu={mu_inlet:.6e})')
        print(geom[0]['x'][arg_sep, 0])
        print(geom[0]['x'][arg_reattach, 0])
        print('total_time:', round(prop[0]['total_time'], 4))
        print('T_throughflow:', round(T_throughflow, 4))
        print('ThroughFlow:', round(num_throughflow, 4))
        print('---')
    
    axes1[-1,col_idx].set_xlabel('$\\hat{x}$')
    axes2[-1,col_idx].set_xlabel('$\\hat{x}$')
    axes3[-1,col_idx].set_xlabel('$\\hat{x}$')
    axes4[-1,col_idx].set_xlabel('$\\hat{x}$')
    axes5[-1,col_idx].set_xlabel('$\\hat{x}$')
    axes6[-1,col_idx].set_xlabel('$\\hat{x}$')

    




#cbar1 = fig_flo.colorbar(mesh, ax=axes1.ravel().tolist(), orientation='vertical', label='M', fraction=0.02, pad=0.04)
#cbar1.formatter.set_powerlimits((0, 0))

cbar4 = fig_flo_tke.colorbar(mesh4, ax=axes4, orientation='vertical', label='$E_{dist}/U_{e}^2$')
cbar4.formatter.set_powerlimits((0, 0))
cbar5 = fig_flo_bl.colorbar(mesh5, ax=axes5, orientation='vertical', label='$P\\delta_{99}/U_{e}^2$')
cbar5.formatter.set_powerlimits((0, 0))
cbar6 = fig_flo_mu.colorbar(mesh6, ax=axes6, orientation='vertical', label='$P/\\epsilon$')
cbar7 = fig_flo_shearshelter.colorbar(mesh7, ax=axes7, orientation='vertical', label='$\\epsilon*\\delta_{99}/U_{e}^2$')
cbar8 = fig_flo_Lt.colorbar(mesh8, ax=axes8, orientation='vertical', label='$\\tau_{xy}/0.5 \\rho U_{e}^2$')
cbar8.formatter.set_powerlimits((0, 0))
cbar10 = fig_flo_Lkol.colorbar(mesh10, ax=axes10, orientation='vertical', label='$L_{kol}/\\delta_{99}$')
cbar10.formatter.set_powerlimits((0, 0))

for ax in axes2[1,:]:
    ax.axhline(1.4, color='k', linestyle='--', linewidth=0.8)
    ax.axhline(2.3, color='k', linestyle='--', linewidth=0.8)

"""
for ax in axes2[2,:]:
    ax.axhline(-0.09, color='k', linestyle='--', linewidth=0.8)
"""

axes2[1,0].set_ylabel('H')
#axes2[0].set_ylim(-0.0014, 0.008)
#axes2[0].legend(loc='lower left', fontsize=12)
axes2[2,0].set_ylabel('$C_f$')
axes2[2,0].ticklabel_format(axis='y', style='sci', scilimits=(0,0)) 
#axes2[1].set_ylim(-0.0014, 0.008)
#axes2[1].legend(loc='lower left', fontsize=12)
#axes2[2,0].set_ylabel('$\\lambda_{\\theta}$')
axes2[0,0].set_ylabel('$M_{is}$')
#axes2[2].set_ylim(0.0014, -0.01)
#handles, labels = axes2[2].get_legend_handles_labels()
#axes2[2].legend(handles[1:], labels[1:], loc='lower left', fontsize=12)
#axes2[2].legend(loc='lower left', fontsize=12)

axes3[0,0].set_ylabel('$P \\delta_{99}/U_{e}^3$')
axes3[0,0].ticklabel_format(axis='y', style='sci', scilimits=(0,0))
axes3[0,0].set_ylim(0, 1e-12)

axes3[1,0].set_ylabel('$\\epsilon \\delta_{99}/U_{e}^3$')
axes3[1,0].ticklabel_format(axis='y', style='sci', scilimits=(0,0))
axes3[1,0].set_ylim(0, 1e-12)

axes3[2,0].set_ylabel('$(P-\\epsilon)\\delta_{99}/U_{e}^3$')#(u) = \int Re^{-1} u\'^{2} + v\'^{2} + w\'^{2}$')
axes3[2,0].ticklabel_format(axis='y', style='sci', scilimits=(0,0))
axes3[2,0].set_ylim(-1e-13, 5e-13)

axes3[3,0].set_ylabel('$L_{t,avg}/\\delta_{99}$')
#axes3[3,0].ticklabel_format(axis='y', style='sci', scilimits=(0,0))
axes3[3,0].set_ylim(0, 3)

axes3[4,0].set_ylabel('$tke$')
axes3[4,0].ticklabel_format(axis='y', style='sci', scilimits=(0,0))
#axes3[4,0].set_ylim(0, 5e-2)

axes3[5,0].set_ylabel('$\\tau_{turnover}$')
axes3[5,0].ticklabel_format(axis='y', style='sci', scilimits=(0,0))
axes3[5,0].set_ylim(0, 2.6e-2)

axes3[6,0].set_ylabel('$1/U_{e}\\tau_{turnover}$')
#axes3[6,0].ticklabel_format(axis='y', style='sci', scilimits=(0,0))
axes3[6,0].set_ylim(0, 7)


axes4[0,0].set_xlim(0.1, 0.8)

axes9[0,0].set_ylim(0, 1)
axes9[0,0].set_ylabel('$\\hat{y}/\\delta_{99}$')
axes9[0,0].set_xlabel('$U/U_{e}$')
axes9[0,1].set_xlabel('$k/U_{e}^2$')
axes9[0,2].set_xlabel('$P\\delta_{99}/U_{e}^3$')
axes9[0,2].ticklabel_format(axis='x', style='sci', scilimits=(0,0))
axes9[0,3].set_xlabel('$\\epsilon\\delta_{99}/U_{e}^3$')
axes9[0,3].ticklabel_format(axis='x', style='sci', scilimits=(0,0))
axes9[0,4].set_xlabel('$L_t/\\delta_{99}$')

axes11[0,0].set_xlabel('$L_{plate}/U_{e}\\tau_{turnover}$')
#axes11[0,0].set_ylabel('$\\frac{1}{v\'}\\frac{dv\'}{dx}$')
axes11[0,0].set_ylabel('$(P-\\epsilon)\\delta_{99}/U_{e}^3$')
handles, labels = axes11[0,0].get_legend_handles_labels()
axes11[0,0].legend(handles[1:4], labels[1:4], loc='best', fontsize=10)
axes11[0,0].set_xlim(0.2, 4)
axes11[0,0].set_ylim(0.2e-13, 11.10e-13)
from scipy.optimize import curve_fit
from scipy.optimize import minimize

x_iso = np.array([0.6, 0.62, 0.64, 0.66])
x_full = geom[0]['x'][:, 0]

for x_val in x_iso:
    pts_t, pts_y = [], []
    for case in cases_lis:
        idx = np.argmin(np.abs(x_full - x_val))
        pts_t.append(case['nondim_t'][idx])
        pts_y.append(case['yvar'][idx])

    pts_t, pts_y = zip(*sorted(zip(pts_t, pts_y)))
    pts_t = np.array(pts_t)
    pts_y = np.array(pts_y)

    # --- direct connection ---
    axes11[0,0].plot(pts_t, pts_y, color='grey', linewidth=0.6,
                     linestyle=':', alpha=0.6, zorder=0)
    if len(pts_t) >= 4:
        t_label = (pts_t[2] + pts_t[3]) / 2  # midpoint between red and green
    else:
        t_label = pts_t[-1] * 1.05  # fallback if green doesn't reach this x

    # interpolate y at t_label from the direct line
    y_label = np.interp(t_label, pts_t, pts_y)

    # --- fitted curve ---
    if len(pts_t) >= 3 and 1==1:
        # Fit exponent, C, and offset M for each x_val independently
        def func(t, C, exp, M):
            return C * (t ** exp) + M
        
        try:
            popt, _ = curve_fit(func, pts_t, pts_y, p0=[1e-13, 0.5, 0], maxfev=5000)
            C_fit, exp_fit, M_fit = popt
            print(f"x={x_val:.3f}: C={C_fit:.8e}, exponent={exp_fit:.8f}, M={M_fit:.8e}")
            
            t_smooth = np.linspace(pts_t[0], pts_t[-1], 100)
            y_smooth = func(t_smooth, C_fit, exp_fit, M_fit)
            axes11[0,0].plot(t_smooth, y_smooth, color='grey', linewidth=0.6,
                     linestyle='--', alpha=0.6, zorder=0)

        except RuntimeError:
            print(f"x={x_val:.3f}: Failed to fit")

        try:
            popt, _ = curve_fit(func, pts_t, pts_y)
            t_smooth = np.linspace(pts_t[0], pts_t[-1], 100)
            y_smooth = func(t_smooth, *popt)
            axes11[0,0].plot(t_smooth, y_smooth, color='grey', linewidth=0.6,
                             linestyle='--', alpha=0.6, zorder=0)

        except RuntimeError:
            pass
        
        axes11[0,0].text(t_smooth[-1]+0.25, y_smooth[-1]-0.05e-12, '$\\hat{x}$'+f'={x_val:.3f}',fontsize=10, color='grey', va='bottom', ha='left')

fig_flo.tight_layout(pad=0.5)
fig_params.tight_layout(pad=0.5)
fig_tke.tight_layout(pad=0.5)
fig_flo_interface.tight_layout(pad=0.5)
#fig_flo_tke.tight_layout(pad=0.5)
#fig_flo_bl.tight_layout(pad=0.5)
#fig_flo_Lt.tight_layout(pad=0.5)

if 1 == 0:
    fig_params.savefig(f"figures/alltrip_MHCf.svg", format="svg", bbox_inches='tight')
    fig_tke.savefig(f"figures/alltrip_tke_entropy.svg", format="svg", bbox_inches='tight')
    
    fig_flo_tke.savefig(f"figures/alltrip_flo_tke.png", format="png", dpi=500, bbox_inches='tight')
    fig_flo_bl.savefig(f"figures/alltrip_flo_turbprod.png", format="png", dpi=500, bbox_inches='tight')
    fig_flo_mu.savefig(f"figures/alltrip_flo_tke_normal.png", format="png", dpi=500, bbox_inches='tight')


fig_chris_comp.tight_layout(pad=0.5)
fig_chris_comp.savefig(f"figures/chris_comp.svg", format="svg", bbox_inches='tight')

fig_flo_bl.savefig(f"figures/production_tripsize.png", format="png", dpi=500, bbox_inches='tight')
fig_flo_Lt.savefig(f"figures/shear_tripsize.png", format="png", dpi=500, bbox_inches='tight')
fig_params.savefig(f"figures/alltrip_MHCf.svg", format="svg", bbox_inches='tight')

plt.show()