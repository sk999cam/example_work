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
from scipy.signal import savgol_filter
from scipy.integrate import simpson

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

triptype_list = ['halftrip']

# Which trip positions to compare when comparing == 'trip_position'.
# Keys of trip_position_cases (defined in the loop below); the order here sets
# the row order of every figure. e.g. ['none'] or ['none', '03'] or all four.
selected_positions = ['none', '02', '03', '045']

cases_lis = []

# integrated-TKE curves stashed per trip position for the end-of-run diagnostic
integ_tke_data = {}

# ============================================================================
# HELPER FUNCTION: Get fractional index where d99 falls in y-grid
# ============================================================================

def get_fractional_index(y_array, y_target):
    """
    Find the fractional index in y_array where y_target falls.
    """
    idx = np.searchsorted(y_array, y_target)
    idx = np.clip(idx, 1, len(y_array) - 1)
    
    if y_array[idx] == y_array[idx - 1]:
        return float(idx)
    
    frac = (y_target - y_array[idx - 1]) / (y_array[idx] - y_array[idx - 1])
    fractional_idx = (idx - 1) + frac
    
    return fractional_idx

for trip_inx, triptype in enumerate(triptype_list):

    linestyles = {'notrip': ('-', None, None), 'halftrip': ('-',  'o', 150), 'thirdtrip': ('--', 's', 150), 'tentrips': ('-.', 'x', 150), 'quattrip': (':',  'd', 150),}

    # trip position key -> (case path, line/marker colour)
    trip_position_cases = {
        'none': ('blade_test_param_study/blade_xtripnone_Mpeak05_xpeak06_ReL278_Mte040', 'k'),
        '02':   (f'blade_test_param_study/type2_sweep/blade_xtrip02_Mpeak05_xpeak06_ReL278_Mte040_{triptype}', 'blue'),
        '03':   (f'blade_test_param_study/type2_sweep/blade_xtrip03_Mpeak05_xpeak06_ReL278_Mte040_{triptype}', 'red'),
        '045':  (f'blade_test_param_study/type2_sweep/blade_xtrip045_Mpeak05_xpeak06_ReL278_Mte040_{triptype}', 'green'),
    }

    if comparing == 'trip_position':
        unknown = [k for k in selected_positions if k not in trip_position_cases]
        if unknown:
            raise KeyError(f"unknown trip position(s) {unknown}; pick from {list(trip_position_cases)}")
        casese = [trip_position_cases[k][0] for k in selected_positions]
        # keys that carry an actual trip, i.e. the ones that get a row in the trip-zoom figures
        trip_keys = [k for k in selected_positions if k != 'none']
    else:
        if triptype == 'notrip':
            casese = [trip_position_cases['none'][0]]
        else:
            casese = [trip_position_cases['02'][0]]
        trip_keys = [t for t in triptype_list if t != 'notrip']

    colors = {path: col for path, col in trip_position_cases.values()}

    for case_idx, case in enumerate(casese):
        casename = f'/mnt/Tank/{case}'
        color = colors[case]
        linestyle = linestyles[triptype][0]
        mrk = linestyles[triptype][1]
        mevery = linestyles[triptype][2]
        
        name = case.rsplit('/', 1)[-1]

        input_file = f"/mnt/Tank/blade_test_param_study/case_mean_data/{name}_case_mean_data.pkl"

        with open(input_file, "rb") as f:
            case_mean_data = pickle.load(f)

        prop = case_mean_data['prop']
        geom = case_mean_data['geom']
        bcs = case_mean_data['bcs']
        trip = case_mean_data['trip']
        total_time = case_mean_data['total_time']

        #print(prop[0].keys())

        nu_inlet = bcs['nu_inlet']
        mu_inlet = bcs['mu_inlet']
        ro_inlet = bcs['ro_inlet']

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

        if ifLEtrip == 1:
            x_diff = geom[0]['x'] - float(xtrip)
            y_diff = geom[0]['y']
            trip_region = ((x_diff**2 + y_diff**2) <= float(dtrip)**2).astype(int)
        else:
            trip_region = np.zeros_like(geom[0]['x'])

        gamma = 1.4
        gm1 = gamma - 1
        p0 = 80000

        Mis = np.sqrt(((prop[0]['p'][:,0]/p0)**(-gm1/gamma) - 1)*2/gm1)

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

        # acceleration parameter K = (nu/U_e^2) dU_e/dx
        kparam = nu_inlet * dufs_dx / u_fs**2

        ufs_2d = u_fs[:, None]
        ufs_2d = np.tile(ufs_2d, (1, np.shape(geom[0]['x'])[1]))

        Re = ro_fs[450] * u_fs[450] * 0.9 / nu_inlet
        delta = Re**(-0.5)*0.9

        T_throughflow = np.trapz(1/u_fs, geom[0]['x'][:, 0])
        num_throughflow = prop[0]['total_time']/T_throughflow

        u_fssq = u_fs**2

        tau_wall = (prop[0]['u'][:, 1] / geom[0]['y'][:, 1]) * mu_inlet
        Cf =  tau_wall/ (0.5 * ro_inlet * u_fs**2)

        tau_wall = np.maximum(tau_wall, 0)
        u_star = np.sqrt(tau_wall / ro_inlet)

        u_ufree = prop[0]['u'] / u_fs.reshape(-1, 1)
        y = geom[0]['y']

        d99_indices_raw = np.argmax(u_ufree >= 0.99, axis=1)
        d99_indices_clip = np.clip(d99_indices_raw, 1, y.shape[1]-1)

        y1 = y[np.arange(y.shape[0]), d99_indices_clip - 1]
        y2 = y[np.arange(y.shape[0]), d99_indices_clip]
        u1 = u_ufree[np.arange(y.shape[0]), d99_indices_clip - 1]
        u2 = u_ufree[np.arange(y.shape[0]), d99_indices_clip]

        d99_raw = y1 + (0.99 - u1)*(y2 - y1)/(u2 - u1)
        
        x_coords = geom[0]['x'][:, 0]
        window_length = 11
        d99 = savgol_filter(d99_raw, window_length=window_length, polyorder=3)
        
        d99_fractional_indices = np.array([get_fractional_index(geom[0]['y'][i, :], d99[i]) 
                                           for i in range(len(x_coords))])

        d99_2d = d99[:, None]
        d99_2d = np.tile(d99_2d, (1, np.shape(geom[0]['x'])[1]))

        normalized_y = geom[0]['y'] / d99[:, np.newaxis]
        y_plus = u_star[:, np.newaxis] * geom[0]['y'] * ro_inlet / mu_inlet
        u_plus = prop[0]['u'] / u_star[:, np.newaxis]

        E_dist = prop[0]['uu']/Re + prop[0]['vv'] + prop[0]['ww']
        # ============================================================================
        # PRE-CALCULATE TKE FLUX DIVERGENCE: div(u·TKE) = d(u·TKE)/dx + d(v·TKE)/dy
        # ============================================================================

        uTKE = prop[0]['u'] * prop[0]['tke']
        vTKE = prop[0]['v'] * prop[0]['tke']

        # x-derivative: along axis=0 (streamwise), using x-coordinate spacing
        duTKE_dx = np.gradient(uTKE, geom[0]['x'][:, 0], axis=0)

        # y-derivative: along axis=1 (wall-normal), each row has its own y-spacing
        dvTKE_dy = np.zeros_like(vTKE)
        for i in range(vTKE.shape[0]):
            dvTKE_dy[i, :] = np.gradient(vTKE[i, :], geom[0]['y'][i, :])

        div_uTKE = duTKE_dx + dvTKE_dy

        theta_lis = []
        delta_star_lis = []
        total_tke_lis = []
        mean_tke_lis = []
        total_Et_lis = []
        tkeavg_lt_lis = []
        tkeavg_prod_lis = []
        tkeavg_eps_lis = []
        tkeavg_vv_lis = []
        tkeavg_uu_lis = []
        tkeavg_ww_lis = []
        total_vv_lis = []
        total_uu_lis = []
        total_ww_lis = []

        massflux_tke_lis = []
        massavg_tke_lis = []
        total_s_lis = []
        massavg_s_lis = []
        massflux_s_lis = []

        mdot_lis = []

        massavg_turb1_lis = []
        massavg_turb2_lis = []
        massavg_turb3_lis = []
        massavg_turb4_lis = []
        massavg_turb5_lis = []

        total_div_uTKE_lis = []

        for i in range(len(x_coords)):
            
            frac_idx = d99_fractional_indices[i]
            inx_lower = int(np.floor(frac_idx))
            inx_upper = int(np.ceil(frac_idx))
            inx_upper = min(inx_upper, geom[0]['y'].shape[1] - 1)
            
            if inx_lower < inx_upper and inx_upper < geom[0]['y'].shape[1]:
                frac_part = frac_idx - inx_lower
                
                y_at_frac = geom[0]['y'][i, inx_lower] + frac_part * (geom[0]['y'][i, inx_upper] - geom[0]['y'][i, inx_lower])
                u_at_frac = prop[0]['u'][i, inx_lower] + frac_part * (prop[0]['u'][i, inx_upper] - prop[0]['u'][i, inx_lower])
                ro_at_frac = prop[0]['ro'][i, inx_lower] + frac_part * (prop[0]['ro'][i, inx_upper] - prop[0]['ro'][i, inx_lower])
                tke_at_frac = prop[0]['tke'][i, inx_lower] + frac_part * (prop[0]['tke'][i, inx_upper] - prop[0]['tke'][i, inx_lower])
                Edist_at_frac = E_dist[i, inx_lower] + frac_part * (E_dist[i, inx_upper] - E_dist[i, inx_lower])
                L_t_at_frac = prop[0]['Lt_keps'][i, inx_lower] + frac_part * (prop[0]['Lt_keps'][i, inx_upper] - prop[0]['Lt_keps'][i, inx_lower])
                prod_at_frac = prop[0]['turb_production'][i, inx_lower] + frac_part * (prop[0]['turb_production'][i, inx_upper] - prop[0]['turb_production'][i, inx_lower])
                eps_at_frac = prop[0]['eps'][i, inx_lower] + frac_part * (prop[0]['eps'][i, inx_upper] - prop[0]['eps'][i, inx_lower])
                vv_at_frac = np.sqrt(prop[0]['vv'][i, inx_lower]) + frac_part * (np.sqrt(prop[0]['vv'][i, inx_upper]) - np.sqrt(prop[0]['vv'][i, inx_lower]))
                uu_at_frac = np.sqrt(prop[0]['uu'][i, inx_lower]) + frac_part * (np.sqrt(prop[0]['uu'][i, inx_upper]) - np.sqrt(prop[0]['uu'][i, inx_lower]))
                ww_at_frac = np.sqrt(prop[0]['ww'][i, inx_lower]) + frac_part * (np.sqrt(prop[0]['ww'][i, inx_upper]) - np.sqrt(prop[0]['ww'][i, inx_lower]))
                turb1_at_frac = prop[0]['ruv(dudy+dvdx)'][i, inx_lower] + frac_part * (prop[0]['ruv(dudy+dvdx)'][i, inx_upper] - prop[0]['ruv(dudy+dvdx)'][i, inx_lower])
                turb2_at_frac = prop[0]['rvw*dwdy'][i, inx_lower] + frac_part * (prop[0]['rvw*dwdy'][i, inx_upper] - prop[0]['rvw*dwdy'][i, inx_lower])
                turb3_at_frac = prop[0]['ruw*dwdx'][i, inx_lower] + frac_part * (prop[0]['ruw*dwdx'][i, inx_upper] - prop[0]['ruw*dwdx'][i, inx_lower])
                turb4_at_frac = prop[0]['ruu*dudx'][i, inx_lower] + frac_part * (prop[0]['ruu*dudx'][i, inx_upper] - prop[0]['ruu*dudx'][i, inx_lower])
                turb5_at_frac = prop[0]['rvv*dvdy'][i, inx_lower] + frac_part * (prop[0]['rvv*dvdy'][i, inx_upper] - prop[0]['rvv*dvdy'][i, inx_lower])
                
                y_section = np.append(geom[0]['y'][i, :inx_lower+1] / delta, y_at_frac / delta)
                u_section = np.append(prop[0]['u'][i, :inx_lower+1], u_at_frac)
                ro_section = np.append(prop[0]['ro'][i, :inx_lower+1], ro_at_frac)
                tke_section = np.append(prop[0]['tke'][i, :inx_lower+1] / u_fs[i]**2, tke_at_frac / u_fs[i]**2)
                Edist_section = np.append(E_dist[i, :inx_lower+1] / u_fs[i]**2, Edist_at_frac / u_fs[i]**2)
                L_t_section = np.append(prop[0]['Lt_keps'][i, :inx_lower+1] / d99[i], L_t_at_frac / d99[i])
                prod_section = np.append(prop[0]['turb_production'][i, :inx_lower+1] * d99[i] / u_fs[i]**3, prod_at_frac * d99[i] / u_fs[i]**3)
                eps_section = np.append(prop[0]['eps'][i, :inx_lower+1] * d99[i] / u_fs[i]**3, eps_at_frac * d99[i] / u_fs[i]**3)
                vv_section = np.append(np.sqrt(prop[0]['vv'][i, :inx_lower+1]) / u_fs[i], vv_at_frac / u_fs[i])
                uu_section = np.append(np.sqrt(prop[0]['uu'][i, :inx_lower+1]) / u_fs[i], uu_at_frac / u_fs[i])
                ww_section = np.append(np.sqrt(prop[0]['ww'][i, :inx_lower+1]) / u_fs[i], ww_at_frac / u_fs[i])
                turb1_section = np.append(prop[0]['ruv(dudy+dvdx)'][i, :inx_lower+1], turb1_at_frac)
                turb2_section = np.append(prop[0]['rvw*dwdy'][i, :inx_lower+1], turb2_at_frac)
                turb3_section = np.append(prop[0]['ruw*dwdx'][i, :inx_lower+1], turb3_at_frac)
                turb4_section = np.append(prop[0]['ruu*dudx'][i, :inx_lower+1], turb4_at_frac)
                turb5_section = np.append(prop[0]['rvv*dvdy'][i, :inx_lower+1], turb5_at_frac)
                s_section = prop[0]['s'][i, :inx_lower+1]

                div_uTKE_section = np.append(div_uTKE[i, :inx_lower+1], div_uTKE[i, inx_lower] + frac_part * (div_uTKE[i, inx_upper] - div_uTKE[i, inx_lower]))

            else:
                y_section = geom[0]['y'][i, :inx_upper+1] / delta
                u_section = prop[0]['u'][i, :inx_upper+1]
                ro_section = prop[0]['ro'][i, :inx_upper+1]
                tke_section = prop[0]['tke'][i, :inx_upper+1] / u_fs[i]**2
                Edist_section = E_dist[i, :inx_upper+1] / u_fs[i]**2
                L_t_section = prop[0]['Lt_keps'][i, :inx_upper+1] / d99[i]
                prod_section = prop[0]['turb_production'][i, :inx_upper+1] * d99[i] / u_fs[i]**3
                eps_section = prop[0]['eps'][i, :inx_upper+1] * d99[i] / u_fs[i]**3
                vv_section = np.sqrt(prop[0]['vv'][i, :inx_upper+1]) / u_fs[i]
                uu_section = np.sqrt(prop[0]['uu'][i, :inx_upper+1]) / u_fs[i]
                ww_section = np.sqrt(prop[0]['ww'][i, :inx_upper+1]) / u_fs[i]
                turb1_section = prop[0]['ruv(dudy+dvdx)'][i, :inx_upper+1]
                turb2_section = prop[0]['rvw*dwdy'][i, :inx_upper+1]
                turb3_section = prop[0]['ruw*dwdx'][i, :inx_upper+1]
                turb4_section = prop[0]['ruu*dudx'][i, :inx_upper+1]
                turb5_section = prop[0]['rvv*dvdy'][i, :inx_upper+1]
                s_section = prop[0]['s'][i, :inx_upper+1]

                div_uTKE_section = div_uTKE[i, :inx_upper+1]
            
            y_scaled = y_section * delta
            
            integrand_mdot = ro_section * u_section
            mdot = simpson(integrand_mdot, y_scaled)
            mdot_lis.append(mdot)

            integrand_delta_star = (1 - u_section / u_fs[i]) * ro_section / ro_fs[i]
            delta_star = simpson(integrand_delta_star, y_section)
            delta_star_lis.append(delta_star)
            
            integrand_theta = (u_section / u_fs[i]) * (1 - u_section / u_fs[i]) * ro_section / ro_fs[i]
            theta = simpson(integrand_theta, y_section)
            theta_lis.append(theta)
            
            total_tke = simpson(tke_section * u_fs[i]**2, y_scaled)
            total_tke_lis.append(total_tke/u_fs[0]**2)
            mean_tke_lis.append(total_tke / (d99[i] / delta))
            
            total_Et = simpson(tke_section, y_scaled)
            total_Et_lis.append(total_Et)
            
            integrand_tkeavg_lt = tke_section * L_t_section
            tke_integral = simpson(tke_section, y_section)
            if tke_integral > 0:
                tkeavg_lt = simpson(integrand_tkeavg_lt, y_section) / tke_integral
            else:
                tkeavg_lt = 0
            tkeavg_lt_lis.append(tkeavg_lt)
            
            integrand_tkeavg_prod = tke_section * prod_section
            tkeavg_prod = simpson(integrand_tkeavg_prod, y_section) / tke_integral if tke_integral > 0 else 0
            tkeavg_prod_lis.append(tkeavg_prod)
            
            integrand_tkeavg_eps = tke_section * eps_section
            tkeavg_eps = simpson(integrand_tkeavg_eps, y_section) / tke_integral if tke_integral > 0 else 0
            tkeavg_eps_lis.append(tkeavg_eps)
            
            integrand_tkeavg_vv = ro_section * u_section * vv_section
            tkeavg_vv = simpson(integrand_tkeavg_vv, y_scaled) / mdot if mdot > 0 else 0
            tkeavg_vv_lis.append(tkeavg_vv)

            total_vv = simpson(vv_section*u_fs[i], y_scaled)
            total_vv_lis.append(total_vv)

            integrand_tkeavg_uu = ro_section * u_section * uu_section
            tkeavg_uu = simpson(integrand_tkeavg_uu, y_scaled) / mdot if mdot > 0 else 0
            tkeavg_uu_lis.append(tkeavg_uu)

            total_uu = simpson(uu_section*u_fs[i], y_scaled)
            total_uu_lis.append(total_uu)

            integrand_tkeavg_ww = ro_section * u_section * ww_section
            tkeavg_ww = simpson(integrand_tkeavg_ww, y_scaled) / mdot if mdot > 0 else 0
            tkeavg_ww_lis.append(tkeavg_ww)

            total_ww = simpson(ww_section*u_fs[i], y_scaled)
            total_ww_lis.append(total_ww)
            
            integrand_massflux_tke = ro_section * u_section * tke_section
            massflux_tke = simpson(integrand_massflux_tke, y_scaled)
            massavg_tke = simpson(integrand_massflux_tke, y_scaled) / mdot if mdot > 0 else 0
            massflux_tke_lis.append(massflux_tke)
            massavg_tke_lis.append(massavg_tke)

            integrand_massflux_turb1 = ro_section * u_section * turb1_section
            massflux_turb1 = simpson(integrand_massflux_turb1, y_scaled) / mdot if mdot > 0 else 0
            massavg_turb1_lis.append(massflux_turb1)

            integrand_massflux_turb2 = ro_section * u_section * turb2_section
            massflux_turb2 = simpson(integrand_massflux_turb2, y_scaled) / mdot if mdot > 0 else 0
            massavg_turb2_lis.append(massflux_turb2)

            integrand_massflux_turb3 = ro_section * u_section * turb3_section
            massflux_turb3 = simpson(integrand_massflux_turb3, y_scaled) / mdot if mdot > 0 else 0
            massavg_turb3_lis.append(massflux_turb3)

            integrand_massflux_turb4 = ro_section * u_section * turb4_section
            massflux_turb4 = simpson(integrand_massflux_turb4, y_scaled) / mdot if mdot > 0 else 0
            massavg_turb4_lis.append(massflux_turb4)

            integrand_massflux_turb5 = ro_section * u_section * turb5_section
            massflux_turb5 = simpson(integrand_massflux_turb5, y_scaled) / mdot if mdot > 0 else 0
            massavg_turb5_lis.append(massflux_turb5)

            # integral (un-normalised, in physical units):
            total_div_uTKE = simpson(div_uTKE_section, y_scaled)
            total_div_uTKE_lis.append(total_div_uTKE)

        theta = np.array(theta_lis)
        delta_star = np.array(delta_star_lis)
        total_tke = np.array(total_tke_lis)
        mean_tke = np.array(mean_tke_lis)
        total_normtke = np.array(total_Et_lis)
        tkeavg_lt = np.array(tkeavg_lt_lis)
        tkeavg_prod = np.array(tkeavg_prod_lis)
        tkeavg_eps = np.array(tkeavg_eps_lis)
        massavg_vv = np.array(tkeavg_vv_lis)
        massavg_uu = np.array(tkeavg_uu_lis)
        massavg_ww = np.array(tkeavg_ww_lis)
        total_vv = np.array(total_vv_lis)
        total_uu = np.array(total_uu_lis)
        total_ww = np.array(total_ww_lis)
        massflux_tke = np.array(massflux_tke_lis)
        massavg_tke = np.array(massavg_tke_lis)
        massavg_turb1 = np.array(massavg_turb1_lis)
        massavg_turb2 = np.array(massavg_turb2_lis)
        massavg_turb3 = np.array(massavg_turb3_lis)
        massavg_turb4 = np.array(massavg_turb4_lis)
        massavg_turb5 = np.array(massavg_turb5_lis)
        mdot = np.array(mdot_lis)

        total_div_uTKE = np.array(total_div_uTKE_lis)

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

        # plot stuff

        if comparing == 'trip_position':
            row_idx = case_idx
            col_idx = trip_inx
            trip_key = selected_positions[case_idx]
        elif comparing == 'trip_size':
            row_idx = trip_inx
            col_idx = case_idx
            trip_key = triptype

        # the trip-zoom figures only get a row per tripped case, so they need
        # their own row index rather than an offset off row_idx
        n_trip_rows = len(trip_keys)
        trip_row_idx = trip_keys.index(trip_key) if trip_key in trip_keys else -1

        if 'fig_BL' not in locals():
            if comparing == 'trip_position':
                nrows = len(casese)
                ncols = len(triptype_list)
            elif comparing == 'trip_size':   
                nrows = len(triptype_list)
                ncols = len(casese)

            fig_BL, axes1 = plt.subplots(2, 2, sharex=True, figsize=(18*cm, 8*cm), squeeze=False)

            axes1[0,0].axhline(y=1.4, color='k', linestyle='--')
            axes1[0,0].axhline(y=2.3, color='k', linestyle='--')

            axes1[0,0].annotate('Laminar', xy=(0.25, 2.3), xytext=(0.3, 1.9), 
                                arrowprops=dict(arrowstyle='->', color='k'), fontsize=10)
            axes1[0,0].annotate('Turbulent', xy=(0.25, 1.4), xytext=(0.3, 1.6), 
                                arrowprops=dict(arrowstyle='->', color='k'), fontsize=10)
            axes1[1,0].set_xlabel('$\\hat{x}$')
            axes1[1,1].set_xlabel('$\\hat{x}$')
            axes1[0,0].set_ylabel('$H$')
            axes1[1,0].set_ylabel('$C_f$')
            axes1[1,0].ticklabel_format(axis='y', style='sci', scilimits=(0,0)) 
            axes1[0,1].set_ylabel('$Re_{\\theta}$')
            axes1[1,1].set_ylabel('$Re_{\\delta^*}$')

            axes1[0, 0].set_xlim(0.2, 0.7)
            axes1[0,1].set_ylim(0, 400)
            axes1[1,1].set_ylim(0, 1000)

            axes1[0,1].ticklabel_format(axis='y', style='sci', scilimits=(0,0))
            axes1[1,1].ticklabel_format(axis='y', style='sci', scilimits=(0,0))

        Re_delta_star = (delta_star * delta) * u_fs / nu_inlet
        Re_theta = (theta * delta) * u_fs / nu_inlet
        axes1[0, 0].plot(geom[0]['x'][:, 0], H, color=color, linestyle=linestyle)
        axes1[1, 0].plot(geom[0]['x'][:, 0], Cf, color=color, linestyle=linestyle)
        axes1[0, 1].plot(geom[0]['x'][:, 0], Re_theta, color=color, linestyle=linestyle, label='$\\hat{x}_{trip}= $'+f'{xtrip}')
        axes1[1, 1].plot(geom[0]['x'][:, 0], Re_delta_star, color=color, linestyle=linestyle)

        arg_06 = np.argmin(np.abs(geom[0]['x'][:, 0] - 0.6))
        print(f"Case: {name}")
        print(Re_theta[arg_06], Re_delta_star[arg_06], Cf[arg_06], H[arg_06])


        if 'fig_tke' not in locals():
            if comparing == 'trip_position':
                nrows = len(casese)
                ncols = len(triptype_list)
            elif comparing == 'trip_size':
                nrows = len(triptype_list)
                ncols = len(casese)
            fig_tke, axes2 = plt.subplots(nrows, ncols, sharex=True, sharey=True, figsize=(10*cm, 10*cm), squeeze=False)
            
            axes2[row_idx,col_idx].set_ylim(0, 1.1)
            axes2[row_idx,col_idx].set_xlim(0.2, 0.8)
            axes2[-1,0].set_xlabel('$\\hat{x}$')

        mesh2 = axes2[row_idx,col_idx].pcolormesh(geom[0]['x'], normalized_y, prop[0]['tke']/ufs_2d**2, cmap='inferno')
        mesh2.set_clim(vmin=0, vmax=0.01)
        axes2[row_idx,0].set_ylabel('$\\hat{y}/\\delta_{99}$')

        if ifLEtrip == 1:
            if 'fig_tke_trip' not in locals():
                if comparing == 'trip_position':
                    ncols = len(triptype_list)
                elif comparing == 'trip_size':
                    ncols = len(casese)

                fig_tke_trip, axes3 = plt.subplots(n_trip_rows, ncols, sharex=False, sharey=True, figsize=(10*cm, 10*cm), squeeze=False)

                axes3[0,0].set_ylim(0, 1.1)

                axes3[-1,0].set_xlabel('$\\hat{x}$')

            mesh3 = axes3[trip_row_idx,col_idx].pcolormesh(geom[0]['x'], normalized_y, prop[0]['tke']/ufs_2d**2, cmap='inferno')
            mesh3.set_clim(vmin=0, vmax=0.025)

            arg_plot = np.argmin(np.abs(geom[0]['x'][:, 0] - (xtrip+dtrip)))
            axes3[trip_row_idx,col_idx].pcolormesh(geom[0]['x'], normalized_y, trip_region, cmap=cmap_cyan)
            axes3[trip_row_idx,col_idx].contour(geom[0]['x'][arg_plot:, :], normalized_y[arg_plot:, :], y_plus[arg_plot:, :], levels=[5], colors='#00ff00', linewidths=1, linestyles='--')
            axes3[trip_row_idx,col_idx].text(xtrip, 0.75, '$\\hat{x}_{trip} = $' + f"{xtrip:.2f}", fontsize=10, color='white')
            axes3[trip_row_idx,col_idx].text(xtrip+0.028, 0.15, '$y^+=5$', fontsize=10, color='#00ff00')
            axes3[trip_row_idx,col_idx].set_xlim(xtrip-0.005, xtrip+0.035)
            axes3[trip_row_idx,0].set_ylabel('$\\hat{y}/\\delta_{99}$')

            if 'fig_tke_prod' not in locals():
                if comparing == 'trip_position':
                    ncols = len(triptype_list)
                elif comparing == 'trip_size':
                    ncols = len(casese)

                fig_tke_prod, axes31 = plt.subplots(n_trip_rows, ncols, sharex=False, sharey=True, figsize=(10*cm, 10*cm), squeeze=False)

                axes31[0,0].set_ylim(0, 1.1)
                axes31[-1,0].set_xlabel('$\\hat{x}$')

            mesh31 = axes31[trip_row_idx,col_idx].pcolormesh(geom[0]['x'], normalized_y, prop[0]['turb_production']*d99_2d/ufs_2d**3, cmap='inferno')
            mesh31.set_clim(vmin=-0.5e-3, vmax=1.5e-3)

            axes31[trip_row_idx,col_idx].pcolormesh(geom[0]['x'], normalized_y, trip_region, cmap=cmap_cyan)
            axes31[trip_row_idx,col_idx].contour(geom[0]['x'][arg_plot:, :], normalized_y[arg_plot:, :], y_plus[arg_plot:, :], levels=[5], colors='#00ff00', linewidths=1, linestyles='--')
            axes31[trip_row_idx,col_idx].text(xtrip, 0.75, '$\\hat{x}_{trip} = $' + f"{xtrip:.2f}", fontsize=10, color='white')
            axes31[trip_row_idx,col_idx].text(xtrip+0.028, 0.15, '$y^+=5$', fontsize=10, color='#00ff00')
            axes31[trip_row_idx,col_idx].set_xlim(xtrip-0.005, xtrip+0.035)
            axes31[trip_row_idx,0].set_ylabel('$\\hat{y}/\\delta_{99}$')

        if 'fig_tke_integ' not in locals():
            if comparing == 'trip_position':
                nrows = len(casese)
                ncols = len(triptype_list)
            elif comparing == 'trip_size':
                nrows = len(triptype_list)
                ncols = len(casese)

            fig_tke_integ, axes4 = plt.subplots(2, 1, sharex=True, sharey=False, figsize=(9*cm, 8*cm), squeeze=False)
            axes4[-1,0].set_xlim(0.15, 0.65)
            axes4[-1,0].set_xlabel('$\\hat{x}$')
            axes4[0,0].set_ylim(0.00120, 0.00475)
            axes4[0,0].set_ylabel('$\\int_0^{\\delta_{99}} tke/U_{e}^2 \\ dy / \\delta_{99}$')

            axes4[1,0].set_ylim(0.00275, 1.75e-2)
            axes4[1,0].set_ylabel('$\\int_0^{\\delta_{99}} tke/U_{in}^2 \\ dy / \\delta_{99}$')

            axes4[0,0].ticklabel_format(axis='y', style='sci', scilimits=(0,0))
            axes4[1,0].ticklabel_format(axis='y', style='sci', scilimits=(0,0))

        if ifLEtrip == 1:
            arg_plot = np.argmin(np.abs(geom[0]['x'][:, 0] - (xtrip+dtrip)))
        else:
            arg_plot = 0
        #axes4[0,0].contour(geom[0]['x'][arg_plot:, :], normalized_y[arg_plot:, :], y_plus[arg_plot:, :], levels=[5], colors=color, linewidths=1, linestyles=linestyle)
        axes4[0,0].plot(geom[0]['x'][:, 0], total_normtke/d99, color=color, linestyle=linestyle, label='$\\hat{x}_{trip}= $'+f'{xtrip}')
        axes4[1,0].plot(geom[0]['x'][:, 0],  total_tke/d99, color=color, linestyle=linestyle)

        # stash the integrated TKE / rms curves for the end-of-run diagnostic
        integ_tke_data[trip_key] = {
            'x': geom[0]['x'][:, 0].copy(),
            'Ue': (total_normtke/d99).copy(),
            'Uin': (total_tke/d99).copy(),
            'uu': (total_uu/u_fs[0]/d99).copy(),
            'vv': (total_vv/u_fs[0]/d99).copy(),
            'ww': (total_ww/u_fs[0]/d99).copy(),
            'xtrip': xtrip,
        }



        if 'fig_tke_dist' not in locals():
            if comparing == 'trip_position':
                nrows = len(casese)
                ncols = len(triptype_list)
            elif comparing == 'trip_size':
                nrows = len(triptype_list)
                ncols = len(casese)

            fig_tke_dist, axes5 = plt.subplots(1, 3, sharex=True, figsize=(18*cm, 6*cm), squeeze=False)
            axes5[-1,0].set_xlim(0.2, 0.65)
            axes5[0,0].set_xlabel('$\\hat{x}$')
            axes5[0,1].set_xlabel('$\\hat{x}$')
            axes5[0,2].set_xlabel('$\\hat{x}$')

            axes5[0,0].set_ylim(0.0, 0.16)
            axes5[0,0].set_ylabel('$\\int u^{\\prime}_{rms}/U_{in}\\  dy / \\delta_{99}$')
            axes5[0,1].set_ylim(0.0, 0.05)
            axes5[0,1].set_ylabel('$\\int v^{\\prime}_{rms}/U_{in}\\  dy / \\delta_{99}$')
            axes5[0,2].set_ylim(0.0, 0.05)
            axes5[0,2].set_ylabel('$\\int w^{\\prime}_{rms}/U_{in}\\  dy / \\delta_{99}$')
        
        axes5[0,0].plot(geom[0]['x'][:, 0],  total_uu/u_fs[0]/d99, color=color, linestyle=linestyle)
        axes5[0,1].plot(geom[0]['x'][:, 0],  total_vv/u_fs[0]/d99, color=color, linestyle=linestyle)
        axes5[0,2].plot(geom[0]['x'][:, 0],  total_ww/u_fs[0]/d99, color=color, linestyle=linestyle)

        if 'fig_turb_production_dist' not in locals():
            if comparing == 'trip_position':
                nrows = len(casese)
                ncols = len(triptype_list)
            elif comparing == 'trip_size':
                nrows = len(triptype_list)
                ncols = len(casese)

            fig_turb_production_dist, axes6 = plt.subplots(5, 1, sharex=True, figsize=(9*cm, 20*cm), squeeze=False)
            axes6[-1,0].set_xlim(0.2, 0.65)
            axes6[-1,0].set_xlabel('$\\hat{x}$')
            axes6[0,0].set_ylabel('turb1') 
            axes6[1,0].set_ylabel('turb2')
            axes6[2,0].set_ylabel('turb3')
            axes6[3,0].set_ylabel('turb4')
            axes6[4,0].set_ylabel('turb5')
            axes6[0,0].ticklabel_format(axis='y', style='sci', scilimits=(0,0))
            axes6[1,0].ticklabel_format(axis='y', style='sci', scilimits=(0,0))
            axes6[2,0].ticklabel_format(axis='y', style='sci', scilimits=(0,0))
            axes6[3,0].ticklabel_format(axis='y', style='sci', scilimits=(0,0))
            axes6[4,0].ticklabel_format(axis='y', style='sci', scilimits=(0,0))
            axes6[0,0].set_ylim(0, 2.75e5)
            axes6[1,0].set_ylim(-1.0e1, 0.65e1)
            axes6[2,0].set_ylim(-1.5, 0.9)
            axes6[3,0].set_ylim(-1.2e4, 5.0e4)
            axes6[4,0].set_ylim(-1.75e3, 0.275e3)

            


        axes6[0,0].plot(geom[0]['x'][:, 0],  massavg_turb1, color=color, linestyle=linestyle, label='ruv(dudy+dvdx)')
        axes6[1,0].plot(geom[0]['x'][:, 0],  massavg_turb2, color=color, linestyle=linestyle, label='rvw*dwdy')
        axes6[2,0].plot(geom[0]['x'][:, 0],  massavg_turb3, color=color, linestyle=linestyle, label='ruw*dwdx')
        axes6[3,0].plot(geom[0]['x'][:, 0],  massavg_turb4, color=color, linestyle=linestyle, label='ruu*dudx')
        axes6[4,0].plot(geom[0]['x'][:, 0],  massavg_turb5, color=color, linestyle=linestyle, label='rvv*dvdy')

        if 'fig_BL_diffusing' not in locals():
            fig_BL_diffusing, axes7 = plt.subplots(2, 1, sharex=True, figsize=(9*cm, 8*cm), squeeze=False)
            axes7[0,0].set_xlabel('$\\hat{x}$')
            axes7[1,0].set_xlabel('$\\hat{x}$')
            axes7[0,0].set_ylabel('$y/\\delta_{99}$')
            axes7[1,0].set_ylabel('$\\int_0^{\\delta_{99}} tke/U_{e}^2 \\ dy / \\delta_{99}$')
            axes7[0,0].set_xlim(0.55, 0.95)
            axes7[0,0].set_ylim(0, 0.2)
            #axes7[1,0].set_ylim(0, 0.012)
            axes7[1,0].ticklabel_format(axis='y', style='sci', scilimits=(0,0))

        

        axes7[0,0].contour(geom[0]['x'][arg_plot:, :], normalized_y[arg_plot:, :], y_plus[arg_plot:, :], levels=[5], colors=color, linewidths=1, linestyles=linestyle)
        axes7[1,0].plot(geom[0]['x'][:, 0],  total_normtke/d99, color=color, linestyle=linestyle, label='$\\hat{x}_{trip}= $'+f'{xtrip}')

        # Mis and K for the untripped case only (same freestream for all cases)
        if ifLEtrip == 0 and 'fig_Mis_K' not in locals():
            fig_Mis_K, axes8 = plt.subplots(2, 1, sharex=True, figsize=(9*cm, 8*cm), squeeze=False)

            axes8[0,0].plot(geom[0]['x'][:, 0], Mis, color='k', linestyle='-')
            axes8[0,0].set_ylabel('$M_{is}$')
            axes8[0,0].set_ylim(0, 0.6)

            axes8[1,0].plot(geom[0]['x'][:, 0], kparam, color='k', linestyle='-')
            axes8[1,0].axhline(0, color='k', linestyle='--', linewidth=0.6)
            axes8[1,0].set_ylabel('$K = \\nu U_{e}^{-2} \\, \\mathrm{d}U_{e}/\\mathrm{d}x$')
            axes8[1,0].set_xlabel('$\\hat{x}$')
            axes8[1,0].ticklabel_format(axis='y', style='sci', scilimits=(0,0))

            axes8[0,0].set_xlim(0, 1)

fig_BL.tight_layout(pad=0.5)
#leg1 = axes1[0, 1].legend(loc='upper left', fontsize=10, framealpha=0.75, frameon=True, facecolor='white')
#leg1.set_zorder(1000)

fig_tke.tight_layout(pad=0.5)
cbar2 = fig_tke.colorbar(mesh2, ax=axes2, orientation='vertical', label='$tke/U_{e}^2$')
cbar2.formatter.set_powerlimits((0, 0))

if 'fig_tke_trip' in locals():
    fig_tke_trip.tight_layout(pad=0.5)
    cbar3 = fig_tke_trip.colorbar(mesh3, ax=axes3, orientation='vertical', label='$tke/U_{e}^2$')
    cbar3.formatter.set_powerlimits((0, 0))

if 'fig_tke_prod' in locals():
    fig_tke_prod.tight_layout(pad=0.5)
    cbar31 = fig_tke_prod.colorbar(mesh31, ax=axes31, orientation='vertical', label='$P d99/U_{e}^3$')
    cbar31.formatter.set_powerlimits((0, 0))

fig_tke_integ.tight_layout(pad=0.5)
#leg4 = axes4[0, 0].legend(loc='upper left', fontsize=10, framealpha=0.75, frameon=True, facecolor='white', ncols=2)
#leg4.set_zorder(1000)

fig_tke_dist.tight_layout(pad=0.5)

fig_turb_production_dist.tight_layout(pad=0.5)

fig_BL_diffusing.tight_layout(pad=0.5)

if 'fig_Mis_K' in locals():
    fig_Mis_K.tight_layout(pad=0.5)



if 1 == 1:
    fig_BL.savefig(f'figures/fig_BL.svg', format="svg", bbox_inches='tight')
    fig_tke_integ.savefig(f'figures/fig_tke_integ_midtrip.svg', format="svg", bbox_inches='tight')
    fig_tke_dist.savefig(f'figures/fig_tke_dist.svg', format="svg", bbox_inches='tight')
    fig_BL_diffusing.savefig(f'figures/fig_BL_diffusing.svg', format="svg", bbox_inches='tight')
    if 'fig_Mis_K' in locals():
        fig_Mis_K.savefig(f'figures/fig_Mis_K.svg', format="svg", bbox_inches='tight')

    
    fig_tke.savefig(f'figures/fig_tke.png', format="png", bbox_inches='tight', dpi=500)
    if 'fig_tke_trip' in locals():
        fig_tke_trip.savefig(f'figures/fig_tke_trip.png', format="png", bbox_inches='tight', dpi=500)
    if 'fig_tke_prod' in locals():
        fig_tke_prod.savefig(f'figures/fig_tke_prod.png', format="png", bbox_inches='tight', dpi=500)

# ============================================================================
# DIAGNOSTIC: integrated TKE of each tripped case relative to the no-trip case
# ============================================================================

x_diag = 0.6

if 'none' not in integ_tke_data:
    print("\n[integ TKE diagnostic] skipped: 'none' not in selected_positions")
elif len(integ_tke_data) < 2:
    print("\n[integ TKE diagnostic] skipped: no tripped case to compare against")
else:
    base = integ_tke_data['none']

    quantities = [('Ue', 'tke/U_e^2'), ('Uin', 'tke/U_in^2'),
                  ('uu', "u'_rms"), ('vv', "v'_rms"), ('ww', "w'_rms")]

    width = 14 + 12 * len(quantities)
    print('\n' + '=' * width)
    print(f'INTEGRATED TKE / RMS vs NO-TRIP CASE at x_hat = {x_diag}')
    print(f'% diff = 100*(trip - notrip)/notrip   triptype: {triptype_list}')
    print('=' * width)
    print(f"{'trip':>6} {'x_trip':>7}" + ''.join(f'{lab:>12}' for _, lab in quantities))

    for key, data in integ_tke_data.items():
        if key == 'none':
            continue
        pcts = []
        for norm, _ in quantities:
            # interpolate onto x_diag in case it falls between grid points
            v_trip = np.interp(x_diag, data['x'], data[norm])
            v_base = np.interp(x_diag, base['x'], base[norm])
            pcts.append(100.0 * (v_trip - v_base) / v_base)

        xtrip_str = f"{data['xtrip']:.2f}" if not isinstance(data['xtrip'], str) else data['xtrip']
        print(f"{key:>6} {xtrip_str:>7}" + ''.join(f'{p:>12.2f}' for p in pcts))

    print('=' * width + '\n')

plt.show()