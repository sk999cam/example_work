import numpy as np
from functions import *
import matplotlib.pyplot as plt
import os
import fnmatch
from scipy.interpolate import interp1d
from matplotlib.ticker import ScalarFormatter
from tqdm import tqdm  # Import tqdm for progress bar
import pickle


cm = set_mpl_params(0.5)

## Gas properties ##
gam = 1.4 #specific heat ratio
cp = 1005 #specific heat capacity
cv = cp / gam #specific heat capacity at constant volume    
rgas = cp - cv #gas constant


## Flow inlet b.c. ##
Toin = 300.0 #inlet stagnation temperature
poin = 0.8*1.0e5 #inlet stagnation pressure
Min = 0.25 #inlet mach number
pin = poin * (1 + 0.5 * (gam - 1) * Min ** 2) ** (-gam / (gam - 1))
Tin = Toin * ((pin / poin) ** ((gam - 1) / gam))
vin = np.sqrt((Toin - Tin) * 2 * cp)
roin = pin / (rgas * Tin)
alpha = 0.0 # inlet angle
roin = pin / (rgas * Tin)
rooin = poin / (rgas * Toin)

#########
sf= 1   #
#########



type_case = 2

if type_case == 1:
    #Type 1 cases
    xstart_lis = [0.1, 0.1, 0.1]
    xpeak_lis = [0.5535, 0.6, 0.6475]
    xend_lis = [1.0, 1.0, 1.0]

    Mstart_lis = [Min, Min, Min]
    Mpeak_lis = [0.5334375, 0.5, 0.478125]
    Mend_lis = [0.40, 0.40, 0.40]
    xtrip_lis = [0.2, 0.2, 0.2]

    mu_ref_lis = [0.25e-3, 0.25e-3,0.25e-3]

    cases = []

elif type_case ==2:
    #Type 2 cases
    xstart_lis = [0.1, 0.1, 0.1]
    xpeak_lis = [0.6, 0.6, 0.6]
    xend_lis = [1.0, 1.0, 1.0]

    Mstart_lis = [Min, Min, Min]
    Mpeak_lis = [0.5, 0.5, 0.5]
    Mend_lis = [0.40, 0.40, 0.40]
    xtrip_lis = [0.2, 0.3, 0.45]

    mu_ref_lis = [0.25e-3, 0.25e-3,0.25e-3]
    #cases = ['blade_test_param_study/type2_sweep/blade_xtrip02_Mpeak05_xpeak06_ReL278_Mte040_thirdtrip', 'blade_test_param_study/type2_sweep/blade_xtrip03_Mpeak05_xpeak06_ReL278_Mte040_thirdtrip', 'blade_test_param_study/type2_sweep/blade_xtrip045_Mpeak05_xpeak06_ReL278_Mte040_thirdtrip']
    cases=[]

elif type_case ==3:
    #Type 3 cases
    xstart_lis = [0.1, 0.1, 0.1]
    xpeak_lis = [0.525, 0.6, 0.675]
    xend_lis = [1.0, 1.0, 1.0]

    Mstart_lis = [Min, Min, Min]
    Mpeak_lis = [0.4625, 0.5, 0.5375]
    Mend_lis = [0.40, 0.40, 0.40]
    xtrip_lis = [0.2, 0.2, 0.2]

    mu_ref_lis = [0.25e-3, 0.25e-3,0.25e-3] 

    cases = []

elif type_case == 'ReL':
    #Type 3 cases
    xstart_lis = [0.1, 0.1, 0.1]
    xpeak_lis = [0.6, 0.6, 0.6]
    xend_lis = [1.0, 1.0, 1.0]

    Mstart_lis = [Min, Min, Min]
    Mpeak_lis = [0.5, 0.5, 0.5]
    Mend_lis = [0.40, 0.40, 0.40]
    xtrip_lis = [0.2, 0.2, 0.2]


    mu_ref_lis = [0.25e-3, (0.25e-3)*0.75,(0.25e-3)*0.5]  #17.97e-6 #reference viscosity
    cases=[]

if 0 == 1:
    #No trip cases
    xstart_lis.append(0.1)
    xpeak_lis.append(0.6)
    xend_lis.append(1.0)

    Mstart_lis.append(Min)
    Mpeak_lis.append(0.5)
    Mend_lis.append(0.40)
    xtrip_lis.append(0)


    mu_ref_lis.append(0.25e-3)  #17.97e-6 #reference viscosity
    cases.append('blade_test_param_study/blade_xtripnone_Mpeak05_xpeak06_ReL278_Mte040')



colours = ['b', 'r', 'g', 'orange']
ReL_in_lis = []

for cinx,var in enumerate(xtrip_lis):


    #realised flow profile
    if cases:
        print(f'Processing case: {cases[cinx]}')
        casename = f'/mnt/Tank/{cases[cinx]}'
        mean2_list = []
        for filename in os.listdir(casename):
            if fnmatch.fnmatch(filename, 'mean2_1_*'):
                try:
                    mean2_list.append(int(filename[8:]))
                except ValueError:
                    pass

        nmean = np.array(sorted(mean2_list))



        prop, geom, _ = read_2d_mean(casename, [nmean[-1], nmean[-1]])
        #print(prop[0].keys())
        bcs = find_bconds(prop, geom)
        nu_inlet = bcs['nu_inlet']
        mu_inlet = bcs['mu_inlet']
        ro_inlet = bcs['ro_inlet']

        # define freestream velocity
        yd_fs = 0.02
        u_fs = []
        y_fs = []
        M_fs = []

        for i, x in enumerate(geom[0]['x'][:, 0]):
            idx_closest = np.argmin(np.abs(geom[0]['y'][i, :] - yd_fs))

            if geom[0]['y'][i, idx_closest] > yd_fs and idx_closest > 0:
                y1, y2 = geom[0]['y'][i, idx_closest - 1], geom[0]['y'][i, idx_closest]
                u1, u2 = prop[0]['u'][i, idx_closest - 1], prop[0]['u'][i, idx_closest]
                M1, M2 = prop[0]['mach'][i, idx_closest - 1], prop[0]['mach'][i, idx_closest]
            else:
                y1, y2 = geom[0]['y'][i, idx_closest], geom[0]['y'][i, idx_closest + 1]
                u1, u2 = prop[0]['u'][i, idx_closest], prop[0]['u'][i, idx_closest + 1]
                M1, M2 = prop[0]['mach'][i, idx_closest], prop[0]['mach'][i, idx_closest + 1]

            u_fs.append(u1 + (yd_fs - y1) * (u2 - u1) / (y2 - y1))
            M_fs.append(M1 + (yd_fs - y1) * (M2 - M1) / (y2 - y1))
            y_fs.append(yd_fs)

        u_fs = np.array(u_fs)
        M_fs = np.array(M_fs)

        # Acceleration parameter calculation
        dudx = np.gradient(u_fs, geom[0]['x'][:, 0])
        kparam_real = nu_inlet * ((u_fs) ** (-2)) * dudx



    #idealised flow profile
    xstart = xstart_lis[cinx]
    xpeaks = xpeak_lis[cinx]
    xpeake = xpeaks
    xend = xend_lis[cinx]

    Mstart = Mstart_lis[cinx]
    Mpeak = Mpeak_lis[cinx]
    Mend = Mend_lis[cinx]
    xtrip = var

    mu_ref = mu_ref_lis[cinx] #reference viscosity

    Retheta_inlet = 100
    Rex_inlet = (Retheta_inlet/0.664)**2
    x_inlet_ideal = Rex_inlet*mu_ref/(roin*vin)
    d99_inlet = 5*(x_inlet_ideal)/(np.sqrt(Rex_inlet))
    d99_trip = (1/3)*d99_inlet #d99 at x/d = 0.2, 0.4, 0.7: 0.009041131393149788 0.00913640110553163 0.008070133298036642
    theta_inlet = Retheta_inlet*mu_ref/(roin*vin)
    Rex_trip = 'none'
    x_trip_ideal = 'none'
    x_offset = 'none'


    x_arr = np.linspace(0,1,1000) #set x array


    gm1 = gam - 1.0
    R_gas = cp*(1-(1/gam))

    if (colours[cinx] == 'b') and (1==0):
        Mgrad = (Mpeak - Mstart)/(xpeaks - xstart)

        xpeak_new = 0.675
        xpeaks = xpeake = xpeak_new

        Mpeak = Mstart + Mgrad*(xpeak_new - xstart)
    elif (colours[cinx] == 'r') and (1==0):
        Mgrad = (Mpeak - Mstart)/(xpeaks - xstart)

        xpeak_new = 0.525
        xpeaks = xpeake = xpeak_new

        Mpeak = Mstart + Mgrad*(xpeak_new - xstart)


    ReL_in = roin*vin*(xend-xstart) /mu_ref
    ReL_in_lis.append(ReL_in)

    M_arr = np.zeros_like(x_arr)
    vel_arr = np.zeros_like(x_arr)
    p_arr = np.zeros_like(x_arr)
    ro_arr = np.zeros_like(x_arr)

    #set the free stream conditions
    for x in x_arr:
        
        if x < xstart:
            u = vin

            M = Mstart
            p = poin*(1+0.5*gm1*M**2)**(-gam/gm1)

            M_arr[x_arr == x] = M
            vel_arr[x_arr == x] = u
            p_arr[x_arr == x] = p
            ro_arr[x_arr == x] = rooin*(1+0.5*gm1*M**2)**(-1/gm1)

        elif xstart <= x < xpeaks:

            M = Mstart + (Mpeak - Mstart)*((x - xstart)/(xpeaks - xstart))#np.sqrt((vstarsq)/(gm1*(1-0.5*vstarsq)))
            u = np.sqrt(gm1)*M*((1+gm1/2 * M**2)**(-0.5))*np.sqrt(cp*Toin)

            p = poin*(1+0.5*gm1*M**2)**(-gam/gm1)

            M_arr[x_arr == x] = M
            vel_arr[x_arr == x] = u
            p_arr[x_arr == x] = p
            ro_arr[x_arr == x] = rooin*(1+0.5*gm1*M**2)**(-1/gm1)

        elif xpeaks <= x < xpeake:

            M = Mpeak#Mstart + (Mpeak - Mstart)*((x - xstart)/(xpeak - xstart))#np.sqrt((vstarsq)/(gm1*(1-0.5*vstarsq)))
            u = np.sqrt(gm1)*M*((1+gm1/2 * M**2)**(-0.5))*np.sqrt(cp*Toin)

            p = poin*(1+0.5*gm1*M**2)**(-gam/gm1)

            M_arr[x_arr == x] = M
            vel_arr[x_arr == x] = u
            p_arr[x_arr == x] = p
            ro_arr[x_arr == x] = rooin*(1+0.5*gm1*M**2)**(-1/gm1)
        
        elif xpeake <= x <= xend:
            M = Mpeak + (Mend - Mpeak)*((x - xpeake)/(xend - xpeake))
            u = np.sqrt(gm1)*M*((1+gm1/2 * M**2)**(-0.5))*np.sqrt(cp*Toin)
            
            p = poin * (1 + 0.5 * gm1 * M ** 2) ** (-gam / gm1)

            M_arr[x_arr == x] = M
            vel_arr[x_arr == x] = u
            p_arr[x_arr == x] = p
            ro_arr[x_arr == x] = rooin*(1+0.5*gm1*M**2)**(-1/gm1)
    #calculate kparam regularly
    nu_arr = mu_ref/ro_arr
    dudx = np.gradient(vel_arr, x_arr)#np.diff(vel_arr) / np.diff(x_arr)
    kparam = nu_arr * ((vel_arr) ** (-2)) * dudx

    #calculate kparam Chris's way
    LSS = xend-xstart
    ReL_in = roin*vin*LSS /mu_ref

    U_ULE = vel_arr / vin
    ro_roLE = ro_arr / roin

    L_LSS = (x_arr - xstart)/LSS
    dUdL = np.gradient(U_ULE, L_LSS)
    kparam_chris = ReL_in**(-1) * U_ULE**(-2)* ro_roLE**(-1)* dUdL

    #integ_kparam values

    arg_xstart = np.argmin(np.abs(x_arr - xstart))
    arg_xend = np.argmin(np.abs(x_arr - xpeake))
    arg_trip = np.argmin(np.abs(x_arr - xtrip))

    x_arr_accel = x_arr[arg_xstart:arg_xend]
    kparam_accel = kparam[arg_xstart:arg_xend]
    integ_kparam = np.zeros_like(x_arr_accel)
    avg_kparam = np.zeros_like(x_arr_accel)

    Klim = 0e-6
    m=100
    for i in range(0, len(x_arr_accel)):
        #integral K
        arg_lim = np.argmin(np.abs(kparam_accel - Klim))
        integ_kparam[i] = np.trapz(kparam_accel[i:arg_lim], x_arr_accel[i:arg_lim])#/(x_arr_accel[arg_lim]-x_arr_accel[i])
        #average over m hole diameters
        arg_avg_lim = np.argmin(np.abs(x_arr_accel - (x_arr_accel[i] + m*2*d99_trip)))
        avg_kparam[i] = np.mean(kparam_accel[i:arg_avg_lim])


    #plotting
    if cinx==0:
        fig, axs = plt.subplots(5, 2, sharex=True, figsize=(10, 8))
        fig1, axs1 = plt.subplots(2, 1, sharex=True, figsize=(9.5*cm, 10*cm))
        

    axs[0,0].plot([0,xstart,xpeaks,xpeake,xend],[Min,Mstart,Mpeak,Mpeak,Mend], color=colours[cinx])
    
    axs[1,0].plot(x_arr, vel_arr, label='Velocity', color=colours[cinx])

    axs[2,0].plot(x_arr, kparam, color=colours[cinx])
    axs[2,0].plot(x_arr, kparam_chris, linestyle='--', color=colours[cinx])
    axs[2,0].axvline(xtrip, color='gray', linestyle='--', linewidth=0.8)
    
    axs[3,0].plot(x_arr_accel, integ_kparam, color=colours[cinx])
    axs[3,0].axvline(xtrip, color='gray', linestyle='--', linewidth=0.8)

    axs[4,0].plot(x_arr_accel, avg_kparam, color=colours[cinx])

    axs[0,1].plot(x_arr, dudx, color=colours[cinx])
    axs[1,1].plot(x_arr, nu_arr/vel_arr**2, color=colours[cinx])

    axs[2,1].plot(x_arr, U_ULE**(-2), color=colours[cinx])
    axs[3,1].plot(x_arr, ro_roLE**(-1), color=colours[cinx])
    axs[4,1].plot(x_arr, dUdL, color=colours[cinx])

    print(f'----------colour = {colours[cinx]}-----------')
    print(f'xstart = {xstart}, xpeak = {xpeaks}, xend = {xend}')
    print(f'Mstart = {Mstart}, Mpeak = {Mpeak}, Mend = {Mend}')
    print(f'Kej = {kparam[arg_trip]} at x = {xtrip}')
    print(f'integ K dx = {integ_kparam[np.argmin(np.abs(x_arr_accel - xtrip))]} at x = {xtrip}')
    print(f'ReL_LE = {ReL_in}')
    print('')

    if xtrip == 0:
        xtrip = 'none'

    axs1[0].plot(x_arr, M_arr/M_arr[-1], color='k')
    axs1[1].plot(x_arr, kparam, color='k')
    if cases:
        axs1[0].plot(geom[0]['x'][:,0], M_fs/M_fs[-1], color=colours[cinx], alpha=0.75, label='$\\hat{x}_{trip}$ =' + f' {xtrip}')
        axs1[1].plot(geom[0]['x'][:,0], kparam_real, color=colours[cinx], alpha=0.75, label='$\\hat{x}_{trip}$ =' + f' {xtrip}')
    #axs1[0].axvline(xtrip, color=colours[cinx], linestyle='--', linewidth=0.8)
    #axs1[1].axvline(xtrip, color=colours[cinx], linestyle='--', linewidth=0.8)

    if type(xtrip) == float:
        axs1[0].scatter(xtrip, M_arr[arg_trip]/M_arr[-1], color=colours[cinx])
        axs1[1].scatter(xtrip, kparam[arg_trip], color=colours[cinx])

#fig.suptitle("$Re_{LE}$ = " + f"{np.round(ReL_in_lis[0],0)}" + f"  {np.round(ReL_in_lis[1],0)}" + f"  {np.round(ReL_in_lis[2],0)}")

axs[0,0].set_ylabel('M')
axs[1,0].set_ylabel('$U_\infty$')
axs[2,0].set_ylabel('K')
axs[3,0].set_ylabel('$\\int K dx$')
axs[4,0].set_ylabel('$\\overline{K}$')

axs[0,1].set_ylabel('$dU/dx$')
axs[1,1].set_ylabel('$\\nu/U_\infty^2$')
axs[2,1].set_ylabel('$(U_\infty/U_{LE})^{-2}$')
axs[3,1].set_ylabel('$(\\rho_\infty/\\rho_{LE})^{-1}$')
axs[4,1].set_ylabel('$dU\'/dL\'$')



axs[2,0].axhline(3e-6, color='gray', linestyle='--', linewidth=0.8)
#axs[3,0].axhline(3e-6, color='gray', linestyle='--', linewidth=0.8)
axs[4,0].axhline(3e-6, color='gray', linestyle='--', linewidth=0.8)
axs[2,0].axhline(Klim, color='red', linestyle='--', linewidth=0.8)
axs[-1,0].set_xlabel('x')
axs[-1,1].set_xlabel('x')


axs1[1].legend(loc='upper right')
axs1[0].set_ylabel('$M/M_{TE}$')
axs1[1].set_ylabel('K')
axs1[1].axhline(3e-6, color='k', linestyle='--', linewidth=0.8)

axs1[-1].set_xlabel('$\\hat{x}$')

fig1.tight_layout()
fig1.savefig(f"figures/{type_case}_study.svg", format="svg", bbox_inches='tight')

plt.tight_layout()
plt.show()
#plots
