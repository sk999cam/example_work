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

cm = set_mpl_params(0.5, grid_on = False)
plt.rcParams["figure.figsize"] = (25, 25)

#casename = '/mnt/Tank/param_study_lr/APG_medtsmalltrip_sameRe'
casename = '/mnt/Tank/blade_test_param_study/type2_sweep/blade_xtrip02_Mpeak05_xpeak06_ReL278_Mte040_halftrip'  # Change this to your case name
name = casename.rsplit('/', 1)[-1]

# Define the input file path
input_file = f"{casename}/{name}_case_mean_data.pkl"
#print(f"Loading data from: {input_file}")

with open(input_file, "rb") as f:
    case_mean_data = pickle.load(f)

prop2d = case_mean_data['prop']
geom2d = case_mean_data['geom']
bcs = case_mean_data['bcs']
trip = case_mean_data['trip']
total_time = case_mean_data['total_time']

#print(prop2d[0].keys())

#deal with bcs
nu_inlet = bcs['nu_inlet']
mu_inlet = bcs['mu_inlet']
ro_inlet = bcs['ro_inlet']


xpos = np.linspace(0.1,0.95,100)

ni,nj = np.shape(prop2d[0]['u'])

n_bl = np.argmin(np.abs(geom2d[0]['y'][0,:]-0.02))


prop2d_bl = {}
prop2d_bl[0] = {}
prop2d_bl[0]['Dsi'] = prop2d[0]['Dsi'][:,0:n_bl]
prop2d_bl[0]['dissT'] = prop2d[0]['dissT'][:,0:n_bl]
prop2d_bl[0]['area'] = prop2d[0]['area'][:,0:n_bl-1]
#prop2d_bl[0]['Ds_thermal'] = prop2d[0]['Ds_thermal'][:,0:n_bl]
#prop2d_bl[0]['Ds_eps'] = prop2d[0]['Ds_eps'][:,0:n_bl]

geom2d_bl = {}
geom2d_bl[0] = {}
geom2d_bl[0]['x'] = geom2d[0]['x'][:,0:n_bl]
geom2d_bl[0]['y'] = geom2d[0]['y'][:,0:n_bl]

#for hemispheres
if 1==1:
    irrev_entropy_flux  = sumvolx(prop2d_bl,geom2d_bl,'Dsi',xpos)
    resolved_diss = sumvolx(prop2d_bl,geom2d_bl,'dissT',xpos)

    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(10, 8))

    ax1.plot(xpos, irrev_entropy_flux, '-r.')
    ax1.plot(xpos, resolved_diss, '-k.')
    ax1.set_ylabel('$ \int_V f dV $')
    ax1.legend(['Total irreversible $Ds_{irrev}/Dt$', 'Resolved $\phi/T$'])

    ax2.plot(xpos, resolved_diss * 100 / irrev_entropy_flux, '-b.')
    ax2.set_ylabel('Resolved / Total (%)')
    ax2.set_xlabel('x')
    #ax2.set_ylim((0, 15))

    plt.tight_layout()
    fig.savefig('figures/entropy_resolution.png', dpi=200, bbox_inches='tight')
    plt.show()

    fig2, ax_res = plt.subplots(1, 1, figsize=(7.5, 1.5))
    pcm = ax_res.pcolormesh(geom2d[0]['x'], geom2d[0]['y'],
                            prop2d[0]['res'], vmin=0, vmax=2, cmap='hot_r')
    ax_res.set_xlabel('$\\hat{x}$')
    ax_res.set_ylabel('$\\hat{y}$')
    ax_res.set_ylim(0, 0.02)
    cbar = fig2.colorbar(pcm, ax=ax_res, orientation='vertical', pad=0.02)
    cbar.set_label('$\Delta/\eta$')

    plt.tight_layout()
    fig2.savefig('figures/res_kolmogorov.png', dpi=200, bbox_inches='tight')
    plt.show()

#for fimcooled cases
if 1==0:
    lhs   = slicex(prop2d_bl, geom2d_bl, 'Dsi',        xpos)
    rhs   = (slicex(prop2d_bl, geom2d_bl, 'dissT',      xpos) +
            slicex(prop2d_bl, geom2d_bl, 'Ds_thermal', xpos))

    closure = lhs / rhs

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

    # --- top panel: entropy closure ---
    lhs     = slicex(prop2d_bl, geom2d_bl, 'Dsi',        xpos)
    rhs     = (slicex(prop2d_bl, geom2d_bl, 'dissT',      xpos) +
            slicex(prop2d_bl, geom2d_bl, 'Ds_thermal', xpos))
    closure = lhs / rhs

    ax1.plot(xpos, closure, '-g.')
    ax1.axhline(1.0, color='k', linestyle='--', linewidth=0.8)
    ax1.fill_between(xpos, 0.95, 1.05, alpha=0.15, color='k', label='$\pm$5% band')
    ax1.set_ylabel('Entropy closure\n$\\nabla\\cdot(\\rho u s)$ / $(\\Phi/T + \\kappa|\\nabla T|^2/T^2)$')
    ax1.set_ylim(-1.0, 1.5)
    ax1.legend()
    ax1.set_xlim(xpos[0], xpos[-1])

    # --- bottom panel: Kolmogorov map ---
    pcm = ax2.pcolormesh(geom2d[0]['x'], geom2d[0]['y'],
                        prop2d[0]['res'], vmin=0, vmax=5, cmap='hot_r')
    ax2.set_ylabel('y')
    ax2.set_xlabel('x')
    ax2.set_xlim(xpos[0], xpos[-1])
    cbar = fig.colorbar(pcm, ax=ax2, orientation='horizontal', pad=0.35, fraction=0.046)
    cbar.set_label('$\Delta/\eta$')

    plt.tight_layout()
    plt.show()



# ── Wall quantities ──────────────────────────────────────────────────────────
# Wall-normal velocity gradient: dU/dy at j=0 using one-sided finite difference
U   = prop2d[0]['u']          # shape (ni, nj)
y   = geom2d[0]['y']          # shape (ni, nj)
x   = geom2d[0]['x']          # shape (ni, nj)
print(f"mean y[j=1]: {np.mean(y[:, 1]):.6e}")

# First cell height (wall-normal)
dy1 = y[:, 1] - y[:, 0]      # shape (ni,)

# Wall shear: mu * dU/dy|wall  (one-sided, first order)
# If you have mu as a 2D field use prop2d[0]['mu'][:,0], else use mu_inlet
mu_wall = prop2d[0]['mu'][:, 0]   # shape (ni,)  — swap for mu_inlet if not stored
ro_wall = prop2d[0]['ro'][:, 0]   # shape (ni,)

dUdy_wall = U[:, 1] / dy1         # dU/dy ≈ (U_j1 - U_wall=0) / dy1

tau_w  = mu_wall * dUdy_wall      # wall shear stress, shape (ni,)
u_tau  = np.sqrt(np.abs(tau_w) / ro_wall)   # friction velocity, shape (ni,)

nu_wall = mu_wall / ro_wall       # kinematic viscosity at wall

# ── y⁺ : first cell wall-normal distance in viscous units ───────────────────
# Use cell centre = dy1/2 (or dy1 for cell-face convention — check your mesh)
y_plus = (dy1 / 2.0) * u_tau / nu_wall      # shape (ni,)
print(y_plus)

# ── x⁺ : streamwise grid spacing in viscous units ───────────────────────────
# Spacing between wall nodes in x
dx = np.diff(x[:, 0])                        # shape (ni-1,)
# Interpolate u_tau and nu to cell-face midpoints for consistency
u_tau_mid  = 0.5 * (u_tau[:-1]  + u_tau[1:])
nu_wall_mid = 0.5 * (nu_wall[:-1] + nu_wall[1:])

x_plus = dx * u_tau_mid / nu_wall_mid        # shape (ni-1,)
x_mid  = 0.5 * (x[:-1, 0] + x[1:, 0])      # x-coords for plotting

# ── z⁺ : spanwise spacing in viscous units ──────────────────────────────────
# span is 1D; dz is uniform if equispaced
#import span properties
span = pd.read_csv('{}/span_1.txt'.format(casename), header=None, delim_whitespace=True)
span = np.array(span.iloc[:,0])

nk = len(span)
dz = np.mean(np.diff(span))                  # scalar (or np.diff(span) if non-uniform)

# z⁺ varies with x since u_tau varies — gives a profile
z_plus = dz * u_tau / nu_wall               # shape (ni,)

# ── Plot ─────────────────────────────────────────────────────────────────────
x_wall = x[:, 0]   # x-coordinates at wall nodes

fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 10))

axes[0].plot(x_wall, y_plus, '-k')
axes[0].set_ylabel(r'$y^+$')
axes[0].axhline(1.0, color='r', ls='--', lw=0.8, label=r'$y^+=1$')
axes[0].legend()

axes[1].plot(x_mid, x_plus, '-b')
axes[1].set_ylabel(r'$x^+$')

axes[2].plot(x_wall, z_plus, '-g')
axes[2].set_ylabel(r'$z^+$')
axes[2].set_xlabel(r'$x$')

for ax in axes:
    ax.grid(True, alpha=0.3)

plt.suptitle(name, fontsize=10)
plt.tight_layout()
plt.show()

print(f"y+ : mean={np.nanmean(y_plus):.2f},  max={np.nanmax(y_plus):.2f}")
print(f"x+ : mean={np.nanmean(x_plus):.2f},  max={np.nanmax(x_plus):.2f}")
print(f"z+ : mean={np.nanmean(z_plus):.2f},  max={np.nanmax(z_plus):.2f}")