import numpy as np
import matplotlib.pyplot as plt
import os
from functions import * 
#from inlet_turb.turb_postproc import *
set_mpl_params(1)


# Case name
# Change this to your case name
case_dir = '/mnt/Tank/blade_test_param_study/type2_sweep/blade_xtrip02_Mpeak05_xpeak06_ReL278_Mte040_halftrip'


# Read the grid
blk = read_grid(case_dir)

# Read case properties
case = read_case(case_dir)

#Set properties for turbulence generation
turb = makeTurbGrid(case_dir)  

#Name of grid file to be sampled on (string)
grid_name = 'grid_turb_txt_f'
#Dimensions of grid file: ni,nj,nk (3 integers)
ni = turb['ni']
nj = turb['nj']
nk = turb['nk']
#Smallest grid spacing expected inlet domain (float)
Lmin = turb['lmin']
#Real-space shortest edge of desired turbulence box (float)
box_min = turb['min_distance']
#Real-space longest edge of desired turbulence box (float)
box_max = turb['max_distance']
#Number of Fourier modes (integer)
nmodes=10000
#Kinematic viscosity of the flow (float)
Min = 0.25 #inlet mach number
poin = case['bcs']['Poin']
Toin = case['bcs']['Toin']
gam = case['gas']['gamma']
cp = case['gas']['cp']
rgas = cp - cp/gam
pin = poin * (1 + 0.5 * (gam - 1) * Min ** 2) ** (-gam / (gam - 1))
Tin = Toin * ((pin / poin) ** ((gam - 1) / gam))
vin = np.sqrt((Toin - Tin) * 2 * cp)
alpha = 0.0 # inlet angle
roin = pin / (rgas * Tin)

nu = case['gas']['mu_ref']/roin
#Turbulence intensity (float), inlet velocity (float)
TU = 0.06
vin = case['bcs']['vin']
#Dissipation (float), lengthscale characterising largest eddies (float) --> specify either of those, make the other one -1
e = -1
l_turb =  0.0135#this is the d99 inlet of the BL 0.0065/2
#File path and name to write to (single string, max of 100 characters)
outfile = f'inflow_turb.dat'

u_prime = TU * vin
k_tke = 1.5 * u_prime**2
eps_calc = u_prime**3 / l_turb * 1.5**1.5
eta = (nu**3 / eps_calc)**0.25
ReL = np.sqrt(k_tke) * l_turb / nu

print(f"--- Inlet thermodynamic state ---")
print(f"  Poin:       {poin:.3e} Pa")
print(f"  Toin:       {Toin:.3f} K")
print(f"  pin:        {pin:.3e} Pa")
print(f"  Tin:        {Tin:.3f} K")
print(f"  rho_in:     {roin:.4f} kg/m^3")
print(f"  v_in:       {vin:.3f} m/s")
print(f"  mu_ref:     {case['gas']['mu_ref']:.3e} Pa.s")
print(f"  nu:         {nu:.3e} m^2/s")
print(f"")
print(f"--- Turbulence parameters ---")
print(f"  TU:         {TU}")
print(f"  u' (TU*v):  {u_prime:.4f} m/s")
print(f"  L (l_turb): {l_turb:.6e} m")
print(f"  k (TKE):    {k_tke:.3e} m^2/s^2")
print(f"  epsilon:    {eps_calc:.3e} m^2/s^3")
print(f"")
print(f"--- Derived scales ---")
print(f"  eta (Kolm): {eta:.3e} m")
print(f"  ReL:        {ReL:.1f}")
print(f"  L/eta:      {l_turb/eta:.1f}")
print(f"  dg (Lmin):  {Lmin:.3e} m   -> dg/eta = {Lmin/eta:.2f}")
print(f"  box_min:    {box_min:.3e} m -> box_min/L = {box_min/l_turb:.1f}")
print(f"  box_max:    {box_max:.3e} m -> box_max/L = {box_max/l_turb:.1f}")
i_extent = turb['i_extent']
j_extent = turb['j_extent']
k_extent = turb['k_extent']

print(f"--- Box extents vs L_turb ---")
print(f"  L_turb:                {l_turb:.4e} m")
print(f"  i-extent (streamwise): {i_extent:.4e} m  ->  {i_extent/l_turb:.2f} L_turb")
print(f"  j-extent (pitchwise):  {j_extent:.4e} m  ->  {j_extent/l_turb:.2f} L_turb")
print(f"  k-extent (spanwise):   {k_extent:.4e} m  ->  {k_extent/l_turb:.2f} L_turb")
print(f"  Smallest: {min(i_extent, j_extent, k_extent)/l_turb:.2f} L_turb (need >= 6)")
if box_min/l_turb < 6:
    print(f"  WARNING: box too small for prescribed L_turb")
else:
    print(f"  OK: box can resolve the integral scale")

print(f"")
print(f"--- 3DNS input_cpu.txt values ---")
print(f"  Box generation uses l_turb (integral scale) = {l_turb:.4e} m")
print(f"  But 3DNS's 'lturb' in input_cpu.txt is the STREAMWISE PLANE SPACING.")
print(f"")
dx_box = i_extent / ni
print(f"  i-extent:           {i_extent:.4e} m")
print(f"  ni (planes):        {ni}")
print(f"  dx_box = i/ni:      {dx_box:.4e} m   <-- use this for lturb")
print(f"")
print(f"  Recommended input_cpu.txt inflow turbulence values:")
print(f"    aturb   = 1.0           (full amplitude, scale via TU at generation)")
print(f"    lturb   = {dx_box:.4e}  (plane swap every {dx_box/vin:.2e} s)")
print(f"    ilength = {ni}          (number of planes in the box)")
print(f"")
print(f"  Full file cycle time: {ni*dx_box/vin:.3e} s "
      f"= {ni*dx_box/vin*1000:.2f} ms")
print(f"  Plane swaps per flow-through (assuming axial_chord=1 m): "
      f"{1.0/dx_box:.0f}")

with open(f'inlet_turb/test_turb/turbin_params_grid.txt', 'w', encoding="ascii") as fidturb:
    fidturb.write(f"{grid_name}\n")  # grid file name
    fidturb.write(f"{ni}, {nj}, {nk}\n")  # Block dimensions
    fidturb.write(f"{Lmin}\n")
    fidturb.write(f"{box_min}\n")
    fidturb.write(f"{nmodes}\n")
    fidturb.write(f"{nu}\n")
    fidturb.write(f"{TU}, {vin}\n")
    fidturb.write(f"{e}, {l_turb}\n")
    fidturb.write(f"{outfile}\n")
    fidturb.write(f"{box_max}")
"""
#run the turbInGrid exe
    os.system("module load 24.1")
    os.chdir(output_dir)
    os.system("turbInGrid > out")
    os.chdir("../..")
"""