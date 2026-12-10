import numpy as np
import matplotlib.pyplot as plt
import os
from functions import * 
import subprocess
set_mpl_params(1)



ni=9216
nj=288
nk=576



kernal_size = 72

niproc = int(ni/kernal_size)
njproc = int(nj/kernal_size)
nkproc = int(nk/kernal_size)


ntask = niproc*njproc*nkproc
ntask2d = niproc*njproc
cores_per_node = 144 # Isambard 3 Grace node
nnode = int(np.ceil((ntask)/cores_per_node))
nnode2d = int(np.ceil((ntask2d)/cores_per_node))

# Param Study stuff

K = -2e-6 # accleration parameter 5,4,3,2,0,-2
Kdes = 'APG'
xdstart = 5
ifLEtrip = 0 # 0 = no trip, 1 = trip



# Case name
casename = 'blade_xtrip02_Mpeak05_xpeak06_ReL278_Mte040_halftrip'
output_dir = f'cases/{casename}'

# Create the directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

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



"""
#########################################
########--THE--IMPORTANT--STUFF--########
#########################################
sf = 1
Retheta_trip = 150*sf # Momentum thickness Reynolds number at trip
xtrip = 0.10 # location of trip
mu_ref = (1e-3)/sf #17.97e-6 #reference viscosity



Rex_trip = (Retheta_trip/0.664)**2
x_trip_ideal = Rex_trip*mu_ref/(roin*vin)
x_offset = x_trip_ideal - xtrip

if x_offset < 0:
    print('Error: Trip location too far from leading edge for desired Retheta_trip')
    exit()

x_inlet_ideal = 0 + x_offset
Rex_inlet = roin*vin*x_inlet_ideal/mu_ref

Retheta_inlet = 0.664*np.sqrt(Rex_inlet)
theta_inlet = Retheta_inlet*mu_ref/(roin*vin)

d99_trip = 5*(x_trip_ideal)/(np.sqrt(Rex_trip))
d99_inlet = 5*(x_inlet_ideal)/(np.sqrt(Rex_inlet))


xkstart = xdstart*d99_trip + xtrip



## Flow freesream b.c. ##


#define inlet region and keep at ZPG
xs_in = 0
xe_in = xkstart

#constant K region FPG
xs_K = xkstart
xe_K = 1#xkstart + 0.5*(1-xkstart) # 0.5*(1-xkstart) to keep the K region small

#constant K region APG
xs_APG = xe_K
xe_APG = 1
"""
#################################################
################ BLADE PROFILE ##################
#################################################
# just for the blade case setting Retheta_inlet to 200 from D1
sf= 1
mu_ref = (0.25e-3)*(1) #17.97e-6 #reference viscosity

Retheta_inlet = 100
Rex_inlet = (Retheta_inlet/0.664)**2
x_inlet_ideal = Rex_inlet*mu_ref/(roin*vin)
d99_inlet = 5*(x_inlet_ideal)/(np.sqrt(Rex_inlet))
d99_trip = d99_inlet #d99 at x/d = 0.2, 0.4, 0.7: 0.009041131393149788 0.00913640110553163 0.008070133298036642
theta_inlet = Retheta_inlet*mu_ref/(roin*vin)

Rex_trip = 'none'
x_trip_ideal = 'none'
x_offset = 'none'

xstart, xpeak, xend = 0.1*sf, 0.6*sf, 1.0*sf
Mstart, Mpeak, Mend = Min, 0.5, 0.40

ReL_in = roin*vin*(xend-xstart) /mu_ref
##################################################
############### Trip Details #####################
##################################################

ifLEtrip = 1 # 0 = no trip, 1 = trip
tripMode = 2 # 1 = wire, 2 = hemispere trip first, 21 = hemisphere gap first
xtrip = 0.2*sf # location of trip 0.2, 0.4, 0.7
rtrip = (0.5)*d99_trip # radius of trip

nStepTrip = 1 
maxStepTrip = 1



print(f'Case name: {casename}\n')

print('ReL_in = ', ReL_in)
print('r_trip = ', rtrip)
print('Rex_trip = ', Rex_trip)
print('x_trip_ideal = ', x_trip_ideal)
print('x_offset = ', x_offset)
print('x_inlet_ideal = ', x_inlet_ideal)
print('Rex_inlet = ', Rex_inlet)
print('Retheta_inlet = ', Retheta_inlet)

print('')

print('theta_inlet = ', theta_inlet)
print('d99_inlet = ', d99_inlet)
print('')




######################################

## Set grid Geometry ##
L = 1*sf  #length of domain
H = round_to_sf(10*d99_inlet)  #height of domain inlet
H2 = round_to_sf(0.9*H) #height of domain outlet
span = 12*(rtrip*4) #spanwise extent: 12 trips at a pitch of 4 radii = 24*d99_inlet for rtrip = 0.5*d99_inlet

print('H = ', H)
print('H2 = ', H2)
print('span = ', span)



aspect = 3 #keep within 10
ywall = (L / (ni - 1)) / aspect # Near wall cell height

## Flow wall b.c. ##
Twall = -1.0 #wall temperature (negative for adiabatic)

########################################
#######---WRITE--BLOCKDIMS.TXT---#######
########################################
print('Writing blockdims.txt')
#x,y = write_blockdims(output_dir, L, H, H2, ywall, ni, nj)
x,y = write_blockdims_clust(output_dir, L, H, H2, span, ywall, ni, nj, nk, xtrip, rtrip, 0.05, 1, clustering=False, plot=True)

#####################################
#######---WRITE--GRID_1.TXT---#######
#####################################
print('Writing grid_1.txt')
write_grid(output_dir, x, y, ni, nj)

#######################################
######---WRITE--FREESTREAM.TXT---######
#######################################
print('Writing freestream.txt')
x_arr = x[:,0] #set x array
#pout = write_freestream(output_dir, x_arr, xs_in, xe_in, xs_K, xe_K, xs_APG, xe_APG,K, vin, cp, Toin, poin, gam, mu_ref)
pout = write_freestream_blade(output_dir, x_arr, xstart, xpeak, xend, Mstart, Mpeak, Mend, vin, cp, Toin, poin, gam, mu_ref)
## Flow outlet b.c. ##
pout = pout



## Flow inlet boundary layer profile ##

theta_desired = theta_inlet #desired momentum thickness

######################################
######---WRITE--INLET_BL.TXT---#######
######################################
print('Writing inlet_bl.txt')
write_inlet_bl(output_dir, Toin, poin, vin, cp, gam,rgas, theta_desired, theta_inlet, x, y)

######################################
######---WRITE--TRIP.TXT---###########
######################################
print('Writing trip.txt')
write_trip(output_dir, ifLEtrip, tripMode, xtrip, rtrip, nStepTrip, maxStepTrip)


## Unused ##
axial_chord = L
ilam = 1  # Prescribed inlet profile (0 = turbulent)
rey = 1.0e5  # Reynolds number for profile at inlet (Re_x)

######################################
######---WRITE--INPUT_CPU.TXT---######
######################################
print('Writing input_cpu.txt')
with open(f'{output_dir}/input_cpu.txt', 'w', encoding="ascii") as fidin:
    fidin.write(f"{1}\n") #number of blocks
    fidin.write(f"{ni} {nj} {nk}\n")  # Block dimensions
    fidin.write(f"{niproc} {njproc} {nkproc}\n")  # Number of processors in each direction
    fidin.write(f"{1} {2} {3} {6}\n")  # Patch conditions
    fidin.write(f"{0} {0}\n")  # No corner points
    fidin.write(f"{10000} {50000} {1000000}\n")  # Iterations and write frequencies
    fidin.write(f"{1.0} {0.05} {1} {0} {0} {0} {0} {1}\n")  # CFL and other coefficients
    fidin.write(f"{Toin} {poin} {pout} {vin} {alpha} {L} {-1.0} {d99_trip} {500} {0}\n")
    fidin.write(f"{gam} {cp} {mu_ref} {273.000000} {110.400000} {0.72}\n")
    fidin.write(f"{span} {1.0}\n")  # Spanwise extent and distribution
    fidin.write(f"{0} {0}\n")  # Restart and write stats
    fidin.write(f"{1}\n")  # Number of inlets for inflow turbulence
    fidin.write(f"{1}\n")  # Number of blocks included in this inflow
    fidin.write(f"{1}\n")  # Block numbers for this inflow
    fidin.write(f"{15} {150} {177} {183} {2} {5.0} {1.0e4}\n")  # Trip details
    fidin.write(f"{ilam} {rey} {Twall}\n")  # Inflow profile and wall temperature


write_slurm_script(casename, nnode, ntask, f"{output_dir}/submit_FP_gnu")
write_slurm_script(casename, nnode2d, ntask2d, f"{output_dir}/submit_FP_gnu_2d")

#plt.show()

