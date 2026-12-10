import numpy as np
import pyvista as pv
from functions import *
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import os
import gc  # Import garbage collector to free memory
import time

set_mpl_params(0.75)

#case_dir = '/mnt/Tank/param_study_lr/IFPG_1_5'  # Change this to your case name
case_dir = '/mnt/Tank/blade_test_param_study/type2_sweep/blade_xtrip02_Mpeak05_xpeak06_ReL278_Mte040_thirdtrip'
#case_dir = '/mnt/Tank/blade_test_param_study/blade_xtripnone_Mpeak05_xpeak06_ReL278_Mte040'
#case_dir = '/mnt/Tank/blade_test_param_study/ReL_sweep/blade_xtrip02_Mpeak05_xpeak06_ReL373_Mte040'

t0 = time.perf_counter()
print('Reading In')
prop, geom = read_flo_parallel(case_dir)

# import trip properties
trip_file = f'{case_dir}/trip.txt'
with open(trip_file, 'r') as file:
    trip = []
    for line in file:
        trip.append([float(value) for value in line.split()])

    xtrip = trip[0][2]
    dtrip = 2 * trip[0][3]


ni = np.shape(prop[0]['ro'])[0]
nj = np.shape(prop[0]['ro'])[1]
nk = np.shape(prop[0]['ro'])[2]

span = pd.read_csv('{}/span_1.txt'.format(case_dir), header=None, delim_whitespace=True)
span = np.array(span.iloc[:,0])

if len(span) != nk:
    print('Span length does not match number of k points')
    print('Using every other point in span')
    # Adjust span to match the number of k points
    span = span[::2]

geom3d = {0:{'x':[], 'y':[], 'z':[]}}

geom3d[0]['x'] = np.zeros_like(prop[0]['u'])
geom3d[0]['y'] = np.zeros_like(prop[0]['u'])
geom3d[0]['z'] = np.zeros_like(prop[0]['u'])

istart = np.argmin(np.abs(geom[0]['x'][:,0] - (xtrip-0.1)))
iend = np.argmin(np.abs(geom[0]['x'][:,0] - (0.8)))

for i in range(ni):
    for j in range(nj):
        for k in range(nk):
            geom3d[0]['x'][i,j,k] = geom[0]['x'][i,j]
            geom3d[0]['y'][i,j,k] = geom[0]['y'][i,j]
            geom3d[0]['z'][i,j,k] = span[k]

# Select simulated corner-based data
u = prop[0]['u'][istart:iend,0:200,:]
v = prop[0]['v'][istart:iend,0:200,:]
w = prop[0]['w'][istart:iend,0:200,:]
p = prop[0]['p'][istart:iend,0:200,:]
ro = prop[0]['ro'][istart:iend,0:200,:]

del prop
gc.collect()


print('Stack grid points into shape (N, 3) for VTK')

x = geom3d[0]['x'][istart:iend,0:200,:]
y = geom3d[0]['y'][istart:iend,0:200,:]
z = geom3d[0]['z'][istart:iend,0:200,:]

del geom3d
gc.collect()

points = np.column_stack((
    x.flatten(order="F"),
    y.flatten(order="F"),
    z.flatten(order="F")
))

# Create the structured grid
grid = pv.StructuredGrid()
grid.points = points
grid.dimensions = x.shape  # (nx, ny, nz)

# Flatten arrays in Fortran order for VTK compatibility
#grid.point_data["u"] = u.flatten(order="F")
#grid.point_data["v"] = v.flatten(order="F")
#grid.point_data["w"] = w.flatten(order="F")

# Combine into a vector field
#velocity = np.stack((u, v, w), axis=-1)
#grid.point_data["velocity"] = velocity.reshape(-1, 3, order="F")

# Combine into a vector field - flatten each component then stack
u_flat = u.flatten(order="F")
v_flat = v.flatten(order="F")
w_flat = w.flatten(order="F")
grid.point_data["velocity"] = np.column_stack((u_flat, v_flat, w_flat))

# Add pressure and density
grid.point_data["pressure"] = p.flatten(order="F")
grid.point_data["density"] = ro.flatten(order="F")

print('Save to VTK file')
grid.save(f"{case_dir}/flow_field.vtk")  # or .vtk if you need legacy

t1 = time.perf_counter()
print(f'Processing Time: {t1 - t0:.2f} s')