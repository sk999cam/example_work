import os
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import shutil
import sys

# Define directories
#old_dir = './cases/old_flow/'
#new_dir = './cases/new_flow/'

# take input from terminal
old_dir = sys.argv[1]
new_dir = sys.argv[2]

print("Interpolating flow data from old directory to new directory")
print(f"Old directory: {old_dir}")
print(f"New directory: {new_dir}")

Nb = 1
for nb in range(1, Nb + 1):
    # Load grid dimensions
    blockdims = np.loadtxt(os.path.join(old_dir, 'blockdims.txt'), dtype=int)
    ni, nj, nk = blockdims

    # check nk > 1 and stop running 
    if nk <= 1 or nk != nj:
        print(f"Error: nk must be greater than 1 and equal to nj. Current values: nk={nk}, nj={nj}")
        sys.exit("check blockdims.txt file")

    # Initialize arrays
    ro = np.zeros((ni, nj, nk))
    ru = np.zeros((ni, nj, nk))
    rv = np.zeros((ni, nj, nk))
    rw = np.zeros((ni, nj, nk))
    Et = np.zeros((ni, nj, nk))

    # Read flow data
    with open(os.path.join(old_dir, f'flo2_{nb}'), 'rb') as fid2:
        A = np.fromfile(fid2, dtype='float64')
        A = A.reshape(5, -1, order='F')

    with open(os.path.join(old_dir, f'nod2_{nb}'), 'rb') as fid3:
        B = np.fromfile(fid3, dtype='int32')
        B = B.reshape(3, -1, order='F')

    # Assign data to arrays
    for n in range(A.shape[1]):
        i, j, k = B[:, n] - 1  # Convert to zero-based indexing
        if i >= ni or j >= nj or k >= nk:
            print(f"Skipping out-of-bounds index: i={i}, j={j}, k={k}")
            continue
        ro[i, j, k] = A[0, n]
        ru[i, j, k] = A[1, n]
        rv[i, j, k] = A[2, n]
        rw[i, j, k] = A[3, n]
        Et[i, j, k] = A[4, n]

    # Duplicate data if nk == 1
    if nk == 1:
        ro = np.repeat(ro[:, :, np.newaxis], 2, axis=2)
        ru = np.repeat(ru[:, :, np.newaxis], 2, axis=2)
        rv = np.repeat(rv[:, :, np.newaxis], 2, axis=2)
        rw = np.repeat(rw[:, :, np.newaxis], 2, axis=2)
        Et = np.repeat(Et[:, :, np.newaxis], 2, axis=2)
        nk = 2

    # Old grid
    I = np.linspace(0, 1, ni)
    J = np.linspace(0, 1, nj)
    K = np.linspace(0, 1, nk)

    # Load new grid dimensions
    blockdims_new = np.loadtxt(os.path.join(new_dir, 'blockdims.txt'), dtype=int)
    ni_new, nj_new, nk_new = blockdims_new

    #print(f"New grid dimensions: ni_new={ni_new}, nj_new={nj_new}, nk_new={nk_new}")

    II = np.linspace(0, 1, ni_new)
    JJ = np.linspace(0, 1, nj_new)
    KK = np.linspace(0, 1, nk_new)

    # Interpolation
    interp_points = np.array(np.meshgrid(II, JJ, KK, indexing='ij')).reshape(3, -1).T

    roi = RegularGridInterpolator((I, J, K), ro, bounds_error=False, fill_value=None)(interp_points).reshape(ni_new, nj_new, nk_new)
    rui = RegularGridInterpolator((I, J, K), ru, bounds_error=False, fill_value=None)(interp_points).reshape(ni_new, nj_new, nk_new)
    rvi = RegularGridInterpolator((I, J, K), rv, bounds_error=False, fill_value=None)(interp_points).reshape(ni_new, nj_new, nk_new)
    rwi = RegularGridInterpolator((I, J, K), rw, bounds_error=False, fill_value=None)(interp_points).reshape(ni_new, nj_new, nk_new)
    Eti = RegularGridInterpolator((I, J, K), Et, bounds_error=False, fill_value=None)(interp_points).reshape(ni_new, nj_new, nk_new)

    if nk_new == 1:
        rwi = np.zeros((ni_new, nj_new, nk_new))

    # Write new files
    with open(os.path.join(new_dir, f'flo2_{nb}'), 'wb') as fid2, \
         open(os.path.join(new_dir, f'nod2_{nb}'), 'wb') as fid3:
        
        nods = np.zeros((3, ni_new * nj_new * nk_new), dtype=np.int32)
        A_new = np.zeros((5, ni_new * nj_new * nk_new))

        n = 0
        for k in range(nk_new):
            for j in range(nj_new):
                for i in range(ni_new):
                    nods[:, n] = [i + 1, j + 1, k + 1]  # Convert back to one-based indexing
                    A_new[:, n] = [roi[i, j, k], rui[i, j, k], rvi[i, j, k], rwi[i, j, k], Eti[i, j, k]]
                    n += 1

        fid2.write(A_new.astype('float64').tobytes(order='F'))
        fid3.write(nods.astype('int32').tobytes(order='F'))

        # Copy time.txt from old case to new case
        shutil.copy(os.path.join(old_dir, 'time.txt'), os.path.join(new_dir, 'time.txt'))