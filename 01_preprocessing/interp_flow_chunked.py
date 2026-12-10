import os
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import shutil
import sys

# Take input from terminal
old_dir = sys.argv[1]
new_dir = sys.argv[2]

print("Interpolating flow data from old directory to new directory")
print(f"Old directory: {old_dir}")
print(f"New directory: {new_dir}")

Nb = 1
for nb in range(1, Nb + 1):
    # Load grid dimensions
    ni, nj, nk = np.loadtxt(os.path.join(old_dir, 'blockdims.txt'), dtype=int)

    if nk <= 1 or nk != nj:
        sys.exit(f"Error: nk must be > 1 and equal to nj. Got nk={nk}, nj={nj}")

    # Read flow data
    with open(os.path.join(old_dir, f'flo2_{nb}'), 'rb') as fid2:
        A = np.fromfile(fid2, dtype='float64').reshape(5, -1, order='F')

    with open(os.path.join(old_dir, f'nod2_{nb}'), 'rb') as fid3:
        B = np.fromfile(fid3, dtype='int32').reshape(3, -1, order='F')

    # Fill arrays
    ro = np.zeros((ni, nj, nk), dtype=np.float64)
    ru = np.zeros((ni, nj, nk), dtype=np.float64)
    rv = np.zeros((ni, nj, nk), dtype=np.float64)
    rw = np.zeros((ni, nj, nk), dtype=np.float64)
    Et = np.zeros((ni, nj, nk), dtype=np.float64)

    for n in range(A.shape[1]):
        i, j, k = B[:, n] - 1
        if i < ni and j < nj and k < nk:
            ro[i, j, k] = A[0, n]
            ru[i, j, k] = A[1, n]
            rv[i, j, k] = A[2, n]
            rw[i, j, k] = A[3, n]
            Et[i, j, k] = A[4, n]

    # Old grid
    I = np.linspace(0, 1, ni)
    J = np.linspace(0, 1, nj)
    K = np.linspace(0, 1, nk)

    # New grid
    ni_new, nj_new, nk_new = np.loadtxt(os.path.join(new_dir, 'blockdims.txt'), dtype=int)
    II = np.linspace(0, 1, ni_new)
    JJ = np.linspace(0, 1, nj_new)
    KK = np.linspace(0, 1, nk_new)

    # Interpolators
    f_ro = RegularGridInterpolator((I, J, K), ro, bounds_error=False, fill_value=None)
    f_ru = RegularGridInterpolator((I, J, K), ru, bounds_error=False, fill_value=None)
    f_rv = RegularGridInterpolator((I, J, K), rv, bounds_error=False, fill_value=None)
    f_rw = RegularGridInterpolator((I, J, K), rw, bounds_error=False, fill_value=None)
    f_Et = RegularGridInterpolator((I, J, K), Et, bounds_error=False, fill_value=None)

    # Allocate output arrays
    nods = np.zeros((3, ni_new * nj_new * nk_new), dtype=np.int32)
    A_new = np.zeros((5, ni_new * nj_new * nk_new), dtype=np.float64)

    # Chunk size (tune depending on node memory)
    chunk = 32  

    n = 0
    for i0 in range(0, ni_new, chunk):
        i1 = min(i0 + chunk, ni_new)
        II_chunk = II[i0:i1]

        # Build query points for this chunk (broadcasted mesh, not full array)
        IIg, JJg, KKg = np.meshgrid(II_chunk, JJ, KK, indexing='ij')
        pts = np.stack([IIg.ravel(), JJg.ravel(), KKg.ravel()], axis=-1)

        # Interpolate slice
        roi = f_ro(pts).reshape(i1 - i0, nj_new, nk_new)
        rui = f_ru(pts).reshape(i1 - i0, nj_new, nk_new)
        rvi = f_rv(pts).reshape(i1 - i0, nj_new, nk_new)
        rwi = f_rw(pts).reshape(i1 - i0, nj_new, nk_new)
        Eti = f_Et(pts).reshape(i1 - i0, nj_new, nk_new)

        # Write into flattened arrays
        for ii in range(i1 - i0):
            for j in range(nj_new):
                for k in range(nk_new):
                    nods[:, n] = [i0 + ii + 1, j + 1, k + 1]
                    A_new[:, n] = [
                        roi[ii, j, k],
                        rui[ii, j, k],
                        rvi[ii, j, k],
                        rwi[ii, j, k],
                        Eti[ii, j, k],
                    ]
                    n += 1
        # Progress print
        print(f"Finished chunk {i0}:{i1} of {ni_new} (block {nb})")

    # Save
    with open(os.path.join(new_dir, f'flo2_{nb}'), 'wb') as fid2, \
         open(os.path.join(new_dir, f'nod2_{nb}'), 'wb') as fid3:
        fid2.write(A_new.astype('float64').tobytes(order='F'))
        fid3.write(nods.astype('int32').tobytes(order='F'))

    shutil.copy(os.path.join(old_dir, 'time.txt'), os.path.join(new_dir, 'time.txt'))
