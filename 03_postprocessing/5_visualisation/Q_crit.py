import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay
from skimage import measure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from joblib import Parallel, delayed
from functions import *

def compute_q_criterion_irregular(x, y, z, u, v, w, n_jobs=-1):
    """Computes the Q-criterion on an irregular grid using parallel processing."""
    original_shape = x.shape  # Store the original shape
    
    print("Shapes before flattening:", x.shape, y.shape, z.shape)


    # Flatten the 3D arrays into 1D
    x, y, z = x.ravel(), y.ravel(), z.ravel()
    u, v, w = u.ravel(), v.ravel(), w.ravel()
    
    print("Shapes after flattening:", x.ravel().shape, y.ravel().shape, z.ravel().shape)

    points = np.column_stack((x, y, z))  # Flattened coordinate points
    
    # Interpolators for velocity components
    u_interp = LinearNDInterpolator(points, u)
    v_interp = LinearNDInterpolator(points, v)
    w_interp = LinearNDInterpolator(points, w)
    
    # Compute velocity gradients using finite differences
    tri = Delaunay(points)  # Delaunay triangulation for nearest neighbors
    
    def compute_gradient(i, f_interp, dim_idx):
        """Computes numerical gradient for an interpolated function."""
        p = points[i]
        neighbors = tri.vertex_neighbor_vertices[1][
            tri.vertex_neighbor_vertices[0][i]:tri.vertex_neighbor_vertices[0][i+1]
        ]
        diffs = points[neighbors] - p  # Differences in position
        values = f_interp(points[neighbors]) - f_interp(p)  # Differences in function values
        
        # Solve least squares problem for gradient
        if len(neighbors) > 0:
            grad, *_ = np.linalg.lstsq(diffs, values, rcond=None)
            return grad[dim_idx]
        return 0.0
    
    # Compute velocity gradients in parallel
    du_dx = Parallel(n_jobs=n_jobs)(delayed(compute_gradient)(i, u_interp, 0) for i in range(len(points)))
    du_dy = Parallel(n_jobs=n_jobs)(delayed(compute_gradient)(i, u_interp, 1) for i in range(len(points)))
    du_dz = Parallel(n_jobs=n_jobs)(delayed(compute_gradient)(i, u_interp, 2) for i in range(len(points)))
    dv_dx = Parallel(n_jobs=n_jobs)(delayed(compute_gradient)(i, v_interp, 0) for i in range(len(points)))
    dv_dy = Parallel(n_jobs=n_jobs)(delayed(compute_gradient)(i, v_interp, 1) for i in range(len(points)))
    dv_dz = Parallel(n_jobs=n_jobs)(delayed(compute_gradient)(i, v_interp, 2) for i in range(len(points)))
    dw_dx = Parallel(n_jobs=n_jobs)(delayed(compute_gradient)(i, w_interp, 0) for i in range(len(points)))
    dw_dy = Parallel(n_jobs=n_jobs)(delayed(compute_gradient)(i, w_interp, 1) for i in range(len(points)))
    dw_dz = Parallel(n_jobs=n_jobs)(delayed(compute_gradient)(i, w_interp, 2) for i in range(len(points)))
    
    # Convert lists to numpy arrays
    du_dx, du_dy, du_dz = np.array(du_dx), np.array(du_dy), np.array(du_dz)
    dv_dx, dv_dy, dv_dz = np.array(dv_dx), np.array(dv_dy), np.array(dv_dz)
    dw_dx, dw_dy, dw_dz = np.array(dw_dx), np.array(dw_dy), np.array(dw_dz)
    
    # Compute strain-rate tensor S
    Sxx = du_dx
    Syy = dv_dy
    Szz = dw_dz
    Sxy = 0.5 * (du_dy + dv_dx)
    Sxz = 0.5 * (du_dz + dw_dx)
    Syz = 0.5 * (dv_dz + dw_dy)
    
    # Compute rotation-rate tensor Ω
    Oxy = 0.5 * (du_dy - dv_dx)
    Oxz = 0.5 * (du_dz - dw_dx)
    Oyz = 0.5 * (dv_dz - dw_dy)
    
    # Compute Q-criterion
    S_sq = Sxx**2 + Syy**2 + Szz**2 + 2 * (Sxy**2 + Sxz**2 + Syz**2)
    O_sq = Oxy**2 + Oxz**2 + Oyz**2
    Q = 0.5 * (O_sq - S_sq)
    
    return Q.reshape(original_shape)  # Reshape back to 3D

def plot_q_criterion(x, y, z, Q, threshold=0.1):
    """Plots the Q-criterion isosurface."""
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    verts, faces, _, _ = measure.marching_cubes(Q, level=threshold)
    mesh = Poly3DCollection(verts[faces], alpha=0.7, edgecolor='k')
    ax.add_collection3d(mesh)
    
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Q-Criterion Isosurface")
    plt.show()

if __name__ == "__main__":

    case_dir = 'cases/mesh_sensitivity/APG_ni1024'

    print('Reading In')
    prop, geom = read_flo_lr(case_dir)

    dum = np.shape(prop[0]['u'])

    if len(dum) == 2:
        case='2d'
    else:
        case='3d'
        ni = np.shape(prop[0]['ro'])[0]
        nj = np.shape(prop[0]['ro'])[1]
        nk = np.shape(prop[0]['ro'])[2]

        span = pd.read_csv('{}/span_1.txt'.format(case_dir), header=None, delim_whitespace=True)
        span = np.array(span.iloc[:,0])

        geom3d = {0:{'x':[], 'y':[], 'z':[]}}

        geom3d[0]['x'] = np.zeros_like(prop[0]['u'])
        geom3d[0]['y'] = np.zeros_like(prop[0]['u'])
        geom3d[0]['z'] = np.zeros_like(prop[0]['u'])


        for i in range(ni):
            for j in range(nj):
                for k in range(nk):
                    geom3d[0]['x'][i,j,k] = geom[0]['x'][i,j]
                    geom3d[0]['y'][i,j,k] = geom[0]['y'][i,j]
                    geom3d[0]['z'][i,j,k] = span[k]

    x = geom3d[0]['x']
    y = geom3d[0]['y']
    z = geom3d[0]['z']

    u = prop[0]['u']
    v = prop[0]['v']
    w = prop[0]['w']
    
    # Compute Q-criterion
    Q = compute_q_criterion_irregular(x, y, z, u, v, w, n_jobs=-1)
    
    # Plot the isosurface
    plot_q_criterion(x, y, z, Q, threshold=0.05)