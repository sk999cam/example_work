import numpy as np
import os
import matplotlib.pyplot as plt
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
import gc
from scipy.sparse import csr_matrix
import sys
import sparse
from scipy import integrate
from scipy.interpolate import interp1d
from matplotlib.patches import Wedge, Rectangle
import fnmatch
from multiprocessing import Pool, RawArray
import functools
from functools import partial
import mmap
from numba import njit, prange, set_num_threads
import subprocess

def curve_length(x,y):
    N=len(x)
    #N = np.size(x)
    s = np.zeros(N) 
    s[0]=0.0
    for i in range(1,N):
        dx=x[i] - x[i-1]
        dy=y[i] - y[i-1]
        ds=np.sqrt(dx*dx + dy*dy)
        s[i]=s[i-1] + ds
    return s

def round_to_sf(x, sf=2):
    return np.round(x, -int(np.floor(np.log10(abs(x)))) + (sf - 1))

def set_mpl_params(sf, grid_on=True):
    # Set up Image
    plt.style.use('seaborn-v0_8-bright')
    #plt.style.use('dark_background')
    # plt.rcParams["figure.figsize"] = (10, 10)
    #plt.rcParams["figure.figsize"] = (40, 4)
    #plt.rcParams["font.family"] = "monospace"
    # Set main font
    plt.rcParams['font.family'] = 'STIXGeneral'
    plt.rcParams['mathtext.fontset'] = 'stix'

    plt.rcParams['font.size'] = 22 * sf
    
    #Grid
    plt.rcParams['axes.grid'] = grid_on
    plt.rcParams['grid.linestyle'] = ':'
    plt.rcParams['grid.color'] = 'gray'
    plt.rcParams['grid.alpha'] = 0.5
    plt.rcParams['grid.linewidth'] = 1*sf

    #legend
    plt.rcParams['legend.frameon'] = False        # removes border + background
    plt.rcParams['legend.facecolor'] = 'none'     # transparent background (for safety)
    plt.rcParams['legend.edgecolor'] = 'none'     # no border line
    plt.rcParams['legend.fontsize'] = 15*sf
    plt.rcParams['legend.labelspacing'] = 0.3


    # Set up data plotting
    plt.rcParams['lines.markersize'] = 12 * sf
    plt.rcParams['lines.linewidth'] = 2 * sf
    plt.rcParams['image.cmap'] = 'inferno'

    # Set up axes
    plt.rcParams['legend.edgecolor'] = 'k'
    plt.rcParams['legend.fancybox'] = True
    plt.rcParams['axes.spines.top'] = True
    plt.rcParams['axes.spines.bottom'] = True
    plt.rcParams['axes.spines.left'] = True
    plt.rcParams['axes.spines.right'] = True
    plt.rcParams['axes.linewidth'] = 1*sf

    # Set up xticks
    plt.rcParams["xtick.direction"] = "in"
    plt.rcParams['xtick.major.size'] = 5 * sf
    plt.rcParams['xtick.major.width'] = 1 * sf
    plt.rcParams['xtick.top'] = True
    plt.rcParams['xtick.bottom'] = True

    # Set up yticks
    plt.rcParams["ytick.direction"] = "in"
    plt.rcParams['ytick.major.size'] = 5 * sf
    plt.rcParams['ytick.major.width'] = 1 * sf
    plt.rcParams['ytick.left'] = True
    plt.rcParams['ytick.right'] = True
    
    # Fix marker size for the lines
    plt.rcParams['lines.markersize'] = 7.5 * sf

    return 1/2.54

def spacing(n, fx_expan, flag):
    """
    Calculate spacing for a grid, allowing for expansion or compression factors.
    
    Args:
        n (int): Number of points.
        fx_expan (float): Expansion factor.
        flag (int): 0 for single spacing, 1 for double spacing.
        
    Returns:
        numpy.ndarray: Normalized spacing array.
    """
    fx = np.zeros(n)
    if flag == 1:
        fx[0] = 0
        df = 1
        for i in range(1, n // 2):
            fx[i] = fx[i - 1] + df
            df *= fx_expan
        for i in range(n // 2, n):
            fx[i] = fx[i - 1] + df
            df /= fx_expan
    else:
        fx[0] = 0
        df = 1
        for i in range(1, n):
            fx[i] = fx[i - 1] + df
            df *= fx_expan

    fx = fx / fx[-1]  # Normalize
    return fx

def fexpan(L_over_a,N):
    """
    Solve the equation (L/a) - r(L/a) + r^N - 1 = 0 to calculate the expansion ratio (r).
    
    Args:
        L_over_a (float): The ratio of L/a, where L is the length and a is the cell size.
        N (int): The exponent used in the equation, typically related to the grid's growth rate.
        
    Returns:
        float: The calculated expansion ratio (r), which is used for grid spacing.
    """

    # solve (L/a) - r(L/a) + r^N - 1 = 0
    
    if (abs(L_over_a - N) < 1e-12):
        r=1.0
        return r
    else:
        if (L_over_a > N):
            r=1.00001
        else:
            r=0.99999
    
    for iter in range(50):
        if (r < 1.0):
            r=1.0 - (1.0 - r ** N) / L_over_a
        else:
            if (r > 1.0):
                r=(1.0 - (L_over_a*(1.0 - r))) ** (1 / N)
    
    if(r < 0.1 or r > 1.9):
       r = 1.0
    
    return r

def area(x,y):
    
    ni,nj = np.shape(x)
    
    pv = np.zeros([ni-1,nj-1,3])
    qv = np.zeros([ni-1,nj-1,3])
    
    xx11 = x[:-1,:-1]
    xx12 = x[:-1,1:] 
    xx22 = x[1:,1:] 
    xx21 = x[1:,:-1]
    
    yy11 = y[:-1,:-1]
    yy12 = y[:-1,1:] 
    yy22 = y[1:,1:] 
    yy21 = y[1:,:-1]
                       
    pv[:,:,0] = xx22 - xx11          
    pv[:,:,1] = yy22 - yy11          
    pv[:,:,2] = 0.0
    qv[:,:,0] = xx21 - xx12          
    qv[:,:,1] = yy21 - yy12          
    qv[:,:,2] = 0.0
    
    a = (np.cross(pv,qv))*0.5
    ar  = np.abs(a[:,:,2])
    
    return ar

def grad(f,x,y): 

    dfi = np.gradient(f,axis=0,edge_order=2)
    dfj = np.gradient(f,axis=1,edge_order=2)
    
    dxi = np.gradient(x,axis=0,edge_order=2)
    dxj = np.gradient(x,axis=1,edge_order=2)
    
    dyi = np.gradient(y,axis=0,edge_order=2)
    dyj = np.gradient(y,axis=1,edge_order=2)
    
    xj = dxi*dyj - dxj*dyi
    dix = dyj/xj
    djx =-dyi/xj
    diy =-dxj/xj
    djy = dxi/xj
 
    dfx = dfi*dix + dfj*djx
    dfy = dfi*diy + dfj*djy
    
    return dfx,dfy
    
def read_grid(casename):

    grid = {} 
    blk = {}
    
    path = os.path.join(os.getcwd(),casename)
    blockdims = os.path.join(path,'blockdims.txt')
    bijk = np.loadtxt(blockdims,dtype=np.int32)
    #print(len(np.shape(bijk)))
    if( len(np.shape(bijk))==1 ):
        NB = 1
    else:
        NB,_ = np.shape(bijk)

    for ib in range(NB):
        blk[ib] = {}
        if(NB==1):
            ni,nj,nk = bijk[:]
        else:
            ni,nj,nk = bijk[ib,:]
        
        grid_file = 'grid_' + str(ib+1) + '.txt'        
        grid_file_path = os.path.join(path,grid_file)        
        
        grid = np.loadtxt(grid_file_path)
        #print(np.shape(grid))
        
        x=np.reshape(grid[:,0],[ni,nj],order='F')
        y=np.reshape(grid[:,1],[ni,nj],order='F')
        
        blk[ib]['x'] = x
        blk[ib]['y'] = y
        


    return  blk
    
def read_case(casename):
    
    NI = {}
    NJ = {}
    case = {}
    blk = {}
    next_block = {}
    next_patch = {}
    cor_type = {}
    corner = {}
    bcs = {}
    gas = {}
    solver = {}
   
    basedir = os.getcwd()
    path = os.path.join(basedir,casename)
    
    cpu = False
    gpu = False
    
    cpu_file = 'input_cpu.txt'          
    cpu_file_path = os.path.join(path,cpu_file)
    
    gpu_file = 'input_gpu.txt'          
    gpu_file_path = os.path.join(path,gpu_file)
       
    if(os.path.exists(cpu_file_path)):
       #print('cpu input file found') 
       cpu = True
       
    if(os.path.exists(gpu_file_path)):
       #print('gpu input file found') 
       gpu = True
    
    if(cpu and gpu):
       #print('defaulting to gpu version')
       cpu = False           
    
    
    if(cpu):
        # CPU input
        f = open(cpu_file_path, 'r')
        temp = np.fromstring(f.readline(),dtype=int,sep=' ')
        NB = temp[0]
        nprocs=0
        npoints=0
        for i in range(NB):
            ib = i + 1
        
            nijk = np.fromstring(f.readline(),dtype=int,sep=' ')
            nijk_procs = np.fromstring(f.readline(),dtype=int,sep=' ')
            ptch = np.fromstring(f.readline(),dtype=int,sep=' ')
            
            #print(nijk[2])
            
            ni = nijk[0]
            nj = nijk[1]
            nk = nijk[2]
            
            npoints = npoints + ni*nj*nk
            
            niproc = nijk_procs[0]
            njproc = nijk_procs[1]
            nkproc = nijk_procs[2]
            
            nprocs = nprocs + niproc*njproc*nkproc
            
            im = ptch[0]
            ip = ptch[1]
            jm = ptch[2]
            jp = ptch[3]
            
            next_block[ib] = {}
            next_patch[ib] = {}
                    
            next_block[ib]['im']=0
            next_block[ib]['ip']=0
            next_block[ib]['jm']=0
            next_block[ib]['jp']=0
                                 
            next_patch[ib]['im']=im
            next_patch[ib]['ip']=ip
            next_patch[ib]['jm']=jm
            next_patch[ib]['jp']=jp
                    
            if (im == 0):
                temp = np.fromstring(f.readline(),dtype=int,sep=' ')
                next_block[ib]['im']= temp[0]
                next_patch[ib]['im']= temp[1]            
            if (ip == 0):
                temp = np.fromstring(f.readline(),dtype=int,sep=' ')
                next_block[ib]['ip']= temp[0]
                next_patch[ib]['ip']= temp[1]            
            if (jm == 0):
                temp = np.fromstring(f.readline(),dtype=int,sep=' ')
                next_block[ib]['jm']= temp[0]
                next_patch[ib]['jm']= temp[1]            
            if (jp == 0):
                temp = np.fromstring(f.readline(),dtype=int,sep=' ')
                next_block[ib]['jp']= temp[0]
                next_patch[ib]['jp']= temp[1]            
                
            NI[ib]=ni
            NJ[ib]=nj
        
        # read corners
        temp = np.fromstring(f.readline(),dtype=int,sep=' ')
        ncorner = temp[0]
        for n in range(ncorner):
            cor_type[n]=0
            temp = np.fromstring(f.readline(),dtype=int,sep=' ')
            corner[n] = {}
            corner[n]['Nb'] = temp[0]
            cor_type[n]     = temp[1]
                                
            corner[n]['block'] = {}
            corner[n]['i'] = {}
            corner[n]['j'] = {}
            for m in range(corner[n]['Nb']):
                temp = np.fromstring(f.readline(),dtype=int,sep=' ')
                ib = temp[0]
                ic = temp[1]            
                jc = temp[2]
                
                corner[n]['block'][m] =ib
                corner[n]['i'][m]     =ic
                corner[n]['j'][m]     =jc

        solver['ni'] = ni
        solver['nj'] = nj
        solver['nk'] = nk
        
    # read rest of file
    # check these are ok for your case!
        
        #nsteps, nwrite, ncut    
        temp = np.fromstring(f.readline(),dtype=int,sep=' ') 
        solver['niter']  = temp[0]
        solver['nwrite'] = temp[1]
        solver['ncut']   = temp[2]
        
        #cfl, filter coefficient, ifsplit, ifsat, ifLES, [don't use rest]
        temp = np.fromstring(f.readline(),dtype=float,sep=' ')  
        solver['cfl']     = temp[0]
        solver['sigma']   = temp[1]
        solver['ifsplit'] =   int(temp[2])
        solver['ifsat']   =   int(temp[3])
        solver['ifLES']   =   int(temp[4])
            
        #bcs
        temp = np.fromstring(f.readline(),dtype=float,sep=' ')   
        bcs['Toin']    = temp[0]
        bcs['Poin']    = temp[1]
        bcs['pexit']   = temp[2]
        bcs['vin']     = temp[3]
        bcs['alpha']   = temp[4]
        bcs['cax']     = temp[5]
        bcs['aturb']   = temp[6]
        bcs['lturb']   = temp[7]
        bcs['ilength'] =   int(temp[8])
        bcs['radprof'] =   int(temp[9])
        bcs['gamma'] = 0.0    
        bcs['g_z'] = 0.0
        
        #gas props
        temp = np.fromstring(f.readline(),dtype=float,sep=' ')   
        gas['gamma']    = temp[0]
        gas['cp']       = temp[1]
        gas['mu_ref']   = temp[2]
        gas['mu_tref']  = temp[3]
        gas['mu_cref']  = temp[4]
        gas['pr']       = temp[5]
        
        #span, expan_factor
        temp = np.fromstring(f.readline(),dtype=float,sep=' ')   
        solver['span']   = temp[0]
        solver['fexpan'] = temp[1]
        
        # irestart, istats
        temp = np.fromstring(f.readline(),dtype=int,sep=' ')  
        solver['irestart'] = temp[0]
        solver['istats']   = temp[1]  
        
        # number of inlets
        temp = f.readline()  
        
        # number of blocks in inlet block
        temp = f.readline()  
        
        # blocks in inlet block
        temp = f.readline()  
        
        # input for stability analysis    
        temp = f.readline()  

        # input for incoming boundary layer and adiabatic/isothermal wall
        temp = np.fromstring(f.readline(),dtype=float,sep=' ')  

        bcs['twall'] = temp[2]
        
        f.close()

        solver['version'] = 'cpu'
        
    if(gpu):
        # GPU input
        f = open(gpu_file_path, 'r')
        temp = np.fromstring(f.readline(),dtype=int,sep=' ')
        NB = temp[0]
        solver['nkproc'] = temp[1]
        npoints=0
        for ib in range(NB):
            nijk = np.fromstring(f.readline(),dtype=int,sep=' ')
            ptch = np.fromstring(f.readline(),dtype=int,sep=' ')
             
            ni = nijk[0]
            nj = nijk[1]
            nk = nijk[2]
            
            npoints = npoints + ni*nj*nk
             
            im = ptch[0]
            ip = ptch[1]
            jm = ptch[2]
            jp = ptch[3]
            
            next_block[ib] = {}
            next_patch[ib] = {}
                    
            next_block[ib]['im']=0
            next_block[ib]['ip']=0
            next_block[ib]['jm']=0
            next_block[ib]['jp']=0
                                 
            next_patch[ib]['im']=im
            next_patch[ib]['ip']=ip
            next_patch[ib]['jm']=jm
            next_patch[ib]['jp']=jp
                    
            if (im == 0):
                temp = np.fromstring(f.readline(),dtype=int,sep=' ')
                next_block[ib]['im']= temp[0]
                next_patch[ib]['im']= temp[1]            
            if (ip == 0):
                temp = np.fromstring(f.readline(),dtype=int,sep=' ')
                next_block[ib]['ip']= temp[0]
                next_patch[ib]['ip']= temp[1]            
            if (jm == 0):
                temp = np.fromstring(f.readline(),dtype=int,sep=' ')
                next_block[ib]['jm']= temp[0]
                next_patch[ib]['jm']= temp[1]            
            if (jp == 0):
                temp = np.fromstring(f.readline(),dtype=int,sep=' ')
                next_block[ib]['jp']= temp[0]
                next_patch[ib]['jp']= temp[1]            
                
            NI[ib]=ni
            NJ[ib]=nj
        
        # read corners
        temp = np.fromstring(f.readline(),dtype=int,sep=' ')
        ncorner = temp[0]
        for n in range(ncorner):
            cor_type[n]=0
            temp = np.fromstring(f.readline(),dtype=int,sep=' ')
            corner[n] = {}
            corner[n]['Nb'] = temp[0]
            cor_type[n]     = temp[1]
                                
            corner[n]['block'] = {}
            corner[n]['i'] = {}
            corner[n]['j'] = {}
            for m in range(corner[n]['Nb']):
                temp = np.fromstring(f.readline(),dtype=int,sep=' ')
                ib = temp[0]
                ic = temp[1]            
                jc = temp[2]
                
                corner[n]['block'][m] =ib
                corner[n]['i'][m]     =ic
                corner[n]['j'][m]     =jc
                
                
        # number of block groups
        temp = np.fromstring(f.readline(),dtype=int,sep=' ')    
        block_groups = temp[0]*[None]
        for n in range(len(block_groups)):
            # number of blocks in block group
            temp = np.fromstring(f.readline(),dtype=int,sep=' ')    
            block_groups[n] = {}
            # blocks in block group    
            temp = np.fromstring(f.readline(),dtype=int,sep=' ')    
            block_groups[n]['blocks'] = temp
        
        solver['nk'] = nk
        
    # read rest of file
        
        #nsteps, nwrite, ncut    
        temp = np.fromstring(f.readline(),dtype=int,sep=' ') 
        solver['niter']  = temp[0]
        solver['nwrite'] = temp[1]
        solver['ncut']   = temp[2]
        
        #cfl, filter coefficient, ifsplit, ifsat, ifLES, [don't use rest]
        temp = np.fromstring(f.readline(),dtype=float,sep=' ')  
        solver['cfl']     = temp[0]
        solver['sigma']   = temp[1]
        solver['block_groups'] = block_groups
            
        #bcs
        temp = np.fromstring(f.readline(),dtype=float,sep=' ')   
        bcs['Toin']    = temp[0]
        bcs['Poin']    = temp[1]
        bcs['pexit']   = temp[2]
        bcs['vin']     = temp[3]
        bcs['alpha']   = temp[4]
        bcs['gamma']   = temp[5]
        bcs['cax']     = 1.0
        bcs['aturb']   = temp[6]
        bcs['lturb']   = 1.0
        bcs['ilength'] =   int(temp[7])
        bcs['radprof'] =   int(temp[8])
        bcs['g_z'] = 0.0
        
        #gas props
        temp = np.fromstring(f.readline(),dtype=float,sep=' ')   
        gas['gamma']    = temp[0]
        gas['cp']       = temp[1]
        gas['mu_ref']   = temp[2]
        gas['mu_tref']  = temp[3]
        gas['mu_cref']  = temp[4]
        gas['pr']       = temp[5]
        
        #span, expan_factor
        temp = np.fromstring(f.readline(),dtype=float,sep=' ')   
        solver['span']   = temp[0]
        solver['fexpan'] = temp[1]
        
        # irestart, istats
        temp = np.fromstring(f.readline(),dtype=int,sep=' ')  
        solver['irestart'] = temp[0]
        solver['istats']   = temp[1]  
        
        bcs['twall'] = -1
        
        f.close()
       
        solver['npp'] = 1
        solver['version'] = 'gpu'

    # read grid
    blk = read_grid(casename)
    
    case = {}
    
    case['blk'] = blk
    case['next_block'] = next_block
    case['next_patch'] = next_patch
    case['corner'] = corner
    case['bcs'] = bcs
    case['gas'] = gas
    case['solver'] = solver
    case['casename'] = casename
   
    return case

def read_flo(casename):
    
    
    flo = {}
        
    
    path = os.getcwd()
    
    # get case details  
    case = read_case(casename)
    
    # unpack case
    blk = case['blk']
      
    # get solver version
    version = case['solver']['version']    

    # get gas props
    gam     = case['gas']['gamma']
    cp      = case['gas']['cp']
    mu_ref  = case['gas']['mu_ref']
    mu_tref = case['gas']['mu_tref']
    mu_cref = case['gas']['mu_cref']
    pr      = case['gas']['pr']
    cv = cp/gam
    rgas = cp-cv     

    for ib in range(len(blk)):
        
        x = blk[ib]['x']
        y = blk[ib]['y']
        flo[ib] = {}
          
        ni,nj = np.shape(blk[ib]['x'])
        nk = case['solver']['nk']

        if(nk>1):
           ro = np.zeros([ni,nj,nk])
           ru = np.zeros([ni,nj,nk])
           rv = np.zeros([ni,nj,nk])
           rw = np.zeros([ni,nj,nk])
           Et = np.zeros([ni,nj,nk])
        else:
           ro = np.zeros([ni,nj])
           ru = np.zeros([ni,nj])
           rv = np.zeros([ni,nj])
           rw = np.zeros([ni,nj])
           Et = np.zeros([ni,nj])
        
    
        if version == 'cpu':
            flow_name = 'flo2_' + str(ib+1)
            ind_name =  'nod2_' + str(ib+1)
            
            flow_file = os.path.join(path,casename,flow_name)
            ind_file = os.path.join(path,casename,ind_name)
            
            f = open(flow_file,'rb')
            g = open(ind_file,'rb')
            
            q   = np.fromfile(f,dtype='float64',count=-1)
            ind = np.fromfile(g,dtype='uint32',count=-1)

            
            f.close()
            g.close
            
            N = int(len(q)/5)
            M = int(len(ind)/3)
            print(N,M)
            q = np.reshape(q,[5,N],order='F') # make sure to reshape with fortran rule!
            ind = np.reshape(ind,[3,M],order='F') # make sure to reshape with fortran rule!            
            
            print(np.max(ind[0]), np.max(ind[1]), np.max(ind[2]))
            if(nk>1):
                for n in range(M):
                    i = ind[0,n]-1
                    j = ind[1,n]-1
                    k = ind[2,n]-1
                    ro[i,j,k] = q[0,n]
                    ru[i,j,k] = q[1,n]
                    rv[i,j,k] = q[2,n]
                    rw[i,j,k] = q[3,n]
                    Et[i,j,k] = q[4,n]

            else:
                for n in range(M):
                    i = ind[0,n]-1
                    j = ind[1,n]-1
                    ro[i,j] = q[0,n]
                    ru[i,j] = q[1,n]
                    rv[i,j] = q[2,n]
                    rw[i,j] = q[3,n]
                    Et[i,j] = q[4,n]
                    
        elif version == 'gpu':
        
            flow_name = 'flow_' + str(ib+1)
            rans_name = 'rans_' + str(ib+1)
            
            flow_file = os.path.join(path,casename,flow_name)
            rans_file = os.path.join(path,casename,rans_name)
            
            f = open(flow_file,'rb')
            q   = np.fromfile(f,dtype='float64',count=ni*nj*nk*5)
            f.close()

            if(os.path.exists(rans_file)): 
                f = open(rans_file,'rb')
                v   = np.fromfile(f,dtype='float64',count=ni*nj)
                f.close()
                mut_model = np.reshape(v,[ni,nj,1],'F')
            else:
                mut_model = np.zeros([ni,nj,1])
                        
            q = np.reshape(q,[5,ni,nj,nk],order='F') # make sure to reshape with fortran rule!
            ro = q[0,:,:,:]
            ru = q[1,:,:,:]
            rv = q[2,:,:,:]
            rw = q[3,:,:,:]
            Et = q[4,:,:,:]
            
        
        # get derived quantities
        u = ru/ro
        v = rv/ro
        w = rw/ro
        p = (gam-1.0)*(Et - 0.5*(u*u + v*v + w*w)*ro)
        T = p/(ro*rgas)
        mu = (mu_ref)*( ( mu_tref + mu_cref )/( T + mu_cref ) )*((T/mu_tref)**1.5)  
        alpha = np.arctan2(v,u)*180.0/np.pi
        s = cp*np.log(T/300) - rgas*np.log(p/1e5)
        vel = np.sqrt(u*u + v*v + w*w)
        mach = vel/np.sqrt(gam*rgas*T)
        To = T*(1.0 + (gam-1)*0.5*mach*mach)
        po = p*((To/T)**(gam/(gam-1.0)))
        
        if nk > 1:
                dudx = np.zeros([ni, nj, nk])
                dudy = np.zeros([ni, nj, nk])
                
                dvdx = np.zeros([ni, nj, nk])
                dvdy = np.zeros([ni, nj, nk])
                
                dwdx = np.zeros([ni, nj, nk])
                dwdy = np.zeros([ni, nj, nk])
                
                # Loop over the third dimension (k) to compute gradients for each layer
                for k in range(nk):
                        dudx[:,:,k], dudy[:,:,k] = grad(u[:,:,k], x, y)
                        dvdx[:,:,k], dvdy[:,:,k] = grad(v[:,:,k], x, y)
                        dwdx[:,:,k], dwdy[:,:,k] = grad(w[:,:,k], x, y)

        else:
                # For a 2D case (nk == 1), create 2D arrays to store the gradients
                dudx = np.zeros([ni, nj])
                dudy = np.zeros([ni, nj])
                
                dvdx = np.zeros([ni, nj])
                dvdy = np.zeros([ni, nj])
                
                dwdx = np.zeros([ni, nj])
                dwdy = np.zeros([ni, nj])
                
                # Loop over the 2D grid (k dimension is absent here)
                for k in range(nk):
                        # You don't need to slice the arrays with `k` because it's 2D now
                        dudx[:,:], dudy[:,:] = grad(u[:,:], x, y)
                        dvdx[:,:], dvdy[:,:] = grad(v[:,:], x, y)
                        dwdx[:,:], dwdy[:,:] = grad(w[:,:], x, y)
                
        vortz = dvdx - dudy
        
        vortx = dwdy
        vorty = -dwdx
        
        vort_stretch = vortx*(dudx)#+dvdx+dwdx)+vorty*(dudy+dvdy+dwdy)
        
        a = area(x,y)

        flo[ib]['ro'] = ro
        flo[ib]['ru'] = ru
        flo[ib]['rv'] = rv
        flo[ib]['rw'] = rw
        flo[ib]['Et'] = Et

        flo[ib]['p'] = p
        flo[ib]['u'] = u
        flo[ib]['v'] = v
        flo[ib]['w'] = w
        flo[ib]['T'] = T
        flo[ib]['s'] = s
        flo[ib]['vortx'] = vortx
        flo[ib]['vorty'] = vorty
        flo[ib]['vortz'] = vortz
        flo[ib]['vort_stretch'] = vort_stretch

        flo[ib]['po'] = po
        flo[ib]['To'] = To
        flo[ib]['mach'] = mach
        flo[ib]['mu'] = mu
        flo[ib]['area'] = a

    return flo,blk

def read_grid_lr(casename):

    grid = {} 
    blk = {}
    
    path = os.path.join(os.getcwd(),casename)
    blockdims = os.path.join(path,'blockdims.txt')
    bijk = np.loadtxt(blockdims,dtype=np.int32)
    #print(len(np.shape(bijk)))
    if( len(np.shape(bijk))==1 ):
        NB = 1
    else:
        NB,_ = np.shape(bijk)

    for ib in range(NB):
        blk[ib] = {}
        if(NB==1):
            ni,nj,nk = bijk[:]
        else:
            ni,nj,nk = bijk[ib,:]
        
        grid_file = 'grid_' + str(ib+1) + '.txt'        
        grid_file_path = os.path.join(path,grid_file)        
        
        grid = np.loadtxt(grid_file_path)
        #print(np.shape(grid))
        
        x=np.reshape(grid[:,0],[ni,nj],order='F')
        y=np.reshape(grid[:,1],[ni,nj],order='F')

        x = x[::2, ::2]
        y = y[::2, ::2]
        
        blk[ib]['x'] = x
        blk[ib]['y'] = y
        


    return  blk

def read_case_lr(casename):
    
    NI = {}
    NJ = {}
    case = {}
    blk = {}
    next_block = {}
    next_patch = {}
    cor_type = {}
    corner = {}
    bcs = {}
    gas = {}
    solver = {}
   
    basedir = os.getcwd()
    path = os.path.join(basedir,casename)
    
    cpu = False
    gpu = False
    
    cpu_file = 'input_cpu.txt'          
    cpu_file_path = os.path.join(path,cpu_file)
    
    gpu_file = 'input_gpu.txt'          
    gpu_file_path = os.path.join(path,gpu_file)
       
    if(os.path.exists(cpu_file_path)):
       #print('cpu input file found') 
       cpu = True
       
    if(os.path.exists(gpu_file_path)):
       #print('gpu input file found') 
       gpu = True
    
    if(cpu and gpu):
       #print('defaulting to gpu version')
       cpu = False           
    
    
    if(cpu):
        # CPU input
        f = open(cpu_file_path, 'r')
        temp = np.fromstring(f.readline(),dtype=int,sep=' ')
        NB = temp[0]
        nprocs=0
        npoints=0
        for i in range(NB):
            ib = i + 1
        
            nijk = np.fromstring(f.readline(),dtype=int,sep=' ')
            nijk_procs = np.fromstring(f.readline(),dtype=int,sep=' ')
            ptch = np.fromstring(f.readline(),dtype=int,sep=' ')
            
            #print(nijk[2])
            
            ni = nijk[0]
            nj = nijk[1]
            nk = nijk[2]
            
            npoints = npoints + ni*nj*nk
            
            niproc = nijk_procs[0]
            njproc = nijk_procs[1]
            nkproc = nijk_procs[2]
            
            nprocs = nprocs + niproc*njproc*nkproc
            
            im = ptch[0]
            ip = ptch[1]
            jm = ptch[2]
            jp = ptch[3]
            
            next_block[ib] = {}
            next_patch[ib] = {}
                    
            next_block[ib]['im']=0
            next_block[ib]['ip']=0
            next_block[ib]['jm']=0
            next_block[ib]['jp']=0
                                 
            next_patch[ib]['im']=im
            next_patch[ib]['ip']=ip
            next_patch[ib]['jm']=jm
            next_patch[ib]['jp']=jp
                    
            if (im == 0):
                temp = np.fromstring(f.readline(),dtype=int,sep=' ')
                next_block[ib]['im']= temp[0]
                next_patch[ib]['im']= temp[1]            
            if (ip == 0):
                temp = np.fromstring(f.readline(),dtype=int,sep=' ')
                next_block[ib]['ip']= temp[0]
                next_patch[ib]['ip']= temp[1]            
            if (jm == 0):
                temp = np.fromstring(f.readline(),dtype=int,sep=' ')
                next_block[ib]['jm']= temp[0]
                next_patch[ib]['jm']= temp[1]            
            if (jp == 0):
                temp = np.fromstring(f.readline(),dtype=int,sep=' ')
                next_block[ib]['jp']= temp[0]
                next_patch[ib]['jp']= temp[1]            
                
            NI[ib]=ni
            NJ[ib]=nj
        
        # read corners
        temp = np.fromstring(f.readline(),dtype=int,sep=' ')
        ncorner = temp[0]
        for n in range(ncorner):
            cor_type[n]=0
            temp = np.fromstring(f.readline(),dtype=int,sep=' ')
            corner[n] = {}
            corner[n]['Nb'] = temp[0]
            cor_type[n]     = temp[1]
                                
            corner[n]['block'] = {}
            corner[n]['i'] = {}
            corner[n]['j'] = {}
            for m in range(corner[n]['Nb']):
                temp = np.fromstring(f.readline(),dtype=int,sep=' ')
                ib = temp[0]
                ic = temp[1]            
                jc = temp[2]
                
                corner[n]['block'][m] =ib
                corner[n]['i'][m]     =ic
                corner[n]['j'][m]     =jc

        solver['ni'] = ni
        solver['nj'] = nj
        solver['nk'] = nk
        
    # read rest of file
    # check these are ok for your case!
        
        #nsteps, nwrite, ncut    
        temp = np.fromstring(f.readline(),dtype=int,sep=' ') 
        solver['niter']  = temp[0]
        solver['nwrite'] = temp[1]
        solver['ncut']   = temp[2]
        
        #cfl, filter coefficient, ifsplit, ifsat, ifLES, [don't use rest]
        temp = np.fromstring(f.readline(),dtype=float,sep=' ')  
        solver['cfl']     = temp[0]
        solver['sigma']   = temp[1]
        solver['ifsplit'] =   int(temp[2])
        solver['ifsat']   =   int(temp[3])
        solver['ifLES']   =   int(temp[4])
            
        #bcs
        temp = np.fromstring(f.readline(),dtype=float,sep=' ')   
        bcs['Toin']    = temp[0]
        bcs['Poin']    = temp[1]
        bcs['pexit']   = temp[2]
        bcs['vin']     = temp[3]
        bcs['alpha']   = temp[4]
        bcs['cax']     = temp[5]
        bcs['aturb']   = temp[6]
        bcs['lturb']   = temp[7]
        bcs['ilength'] =   int(temp[8])
        bcs['radprof'] =   int(temp[9])
        bcs['gamma'] = 0.0    
        bcs['g_z'] = 0.0
        
        #gas props
        temp = np.fromstring(f.readline(),dtype=float,sep=' ')   
        gas['gamma']    = temp[0]
        gas['cp']       = temp[1]
        gas['mu_ref']   = temp[2]
        gas['mu_tref']  = temp[3]
        gas['mu_cref']  = temp[4]
        gas['pr']       = temp[5]
        
        #span, expan_factor
        temp = np.fromstring(f.readline(),dtype=float,sep=' ')   
        solver['span']   = temp[0]
        solver['fexpan'] = temp[1]
        
        # irestart, istats
        temp = np.fromstring(f.readline(),dtype=int,sep=' ')  
        solver['irestart'] = temp[0]
        solver['istats']   = temp[1]  
        
        # number of inlets
        temp = f.readline()  
        
        # number of blocks in inlet block
        temp = f.readline()  
        
        # blocks in inlet block
        temp = f.readline()  
        
        # input for stability analysis    
        temp = f.readline()  

        # input for incoming boundary layer and adiabatic/isothermal wall
        temp = np.fromstring(f.readline(),dtype=float,sep=' ')  

        bcs['twall'] = temp[2]
        
        f.close()

        solver['version'] = 'cpu'
        
    if(gpu):
        # GPU input
        f = open(gpu_file_path, 'r')
        temp = np.fromstring(f.readline(),dtype=int,sep=' ')
        NB = temp[0]
        solver['nkproc'] = temp[1]
        npoints=0
        for ib in range(NB):
            nijk = np.fromstring(f.readline(),dtype=int,sep=' ')
            ptch = np.fromstring(f.readline(),dtype=int,sep=' ')
             
            ni = nijk[0]
            nj = nijk[1]
            nk = nijk[2]
            
            npoints = npoints + ni*nj*nk
             
            im = ptch[0]
            ip = ptch[1]
            jm = ptch[2]
            jp = ptch[3]
            
            next_block[ib] = {}
            next_patch[ib] = {}
                    
            next_block[ib]['im']=0
            next_block[ib]['ip']=0
            next_block[ib]['jm']=0
            next_block[ib]['jp']=0
                                 
            next_patch[ib]['im']=im
            next_patch[ib]['ip']=ip
            next_patch[ib]['jm']=jm
            next_patch[ib]['jp']=jp
                    
            if (im == 0):
                temp = np.fromstring(f.readline(),dtype=int,sep=' ')
                next_block[ib]['im']= temp[0]
                next_patch[ib]['im']= temp[1]            
            if (ip == 0):
                temp = np.fromstring(f.readline(),dtype=int,sep=' ')
                next_block[ib]['ip']= temp[0]
                next_patch[ib]['ip']= temp[1]            
            if (jm == 0):
                temp = np.fromstring(f.readline(),dtype=int,sep=' ')
                next_block[ib]['jm']= temp[0]
                next_patch[ib]['jm']= temp[1]            
            if (jp == 0):
                temp = np.fromstring(f.readline(),dtype=int,sep=' ')
                next_block[ib]['jp']= temp[0]
                next_patch[ib]['jp']= temp[1]            
                
            NI[ib]=ni
            NJ[ib]=nj
        
        # read corners
        temp = np.fromstring(f.readline(),dtype=int,sep=' ')
        ncorner = temp[0]
        for n in range(ncorner):
            cor_type[n]=0
            temp = np.fromstring(f.readline(),dtype=int,sep=' ')
            corner[n] = {}
            corner[n]['Nb'] = temp[0]
            cor_type[n]     = temp[1]
                                
            corner[n]['block'] = {}
            corner[n]['i'] = {}
            corner[n]['j'] = {}
            for m in range(corner[n]['Nb']):
                temp = np.fromstring(f.readline(),dtype=int,sep=' ')
                ib = temp[0]
                ic = temp[1]            
                jc = temp[2]
                
                corner[n]['block'][m] =ib
                corner[n]['i'][m]     =ic
                corner[n]['j'][m]     =jc
                
                
        # number of block groups
        temp = np.fromstring(f.readline(),dtype=int,sep=' ')    
        block_groups = temp[0]*[None]
        for n in range(len(block_groups)):
            # number of blocks in block group
            temp = np.fromstring(f.readline(),dtype=int,sep=' ')    
            block_groups[n] = {}
            # blocks in block group    
            temp = np.fromstring(f.readline(),dtype=int,sep=' ')    
            block_groups[n]['blocks'] = temp
        
        solver['nk'] = nk
        
    # read rest of file
        
        #nsteps, nwrite, ncut    
        temp = np.fromstring(f.readline(),dtype=int,sep=' ') 
        solver['niter']  = temp[0]
        solver['nwrite'] = temp[1]
        solver['ncut']   = temp[2]
        
        #cfl, filter coefficient, ifsplit, ifsat, ifLES, [don't use rest]
        temp = np.fromstring(f.readline(),dtype=float,sep=' ')  
        solver['cfl']     = temp[0]
        solver['sigma']   = temp[1]
        solver['block_groups'] = block_groups
            
        #bcs
        temp = np.fromstring(f.readline(),dtype=float,sep=' ')   
        bcs['Toin']    = temp[0]
        bcs['Poin']    = temp[1]
        bcs['pexit']   = temp[2]
        bcs['vin']     = temp[3]
        bcs['alpha']   = temp[4]
        bcs['gamma']   = temp[5]
        bcs['cax']     = 1.0
        bcs['aturb']   = temp[6]
        bcs['lturb']   = 1.0
        bcs['ilength'] =   int(temp[7])
        bcs['radprof'] =   int(temp[8])
        bcs['g_z'] = 0.0
        
        #gas props
        temp = np.fromstring(f.readline(),dtype=float,sep=' ')   
        gas['gamma']    = temp[0]
        gas['cp']       = temp[1]
        gas['mu_ref']   = temp[2]
        gas['mu_tref']  = temp[3]
        gas['mu_cref']  = temp[4]
        gas['pr']       = temp[5]
        
        #span, expan_factor
        temp = np.fromstring(f.readline(),dtype=float,sep=' ')   
        solver['span']   = temp[0]
        solver['fexpan'] = temp[1]
        
        # irestart, istats
        temp = np.fromstring(f.readline(),dtype=int,sep=' ')  
        solver['irestart'] = temp[0]
        solver['istats']   = temp[1]  
        
        bcs['twall'] = -1
        
        f.close()
       
        solver['npp'] = 1
        solver['version'] = 'gpu'

    # read grid
    blk = read_grid_lr(casename)
    
    case = {}
    
    case['blk'] = blk
    case['next_block'] = next_block
    case['next_patch'] = next_patch
    case['corner'] = corner
    case['bcs'] = bcs
    case['gas'] = gas
    case['solver'] = solver
    case['casename'] = casename
   
    return case

def read_flo_lr(casename):
    
    
    flo = {}
        
    
    path = os.getcwd()
    
    # get case details  
    case = read_case_lr(casename)
    
    # unpack case
    blk = case['blk']
      
    # get solver version
    version = case['solver']['version']    

    # get gas props
    gam     = case['gas']['gamma']
    cp      = case['gas']['cp']
    mu_ref  = case['gas']['mu_ref']
    mu_tref = case['gas']['mu_tref']
    mu_cref = case['gas']['mu_cref']
    pr      = case['gas']['pr']
    cv = cp/gam
    rgas = cp-cv     

    for ib in range(len(blk)):
        
        x = blk[ib]['x']
        y = blk[ib]['y']
        flo[ib] = {}
          
        ni,nj = np.shape(blk[ib]['x'])
        nk = case['solver']['nk']

        #ni = int(np.ceil(ni/2))
        #nj = int(np.ceil(nj/2))
        nk = int(np.ceil(nk/2))

        if(nk>1):
           ro = np.zeros([ni,nj,nk])
           ru = np.zeros([ni,nj,nk])
           rv = np.zeros([ni,nj,nk])
           rw = np.zeros([ni,nj,nk])
           Et = np.zeros([ni,nj,nk])
        else:
           ro = np.zeros([ni,nj])
           ru = np.zeros([ni,nj])
           rv = np.zeros([ni,nj])
           rw = np.zeros([ni,nj])
           Et = np.zeros([ni,nj])
        
    
        if version == 'cpu':
            flow_name = 'lro2_' + str(ib+1)
            ind_name =  'lrd2_' + str(ib+1)
            
            flow_file = os.path.join(path,casename,flow_name)
            ind_file = os.path.join(path,casename,ind_name)
            
            f = open(flow_file,'rb')
            g = open(ind_file,'rb')
            
            q   = np.fromfile(f,dtype='float64',count=-1)
            ind = np.fromfile(g,dtype='uint32',count=-1)
            
            f.close()
            g.close
            
            N = int(len(q)/5)
            M = int(len(ind)/3)
            print(N,M)
            q = np.reshape(q,[5,N],order='F') # make sure to reshape with fortran rule!
            ind = np.reshape(ind,[3,M],order='F') # make sure to reshape with fortran rule!
            
            #for n in range(M):
                #print(ind[0,n], ind[1,n])

            #breakpoint()
            
            if(nk>1):
                for n in range(M):
                    i = int((ind[0,n]-1)/2)
                    j = int((ind[1,n]-1)/2)
                    k = int((ind[2,n]-1)/2)
                    ro[i,j,k] = q[0,n]
                    ru[i,j,k] = q[1,n]
                    rv[i,j,k] = q[2,n]
                    rw[i,j,k] = q[3,n]
                    Et[i,j,k] = q[4,n]
            else:
                for n in range(M):
                    i = int((ind[0,n]-1)/2)
                    j = int((ind[1,n]-1)/2)
                    if i <= ni and j <= nj:
                        ro[i,j] = q[0,n]
                        ru[i,j] = q[1,n]
                        rv[i,j] = q[2,n]
                        rw[i,j] = q[3,n]
                        Et[i,j] = q[4,n]
                    else:
                        pass
                    
        elif version == 'gpu':
        
            flow_name = 'flow_' + str(ib+1)
            rans_name = 'rans_' + str(ib+1)
            
            flow_file = os.path.join(path,casename,flow_name)
            rans_file = os.path.join(path,casename,rans_name)
            
            f = open(flow_file,'rb')
            q   = np.fromfile(f,dtype='float64',count=ni*nj*nk*5)
            f.close()

            if(os.path.exists(rans_file)): 
                f = open(rans_file,'rb')
                v   = np.fromfile(f,dtype='float64',count=ni*nj)
                f.close()
                mut_model = np.reshape(v,[ni,nj,1],'F')
            else:
                mut_model = np.zeros([ni,nj,1])
                        
            q = np.reshape(q,[5,ni,nj,nk],order='F') # make sure to reshape with fortran rule!
            ro = q[0,:,:,:]
            ru = q[1,:,:,:]
            rv = q[2,:,:,:]
            rw = q[3,:,:,:]
            Et = q[4,:,:,:]
            
        
        # get derived quantities
        u = ru/ro
        v = rv/ro
        w = rw/ro
        p = (gam-1.0)*(Et - 0.5*(u*u + v*v + w*w)*ro)
        T = p/(ro*rgas)
        mu = (mu_ref)*( ( mu_tref + mu_cref )/( T + mu_cref ) )*((T/mu_tref)**1.5)  
        alpha = np.arctan2(v,u)*180.0/np.pi
        s = cp*np.log(T/300) - rgas*np.log(p/1e5)
        vel = np.sqrt(u*u + v*v + w*w)
        mach = vel/np.sqrt(gam*rgas*T)
        To = T*(1.0 + (gam-1)*0.5*mach*mach)
        po = p*((To/T)**(gam/(gam-1.0)))
        
        if nk > 1:
                dudx = np.zeros([ni, nj, nk])
                dudy = np.zeros([ni, nj, nk])
                
                dvdx = np.zeros([ni, nj, nk])
                dvdy = np.zeros([ni, nj, nk])
                
                dwdx = np.zeros([ni, nj, nk])
                dwdy = np.zeros([ni, nj, nk])
                
                # Loop over the third dimension (k) to compute gradients for each layer
                for k in range(nk):
                        dudx[:,:,k], dudy[:,:,k] = grad(u[:,:,k], x, y)
                        dvdx[:,:,k], dvdy[:,:,k] = grad(v[:,:,k], x, y)
                        dwdx[:,:,k], dwdy[:,:,k] = grad(w[:,:,k], x, y)

        else:
                # For a 2D case (nk == 1), create 2D arrays to store the gradients
                dudx = np.zeros([ni, nj])
                dudy = np.zeros([ni, nj])
                
                dvdx = np.zeros([ni, nj])
                dvdy = np.zeros([ni, nj])
                
                dwdx = np.zeros([ni, nj])
                dwdy = np.zeros([ni, nj])
                
                # Loop over the 2D grid (k dimension is absent here)
                for k in range(nk):
                        # You don't need to slice the arrays with `k` because it's 2D now
                        dudx[:,:], dudy[:,:] = grad(u[:,:], x, y)
                        dvdx[:,:], dvdy[:,:] = grad(v[:,:], x, y)
                        dwdx[:,:], dwdy[:,:] = grad(w[:,:], x, y)
                
        vortz = dvdx - dudy
        
        vortx = dwdy
        vorty = -dwdx
        
        vort_stretch = vortx*(dudx)#+dvdx+dwdx)+vorty*(dudy+dvdy+dwdy)
        
        a = area(x,y)

        flo[ib]['ro'] = ro
        flo[ib]['ru'] = ru
        flo[ib]['rv'] = rv
        flo[ib]['rw'] = rw
        flo[ib]['Et'] = Et

        flo[ib]['p'] = p
        flo[ib]['u'] = u
        flo[ib]['v'] = v
        flo[ib]['w'] = w
        flo[ib]['T'] = T
        flo[ib]['s'] = s
        flo[ib]['vortx'] = vortx
        flo[ib]['vorty'] = vorty
        flo[ib]['vortz'] = vortz
        flo[ib]['vort_stretch'] = vort_stretch

        flo[ib]['po'] = po
        flo[ib]['To'] = To
        flo[ib]['mach'] = mach
        flo[ib]['mu'] = mu
        flo[ib]['area'] = a

    return flo,blk

def boundary_layer_thickness(u, y, u_inf):
    """
    Calculate the boundary layer thickness for the entire flowfield where the velocity reaches 99% of the freestream velocity.
    
    Parameters:
    u (numpy array): 2D Velocity field
    y (numpy array): 2D Corresponding y-coordinates
    u_inf (numpy array): 1D Freestream velocity for each x-coordinate
    
    Returns:
    numpy array: Boundary layer thickness for each x-coordinate
    """
    bl_thickness = np.zeros(u.shape[0])
    for i in range(u.shape[0]):
        for j in range(u.shape[1]):
            if u[i, j] >= 0.99 * u_inf[i]:
                bl_thickness[i] = y[i, j]
                break
        else:
            bl_thickness[j] = y[i, -1]

    return bl_thickness

def displacement_thickness(u, y, u_inf):
    """
    Calculate the displacement thickness for the entire flowfield.
    
    Parameters:
    u (numpy array): 2D Velocity field
    y (numpy array): 2D Corresponding y-coordinates
    u_inf (numpy array): 1D Freestream velocity for each x-coordinate
    
    Returns:
    numpy array: Displacement thickness for each x-coordinate
    """
    delta_star = np.zeros(u.shape[0])
    for i in range(u.shape[0]):
        integrand = (1 - u[i, :] / u_inf[i])
        delta_star[i] = np.trapz(integrand, y[i, :])
    return delta_star

def momentum_thickness(u, y, u_inf):
    """
    Calculate the momentum thickness for the entire flowfield.
    
    Parameters:
    u (numpy array): 2D Velocity field
    y (numpy array): 2D Corresponding y-coordinates
    u_inf (numpy array): 1D Freestream velocity for each x-coordinate
    
    Returns:
    numpy array: Momentum thickness for each x-coordinate
    """
    theta = np.zeros(u.shape[0])
    for i in range(u.shape[0]):
        integrand = (1 - u[i, :] / u_inf[i]) * (u[i, :] / u_inf[i])
        theta[i] = np.trapz(integrand, y[i, :])
    return theta

def write_blockdims(output_dir, L, H, H2, ywall, ni, nj, xtrip, clsutering=False):
    """
    Generates a grid of block dimensions and writes them to a file.

    Parameters:
    output_dir (str): The directory where the output file will be saved.
    L (float, optional): The length of the block. Default is 1.
    H (float): The initial height of the block.
    H2 (float): The final height of the block.
    ywall (float): The y-coordinate of the wall.
    ni (int): The number of grid points in the x-direction.
    nj (int): The number of grid points in the y-direction.

    Returns:
    x,y (numpy arrays): The x and y coordinates of the grid.
    """
    x = np.zeros((ni, nj))
    y = np.zeros((ni, nj)) 

    fi = np.linspace(0, 1, ni)

    # Add a liniar ramp to the top wall
    for i in range(ni):
        xnow = fi[i] * L
        yprof = H +fi[i]*(H2-H)
        fy_expan = fexpan(yprof / ywall, nj)
        fj = spacing(nj, fy_expan, 0)
        for j in range(nj):
            x[i, j] = xnow
            y[i, j] = yprof * fj[j]

    # Write block dimensions to file
    with open(f'{output_dir}/blockdims.txt', 'w', encoding="ascii") as fid2:
        fid2.write(f"{ni} {nj} {1}\n")

    return x, y

def write_grid(output_dir, x, y, ni, nj):
    """
    Writes the grid to a file.

    Parameters:
    output_dir (str): The directory where the output file will be saved.
    x (numpy array): The x-coordinates of the grid.
    y (numpy array): The y-coordinates of the grid.

    Returns:
    None
    """
    with open(f'{output_dir}/grid_1.txt', 'w', encoding="ascii") as fid:
        for j in range(nj):
            for i in range(ni):
                fid.write(f"{x[i, j]:20.16e} {y[i, j]:20.16e}\r\n")
        fid.write("\n") # Add a newline at the end of the file

def write_freestream(output_dir, x_arr, xs_in, xe_in, xs_K, xe_K, xs_APG, xe_APG, K, vin, cp, Toin, Poin, gamma, mu_ref):
    """
    Writes the freestream conditions to a file.

    Parameters:
    output_dir (str): The directory where the output file will be saved.
    x_arr (numpy.ndarray): Array of x-coordinates.
    xs_in (float): Start x-coordinate for the initial condition.
    xe_in (float): End x-coordinate for the initial condition.
    xs_K (float): Start x-coordinate for the K region.
    xe_K (float): End x-coordinate for the K region.
    K (float): Constant used in the velocity calculation in the K region.
    vin (float): Initial velocity.
    cp (float): Specific heat at constant pressure.
    Toin (float): Total temperature.
    Poin (float): Total pressure.
    gamma (float): Ratio of specific heats.
    mu_ref (float): Reference viscosity.


    Returns:
    p_arr[-1] (float): The pressure at the last x-coordinate.
    """
    gm1 = gamma - 1.0
    R_gas = cp*(1-(1/gamma))
    ro_ref = Poin/(R_gas*Toin)
    gm1 = gamma -1
    nu_ref = mu_ref/ro_ref

    vel_arr = np.zeros_like(x_arr)
    p_arr = np.zeros_like(x_arr)

    #set the free stream conditions
    for x in x_arr:
        
        if xs_in <= x < xe_in:
            u = vin
            vstarsq = (u/np.sqrt(cp*Toin))**2

            M = np.sqrt((vstarsq)/(gm1*(1-0.5*vstarsq)))
            p = Poin*(1+0.5*gm1*M**2)**(-gamma/gm1)

            vel_arr[x_arr == x] = u
            p_arr[x_arr == x] = p

        elif xs_K <= x < xe_K:
            u=((1/vin)-(K*(x-xs_K)/(nu_ref)))**(-1)
            vstarsq = (u/np.sqrt(cp*Toin))**2

            M = np.sqrt((vstarsq)/(gm1*(1-0.5*vstarsq)))

            #print(u,vstarsq, M)

            p = Poin*(1+0.5*gm1*M**2)**(-gamma/gm1)

            vel_arr[x_arr == x] = u
            p_arr[x_arr == x] = p

            vlast = u
        
        elif xs_APG <= x <= xe_APG:
            u=((1/vlast)-((-K/2)*(x-xs_APG)/(nu_ref)))**(-1)
            vstarsq = (u / np.sqrt(cp * Toin)) ** 2

            M = np.sqrt((vstarsq) / (gm1 * (1 - 0.5 * vstarsq)))
            p = Poin * (1 + 0.5 * gm1 * M ** 2) ** (-gamma / gm1)

            vel_arr[x_arr == x] = u
            p_arr[x_arr == x] = p
        
    #plt.plot(x_arr, vel_arr, label='Velocity')
    plt.show()
            
    with open(f'{output_dir}/freestream.txt', 'w', encoding="ascii") as fidfree:
        fidfree.write(f"{int(len(x_arr))}\r\n")
        for i in range(len(x_arr)):
            fidfree.write(f"{x_arr[i]:20.16} {vel_arr[i]:20.16e} {p_arr[i]:20.16e}\r\n")
    
    return p_arr[-1]

def write_inlet_bl(output_dir, Toin, Poin, vin, cp, gamma,rgas, theta_desired, theta_inlet, x, y):
    """
    Generates and writes the inlet boundary layer profile for a given set of parameters.
    Parameters:
    output_dir (str): Directory where the input and output files will be stored.
    Toin (float): Total temperature at the inlet.
    Poin (float): Total pressure at the inlet.
    vin (float): Velocity at the inlet.
    cp (float): Specific heat at constant pressure.
    gamma (float): Ratio of specific heats (Cp/Cv).
    theta_desired (float): Desired momentum thickness.
    theta_inlet (float): inlet momentum thickness
    x (numpy.ndarray): X-coordinates of the grid.
    y (numpy.ndarray): Y-coordinates of the grid.
    Returns:
    None
    """

    gm1 = gamma-1

    #write the input file for the boundary layer solver
    with open(f'{output_dir}/input_blasius.txt', 'w', encoding="ascii") as fidfree:
        fidfree.write("Toin, vin, cp, gam, Pr, c2, N, lim \r\n")
        fidfree.write(f"{Toin} {vin} {cp} {gamma} {0.72} {110.4} {100000} {10.0}")

    #run the boundary layer solver blasius

    result = subprocess.run(
        "source ~/.bashrc && mpirun -n 1 blasius",
        shell=True, executable="/bin/bash",
        cwd=os.path.abspath(output_dir),
        capture_output=True, text=True
    )

    #read the output from the boundary layer solver
    with open(f'{output_dir}/blasius_output.txt', 'r', encoding="ascii") as fid:
        data = fid.readlines()
    
    # extract the data
    prof_data = data[1:-2]
    prof_data = [x.split() for x in prof_data]

    prof_data = np.array(prof_data).T

    eta = np.array([float(x) for x in prof_data[0]]) # wall distance
    u = np.array([float(x) for x in prof_data[1]])  # velocity
    T = np.array([float(x) for x in prof_data[2]]) #temperature

    # define grid data
    grid_y = y[0,:]

    y = np.array([float(x) for x in prof_data[0]]) # wall distance
    y2 = np.array([float(x) for x in prof_data[1]])  # velocity
    y4 = np.array([float(x) for x in prof_data[2]]) #temperature


    theta = float(data[-1].split()[-1]) #momentum thickness

    # scale blasius solution to desired momentum thickness and U_inf
    y_vals = eta*(theta_desired/theta)

    Tinf = (Toin - vin**2/(2*cp))
    Minf = np.sqrt((2/(gm1)) *(Toin/Tinf - 1))
    pofunc = (Toin/Tinf)**(gamma/gm1)

    vel_prof = np.zeros_like(grid_y)
    T_prof = np.zeros_like(grid_y)
    To_prof = np.zeros_like(grid_y)
    p_prof = np.zeros_like(grid_y)
    po_prof = np.zeros_like(grid_y)
    M_prof = np.zeros_like(grid_y)
    nj = len(grid_y)

    for j in range(1,nj):
        if grid_y[j] > y_vals[-1]:
            vel_prof[j] = 1.0
            po_prof[j] = 1.0
            To_prof[j] = 1.0
            M_prof[j] = Minf
            T_prof[j] = 1.0
        else:
            i=0
            while y_vals[i]<grid_y[j]:
                i = i+1

            frac = (grid_y[j] - y_vals[i - 1]) / (y_vals[i] - y_vals[i - 1])
            vel_prof[j] = y2[i - 1] + frac * (y2[i] - y2[i - 1])
            Tnow = y4[i - 1] + frac * (y4[i] - y4[i - 1])
            Mnow = vel_prof[j] * Minf / np.sqrt(Tnow)
            po_prof[j] = (1.0 + 0.5 * (gm1) * Mnow ** 2) ** (gamma / (gm1)) / pofunc
            To_prof[j] = Tnow * (Tinf / Toin) * (1.0 + 0.5 * (gamma - 1.0) * Mnow ** 2)
            T_prof[j] = Tnow
            M_prof[j] = Mnow

    vel_prof[0] = 0.0
    po_prof[0] = 1/pofunc
    To_prof[0] = To_prof[1]

    T_prof[0] = T_prof[1]
    M_prof[0] = 0.0

    U = vel_prof * vin
    To = To_prof *Toin
    T = T_prof * Tinf

    ro_ref = Poin/(rgas*Toin)
    ru2_ref = ro_ref*vin**2
    po = po_prof*Poin
    
    M = M_prof
    p = po*(1+0.5*gm1*M**2)**(-gamma/gm1)
    p_prof = po_prof*(1+0.5*gm1*M**2)**(-gamma/gm1)
    ro = p/(rgas*T)

    # Plotting the profiles
    fig, axs = plt.subplots(2, 3, figsize=(18, 12), sharey=True)

    axs[0, 0].plot(vel_prof, grid_y, label='Velocity Profile')
    axs[0, 0].set_xlabel('V/Vinf')
    axs[0, 0].set_ylabel('y')

    axs[0, 1].plot(T_prof, grid_y, label='Temperature Profile')
    axs[0, 1].set_xlabel('T/Tinf')
    axs[0, 1].set_ylabel('y')

    axs[0, 2].plot(To_prof, grid_y, label='Total Temperature Profile')
    axs[0, 2].set_xlabel('To/Toin')
    axs[0, 2].set_ylabel('y')

    axs[1, 0].plot(p_prof, grid_y, label='Pressure Profile')
    axs[1, 0].set_xlabel('P/Poin')
    axs[1, 0].set_ylabel('y')

    axs[1, 1].plot(po_prof, grid_y, label='Total Pressure Profile')
    axs[1, 1].set_xlabel('Po/Poin')
    axs[1, 1].set_ylabel('y')

    axs[1, 2].plot(M_prof, grid_y, label='Mach Number Profile')
    axs[1, 2].set_xlabel('M')
    axs[1, 2].set_ylabel('y')

    plt.tight_layout()
    plt.show()

    #output profiles to file
    with open(f'{output_dir}/inlet_bl.txt', 'w', encoding="ascii") as fidfree:
        fidfree.write(f"{int(len(grid_y))} {theta_inlet}\r\n")
        for i in range(len(grid_y)):
            fidfree.write(f"{grid_y[i]:20.16e} {U[i]:20.16e} {To[i]:20.16e} {T[i]:20.16e} {po[i]:20.16e} {p[i]:20.16e} {ro[i]:20.16e} {M[i]:20.16e}\r\n")

def write_trip(output_dir, ifLEtrip, tripMode, xtrip, trip_scale, nStepTrip, maxStepTrip,
               BR_cool=None, DR_cool=None, theta_cool=None, beta_cool=None,
               p0_cool=None, T0_cool=None, trip_pitch=None):
    """
    Writes trip.txt.
    Line 1:  ifLEtrip  trip_mode  xtrip  trip_scale  [trip_pitch]
    Line 2:  nStepTrip  maxStepTrip
    Line 3:  BR_cool  DR_cool  theta_cool  beta_cool   (modes 3,4 only)
    Line 4:  p0_cool  T0_cool                          (modes 3,4 only)
    """
    with open(f'{output_dir}/trip.txt', 'w', encoding="ascii") as fidtrip:
        line1 = f"{ifLEtrip} {tripMode} {xtrip} {trip_scale}"
        if trip_pitch is not None:
            line1 += f" {trip_pitch}"
        fidtrip.write(line1 + "\n")
        fidtrip.write(f"{nStepTrip} {maxStepTrip}\n")
        if tripMode in (3, 4):
            fidtrip.write(f"{BR_cool} {DR_cool} {theta_cool} {beta_cool}\n")
            fidtrip.write(f"{p0_cool} {T0_cool}\n")

def find_bconds(prop,geom):
    """
    Calculate boundary conditions for inlet and exit blocks.
    Parameters:
    prop (dict): Dictionary containing properties for each block.
                    Expected keys are 'po', 'To', 'ro', 'mu', 'v', 'u', 'p'.
    geom (dict): Dictionary containing geometry for each block.
                    Expected key is 'x'.
    Returns:
    dict: A dictionary containing the following keys:
        - 'p0_inlet': Mean total pressure at the inlet.
        - 'T0_inlet': Mean total temperature at the inlet.
        - 'p_exit': Mean static pressure at the exit.
        - 'ro_exit': Mean density at the exit.
        - 'mu_exit': Mean dynamic viscosity at the exit.
        - 'nu_exit': Kinematic viscosity at the exit.
        - 'alpha': Mean flow angle at the inlet.
        - 'nu_inlet': Kinematic viscosity at the inlet.
        - 'ro_inlet': Mean density at the inlet.
        - 'mu_inlet': Mean dynamic viscosity at the inlet.
    """

    inlet_blocks=[0]
    xinlet = -1

    p0_inlet = 0
    T0_inlet = 0
    ro_inlet = 0
    mu_inlet = 0
    alpha = 0
    n = 0
    for iblk in inlet_blocks:
        ni = len(geom[iblk]['x'])
        nj = len(geom[iblk]['x'][0])

        x=geom[iblk]['x'][:,0]
        i_inlet = np.argmin(np.abs(x-xinlet))

        for j in range(10,nj-10):
            
            p0_inlet = p0_inlet + (prop[iblk]['po'][i_inlet, j])
            T0_inlet = T0_inlet + (prop[iblk]['To'][i_inlet, j])
            ro_inlet = ro_inlet + (prop[iblk]['ro'][i_inlet, j])
            mu_inlet = mu_inlet + (prop[iblk]['mu'][i_inlet, j])


            alpha = alpha + np.arctan(prop[iblk]['v'][i_inlet, j]/prop[iblk]['u'][i_inlet, j])
            n = n+1

    p0_inlet = np.mean(p0_inlet/n)
    T0_inlet = np.mean(T0_inlet/n)
    alpha = np.mean(alpha/n)
    ro_inlet = np.mean(ro_inlet/n)
    mu_inlet = np.mean(mu_inlet/n)
    nu_inlet = mu_inlet/ro_inlet

    exit_blocks=[0]
    xexit = 2
    k_list=[0]

    p_exit = 0
    ro_exit = 0
    mu_exit = 0
    n = 0
    for iblk in exit_blocks:
        ni = len(geom[iblk]['x'])
        nj = len(geom[iblk]['x'][0])

        x=geom[iblk]['x'][:,0]
        i_exit = np.argmin(np.abs(x-xexit))

        for j in range(nj):
            p_exit = p_exit + (prop[iblk]['p'][i_exit, j])
            ro_exit = ro_exit + (prop[iblk]['ro'][i_exit, j])
            mu_exit = mu_exit + (prop[iblk]['mu'][i_exit, j])


            n = n+1
    p_exit = np.mean(p_exit/n)
    ro_exit = np.mean(ro_exit/n)
    mu_exit = np.mean(mu_exit/n)
    nu_exit = mu_exit/ro_exit
    
    return {
        'p0_inlet': p0_inlet,
        'T0_inlet': T0_inlet,
        'p_exit': p_exit,
        'ro_exit': ro_exit,
        'mu_exit': mu_exit,
        'nu_exit': nu_exit,
        'alpha': alpha,
        'nu_inlet': nu_inlet,
        'ro_inlet': ro_inlet,
        'mu_inlet': mu_inlet
    }

def gridSpac(xb, yb, zb):
    """
    Calculate the minimum grid spacing in a 3D grid.
    Parameters:
    xb (numpy.ndarray): 3D array representing the x-coordinates of the grid points.
    yb (numpy.ndarray): 3D array representing the y-coordinates of the grid points.
    zb (numpy.ndarray): 3D array representing the z-coordinates of the grid points.
    Returns:
    float: The minimum distance between adjacent grid points in the 3D grid.
    """
    xb = xb.astype(np.float32)
    yb = yb.astype(np.float32)
    zb = zb.astype(np.float32)


    # Get the size of xb along the first dimension
    ni = xb.shape[0]
    
    # Extract half of the data along the first dimension
    Z = zb[:ni // 2, :, :]
    Y = yb[:ni // 2, :, :]
    X = xb[:ni // 2, :, :]
    
    # Combine X, Y, Z into a single array with an additional dimension
    xyz = np.stack((X, Y, Z), axis=-1)
    # Compute distances along the I direction
    dI = xyz[1:, :, :, :] - xyz[:-1, :, :, :]
    lI = np.linalg.norm(dI, axis=3)
    lMinI = np.min(lI)

    del lI
    gc.collect()
    
    # Compute distances along the J direction
    dJ = xyz[:, 1:, :, :] - xyz[:, :-1, :, :]
    lJ = np.linalg.norm(dJ, axis=3)
    lMinJ = np.min(lJ)

    del lJ
    gc.collect()

    # Compute distances along the K direction
    dK = xyz[:, :, 1:, :] - xyz[:, :, :-1, :]
    lK = np.linalg.norm(dK, axis=3)
    lMinK = np.min(lK)

    del lK
    gc.collect()

    # Find the minimum distance
    lMin = min(lMinI, lMinJ, lMinK)
    
    return lMin

def makeTurbGrid(casename):
    """   
    Generates a 3D turbulence grid for a given case and saves it to a binary file.
    Parameters:
    casename (str): The name of the case directory containing necessary input files.
    Returns:
    None
    The function performs the following steps:
    1. Reads the grid and case properties from the specified case directory.
    2. Initializes grid data structures and reads block dimensions.
    3. Constructs a 3D grid by reading and processing grid data from text files.
    4. Replicates the first slice of the grid along the first axis to create a 3D grid.
    5. Calculates the x-coordinate scaling factor and applies it to the grid.
    6. Flattens the grid data and writes it to a binary file.
    7. Creates a 3D plot of the grid and displays it.
    Returns:
    float: The minimum grid spacing.
    Notes:
    - The function assumes that the case directory contains specific input files such as 'blockdims.txt' and 'span_1.txt'.
    - The grid data is read from text files, and the function currently does not support other formats.
    - The function uses matplotlib to create a 3D plot of the grid.
    """

    namePath = 'grid_turb_txt_f'
    gridRead = 'txt' # Define the gridRead type ('txt', 'bin', or 'ax')

    # Read the grid
    blk = read_grid(casename)

    # Read case properties
    case = read_case(casename)

    span = case['solver']['span']

    nmBlc = [0]

    iStart = 0
    iEnd = 3500
    I = iEnd-iStart

    L = 0 #0.0408*2
    NJ = 0
        
    # Load block dimensions
    DIM = np.loadtxt(f"{casename}/blockdims.txt")

    # Initialize a list to store grid data (equivalent to a cell array in MATLAB)
    grid = [{} for _ in range(len(DIM))]

    # READ IN GRID AND BLOCKS
    for nb in nmBlc:
        
        ni = int(DIM[0])
        nj = int(DIM[1])
        nk = int(DIM[2])

        print("blk[0]['x'].shape:", blk[0]['x'].shape)
        print("blockdims says ni, nj, nk =", int(DIM[0]), int(DIM[1]), int(DIM[2]))
        print("span:", span)

        
        if gridRead == 'txt':
            geom3d = {0:{'x':[], 'y':[], 'z':[]}}

            span = pd.read_csv('{}/span_1.txt'.format(casename), header=None, delim_whitespace=True)
            span = np.array(span.iloc[:,0])
            #span = np.genfromtxt(f'{casename}/span_1.txt', delimiter=None)[:, 0]

            #geom3d[0]['x'] = np.empty((ni, nj, nk))
            #geom3d[0]['y'] = np.empty((ni, nj, nk))
            #geom3d[0]['z'] = np.empty((ni, nj, nk))
            
            #geom3d[0]['x'] = np.tile(blk[0]['x'][:, :, np.newaxis], (1, 1, nk))
            #geom3d[0]['y'] = np.tile(blk[0]['y'][:, :, np.newaxis], (1, 1, nk))
            #geom3d[0]['z'] = np.tile(span[np.newaxis, np.newaxis, :], (ni, nj, 1))

            geom3d[0]['x'] = np.tile(blk[0]['x'][0:1, :, np.newaxis], (1, 1, nk))
            geom3d[0]['y'] = np.tile(blk[0]['y'][0:1, :, np.newaxis], (1, 1, nk))
            geom3d[0]['z'] = np.tile(span[np.newaxis, np.newaxis, :], (1, nj, 1))
            
            
            x = geom3d[0]['x']
            y = geom3d[0]['y']
            z = geom3d[0]['z']

        else:
            print("Can't read grid")
            break
        
        # Store x, y, z in the grid list
        grid[nb]['x'] = x
        grid[nb]['y'] = y
        grid[nb]['z'] = z
        
        NJ += nj

    NJ -= 1

    # Extract the first grid's x, y, z
    xb = grid[0]['x']
    yb = grid[0]['y']
    zb = grid[0]['z']

    #lmin = gridSpac(xb,yb,zb)
    di = np.sqrt(np.diff(blk[0]['x'], axis=0)**2 + np.diff(blk[0]['y'], axis=0)**2)
    dj = np.sqrt(np.diff(blk[0]['x'], axis=1)**2 + np.diff(blk[0]['y'], axis=1)**2)
    dk = np.diff(span)
    lmin = float(min(di.min(), dj.min(), dk.min()))

    # Calculate dx as the mean difference along the first axis
    #dx = np.mean(np.mean(xb[1, :, :] - xb[0, :, :]))
    dx = np.mean(blk[0]['x'][1, :] - blk[0]['x'][0, :])

    if L > 0:
        I = int(round(L / dx))
        iStart = 0
        iEnd = I

    # Replicate the first slice of xb, yb, zb I times along the first axis
    xb = np.repeat(xb[0:1, :, :], I, axis=0)
    yb = np.repeat(yb[0:1, :, :], I, axis=0)
    zb = np.repeat(zb[0:1, :, :], I, axis=0)

    print(xb.shape)

    # Create xfac as a column vector
    xfac = np.linspace(float(iStart), float(iEnd - 1), I).reshape(-1, 1) * dx

    # Expand xfac to match xb's shape along the second and third dimensions
    xfac = np.repeat(xfac, xb.shape[1], axis=1)  # Repeat for second dimension
    xfac = np.repeat(xfac[:, :, np.newaxis], xb.shape[2], axis=2)  # Repeat for third dimension

    # Add xfac to xb
    xb = xb + xfac

    # Flatten xb, yb, zb and concatenate them along the second axis
    G = np.column_stack((xb.ravel(), yb.ravel(), zb.ravel()))

    # Transpose G
    #G = G.T

    #print(G)

    # Write G to a binary file as float64
    with open(f"inlet_turb/test_turb/{namePath}", 'wb') as fid_f:
        #fid_f.write(G.tobytes())
        G.astype('float64').tofile(fid_f)

    # Calculate maxL
    maxL = dx * float(I)

    # Plot various lines in 3D
    lines = [
        (zb[:, 0, 0], xb[:, 0, 0], yb[:, 0, 0]),
        (zb[:, -1, 0], xb[:, -1, 0], yb[:, -1, 0]),
        (zb[0, :, 0], xb[0, :, 0], yb[0, :, 0]),
        (zb[:, 0, -1], xb[:, 0, -1], yb[:, 0, -1]),
        (zb[:, -1, -1], xb[:, -1, -1], yb[:, -1, -1]),
        (zb[0, :, -1], xb[0, :, -1], yb[0, :, -1]),
        (zb[0, 0, :], xb[0, 0, :], yb[0, 0, :]),
        (zb[-1, -1, :], xb[-1, -1, :], yb[-1, -1, :]),
        (zb[0, -1, :], xb[0, -1, :], yb[0, -1, :]),
        (zb[-1, 0, :], xb[-1, 0, :], yb[-1, 0, :]),
        (zb[-1, :, 0], xb[-1, :, 0], yb[-1, :, 0]),
        (zb[-1, :, -1], xb[-1, :, -1], yb[-1, :, -1])
    ]

    min_distance = float('inf')
    min_line = None
    max_distance = 0.0
    max_line = None



    for line in lines:
        # Create a 3D plot
        #fig = plt.figure()
        #ax = fig.add_subplot(111, projection='3d')
        #ax.plot(line[0], line[1], line[2])
        distance = np.sum(np.sqrt(np.diff(line[0])**2 + np.diff(line[1])**2 + np.diff(line[2])**2))
        if distance < min_distance:
            min_distance = distance
        if distance > max_distance:
            max_distance = distance

        # Label axes
        #ax.set_xlabel('z')
        #ax.set_ylabel('x')
        #ax.set_zlabel('y')

        # Show plot
        plt.show()

    turb = {}
    turb['lmin'] = lmin
    turb['min_distance'] = min_distance
    turb['max_distance'] = max_distance
    turb['ni'] = I
    turb['nj'] = nj
    turb['nk'] = nk

    i_extent = I * dx
    j_extent = np.max(yb) - np.min(yb)
    k_extent = np.max(zb) - np.min(zb)

    turb['i_extent'] = i_extent
    turb['j_extent'] = j_extent
    turb['k_extent'] = k_extent


    return turb

def read_2d_mean(casename,nfiles):
    
    nstats_prim = 11
    nstats_bud = 6
    nphase = 0
    nstats = 24 + 11*nphase

    flo = {}
        
    
    path = os.getcwd()

    
    # read mean_time file
    f = os.path.join(path,casename,'mean_time.txt')
    mean_time = np.loadtxt(f,dtype={'names': ('nmean', 'time', 'dt'),'formats': ('i', 'f', 'f')})
    if mean_time.ndim == 0:
        mean_time = mean_time.reshape(1)

    nfmax = len(mean_time['time'])

    if(len(nfiles)==1):
       if (nfiles[0] >= nfmax) or (nfiles[0]==0):
           nfile = mean_time['nmean']
           time =  mean_time['time']           
           dt   =  mean_time['dt']
       elif nfiles[0] < 0 :
           nfnow = np.abs(nfiles)-1
           nfile = mean_time['nmean'][nfnow]
           time =  mean_time['time'][nfnow]
           dt   =  mean_time['dt'][nfnow]           
       else:    
           nfile = mean_time['nmean'][-nfiles[0]:]
           time  = mean_time['time'][-nfiles[0]:]
           dt    = mean_time['dt'][-nfiles[0]:]
    else:
       nfile = mean_time['nmean'][nfiles[0]-1:nfiles[1]]
       time  =  mean_time['time'][nfiles[0]-1:nfiles[1]]
       dt    =  mean_time['dt'][nfiles[0]-1:nfiles[1]]
       
    total_time = np.sum(dt)
    try:
       iter(nfile)
    except TypeError:
       nfile = list([nfile])
       time = list([time])
       dt = list([dt])
       
    
    nfiles = len(dt)
    
    
    #print(dt,total_time,nfile)
    
    # get case details  
    case = read_case(casename)
    
    # unpack case
    blk = case['blk']
      
    # get solver version
    version = case['solver']['version']    

    # get gas props
    gam     = case['gas']['gamma']
    cp      = case['gas']['cp']
    mu_ref  = case['gas']['mu_ref']
    mu_tref = case['gas']['mu_tref']
    mu_cref = case['gas']['mu_cref']
    pr      = case['gas']['pr']
    cv = cp/gam
    rgas = cp-cv     
    
    bcs = case['bcs']
    
    
    for ib in range(len(blk)):
        
        x = blk[ib]['x']
        y = blk[ib]['y']
        flo[ib] = {}
          
        ni,nj = np.shape(blk[ib]['x'])

        ro = np.zeros([ni,nj])
        ru = np.zeros([ni,nj])
        rv = np.zeros([ni,nj])
        rw = np.zeros([ni,nj])
        Et = np.zeros([ni,nj])

        rr = np.zeros([ni,nj])
        ruu = np.zeros([ni,nj])
        rvv = np.zeros([ni,nj])
        rww = np.zeros([ni,nj])

        ruv = np.zeros([ni,nj])
        ruw = np.zeros([ni,nj])
        rvw = np.zeros([ni,nj])

        pp = np.zeros([ni,nj])

        rus = np.zeros([ni,nj])
        rvs = np.zeros([ni,nj])
        rws = np.zeros([ni,nj])

        dissT = np.zeros([ni,nj])
        diss = np.zeros([ni,nj])

        qxT = np.zeros([ni,nj])
        qyT = np.zeros([ni,nj])
        qzT = np.zeros([ni,nj])

        qxT2 = np.zeros([ni,nj])
        qyT2 = np.zeros([ni,nj])
        qzT2 = np.zeros([ni,nj])

        
        for nt,nf in enumerate(nfile):  
         
            flow_name = 'mean2_' + str(ib+1) + '_' + str(nf)
            flow_file = os.path.join(path,casename,flow_name)
            f = open(flow_file,'rb')
            qq = np.fromfile(f,dtype='float64',count=-1)
            f.close()
            

            ind_name =  'mnod2_' + str(ib+1) + '_' + str(nf)
            ind_file = os.path.join(path,casename,ind_name)
            g = open(ind_file,'rb')
            ind = np.fromfile(g,dtype='uint32',count=-1)
            g.close()

            wgt = 1.0/total_time

            N = int(len(qq)/nstats)
            M = int(len(ind)/3)
            qq = np.reshape(qq,[nstats,N],order='F') # make sure to reshape with fortran rule!
            ind = np.reshape(ind,[3,M],order='F') # make sure to reshape with fortran rule!            
            
            icount = np.zeros(ni*nj*3)

            for n in range(M):
                i = ind[0,n]-1
                j = ind[1,n]-1

                nid = i + (j)*ni
                if (i<ni) and (j<nj) and (icount[nid]==0):

                    ro[i,j] = ro[i,j] + qq[0,n]*wgt
                    ru[i,j] = ru[i,j] + qq[1,n]*wgt
                    rv[i,j] = rv[i,j] + qq[2,n]*wgt
                    rw[i,j] = rw[i,j] + qq[3,n]*wgt
                    Et[i,j] = Et[i,j] + qq[4,n]*wgt

                    rr[i,j] = rr[i,j] + qq[5,n]*wgt
                    ruu[i,j] = ruu[i,j] + qq[6,n]*wgt
                    rvv[i,j] = rvv[i,j] + qq[7,n]*wgt
                    rww[i,j] = rww[i,j] + qq[8,n]*wgt

                    ruv[i,j] = ruv[i,j] + qq[9,n]*wgt
                    ruw[i,j] = ruw[i,j] + qq[10,n]*wgt
                    rvw[i,j] = rvw[i,j] + qq[11,n]*wgt

                    pp[i,j] = pp[i,j] + qq[12,n]*wgt

                    rus[i,j] = rus[i,j] + qq[13,n]*wgt
                    rvs[i,j] = rvs[i,j] + qq[14,n]*wgt
                    rws[i,j] = rws[i,j] + qq[15,n]*wgt

                    diss[i,j] = diss[i,j] + qq[16,n]*wgt
                    dissT[i,j] = dissT[i,j] + qq[17,n]*wgt

                    qxT[i,j] = qxT[i,j] + qq[18,n]*wgt
                    qyT[i,j] = qyT[i,j] + qq[19,n]*wgt
                    qzT[i,j] = qzT[i,j] + qq[20,n]*wgt

                    qxT2[i,j] = qxT2[i,j] + qq[21,n]*wgt
                    qyT2[i,j] = qyT2[i,j] + qq[22,n]*wgt
                    qzT2[i,j] = qzT2[i,j] + qq[23,n]*wgt

                icount[nid] = 1
            
        # get derived quantities
        u = ru/ro
        v = rv/ro
        w = rw/ro
        p = (gam-1.0)*(Et - 0.5*(ruu + rvv + rww))
        T = p/(ro*rgas)
        mu = (mu_ref)*( ( mu_tref + mu_cref )/( T + mu_cref ) )*((T/mu_tref)**1.5)  
        alpha = np.arctan2(v,u)*180.0/np.pi
        s = cp*np.log(T/bcs['Toin']) - rgas*np.log(p/bcs['Poin'])
        vel = np.sqrt(u*u + v*v + w*w)
        mach = vel/np.sqrt(gam*rgas*T)
        mach_x = u/np.sqrt(gam*rgas*T)
        To = T*(1.0 + (gam-1)*0.5*mach*mach)
        po = p*((To/T)**(gam/(gam-1.0)))
        
        # Rey stresses
        ruu = ruu - ru*u
        rvv = rvv - rv*v
        rww = rww - rw*w
                        
        ruv = ruv - ru*v
        ruw = ruw - ru*w
        rvw = rvw - rv*w
        
        tke = 0.5*(ruu + rvv + rww)/ro
        tu = 100.0*np.sqrt((2.0/3.0)*tke)/(bcs['vin'])
        
        dudx,dudy = grad(u,x,y)
        dvdx,dvdy = grad(v,x,y)
        dwdx,dwdy = grad(w,x,y)
        dTdx,dTdy = grad(T,x,y)
        dsdx,dsdy = grad(s,x,y)
        #d2Tdx,_ = grad(dTdx,x,y)
        #_,d2Tdy = grad(dTdy,x,y)
      
        drus,_    = grad(rus,x,y)
        _,drvs    = grad(rvs,x,y)
        d2qx,_    = grad(qxT,x,y)
        _,d2qy    = grad(qyT,x,y)

        # cell area
        ar = np.zeros([ni,nj])
        a  = area(x,y)
       
        # propagate to points to determine resolution
        ar = np.zeros([ni,nj])
        ar[:-1,:-1] = a
        ar[-1,:] = ar[-2,:]
        ar[:,-1] = ar[:,-2]
        ar[-1,-1] = ar[-2,-2]

        # strain tensor (2D,w=0,d/dz=0)
        s11 = dudx
        s22 = dvdy                
        s12 = (dudy + dvdx)*0.5
        s13 = (0 + dwdx)*0.5 # dudz=0 in 2D
        s23 = (dwdy + 0)*0.5 # dvdz=0 in 2D


        # traceless strain
        s11_ = s11*(2.0/3.0) - s22*(1.0/3.0)# - s33*(1.0/3.0) (s33=0 in 2D)
        s22_ =-s11*(1.0/3.0) + s22*(2.0/3.0)# - s33*(1.0/3.0) 
        s33_ =-s11*(1.0/3.0) - s22*(1.0/3.0)# + s33*(2.0/3.0) 
        
        # traceless strain magnitude
        S_ = np.sqrt(s11_*s11_ + s22_*s22_ + s33_*s33_ + 2.0*s12*s12 )
        
        # Reynolds stress tensor
        t11 = ruu
        t22 = rvv
        t33 = rww
        t12 = ruv
        
        # traceless stress
        t11_ = t11*(2.0/3.0) - t22*(1.0/3.0) - t33*(1.0/3.0)
        t22_ =-t11*(1.0/3.0) + t22*(2.0/3.0) - t33*(1.0/3.0)
        t33_ =-t11*(1.0/3.0) - t22*(1.0/3.0) + t33*(2.0/3.0)

        # optimum eddy viscosity  
        mut_opt = 0.5*np.abs( (t11_*s11_ + t22_*s22_ + t33_*s33_ 
                              + 2.0*t12*s12 )/(S_*S_) )/mu
                  
                  
        # dissipation due to time mean strain
        diss_av =(mu*(2.0*(s11*s11 + s22*s22) + 4.0*s12*s12 )
                  - (2.0/3.0)*mu*(s11 + s22)*(s11 + s22)) 
        
        # turbulence production
        turb =  -( ruv*(dudy + dvdx) 
               + rvw*dwdy + ruw*dwdx + ruu*dudx + rvv*dvdy )

        # vorticity 
        vortz = dvdx - dudy
        vortx = dwdy - 0 #(dwdy - dvdz)
        vorty = 0 - dwdx #(dudz - dwdx)

        # dissipation coefficient
        #cd_local = -(ruu*dudx + rvv*dvdy + ruv*(dudy + dvdx) ) + mu*(s11*s11 + s22*s22 + 2*s12*s12)
        cd_local_1 = (ruu*dudx + rvv*dvdy + rvw*dwdy + ruw*dwdx + ruv*(dudy + dvdx) )
        cd_local_2 = mu*(s11*s11 + s22*s22 + 2*s12*s12 + 2*s13*s13 + 2*s23*s23)
        cd_local = cd_local_1 + cd_local_2
        
        # entropy generation terms
        Ds = (drus + drvs)      # LHS (flux derivative)
        Dsr = (d2qx + d2qy)     # rev. term
        Ds_phi = diss_av/T      # dissipation due to time mean strain
        Ds_eps = dissT - Ds_phi # turbulent dissipation
        Ds_rans = ru*dsdx + rv*dsdy      # LHS (flux derivative)
       
        # estimate Kolmogorov length-scale
        #eps = dissT*T
        eps = Ds_eps*T
        Lkol = (((mu/ro)**3.0)/np.abs(eps))**0.25
        res = np.sqrt(ar)/Lkol
    
        # Compute gradient of tke
        dkdx, dkdy = grad(tke, x, y)
        # w-specific dissipation rate
        w= eps/(0.09*tke)

        # Diffusivity coefficient from k-w model (approx): nu + nut*σ_k

        # optimal eddiy viscosity 
        nu_eff_opt = mu/ro +( mut_opt * mu/ro) * 1 
        # eddiy viscosity in regular kw model
        nu_eff_kw = mu/ro + (tke/w) * 1

        #eddiy viscosity in kw-SST model
        a1 = 0.31 # default for kw-SST model
        

        f21 = (2*np.sqrt(tke)/0.09*w*y)
        f22 = 500*(mu/ro)/w*y**2
        F2 = np.tanh((np.maximum(f21,f22))**2)

        mu_t = a1*tke/np.maximum(a1*w,S_*F2)

        nu_eff_SST = mu/ro + mu_t/ro * 1


        # Compute components of diffusive flux
        Jx_sst = -nu_eff_SST * dkdx
        Jy_sst = -nu_eff_SST * dkdy

        # Divergence of SST diffusion flux
        dJx_sst_dx, _ = grad(Jx_sst, x, y)
        _, dJy_sst_dy = grad(Jy_sst, x, y)

        diff_sst = -(dJx_sst_dx + dJy_sst_dy)

        # streamwise vorticity production

        vortx_prod = vortx*s11 + vorty*s12 #+ vortz*s13 s13=0 in 2D

        # Laplacian of vortx -> use two applications of your grad routine:
        d_vortxdx, d_vortxdy = grad(vortx, x, y)      # first derivatives
        d2_vortxdx2, _        = grad(d_vortxdx, x, y) # second derivatives in x
        _, d2_vortxdy2        = grad(d_vortxdy, x, y) # second derivatives in y

        vortx_diss = (d2_vortxdx2 + d2_vortxdy2)*mu/ro

        
        flo[ib]['ro'] = ro
        flo[ib]['ru'] = ru
        flo[ib]['rv'] = rv
        flo[ib]['rw'] = rw
        flo[ib]['Et'] = Et
        
        flo[ib]['p'] = p
        flo[ib]['u'] = u
        flo[ib]['v'] = v
        flo[ib]['w'] = w
        flo[ib]['T'] = T
        flo[ib]['s'] = s
        flo[ib]['vortz'] = vortz
        
        flo[ib]['po'] = po
        flo[ib]['To'] = To
        flo[ib]['mach'] = mach
        flo[ib]['mach_x'] = mach_x
        
        flo[ib]['Ds'] = Ds
        flo[ib]['Dsi'] = Ds + Dsr  
        flo[ib]['Dsr'] = Dsr
        flo[ib]['Ds_phi'] = Ds_phi
        flo[ib]['Ds_eps'] = Ds_eps
        flo[ib]['Ds_rans'] = Ds_rans
        flo[ib]['eps'] = eps

        flo[ib]['rus'] = rus
        flo[ib]['rvs'] = rvs
        
        flo[ib]['dissT'] = dissT
       
        flo[ib]['mu'] = mu
        
        flo[ib]['tke'] = tke
        flo[ib]['tu'] = tu
        flo[ib]['turb_production'] = turb
        flo[ib]['mut_opt'] = mut_opt
        flo[ib]['S_'] = S_
        
        flo[ib]['area'] = a
        flo[ib]['res'] = res

        ## added
        flo[ib]['drus'] = drus
        flo[ib]['drvs'] = drvs
        flo[ib]['rus'] = rus
        flo[ib]['rvs'] = rvs
        flo[ib]['nu_eff_opt'] = nu_eff_opt
        flo[ib]['nu_eff_kw'] = nu_eff_kw
        flo[ib]['nu_eff_SST'] = nu_eff_SST
        flo[ib]['Jx_sst'] = Jx_sst
        flo[ib]['Jy_sst'] = Jy_sst

        flo[ib]['cd_local'] = cd_local
        flo[ib]['cd_local_1'] = cd_local_1
        flo[ib]['cd_local_2'] = cd_local_2
        flo[ib]['total_time'] = total_time

        flo[ib]['vortx_prod'] = vortx_prod
        flo[ib]['vortx_diss'] = vortx_diss
        

    return flo,blk,total_time 

def yp(prop,geom,inlet,exit):

    inlet_blocks = inlet['blocks']
    exit_blocks = exit['blocks']
    
    xinlet = inlet['x']
    xwake = exit['x']

    poin = 0
    Toin = 0
    pin = 0
    pitch = 0
    mass = 0

    for i in inlet_blocks:
        x = geom[i-1]['x'][:,0]
        if(i==inlet_blocks[0]): ii = np.argmin(np.abs(x-xinlet))
        maxy = np.max(geom[i-1]['y'][ii,:])
        miny = np.min(geom[i-1]['y'][ii,:])
        pitch = pitch + (maxy-miny)
    
        xx = np.squeeze(geom[i-1]['x'])
        yy = np.squeeze(geom[i-1]['y'])
        po = np.squeeze(prop[i-1]['po'])
        To = np.squeeze(prop[i-1]['To'])
        p =  np.squeeze(prop[i-1]['p'])
        ro = np.squeeze(prop[i-1]['ro'])
        u =  np.squeeze(prop[i-1]['u'])
        v =  np.squeeze(prop[i-1]['v'])
        ru = ro*u
        rv = ro*v
        
        dy   = -yy[ii,:-1]+yy[ii,1:]
        dx   = -xx[ii,:-1]+xx[ii,1:]
        ruav = (ru[ii,:-1]+ru[ii,1:])*0.5
        rvav = (rv[ii,:-1]+rv[ii,1:])*0.5
        poav = (po[ii,:-1]+po[ii,1:])*0.5
        Toav = (To[ii,:-1]+To[ii,1:])*0.5
        pav = (p[ii,:-1]+p[ii,1:])*0.5
        dm = ruav*dy + rvav*dx
        mass = mass + np.sum(dm)
        poin = poin + np.sum(poav*dm)
        Toin = Toin + np.sum(Toav*dm)
        pin = pin + np.sum(pav*dy)
    poin = poin/mass
    Toin = Toin/mass
    pin = pin/pitch

    ywake = []    
    Yp = [] 
    poex = 0
    pex = 0
    pitch = 0
    mex = 0
    
    for i in exit_blocks:
        x = geom[i-1]['x'][:,1]
        if(i==exit_blocks[0]):
           ii = np.argmin(np.abs(x-xwake))
           y0 = geom[i-1]['y'][ii,0]

        maxy = np.max(geom[i-1]['y'][ii,:])
        miny = np.min(geom[i-1]['y'][ii,:])
        pitch = pitch + (maxy-miny)
        y = geom[i-1]['y'][ii,:]-y0

        xx = np.squeeze(geom[i-1]['x'])
        yy = np.squeeze(geom[i-1]['y'])
        po = np.squeeze(prop[i-1]['po'])
        p =  np.squeeze(prop[i-1]['p'])
        muex =  np.squeeze(prop[i-1]['mu'])
        ro = np.squeeze(prop[i-1]['ro'])
        u =  np.squeeze(prop[i-1]['u'])
        v =  np.squeeze(prop[i-1]['v'])
        ru = ro*u
        rv = ro*v

        dy   = -yy[ii,:-1]+yy[ii,1:]
        dx   = -xx[ii,:-1]+xx[ii,1:]
        ruav = (ru[ii,:-1]+ru[ii,1:])*0.5
        rvav = (rv[ii,:-1]+rv[ii,1:])*0.5
        poav = (po[ii,:-1]+po[ii,1:])*0.5
        pav = (p[ii,:-1]+p[ii,1:])*0.5
        muav = (muex[ii,:-1]+muex[ii,1:])*0.5
        roav = (ro[ii,:-1]+ro[ii,1:])*0.5
        dm = ruav*dy + rvav*dx
        mex = mex + np.sum(dm)
        poex = poex + np.sum(poav*dm)
        pex = pex + np.sum(pav*dy)
        
        muex = muex + np.sum(muav*dy)
        ro = ro + np.sum(roav*dy)

        if(y[0]<0): 
           ywake = np.append(yy[ii,:],ywake)
           Yp = np.append(po[ii,:],Yp)
        else:
           ywake = np.append(ywake,yy[ii,:])
           Yp = np.append(Yp,po[ii,:])

    poex = poex/mex
    pex = pex/pitch
    muex = muex/pitch
    roex = ro/pitch
    
    # identify if compresssor or turbine
    if(pex > pin): # compressor
        dyn = (poin - pin)
    else: # turbine
        dyn = (poin - pex)

 # wake dictionary
    wake = {}
    wake['y']  = ywake/pitch
    wake['yp'] = (poin-Yp)/dyn

 # performance dictionary
    perf = {}
    perf['wake'] = wake
    perf['yp'] = (poin-poex)/dyn
    perf['mass in'] = mass
    perf['mass out'] = mass
    perf['poin'] = poin
    perf['Toin'] = Toin
    perf['pin'] = pin
    perf['poex'] = poex
    perf['pex'] = pex
    perf['muex'] = muex
    perf['ro'] = roex
    perf['dyn'] = dyn

    #print(poin,poex,pin,pex,dyn,mass,mex)
    return perf

def sumvolx(prop,geom,sum_var,xpos):

    
    nx = len(xpos)
    totx = np.zeros([nx,1])
    
    for ib in range(len(geom)):
        
        x = geom[ib]['x']
        y = geom[ib]['y']
        a = prop[ib]['area']
    
        f = prop[ib][sum_var]    
        
        if(len(np.shape(f))==3):    
           f = np.mean(f,axis=2)
           
        xav = (x[:-1,:-1] + x[1:,:-1] + x[:-1,1:] + x[1:,1:])*0.25
        fav = (f[:-1,:-1] + f[1:,:-1] + f[:-1,1:] + f[1:,1:])*0.25
        
        for n in range(nx):
            I = (xav < xpos[n]) & (xav > xpos[0])
            totx[n] = totx[n] + np.sum(fav[I]*a[I])       
            
    return totx

def slicex(prop, geom, key, xpos):
    """
    Integrate field over y at each x position (trapezoidal rule).
    Returns array of length len(xpos).
    """
    x2d = geom[0]['x']   # (ni, nj) node positions
    y2d = geom[0]['y']   # (ni, nj) node positions
    f   = prop[0][key]   # (ni, nj) field values

    x_wall = x2d[:, 0]   # streamwise coordinate along wall

    result = np.zeros(len(xpos))
    for ix, xp in enumerate(xpos):
        i = np.argmin(np.abs(x_wall - xp))
        result[ix] = np.trapz(f[i, :], y2d[i, :])

    return result    

def process_fft(unow, vnow, wnow, f_min, f_max, nj):
    unow -= np.mean(unow)
    vnow -= np.mean(vnow)
    wnow -= np.mean(wnow)
    
    fft_u, fft_v, fft_w = np.fft.fft(unow), np.fft.fft(vnow), np.fft.fft(wnow)
    
    if f_min or f_max:
        freqs = np.fft.fftfreq(nj)
        mask = np.ones_like(freqs, dtype=bool)
        if f_min:
            mask &= (np.abs(freqs) >= f_min)
        if f_max:
            mask &= (np.abs(freqs) <= f_max)
        
        fft_u[~mask], fft_v[~mask], fft_w[~mask] = 0, 0, 0
    
    return fft_u, fft_v, fft_w

def plot_spectrum_with_filtering(prop, geom, blocks, iexcludest, iexcludeen, f_min=None, f_max=None, num_threads=1):
    spec = {} 

    xf, yf, uf, vf, wf = None, None, None, None, None

    # Concatenate block data
    for n, nb in enumerate(blocks):
        x = geom[nb-1]['x']
        y = geom[nb-1]['y']
        u = prop[nb-1]['u']
        v = prop[nb-1]['v']
        w = prop[nb-1]['w']
        
        up = u  # Fluctuations
        vp = v
        wp = w
        
        if n == 0:
            xf, yf, uf, vf, wf = x, y, up, vp, wp
        else:
            xf = np.concatenate((x, xf), axis=1)
            yf = np.concatenate((y, yf), axis=1)
            uf = np.concatenate((up, uf), axis=1)
            vf = np.concatenate((vp, vf), axis=1)
            wf = np.concatenate((wp, wf), axis=1)

    ni, nj, nk = np.shape(uf)
    istart, iend = iexcludest, ni - iexcludeen
    v1, v2, v3, m = 0.0, 0.0, 0.0, 0.0
    
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        results = []
        for k in range(nk):
            for i in range(istart, iend):
                results.append(executor.submit(process_fft, uf[i,:,k], vf[i,:,k], wf[i,:,k], f_min, f_max, nj))
        
        for future in results:
            fft_u, fft_v, fft_w = future.result()
            v1 += fft_u
            v2 += fft_v
            v3 += fft_w
            m += 1
    
    # Compute energy spectrum
    Ek = (np.abs(v1)**2 + np.abs(v2)**2 + np.abs(v3)**2) / float(m * nj)
    f = np.linspace(1.0e-12, 1.0 / (yf[1] - yf[0]), nj)
    
    # Kolmogorov scaling
    iref = np.argmax(Ek) // 2  # Choose reference index
    Ek_kol = Ek[iref] * ((f / f[iref]) ** (-5.0 / 3.0))
    
    # Plot spectrum
    plt.figure()
    plt.loglog(f, Ek, '-k', label='Computed Spectrum')
    plt.loglog(f, Ek_kol, '--r', label='Kolmogorov -5/3')
    plt.xlabel('Wavenumber (1/m)')
    plt.ylabel('Energy Spectrum')
    plt.title(f'Spectrum for Blocks {blocks}')
    plt.legend()
    plt.show()
    
    return Ek, np.fft.ifft(v1).real, np.fft.ifft(v2).real, np.fft.ifft(v3).real

def plot_spectrum(prop,geom,blocks,iexcludest,iexcludeen): 

    #prop,geom = read_flo(casename)

    spec = {} 

    xf = [[]]
    yf = [[]]
    uf = [[[]]]
    vf = [[[]]]
    wf = [[[]]]

    # concatenate block data - assuming periodic in j-direction 
    for n,nb in enumerate(blocks):
    
        x = geom[nb-1]['x']
        y = geom[nb-1]['y']
        
        u = prop[nb-1]['u']
        v = prop[nb-1]['v']
        w = prop[nb-1]['w']
    
    
        ni,nj,nk=np.shape(u)
    
        #U = np.tile(np.mean(u,axis=2),[1,1,nk])
        #V = np.tile(np.mean(v,axis=2),[1,1,nk])
        #W = np.tile(np.mean(w,axis=2),[1,1,nk])
        
        up = u# - U
        vp = v# - V
        wp = w# - W
    
        if(n==0):
           xf = x
           yf = y
           uf = up
           vf = vp
           wf = wp
        else:
           # concatenate data for spectrum
           xf = np.concatenate((x,xf),axis=1)
           yf = np.concatenate((y,yf),axis=1)
           uf = np.concatenate((up,uf),axis=1)
           vf = np.concatenate((vp,vf),axis=1)
           wf = np.concatenate((wp,wf),axis=1)
        
    
    ni,nj,nk=np.shape(up)
    
    # get spanwise average ffts
    v1 = 0.0
    v2 = 0.0
    v3 = 0.0
    Pxx= 0.0
    m  = 0.0
    istart = iexcludest
    iend   = ni-iexcludeen
    
    for k in range(nk):
    
        for i in range(istart,iend):
        
            # sort in ascending distance from 1st point
            xnow = xf[i,:]
            ynow = yf[i,:]
            unow = uf[i,:,k]
            vnow = vf[i,:,k]
            wnow = wf[i,:,k]
            
            d = np.sqrt((xnow-xnow[0])*(xnow-xnow[0]) + (ynow - ynow[0])*(ynow - ynow[0])) 
            ii = np.argsort(d)
            xnow = xnow[ii]
            ynow = ynow[ii]
            unow = unow[ii]
            vnow = vnow[ii]
            wnow = wnow[ii]
            
            # get distance
            s = curve_length(xnow,ynow)

            # sort in distance
            ii = np.argsort(s)
            s = s[ii]
            xnow = xnow[ii]
            ynow = ynow[ii]
            unow = unow[ii]
            vnow = vnow[ii]
            wnow = wnow[ii]
            
            # subtract mean              
            unow = unow - np.mean(unow)
            vnow = vnow - np.mean(vnow)
            wnow = wnow - np.mean(wnow)

            # interpolate onto uniform y    
            yi = np.linspace(np.min(s),np.max(s),nj)
            ui = np.interp(yi,s,unow)
            vi = np.interp(yi,s,vnow)
            wi = np.interp(yi,s,wnow)
        
            m=m+1    
            v1 = v1 + np.fft.fft(ui)
            v2 = v2 + np.fft.fft(vi)
            v3 = v3 + np.fft.fft(wi)
        
        
    dy = yi[1]-yi[0]
    
    Ek = (v1*np.conjugate(v1) + v2*np.conjugate(v2) + v3*np.conjugate(v3))/float(m*nj)
    
    Ek = np.real(Ek) # convert to real  
    
    f = np.linspace(1.0e-12,1.0/dy,nj)
      
    
    imid = int(nj/2)
    imax = np.argmax(Ek)
    imin = np.argmin(Ek)
    iplot = np.array(range(1,imid))    
    iref = int(imax*0.75 + imin*0.25)

    # Kolmogorov for inertial range
    Ekm = np.mean(Ek)
    f_kol =  f
    #Ek_kol = Ek[imax]*((f_kol/f[imax])**(-5.0/3.0))
    Ek_kol = Ek[iref]*((f_kol/f[iref])**(-5.0/3.0))
    
    plt.figure(1)
    
    plt.loglog(f[iplot], Ek[iplot],'-k.',f_kol[iplot], Ek_kol[iplot],'--k')
    plt.xlabel('Wavenumber (m^-1)')
    plt.ylabel('Ek (m^2 s^-2)')
    plt.title('Average power spectrum in blocks '+str(blocks))
    plt.show()  
    
        
    return 

def interp_flo(old_case,new_case):

    flo_new = {}

    path = os.getcwd()
      
    # read old block dimensions  
    nijk_old = np.genfromtxt(os.path.join(path,old_case,'blockdims.txt'),dtype=int)
    
    # read new block dimensions  
    nijk_new = np.genfromtxt(os.path.join(path,new_case,'blockdims.txt'),dtype=int)
    
    flo_old,_ = read_flo(old_case)
    case_n = read_case(new_case)
   
    NB=len(flo_old)
    for ib in range(NB):
    
        flo_new[ib] = {}
        
        if NB == 1:
            
            ni_old = nijk_old[0]
            nj_old = nijk_old[1]
            nk_old = nijk_old[2]

            ni_new = nijk_new[0]
            nj_new = nijk_new[1]
            nk_new = nijk_new[2]
            
            fic=np.transpose(_[0]['x'])[0]
            fjc=_[0]['y'][0]
            fkc=np.linspace(0,1,nk_old)

            fi=np.transpose(case_n['blk'][0]['x'])[0]
            fj=case_n['blk'][0]['y'][0]
            fk=np.linspace(0,1,nk_new)

            points = (fic,fjc,fkc)
            fi_new,fj_new,fk_new = np.meshgrid(fi, fj, fk, indexing='ij')
            
        else:
            ni_old = nijk_old[ib,0]
            nj_old = nijk_old[ib,1]
            nk_old = nijk_old[ib,2]

            ni_new = nijk_new[ib,0]
            nj_new = nijk_new[ib,1]
            nk_new = nijk_new[ib,2]
        
            fic=np.linspace(0,1,ni_old)
            fjc=np.linspace(0,1,nj_old)
            fkc=np.linspace(0,1,nk_old)

            fi=np.linspace(0,1,ni_new)
            fj=np.linspace(0,1,nj_new)
            fk=np.linspace(0,1,nk_new)

            points = (fic,fjc,fkc)
            fi_new,fj_new,fk_new = np.meshgrid(fi, fj, fk, indexing='ij')
        
        for var in flo_old[ib]: 
            values =  flo_old[ib][var]  
            try:
              fn = RegularGridInterpolator(points, values)
              flo_new[ib][var] = fn((fi_new,fj_new,fk_new))
            except:
              print('Not interpolating ' + var)
            
    
    return flo_new,points

def read_jslice(casename, slicenum):
    
    
    flo = {}
        
    
    path = os.getcwd()
    
    # get case details  
    case = read_case(casename)
    
    # unpack case
    blk = case['blk']
      
    # get solver version
    version = case['solver']['version']    

    # get gas props
    gam     = case['gas']['gamma']
    cp      = case['gas']['cp']
    mu_ref  = case['gas']['mu_ref']
    mu_tref = case['gas']['mu_tref']
    mu_cref = case['gas']['mu_cref']
    pr      = case['gas']['pr']
    cv = cp/gam
    rgas = cp-cv     

    for ib in range(len(blk)):
        
        x = blk[ib]['x']
        y = blk[ib]['y']
        flo[ib] = {}
          
        ni,nj = np.shape(blk[ib]['x'])
        nj = 1
        nk = case['solver']['nk']

        if(nk>1):
           ro = np.zeros([ni,nj,nk])
           ru = np.zeros([ni,nj,nk])
           rv = np.zeros([ni,nj,nk])
           rw = np.zeros([ni,nj,nk])
           Et = np.zeros([ni,nj,nk])
        else:
           ro = np.zeros([ni,nj])
           ru = np.zeros([ni,nj])
           rv = np.zeros([ni,nj])
           rw = np.zeros([ni,nj])
           Et = np.zeros([ni,nj])
        
    
        if version == 'cpu':
            flow_name = 'jcu2_' + str(ib+1) + '_' + str(slicenum)
            ind_name =  'jnd2_' + str(ib+1) + '_' + str(slicenum)
            
            flow_file = os.path.join(path,casename,flow_name)
            ind_file = os.path.join(path,casename,ind_name)
            
            f = open(flow_file,'rb')
            g = open(ind_file,'rb')
            
            q   = np.fromfile(f,dtype='float64',count=-1)
            ind = np.fromfile(g,dtype='int32',count=-1)

            
            
            f.close()
            g.close
            
            N = int(len(q)/5)
            M = int(len(ind)/3)
            #print(N,M)
            q = np.reshape(q,[5,N],order='F') # make sure to reshape with fortran rule!
            ind = np.reshape(ind,[3,M],order='F') # make sure to reshape with fortran rule!            
            
            #print(np.min(ind[0]), np.min(ind[1]), np.min(ind[2]))
            #print(np.max(ind[0]), np.max(ind[1]), np.max(ind[2]))
            #print(np.unique(ind[1]))

            #print(ind[0][0])
            if(nk>1):
                for n in range(M):
                    
                    i = ind[0,n]-1
                    j = 0 # ind[1,n]-1
                    k = ind[2,n]-1
                    #print(i,j,k)
                    ro[i,j,k] = q[0,n]
                    ru[i,j,k] = q[1,n]
                    rv[i,j,k] = q[2,n]
                    rw[i,j,k] = q[3,n]
                    Et[i,j,k] = q[4,n]
            else:
                for n in range(M):
                    i = ind[0,n]-1
                    j = ind[1,n]-1
                    ro[i,j] = q[0,n]
                    ru[i,j] = q[1,n]
                    rv[i,j] = q[2,n]
                    rw[i,j] = q[3,n]
                    Et[i,j] = q[4,n]
                    
        elif version == 'gpu':
        
            flow_name = 'flow_' + str(ib+1)
            rans_name = 'rans_' + str(ib+1)
            
            flow_file = os.path.join(path,casename,flow_name)
            rans_file = os.path.join(path,casename,rans_name)
            
            f = open(flow_file,'rb')
            q   = np.fromfile(f,dtype='float64',count=ni*nj*nk*5)
            f.close()

            if(os.path.exists(rans_file)): 
                f = open(rans_file,'rb')
                v   = np.fromfile(f,dtype='float64',count=ni*nj)
                f.close()
                mut_model = np.reshape(v,[ni,nj,1],'F')
            else:
                mut_model = np.zeros([ni,nj,1])
                        
            q = np.reshape(q,[5,ni,nj,nk],order='F') # make sure to reshape with fortran rule!
            ro = q[0,:,:,:]
            ru = q[1,:,:,:]
            rv = q[2,:,:,:]
            rw = q[3,:,:,:]
            Et = q[4,:,:,:]
            
        
        # get derived quantities
        u = ru/ro
        v = rv/ro
        w = rw/ro
        p = (gam-1.0)*(Et - 0.5*(u*u + v*v + w*w)*ro)
        T = p/(ro*rgas)
        mu = (mu_ref)*( ( mu_tref + mu_cref )/( T + mu_cref ) )*((T/mu_tref)**1.5)  
        alpha = np.arctan2(v,u)*180.0/np.pi
        s = cp*np.log(T/300) - rgas*np.log(p/1e5)
        vel = np.sqrt(u*u + v*v + w*w)
        mach = vel/np.sqrt(gam*rgas*T)
        To = T*(1.0 + (gam-1)*0.5*mach*mach)
        po = p*((To/T)**(gam/(gam-1.0)))


        flo[ib]['ro'] = ro
        flo[ib]['ru'] = ru
        flo[ib]['rv'] = rv
        flo[ib]['rw'] = rw
        flo[ib]['Et'] = Et

        flo[ib]['p'] = p
        flo[ib]['u'] = u
        flo[ib]['v'] = v
        flo[ib]['w'] = w
        flo[ib]['T'] = T
        flo[ib]['s'] = s


        flo[ib]['po'] = po
        flo[ib]['To'] = To
        flo[ib]['mach'] = mach
        flo[ib]['mu'] = mu


    return flo,blk

def read_kslice(casename, slicenum):
    
    
    flo = {}
        
    
    path = os.getcwd()
    
    # get case details  
    case = read_case(casename)
    
    # unpack case
    blk = case['blk']
      
    # get solver version
    version = case['solver']['version']    

    # get gas props
    gam     = case['gas']['gamma']
    cp      = case['gas']['cp']
    mu_ref  = case['gas']['mu_ref']
    mu_tref = case['gas']['mu_tref']
    mu_cref = case['gas']['mu_cref']
    pr      = case['gas']['pr']
    cv = cp/gam
    rgas = cp-cv     

    for ib in range(len(blk)):
        
        x = blk[ib]['x']
        y = blk[ib]['y']
        flo[ib] = {}
          
        ni,nj = np.shape(blk[ib]['x'])
        nk = case['solver']['nk']

        if(nk>1):
           ro = np.zeros([ni,nj,nk])
           ru = np.zeros([ni,nj,nk])
           rv = np.zeros([ni,nj,nk])
           rw = np.zeros([ni,nj,nk])
           Et = np.zeros([ni,nj,nk])
        else:
           ro = np.zeros([ni,nj])
           ru = np.zeros([ni,nj])
           rv = np.zeros([ni,nj])
           rw = np.zeros([ni,nj])
           Et = np.zeros([ni,nj])
        
    
        if version == 'cpu':
            flow_name = 'kcu2_' + str(ib+1) + '_' + str(slicenum)
            ind_name =  'knd2_' + str(ib+1) + '_' + str(slicenum)
            
            flow_file = os.path.join(path,casename,flow_name)
            ind_file = os.path.join(path,casename,ind_name)
            
            f = open(flow_file,'rb')
            g = open(ind_file,'rb')
            
            q   = np.fromfile(f,dtype='float64',count=-1)
            ind = np.fromfile(g,dtype='int32',count=-1)

            
            
            f.close()
            g.close
            
            N = int(len(q)/5)
            M = int(len(ind)/3)
            print(N,M)
            q = np.reshape(q,[5,N],order='F') # make sure to reshape with fortran rule!
            ind = np.reshape(ind,[3,M],order='F') # make sure to reshape with fortran rule!            
            
            print(np.min(ind[0]), np.min(ind[1]), np.min(ind[2]))
            print(np.max(ind[0]), np.max(ind[1]), np.max(ind[2]))

            print(ind[0][0])
            if(nk>1):
                for n in range(M):
                    
                    i = ind[0,n]-1
                    j = ind[1,n]-1
                    k = ind[2,n]-1
                    #print(i,j,k)
                    ro[i,j,k] = q[0,n]
                    ru[i,j,k] = q[1,n]
                    rv[i,j,k] = q[2,n]
                    rw[i,j,k] = q[3,n]
                    Et[i,j,k] = q[4,n]
            else:
                for n in range(M):
                    i = ind[0,n]-1
                    j = ind[1,n]-1
                    ro[i,j] = q[0,n]
                    ru[i,j] = q[1,n]
                    rv[i,j] = q[2,n]
                    rw[i,j] = q[3,n]
                    Et[i,j] = q[4,n]
                    
        elif version == 'gpu':
        
            flow_name = 'flow_' + str(ib+1)
            rans_name = 'rans_' + str(ib+1)
            
            flow_file = os.path.join(path,casename,flow_name)
            rans_file = os.path.join(path,casename,rans_name)
            
            f = open(flow_file,'rb')
            q   = np.fromfile(f,dtype='float64',count=ni*nj*nk*5)
            f.close()

            if(os.path.exists(rans_file)): 
                f = open(rans_file,'rb')
                v   = np.fromfile(f,dtype='float64',count=ni*nj)
                f.close()
                mut_model = np.reshape(v,[ni,nj,1],'F')
            else:
                mut_model = np.zeros([ni,nj,1])
                        
            q = np.reshape(q,[5,ni,nj,nk],order='F') # make sure to reshape with fortran rule!
            ro = q[0,:,:,:]
            ru = q[1,:,:,:]
            rv = q[2,:,:,:]
            rw = q[3,:,:,:]
            Et = q[4,:,:,:]
            
        
        # get derived quantities
        u = ru/ro
        v = rv/ro
        w = rw/ro
        p = (gam-1.0)*(Et - 0.5*(u*u + v*v + w*w)*ro)
        T = p/(ro*rgas)
        mu = (mu_ref)*( ( mu_tref + mu_cref )/( T + mu_cref ) )*((T/mu_tref)**1.5)  
        alpha = np.arctan2(v,u)*180.0/np.pi
        s = cp*np.log(T/300) - rgas*np.log(p/1e5)
        vel = np.sqrt(u*u + v*v + w*w)
        mach = vel/np.sqrt(gam*rgas*T)
        To = T*(1.0 + (gam-1)*0.5*mach*mach)
        po = p*((To/T)**(gam/(gam-1.0)))
        
        if nk > 1:
                dudx = np.zeros([ni, nj, nk])
                dudy = np.zeros([ni, nj, nk])
                
                dvdx = np.zeros([ni, nj, nk])
                dvdy = np.zeros([ni, nj, nk])
                
                dwdx = np.zeros([ni, nj, nk])
                dwdy = np.zeros([ni, nj, nk])
                
                # Loop over the third dimension (k) to compute gradients for each layer
                for k in range(nk):
                        dudx[:,:,k], dudy[:,:,k] = grad(u[:,:,k], x, y)
                        dvdx[:,:,k], dvdy[:,:,k] = grad(v[:,:,k], x, y)
                        dwdx[:,:,k], dwdy[:,:,k] = grad(w[:,:,k], x, y)

        else:
                # For a 2D case (nk == 1), create 2D arrays to store the gradients
                dudx = np.zeros([ni, nj])
                dudy = np.zeros([ni, nj])
                
                dvdx = np.zeros([ni, nj])
                dvdy = np.zeros([ni, nj])
                
                dwdx = np.zeros([ni, nj])
                dwdy = np.zeros([ni, nj])
                
                # Loop over the 2D grid (k dimension is absent here)
                for k in range(nk):
                        # You don't need to slice the arrays with `k` because it's 2D now
                        dudx[:,:], dudy[:,:] = grad(u[:,:], x, y)
                        dvdx[:,:], dvdy[:,:] = grad(v[:,:], x, y)
                        dwdx[:,:], dwdy[:,:] = grad(w[:,:], x, y)
                
        vortz = dvdx - dudy
        
        vortx = dwdy
        vorty = -dwdx
        
        vort_stretch = vortx*(dudx)#+dvdx+dwdx)+vorty*(dudy+dvdy+dwdy)
        
        a = area(x,y)

        flo[ib]['ro'] = ro
        flo[ib]['ru'] = ru
        flo[ib]['rv'] = rv
        flo[ib]['rw'] = rw
        flo[ib]['Et'] = Et

        flo[ib]['p'] = p
        flo[ib]['u'] = u
        flo[ib]['v'] = v
        flo[ib]['w'] = w
        flo[ib]['T'] = T
        flo[ib]['s'] = s
        flo[ib]['vortx'] = vortx
        flo[ib]['vorty'] = vorty
        flo[ib]['vortz'] = vortz
        flo[ib]['vort_stretch'] = vort_stretch

        flo[ib]['po'] = po
        flo[ib]['To'] = To
        flo[ib]['mach'] = mach
        flo[ib]['mu'] = mu
        flo[ib]['area'] = a

    return flo,blk

def compute_streak_spacing_fft(u, z):
    """
    Estimate spanwise streak spacing from streamwise velocity field using FFT.

    Parameters:
    u (ndarray): 2D array (Nx, Nz) of streamwise velocity at fixed y
    z (ndarray): 2D array (Nx, Nz) of spanwise coordinates (assumed regular along axis 1)

    Returns:
    delta_z: Estimated streak spacing (in physical units)
    """
    # Ensure regular spacing along z
    z_line = z[0, :]  # take the first row; assume z is constant along rows
    dz = z_line[1] - z_line[0]
    Nz = z_line.size

    # Perform FFT along the z direction for each x location
    fft_vals = np.fft.fft(u, axis=1)
    power_spectrum = np.abs(fft_vals) ** 2

    # Average the power spectrum over x (axis 0)
    mean_power = np.mean(power_spectrum[:, 1:Nz//2], axis=0)  # skip zero freq
    freqs = np.fft.fftfreq(Nz, d=dz)[1:Nz//2]  # positive frequencies only

    # Find the peak in the averaged power spectrum
    peak_index = np.argmax(mean_power)
    k_z = 2 * np.pi * freqs[peak_index]  # convert to wavenumber

    # Compute streak spacing
    delta_z = 2 * np.pi / k_z
    """
    # Optional: plot power spectrum
    plt.figure()
    plt.plot(2 * np.pi / freqs, mean_power)
    plt.xlabel("Spanwise spacing Δz")
    plt.ylabel("Power spectrum (avg over x)")
    plt.title("Streak spacing estimation via FFT")
    plt.grid(True)
    plt.show()
    """
    return delta_z,freqs,mean_power

def compute_streak_spacing_autocorr(u, z):
    """
    Estimate streak spacing using spanwise autocorrelation of streamwise velocity.

    Parameters:
    u (ndarray): 2D array (Nx, Nz) of streamwise velocity at fixed y
    z (ndarray): 2D array (Nx, Nz) of spanwise coordinates (assumed regular along axis 1)

    Returns:
    delta_z: Estimated streak spacing (in physical units)
    """
    Nx, Nz = u.shape
    z_line = z[0, :]  # assume regular spanwise spacing
    dz = z_line[1] - z_line[0]
    max_lag = Nz // 2

    # Compute autocorrelation for each x, and average
    autocorr_sum = np.zeros(max_lag)
    for i in range(Nx):
        u_line = u[i, :]
        u_line = u_line - np.mean(u_line)  # zero-mean
        r = np.correlate(u_line, u_line, mode='full')
        r = r[r.size // 2 : r.size // 2 + max_lag]  # keep non-negative lags
        r /= r[0]  # normalize
        autocorr_sum += r

    autocorr_avg = autocorr_sum / Nx
    lags = np.arange(max_lag) * dz

    # Find first minimum or zero crossing
    min_index = np.argmin(autocorr_avg[1:]) + 1  # skip lag=0
    delta_z = lags[min_index]
    """
    # Plot autocorrelation
    plt.figure()
    plt.plot(lags, autocorr_avg)
    plt.axvline(delta_z, color='red', linestyle='--', label=f"Δz ≈ {delta_z:.2f}")
    plt.xlabel("Spanwise lag Δz")
    plt.ylabel("Autocorrelation")
    plt.title("Spanwise Autocorrelation of Streamwise Velocity")
    plt.legend()
    plt.grid(True)
    plt.show()
    """
    return delta_z

def read_flo_hist(casename,idt):
    
    
    flo = {}
        
    
    path = os.getcwd()
    
    # get case details  
    case = read_case(casename)
    
    # unpack case
    blk = case['blk']
      
    # get solver version
    version = case['solver']['version']    

    # get gas props
    gam     = case['gas']['gamma']
    cp      = case['gas']['cp']
    mu_ref  = case['gas']['mu_ref']
    mu_tref = case['gas']['mu_tref']
    mu_cref = case['gas']['mu_cref']
    pr      = case['gas']['pr']
    cv = cp/gam
    rgas = cp-cv     

    for ib in range(len(blk)):
        
        x = blk[ib]['x']
        y = blk[ib]['y']
        flo[ib] = {}
          
        ni,nj = np.shape(blk[ib]['x'])
        nk = case['solver']['nk']

        if(nk>1):
           ro = np.zeros([ni,nj,nk])
           ru = np.zeros([ni,nj,nk])
           rv = np.zeros([ni,nj,nk])
           rw = np.zeros([ni,nj,nk])
           Et = np.zeros([ni,nj,nk])
        else:
           ro = np.zeros([ni,nj])
           ru = np.zeros([ni,nj])
           rv = np.zeros([ni,nj])
           rw = np.zeros([ni,nj])
           Et = np.zeros([ni,nj])
        
    
        if version == 'cpu':
            flow_name = 'flo2_' + str(ib+1) + '_' + str(idt)
            ind_name =  'nod2_' + str(ib+1) + '_' + str(idt)
            
            flow_file = os.path.join(path,casename,flow_name)
            ind_file = os.path.join(path,casename,ind_name)
            
            f = open(flow_file,'rb')
            g = open(ind_file,'rb')
            
            q   = np.fromfile(f,dtype='float64',count=-1)
            ind = np.fromfile(g,dtype='uint32',count=-1)

            
            
            f.close()
            g.close
            
            N = int(len(q)/5)
            M = int(len(ind)/3)
            print(N,M)
            q = np.reshape(q,[5,N],order='F') # make sure to reshape with fortran rule!
            ind = np.reshape(ind,[3,M],order='F') # make sure to reshape with fortran rule!            
            
            print(np.max(ind[0]), np.max(ind[1]), np.max(ind[2]))
            if(nk>1):
                for n in range(M):
                    i = ind[0,n]-1
                    j = ind[1,n]-1
                    k = ind[2,n]-1
                    ro[i,j,k] = q[0,n]
                    ru[i,j,k] = q[1,n]
                    rv[i,j,k] = q[2,n]
                    rw[i,j,k] = q[3,n]
                    Et[i,j,k] = q[4,n]
            else:
                for n in range(M):
                    i = ind[0,n]-1
                    j = ind[1,n]-1
                    ro[i,j] = q[0,n]
                    ru[i,j] = q[1,n]
                    rv[i,j] = q[2,n]
                    rw[i,j] = q[3,n]
                    Et[i,j] = q[4,n]
                    
        elif version == 'gpu':
        
            flow_name = 'flow_' + str(ib+1)
            rans_name = 'rans_' + str(ib+1)
            
            flow_file = os.path.join(path,casename,flow_name)
            rans_file = os.path.join(path,casename,rans_name)
            
            f = open(flow_file,'rb')
            q   = np.fromfile(f,dtype='float64',count=ni*nj*nk*5)
            f.close()

            if(os.path.exists(rans_file)): 
                f = open(rans_file,'rb')
                v   = np.fromfile(f,dtype='float64',count=ni*nj)
                f.close()
                mut_model = np.reshape(v,[ni,nj,1],'F')
            else:
                mut_model = np.zeros([ni,nj,1])
                        
            q = np.reshape(q,[5,ni,nj,nk],order='F') # make sure to reshape with fortran rule!
            ro = q[0,:,:,:]
            ru = q[1,:,:,:]
            rv = q[2,:,:,:]
            rw = q[3,:,:,:]
            Et = q[4,:,:,:]
            
        
        # get derived quantities
        u = ru/ro
        v = rv/ro
        w = rw/ro
        p = (gam-1.0)*(Et - 0.5*(u*u + v*v + w*w)*ro)
        T = p/(ro*rgas)
        mu = (mu_ref)*( ( mu_tref + mu_cref )/( T + mu_cref ) )*((T/mu_tref)**1.5)  
        alpha = np.arctan2(v,u)*180.0/np.pi
        s = cp*np.log(T/300) - rgas*np.log(p/1e5)
        vel = np.sqrt(u*u + v*v + w*w)
        mach = vel/np.sqrt(gam*rgas*T)
        To = T*(1.0 + (gam-1)*0.5*mach*mach)
        po = p*((To/T)**(gam/(gam-1.0)))
        
        if nk > 1:
                dudx = np.zeros([ni, nj, nk])
                dudy = np.zeros([ni, nj, nk])
                
                dvdx = np.zeros([ni, nj, nk])
                dvdy = np.zeros([ni, nj, nk])
                
                dwdx = np.zeros([ni, nj, nk])
                dwdy = np.zeros([ni, nj, nk])
                
                # Loop over the third dimension (k) to compute gradients for each layer
                for k in range(nk):
                        dudx[:,:,k], dudy[:,:,k] = grad(u[:,:,k], x, y)
                        dvdx[:,:,k], dvdy[:,:,k] = grad(v[:,:,k], x, y)
                        dwdx[:,:,k], dwdy[:,:,k] = grad(w[:,:,k], x, y)

        else:
                # For a 2D case (nk == 1), create 2D arrays to store the gradients
                dudx = np.zeros([ni, nj])
                dudy = np.zeros([ni, nj])
                
                dvdx = np.zeros([ni, nj])
                dvdy = np.zeros([ni, nj])
                
                dwdx = np.zeros([ni, nj])
                dwdy = np.zeros([ni, nj])
                
                # Loop over the 2D grid (k dimension is absent here)
                for k in range(nk):
                        # You don't need to slice the arrays with `k` because it's 2D now
                        dudx[:,:], dudy[:,:] = grad(u[:,:], x, y)
                        dvdx[:,:], dvdy[:,:] = grad(v[:,:], x, y)
                        dwdx[:,:], dwdy[:,:] = grad(w[:,:], x, y)
                
        vortz = dvdx - dudy
        
        vortx = dwdy
        vorty = -dwdx
        
        vort_stretch = vortx*(dudx)#+dvdx+dwdx)+vorty*(dudy+dvdy+dwdy)
        
        a = area(x,y)

        flo[ib]['ro'] = ro
        flo[ib]['ru'] = ru
        flo[ib]['rv'] = rv
        flo[ib]['rw'] = rw
        flo[ib]['Et'] = Et

        flo[ib]['p'] = p
        flo[ib]['u'] = u
        flo[ib]['v'] = v
        flo[ib]['w'] = w
        flo[ib]['T'] = T
        flo[ib]['s'] = s
        flo[ib]['vortx'] = vortx
        flo[ib]['vorty'] = vorty
        flo[ib]['vortz'] = vortz
        flo[ib]['vort_stretch'] = vort_stretch

        flo[ib]['po'] = po
        flo[ib]['To'] = To
        flo[ib]['mach'] = mach
        flo[ib]['mu'] = mu
        flo[ib]['area'] = a

    return flo,blk

def read_flo_uc(casename,idt):
    
    
    flo = {}
        
    
    path = os.getcwd()
    
    # get case details  
    case = read_case(casename)
    
    # unpack case
    blk = case['blk']
             
    flo[0] = {}
        
    ni,nj = np.shape(blk[0]['x'])
    nk = case['solver']['nk']

    del blk,case
    gc.collect()

    if(nk>1):
        ro = np.zeros([ni,nj,nk])
        ru = np.zeros([ni,nj,nk])
        rv = np.zeros([ni,nj,nk])
        rw = np.zeros([ni,nj,nk])
        Et = np.zeros([ni,nj,nk])
    else:
        ro = np.zeros([ni,nj])
        ru = np.zeros([ni,nj])
        rv = np.zeros([ni,nj])
        rw = np.zeros([ni,nj])
        Et = np.zeros([ni,nj])
    


    flow_name = 'ucu2_' + str(0+1) + '_' + str(idt)
    ind_name =  'und2_' + str(0+1) + '_' + str(idt)
    
    flow_file = os.path.join(path,casename,flow_name)
    ind_file = os.path.join(path,casename,ind_name)
    
    f = open(flow_file,'rb')
    g = open(ind_file,'rb')
    
    q   = np.fromfile(f,dtype='float64',count=-1)
    ind = np.fromfile(g,dtype='uint32',count=-1)

    
    
    f.close()
    g.close
    
    N = int(len(q)/5)
    M = int(len(ind)/3)
    #print(N,M)
    q = np.reshape(q,[5,N],order='F') # make sure to reshape with fortran rule!
    ind = np.reshape(ind,[3,M],order='F') # make sure to reshape with fortran rule!            
    
    #print(np.max(ind[0]), np.max(ind[1]), np.max(ind[2]))
    if(nk>1):
        for n in range(M):
            i = ind[0,n]-1
            j = ind[1,n]-1
            k = ind[2,n]-1
            ro[i,j,k] = q[0,n]
            ru[i,j,k] = q[1,n]
            rv[i,j,k] = q[2,n]
            rw[i,j,k] = q[3,n]
            Et[i,j,k] = q[4,n]
    else:
        for n in range(M):
            i = ind[0,n]-1
            j = ind[1,n]-1
            ro[i,j] = q[0,n]
            ru[i,j] = q[1,n]
            rv[i,j] = q[2,n]
            rw[i,j] = q[3,n]
            Et[i,j] = q[4,n]

    del f,g,q,ind,ni,nj,nk,N,M
    gc.collect()       
        
    # get derived quantities
    try:
        with open(os.devnull, 'w') as fnull:
            sys.stderr = fnull
            u = ru/ro
            v = rv/ro
            w = rw/ro
            p = (1.4-1.0)*(Et - 0.5*(u*u + v*v + w*w)*ro)
    finally:
        sys.stderr = sys.__stderr__  # Restore stderr


    del ru,rv,rw,Et
    gc.collect()

    # convert to sparse matrices
    print(f"Dense size: {ro.nbytes} bytes")

    # As sparse.COO
    ro_sp = sparse.COO.from_numpy(ro)
    u_sp = sparse.COO.from_numpy(u)
    v_sp = sparse.COO.from_numpy(v)
    w_sp = sparse.COO.from_numpy(w)
    p_sp = sparse.COO.from_numpy(p)
    print(f"sparse.COO size: {ro_sp.data.nbytes + ro_sp.coords.nbytes} bytes")




    del u,v,w,p,ro
    gc.collect()

    flo[0]['p'] = p_sp
    flo[0]['u'] = u_sp
    flo[0]['v'] = v_sp
    flo[0]['w'] = w_sp
    flo[0]['ro'] = ro_sp

    del u_sp,v_sp,w_sp,p_sp,ro_sp
    gc.collect()

    return flo

def read_flo_uc_mem(casename, idt):
    flo = {}

    # get case details  
    case = read_case(casename)
    blk = case['blk']
    ni, nj = np.shape(blk[0]['x'])
    nk = case['solver']['nk']
    shape = (ni, nj, nk) if nk > 1 else (ni, nj)

    del blk, case
    gc.collect()

    flow_name = f'ucu2_1_{idt}'
    ind_name = f'und2_1_{idt}'
    path = os.path.join(os.getcwd(), casename)
    flow_file = os.path.join(path, flow_name)
    ind_file = os.path.join(path, ind_name)

    q = np.fromfile(flow_file, dtype='float64').reshape(5, -1, order='F')  # shape (5, N)
    ind = np.fromfile(ind_file, dtype='uint32').reshape(3, -1, order='F')  # shape (3, N)

    # Convert to 0-based indices
    i = ind[0] - 1
    j = ind[1] - 1
    k = ind[2] - 1
    ni, nj = shape[:2]

    # Flattened physical index to detect duplicate halo cells
    nid = i + j * ni + (k * ni * nj if nk > 1 else 0)
    _, unique_idx = np.unique(nid, return_index=True)

    # Filter coordinates and quantities
    i_u = i[unique_idx]
    j_u = j[unique_idx]
    k_u = k[unique_idx] if nk > 1 else None
    coords = (i_u, j_u, k_u) if nk > 1 else (i_u, j_u)

    ro_data, ru_data, rv_data, rw_data, Et_data = q[:, unique_idx]

    # Avoid division warnings
    with np.errstate(divide='ignore', invalid='ignore'):
        u_data = np.divide(ru_data, ro_data, out=np.zeros_like(ru_data), where=ro_data != 0)
        v_data = np.divide(rv_data, ro_data, out=np.zeros_like(rv_data), where=ro_data != 0)
        w_data = np.divide(rw_data, ro_data, out=np.zeros_like(rw_data), where=ro_data != 0)
        kinetic = 0.5 * ro_data * (u_data**2 + v_data**2 + w_data**2)
        p_data = (1.4 - 1.0) * (Et_data - kinetic)
        T_data = ((Et_data - kinetic)*1.4)/(ro_data*1005)

    # Create sparse COO arrays
    ro_sp = sparse.COO(coords, ro_data, shape=shape)
    u_sp = sparse.COO(coords, u_data, shape=shape)
    v_sp = sparse.COO(coords, v_data, shape=shape)
    w_sp = sparse.COO(coords, w_data, shape=shape)
    p_sp = sparse.COO(coords, p_data, shape=shape)
    T_sp = sparse.COO(coords, T_data, shape=shape)

    flo[0] = {
        'ro': ro_sp,
        'u': u_sp,
        'v': v_sp,
        'w': w_sp,
        'p': p_sp,
        'T': T_sp
    }

    return flo

def read_flo_ucuns_mem(casename, idt):
    flo = {}

    # Get case info
    case = read_case(casename)
    blk = case['blk']
    ni, nj = np.shape(blk[0]['x'])
    nk = case['solver']['nk']
    shape = (ni, nj, nk) if nk > 1 else (ni, nj)

    del blk, case
    gc.collect()

    # File paths
    ucuns_name = f'ucuns_1_{idt}'
    ind_name = f'und2_1_{idt}'
    path = os.path.join(os.getcwd(), casename)
    ucuns_path = os.path.join(path, ucuns_name)
    ind_path = os.path.join(path, ind_name)

    # Read ind
    ind = np.fromfile(ind_path, dtype='uint32').reshape(3, -1, order='F')
    i = ind[0] - 1
    j = ind[1] - 1
    k = ind[2] - 1

    # Flattened physical cell index
    nid = i + j * ni + (k * ni * nj if nk > 1 else 0)
    _, unique_idx = np.unique(nid, return_index=True)

    # Deduplicated coordinates
    i_u = i[unique_idx]
    j_u = j[unique_idx]
    k_u = k[unique_idx] if nk > 1 else None
    coords = (i_u, j_u, k_u) if nk > 1 else (i_u, j_u)
    npts = len(unique_idx)

    # Read raw data
    raw = np.fromfile(ucuns_path, dtype='float64')
    assert raw.size >= 4 * npts, f"Expected at least {4 * npts} values, got {raw.size}"

    raw = raw.reshape(4, -1)  # full field
    raw = raw[:, unique_idx]  # deduplicated

    u_data, v_data, w_data, p_data = raw

    # Build sparse arrays
    u_sp = sparse.COO(coords, u_data, shape=shape)
    v_sp = sparse.COO(coords, v_data, shape=shape)
    w_sp = sparse.COO(coords, w_data, shape=shape)
    p_sp = sparse.COO(coords, p_data, shape=shape)

    flo[0] = {
        'ud': u_sp,
        'vd': v_sp,
        'wd': w_sp,
        'p': p_sp
    }

    return flo

def sum_sparse_arrays(arrays):
    total = arrays[0]
    for a in arrays[1:]:
        total = total + a
    return total

def compute_ygradients(vars, y_coords, kstart):
    ni, nj, nk = vars.shape
    var_dx2 = np.empty((ni, nj, nk - kstart))

    for i in range(ni):
        for k in range(kstart, nk):
            y = y_coords[i, :, k]  # shape (Ny,)
            v = vars[i, :, k]  # shape (Ny,)
            dvars_dy = np.empty(nj)

            # Forward difference at the start
            dvars_dy[0] = (v[1] - v[0]) / (y[1] - y[0])
            # Backward difference at the end
            dvars_dy[-1] = (v[-1] - v[-2]) / (y[-1] - y[-2])
            # Central difference for interior points
            dy_forward = y[2:] - y[1:-1]
            dy_backward = y[1:-1] - y[:-2]
            dv_forward = v[2:] - v[1:-1]
            dv_backward = v[1:-1] - v[:-2]
            dvars_dy[1:-1] = (dv_forward / dy_forward * dy_backward +
                        dv_backward / dy_backward * dy_forward) / (dy_forward + dy_backward)

            var_dx2[i, :, k - kstart] = dvars_dy

    return var_dx2

def read_nd_grid(casename,ni,nj):
    """
    Reads the non-dimensional grid data from a file.

    Parameters:
    casename (str): The name of the case directory.

    Returns:
    dict: A dictionary containing the non-dimensional grid data with keys 'x', 'yd99', and 'yp'.
    """
    filepath = f'{casename}/geom_nd.txt'
    data = np.loadtxt(filepath)
    geom_nd = {}

    geom_nd[0] = {
        'x': data[:, 0],
        'yd99': data[:, 1],
        'yp': data[:, 2]
    }
    if ni > 1:
        geom_nd[0]['x'] = geom_nd[0]['x'].reshape((ni, nj), order='C')
        geom_nd[0]['yd99'] = geom_nd[0]['yd99'].reshape((ni, nj), order='C')
        geom_nd[0]['yp'] = geom_nd[0]['yp'].reshape((ni, nj), order='C')
    else:
        geom_nd[0]['x'] = geom_nd[0]['x'].reshape((nj,), order='C')
        geom_nd[0]['yd99'] = geom_nd[0]['yd99'].reshape((nj,), order='C')
        geom_nd[0]['yp'] = geom_nd[0]['yp'].reshape((nj,), order='C')
    return geom_nd

def write_freestream_blade(output_dir, x_arr, xstart, xpeak, xend, Mstart, Mpeak, Mend, vin, cp, Toin, Poin, gamma, mu_ref):
    """
    Writes the freestream conditions to a file.

    Parameters:
    output_dir (str): The directory where the output file will be saved.
    x_arr (numpy.ndarray): Array of x-coordinates.
    xs_in (float): Start x-coordinate for the initial condition.
    xe_in (float): End x-coordinate for the initial condition.
    xs_K (float): Start x-coordinate for the K region.
    xe_K (float): End x-coordinate for the K region.
    K (float): Constant used in the velocity calculation in the K region.
    vin (float): Initial velocity.
    cp (float): Specific heat at constant pressure.
    Toin (float): Total temperature.
    Poin (float): Total pressure.
    gamma (float): Ratio of specific heats.
    mu_ref (float): Reference viscosity.


    Returns:
    p_arr[-1] (float): The pressure at the last x-coordinate.
    """
    gm1 = gamma - 1.0
    R_gas = cp*(1-(1/gamma))
    ro_ref = Poin/(R_gas*Toin)
    gm1 = gamma -1
    nu_ref = mu_ref/ro_ref

    vel_arr = np.zeros_like(x_arr)
    p_arr = np.zeros_like(x_arr)

    #set the free stream conditions
    for x in x_arr:
        
        if x < xstart:
            u = vin

            M = Mstart
            p = Poin*(1+0.5*gm1*M**2)**(-gamma/gm1)

            vel_arr[x_arr == x] = u
            p_arr[x_arr == x] = p

        elif xstart <= x < xpeak:

            M = Mstart + (Mpeak - Mstart)*((x - xstart)/(xpeak - xstart))#np.sqrt((vstarsq)/(gm1*(1-0.5*vstarsq)))
            u = np.sqrt(gm1)*M*((1+gm1/2 * M**2)**(-0.5))*np.sqrt(cp*Toin)

            p = Poin*(1+0.5*gm1*M**2)**(-gamma/gm1)

            vel_arr[x_arr == x] = u
            p_arr[x_arr == x] = p
        
        elif xpeak <= x <= xend:
            M = Mpeak + (Mend - Mpeak)*((x - xpeak)/(xend - xpeak))
            u = np.sqrt(gm1)*M*((1+gm1/2 * M**2)**(-0.5))*np.sqrt(cp*Toin)
            
            p = Poin * (1 + 0.5 * gm1 * M ** 2) ** (-gamma / gm1)

            vel_arr[x_arr == x] = u
            p_arr[x_arr == x] = p
    
    dudx = np.diff(vel_arr) / np.diff(x_arr)
    kparam = nu_ref * ((vel_arr[0:-1]) ** (-2)) * dudx

    fig, axs = plt.subplots(2, 1, sharex=True, figsize=(10, 8))

    axs[0].plot(x_arr, vel_arr, label='Velocity', color='k')
    axs[0].set_ylabel('$U_\infty$')


    axs[1].plot(x_arr[:-1], kparam, label='K', color='k')
    axs[1].axhline(3e-6, color='gray', linestyle='--', linewidth=0.8)
    axs[1].set_xlabel('x')
    axs[1].set_ylabel('K')

    plt.show()
            
    with open(f'{output_dir}/freestream.txt', 'w', encoding="ascii") as fidfree:
        fidfree.write(f"{int(len(x_arr))}\r\n")
        for i in range(len(x_arr)):
            fidfree.write(f"{x_arr[i]:20.16} {vel_arr[i]:20.16e} {p_arr[i]:20.16e}\r\n")
    
    return p_arr[-1]

def _solve_ratio(n, S):
    if abs(S - n) < 1e-9: return 1.0
    lo, hi = (1.0 + 1e-12, 8.0) if S > n else (1e-6, 1.0 - 1e-12)
    f = lambda r: (r**n - 1.0) / (r - 1.0) - S
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0: hi = mid
        else: lo = mid
    return 0.5 * (lo + hi)

def _ygrid_2zone(nj, ywall, H_top, y_fine, n_fine):
    n1 = int(n_fine); n2 = (nj - 1) - n1
    r1  = _solve_ratio(n1, y_fine / ywall)
    dy1 = ywall * r1**np.arange(n1)
    d0  = dy1[-1] * r1
    r2  = _solve_ratio(n2, (H_top - y_fine) / d0)
    dy2 = d0 * r2**np.arange(n2)
    yv  = np.concatenate([[0.0], np.cumsum(np.concatenate([dy1, dy2]))])
    return yv / yv[-1]

def write_blockdims_clust(output_dir, L, H, H2, span, ywall, ni, nj, nk, xtrip, rtrip, sigma, offset, clustering=False, plot=False, trip_pitch=None, y_fine=None, n_fine=150):
    """
    Generates a 2D grid of block dimensions and writes them to a file.
    Clustering (if enabled) only affects x-direction spacing.

    Parameters:
    output_dir (str): Directory for the output file.
    L (float): Total length of the block.
    H (float): Initial height of the block.
    H2 (float): Final height of the block.
    ywall (float): Y-coordinate of the wall.
    ni (int): Number of grid points in x-direction.
    nj (int): Number of grid points in y-direction.
    xtrip (float): Location (in same units as L) where clustering is desired.
    clustering (bool, optional): If True, apply clustering around xtrip.
    cluster_strength (float, optional): Controls clustering strength.
    plot (bool, optional): If True, show a reduced grid plot.
    plot_stride_i, plot_stride_j (int, optional): Strides for grid plotting.

    Returns:
    x, y (numpy arrays): The x and y coordinates of the grid.
    """

    x = np.zeros((ni, nj))
    y = np.zeros((ni, nj))
    z = np.linspace(0,span,nk)

    # --- x-direction distribution ---
    if not clustering:
        fi = np.linspace(0, 1, ni)
    else:
        # --- Gaussian weighting centered at xtrip ---
        xfine = np.linspace(0, L, 5000)
        w = np.exp(-0.5 * ((xfine - xtrip) / sigma)**2) + offset

        # cumulative integral -> normalized CDF
        cdf = integrate.cumtrapz(w, xfine, initial=0)
        cdf = cdf/cdf[-1]  # normalize to [0, 1]

        # invert CDF: map uniform s ∈ [0,1] to clustered x/L
        s = np.linspace(0, 1, ni)
        inv_cdf = interp1d(cdf, xfine / L, kind='linear', fill_value="extrapolate")
        fi = inv_cdf(s)

    x_coords = fi * L  # physical x positions

    # --- Build grid ---
    for i in range(ni):
        xnow = x_coords[i]
        yprof = H + (xnow / L) * (H2 - H)
        if y_fine is None:                                    # <-- replaces
            fj = spacing(nj, fexpan(yprof / ywall, nj), 0)    #     fy_expan =
        else:                                                 #     fexpan(...)
            fj = _ygrid_2zone(nj, ywall, yprof, y_fine, n_fine)  #  fj = spacing(...)
        for j in range(nj):
            x[i, j] = xnow
            y[i, j] = yprof * fj[j]
    """        
    for i in range(ni):
        y[i, :] = y[i, -1] - y[i, :]
        y[i, :] = y[i, ::-1] # flip y to start from wall
    """

    #print(y[0,:])

    # --- Write block dimensions ---
    with open(f'{output_dir}/blockdims.txt', 'w', encoding="ascii") as fid2:
        fid2.write(f"{ni} {nj} {1}\n")

    # --- Optional plot ---
    if plot:
        plt.figure(figsize=(8, 3))
        for i in range(0, ni):
            plt.plot(x[i, :], y[i, :], color='b', lw=0.5)
        for j in range(0, nj):
            plt.plot(x[:, j], y[:, j], color='r', lw=0.5)
        plt.axvline(xtrip, color='k', ls='--', lw=1, label='xtrip')

        #plot the trip
        w = Wedge((xtrip,0), rtrip, 0, 180, facecolor='cyan', alpha=0.5)
        plt.gca().add_patch(w)

        plt.axis('equal')
        plt.tight_layout()
        plt.show()

        itrip = np.argmin(np.abs(x[:,0]-xtrip))

        #plot z-y plane at i=0
        plt.figure(figsize=(6, 4))
        for k in range(0, nk):
            plt.plot(np.full_like(y[itrip, :], z[k]), y[itrip, :], color='b', lw=0.5)

        for j in range(0, nj):
            plt.plot(z, np.full_like(z, y[itrip, j]), color='b', lw=0.5)

        plt.axis('equal')
        plt.tight_layout()
        plt.tight_layout()

        # same Fortran logic
        trip_scale = rtrip
        trip_gap = trip_pitch if trip_pitch is not None else 4 * trip_scale
        numtrip = int(np.floor(span / trip_gap)) + 1
        numtrip = max(numtrip, 2)
        ztrip_list = [(n - 1) * trip_gap for n in range(1, numtrip + 1)]

        # Draw each trip as a semicircle (flat side on wall)
        for inx, ztrip in enumerate(ztrip_list):
            # Wedge(center, radius, θ1, θ2)
            if inx ==0:

                trip = Wedge(center=(ztrip, 0),
                        r=trip_scale,
                        theta1=0, theta2=90,
                        facecolor='cyan',
                        alpha=0.5,
                        label='trip')
            elif inx == numtrip - 1:
                trip = Wedge(center=(ztrip, 0),
                        r=trip_scale,
                        theta1=90, theta2=180,
                        facecolor='cyan',
                        alpha=0.5,
                        label='trip')           
            else:
                trip = Wedge(center=(ztrip, 0),
                            r=trip_scale,
                            theta1=0, theta2=180,
                            facecolor='cyan',
                            alpha=0.5)
            plt.gca().add_patch(trip)

        plt.show()

        # --- y-grid diagnostics (wall column, i=0) ---
    yw   = y[0, :]
    dyw  = np.diff(yw)
    d99  = y_fine / 4.5 if y_fine is not None else None
    print('--- y-grid ---')
    print(f'  nj            = {nj}')
    print(f'  H_top         = {yw[-1]:.6g}' + (f'  ({yw[-1]/d99:.3g} d99)' if d99 else ''))
    print(f'  dy_wall       = {dyw[0]:.4e}' + (f'  ({dyw[0]/d99:.4g} d99, d99/{d99/dyw[0]:.0f})' if d99 else ''))
    print(f'  dy_max        = {dyw.max():.4e}' + (f'  (d99/{d99/dyw.max():.1f})' if d99 else ''))
    print(f'  dy_max/dy_wall= {dyw.max()/dyw[0]:.3g}')
    if y_fine is not None:
        ji = int(n_fine)
        print(f'  fine zone     : j=0..{ji}  ->  {yw[ji]:.6g} ({yw[ji]/d99:.3g} d99)')
        r1 = (dyw[1:ji]   / dyw[:ji-1]).mean()
        r2 = (dyw[ji+1:]  / dyw[ji:-1]).mean()
        print(f'  r_fine (mean) = {r1:.5g}   dy_fine_end = d99/{d99/dyw[ji-1]:.1f}')
        print(f'  r_outer(mean) = {r2:.5g}   dy_outer_end= d99/{d99/dyw[-1]:.1f}')
        print(f'  r jump @ iface= {abs(r2-r1):.2e}  (want << 0.05)')
        print(f'  cells: fine={ji}  outer={nj-1-ji}')
    print('--------------')

    # --- mesh quality metrics ---
    dz   = span / (nk - 1)
    dxi  = np.diff(x, axis=0)               # (ni-1, nj)  streamwise edge
    dyi  = np.diff(y, axis=0)               # (ni-1, nj)  j-line tilt
    dyj  = np.diff(y, axis=1)               # (ni, nj-1)  wall-normal edge
    dxj  = np.diff(x, axis=1)               # = 0 (x const in j)

    # aspect ratios (cell-aligned to (ni-1, nj-1))
    DX, DY = dxi[:, :-1], dyj[:-1, :]
    AR_xy = DX / DY                         # streamwise / wall-normal
    AR_zy = dz / DY                         # spanwise  / wall-normal
    AR_zx = dz / DX                         # spanwise  / streamwise

    # non-orthogonality (skewness): angle between i- and j-edges
    ei = np.stack([dxi[:, :-1], dyi[:, :-1]])
    ej = np.stack([dxj[:-1, :], dyj[:-1, :]])
    dot  = ei[0]*ej[0] + ei[1]*ej[1]
    nrm  = np.hypot(*ei) * np.hypot(*ej)
    ang  = np.degrees(np.arccos(np.clip(dot/nrm, -1, 1)))
    skew = np.abs(90.0 - ang)               # deg from orthogonal

    # smoothness (neighbour growth ratio) per direction
    gx = dxi[1:, 0] / dxi[:-1, 0]           # i-growth (wall row)
    gy = dyj[0, 1:] / dyj[0, :-1]           # j-growth (inlet col)

    print('--- mesh quality ---')
    print(f'  dz               = {dz:.4e}')
    print(f'  AR x/y  max      = {AR_xy.max():.3g}   (near wall, expected high)')
    print(f'  AR x/y  @wall    = {AR_xy[:,0].max():.3g}')
    print(f'  AR z/y  max      = {AR_zy.max():.3g}')
    print(f'  AR z/x  min/max  = {AR_zx.min():.3g} / {AR_zx.max():.3g}')
    print(f'  skew  max/mean   = {skew.max():.3g} / {skew.mean():.3g} deg')
    print(f'  skew  @trip col  = {skew[np.argmin(np.abs(x[:-1,0]-xtrip)),:].max():.3g} deg')
    print(f'  i-growth min/max = {gx.min():.4g} / {gx.max():.4g}')
    print(f'  j-growth min/max = {gy.min():.4g} / {gy.max():.4g}')
    print(f'  worst growth     = {max(gx.max(), gy.max(), 1/gx.min(), 1/gy.min()):.4g}  (want < 1.05)')
    print('--------------------')

    return x, y

def extend_k_direction(casename, flo, blk):
    """
    Takes flo dictionary from read_flo(), duplicates data in the k-direction,
    and writes extended flo2_* and nod2_* files.

    Produces new file: casename

    ni, nj, nk = ro2.shape

    iarray = np.zeros((ni, nj, nk), dtype=np.uint32)
    jarray = np.zeros((ni, nj, nk), dtype=np.uint32)
    karray = np.zeros((ni, nj, nk), dtype=np.uint32)

    nod_list = []
    q_list = []
    for k in range(nk):
        for j in range(nj):
            for i in range(ni):
                iarray[i, j, k] = i + 1
                jarray[i, j, k] = j + 1
                karray[i, j, k] = k + 1

                nod_list.append(i + 1)
                nod_list.append(j + 1)
                nod_list.append(k + 1)

                q_list.append(ro2[i, j, k])
                q_list.append(ru2[i, j, k])
                q_list.append(rv2[i, j, k])
                q_list.append(rw2[i, j, k])
                q_list.append(Et2[i, j, k])


    nod_array = np.array(nod_list, dtype=np.uint32)
    q =  np.array(q_list, dtype=np.float64)

    q.astype("float64").tofile(flow_file)
    nod_array.astype('uint32').tofile(ind_file) 
    """

    outdir = casename
    os.makedirs(outdir, exist_ok=True)

    nk_old = np.shape(flo[0]['ro'])[2]
    nk_new = nk_old * 2


    for ib in range(len(blk)):

        # ---------- original array shapes ----------
        ro = flo[ib]["ro"]
        ru = flo[ib]["ru"]
        rv = flo[ib]["rv"]
        rw = flo[ib]["rw"]
        Et = flo[ib]["Et"]

        # ---------- duplicate in k-direction ----------
        ro2 = np.concatenate([ro, ro], axis=2)
        ru2 = np.concatenate([ru, ru], axis=2)
        rv2 = np.concatenate([rv, rv], axis=2)
        rw2 = np.concatenate([rw, rw], axis=2)
        Et2 = np.concatenate([Et, Et], axis=2)

        print(np.shape(ro2))

        # put back into flo dict
        flo[ib]["ro"] = ro2
        flo[ib]["ru"] = ru2
        flo[ib]["rv"] = rv2
        flo[ib]["rw"] = rw2
        flo[ib]["Et"] = Et2

        # ---------- write updated flo2_* file ----------
        flow_name = f"flo2_{ib+1}"
        flow_file = os.path.join(outdir, flow_name)

        # ---------- write updated nod2_* file ----------
        ind_name = f"nod2_{ib+1}"
        ind_file = os.path.join(outdir, ind_name)

        ni, nj, nk = ro2.shape

        # Create index arrays
        iarray, jarray, karray = np.meshgrid(
            np.arange(1, ni + 1, dtype=np.uint32),
            np.arange(1, nj + 1, dtype=np.uint32),
            np.arange(1, nk + 1, dtype=np.uint32),
            indexing='ij'
        )

        # Flatten the arrays
        nod_array = np.stack([iarray.ravel(), jarray.ravel(), karray.ravel()], axis=1).ravel()
        q = np.stack([ro2.ravel(), ru2.ravel(), rv2.ravel(), rw2.ravel(), Et2.ravel()], axis=1).ravel()

        # Write to files
        q.astype("float64").tofile(flow_file)
        nod_array.astype('uint32').tofile(ind_file)

    
        #update span.txt with new span
        # --- read span.txt ---
        data = np.loadtxt(f"{casename}/span_{ib+1}.txt")

        z  = data[:,0]
        dz = data[:,1]

        # original length
        L = z[-1]

        # --- construct doubled domain ---
        # second half = original z + L
        z2 = z + L
        dz2 = dz.copy()

        # concatenate
        z_new  = np.concatenate([z,  z2])
        dz_new = np.concatenate([dz, dz2])

        # stack columns
        out = np.column_stack([z_new, dz_new])

        # --- write updated file ---
        np.savetxt(f"{casename}/span_{ib+1}.txt", out, fmt="%.16e")


    #update input_cpu.txt with new nk
    # ---- read input_cpu.txt lines ----
    with open(f"{casename}/input_cpu.txt", "r") as f:
        lines = f.readlines()
    
    nb = int(lines[0].strip())  # number of blocks

    for ib in range(1,nb+1):
        # ---- update line 2: nk -> nk*2 ----
        # line: "500 50 50"
        parts = lines[2*ib - 1].split()
        ni = int(parts[0])
        nj = int(parts[1])
        nk = int(parts[2])
        parts[2] = str(nk * 2)
        lines[1] = " ".join(parts) + "\n"

        procs = lines[2*ib].split()
        nproci = int(procs[0])
        nprocj = int(procs[1])
        nprock = int(procs[2])
        nprock_new = nprock * 2
        procs[2] = str(nprock_new)
        lines[2] = " ".join(procs) + "\n"

    # ---- update the span length line ----
    # It is the line containing two floats, the first being z_max
    for i, line in enumerate(lines):
        cols = line.strip().split()
        if abs(float(cols[0]) - float(z[-1])) < 1e-12:
            # detect the span line by matching the original span length
            try:
                val = float(cols[0])
            except:
                continue
            if abs(val - float(z[-1])) < 1e-12:
                cols[0] = f"{z_new[-1]:.16f}"
                lines[i] = " ".join(cols) + "\n"
                break

    # ---- write updated file ----
    with open(f"{casename}/input_cpu.txt", "w") as f:
        f.writelines(lines)

    print(f"Extended domain written to: {outdir}")

def read_flo_planei(casename, i_plane=0, suff=''):
    
    flo = {}
        
    path = os.getcwd()
    
    # get case details  
    case = read_case(casename)
    
    # unpack case
    blk = case['blk']
      
    # get solver version
    version = case['solver']['version']    

    # get gas props
    gam     = case['gas']['gamma']
    cp      = case['gas']['cp']
    mu_ref  = case['gas']['mu_ref']
    mu_tref = case['gas']['mu_tref']
    mu_cref = case['gas']['mu_cref']
    pr      = case['gas']['pr']
    cv = cp/gam
    rgas = cp-cv     

    for ib in range(len(blk)):
        
        x = blk[ib]['x']
        y = blk[ib]['y']
        flo[ib] = {}
          
        ni, nj = np.shape(blk[ib]['x'])
        nk = case['solver']['nk']

        ro = np.zeros([nj, nk])
        ru = np.zeros([nj, nk])
        rv = np.zeros([nj, nk])
        rw = np.zeros([nj, nk])
        Et = np.zeros([nj, nk])
        
        if version == 'cpu':
            flow_name = 'flo2_' + str(ib+1) + f'{suff}'
            ind_name = 'nod2_' + str(ib+1) + f'{suff}'

            
            flow_file = os.path.join(path, casename, flow_name)
            ind_file = os.path.join(path, casename, ind_name)
            
            f = open(flow_file, 'rb')
            g = open(ind_file, 'rb')
            
            # Read entire index file to find records matching the requested i plane
            g.seek(0)
            ind_raw = np.fromfile(g, dtype='uint32', count=-1)
            num_records = len(ind_raw) // 3
            ind_array = np.reshape(ind_raw, [3, num_records], order='F')
            
            # Find records where i matches i_plane (converting to 0-based indexing)
            matching_records = np.where((ind_array[0, :] - 1) == i_plane)[0]
            
            count = 0
            for record_idx in matching_records:
                # Read indices for this record
                i_idx = ind_array[0, record_idx] - 1
                j_idx = ind_array[1, record_idx] - 1
                k_idx = ind_array[2, record_idx] - 1
                
                # Read flow data at this record position (5 float64 = 40 bytes per record)
                f.seek(record_idx * 5 * 8)
                q = np.fromfile(f, dtype='float64', count=5)
                
                ro[j_idx, k_idx] = q[0]
                ru[j_idx, k_idx] = q[1]
                rv[j_idx, k_idx] = q[2]
                rw[j_idx, k_idx] = q[3]
                Et[j_idx, k_idx] = q[4]
                
                count += 1
            
            f.close()
            g.close()
            
            print(f"Read {count} records for i={i_plane} plane")

        flo[ib]['ro'] = ro
        flo[ib]['ru'] = ru
        flo[ib]['rv'] = rv
        flo[ib]['rw'] = rw
        flo[ib]['Et'] = Et

    return flo, blk, ni, nj, nk
    
def read_flo_planek(casename, k_plane=0, suff=''):
    
    flo = {}
        
    path = os.getcwd()
    
    # get case details  
    case = read_case(casename)
    
    # unpack case
    blk = case['blk']
      
    # get solver version
    version = case['solver']['version']    

    # get gas props
    gam     = case['gas']['gamma']
    cp      = case['gas']['cp']
    mu_ref  = case['gas']['mu_ref']
    mu_tref = case['gas']['mu_tref']
    mu_cref = case['gas']['mu_cref']
    pr      = case['gas']['pr']
    cv = cp/gam
    rgas = cp-cv     

    for ib in range(len(blk)):
        
        x = blk[ib]['x']
        y = blk[ib]['y']
        flo[ib] = {}
          
        ni, nj = np.shape(blk[ib]['x'])
        nk = case['solver']['nk']

        ro = np.zeros([ni, nj])
        ru = np.zeros([ni, nj])
        rv = np.zeros([ni, nj])
        rw = np.zeros([ni, nj])
        Et = np.zeros([ni, nj])
        
        if version == 'cpu':
            flow_name = 'flo2_' + str(ib+1) + f'{suff}'
            ind_name = 'nod2_' + str(ib+1) + f'{suff}'
            
            flow_file = os.path.join(path, casename, flow_name)
            ind_file = os.path.join(path, casename, ind_name)
            
            f = open(flow_file, 'rb')
            g = open(ind_file, 'rb')
            
            # Calculate byte offsets for constant k plane
            # Data structure: do k, do j, do i
            # For constant k, we need all (i,j) records at that k value
            
            # Read entire index file to find records matching the requested k plane
            g.seek(0)
            ind_raw = np.fromfile(g, dtype='uint32', count=-1)
            num_records = len(ind_raw) // 3
            ind_array = np.reshape(ind_raw, [3, num_records], order='F')
            
            # Find records where k matches k_plane (converting to 0-based indexing)
            matching_records = np.where((ind_array[2, :] - 1) == k_plane)[0]
            
            count = 0
            for record_idx in matching_records:
                # Read indices for this record
                i_idx = ind_array[0, record_idx] - 1
                j_idx = ind_array[1, record_idx] - 1
                k_idx = ind_array[2, record_idx] - 1
                
                # Read flow data at this record position (5 float64 = 40 bytes per record)
                f.seek(record_idx * 5 * 8)
                q = np.fromfile(f, dtype='float64', count=5)
                
                ro[i_idx, j_idx] = q[0]
                ru[i_idx, j_idx] = q[1]
                rv[i_idx, j_idx] = q[2]
                rw[i_idx, j_idx] = q[3]
                Et[i_idx, j_idx] = q[4]
                
                count += 1
            
            f.close()
            g.close()
            
            print(f"Read {count} records for k={k_plane} plane")

        flo[ib]['ro'] = ro
        flo[ib]['ru'] = ru
        flo[ib]['rv'] = rv
        flo[ib]['rw'] = rw
        flo[ib]['Et'] = Et

    return flo, blk, ni, nj, nk

def read_flopv(casename):
    
    
    flo = {}
        
    
    path = os.getcwd()
    
    # get case details  
    case = read_case(casename)
    
    # unpack case
    blk = case['blk']
      
    # get solver version
    version = case['solver']['version']    

    # get gas props
    gam     = case['gas']['gamma']
    cp      = case['gas']['cp']
    mu_ref  = case['gas']['mu_ref']
    mu_tref = case['gas']['mu_tref']
    mu_cref = case['gas']['mu_cref']
    pr      = case['gas']['pr']
    cv = cp/gam
    rgas = cp-cv     

    for ib in range(len(blk)):
        
        x = blk[ib]['x']
        y = blk[ib]['y']
        flo[ib] = {}
          
        ni,nj = np.shape(blk[ib]['x'])
        nk = case['solver']['nk']

        if(nk>1):
           ro = np.zeros([ni,nj,nk])
           ru = np.zeros([ni,nj,nk])
           rv = np.zeros([ni,nj,nk])
           rw = np.zeros([ni,nj,nk])
           Et = np.zeros([ni,nj,nk])
        else:
           ro = np.zeros([ni,nj])
           ru = np.zeros([ni,nj])
           rv = np.zeros([ni,nj])
           rw = np.zeros([ni,nj])
           Et = np.zeros([ni,nj])
        
    
        if version == 'cpu':
            flow_name = 'flo2_' + str(ib+1)
            ind_name =  'nod2_' + str(ib+1)
            
            flow_file = os.path.join(path,casename,flow_name)
            ind_file = os.path.join(path,casename,ind_name)
            
            f = open(flow_file,'rb')
            g = open(ind_file,'rb')
            
            q   = np.fromfile(f,dtype='float64',count=-1)
            ind = np.fromfile(g,dtype='uint32',count=-1)

            
            f.close()
            g.close
            
            N = int(len(q)/5)
            M = int(len(ind)/3)
            print(N,M)
            q = np.reshape(q,[5,N],order='F') # make sure to reshape with fortran rule!
            ind = np.reshape(ind,[3,M],order='F') # make sure to reshape with fortran rule!            
            
            print(np.max(ind[0]), np.max(ind[1]), np.max(ind[2]))
            if(nk>1):
                for n in range(M):
                    i = ind[0,n]-1
                    j = ind[1,n]-1
                    k = ind[2,n]-1
                    ro[i,j,k] = q[0,n]
                    ru[i,j,k] = q[1,n]
                    rv[i,j,k] = q[2,n]
                    rw[i,j,k] = q[3,n]
                    Et[i,j,k] = q[4,n]

            else:
                for n in range(M):
                    i = ind[0,n]-1
                    j = ind[1,n]-1
                    ro[i,j] = q[0,n]
                    ru[i,j] = q[1,n]
                    rv[i,j] = q[2,n]
                    rw[i,j] = q[3,n]
                    Et[i,j] = q[4,n]
                    
        elif version == 'gpu':
        
            flow_name = 'flow_' + str(ib+1)
            rans_name = 'rans_' + str(ib+1)
            
            flow_file = os.path.join(path,casename,flow_name)
            rans_file = os.path.join(path,casename,rans_name)
            
            f = open(flow_file,'rb')
            q   = np.fromfile(f,dtype='float64',count=ni*nj*nk*5)
            f.close()

            if(os.path.exists(rans_file)): 
                f = open(rans_file,'rb')
                v   = np.fromfile(f,dtype='float64',count=ni*nj)
                f.close()
                mut_model = np.reshape(v,[ni,nj,1],'F')
            else:
                mut_model = np.zeros([ni,nj,1])
                        
            q = np.reshape(q,[5,ni,nj,nk],order='F') # make sure to reshape with fortran rule!
            ro = q[0,:,:,:]
            ru = q[1,:,:,:]
            rv = q[2,:,:,:]
            rw = q[3,:,:,:]
            Et = q[4,:,:,:]
        
        del q, ind
        gc.collect()
            
        
        # get derived quantities
        u = ru/ro
        v = rv/ro
        w = rw/ro
        p = (gam-1.0)*(Et - 0.5*(u*u + v*v + w*w)*ro)
        T = p/(ro*rgas)
        
        flo[ib]['ro'] = ro
        flo[ib]['ru'] = ru
        flo[ib]['rv'] = rv
        flo[ib]['rw'] = rw
        flo[ib]['Et'] = Et

        flo[ib]['p'] = p
        flo[ib]['u'] = u
        flo[ib]['v'] = v
        flo[ib]['w'] = w
        flo[ib]['T'] = T

    return flo,blk

def process_single_file(args):
    """Process a single mean file and return weighted statistics"""
    nf, ib, path, casename, nstats, ni, nj, wgt = args
    
    # Read flow file
    flow_name = 'mean2_' + str(ib+1) + '_' + str(nf)
    flow_file = os.path.join(path, casename, flow_name)
    flow_bytes = os.path.getsize(flow_file)
    N = flow_bytes // (8 * nstats)   # float64 = 8 bytes
    qq = np.memmap(flow_file, dtype=np.float64, mode='r', shape=(nstats, N), order='F')
    
    # Read index file
    ind_name = 'mnod2_' + str(ib+1) + '_' + str(nf)
    ind_file = os.path.join(path, casename, ind_name)
    ind_bytes  = os.path.getsize(ind_file)
    M = ind_bytes  // (4 * 3)         # uint32 = 4 bytes
    ind = np.memmap(ind_file, dtype=np.uint32, mode='r', shape=(3, M), order='F')

    # Initialize arrays for this file
    file_stats = np.zeros([24, ni, nj])  # 24 statistics
    icount = np.zeros(ni * nj * 3)
    
    # Accumulate weighted statistics
    for n in range(M):
        i = ind[0, n] - 1
        j = ind[1, n] - 1
        nid = i + j * ni
        
        if (i < ni) and (j < nj) and (icount[nid] == 0):
            file_stats[:, i, j] = qq[:24, n] * wgt
            icount[nid] = 1
    
    return file_stats

def read_2d_mean_parallel(casename, nfiles, num_processes=8):
    
    nstats_prim = 11
    nstats_bud = 6
    nphase = 0
    nstats = 24 + 11 * nphase

    flo = {}
    path = os.getcwd()

    # Read mean_time file
    f = os.path.join(path, casename, 'mean_time.txt')
    mean_time = np.loadtxt(f, dtype={'names': ('nmean', 'time', 'dt'),
                                      'formats': ('i', 'f', 'f')})
    if mean_time.ndim == 0:
        mean_time = mean_time.reshape(1)

    nfmax = len(mean_time['time'])
       
    # File selection logic (same as original)
    if(len(nfiles) == 1):
        if (nfiles[0] >= nfmax) or (nfiles[0] == 0):
            nfile = mean_time['nmean']
            time = mean_time['time']
            dt = mean_time['dt']
        elif nfiles[0] < 0:
            nfnow = np.abs(nfiles) - 1
            nfile = mean_time['nmean'][nfnow]
            time = mean_time['time'][nfnow]
            dt = mean_time['dt'][nfnow]
        else:
            nfile = mean_time['nmean'][-nfiles[0]:]
            time = mean_time['time'][-nfiles[0]:]
            dt = mean_time['dt'][-nfiles[0]:]
    else:
        nfile = mean_time['nmean'][nfiles[0]-1:nfiles[1]]
        time = mean_time['time'][nfiles[0]-1:nfiles[1]]
        dt = mean_time['dt'][nfiles[0]-1:nfiles[1]]
       
    total_time = np.sum(dt)
    try:
        iter(nfile)
    except TypeError:
        nfile = list([nfile])
        time = list([time])
        dt = list([dt])
    
    nfiles_count = len(dt)
    
    # Get case details
    case = read_case(casename)
    blk = case['blk']
    version = case['solver']['version']
    
    # Get gas props
    gam = case['gas']['gamma']
    cp = case['gas']['cp']
    mu_ref = case['gas']['mu_ref']
    mu_tref = case['gas']['mu_tref']
    mu_cref = case['gas']['mu_cref']
    pr = case['gas']['pr']
    cv = cp / gam
    rgas = cp - cv
    bcs = case['bcs']
    
    # Process each block
    for ib in range(len(blk)):
        
        x = blk[ib]['x']
        y = blk[ib]['y']
        flo[ib] = {}
        ni, nj = np.shape(blk[ib]['x'])
        
        wgt = 1.0 / total_time
        
        # Prepare arguments for parallel processing
        args_list = [(nf, ib, path, casename, nstats, ni, nj, wgt) 
                     for nf in nfile]
        
        # Process files in parallel
        with Pool(processes=num_processes) as pool:
            results = pool.map(process_single_file, args_list)
        
        # Sum all results
        combined_stats = np.sum(results, axis=0)
        
        # Unpack combined statistics
        ro = combined_stats[0]
        ru = combined_stats[1]
        rv = combined_stats[2]
        rw = combined_stats[3]
        Et = combined_stats[4]
        rr = combined_stats[5]
        ruu = combined_stats[6]
        rvv = combined_stats[7]
        rww = combined_stats[8]
        ruv = combined_stats[9]
        ruw = combined_stats[10]
        rvw = combined_stats[11]
        pp = combined_stats[12]
        rus = combined_stats[13]
        rvs = combined_stats[14]
        rws = combined_stats[15]
        diss = combined_stats[16]
        dissT = combined_stats[17]
        qxT = combined_stats[18]
        qyT = combined_stats[19]
        qzT = combined_stats[20]
        qxT2 = combined_stats[21]
        qyT2 = combined_stats[22]
        qzT2 = combined_stats[23]
        
        del combined_stats, results
        gc.collect()

        # Get derived quantities (same as original)
        u = ru / ro
        v = rv / ro
        w = rw / ro
        p = (gam-1.0)*(Et - 0.5*(ruu + rvv + rww))
        T = p/(ro*rgas)
        mu = (mu_ref)*( ( mu_tref + mu_cref )/( T + mu_cref ) )*((T/mu_tref)**1.5)  
        alpha = np.arctan2(v,u)*180.0/np.pi
        s = cp*np.log(T/bcs['Toin']) - rgas*np.log(p/bcs['Poin'])
        vel = np.sqrt(u*u + v*v + w*w)
        mach = vel/np.sqrt(gam*rgas*T)
        mach_x = u/np.sqrt(gam*rgas*T)
        To = T*(1.0 + (gam-1)*0.5*mach*mach)
        po = p*((To/T)**(gam/(gam-1.0)))
        
        # Rey stresses
        ruu = ruu - ru*u
        rvv = rvv - rv*v
        rww = rww - rw*w
                        
        ruv = ruv - ru*v
        ruw = ruw - ru*w
        rvw = rvw - rv*w
        
        tke = 0.5*(ruu + rvv + rww)/ro
        tu = 100.0*np.sqrt((2.0/3.0)*tke)/(bcs['vin'])

        
        dudx,dudy = grad(u,x,y)
        dvdx,dvdy = grad(v,x,y)
        dwdx,dwdy = grad(w,x,y)
        dTdx,dTdy = grad(T,x,y)
        dsdx,dsdy = grad(s,x,y)
        #d2Tdx,_ = grad(dTdx,x,y)
        #_,d2Tdy = grad(dTdy,x,y)
      
        drus,_    = grad(rus,x,y)
        _,drvs    = grad(rvs,x,y)
        d2qx,_    = grad(qxT,x,y)
        _,d2qy    = grad(qyT,x,y)

        # cell area
        ar = np.zeros([ni,nj])
        a  = area(x,y)
       
        # propagate to points to determine resolution
        ar = np.zeros([ni,nj])
        ar[:-1,:-1] = a
        ar[-1,:] = ar[-2,:]
        ar[:,-1] = ar[:,-2]
        ar[-1,-1] = ar[-2,-2]

        # strain tensor (2D,w=0,d/dz=0)
        s11 = dudx
        s22 = dvdy                
        s12 = (dudy + dvdx)*0.5
        s13 = (0 + dwdx)*0.5 # dudz=0 in 2D
        s23 = (dwdy + 0)*0.5 # dvdz=0 in 2D


        # traceless strain
        s11_ = s11*(2.0/3.0) - s22*(1.0/3.0)# - s33*(1.0/3.0) (s33=0 in 2D)
        s22_ =-s11*(1.0/3.0) + s22*(2.0/3.0)# - s33*(1.0/3.0) 
        s33_ =-s11*(1.0/3.0) - s22*(1.0/3.0)# + s33*(2.0/3.0) 
        
        # traceless strain magnitude
        S_ = np.sqrt(s11_*s11_ + s22_*s22_ + s33_*s33_ + 2.0*s12*s12 )
        
        # Reynolds stress tensor
        t11 = ruu
        t22 = rvv
        t33 = rww
        t12 = ruv
        
        # traceless stress
        t11_ = t11*(2.0/3.0) - t22*(1.0/3.0) - t33*(1.0/3.0)
        t22_ =-t11*(1.0/3.0) + t22*(2.0/3.0) - t33*(1.0/3.0)
        t33_ =-t11*(1.0/3.0) - t22*(1.0/3.0) + t33*(2.0/3.0)

        # optimum eddy viscosity  
        mut_opt = 0.5*np.abs( (t11_*s11_ + t22_*s22_ + t33_*s33_ 
                              + 2.0*t12*s12 )/(S_*S_) )/mu
                  
                  
        # dissipation due to time mean strain
        diss_av =(mu*(2.0*(s11*s11 + s22*s22) + 4.0*s12*s12 )
                  - (2.0/3.0)*mu*(s11 + s22)*(s11 + s22)) 
        
        # turbulence production
        turb =  -( ruv*(dudy + dvdx) 
               + rvw*dwdy + ruw*dwdx + ruu*dudx + rvv*dvdy )
        

        # vorticity 
        vortz = dvdx - dudy
        vortx = dwdy - 0 #(dwdy - dvdz)
        vorty = 0 - dwdx #(dudz - dwdx)

        # dissipation coefficient
        #cd_local = -(ruu*dudx + rvv*dvdy + ruv*(dudy + dvdx) ) + mu*(s11*s11 + s22*s22 + 2*s12*s12)
        cd_local_1 = (ruu*dudx + rvv*dvdy + rvw*dwdy + ruw*dwdx + ruv*(dudy + dvdx) )
        cd_local_2 = mu*(s11*s11 + s22*s22 + 2*s12*s12 + 2*s13*s13 + 2*s23*s23)
        cd_local = cd_local_1 + cd_local_2
        
        # entropy generation terms
        Ds = (drus + drvs)      # LHS (flux derivative)
        Dsr = (d2qx + d2qy)     # rev. term
        Ds_phi = diss_av/T      # dissipation due to time mean strain
        Ds_eps = dissT - Ds_phi # turbulent dissipation
        Ds_rans = ru*dsdx + rv*dsdy      # LHS (flux derivative)
       
        # estimate Kolmogorov length-scale
        #eps = dissT*T
        eps = Ds_eps*T
        Lkol = (((mu/ro)**3.0)/np.abs(eps))**0.25
        res = np.sqrt(ar)/Lkol

        Lt_keps = (tke**1.5)/np.abs(eps)
    
        # Compute gradient of tke
        dkdx, dkdy = grad(tke, x, y)
        # w-specific dissipation rate
        w= eps/(0.09*tke)

        # Diffusivity coefficient from k-w model (approx): nu + nut*σ_k

        # optimal eddiy viscosity 
        nu_eff_opt = mu/ro +( mut_opt * mu/ro) * 1 
        # eddiy viscosity in regular kw model
        nu_eff_kw = mu/ro + (tke/w) * 1

        #eddiy viscosity in kw-SST model
        a1 = 0.31 # default for kw-SST model
        

        f21 = (2*np.sqrt(tke)/0.09*w*y)
        f22 = 500*(mu/ro)/w*y**2
        F2 = np.tanh((np.maximum(f21,f22))**2)

        mu_t = a1*tke/np.maximum(a1*w,S_*F2)

        nu_eff_SST = mu/ro + mu_t/ro * 1


        # Compute components of diffusive flux
        Jx_sst = -nu_eff_SST * dkdx
        Jy_sst = -nu_eff_SST * dkdy

        # Divergence of SST diffusion flux
        dJx_sst_dx, _ = grad(Jx_sst, x, y)
        _, dJy_sst_dy = grad(Jy_sst, x, y)

        diff_sst = -(dJx_sst_dx + dJy_sst_dy)

        # streamwise vorticity production

        vortx_prod = vortx*s11 + vorty*s12 + vortz*s13 #s13=0 in 2D

        # Laplacian of vortx -> use two applications of your grad routine:
        d_vortxdx, d_vortxdy = grad(vortx, x, y)      # first derivatives
        d2_vortxdx2, _        = grad(d_vortxdx, x, y) # second derivatives in x
        _, d2_vortxdy2        = grad(d_vortxdy, x, y) # second derivatives in y

        vortx_diss = (d2_vortxdx2 + d2_vortxdy2)*mu/ro

        
        flo[ib]['ro'] = ro
        flo[ib]['ru'] = ru
        flo[ib]['rv'] = rv
        flo[ib]['rw'] = rw
        flo[ib]['Et'] = Et
        
        flo[ib]['p'] = p
        flo[ib]['u'] = u
        flo[ib]['v'] = v
        flo[ib]['w'] = w
        flo[ib]['T'] = T
        flo[ib]['s'] = s
        flo[ib]['vortz'] = vortz
        
        flo[ib]['po'] = po
        flo[ib]['To'] = To
        flo[ib]['mach'] = mach
        flo[ib]['mach_x'] = mach_x
        
        flo[ib]['Ds'] = Ds
        flo[ib]['Dsi'] = Ds + Dsr  
        flo[ib]['Dsr'] = Dsr
        flo[ib]['Ds_phi'] = Ds_phi
        flo[ib]['Ds_eps'] = Ds_eps
        flo[ib]['Ds_rans'] = Ds_rans
        flo[ib]['eps'] = eps
        flo[ib]['Ds_thermal'] = qxT2 + qyT2 + qzT2   # κ|∇T|²/T²

        flo[ib]['rus'] = rus
        flo[ib]['rvs'] = rvs
        
        flo[ib]['dissT'] = dissT
       
        flo[ib]['mu'] = mu
        
        flo[ib]['tke'] = tke
        flo[ib]['tu'] = tu
        flo[ib]['turb_production'] = turb
        flo[ib]['ruv(dudy+dvdx)'] = -ruv*(dudy + dvdx)
        flo[ib]['rvw*dwdy'] = -rvw*dwdy
        flo[ib]['ruw*dwdx'] = -ruw*dwdx
        flo[ib]['ruu*dudx'] = -ruu*dudx
        flo[ib]['rvv*dvdy'] = -rvv*dvdy
        flo[ib]['mut_opt'] = mut_opt
        flo[ib]['S_'] = S_
        
        flo[ib]['area'] = a
        flo[ib]['res'] = res
        flo[ib]['Lkol'] = Lkol

        flo[ib]['s11'] = s11
        flo[ib]['s12'] = s12


        ## added
        flo[ib]['drus'] = drus
        flo[ib]['drvs'] = drvs
        flo[ib]['rus'] = rus
        flo[ib]['rvs'] = rvs
        flo[ib]['nu_eff_opt'] = nu_eff_opt
        flo[ib]['nu_eff_kw'] = nu_eff_kw
        flo[ib]['nu_eff_SST'] = nu_eff_SST
        flo[ib]['Jx_sst'] = Jx_sst
        flo[ib]['Jy_sst'] = Jy_sst

        flo[ib]['cd_local'] = cd_local
        flo[ib]['cd_local_1'] = cd_local_1
        flo[ib]['cd_local_2'] = cd_local_2
        flo[ib]['total_time'] = total_time

        flo[ib]['vortx'] = vortx
        flo[ib]['vortx_prod'] = vortx_prod
        flo[ib]['vortx_diss'] = vortx_diss

        flo[ib]['uu'] = ruu/ro
        flo[ib]['vv'] = rvv/ro
        flo[ib]['ww'] = rww/ro

        flo[ib]['Lt_keps'] = Lt_keps
        

    return flo,blk,total_time

@njit(parallel=True)
def fill_arrays_numba_3d(q, ind, ro, ru, rv, rw, Et, ni, nj, nk, M):
    for n in prange(M):  # prange = parallel range
        i = ind[0, n] - 1
        j = ind[1, n] - 1
        k = ind[2, n] - 1
        if i < ni and j < nj and k < nk:
            ro[i, j, k] = q[0, n]
            ru[i, j, k] = q[1, n]
            rv[i, j, k] = q[2, n]
            rw[i, j, k] = q[3, n]
            Et[i, j, k] = q[4, n]

@njit(parallel=True)
def fill_arrays_numba_2d(q, ind, ro, ru, rv, rw, Et, ni, nj, M):
    for n in prange(M):
        i = ind[0, n] - 1
        j = ind[1, n] - 1
        if i < ni and j < nj:
            ro[i, j] = q[0, n]
            ru[i, j] = q[1, n]
            rv[i, j] = q[2, n]
            rw[i, j] = q[3, n]
            Et[i, j] = q[4, n]

@njit(parallel=True)
def fill_arrays_numba_3d_lr(q, ind, ro, ru, rv, rw, Et, ni, nj, nk, M):
    for n in prange(M):
        i = (ind[0, n] - 1) // 2
        j = (ind[1, n] - 1) // 2
        k = (ind[2, n] - 1) // 2
        if i < ni and j < nj and k < nk:
            ro[i, j, k] = q[0, n]
            ru[i, j, k] = q[1, n]
            rv[i, j, k] = q[2, n]
            rw[i, j, k] = q[3, n]
            Et[i, j, k] = q[4, n]

@njit(parallel=True)
def fill_arrays_numba_2d_lr(q, ind, ro, ru, rv, rw, Et, ni, nj, M):
    for n in prange(M):
        i = (ind[0, n] - 1) // 2
        j = (ind[1, n] - 1) // 2
        if i < ni and j < nj:
            ro[i, j] = q[0, n]
            ru[i, j] = q[1, n]
            rv[i, j] = q[2, n]
            rw[i, j] = q[3, n]
            Et[i, j] = q[4, n]

def read_binary_mmap(filepath, dtype):
    """Read binary file using memory mapping"""
    with open(filepath, 'rb') as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mmapped:
            return np.frombuffer(mmapped, dtype=dtype).copy()

def read_flo_parallel(casename, num_processes=10):
    
    flo = {}
    path = os.getcwd()
    
    # get case details  
    case = read_case(casename)
    
    # unpack case
    blk = case['blk']
      
    # get solver version
    version = case['solver']['version']    

    # get gas props
    gam = case['gas']['gamma']
    cp = case['gas']['cp']
    mu_ref = case['gas']['mu_ref']
    mu_tref = case['gas']['mu_tref']
    mu_cref = case['gas']['mu_cref']
    pr = case['gas']['pr']
    cv = cp / gam
    rgas = cp - cv

    for ib in range(len(blk)):
        
        x = blk[ib]['x']
        y = blk[ib]['y']
        flo[ib] = {}
          
        ni, nj = np.shape(blk[ib]['x'])
        nk = case['solver']['nk']

        if version == 'cpu':
            flow_name = 'flo2_' + str(ib+1)
            ind_name = 'nod2_' + str(ib+1)
            
            flow_file = os.path.join(path, casename, flow_name)
            ind_file = os.path.join(path, casename, ind_name)
            
            #old reading method works tho
            if 1 == 0:
                # Read both files in parallel with mmap
                with ThreadPoolExecutor(max_workers=2) as executor:
                    future_q = executor.submit(read_binary_mmap, flow_file, 'float64')
                    future_ind = executor.submit(read_binary_mmap, ind_file, 'uint32')
                    
                    q = future_q.result()
                    ind = future_ind.result()
                
                N = int(len(q) / 5)
                M = int(len(ind) / 3)
                print(N, M)
                
                q = np.reshape(q, [5, N], order='F')
                ind = np.reshape(ind, [3, M], order='F')
            
            if 1 == 1:
            # ---- determine sizes from file size ----
                flow_bytes = os.path.getsize(flow_file)
                ind_bytes  = os.path.getsize(ind_file)

                N = flow_bytes // (8 * 5)   # float64 = 8 bytes
                M = ind_bytes  // (4 * 3)         # uint32 = 4 bytes
                print(N, M)

                # ---- memory-map files (lazy, zero-copy) ----
                q = np.memmap(flow_file, dtype=np.float64, mode='r', shape=(5, N), order='F')
                ind = np.memmap(ind_file, dtype=np.uint32, mode='r', shape=(3, M), order='F')

            print('Done Reading In Binary Files...')
            print(np.max(ind[0]), np.max(ind[1]), np.max(ind[2]))

            # Determine array shapes
            q_shape = q.shape
            ind_shape = ind.shape
            
            # Determine array shape
            if nk > 1:
                out_shape = (ni, nj, nk)
            else:
                out_shape = (ni, nj)
            
            if nk > 1:
                ro = np.zeros([ni, nj, nk])
                ru = np.zeros([ni, nj, nk])
                rv = np.zeros([ni, nj, nk])
                rw = np.zeros([ni, nj, nk])
                Et = np.zeros([ni, nj, nk])
                
                fill_arrays_numba_3d(q, ind, ro, ru, rv, rw, Et, ni, nj, nk, M)
            else:
                ro = np.zeros([ni, nj])
                ru = np.zeros([ni, nj])
                rv = np.zeros([ni, nj])
                rw = np.zeros([ni, nj])
                Et = np.zeros([ni, nj])
                
                fill_arrays_numba_2d(q, ind, ro, ru, rv, rw, Et, ni, nj, M)
            
            del q, ind
            gc.collect()
                    
        
        # get derived quantities
        print('Calculating Derived Quantities...')
        u = ru / ro
        v = rv / ro
        w = rw / ro

        del ru, rv, rw
        gc.collect()

        p = (gam - 1.0) * (Et - 0.5 * (u*u + v*v + w*w) * ro)
        T = p / (ro * rgas)

        del Et
        gc.collect()

        print('Packaging Output...')

        """
        mu = (mu_ref) * ((mu_tref + mu_cref) / (T + mu_cref)) * ((T / mu_tref)**1.5)
        alpha = np.arctan2(v, u) * 180.0 / np.pi
        s = cp * np.log(T / 300) - rgas * np.log(p / 1e5)
        vel = np.sqrt(u*u + v*v + w*w)
        mach = vel / np.sqrt(gam * rgas * T)
        To = T * (1.0 + (gam - 1) * 0.5 * mach * mach)
        po = p * ((To / T)**(gam / (gam - 1.0)))
        
        if nk > 1:
            dudx = np.zeros([ni, nj, nk])
            dudy = np.zeros([ni, nj, nk])
            dvdx = np.zeros([ni, nj, nk])
            dvdy = np.zeros([ni, nj, nk])
            dwdx = np.zeros([ni, nj, nk])
            dwdy = np.zeros([ni, nj, nk])
            
            for k in range(nk):
                dudx[:, :, k], dudy[:, :, k] = grad(u[:, :, k], x, y)
                dvdx[:, :, k], dvdy[:, :, k] = grad(v[:, :, k], x, y)
                dwdx[:, :, k], dwdy[:, :, k] = grad(w[:, :, k], x, y)
        else:
            dudx = np.zeros([ni, nj])
            dudy = np.zeros([ni, nj])
            dvdx = np.zeros([ni, nj])
            dvdy = np.zeros([ni, nj])
            dwdx = np.zeros([ni, nj])
            dwdy = np.zeros([ni, nj])
            
            dudx[:, :], dudy[:, :] = grad(u[:, :], x, y)
            dvdx[:, :], dvdy[:, :] = grad(v[:, :], x, y)
            dwdx[:, :], dwdy[:, :] = grad(w[:, :], x, y)
        
        vortz = dvdx - dudy
        vortx = dwdy
        vorty = -dwdx
        vort_stretch = vortx * dudx

        a = area(x, y)
        """

        flo[ib]['ro'] = ro
        #flo[ib]['ru'] = ru
        #flo[ib]['rv'] = rv
        #flo[ib]['rw'] = rw
        #flo[ib]['Et'] = Et
        flo[ib]['p'] = p
        flo[ib]['u'] = u
        flo[ib]['v'] = v
        flo[ib]['w'] = w
        flo[ib]['T'] = T
        """
        flo[ib]['s'] = s
        flo[ib]['vortx'] = vortx
        flo[ib]['vorty'] = vorty
        flo[ib]['vortz'] = vortz
        flo[ib]['vort_stretch'] = vort_stretch
        flo[ib]['po'] = po
        flo[ib]['To'] = To
        flo[ib]['mach'] = mach
        flo[ib]['mu'] = mu
        flo[ib]['area'] = a
        """
    return flo, blk

def read_flo_subvolume(casename, i_range, j_range, k_range):
    """
    Read a contiguous subvolume of flow data.
    
    Parameters
    ----------
    casename : str
    i_range  : (i_min, i_max)  0-based Python indices, inclusive
    j_range  : (j_min, j_max)  0-based Python indices, inclusive
    k_range  : (k_min, k_max)  0-based Python indices, inclusive
    """
    path = os.getcwd()
    case = read_case(casename)
    blk  = case['blk']

    version = case['solver']['version']
    gam     = case['gas']['gamma']
    cp      = case['gas']['cp']
    cv      = cp / gam
    rgas    = cp - cv

    flo     = {}
    blk_sub = {}

    i_min, i_max = i_range
    j_min, j_max = j_range
    k_min, k_max = k_range

    for ib in range(len(blk)):

        flo[ib]     = {}
        blk_sub[ib] = {}

        # Slice the grid coordinates to the subvolume
        blk_sub[ib]['x'] = blk[ib]['x'][i_min:i_max+1, j_min:j_max+1]
        blk_sub[ib]['y'] = blk[ib]['y'][i_min:i_max+1, j_min:j_max+1]

        if version == 'cpu':
            flow_name = 'flo2_' + str(ib + 1) +'_'
            ind_name  = 'nod2_' + str(ib + 1) +'_'

            flow_file = os.path.join(path, casename, flow_name)
            ind_file  = os.path.join(path, casename, ind_name)

            N = os.path.getsize(flow_file) // (8 * 5)
            M = os.path.getsize(ind_file)  // (4 * 3)

            q   = np.memmap(flow_file, dtype=np.float64, mode='r', shape=(5, N), order='F')
            ind = np.memmap(ind_file,  dtype=np.uint32,  mode='r', shape=(3, M), order='F')

            mask = (
                (ind[0] >= i_min + 1) & (ind[0] <= i_max + 1) &
                (ind[1] >= j_min + 1) & (ind[1] <= j_max + 1) &
                (ind[2] >= k_min + 1) & (ind[2] <= k_max + 1)
            )

            sub_ind = ind[:, mask].copy()
            sub_q   = q[:, mask].copy()

            del q, ind
            gc.collect()

            M_sub  = sub_ind.shape[1]
            ni_sub = i_max - i_min + 1
            nj_sub = j_max - j_min + 1
            nk_sub = k_max - k_min + 1

            print(f'Block {ib}: {M_sub} nodes in subvolume ({ni_sub}x{nj_sub}x{nk_sub})')

            ro = np.zeros([ni_sub, nj_sub, nk_sub])
            ru = np.zeros([ni_sub, nj_sub, nk_sub])
            rv = np.zeros([ni_sub, nj_sub, nk_sub])
            rw = np.zeros([ni_sub, nj_sub, nk_sub])
            Et = np.zeros([ni_sub, nj_sub, nk_sub])

            sub_ind_local = sub_ind.copy().astype(np.uint32)
            sub_ind_local[0] -= i_min
            sub_ind_local[1] -= j_min
            sub_ind_local[2] -= k_min

            fill_arrays_numba_3d(
                sub_q, sub_ind_local,
                ro, ru, rv, rw, Et,
                ni_sub, nj_sub, nk_sub, M_sub
            )

            del sub_q, sub_ind, sub_ind_local
            gc.collect()

        u = ru / ro
        v = rv / ro
        w = rw / ro
        del ru, rv, rw
        gc.collect()

        p = (gam - 1.0) * (Et - 0.5 * (u*u + v*v + w*w) * ro)
        T = p / (ro * rgas)
        del Et
        gc.collect()

        flo[ib]['ro'] = ro
        flo[ib]['p']  = p
        flo[ib]['u']  = u
        flo[ib]['v']  = v
        flo[ib]['w']  = w
        flo[ib]['T']  = T

    return flo, blk_sub

def read_flo_parallel_lr(casename, num_processes=10):

    flo = {}
    path = os.getcwd()

    case = read_case_lr(casename)

    blk = case['blk']

    version = case['solver']['version']

    gam = case['gas']['gamma']
    cp = case['gas']['cp']
    mu_ref = case['gas']['mu_ref']
    mu_tref = case['gas']['mu_tref']
    mu_cref = case['gas']['mu_cref']
    pr = case['gas']['pr']
    cv = cp / gam
    rgas = cp - cv

    for ib in range(len(blk)):

        x = blk[ib]['x']
        y = blk[ib]['y']
        flo[ib] = {}

        ni, nj = np.shape(blk[ib]['x'])
        nk = case['solver']['nk']
        nk = int(np.ceil(nk / 2))

        if version == 'cpu':
            flow_name = 'lro2_' + str(ib + 1)
            ind_name  = 'lrd2_' + str(ib + 1)

            flow_file = os.path.join(path, casename, flow_name)
            ind_file  = os.path.join(path, casename, ind_name)

            flow_bytes = os.path.getsize(flow_file)
            ind_bytes  = os.path.getsize(ind_file)

            N = flow_bytes // (8 * 5)
            M = ind_bytes  // (4 * 3)
            print(N, M)

            q   = np.memmap(flow_file, dtype=np.float64, mode='r', shape=(5, N), order='F')
            ind = np.memmap(ind_file,  dtype=np.uint32,  mode='r', shape=(3, M), order='F')

            print('Done Reading In Binary Files...')
            print(np.max(ind[0]), np.max(ind[1]), np.max(ind[2]))

            if nk > 1:
                ro = np.zeros([ni, nj, nk])
                ru = np.zeros([ni, nj, nk])
                rv = np.zeros([ni, nj, nk])
                rw = np.zeros([ni, nj, nk])
                Et = np.zeros([ni, nj, nk])

                fill_arrays_numba_3d_lr(q, ind, ro, ru, rv, rw, Et, ni, nj, nk, M)
            else:
                ro = np.zeros([ni, nj])
                ru = np.zeros([ni, nj])
                rv = np.zeros([ni, nj])
                rw = np.zeros([ni, nj])
                Et = np.zeros([ni, nj])

                fill_arrays_numba_2d_lr(q, ind, ro, ru, rv, rw, Et, ni, nj, M)

            del q, ind
            gc.collect()

        print('Calculating Derived Quantities...')
        u = ru / ro
        v = rv / ro
        w = rw / ro

        del ru, rv, rw
        gc.collect()

        p = (gam - 1.0) * (Et - 0.5 * (u*u + v*v + w*w) * ro)
        T = p / (ro * rgas)

        del Et
        gc.collect()

        print('Packaging Output...')

        flo[ib]['ro'] = ro
        flo[ib]['p'] = p
        flo[ib]['u'] = u
        flo[ib]['v'] = v
        flo[ib]['w'] = w
        flo[ib]['T'] = T

    return flo, blk

def read_flo_subvolume_lr(casename, i_range, j_range, k_range):
    """
    Read a contiguous subvolume of the low-resolution flow data.

    Indices are interpreted in LR (half-resolution) space, matching the
    dimensions of blk[ib]['x'] returned by read_case_lr.

    Parameters
    ----------
    casename : str
    i_range  : (i_min, i_max)  0-based LR Python indices, inclusive
    j_range  : (j_min, j_max)  0-based LR Python indices, inclusive
    k_range  : (k_min, k_max)  0-based LR Python indices, inclusive
    """
    path = os.getcwd()
    case = read_case_lr(casename)
    blk  = case['blk']

    version = case['solver']['version']

    gam     = case['gas']['gamma']
    cp      = case['gas']['cp']
    cv      = cp / gam
    rgas    = cp - cv

    flo     = {}
    blk_sub = {}

    i_min, i_max = i_range
    j_min, j_max = j_range
    k_min, k_max = k_range

    for ib in range(len(blk)):

        flo[ib]     = {}
        blk_sub[ib] = {}

        blk_sub[ib]['x'] = blk[ib]['x'][i_min:i_max+1, j_min:j_max+1]
        blk_sub[ib]['y'] = blk[ib]['y'][i_min:i_max+1, j_min:j_max+1]

        if version == 'cpu':
            flow_name = 'lro2_' + str(ib + 1) 
            ind_name  = 'lrd2_' + str(ib + 1) 

            flow_file = os.path.join(path, casename, flow_name)
            ind_file  = os.path.join(path, casename, ind_name)

            N = os.path.getsize(flow_file) // (8 * 5)
            M = os.path.getsize(ind_file)  // (4 * 3)

            q   = np.memmap(flow_file, dtype=np.float64, mode='r', shape=(5, N), order='F')
            ind = np.memmap(ind_file,  dtype=np.uint32,  mode='r', shape=(3, M), order='F')

            i_lr = (ind[0].astype(np.int64) - 1) // 2
            j_lr = (ind[1].astype(np.int64) - 1) // 2
            k_lr = (ind[2].astype(np.int64) - 1) // 2

            mask = (
                (i_lr >= i_min) & (i_lr <= i_max) &
                (j_lr >= j_min) & (j_lr <= j_max) &
                (k_lr >= k_min) & (k_lr <= k_max)
            )

            sub_ind = ind[:, mask].copy()
            sub_q   = q[:, mask].copy()

            del q, ind, i_lr, j_lr, k_lr
            gc.collect()

            M_sub  = sub_ind.shape[1]
            ni_sub = i_max - i_min + 1
            nj_sub = j_max - j_min + 1
            nk_sub = k_max - k_min + 1

            print(f'Block {ib}: {M_sub} LR nodes in subvolume ({ni_sub}x{nj_sub}x{nk_sub})')

            ro = np.zeros([ni_sub, nj_sub, nk_sub])
            ru = np.zeros([ni_sub, nj_sub, nk_sub])
            rv = np.zeros([ni_sub, nj_sub, nk_sub])
            rw = np.zeros([ni_sub, nj_sub, nk_sub])
            Et = np.zeros([ni_sub, nj_sub, nk_sub])

            sub_ind_local = np.empty_like(sub_ind, dtype=np.uint32)
            sub_ind_local[0] = ((sub_ind[0].astype(np.int64) - 1) // 2 - i_min) + 1
            sub_ind_local[1] = ((sub_ind[1].astype(np.int64) - 1) // 2 - j_min) + 1
            sub_ind_local[2] = ((sub_ind[2].astype(np.int64) - 1) // 2 - k_min) + 1

            fill_arrays_numba_3d(
                sub_q, sub_ind_local,
                ro, ru, rv, rw, Et,
                ni_sub, nj_sub, nk_sub, M_sub
            )

            del sub_q, sub_ind, sub_ind_local
            gc.collect()

        u = ru / ro
        v = rv / ro
        w = rw / ro
        del ru, rv, rw
        gc.collect()

        p = (gam - 1.0) * (Et - 0.5 * (u*u + v*v + w*w) * ro)
        T = p / (ro * rgas)
        del Et
        gc.collect()

        flo[ib]['ro'] = ro
        flo[ib]['p']  = p
        flo[ib]['u']  = u
        flo[ib]['v']  = v
        flo[ib]['w']  = w
        flo[ib]['T']  = T

    return flo, blk_sub

def to_roman(n):
    vals = [(1000,'M'),(900,'CM'),(500,'D'),(400,'CD'),(100,'C'),(90,'XC'),
            (50,'L'),(40,'XL'),(10,'X'),(9,'IX'),(5,'V'),(4,'IV'),(1,'I')]
    result = ''
    for val, numeral in vals:
        while n >= val:
            result += numeral
            n -= val
    return result

def write_slurm_script(name, nodes, tasks, filename):
    template_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "slurm_templates", "isambard_template.txt")
    with open(template_path, "r") as f:
        script_content = f.read().format(name=name, nodes=nodes, tasks=tasks)

    with open(filename, "w") as file:
        file.write(script_content)

    print(f"SLURM script written to {filename}")

def write_slurm_script_archer(name, nodes, tasks, filename):
    template_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "slurm_templates", "archer_template.txt")
    with open(template_path, "r") as f:
        script_content = f.read().format(name=name, nodes=nodes, tasks=tasks)

    with open(filename, "w") as file:
        file.write(script_content)

    print(f"SLURM script written to {filename}")
    
if __name__=='__main__':
    casename = '/mnt/Tank/blade_test_param_study/blade_extend_trial'  # Change this to your case name

    prop, geom, ni, nj, nk = read_flo_planei(casename, 100, '_comb')

    print(prop[0]['ru'])


    #import span properties
    span = pd.read_csv('{}/span_1.txt'.format(casename), header=None, delim_whitespace=True)
    span = np.array(span.iloc[:,0])

    nk = len(span)

    #make 3d geometry
    geom3d = {0: {'x': np.repeat(geom[0]['x'][:, :, np.newaxis], nk, axis=2),
                    'y': np.repeat(geom[0]['y'][:, :, np.newaxis], nk, axis=2),
                    'z': np.tile(span[np.newaxis, np.newaxis, :], (ni, nj, 1))}}
    
    mesh = plt.pcolormesh(geom3d[0]['z'][0,:,:], geom3d[0]['y'][0,:,:], prop[0]['ru'], cmap='inferno')
    #mesh = plt.pcolormesh(geom3d[0]['x'][:,:,0], geom3d[0]['y'][:,:,0], prop[0]['ru'], cmap='inferno')
    #mesh.set_clim(vmin=0, vmax=0.6)
        
    plt.show()