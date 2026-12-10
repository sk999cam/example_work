import numpy as np
import os
#supress all warnings
import warnings
warnings.filterwarnings("ignore")

case_dir = '/mnt/Tank/blade_test_param_study/type2_sweep/blade_xtrip02_Mpeak05_xpeak06_ReL278_Mte040_tentrips'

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

            #print(ind[0:10])
            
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
                    

        flo[ib]['ro'] = ro
        flo[ib]['ru'] = ru
        flo[ib]['rv'] = rv
        flo[ib]['rw'] = rw
        flo[ib]['Et'] = Et

    return flo,blk

def extend_k_direction(casename):

    ib = 0

    nk_new = 288 * 2
    
    #update span.txt with new span
    # --- read span.txt ---
    data = np.loadtxt(f"{casename}/span_{ib+1}.txt")

    z  = data[:,0]
    dz = data[:,1]

    # original length
    L = z[-1]

    # --- construct doubled domain ---
    # second half = original z + L
    z2 = z + L + z[1]  # avoid duplicating first point
    dz2 = dz.copy()

    # concatenate
    z_new  = np.concatenate([z,  z2])
    dz_new = np.concatenate([dz, dz2])

    # stack columns
    out = np.column_stack([z_new, dz_new])

    # --- write updated file ---
    np.savetxt(f"{casename}/span_{ib+1}_comb.txt", out, fmt="%.16e")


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
    with open(f"{casename}/input_cpu_comb.txt", "w") as f:
        f.writelines(lines)

    print(f"Extended domain written to: {casename}")


#prop, geom = read_flo(case_dir)
extend_k_direction(case_dir)