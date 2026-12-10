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
import time
from multiprocessing import Pool
import functools

#supress all warnings
import warnings
import pickle
warnings.filterwarnings("ignore")

cm = set_mpl_params(0.5)

# Transparent → Green
cmap_wgr = LinearSegmentedColormap.from_list(
    'transparent_to_green',
    [(0, (0, 0, 0, 0)), (1, (0, 1, 0, 1))]  # RGBA: (R, G, B, Alpha)
)

triptype_list = ['halftrip', 'thirdtrip', 'tentrips', 'quattrip']
triptype_list = ['tentrips']#, 'quattrip']

for trip_inx, triptype in enumerate(triptype_list):



    #triptype = 'quattrip'  # halftrip, thirdtype, tentrips, quattrip

    casese = ['blade_test_param_study/blade_xtripnone_Mpeak05_xpeak06_ReL278_Mte040']
    #casese = [f'blade_test_param_study/type2_sweep/blade_xtrip02_Mpeak05_xpeak06_ReL278_Mte040_{triptype}', f'blade_test_param_study/type2_sweep/blade_xtrip03_Mpeak05_xpeak06_ReL278_Mte040_{triptype}', f'blade_test_param_study/type2_sweep/blade_xtrip045_Mpeak05_xpeak06_ReL278_Mte040_{triptype}']



    for case_idx, case in enumerate(casese):
        t0 = time.perf_counter()

        casename = f'/mnt/Tank/{case}'
        name = case.rsplit('/', 1)[-1]

        mean2_list = []
        for filename in os.listdir(casename):
            if fnmatch.fnmatch(filename, 'mean2_1_*'):
                file_path = os.path.join(casename, filename)
                file_creation_time = os.path.getctime(file_path)
                # Check if the file was created before February 1, 2026
                if file_creation_time < time.mktime(time.strptime('2026-02-01', '%Y-%m-%d')):
                    try:
                        mean2_list.append(int(filename[8:]))
                    except ValueError:
                        pass

        nmean = np.array(sorted(mean2_list))
        #print(nmean)
        # import trip properties
        trip_file = f'{casename}/trip.txt'
        with open(trip_file, 'r') as file:
            trip = []
            for line in file:
                trip.append([float(value) for value in line.split()])


        prop, geom, total_time = read_2d_mean_parallel(casename, [nmean[-8], nmean[-1]], num_processes=8)

        #print(prop[0].keys())

        #boundary conditions
        bcs = find_bconds(prop, geom)
        nu_inlet = bcs['nu_inlet']
        mu_inlet = bcs['mu_inlet']
        ro_inlet = bcs['ro_inlet']






        #save data to pickle
        # Define the output file path
        output_file = f"{casename}/{name}_case_mean_data.pkl"

        case_mean_data = {'prop': prop, 'geom': geom, 'bcs': bcs, 'trip': trip, 'total_time': total_time}

        # Save the data to a pickle file
        with open(output_file, 'wb') as pickle_file:
            pickle.dump(case_mean_data, pickle_file)

        t1 = time.perf_counter()
        print(f'Case: {name}')
        print(f'Processing Time: {t1 - t0:.2f} s')
        print(f"Data saved to {output_file}")
        print('---')

        del prop, geom, bcs, trip, total_time, case_mean_data
        gc.collect()




