import numpy as np
from functions import *
import matplotlib.pyplot as plt
import os
import fnmatch
from scipy.interpolate import interp1d
from matplotlib.ticker import ScalarFormatter
from multiprocessing import Pool
import multiprocessing as mp
from tqdm import tqdm  # Import tqdm for progress bar
import gc  # Import garbage collector to free memory
import sys
from scipy.sparse import csr_matrix
import sparse
from sparse import COO
from matplotlib.colors import LinearSegmentedColormap

# White → Green
cmap_wgr = LinearSegmentedColormap.from_list(
    'white_to_green',
    ['#ffffff', '#00ff00']
)

#supress all warnings
import warnings
import json
warnings.filterwarnings("ignore")

cm = set_mpl_params(0.5, grid_on=False)

triptype_list = ['quattrip', 'tentrips', 'thirdtrip', 'halftrip']
trip_size_list = [0.25, 0.29, 0.33, 0.5]
#triptype_list = ['halftrip']

for trip_inx, triptype in enumerate(triptype_list):



    #triptype = 'quattrip'  # halftrip, thirdtype, tentrips, quattrip

    casese = ['blade_test_param_study/blade_xtripnone_Mpeak05_xpeak06_ReL278_Mte040', f'blade_test_param_study/type2_sweep/blade_xtrip02_Mpeak05_xpeak06_ReL278_Mte040_{triptype}', f'blade_test_param_study/type2_sweep/blade_xtrip03_Mpeak05_xpeak06_ReL278_Mte040_{triptype}', f'blade_test_param_study/type2_sweep/blade_xtrip045_Mpeak05_xpeak06_ReL278_Mte040_{triptype}']
    #casese = [f'blade_test_param_study/type2_sweep/blade_xtrip02_Mpeak05_xpeak06_ReL278_Mte040_{triptype}']#, f'blade_test_param_study/type2_sweep/blade_xtrip03_Mpeak05_xpeak06_ReL278_Mte040_{triptype}', f'blade_test_param_study/type2_sweep/blade_xtrip045_Mpeak05_xpeak06_ReL278_Mte040_{triptype}']
    colors = {'blade_test_param_study/blade_xtripnone_Mpeak05_xpeak06_ReL278_Mte040':'k', f'blade_test_param_study/type2_sweep/blade_xtrip02_Mpeak05_xpeak06_ReL278_Mte040_{triptype}':'blue', f'blade_test_param_study/type2_sweep/blade_xtrip03_Mpeak05_xpeak06_ReL278_Mte040_{triptype}':'red', f'blade_test_param_study/type2_sweep/blade_xtrip045_Mpeak05_xpeak06_ReL278_Mte040_{triptype}':'green'}
    linestyles = {'blade_test_param_study/blade_xtripnone_Mpeak05_xpeak06_ReL278_Mte040':'-', f'blade_test_param_study/type2_sweep/blade_xtrip02_Mpeak05_xpeak06_ReL278_Mte040_{triptype}':'-', f'blade_test_param_study/type2_sweep/blade_xtrip03_Mpeak05_xpeak06_ReL278_Mte040_{triptype}':'-', f'blade_test_param_study/type2_sweep/blade_xtrip045_Mpeak05_xpeak06_ReL278_Mte040_{triptype}':'-'}

    #casese = [f'../blade_test_param_study/type2_sweep/blade_xtrip03_Mpeak05_xpeak06_ReL278_Mte040_{triptype}']
    #casese = ['../blade_test_param_study/blade_xtripnone_Mpeak05_xpeak06_ReL278_Mte040']

    if 'fig' not in locals():

        fig, axs = plt.subplots(1,4,figsize=(18*cm, 6*cm), sharex=True, sharey=True, squeeze=False)  # Set figure size

    for case_idx, case in enumerate(casese):
        casename = f'/mnt/Tank/{case}'
        color = colors[case]
        linestyle = linestyles[case]
        trip_size_d99 = trip_size_list[trip_inx]

        # Define the input file path
        input_file = f"/mnt/Tank/blade_test_param_study/bub_loca/{case.split('/')[-1]}_bub_data.json"

        # Check if the file exists
        if os.path.exists(input_file):
            # Load the data from the JSON file
            with open(input_file, 'r') as json_file:
                bub_data = json.load(json_file)

            # Extract xpos and bub_span_avg
            xpos = np.array(bub_data["xpos"])
            bub_span_avg = np.array(bub_data["bub_span_avg"])

            if case.split('_')[-1] == 'halftrip':
                bub_span_avg = (bub_span_avg - 0.5)*2

            # Plot the data
            axs[0,trip_inx].plot(xpos, bub_span_avg, label=case, color=color, linestyle=linestyle)
            axs[0,trip_inx].set_xlabel('$\\hat{x}$')
            axs[0,trip_inx].set_title('$r_{trip}/ \\delta_{99,in} = $' + f"{trip_size_d99}")

        else:
            print(f"File {input_file} does not exist. Skipping this case.")

            axs[0,trip_inx].plot(xpos, bub_span_avg, label=case, color=color, linestyle=linestyle)

        
    
        
axs[0,0].set_ylabel('$\\gamma_{bubble}$')
axs[0,0].set_ylim(0, 1.0)
axs[0,0].set_xlim(0.6, 1)

#tighten layout
fig.tight_layout()
fig.savefig(f'figures/bub_intermittancy.svg', format='svg')

plt.show()