import numpy as np
from functions import *
import matplotlib.pyplot as plt
import os
import fnmatch
from multiprocessing import Pool
from tqdm import tqdm  # Import tqdm for progress bar
import sys
import sparse

set_mpl_params(1)

casename = '/mnt/Tank/blade_test_param_study/type2_sweep/blade_xtrip03_Mpeak05_xpeak06_ReL278_Mte040_thirdtrip'  # Change this to your case name

plt.rcParams["figure.figsize"] = (25, 25)

istart = 0

mean2_list = []
for filename in os.listdir(casename):
    if fnmatch.fnmatch(filename, 'mean2_1_*'):
        try:
            mean2_list.append(int(filename[8:]))
        except ValueError:
            pass


nmean = np.array(sorted(mean2_list))  # Ensure sorted as NumPy array

#nmean = nmean[-20:]


inlet = {'blocks': [1], 'x': 0.05}  # Avoid buffer regions near inlet BC
exit = {'blocks': [1], 'x': 0.95}   # Avoid buffer regions near exit BC

loss = np.zeros([len(nmean), 1])
integration_time = np.zeros([len(nmean), 1])

loss_inst = np.zeros([len(nmean), 1])

def process_file(i):
    if i < istart:
        return None
    try:
        # Suppress error messages temporarily
        with open(os.devnull, 'w') as fnull:
            sys.stderr = fnull
            prop, geom, time = read_2d_mean(casename, [nmean[istart], nmean[i]])
            perf = yp(prop, geom, inlet, exit)
            loss_value = perf['yp']
            integration_time_value = time

            prop, geom, time = read_2d_mean(casename, [nmean[i],nmean[i]])
            perf = yp(prop, geom, inlet, exit)
            loss_inst_value = perf['yp']
    finally:
        sys.stderr = sys.__stderr__  # Restore stderr

    return i, loss_value, integration_time_value, loss_inst_value

# Using Pool for parallel processing
with Pool(processes=20) as pool:
    results = list(tqdm(pool.imap(process_file, range(len(nmean))), total=len(nmean), desc="Processing Files"))

# Collect results and ensure sorting by increasing integration time
collected_results = []
for result in results:
    if result is not None:
        i, loss_value, integration_time_value, loss_inst_value = result
        collected_results.append((integration_time_value, loss_value, loss_inst_value))

# Sort collected results by integration time
collected_results.sort(key=lambda x: x[0])

# Populate arrays with sorted values
for idx, (time, loss_value, loss_inst_value) in enumerate(collected_results):
    integration_time[idx] = time
    loss[idx] = loss_value
    loss_inst[idx] = loss_inst_value



fig, axs = plt.subplots(2, 1, figsize=(15, 10))

# First row: Original plot
axs[0].plot(integration_time, loss / loss[-1], '-kx')
axs[0].plot(integration_time, np.linspace(1.01, 1.01, len(nmean)), '--k')
axs[0].plot(integration_time, np.linspace(0.99, 0.99, len(nmean)), '--k')
axs[0].set_ylabel('$Y_p/Y_{p,last}$')
axs[0].set_xlabel('Integration time (s)')
axs[0].ticklabel_format(style='sci', axis='x', scilimits=(0, 0))

# Second row: New plot
axs[1].plot(integration_time, loss_inst, '-kx')
axs[1].set_ylabel('$Y_p$ (Instantaneous)')
axs[1].set_xlabel('Integration time (s)')
axs[1].ticklabel_format(style='sci', axis='x', scilimits=(0, 0))

plt.tight_layout()
plt.show()
