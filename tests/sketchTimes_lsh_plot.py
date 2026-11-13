# /* 
# Plotting the run times of computing \Psi*U, where
# U is an mxn tall skinny orthonormal matrix and
#          \Psi = [ D~1 H D1  D~2 H D2  ...  D~p H Dp ] (c_randHadamard, each block orthogonal)
# 
# Data was created using sketchTimes_lsh_test.py
# */

import os
import sys
PROJECT_PATH = os.getcwd()
SOURCE_PATH = os.path.join(
    PROJECT_PATH,"src/block_hlsh"
)
SCRIPTS_PATH = os.path.join(
    PROJECT_PATH,"scripts/"
)

sys.path.append(PROJECT_PATH)
sys.path.append(SOURCE_PATH)
sys.path.append(SCRIPTS_PATH)

import numpy as np
import matplotlib.pyplot as plt
import json
import re
from src.block_hlsh.utils import wesAndersonColors, runFile
from src.block_hlsh.hlsh import rkw_tag

fName = runFile('./data/rotLevel/lshTimes_16_7.json') # Where to save the results in json format
pathPlots = "/Users/mmartine/Library/Mobile Documents/com~apple~CloudDocs/Documents/"
pathPlots += "Documents-MarianasMacBookPro/EPFL/Block HRHT/Figures/Paper_extended/"

# Read data
with open(fName, 'r') as f:
    data = json.load(f)
f.close()

m = data.pop('m')
n = data.pop('n')
tests = data.pop('tests') 
# Transforms to plot: c_randHadamard (D~ H D blocks) and the 1D Kac walk for every saved nRounds
keys = ['DHD']
labels = ['$\\Psi$']
if 'rkw_factors' in data:
    keys += [rkw_tag(f) for f in data['rkw_factors']]
    labels += ['Kac ' + str(f) + ' $r \\log r$' for f in data['rkw_factors']]
# We're just left with the subdictionaries of the matrices
listMat = [k for k, v in data.items() if isinstance(v, dict)]
nMats = len(listMat)
cWA = wesAndersonColors() # Wes Anderson color pallete
cols = [cWA[0]] + list(plt.cm.Purples(np.linspace(0.45, 0.95, len(keys) - 1)))

plt.figure()
for j, key in enumerate(keys):
    # Number of processors with timings of this transform in every matrix
    ps = sorted(set.intersection(*[ set(p for p in data[mat] if p != 'description' and key in data[mat][p]) for mat in listMat ]),
                key = lambda p: int(p[1:]))
    if len(ps) == 0:
        continue
    ps_n = [ int(re.sub('p', '', p)) for p in ps] # Integer form
    # Average run time over the experiments and over all matrices
    timesTot = np.mean([ [ np.mean( np.array(data[mat][p][key]) ) for p in ps ] for mat in listMat ], axis = 0)
    plt.plot(ps_n, timesTot, color=cols[j], label=labels[j], marker = 'o', markersize = 5, linewidth = 1.2, alpha = 0.8)

# Plot

plt.xlabel('Number of processors')
plt.ylabel('Average run time (s)')
plt.yscale('log')
plt.legend(loc="upper right", fontsize="8")
plt.title('Average run time over ' + str(nMats) + ' matrices')

plt.savefig(pathPlots + "runTimes_lsh.png", dpi = 400, bbox_inches='tight')
