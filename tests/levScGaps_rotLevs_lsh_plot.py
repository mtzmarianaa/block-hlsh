# /* 
# Plotting the leverage scores gaps of U and \Psi*U, where
# U is an mxn tall skinny orthonormal matrix and
#          \Psi = [ D~1 H D1  D~2 H D2  ...  D~p H Dp ] (c_randHadamard, each block orthogonal)
# 
# Data was created using levScGaps_rotLevs_lsh_test.py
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

fName = runFile('./data/rotLevel/levScGaps_16_10.json') # Where to save the results in json format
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
titles = ["$\\tilde{D} H D$"]
if 'rkw_factors' in data:
    keys += [rkw_tag(f) for f in data['rkw_factors']]
    titles += ["Kac, " + str(f) + " $r \\log r$" for f in data['rkw_factors']]
# We're just left with the subdictionaries of the matrices
listMat = [k for k, v in data.items() if isinstance(v, dict)]
nMats = len(listMat)
cWA = wesAndersonColors() # Wes Anderson color pallete
listCols = cWA[-nMats:] # Colors for the matrices

# Scatter all matrices, one panel per transform

fig, axs = plt.subplots(1, len(keys), figsize = (6*len(keys), 5), sharey = True, squeeze = False)

for i in range(nMats):
    dataHere = data[listMat[i]]
    desc = dataHere.pop('description')  # Description of what this matrix is
    for j, key in enumerate(keys):
        ps = sorted([p for p in dataHere if key in dataHere[p]], key = lambda p: int(p[1:]))
        ps_n = [ int(re.sub('p', '', p)) for p in ps] # Integer form
        gapsHere = np.array([min(1.0, dataHere[p][key]) for p in ps])
        axs[0, j].scatter(ps_n, gapsHere, color=listCols[i], 
                          alpha=1.0, s=75, marker='o', edgecolors = listCols[i])

# Titles
for j in range(len(keys)):
    axs[0, j].set_title(titles[j], fontsize = 16)
    axs[0, j].set_xlabel("p", fontsize = 14)
    axs[0, j].set_ylim(0, 1)
axs[0, 0].set_ylabel('$l_{\\max} - l_{\\min}$', fontsize = 18)
fig.suptitle('Leverage score gaps', fontsize = 18)

plt.savefig(pathPlots + "levScGaps_DHD.png", dpi = 400, bbox_inches='tight')
