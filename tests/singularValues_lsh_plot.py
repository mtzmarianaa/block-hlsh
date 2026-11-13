# /* 
# Plotting the singular values of U and \Psi*U, where
# U is an mxn tall skinny orthonormal matrix and
#          \Psi = [ D~1 H D1  D~2 H D2  ...  D~p H Dp ] (c_randHadamard, each block orthogonal)
# Data was created using singularValues_lsh_test.py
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
from numpy.linalg import svd, norm
import matplotlib.pyplot as plt
import json
import re
from math import sqrt
from src.block_hlsh.utils import wesAndersonColors, runFile
from src.block_hlsh.hlsh import rkw_tag

fName = runFile('./data/rotLevel/singVals_16_7.json') # Where to save the results in json format
pathPlots = "/Users/mmartine/Library/Mobile Documents/com~apple~CloudDocs/Documents/"
pathPlots += "Documents-MarianasMacBookPro/EPFL/Block HRHT/Figures/Paper_extended/"


# Read data
with open(fName, 'r') as f:
    data = json.load(f)
f.close()

m = data.pop('m')
n = data.pop('n')
tests = data.pop('tests')
key = 'DHD' # c_randHadamard with D~ H D blocks
cWA = wesAndersonColors() # Wes Anderson color pallete
colDHD = cWA[0]
# 1D Kac walk (1D-rkw) for every saved nRounds = factor * r * log(r), light to dark purple
rkwFactors = data.get('rkw_factors', [])
colsRkw = plt.cm.Purples(np.linspace(0.45, 0.95, max(len(rkwFactors), 1)))
rkw_svals_factor = rkwFactors[-1] if len(rkwFactors) > 0 else None # nRounds factor for the singular values row
colsProcs = [cWA[20], cWA[21], cWA[22], cWA[23], cWA[26], cWA[28], cWA[29]]
linestyleProcs = ['-', '--', '-.', ':']
oneS = n*[1]
maxP = 8 # Maximum number of processors considered
rangeN = np.arange(n)
# We're just left with the subdictionaries of the matrices
listMat = [k for k, v in data.items() if isinstance(v, dict)]
matsChosen = ['1', '3', '36'] # Matrix chosen to give a detail view on the paper
descChosen = [data[c]['description'] for c in matsChosen] # Description of the chosen matrices
rowsTitles = ['$\\| I - (\\Psi U)^{T}(\\Psi U) \\|_{2} $', '$\\kappa ( \\Psi U ) $', 
              '$ \\sigma_{i}( \\Psi U ) $']
if rkw_svals_factor is not None:
    rowsTitles += ['$ \\sigma_{i}( K U ) $, ' + str(rkw_svals_factor) + ' $r \\log r$']

# Grid of 3 x 3 (4 x 3 with the 1D Kac walk singular values)
fig, axs = plt.subplots(len(rowsTitles), 3, figsize=(20, 14 if len(rowsTitles) == 3 else 18))
for i in range(len(matsChosen)):
    infoHere = data[matsChosen[i]] # Sub dictionary for the chosen matrix
    desc = infoHere['description'] # Description of what this matrix is
    ps = sorted([p for p in infoHere if p != 'description' and key in infoHere[p]], key = lambda p: int(p[1:]))
    ps_n = [ int(re.sub('p', '', p)) for p in ps] # Integer form
    sVals = [ np.array(infoHere[p][key]) for p in ps ] # nExp x n per number of processors
    # Same for the 1D Kac walk, one list per nRounds factor
    rkwHere = []
    for i_f, f in enumerate(rkwFactors):
        ps_f = sorted([p for p in infoHere if p != 'description' and rkw_tag(f) in infoHere[p]], key = lambda p: int(p[1:]))
        rkwHere.append(( f, [ int(p[1:]) for p in ps_f ], [ np.array(infoHere[p][rkw_tag(f)]) for p in ps_f ], colsRkw[i_f] ))
    ##### SUBPLOT 1: ORTHOGONALITY LOSS IN 2 NORM
    errors2 = np.array([ np.max( np.abs( oneS - np.average( sV, axis = 0 ) ) ) for sV in sVals ])
    axs[0, i].plot(ps_n, errors2, color = colDHD, linestyle = '-', marker = 'o', label = '$\\Psi$')
    for f, ps_f, sVals_f, col_f in rkwHere:
        axs[0, i].plot(ps_f, [ np.max( np.abs( oneS - np.average( sV, axis = 0 ) ) ) for sV in sVals_f ],
                       color = col_f, linestyle = '-', marker = 'o', label = 'Kac ' + str(f) + ' $r \\log r$')
    axs[0, i].set_xlabel("p", fontsize = 16)
    axs[0, i].legend(loc="upper right", fontsize = 12,
                     edgecolor=(0, 0, 0, 0.7), facecolor=(1, 1, 1, 0.0),
                     fancybox = True, framealpha = 0.5)
    ##### SUBPLOT 2: AVERAGE CONDITION NUMBER
    avs_cond = np.array([ np.average( sV[:, 0]/sV[:, -1] ) for sV in sVals ])
    axs[1, i].plot(ps_n, avs_cond, color = colDHD, linestyle = '-', marker = 'o', label = '$\\Psi$', alpha = 1)
    for f, ps_f, sVals_f, col_f in rkwHere:
        axs[1, i].plot(ps_f, [ np.average( sV[:, 0]/sV[:, -1] ) for sV in sVals_f ],
                       color = col_f, linestyle = '-', marker = 'o', label = 'Kac ' + str(f) + ' $r \\log r$', alpha = 1)
    axs[1, i].set_xlabel("p", fontsize = 16)
    axs[1, i].set_yscale("log") # Logarithmic scale for better visibility
    axs[1, i].legend(loc="upper right", fontsize = 12,
                     edgecolor=(0, 0, 0, 0.7), facecolor=(1, 1, 1, 0.0),
                     fancybox = True, framealpha = 0.5)
    ##### SUBPLOT 3: Average singular values, one line per number of processors
    for j in range(len(ps)):
        axs[2, i].plot(rangeN, np.average( sVals[j], axis = 0 ), 
                       color = colsProcs[j], 
                       linestyle = linestyleProcs[j % len(linestyleProcs)],
                       label = '$p=' + ps[j][1:] + '$', 
                       alpha = 1)
    axs[2, i].set_xlabel("i", fontsize = 16)
    axs[2, i].legend(loc="upper right", fontsize = 12,
                     edgecolor=(0, 0, 0, 0.7), facecolor=(1, 1, 1, 0.0),
                     fancybox = True, framealpha = 0.5)
    axs[2, i].set_ylim(0, sqrt(maxP))
    ##### SUBPLOT 4: Average singular values of the 1D Kac walk with nRounds = rkw_svals_factor * r log r
    if rkw_svals_factor is not None:
        for f, ps_f, sVals_f, col_f in rkwHere:
            if f != rkw_svals_factor:
                continue
            for j in range(len(ps_f)):
                axs[3, i].plot(rangeN, np.average( sVals_f[j], axis = 0 ), 
                               color = colsProcs[j], 
                               linestyle = linestyleProcs[j % len(linestyleProcs)],
                               label = '$p=' + str(ps_f[j]) + '$', 
                               alpha = 1)
        axs[3, i].set_xlabel("i", fontsize = 16)
        axs[3, i].legend(loc="upper right", fontsize = 12,
                         edgecolor=(0, 0, 0, 0.7), facecolor=(1, 1, 1, 0.0),
                         fancybox = True, framealpha = 0.5)
        axs[3, i].set_ylim(0, sqrt(maxP))

for ax, desc in zip(axs[0, :], descChosen):
    ax.set_title(desc, fontsize = 20)

for ax, rowsT in zip(axs[:, 0], rowsTitles):
    ax.set_ylabel(rowsT, fontsize = 20)

plt.subplots_adjust(wspace=0.12, hspace=0.24)
plt.savefig(pathPlots + "singularValues_DHD.png", dpi = 600,  bbox_inches='tight')
