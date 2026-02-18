# /* 
# Plotting the leverage scores gaps of U and \Psi_{k}*U, where 
# U is an mxn tall skinny orthonormal matrix and \Psi_{k} is:
#          \Psi_{0} = H[ D1  D2      Dp ]
#          \Psi_{1} = H[ D1  D2      Dp ] G*R
#          \Psi_{2} = H[ R11*D1  R12*D2      R1p*Dp ] G*R
#          \Psi_{3} = H[ G1*R11*D1  G2*R12*D2      Gp*R1p*Dp ] G*R
#          \Psi_{4} = H[ R21*G1*R11*D1  R22*G2*R12*D2      R2p*Gp*R1p*Dp ] G*R
#          \Psi_{5} = H[ G3*R21*G1*R11*D1  G3*R22*G2*R12*D2      G3*R2p*Gp*R1p*Dp ] G*R
# 
# Data was created using singularValues_lsh_test.py
# The color pallete for rotation levels is blue/purple, the one for number of processors is pink/purple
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
from src.block_hlsh.utils import wesAndersonColors

fName = './data/rotLevel/levScGaps_16_10.json' # Where to save the results in json format
pathPlots = "/Users/mmartine/Library/Mobile Documents/com~apple~CloudDocs/Documents/"
pathPlots += "Documents - Mariana’s MacBook Pro/EPFL/Block HRHT/Figures/Paper_extended/"

# Read data
with open(fName, 'r') as f:
    data = json.load(f)
f.close()

m = data.pop('m')
n = data.pop('n')
tests = data.pop('tests') 
rotLevs = data.pop('rotLevs') # integers
namesRotLevs = ['rL' + str(r) for r in rotLevs] # names of the rotation levels
# We're just left with the subdictionaries of the matrices
listMat = list(data.keys())
nMats = len(listMat)
cWA = wesAndersonColors() # Wes Anderson color pallete
listCols = cWA[-nMats:] # Colors for the matrices
ps = list(data[listMat[0]].keys())[2:-1]
ps_n = [ int(re.sub('p', '', p)) for p in ps] # Integer form

# Scatter all matrices, one plot per rotation level

fig, axs = plt.subplots(2, 2, figsize = (20, 10))

for i in range(nMats):
    dataHere = data[listMat[i]]
    desc = dataHere.pop('description')  # Description of what this matrix is
    gapsHere = np.empty((len(rotLevs), len(ps_n)))
    for j, p in enumerate(ps):
        levGapsHere = np.array([min(1.0, dataHere[p][lev]) for lev in namesRotLevs])
        gapsHere[:, j] = levGapsHere
    for k in range(len(rotLevs)):
        ii = k // 2
        jj = k % 2
        axs[ii,jj].scatter(ps_n, gapsHere[k, :], color=listCols[i], 
                           alpha=1.0, s=75, marker='o', edgecolors = listCols[i])

# Titles
for k in range(len(rotLevs)):
    ii = k//2
    jj = k%2
    axs[ii,jj].set_title("Leverage score gaps $\Psi_{" + str(rotLevs[k]//2) + "}$", fontsize = 18)
    axs[ii,jj].set_xlabel("p", fontsize = 14)
    axs[ii,jj].set_xlabel("p", fontsize = 14)
    axs[ii,jj].set_ylim(0, 1)


rowsTitles = 2*['$l_{\max} - l_{\min}$']
for ax, rowsT in zip(axs[:, 0], rowsTitles):
    ax.set_ylabel(rowsT, fontsize = 18)

plt.subplots_adjust(wspace=0.08, hspace=0.25)
plt.savefig(pathPlots + "levScGaps_rotLevels.png", dpi = 400, bbox_inches='tight')


# #### IF YOU WANT INDIVIDUAL PLOTS FOR ALL THE MATRICES UNCOMMENT THIS SECTION
# plt.figure()

# for i in range(nMats):
#     infoHere = data[listMat[i]]
#     desc = infoHere.pop('description') # Description of what this matrix is
#     ps = list(infoHere.keys()) # The rest of the keys correspond to the number of processors
#     ps_ints = [ int(pi.replace("p", "")) for pi in ps ] # ps in integer form
#     rotLevsHere = list(infoHere[ps[0]].keys()) # The rotation levels STRINGS
#     # Each rotation level has a plot, in the x axis is the
#     # number of processors, in the y axis is the leverage
#     # score gap, all matrices in each plot
#     for j in range(len(rotLevsHere)):
#         levGapsHere = np.array( [ infoHere[p][rotLevsHere[j]] for p in ps ] )
#         plt.figure(j)
#         plt.scatter( ps_ints, levGapsHere, color = listCols[i], alpha = 0.4, size = 10, marker = 'o')

# for j in range(6):
#     plt.figure(j)
#     plt.title("Leverage scores gaps for rotation level " + str(j))
#     plt.xlabel("Number of processors")
#     plt.ylabel("Leverage score gap")
#     plt.ylim(0, 1)


#     plt.savefig(pathPlots + "levScGaps_rotLevel_" + str(j) + ".png", dpi = 400)
