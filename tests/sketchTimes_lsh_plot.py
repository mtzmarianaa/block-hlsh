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

fName = './data/rotLevel/lshTimes_16_10.json' # Where to save the results in json format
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
namesRotLevs = ['$\Psi_{' + str(r) + '}$' for r in rotLevs] # names of the rotation levels
# We're just left with the subdictionaries of the matrices
listMat = list(data.keys())
nMats = len(listMat)
cWA = wesAndersonColors() # Wes Anderson color pallete
colsRotLevs = [ cWA[0], cWA[2], cWA[4], cWA[6], cWA[10], cWA[11] ] # Warms
ps = list(data[listMat[0]].keys())[1:-1]
ps_n = [ int(re.sub('p', '', p)) for p in ps] # Integer form

# Scatter all matrices, one plot per rotation level

timesTot = np.zeros((len(rotLevs), len(ps_n)))

for i in range(nMats):
    dataHere = data[listMat[i]]
    desc = dataHere.pop('description')  # Description of what this matrix is
    timesHere = np.empty((len(rotLevs), len(ps_n)))
    for j in range(len(ps_n)):
        pj = ps[j]
        A = np.reshape( np.array( [ dataHere[pj][rl] for rl in list(dataHere[pj].keys()) ] ), (len(ps_n), -1) )
        levtimesHere = np.mean(A, axis = 1) # Average run times for different roation levels given this number of procs
        timesHere[:, j] = levtimesHere
    # Mean over all matrices
    timesTot += timesHere

timesTot /= nMats  # Average over all matrices

# Plot

plt.figure()
for k in range(len(rotLevs)):
    plt.plot(ps_n, timesTot[k, :], color=colsRotLevs[k], label=namesRotLevs[k], marker = 'o', markersize = 5, linewidth = 1.2, alpha = 0.8)
plt.xlabel('Number of processors')
plt.ylabel('Average run time (s)')
plt.yscale('log')
plt.legend(loc="upper right", fontsize="8")
plt.title('Average run time over ' + str(nMats) + ' matrices')

plt.savefig(pathPlots + "runTimes_lsh.png", dpi = 400, bbox_inches='tight')
