### Plot results from Nystrom testing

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
pathPlots = "/Users/mmartine/Library/Mobile Documents/com~apple~CloudDocs/Documents/"
pathPlots += "Documents - Mariana’s MacBook Pro/EPFL/Block HRHT/Figures/diagPoly/"

import numpy as np
import matplotlib.pyplot as plt
import json
from src.block_hlsh.utils import wesAndersonColors

cWA = wesAndersonColors() # Wes Anderson color pallete
colsRotLevs = [ cWA[0], cWA[2], cWA[4], cWA[6], cWA[10], cWA[11] ] # Warms

inName = "nystrom_polynomial_13_1d"  # Name of the input file to read

# Read data
filePathIn = "./data/Nystrom/" + inName + ".json"
with open(filePathIn, 'r') as f:
    data = json.load(f)
f.close()

n = data['n']
ls = data['ls']
ss = data['ss']
ranks = np.array(data['ranks'])
tests = data['tests']
rotLevs = data['rotLevs']

pTest = ['p2']

for test in tests:
    dataHere = data[str(test)]  # Local subdict
    description = dataHere['description']
    svd_errors = np.array( dataHere['svd_errors'] ) # Best rank k approximation via svd
    svd_errors_spectral = svd_errors[0, :]
    svd_errors_fro = svd_errors[1, :]
    for i1 in range(len(pTest)):
        p = pTest[i1]
        dataHereP = dataHere[p]
        for i_l in range(len(ls)):
            l = ls[i_l]
            for i_s in range(len(ss)):
                s = ss[i_s]
                dataAllR = np.array( [ dataHere[p][ 'rL' + str(rotL) ] for rotL in rotLevs ] )
                dataAllR = np.mean(dataAllR, axis = 1)
                maxPlot = 1.1*np.max(dataAllR)
                minPlot = 0.5*np.min(dataAllR[dataAllR > 0])
                # Plot for 2 norm error
                plt.figure()
                for i_rot in range(len(rotLevs)):
                    dataPlotHere = dataAllR[i_rot, 0, i_l, i_s, :]
                    plt.plot( ranks[dataPlotHere > 0], dataPlotHere[dataPlotHere > 0],
                            label =  '$\Psi_{ ' + str(rotLevs[i_rot]) + ' }$',
                            color = colsRotLevs[i_rot],
                            marker = '+' )
                plt.plot( ranks, svd_errors_spectral, color = 'black', marker = 'o', alpha = 0.5, linewidth = 1.5,
                         label = 'Best rank $k$ via SVD' )
                plt.legend()
                plt.xlabel('Rank $k$')
                plt.ylabel('Relative 2 norm error')
                plt.ylim(minPlot, maxPlot)
                plt.yscale('log')
                # plt.savefig(pathPlots + '2normError_p' + p + '_l' + str(l) + '_s' + str(s) + '.png', dpi = 400)

                # Plot for frobenius norm error
                plt.figure()
                for i_rot in range(len(rotLevs)):
                    dataPlotHere = dataAllR[i_rot, 1, i_l, i_s, :]
                    plt.plot( ranks[dataPlotHere > 0], dataPlotHere[dataPlotHere > 0],
                            label =  '$\Psi_{ ' + str(rotLevs[i_rot]) + ' }$',
                            color = colsRotLevs[i_rot],
                            marker = '+' )
                plt.plot( ranks, svd_errors_fro, color = 'black', marker = 'o', alpha = 0.5, linewidth = 1.5,
                         label = 'Best rank $k$ via SVD' )
                plt.legend()
                plt.xlabel('Rank $k$')
                plt.ylabel('Relative Frobenius error')
                plt.ylim(minPlot, maxPlot)
                plt.yscale('log')
                # plt.savefig(pathPlots + 'froError_p' + p + '_l' + str(l) + '_s' + str(s) + '.png', dpi = 400)

