# Plot comparison of bd and 1d for polynomial diagonal data set

# Plot comparison of bd and 1d for MNIST data set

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
pathPlots += "Documents-MarianasMacBookPro/EPFL/Block HRHT/Figures/diagPoly/"

import numpy as np
import matplotlib.pyplot as plt
import json
from src.block_hlsh.utils import wesAndersonColors, runFile
from src.block_hlsh.hlsh import rkw_tag


def plotRkwAx(ax, dataHereP, iErr, rkwFactors):
    # 1D Kac walk (1D-rkw): one line per saved nRounds = factor * r * log(r), light to dark purple
    colsRkw = plt.cm.Purples(np.linspace(0.45, 0.95, max(len(rkwFactors), 1)))
    for i_f, f in enumerate(rkwFactors):
        if rkw_tag(f) not in dataHereP:
            continue
        meanErr = np.mean(np.array(dataHereP[rkw_tag(f)]), axis = 0)[iErr, 0, :]
        pos = meanErr > 0
        ax.plot( ranks[pos], meanErr[pos], label = 'Kac ' + str(f) + ' $r \\log r$',
                color = colsRkw[i_f], marker = '.', linestyle = '--', alpha = 0.8 )

cWA = wesAndersonColors() # Wes Anderson color pallete
colDHD = cWA[0]

maxPlot = 20
minPlot = 1e-9

ss = ['2', '8'] # Just plot for two different values of s
pTest = ['8', '16', '32']
tests = ['1']
key = 'DHD' # c_randHadamard with D~ H D blocks
tests = ['1']

fig, axs = plt.subplots(2,3, figsize = (20, 10))
rowTitles = ['s = 2', 's = 8']
colTitles = ['p = 8', 'p = 16', 'p = 64']
inName = "nystrom_poly_14_1d_s"

# linestyleProcs = ['-', '--', '-.', ':']
linestyleProcs = 4*['--']
markersProcs = ['s', 'x', 'D', '1']

for i_s in range(len(ss)):
    filePathIn = runFile("./data/Nystrom/" + inName + ss[i_s] + "_r64.json")
    # Read data
    with open(filePathIn, 'r') as f:
        data = json.load(f)
    f.close()
    ranks = np.array(data['ranks'])
    for test in tests:
        dataHere = data[str(test)]  # Local subdict
        description = dataHere['description']
        svd_errors = np.array( dataHere['svd_errors'] ) # Best rank k approximation via svd
        svd_errors_spectral = svd_errors[0, :]
        svd_errors_fro = svd_errors[1, :]
        for i1 in range(len(pTest)):
            p = 'p' + pTest[i1]
            dataHereP = dataHere[p]
            dataAllR_all = np.array( dataHere[p][key] )
            dataAllR = np.mean(dataAllR_all, axis = 0)
            dataAllR_std = np.std(dataAllR_all, axis = 0)
            # Plot for 2 norm error
            max_rank = 0
            dataPlotHere = dataAllR[0, 0, :]
            max_rank = max(max_rank, np.where(dataPlotHere > 0)[0][-1])
            axs[i_s, i1].plot( ranks[dataPlotHere > 0], dataPlotHere[dataPlotHere > 0],
                    label =  r'$\Psi$',
                    color = colDHD,
                    marker = 'o',
                    linestyle = '--',
                    alpha = 0.8)
            plotRkwAx(axs[i_s, i1], dataHereP, 0, data.get('rkw_factors', []))
            max_rank = min(max_rank + 1, len(ranks))
            axs[i_s, i1].plot( ranks[0:max_rank], svd_errors_spectral[0:max_rank], 
                              color = 'black', 
                              marker = 'o', 
                              alpha = 1, 
                              linewidth = 1.5,
                              label = 'SVD' )
            axs[i_s, i1].legend(edgecolor=(0, 0, 0, 0.7), facecolor=(1, 1, 1, 0.0), 
                           loc = "upper right", fontsize = 14,
                           fancybox = True, framealpha = 0.5)
            axs[i_s, i1].set_xlabel('Rank $k$')
            # axs[i_s, i1].set_ylabel('Relative 2 norm error')
            axs[i_s, i1].set_ylim(minPlot, maxPlot)
            axs[i_s, i1].set_xlim(ranks[0] - 10, ranks[max_rank-1] + 10 )
            axs[i_s, i1].set_yscale('log')

# Set rows and columns titles
for ax, desc in zip(axs[0, :], colTitles):
    ax.set_title(desc, fontsize = 18)

for ax, rowsT in zip(axs[:, 0], rowTitles):
    ax.set_ylabel(rowsT, fontsize = 18) 

# plt.subplots_adjust(wspace=0, hspace=0)
plt.subplots_adjust(wspace=0.1, hspace=0.15)
plt.savefig(pathPlots + "poly_comparison.png", dpi = 400, bbox_inches='tight')