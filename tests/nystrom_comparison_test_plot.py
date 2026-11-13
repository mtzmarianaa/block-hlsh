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
pathPlots += "Documents-MarianasMacBookPro/EPFL/Block HRHT/Figures/MNIST/"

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
colsProcs = [cWA[20], cWA[21], cWA[22], cWA[23], cWA[26], cWA[28], cWA[29]] # Cools For number of processors

maxPlot = 1e-4
minPlot = 1e-8

ss = ['1', '8'] # Just plot for two different values of s
tests = ['1']

fig, axs = plt.subplots(2,2, figsize = (20, 10))
rowTitles = ['Block diagonal', '1D']
colTitles = ['s = 1', 's = 8']

# First row - bd
inName = "nystrom_mnist_13_bdhlsh_s"
pTest = ['8', '16', '32', '64']
# linestyleProcs = ['-', '--', '-.', ':']
linestyleProcs = 4*['--']
markersProcs = ['s', 'x', 'D', '1']

for i_s in range(len(ss)):
    s = ss[i_s]
    filePathIn = runFile("./data/Nystrom/" + inName + s + ".json")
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
            s = ss[i_s]
            dataAllR_all = np.array( dataHere[p][ 'bd-hrht' ] )
            dataAllR = np.mean(dataAllR_all, axis = 0)
            dataAllR_std = np.std(dataAllR_all, axis = 0)
            # Plot for 2 norm error
            # Without error bars
            dataPlotHere = dataAllR[0, 0, :]
            axs[0, i_s].plot( ranks[dataPlotHere > 0], dataPlotHere[dataPlotHere > 0],
                    label =  'p = ' + pTest[i1],
                    color = colsProcs[i1],
                    linestyle = linestyleProcs[i1],
                    marker = markersProcs[i1],
                    alpha = 0.8)
        # After looping through the number of processors set the rest of the figure values
        # For 2 norm
        axs[0, i_s].plot( ranks, svd_errors_spectral, color = 'black', marker = 'o', alpha = 1, linewidth = 1.5,
                    label = 'SVD' )
        axs[0, i_s].legend(edgecolor=(0, 0, 0, 0.7), facecolor=(1, 1, 1, 0.0), 
                           loc = 'lower left', fontsize = 14,
                           fancybox = True, framealpha = 0.5)
        axs[0, i_s].set_xlabel('Rank $k$', fontsize = 14)
        # axs[0, i_s].set_ylabel('Relative 2 norm error')
        axs[0, i_s].set_ylim(minPlot, maxPlot)
        axs[0, i_s].set_xlim(ranks[0] - 10, ranks[-1] + 10 )
        axs[0, i_s].set_yscale('log')


# Second row - 1d
inName = "nystrom_mnist_13_1d_s"
key = 'DHD' # c_randHadamard with D~ H D blocks
pTest = ['8']
for i_s in range(len(ss)):
    s = ss[i_s]
    filePathIn = runFile("./data/Nystrom/" + inName + s + ".json")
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
            # Without error bars
            max_rank = 0
            dataPlotHere = dataAllR[0, 0, :]
            max_rank = max(max_rank, np.where(dataPlotHere > 0)[0][-1])
            axs[1,i_s].plot( ranks[dataPlotHere > 0], dataPlotHere[dataPlotHere > 0],
                    label =  r'$\Psi$',
                    color = colDHD,
                    marker = 'o',
                    linestyle = '--',
                    alpha = 0.8 )
            plotRkwAx(axs[1, i_s], dataHereP, 0, data.get('rkw_factors', []))
            max_rank = min(max_rank + 1, len(ranks))
            axs[1,i_s].plot( ranks[0:max_rank], svd_errors_spectral[0:max_rank], 
                            color = 'black', 
                            marker = 'o', 
                            alpha = 1, 
                            linewidth = 1.5,
                            label = 'SVD' )
            axs[1,i_s].legend(edgecolor=(0, 0, 0, 0.7), facecolor=(1, 1, 1, 0.0), 
                           loc = 'lower left', fontsize = 14,
                           fancybox = True, framealpha = 0.5)
            axs[1,i_s].set_xlabel('Rank $k$', fontsize = 14)
            #axs[1,i_s].set_ylabel('Relative 2 norm error')
            axs[1,i_s].set_ylim(minPlot, maxPlot)
            axs[1,i_s].set_xlim(ranks[0] - 10, ranks[max_rank-1] + 10 )
            axs[1,i_s].set_yscale('log')


# Set rows and columns titles
for ax, desc in zip(axs[0, :], colTitles):
    ax.set_title(desc, fontsize = 18)

for ax, rowsT in zip(axs[:, 0], rowTitles):
    ax.set_ylabel(rowsT, fontsize = 18) 

# plt.subplots_adjust(wspace=0, hspace=0)
plt.subplots_adjust(wspace=0.1, hspace=0.15)
plt.savefig(pathPlots + "MNIST_comparison.png", dpi = 600, bbox_inches='tight')