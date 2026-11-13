### Plot results from Nystrom testing. Here we plot the errors in 2 and Frobenius norm
### against the rank k of the approximation. One line per number of processors, one plot per 
### number of subsampling level (s). Made for the block diagonal randomized Hadamard
### transform (bd-hrht runs of nystrom_test2.py)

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
pathPlots += "Documents-MarianasMacBookPro/EPFL/Block HRHT/Figures/MNIST/bd/"

import numpy as np
import matplotlib.pyplot as plt
import json
from src.block_hlsh.utils import wesAndersonColors, runFile
from src.block_hlsh.hlsh import rkw_tag

cWA = wesAndersonColors() # Wes Anderson color pallete
colsProcs = [cWA[20], cWA[21], cWA[22], cWA[23], cWA[26], cWA[28], cWA[29]] # Cools For number of processors

inName = "nystrom_mnist_13_bdhlsh_s"  # Name of the input file to read
maxPlot = 1e-4
minPlot = 1e-8
titles = False

ss = ['1', '2', '8']
tests = ['1']
key = 'bd-hrht' # Key nystrom_test2.py stores the bd-hrht runs under
rkw_plot_factor = 4 # 1D-rkw runs of nystrom_test2.py to add: nRounds = rkw_plot_factor * r * log(r) (None to skip)

pTest = ['8', '16', '32', '64']

# Get max and min for the plots if needed
if maxPlot == 'auto' or minPlot == 'auto':
    maxPlot = 1.0
    minPlot = 1.0
    for i_s in range(len(ss)):
        s = ss[i_s]
        filePathIn = runFile("./data/Nystrom/" + inName + s + ".json")
        with open(filePathIn, 'r') as f:
            data = json.load(f)
        f.close()
        for test in tests:
            dataHere = data[str(test)]  # Local subdict
            svd_errors = np.array( dataHere['svd_errors'] ) # Best rank k approximation via svd
            for i1 in range(len(pTest)):
                p = 'p' + pTest[i1]
                dataHereP = dataHere[p]
                for i_s in range(len(ss)):
                    dataAllR_all = np.array( dataHere[p][key] )
                    dataAllR = np.median(dataAllR_all, axis = 0)
                    maxPlot = 1.25*max( max(maxPlot, np.max(dataAllR)), np.max(svd_errors) )
                    print("maxPlot: ", maxPlot, " minPlot: ", minPlot, " p = ", p, " s = ", ss[i_s])
                    minPlot = 0.25*min( min(minPlot, np.min(dataAllR[dataAllR > 0]) ), np.min(svd_errors) )

for i_s in range(len(ss)):
    s = ss[i_s]
    filePathIn = runFile("./data/Nystrom/" + inName + s + ".json")
    with open(filePathIn, 'r') as f:
        data = json.load(f)
    f.close()
    ranks = np.array(data['ranks'])
    fig_2, ax_2 = plt.subplots()
    fig_fro, ax_fro = plt.subplots()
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
            dataAllR_all = np.array( dataHere[p][key] )
            dataAllR = np.mean(dataAllR_all, axis = 0)
            dataAllR_std = np.std(dataAllR_all, axis = 0)
            # Plot for 2 norm error
            # Without error bars
            dataPlotHere = dataAllR[0, 0, :]
            ax_2.plot( ranks[dataPlotHere > 0], dataPlotHere[dataPlotHere > 0],
                    label =  'p = ' + pTest[i1],
                    color = colsProcs[i1],
                    marker = '+' )

            # Plot for frobenius norm error
            # Without error bars
            dataPlotHere = dataAllR[1, 0, :]
            ax_fro.plot( ranks[dataPlotHere > 0], dataPlotHere[dataPlotHere > 0],
                    label =  'p = ' + pTest[i1],
                    color = colsProcs[i1],
                    marker = '+' )
            # 1D-rkw with the same p, dashed
            if rkw_plot_factor is not None and rkw_tag(rkw_plot_factor) in dataHereP:
                rkwAll = np.mean(np.array(dataHereP[rkw_tag(rkw_plot_factor)]), axis = 0)
                for ax_here, iErr in [(ax_2, 0), (ax_fro, 1)]:
                    rkwHere = rkwAll[iErr, 0, :]
                    ax_here.plot( ranks[rkwHere > 0], rkwHere[rkwHere > 0],
                                 label = 'Kac ' + str(rkw_plot_factor) + ' $r \\log r$, p = ' + pTest[i1],
                                 color = colsProcs[i1], linestyle = '--', marker = '.' )
        # After looping through the number of processors set the rest of the figure values
        # For 2 norm
        ax_2.plot( ranks, svd_errors_spectral, color = 'black', marker = 'o', alpha = 0.5, linewidth = 1.5,
                    label = 'Best rank $k$ via SVD' )
        ax_2.legend(edgecolor=(0, 0, 0, 0.9), facecolor=(1, 1, 1, 0.0), loc = 'lower left')
        ax_2.set_xlabel('Rank $k$')
        ax_2.set_ylabel('Relative 2 norm error')
        ax_2.set_ylim(minPlot, maxPlot)
        ax_2.set_xlim(ranks[0] - 10, ranks[-1] + 10 )
        ax_2.set_yscale('log')
        if titles:
            ax_2.set_title("Relative 2-norm error " + "$, $s = " + str(s) + "$")
        fig_2.savefig(pathPlots + '2normError_bd' + '_s' + str(s) + '.png', dpi = 400, bbox_inches='tight')
        # For frobenius norm
        ax_fro.plot( ranks, svd_errors_fro, color = 'black', marker = 'o', alpha = 0.5, linewidth = 1.5,
                        label = 'Best rank $k$ via SVD' )
        ax_fro.legend(edgecolor=(0, 0, 0, 0.9), facecolor=(1, 1, 1, 0.0), loc = 'lower left')
        ax_fro.set_xlabel('Rank $k$')
        ax_fro.set_ylabel('Relative Frobenius error')
        ax_fro.set_ylim(minPlot, maxPlot)
        ax_fro.set_xlim(ranks[0] - 10, ranks[-1] + 10 )
        ax_fro.set_yscale('log')
        if titles:
            ax_fro.set_title("Relative Frobenius norm error " + "$, $s = " + str(s) + "$")
        fig_fro.savefig(pathPlots + 'froError_bd' + '_s' + str(s) + '.png', dpi = 400, bbox_inches='tight')



