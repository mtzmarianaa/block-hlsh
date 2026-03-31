### Plot results from Nystrom testing. Here we plot the errors in 2 and Frobenius norm
### against the rank k of the approximation. One line per rotation level, one plot per 
### number of processors and subsampling level (s)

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
pathPlots += "Documents - Mariana’s MacBook Pro/EPFL/Block HRHT/Figures/MNIST/1D/10/"

import numpy as np
import matplotlib.pyplot as plt
import json
from src.block_hlsh.utils import wesAndersonColors

cWA = wesAndersonColors() # Wes Anderson color pallete
# colsRotLevs = [ cWA[0], cWA[2], cWA[4], cWA[6], cWA[10], cWA[11] ] # Warms, for when we have many rot levs to plot
# colsRotLevs = [ cWA[0], cWA[4], cWA[10], cWA[11] ] # For when we don't have too many rot levs to plot
colsRotLevs = [ cWA[0], cWA[3], cWA[6], cWA[9], cWA[10], cWA[12] ]
colsSarseStack = [ "#A18AFF", "#582EFF", "#3200FF", "#2100A3" ]

inName = "nystrom_mnist_10_1d_s8_loc"  # Name of the input file to read
maxPlot = 1e-1
minPlot = 1e-8
titles = False
plotGaussian = True # If we also want to plot the errors coming from the Gaussian distribution
plotSparseStack = True

# Read data
filePathIn = "./data/Nystrom/" + inName + ".json"
with open(filePathIn, 'r') as f:
    data = json.load(f)
f.close()

n = data['n']
ls = data['ls']
ss = data['ss']
# ranks = np.array(data['ranks'])
# ranks = np.array( [ 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260 ] ) - 10
ranks = np.array( [ 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200 ] ) - 10
tests = data['tests']
# rotLevs = data['rotLevs']
rotLevs = [0, 8] # Rotation levels to consider


# pTest = ['8', '16', '32'] # For running on cluster
pTest = ['2'] # For running on local machine, just to test the plotting

# Get max and min for the plots if needed
if maxPlot == 'auto' or minPlot == 'auto':
    maxPlot = 1.0
    minPlot = 1.0
    for test in tests:
        dataHere = data[str(test)]  # Local subdict
        svd_errors = np.array( dataHere['svd_errors'] ) # Best rank k approximation via svd
        for i1 in range(len(pTest)):
            p = 'p' + pTest[i1]
            dataHereP = dataHere[p]
            for i_s in range(len(ss)):
                dataAllR_all = np.array( [ dataHere[p][ 'rL' + str(rotL) ] for rotL in rotLevs ] )
                dataAllR = np.median(dataAllR_all, axis = 1)
                maxPlot = 1.25*max( max(maxPlot, np.max(dataAllR)), np.max(svd_errors) )
                print("maxPlot: ", maxPlot, " minPlot: ", minPlot, " p = ", p, " s = ", ss[i_s])
                minPlot = 0.25*min( min(minPlot, np.min(dataAllR[dataAllR > 0]) ), np.min(svd_errors) )

for test in tests:
    dataHere = data[str(test)]  # Local subdict
    description = dataHere['description']
    svd_errors = np.array( dataHere['svd_errors'] ) # Best rank k approximation via svd
    svd_errors_spectral = svd_errors[0, :]
    svd_errors_fro = svd_errors[1, :]
    for i1 in range(len(pTest)):
        p = 'p' + pTest[i1]
        dataHereP = dataHere[p]
        for i_s in range(len(ss)):
            s = ss[i_s]
            dataAllR_all = np.array( [ dataHere[p][ 'rL' + str(rotL) ] for rotL in rotLevs ] )
            # dataAllR = np.mean(dataAllR_all, axis = 1)
            dataAllR = np.median(dataAllR_all, axis = 1)
            dataAllR10 = np.quantile(dataAllR_all, 0.1, axis = 1)
            dataAllR90 = np.quantile(dataAllR_all, 0.9, axis = 1)
            if plotGaussian and 'gaussian' in dataHere.keys():
                dataAllGaussian = np.array(  dataHere['gaussian']  )
                # dataGaussianMean = np.mean(dataAllGaussian, axis = 0)
                dataGaussianMean = np.median(dataAllGaussian, axis = 0)
                dataGaussian10 = np.quantile(dataAllGaussian, 0.1, axis = 0)
                dataGaussian90 = np.quantile(dataAllGaussian, 0.9, axis = 0)
            if plotSparseStack and 'ss' + p in dataHere.keys():
                dataAllSparseStack = np.array(  dataHere['ss' + p]  )
                # dataSparseStackMean = np.mean(dataAllSparseStack, axis = 0)
                dataSparseStackMean = np.median(dataAllSparseStack, axis = 0)
                dataSparseStack10 = np.quantile( dataAllSparseStack, 0.1, axis = 0)
                dataSparseStack90 = np.quantile( dataAllSparseStack, 0.9, axis = 0)
            # Plot for 2 norm error
            # Without error bars
            plt.figure()
            max_rank = 0
            for i_rot in range(len(rotLevs)):
                dataPlotHere = dataAllR[i_rot, 0, i_s, :]
                max_rank = max(max_rank, np.where(dataPlotHere > 0)[0][-1])
                plt.plot( ranks[dataPlotHere > 0], dataPlotHere[dataPlotHere > 0],
                        label =  '$\Psi_{ ' + str(rotLevs[i_rot]//2) + ' }$',
                        color = colsRotLevs[i_rot],
                        marker = '+', markersize = 4 )
            max_rank = min(max_rank + 1, len(ranks))
            if plotSparseStack and 'ss' + p in dataHere.keys() and i_s == 0:
                plt.plot( ranks[0:max_rank], dataSparseStackMean[0, i1, :max_rank], 
                         color = colsSarseStack[i1],
                         marker = 's', alpha = 1, markersize = 4,
                         label = 'SparseStack' )
            if plotGaussian and 'gaussian' in dataHere.keys() and i1 == 0:
                plt.plot( ranks[0:max_rank], dataGaussianMean[0, i_s, :max_rank], 
                         color = 'grey', marker = 'x', 
                         markersize = 4, alpha = 1,
                         label = 'Gaussian' )
            plt.plot( ranks[0:max_rank], svd_errors_spectral[0:max_rank], color = 'black', marker = 'o', 
                     markersize = 4, alpha = 1, linewidth = 1.5,
                     label = 'Best rank $k$ via SVD' )
            plt.legend(edgecolor=(0, 0, 0, 0.9), facecolor=(1, 1, 1, 0.0), loc = 'lower left')
            plt.xlabel('Rank $k$')
            plt.ylabel('Relative 2 norm error')
            plt.ylim(minPlot, maxPlot)
            plt.xlim(ranks[0] - 10, ranks[max_rank-1] + 10 )
            plt.yscale('log')
            if titles:
                plt.title("Relative 2-norm error $p = " + pTest[i1] + "$, $s = " + str(s) + "$")
            #plt.savefig(pathPlots + '2normError_p' + pTest[i1] + '_s' + str(s) + '.png', dpi = 400, bbox_inches='tight')

            # # With error region
            plt.figure()
            max_rank = 0
            for i_rot in range(len(rotLevs)):
                dataPlotHere = dataAllR[i_rot, 0, i_s, :]
                dataPlotHere10 = dataAllR10[i_rot, 0, i_s, :]
                dataPlotHere90 = dataAllR90[i_rot, 0, i_s, :]
                max_rank = max(max_rank, np.where(dataPlotHere > 0)[0][-1])
                plt.plot( ranks[dataPlotHere > 0], dataPlotHere[dataPlotHere > 0],
                        label =  '$\Psi_{ ' + str(rotLevs[i_rot]//2) + ' }$',
                        color = colsRotLevs[i_rot],
                        marker = '+', markersize = 4 )
                plt.fill_between( ranks[dataPlotHere > 0], 
                                 dataPlotHere10[dataPlotHere > 0], dataPlotHere90[dataPlotHere > 0],
                                 color = colsRotLevs[i_rot], alpha = 0.25, linewidth = 0.0 )  
            max_rank = min(max_rank + 1, len(ranks))
            if plotSparseStack and 'ss' + p in dataHere.keys() and i_s == 0:
                plt.plot( ranks[0:max_rank], dataSparseStackMean[0, i1, :max_rank], 
                         color = colsSarseStack[i1],  
                         marker = 's', alpha = 1, markersize = 4,
                         label = 'SparseStack' )
                plt.fill_between( ranks[0:max_rank], 
                                 dataSparseStack10[0, i1, :max_rank], dataSparseStack90[0, i1, :max_rank],
                                 color = colsSarseStack[i1], alpha = 0.25, linewidth = 0.0 )
            if plotGaussian and 'gaussian' in dataHere.keys() and i1 == 0:
                plt.plot( ranks[0:max_rank], dataGaussianMean[0, i_s, :max_rank], 
                         color = 'grey', marker = 'x', 
                         markersize = 4, alpha = 1,
                         label = 'Gaussian' )
                plt.fill_between( ranks[0:max_rank], 
                                 dataGaussian10[0, i_s, :max_rank], dataGaussian90[0, i_s, :max_rank],
                                 color = 'grey', alpha = 0.25, linewidth = 0.0 )
            plt.plot( ranks[0:max_rank], svd_errors_spectral[0:max_rank], color = 'black', marker = 'o', 
                     markersize = 4, alpha = 1, linewidth = 1.5,
                     label = 'Best rank $k$ via SVD' )
            plt.legend()
            plt.xlabel('Rank $k$')
            plt.ylabel('Relative 2 norm error')
            plt.ylim(minPlot, maxPlot)
            plt.yscale('log')
            if titles:
                plt.title("Relative 2-norm error $p = " + pTest[i1] + "$, $s = " + str(s) + "$")
            #plt.savefig(pathPlots + '2normError_bars_p' + pTest[i1] + '_s' + str(s) + '.png', dpi = 400)


            # Plot for frobenius norm error
            # Without error bars
            plt.figure()
            max_rank = 0
            for i_rot in range(len(rotLevs)):
                dataPlotHere = dataAllR[i_rot, 1, i_s, :]
                max_rank = max(max_rank, np.where(dataPlotHere > 0)[0][-1])
                plt.plot( ranks[dataPlotHere > 0], dataPlotHere[dataPlotHere > 0],
                        label =  '$\Psi_{ ' + str(rotLevs[i_rot]//2) + ' }$',
                        color = colsRotLevs[i_rot],
                        marker = '+', markersize = 4 )
            max_rank = min(max_rank + 1, len(ranks))
            if plotSparseStack and 'ss' + p in dataHere.keys() and i_s == 0:
                plt.plot( ranks[0:max_rank], dataSparseStackMean[1, i1, :max_rank], 
                         color = colsSarseStack[i1],
                         marker = 's', alpha = 1, markersize = 4,
                         label = 'SparseStack' )
            if plotGaussian and 'gaussian' in dataHere.keys() and i1 == 0:
                plt.plot( ranks[0:max_rank], dataGaussianMean[1, i_s, :max_rank], 
                         color = 'grey', marker = 'x', 
                         markersize = 4, alpha = 1,
                         label = 'Gaussian' )
            plt.plot( ranks[0:max_rank], svd_errors_fro[0:max_rank], color = 'black', marker = 'o', 
                     markersize = 4, alpha = 1, linewidth = 1.5,
                     label = 'Best rank $k$ via SVD' )
            plt.legend(edgecolor=(0, 0, 0, 0.9), facecolor=(1, 1, 1, 0.0), loc = 'lower left')
            plt.xlabel('Rank $k$')
            plt.ylabel('Relative Frobenius error')
            plt.ylim(minPlot, maxPlot)
            plt.xlim(ranks[0] - 10, ranks[max_rank-1] + 10 )
            plt.yscale('log')
            if titles:
                plt.title("Relative Frobenius norm error $p = " + pTest[i1] + "$, $s = " + str(s) + "$")
            #plt.savefig(pathPlots + 'froError_p' + pTest[i1] + '_s' + str(s) + '.png', dpi = 400, bbox_inches='tight')

            # # With error region
            plt.figure()
            max_rank = 0
            for i_rot in range(len(rotLevs)):
                dataPlotHere = dataAllR[i_rot, 1, i_s, :]
                dataPlotHere10 = dataAllR10[i_rot, 1, i_s, :]
                dataPlotHere90 = dataAllR90[i_rot, 1, i_s, :]
                max_rank = max(max_rank, np.where(dataPlotHere > 0)[0][-1])
                plt.plot( ranks[dataPlotHere > 0], dataPlotHere[dataPlotHere > 0],
                        label =  '$\Psi_{ ' + str(rotLevs[i_rot]//2) + ' }$',
                        color = colsRotLevs[i_rot],
                        marker = '+', markersize = 4 )
                plt.fill_between( ranks[dataPlotHere > 0], 
                                 dataPlotHere10[dataPlotHere > 0], dataPlotHere90[dataPlotHere > 0],
                                 color = colsRotLevs[i_rot], alpha = 0.25, linewidth = 0.0 )
            max_rank = min(max_rank + 1, len(ranks)) 
            if plotSparseStack and 'ss' + p in dataHere.keys() and i_s == 0:
                plt.plot( ranks[0:max_rank], dataSparseStackMean[1, i1, :max_rank], 
                         color = colsSarseStack[i1],
                         marker = 's', alpha = 1, markersize = 4,
                         label = 'SparseStack' )
                plt.fill_between( ranks[0:max_rank], 
                                 dataSparseStack10[1, i1, :max_rank], dataSparseStack90[1, i1, :max_rank],
                                 color = colsSarseStack[i1], alpha = 0.25, linewidth = 0.0 )
            if plotGaussian and 'gaussian' in dataHere.keys() and i1 == 0:
                plt.plot( ranks[0:max_rank], dataGaussianMean[1, i_s, :max_rank], 
                         color = 'grey', marker = 'x', 
                         markersize = 4, alpha = 1,
                         label = 'Gaussian' )
                plt.fill_between( ranks[0:max_rank], 
                                 dataGaussian10[1, i1, :max_rank], dataGaussian90[1, i1, :max_rank],
                                 color = 'grey', alpha = 0.25, linewidth = 0.0 )
            plt.plot( ranks[0:max_rank], svd_errors_fro[0:max_rank], color = 'black', marker = 'o', 
                     markersize = 4, alpha = 1, linewidth = 1.5,
                     label = 'Best rank $k$ via SVD' )
            plt.legend()
            plt.xlabel('Rank $k$')
            plt.ylabel('Relative Frobenius error')
            plt.ylim(minPlot, maxPlot)
            plt.yscale('log')
            if titles:
                plt.title("Relative Frobenius norm error $p = " + pTest[i1] + "$, $s = " + str(s) + "$")
            #plt.savefig(pathPlots + 'froError_bars_p' + pTest[i1] + '_s' + str(s) + '.png', dpi = 400)


