# We plot the empirical injectivity and dilation of various random sketching matrices
# Given an orthogonal matrix V \in \R^{m \times n} we compute its sketch \Omega V
# then we get the sketched matrix's lowest and highest singular values. For different
# values of n we plot these values. We plot the run time of sketching these tall and
# skinny matrices: for different values of n we plot the sketching run time. We plot the
# leverage scores of the different matrices before sketching and after sketching
# for each different value of n. The sketching size is set to 1.5*n

#### PLOTTING SCRIPT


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
pathPlots += "Documents-MarianasMacBookPro/EPFL/Block HRHT/Figures/error_ratio/"

import numpy as np
import matplotlib.pyplot as plt
import json
from src.block_hlsh.utils import wesAndersonColors

# Parameters for the plots
typeErr = 1 # 0 for 2 norm, 1 for Frobenius norm
cWA = wesAndersonColors()
sketchesToConsider = ['bhlsh', 'bd-hrht', 'sparseStack', 'gaussian'] # Which sketches we want to plot
nSketches = len(sketchesToConsider)
nExp = 10
ps = ['p1', 'p2', 'p4', 'p8']
tags_sketches = [ ['rL0_s1', 'rL8_s1', 'rL16_s4'], 
                 ['s1', 's4' ], 
                 ['s1', 's4'] ] # Which exact sketching matrices to plot
labels = [ 'bhlsh rL0 s1', 'bhlsh rL8 s1', 'bhlsh rL16 s4', 
          'bd-hrht s1', 'bd-hrht s4',
          'ss s1', 'ss s4',
          'guassian']
labels_sketches = [ ['bhlsh rL0 s1', 'bhlsh rL8 s1', 'bhlsh rL16 s4'], 
          ['bd-hrht s1', 'bd-hrht s4'],
          ['ss s1', 'ss s4']]
labels_empty = [ '', '', '', 
          '', '',
          '', '',
          '']
cWA_list = [ [cWA[20], cWA[21], cWA[22] ], 
            [cWA[23], cWA[25], cWA[26] ], 
            [cWA[10], cWA[11], cWA[12] ] ] # List of colors for the type of sketching matrices


# Read data for injectivity-dilation, runtimes
filePathInDil = "./data/ErrorRatio/injectivity_dilation_orth.json"
filePathInTime = "./data/ErrorRatio/time_new_orth.json"
filePathInLev = "./data/ErrorRatio/leverage_scores_orth.json"

with open(filePathInDil, 'r') as f:
    dataDil = json.load(f)
f.close()
with open(filePathInTime, 'r') as f:
    dataTime = json.load(f)
f.close()
with open(filePathInLev, 'r') as f:
    dataLev = json.load(f)
f.close()

nTestMatrix = len(dataTime['matsV'])
nSizes = len(dataTime['sizesV'])
m = dataTime['sizesV'][0][0]
n = [ dataTime['sizesV'][i][1] for i in range(nSizes) ]
ls = [ 8 * round( (dataTime['k_fracs'][i]*dataTime['sizesV'][i][0])/8) for i in range(nSizes) ]

##########################################################################
##########################################################################
##########################################################################
##########################################################################
# Plot run times

dT = {}
for i0 in range(nSketches ):
    if sketchesToConsider[i0] == 'gaussian':
        dT[ sketchesToConsider[i0] ] = {}
        for i2 in range(nSizes):
            dT[ sketchesToConsider[i0] ]['n' + str(n[i2])] = np.zeros((nExp * nTestMatrix, len(ps), nSizes))
    else:
        dT[ sketchesToConsider[i0] ] = {}
        for i1 in range(len(tags_sketches[i0])):
            dT[ sketchesToConsider[i0] ][ tags_sketches[i0][i1] ] = {}
            for i2 in range( nSizes ):
                dT[ sketchesToConsider[i0] ][ tags_sketches[i0][i1] ]['n' + str(n[i2])] = np.zeros((nExp * nTestMatrix, len(ps), nSizes))


for i0 in range(nSketches):
    sketch = sketchesToConsider[i0]
    if sketch == 'gaussian':
        # Do something different since we don't have tags_sketches
        for i1 in range(nTestMatrix):
            for i2 in range(nSizes):
                nameMat = 'V' + str( dataTime['matsV'][i2] ) + 'm' + str(m) + 'n' + str(n[i2])
                for i3 in range(len(ps)):
                    p = ps[i3]
                    dT[sketch]['n' + str(n[i2])][ i1*nExp:(i1 + 1)*nExp, i3, :] = np.array( dataTime['tests'][sketch][nameMat][p] )
    else:
        for i1 in range(nTestMatrix):
            for i2 in range(nSizes):
                nameMat = 'V' + str( dataTime['matsV'][i2] ) + 'm' + str(m) + 'n' + str(n[i2])
                for i3 in range(len(ps)):
                    p = ps[i3]
                    for i4 in range(len(tags_sketches[i0])):
                        tg = tags_sketches[i0][i4]
                        dT[sketch][tg]['n' + str(n[i2])][ i1*nExp:(i1 + 1)*nExp, i3, :] = np.array( dataTime['tests'][sketch][nameMat][p][tg] )

# Plot n on x axis vs time on y axis for each sketching matrix (different line for a different sketching matrix)

lToPlot = -1

psToPlot = [0, 1, 2, 3]

for pToPlot in psToPlot: 
    plt.figure()
    for i0 in range(nSketches):
        sketch = sketchesToConsider[i0]
        if sketch == 'gaussian':
            # We don't have tags_sketches
            dataPlot = np.zeros((nExp * nTestMatrix, nSizes))
            for i2 in range(nSizes):
                dataPlot[ :, i2 ] = dT[sketch]['n' + str(n[i2])][:, pToPlot, lToPlot]
            medianSketch = np.median(dataPlot, axis = 0)
            p25Sketch = np.percentile(dataPlot, 25, axis = 0)
            p75Sketch = np.percentile(dataPlot, 75, axis = 0)
            plt.plot( n, medianSketch, color = 'black', marker = 'o', markersize = 7, label = 'gaussian' )
            plt.fill_between(n, p25Sketch, p75Sketch, color = 'black', alpha = 0.2, linewidth = 0)
        else:
            for i1 in range(len(tags_sketches[i0])):
                tg = tags_sketches[i0][i1]
                dataPlot = np.zeros((nExp * nTestMatrix, nSizes))
                for i2 in range(nSizes):
                    dataPlot[ :, i2 ] = dT[sketch][tg]['n' + str(n[i2])][:, pToPlot, lToPlot]
                medianSketch = np.median(dataPlot, axis = 0)
                p25Sketch = np.percentile(dataPlot, 25, axis = 0)
                p75Sketch = np.percentile(dataPlot, 75, axis = 0)
                plt.plot( n, medianSketch, color = cWA_list[i0][i1], marker = 'o', markersize = 7, label = labels_sketches[i0][i1] )
                plt.fill_between(n, p25Sketch, p75Sketch, color = cWA_list[i0][i1], alpha = 0.2, linewidth = 0)

    plt.legend()
    plt.xlabel('n')
    plt.ylabel('sketching time (s)')
    plt.ylim([0, 2.5])
    plt.title('Run time of sketching a ' + str(m) + ' x n matrix with p = ' + str(ps[pToPlot][1]))

# Plot p on x axis vs time on y axis for each sketching matrix (different line for a different sketching matrix)

lToPlot = -1
nsToPlot = [0, 1, 2, 3]

for i2 in nsToPlot:
    nHere = n[i2]
    nLab = 'n' + str(n[i2])
    plt.figure()
    for i0 in range(nSketches):
        sketch = sketchesToConsider[i0]
        if sketch == 'gaussian':
            dataPlot = dT[ sketchesToConsider[i0] ][nLab][:, :, lToPlot]
            medianSketch = np.median( dataPlot, axis = 0 )
            p25Sketch = np.percentile(dataPlot, 25, axis = 0)
            p75Sketch = np.percentile(dataPlot, 75, axis = 0)
            plt.plot( [int(p[1]) for p in ps], medianSketch, color = 'black', marker = 'o', markersize = 7, label = 'gaussian' )
            plt.fill_between( [int(p[1]) for p in ps], p25Sketch, p75Sketch, color = 'black', alpha = 0.2, linewidth = 0)
        else:
            for i1 in range(len(tags_sketches[i0])):
                tg = tags_sketches[i0][i1]
                dataPlot = dT[ sketchesToConsider[i0] ][ tags_sketches[i0][i1] ][nLab][:, :, lToPlot]
                medianSketch = np.median( dataPlot, axis = 0 )
                p25Sketch = np.percentile(dataPlot, 25, axis = 0)
                p75Sketch = np.percentile(dataPlot, 75, axis = 0)
                plt.plot( [int(p[1]) for p in ps], medianSketch, color = cWA_list[i0][i1], marker = 'o', markersize = 7, label = labels_sketches[i0][i1] )
                plt.fill_between([int(p[1]) for p in ps], p25Sketch, p75Sketch, color = cWA_list[i0][i1], alpha = 0.2, linewidth = 0)
    plt.legend()
    plt.xlabel('p')
    plt.ylabel('sketching time (s)')
    plt.ylim([0, 2.5])
    plt.title('Run time of sketching a ' + str(m) + ' x n matrix with n = ' + str(nHere))



##########################################################################
##########################################################################
##########################################################################
##########################################################################
# Dilation and injection parameters (histograms)

# First format the data

dDil = {}
for i0 in range(nSketches ):
    if sketchesToConsider[i0] == 'gaussian':
        dDil[ sketchesToConsider[i0] ] = {}
        for i2 in range(nSizes):
            dDil[ sketchesToConsider[i0] ]['n' + str(n[i2])] = np.zeros((nExp * nTestMatrix, 2, len(ps), nSizes))
    else:
        dDil[ sketchesToConsider[i0] ] = {}
        for i1 in range(len(tags_sketches[i0])):
            dDil[ sketchesToConsider[i0] ][ tags_sketches[i0][i1] ] = {}
            for i2 in range( nSizes ):
                dDil[ sketchesToConsider[i0] ][ tags_sketches[i0][i1] ]['n' + str(n[i2])] = np.zeros((nExp * nTestMatrix, 2, len(ps), nSizes))


for i0 in range(nSketches):
    sketch = sketchesToConsider[i0]
    if sketch == 'gaussian':
        # Do something different since we don't have tags_sketches
        for i1 in range(nTestMatrix):
            for i2 in range(nSizes):
                nameMat = 'V' + str( dataDil['matsV'][i2] ) + 'm' + str(m) + 'n' + str(n[i2])
                for i3 in range(len(ps)):
                    p = ps[i3]
                    dDil[sketch]['n' + str(n[i2])][ i1*nExp:(i1 + 1)*nExp, :, i3, :] = np.array( dataDil['tests'][sketch][nameMat][p] )
    else:
        for i1 in range(nTestMatrix):
            for i2 in range(nSizes):
                nameMat = 'V' + str( dataDil['matsV'][i2] ) + 'm' + str(m) + 'n' + str(n[i2])
                for i3 in range(len(ps)):
                    p = ps[i3]
                    for i4 in range(len(tags_sketches[i0])):
                        tg = tags_sketches[i0][i4]
                        dDil[sketch][tg]['n' + str(n[i2])][ i1*nExp:(i1 + 1)*nExp, :, i3, :] = np.array( dataDil['tests'][sketch][nameMat][p][tg] )

# Now we plot

psToPlot = [0, 1, 2, 3]
pToPlot = 0
nBins = 50
hist_height = 0.8
lToPlot = 1 # Which l to plot
# y_pos = [ [0, 1, 2], [3, 4, 5], [6, 7, 8], [9] ]
y_pos = [ [0, 1, 2], [3, 4], [5, 6], [7] ]
limsDil = (1.7, 2.5)
limsInj = (0, 0.3)

for pToPlot in psToPlot:
    fig, axs = plt.subplots(nSizes, 2) # rows for different sizes of n, column 1 for injection, column 2 for dilation
    p = ps[pToPlot]
    for i0 in range(nSketches):
        sketch = sketchesToConsider[i0]
        if sketch == 'gaussian':
            y = y_pos[i0][0]
            for i2 in range(nSizes):
                injHere = dDil[sketch]['n' + str(n[i2])][:, 0, pToPlot, lToPlot]
                injCounts, injBinEdges = np.histogram(injHere, bins = nBins, range = limsInj)
                dilHere = dDil[sketch]['n' + str(n[i2])][:, 1, pToPlot, lToPlot]
                dilCounts, dilBinEdges = np.histogram(dilHere, bins = nBins, range = limsDil)
                if injCounts.max() > 0:
                    heights = hist_height * injCounts / injCounts.max()
                    axs[i2, 0].stairs( y + heights, injBinEdges, baseline = y, fill = True,
                                    color = 'black', alpha = 0.8, zorder = 3 )
                if dilCounts.max() > 0:
                    heights = hist_height * dilCounts / dilCounts.max()
                    axs[i2, 1].stairs( y + heights, dilBinEdges, baseline = y, fill = True,
                                    color = 'black', alpha = 0.8, zorder = 3 )
                if dilHere.max() > limsDil[1]:
                    # Part of the histogram for dilation is off-page
                    axs[i2, 1].annotate("", xy = (limsDil[1], y), xytext=(limsDil[1] - 0.03, y),
                                    arrowprops=dict(arrowstyle="-|>", color = 'black', lw = 2) )
        else:
            for i1 in range(len(tags_sketches[i0])):
                y = y_pos[i0][i1]
                for i2 in range(nSizes):
                    injHere = dDil[sketch][ tags_sketches[i0][i1] ]['n' + str(n[i2])][:, 0, pToPlot, lToPlot]
                    injCounts, injBinEdges = np.histogram(injHere, bins = nBins, range = limsInj)
                    dilHere = dDil[sketch][ tags_sketches[i0][i1] ]['n' + str(n[i2])][:, 1, pToPlot, lToPlot]
                    dilCounts, dilBinEdges = np.histogram(dilHere, bins = nBins, range = limsDil)
                    if injCounts.max() > 0:
                        heights = hist_height * injCounts / injCounts.max()
                        axs[i2, 0].stairs( y + heights, injBinEdges, baseline = y, fill = True,
                                        color = cWA_list[i0][i1], alpha = 0.8, zorder = 3 )
                    if dilCounts.max() > 0:
                        heights = hist_height * dilCounts / dilCounts.max()
                        axs[i2, 1].stairs( y + heights, dilBinEdges, baseline = y, fill = True,
                                        color = cWA_list[i0][i1], alpha = 0.8, zorder = 3 )
                    # if dilHere.max() > limsDil[1]:
                    #     # Part of the histogram for dilation is off-page
                    #     axs[i2, 1].annotate("", xy = (limsDil[1], y), xytext=(limsDil[1] - 0.03, y),
                    #                     arrowprops=dict(arrowstyle="-|>", color = cWA_list[i0][i1], lw = 2) )

    # Format
    for i2 in range(nSizes):
        axs[i2, 0].set_yticks( [y for ys in y_pos for y in ys] )
        axs[i2, 0].set_yticklabels(labels)
        axs[i2, 1].set_yticklabels(labels_empty)
        axs[i2, 0].set_xlim(limsInj)
        axs[i2, 0].spines[["top", "right"]].set_visible(False)
        axs[i2, 1].set_yticks( [y for ys in y_pos for y in ys] )
        axs[i2, 1].set_xlim(limsDil)
        axs[i2, 1].spines[["top", "right"]].set_visible(False)

    # Row titles
    rowsTitles = ['n = ' + str(ni) for ni in n]
    for ax, rowsT in zip(axs[:, 0], rowsTitles):
        ax.set_ylabel(rowsT, fontsize = 18)

    # Column titles
    colsTitles = ['Injection', 'Dilation']
    for ax, colsT in zip(axs[0, :], colsTitles):
        ax.set_title(colsT, fontsize = 18)
    
    # Overall title of all subfigures
    fig.suptitle('Injection and dilation for p = ' + ps[pToPlot][1])

