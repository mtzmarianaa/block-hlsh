# We test the sketch and solve relative Frobenius and 2 errors
# we test this least squares set up with different sketching matrices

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
pathPlots += "Documents-MarianasMacBookPro/EPFL/Block HRHT/Figures/SketchSolve/"

import numpy as np
import matplotlib.pyplot as plt
import json
from src.block_hlsh.utils import wesAndersonColors

typeErr = 1 # 0 for 2 norm, 1 for Frobenius norm
cWA = wesAndersonColors()
sketchesToConsider = ['bhlsh', 'bd-hrht', 'sparseStack', 'gaussian'] # Which sketches we want to plot
nSketches = len(sketchesToConsider)
size = 4
p = 'p' + str(size) # Pick the number of processors to consider
# tags_sketches = [ ['rL0_s1', 'rL8_s2', 'rL16_s4'], ['s1', 's2', 's4' ], ['s1', 's2', 's4'] ] # Which exact sketching matrices to plot
# labels = [ 'bhlsh rL0 s1', 'bhlsh rL8 s2', 'bhlsh rL16 s4', 
#           'bd-hrht s1', 'bd-hrht s2', 'bd-hrht s4',
#           'ss s1', 'ss s2', 'ss s4',
#           'guassian']
# labels_empty = [ '', '', '', 
#           '', '', '',
#           '', '', '',
#           '']
tags_sketches = [ ['rL16_s4'], ['s4' ], ['s4'] ] # Which exact sketching matrices to plot
labels = [ 'bhlsh rL16 s4', 
          'bd-hrht s4',
          'ss s4',
          'guassian']
labels_empty = [ '',
          '',
          '',
          '']

# Read data
filePathIn = "./data/SketchSolve/sketchSolve_errs.json"
with open(filePathIn, 'r') as f:
    data = json.load(f)
f.close()

data['matsA'] = [0, 1, 2, 3] # Just consider the first four matrices
# One plot per test matrix (x axis of subplots) and per sketching dimension (y axis of subplots)
nTestMatrix = len(data['matsA'])
sketchDims = [1, 2, 3, 4, 5, 6, 7] # Which ones from  k_fracs = [1, 1.05, 1.1, 1.5, 2, 3, 4, 5]
nSketchDims = len(sketchDims)
# x_max_displays = [30, 6, 4, 2.2, 1.8, 1.5, 1.35, 1.35, 1.3]
x_max_displays = [12, 6, 2, 1.7, 1.5, 1.35, 1.35, 1.3]
# x_max_displays = [10, 5, 5, 5, 5, 5, 5, 5, 5]
# y_pos = [ [0, 1, 2], [3, 4, 5], [6, 7, 8], [9] ] # Positions for the errorbarsc
y_pos = [ [0], [1], [2], [3] ]
cWA_list = [ [cWA[20], cWA[21], cWA[22] ], [cWA[23], cWA[25], cWA[26] ], [cWA[10], cWA[11], cWA[12] ] ]
cWA_gauss = cWA[0]

# Data is organized as [ #exp, 2norm/fro, l ]

fig, axs = plt.subplots(nTestMatrix, nSketchDims, figsize = (20, 10))

# Plots for bhlsh, bd-hrht, sparseStack
for i0 in range(nSketches-1):
    sketch = sketchesToConsider[i0] # Pick the sketch we want to plot
    kM = list( data['tests'][sketch].keys() )
    tags_this_sketch = tags_sketches[i0] # Meta data for the sketch (rotation level and/or sparsity)
    cols_this_sketch = cWA_list[i0] # colors for the sketch
    y_pos_this_sketch = y_pos[i0]
    for i1 in range(nTestMatrix):
        nMat = kM[i1] # Pick the experiment
        dataThisSketchMatrix = data['tests'][sketch][nMat][p] # Data for this sketch and this test matrix
        for i2 in range(len(tags_this_sketch)):
            tag = tags_this_sketch[i2] # Pick the tag for this sketching matrix
            col = cols_this_sketch[i2] # Pick the color for this sketching matrix
            y = y_pos_this_sketch[i2] # Pick the y position for this sketching matrix
            errs_SketchSolve = np.array( dataThisSketchMatrix[tag] )
            errs_SketchSolve_median = np.median(errs_SketchSolve, axis = 0)
            errs_SketchSolve_low, errs_SketchSolve_high = np.percentile(errs_SketchSolve, [25, 75], axis = 0)
            for i3 in range(nSketchDims):
                center = errs_SketchSolve_median[typeErr, sketchDims[i3]]
                low = errs_SketchSolve_low[typeErr, sketchDims[i3]]
                high = errs_SketchSolve_high[typeErr, sketchDims[i3]]
                x_max_display = x_max_displays[i3]
                if center > x_max_display:
                    # Center if off-page
                    axs[i1, i3].annotate("", xy=(x_max_display, y), xytext=(x_max_display - 0.03, y),
                                arrowprops=dict(arrowstyle="-|>", color = col, lw = 2) )
                    continue
                axs[i1, i3].errorbar( center, y, xerr = [[low], [high]],
                                     fmt = 'o', color =  col, ecolor = col,
                                     elinewidth=2, capsize=4, markersize=7, zorder=3)
                if high > x_max_display:
                    # High is off-page
                    axs[i1, i3].annotate("", xy=(x_max_display, y), xytext=(x_max_display - 0.03, y),
                                arrowprops=dict(arrowstyle="-|>", color = col, lw = 2) )
                    
# Plots for Gaussian
sketch = sketchesToConsider[nSketches-1] # Pick the sketch we want to plot
kM = list( data['tests'][sketch].keys() )
y = y_pos[nSketches-1][0] # Pick the y position for this sketching matrix
for i1 in range(nTestMatrix):
    nMat = kM[i1] # Pick the experiment
    errs_SketchSolve = data['tests'][sketch][nMat][p] # Data for this sketch and this test matrix
    errs_SketchSolve_median = np.median(errs_SketchSolve, axis = 0)
    errs_SketchSolve_low, errs_SketchSolve_high = np.percentile(errs_SketchSolve, [25, 75], axis = 0)
    for i3 in range(nSketchDims):
        center = errs_SketchSolve_median[typeErr, sketchDims[i3]]
        low = errs_SketchSolve_low[typeErr, sketchDims[i3]]
        high = errs_SketchSolve_high[typeErr, sketchDims[i3]]
        x_max_display = x_max_displays[i3]
        if center > x_max_display:
            # Center if off-page
            axs[i1, i3].annotate("", xy=(x_max_display, y), xytext=(x_max_display - 0.03, y),
                        arrowprops=dict(arrowstyle="-|>", color = cWA_gauss, lw = 2) )
            continue
        axs[i1, i3].errorbar( center, y, xerr = [[low], [high]],
                            fmt = 'o', color =  cWA_gauss, ecolor = cWA_gauss,
                            elinewidth=2, capsize=4, markersize=7, zorder=3)
        if high > x_max_display:
            # High is off-page
            axs[i1, i3].annotate("", xy=(x_max_display, y), xytext=(x_max_display - 0.03, y),
                        arrowprops=dict(arrowstyle="-|>", color = cWA_gauss, lw = 2) )
                    
# Format
for i1 in range(nTestMatrix):
    for i3 in range(nSketchDims):
        x_max_display = x_max_displays[i3]
        axs[i1, i3].set_yticks( [y for ys in y_pos for y in ys] )
        if (i3 == 0):
            axs[i1, i3].set_yticklabels(labels)
        else:
            axs[i1, i3].set_yticklabels(labels_empty)
        # axs[i1, i3].set_xlim(1.00, x_max_display)
        axs[i1, i3].set_xlim(1.00, x_max_display)
        axs[i1, i3].spines[["top", "right"]].set_visible(False)

# Row titles
rowsTitles = ['Mat 1', 'Mat 2', 'Mat 3', 'Mat 4']
for ax, rowsT in zip(axs[:, 0], rowsTitles):
    ax.set_ylabel(rowsT, fontsize = 18)

# Column titles
n = data['sizesA'][0][1]
colsTitles = [ 'l = ' + str( size*round( (data['k_fracs'][i]*n)/size ) ) for i in sketchDims]
for ax, colsT in zip(axs[0, :], colsTitles):
    ax.set_title(colsT, fontsize = 18)


# Second figure: same grid of subplots but stacking the histograms of the errors
# instead of the medians with error bars

nBins = 150
hist_height = 0.8 # Height of the tallest bin, spacing between y positions is 1

fig2, axs2 = plt.subplots(nTestMatrix, nSketchDims, figsize = (20, 10))

# Histograms for bhlsh, bd-hrht, sparseStack
for i0 in range(nSketches-1):
    sketch = sketchesToConsider[i0] # Pick the sketch we want to plot
    kM = list( data['tests'][sketch].keys() )
    tags_this_sketch = tags_sketches[i0] # Meta data for the sketch (rotation level and/or sparsity)
    cols_this_sketch = cWA_list[i0] # colors for the sketch
    y_pos_this_sketch = y_pos[i0]
    for i1 in range(nTestMatrix):
        nMat = kM[i1] # Pick the experiment
        dataThisSketchMatrix = data['tests'][sketch][nMat][p] # Data for this sketch and this test matrix
        for i2 in range(len(tags_this_sketch)):
            tag = tags_this_sketch[i2] # Pick the tag for this sketching matrix
            col = cols_this_sketch[i2] # Pick the color for this sketching matrix
            y = y_pos_this_sketch[i2] # Pick the y position for this sketching matrix
            errs_SketchSolve = np.array( dataThisSketchMatrix[tag] )
            for i3 in range(nSketchDims):
                errsThisDim = errs_SketchSolve[:, typeErr, sketchDims[i3]]
                x_max_display = x_max_displays[i3]
                counts, binEdges = np.histogram( errsThisDim, bins = nBins, range = (0.0, x_max_display) )
                if counts.max() > 0:
                    heights = hist_height*counts/counts.max()
                    axs2[i1, i3].stairs( y + heights, binEdges, baseline = y, fill = True,
                                        color = col, alpha = 0.8, zorder = 3)
                if errsThisDim.max() > x_max_display:
                    # Part of the histogram is off-page
                    axs2[i1, i3].annotate("", xy=(x_max_display, y), xytext=(x_max_display - 0.03, y),
                                arrowprops=dict(arrowstyle="-|>", color = col, lw = 2) )

# Histograms for Gaussian
sketch = sketchesToConsider[nSketches-1] # Pick the sketch we want to plot
kM = list( data['tests'][sketch].keys() )
y = y_pos[nSketches-1][0] # Pick the y position for this sketching matrix
for i1 in range(nTestMatrix):
    nMat = kM[i1] # Pick the experiment
    errs_SketchSolve = np.array( data['tests'][sketch][nMat][p] ) # Data for this sketch and this test matrix
    for i3 in range(nSketchDims):
        errsThisDim = errs_SketchSolve[:, typeErr, sketchDims[i3]]
        x_max_display = x_max_displays[i3]
        counts, binEdges = np.histogram( errsThisDim, bins = nBins, range = (0.0, x_max_display) )
        if counts.max() > 0:
            heights = hist_height*counts/counts.max()
            axs2[i1, i3].stairs( y + heights, binEdges, baseline = y, fill = True,
                                color = cWA_gauss, alpha = 0.8, zorder = 3)
        if errsThisDim.max() > x_max_display:
            # Part of the histogram is off-page
            axs2[i1, i3].annotate("", xy=(x_max_display, y), xytext=(x_max_display - 0.03, y),
                        arrowprops=dict(arrowstyle="-|>", color = cWA_gauss, lw = 2) )

# Format
for i1 in range(nTestMatrix):
    for i3 in range(nSketchDims):
        x_max_display = x_max_displays[i3]
        axs2[i1, i3].set_yticks( [y for ys in y_pos for y in ys] )
        if (i3 == 0):
            axs2[i1, i3].set_yticklabels(labels)
        else:
            axs2[i1, i3].set_yticklabels(labels_empty)
        axs2[i1, i3].set_xlim(1.00, x_max_display)
        axs2[i1, i3].spines[["top", "right"]].set_visible(False)

# Row titles
for ax, rowsT in zip(axs2[:, 0], rowsTitles):
    ax.set_ylabel(rowsT, fontsize = 18)

# Column titles
for ax, colsT in zip(axs2[0, :], colsTitles):
    ax.set_title(colsT, fontsize = 18)

plt.show()
