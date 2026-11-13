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
pathPlots = "/Users/mmartine/Documents/Documents-MarianasMacBookPro/EPFL/Block HRHT/Figures/error_ratio/"

import numpy as np
import matplotlib.pyplot as plt
import json
from src.block_hlsh.utils import wesAndersonColors, darjeeling, runFile
from src.block_hlsh.hlsh import rkw_tag

# TeX fonts in every figure
plt.rcParams.update({ 'text.usetex': True, 'font.family': 'serif', 'font.serif': ['Computer Modern Roman'] })
# Faint grid lines (drawn below the data). Use ax.grid(True, **gridKw) on every axes: plt.grid() only
# acts on the current (last) axes and, without arguments, toggles the grid on / off
gridKw = dict(color = '#C9C9C9', linewidth = 0.5)

# Parameters for the plots
typeErr = 1 # 0 for 2 norm, 1 for Frobenius norm
c_D = darjeeling()
sketchesToConsider = ['bhlsh', 'rkw', 'bd-hrht', 'sparseStack', 'gaussian'] # Which sketches we want to plot (gaussian last)
rkw_s_toPlot = ['s1'] # 1D-rkw: which s to plot, one entry per nRounds factor saved in the data
ps = ['p1', 'p2', 'p4', 'p8']
# Which exact sketching matrices to plot, with their labels and colors (gaussian has none,
# 1D-rkw is filled in from the data below)
tags_sketches = { 'bhlsh': ['s1', 's4'], 'bd-hrht': ['s1', 's4'], 'sparseStack': ['s1', 's4'] }
labels_sketches = { 'bhlsh': ['1D HRHT s1', '1D HRHT s4'], 'bd-hrht': ['bd-HRHT s1', 'bd-HRHT s4'],
                    'sparseStack': ['SparseStack s1', 'SparseStack s4'] }
c_D_list = { 'bhlsh': [c_D[0][1], c_D[0][2]], 
            'bd-hrht': [ c_D[6][1], c_D[6][2] ],
            'sparseStack': [c_D[2][1], c_D[2][2]],
            'rkw' : [ c_D[1][0], c_D[1][1], c_D[1][2], c_D[1][3], c_D[1][4] ] } # Colors for the type of sketching matrices
markers_sketches = { 'bhlsh': '^', 'bd-hrht': 's', 'sparseStack': '+', 'rkw': 'd', 'gaussian': 'o' } # Marker per type of sketching matrix


# Read data for injectivity-dilation, runtimes (written by injection_dilation_test.py)
filePathInDil = runFile("./data/ErrorRatio/injectivity_dilation_orth_dhd.json")
filePathInTime = runFile("./data/ErrorRatio/time_new_orth_dhd.json")
filePathInLev = runFile("./data/ErrorRatio/leverage_scores_orth_dhd.json")

with open(filePathInDil, 'r') as f:
    dataDil = json.load(f)
f.close()
with open(filePathInTime, 'r') as f:
    dataTime = json.load(f)
f.close()
with open(filePathInLev, 'r') as f:
    dataLev = json.load(f)
f.close()

# 1D-rkw: one entry per nRounds = factor * r * log(r) saved in the data, light to dark purple
if 'rkw' in sketchesToConsider:
    if 'rkw_factors' not in dataTime:
        sketchesToConsider.remove('rkw') # Results written before 1D-rkw existed
    else:
        rkwFactors = dataTime['rkw_factors']
        tags_sketches['rkw'] = [rkw_tag(f) + '_' + sv for sv in rkw_s_toPlot for f in rkwFactors]
        labels_sketches['rkw'] = ['1D HMKW $ c = ' + str(f) + '$ ' + sv for sv in rkw_s_toPlot for f in rkwFactors]
nSketches = len(sketchesToConsider)
labels = [lab for sk in sketchesToConsider if sk != 'gaussian' for lab in labels_sketches[sk]] + ['Gaussian']
labels_empty = len(labels)*['']

matsV = dataTime['matsV']
sizesV = dataTime['sizesV']
nSizes = len(sizesV)
nLs = len(dataTime['k_fracs'])
# x axis for the size plots: whichever of m, n changes between the sizes
if len(set(mn[0] for mn in sizesV)) == 1:
    sizeName, sizeVals = 'n', [mn[1] for mn in sizesV]
else:
    sizeName, sizeVals = 'm', [mn[0] for mn in sizesV]

def pow2Str(x):
    # 2^{k} (TeX, without $) for the powers of 2 (all the matrix sizes), the plain number otherwise
    x = int(x)
    return '2^{' + str(x.bit_length() - 1) + '}' if x > 0 and x & (x - 1) == 0 else str(x)

def sizeStr(mn):
    # Matrix size m x n as $2^{a} \times 2^{b}$
    return '$' + pow2Str(mn[0]) + ' \\times ' + pow2Str(mn[1]) + '$'

def lStr(iL):
    # Sketch size l = k_frac n (TeX, with $)
    return '$l = ' + str(dataTime['k_fracs'][iL]) + '\\,n$'

# Saved figures: pathPlots + 'injDil_<what>_<setting>_kfrac<l / n>.png'
os.makedirs(pathPlots, exist_ok = True)
def kfracName(iL):
    # k_frac of the plotted sketch size l, written without dots for the file name
    return 'kfrac' + str(dataTime['k_fracs'][iL]).replace('.', '_')

def gatherExperiments(dataTests, sketch, tg, i2, p, shapeExp):
    # Stack the experiments of all the test matrices of size sizesV[i2] with p processors
    arrs = []
    for mat in matsV:
        nameMat = 'V' + str(mat) + 'm' + str(sizesV[i2][0]) + 'n' + str(sizesV[i2][1])
        try:
            here = dataTests[sketch][nameMat][p]
            if tg is not None:
                here = here[tg]
        except KeyError:
            continue # This matrix / number of processors / sketch was not run
        arrs.append(np.array(here))
    if len(arrs) == 0:
        return np.full((1,) + shapeExp, np.nan)
    return np.concatenate(arrs, axis = 0)

def tagsOf(i0):
    sk = sketchesToConsider[i0]
    return [None] if sk == 'gaussian' else tags_sketches[sk]

def styleOf(i0, i1):
    sk = sketchesToConsider[i0]
    if sk == 'gaussian':
        return 'black', 'Gaussian', markers_sketches[sk]
    return c_D_list[sk][i1], labels_sketches[sk][i1], markers_sketches[sk]

##########################################################################
##########################################################################
##########################################################################
##########################################################################
# Plot run times

# dT[sketch][tag][i2][i3] is (number of experiments, len(ls))
dT = {}
for i0 in range(nSketches):
    sketch = sketchesToConsider[i0]
    dT[sketch] = {}
    for tg in tagsOf(i0):
        dT[sketch][tg] = [ [ gatherExperiments(dataTime['tests'], sketch, tg, i2, p, (nLs,)) for p in ps ]
                           for i2 in range(nSizes) ]

# Plot size on x axis vs time on y axis for each sketching matrix (different line for a different sketching matrix)

lToPlot = -1

for pToPlot in range(len(ps)): 
    plt.figure(figsize = (9, 5)) # Wide enough for the legend outside the axes
    for i0 in range(nSketches):
        sketch = sketchesToConsider[i0]
        for i1, tg in enumerate(tagsOf(i0)):
            col, lab, mk = styleOf(i0, i1)
            dataPlot = [ dT[sketch][tg][i2][pToPlot][:, lToPlot] for i2 in range(nSizes) ]
            medianSketch = np.array([ np.median(d) for d in dataPlot ])
            p10Sketch = np.array([ np.percentile(d, 10) for d in dataPlot ])
            p90Sketch = np.array([ np.percentile(d, 90) for d in dataPlot ])
            plt.plot( sizeVals, medianSketch, color = col, marker = mk, markersize = 7, label = lab )
            plt.fill_between(sizeVals, p10Sketch, p90Sketch, color = col, alpha = 0.2, linewidth = 0)

    plt.legend(loc = "center left", bbox_to_anchor = (1.02, 0.5), fontsize = 9)
    plt.xscale('log', base = 2)
    plt.xticks(sizeVals, ['$' + pow2Str(v) + '$' for v in sizeVals])
    plt.xlabel('$' + sizeName + '$')
    plt.ylabel('sketching time (s)')
    plt.title('Run time of sketching a $m \\times n$ matrix with $p = ' + ps[pToPlot][1:] + '$, ' + lStr(lToPlot))
    plt.grid(True, **gridKw)
    plt.savefig(pathPlots + 'injDil_time_vs_' + sizeName + '_' + ps[pToPlot] + '_' + kfracName(lToPlot) + '.png',
                dpi = 400, bbox_inches = 'tight')
    # Same figure with the run times in log scale
    plt.yscale('log')
    plt.savefig(pathPlots + 'injDil_time_vs_' + sizeName + '_' + ps[pToPlot] + '_' + kfracName(lToPlot) + '_logy.png',
                dpi = 400, bbox_inches = 'tight')

# Plot p on x axis vs time on y axis for each sketching matrix (different line for a different sketching matrix).
# One (1, len(kfracsTimeGrid)) grid per matrix size, one panel per sketch size l = k_frac n, one legend on the left

ps_n = [int(p[1:]) for p in ps]
kfracsTimeGrid = [1.5, 2, 4] # k_frac of the sketch sizes l = k_frac n of the panels (must be in dataTime['k_fracs'])
iLsTimeGrid = [dataTime['k_fracs'].index(kf) for kf in kfracsTimeGrid]

for i2 in range(nSizes):
    fig, axs = plt.subplots(1, len(iLsTimeGrid), squeeze = False, sharey = True, layout = 'constrained',
                            figsize = (5*len(iLsTimeGrid), 4.5))
    for iP, iL in enumerate(iLsTimeGrid):
        ax = axs[0, iP]
        for i0 in range(nSketches):
            sketch = sketchesToConsider[i0]
            for i1, tg in enumerate(tagsOf(i0)):
                col, lab, mk = styleOf(i0, i1)
                dataPlot = [ dT[sketch][tg][i2][i3][:, iL] for i3 in range(len(ps)) ]
                medianSketch = np.array([ np.median(d) for d in dataPlot ])
                p10Sketch = np.array([ np.percentile(d, 10) for d in dataPlot ])
                p90Sketch = np.array([ np.percentile(d, 90) for d in dataPlot ])
                ax.plot( ps_n, medianSketch, color = col, marker = mk, markersize = 7, label = lab )
                ax.fill_between( ps_n, p10Sketch, p90Sketch, color = col, alpha = 0.2, linewidth = 0)
        ax.set_xscale('log', base = 2)
        ax.set_xticks(ps_n, [str(p) for p in ps_n])
        ax.set_yscale('log')
        ax.set_xlabel('$p$')
        ax.set_title(lStr(iL))
        ax.grid(True, **gridKw)
    axs[0, 0].set_ylabel('sketching time (s)')
    handles, labs = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labs, loc = 'outside right center', ncol = 1, fontsize = 9)
    fig.suptitle('Run time of sketching a ' + sizeStr(sizesV[i2]) + ' matrix', fontsize = 16)
    fig.savefig(pathPlots + 'injDil_time_vs_p_m' + str(sizesV[i2][0]) + '_n' + str(sizesV[i2][1]) + '_grid_logy.png',
                dpi = 400, bbox_inches = 'tight')
    plt.close(fig)


##########################################################################
# Strong and weak scaling (one figure of each per k_frac)

def pctFinite(d, q):
    # Percentile(s) of the finite run times (nan if this sketch / size / p was not run)
    d = d[np.isfinite(d)]
    return np.percentile(d, q) if d.size > 0 else np.nan

def scalingFigure(nCols):
    # Row 1 times / speedups, row 2 parallel efficiencies, one column per size or weak scaling chain
    return plt.subplots(2, nCols, squeeze = False, layout = 'constrained', figsize = (4.2*nCols + 2.5, 8))

def scalingLegend(fig, axs):
    handles, labs = axs[0, 0].get_legend_handles_labels()
    handles1, labs1 = axs[1, 0].get_legend_handles_labels()
    handles, labs = handles + handles1, labs + labs1
    fig.legend(handles, labs, loc = 'outside right center', fontsize = 9)

# Strong scaling: fixed m x n, increasing p. Speedup T(p0)/T(p) and efficiency p0 T(p0)/(p T(p)),
# p0 = smallest number of processors in ps (ideal: p/p0 and 1)
for iL in range(nLs):
    fig, axs = scalingFigure(nSizes)
    for i2 in range(nSizes):
        for i0 in range(nSketches):
            sketch = sketchesToConsider[i0]
            for i1, tg in enumerate(tagsOf(i0)):
                col, lab, mk = styleOf(i0, i1)
                medT = np.array([ pctFinite(dT[sketch][tg][i2][i3][:, iL], 50) for i3 in range(len(ps)) ])
                speedup = medT[0]/medT
                axs[0, i2].plot(ps_n, speedup, color = col, marker = mk, markersize = 5, label = lab)
                axs[1, i2].plot(ps_n, speedup*ps_n[0]/np.array(ps_n), color = col, marker = mk, markersize = 5)
        axs[0, i2].plot(ps_n, np.array(ps_n)/ps_n[0], 'k--', linewidth = 1, label = 'ideal')
        axs[1, i2].axhline(1, color = 'k', linestyle = '--', linewidth = 1)
        axs[0, i2].set_xscale('log', base = 2)
        axs[0, i2].set_yscale('log', base = 2)
        axs[1, i2].set_xscale('log', base = 2)
        for ax in axs[:, i2]:
            ax.set_xticks(ps_n, [str(p) for p in ps_n])
            ax.set_xlabel('$p$')
        axs[0, i2].set_title(sizeStr(sizesV[i2]))
        for ax in axs[:, i2]:
            ax.grid(True, **gridKw)
    axs[0, 0].set_ylabel('speedup $T(' + str(ps_n[0]) + ')/T(p)$')
    axs[1, 0].set_ylabel('parallel efficiency')
    scalingLegend(fig, axs)
    fig.suptitle('Strong scaling, ' + lStr(iL), fontsize = 16)
    fig.savefig(pathPlots + 'injDil_strongScaling_' + kfracName(iL) + '.png', dpi = 400, bbox_inches = 'tight')
    plt.close(fig)

# Weak scaling: fixed rows per processor m/p (and n), m and p grow together. Every chain of
# (size, p) with m/p in weakMPerP, the same n and at least 2 points is a column. Run time and efficiency
# T(first point)/T(p) (ideal: constant time, efficiency 1)
weakMPerP = [2**15] # Rows per processor of the weak scaling chains to plot
chains = {}
for i2 in range(nSizes):
    for i3, p in enumerate(ps_n):
        if sizesV[i2][0] % p == 0:
            chains.setdefault((sizesV[i2][0]//p, sizesV[i2][1]), []).append((p, i2, i3))
chains = { key: sorted(ch) for key, ch in sorted(chains.items(), reverse = True)
           if len(ch) > 1 and key[0] in weakMPerP }

if len(chains) > 0:
    for iL in range(nLs):
        fig, axs = scalingFigure(len(chains))
        for iC, ((mLoc, nLoc), ch) in enumerate(chains.items()):
            pCh = [c[0] for c in ch]
            for i0 in range(nSketches):
                sketch = sketchesToConsider[i0]
                for i1, tg in enumerate(tagsOf(i0)):
                    col, lab, mk = styleOf(i0, i1)
                    dCh = [ dT[sketch][tg][i2][i3][:, iL] for (_, i2, i3) in ch ]
                    medT = np.array([ pctFinite(d, 50) for d in dCh ])
                    p25T = np.array([ pctFinite(d, 25) for d in dCh ])
                    p75T = np.array([ pctFinite(d, 75) for d in dCh ])
                    axs[0, iC].plot(pCh, medT, color = col, marker = mk, markersize = 5, label = lab)
                    axs[0, iC].fill_between(pCh, p25T, p75T, color = col, alpha = 0.2, linewidth = 0)
                    axs[1, iC].plot(pCh, medT[0]/medT, color = col, marker = mk, markersize = 5)
            axs[1, iC].axhline(1, color = 'k', linestyle = '--', linewidth = 1, label = 'ideal')
            axs[0, iC].set_yscale('log')
            for ax in axs[:, iC]:
                ax.set_xscale('log', base = 2)
                # Tick labels: p and the matrix rows m = p * (m/p)
                ax.set_xticks(pCh, ['$' + str(p) + '$\n$m = ' + pow2Str(p*mLoc) + '$' for p in pCh])
                ax.set_xlabel('$p$')
            axs[0, iC].set_title('$m/p = ' + pow2Str(mLoc) + '$, $n = ' + pow2Str(nLoc) + '$')
            for ax in axs[:, iC]:
                ax.grid(True, **gridKw)
        axs[0, 0].set_ylabel('sketching time (s)')
        axs[1, 0].set_ylabel('weak scaling efficiency')
        scalingLegend(fig, axs)
        fig.suptitle('Weak scaling, ' + lStr(iL), fontsize = 16)
        fig.savefig(pathPlots + 'injDil_weakScaling_' + kfracName(iL) + '.png', dpi = 400, bbox_inches = 'tight')
        plt.close(fig)



##########################################################################
##########################################################################
##########################################################################
##########################################################################
# Dilation and injection parameters (histograms)

# First format the data: dDil[sketch][tag][i2][i3] is (number of experiments, 2, len(ls))
dDil = {}
for i0 in range(nSketches):
    sketch = sketchesToConsider[i0]
    dDil[sketch] = {}
    for tg in tagsOf(i0):
        dDil[sketch][tg] = [ [ gatherExperiments(dataDil['tests'], sketch, tg, i2, p, (2, nLs)) for p in ps ]
                             for i2 in range(nSizes) ]

# Now we plot

nBins = 150
hist_height = 0.8
histScaleQ = 90 # Percentile of the histogram peaks used as the common height scale (100: the tallest bin)
# One row of histograms per sketching matrix, gaussian last
y_pos = []
y = 0
for i0 in range(nSketches):
    y_pos.append(list(range(y, y + len(tagsOf(i0)))))
    y += len(tagsOf(i0))
# x limits of the injection / dilation panels. None: chosen per k_frac from the data (the singular values
# move with l). Set e.g. limsInjFixed = (0, 0.15), limsDilFixed = (1.7, 2.5) to use the same limits for every k_frac
limsInjFixed = None
limsDilFixed = None
# Limits for specific k_fracs (override the two above): k_frac: (injection limits, dilation limits)
limsByKfrac = { 1.5: ((0.15, 0.25), (1.7, 1.9)),
                2:   ((0.25, 0.35), (1.65, 1.85)),
                4:   ((0.45, 0.55), (1.45, 1.65)) }
def autoLims(iCol, iL):
    # 1st to 99th percentile of all the sketches, sizes and p for this l, padded by 10%; injection starts at 0
    # (an injection of 0 means the sketch lost rank). Values beyond the limits get an arrow at the edge.
    vals = np.concatenate([ dDil[sk][tg][i2][i3][:, iCol, iL] for sk in dDil for tg in dDil[sk]
                            for i2 in range(nSizes) for i3 in range(len(ps)) ])
    vals = vals[np.isfinite(vals)]
    lo, hi = np.percentile(vals, [1, 99])
    pad = 0.1*(hi - lo)
    return (0.0 if iCol == 0 else lo - pad, hi + pad)
inchPerHist = 0.32 # Height (inches) of each histogram row in the saved figure
histWidth = 13     # Width (inches) of the saved figure

def histFigure(panels, rowsTitles, iL, limsInj, limsDil, title, fileName):
    # One row per panel (i2, i3) = (size index, p index), column 1 for injection, column 2 for dilation.
    # The height grows with the number of histograms per panel (inchPerHist each) so that histograms
    # and y labels don't overlap
    nRows = len(panels)
    fig, axs = plt.subplots(nRows, 2, squeeze = False, layout = 'constrained',
                            figsize = (histWidth, nRows*(inchPerHist*len(labels) + 0.9)))
    # Fraction of the experiments in every bin. All the histograms of a column (injection or
    # dilation, every sketch and row) share one height scale, so their heights are comparable.
    # The scale is the histScaleQ percentile of the histogram peaks (not the max, so the spikes of
    # a few sketches don't flatten all the others); taller bars are clipped at the full row height
    hists = []
    for i0 in range(nSketches):
        sketch = sketchesToConsider[i0]
        for i1, tg in enumerate(tagsOf(i0)):
            for iR, (i2, i3) in enumerate(panels):
                for iCol, lims in ((0, limsInj), (1, limsDil)):
                    vHere = dDil[sketch][tg][i2][i3][:, iCol, iL]
                    vHere = vHere[np.isfinite(vHere)]
                    counts, binEdges = np.histogram(vHere, bins = nBins, range = lims)
                    frac = counts / max(vHere.size, 1)
                    hists.append((i0, i1, iR, iCol, frac, binEdges,
                                  vHere.size > 0 and vHere.min() < lims[0], vHere.size > 0 and vHere.max() > lims[1]))
    fracMax = [ max(np.percentile([h[4].max() for h in hists if h[3] == iCol], histScaleQ), 1e-300)
                for iCol in (0, 1) ]
    for (i0, i1, iR, iCol, frac, binEdges, offLeft, offRight) in hists:
        col, _, _ = styleOf(i0, i1)
        y = y_pos[i0][i1]
        lims = limsInj if iCol == 0 else limsDil
        if frac.max() > 0:
            axs[iR, iCol].stairs( y + hist_height * np.minimum(frac / fracMax[iCol], 1), binEdges, baseline = y, fill = True,
                                  color = col, alpha = 0.8, zorder = 3 )
        # Part of the histogram is off-page: arrow at that edge
        if offRight:
            axs[iR, iCol].annotate("", xy = (lims[1], y), xytext=(lims[1] - 0.04*(lims[1] - lims[0]), y),
                                   arrowprops=dict(arrowstyle="-|>", color = col, lw = 1.75) )
        if offLeft:
            axs[iR, iCol].annotate("", xy = (lims[0], y), xytext=(lims[0] + 0.04*(lims[1] - lims[0]), y),
                                   arrowprops=dict(arrowstyle="-|>", color = col, lw = 1.75) )

    # Format
    for iR in range(nRows):
        axs[iR, 0].set_yticks( [y for ys in y_pos for y in ys] )
        axs[iR, 0].set_yticklabels(labels)
        axs[iR, 1].set_yticks( [y for ys in y_pos for y in ys] )
        axs[iR, 1].set_yticklabels(labels_empty)
        axs[iR, 0].set_xlim(limsInj)
        axs[iR, 0].spines[["top", "right"]].set_visible(False)
        axs[iR, 1].set_xlim(limsDil)
        axs[iR, 1].spines[["top", "right"]].set_visible(False)
        axs[iR, 0].grid(True, **gridKw)
        axs[iR, 1].grid(True, **gridKw)

    # Row titles
    for ax, rowsT in zip(axs[:, 0], rowsTitles):
        ax.set_ylabel(rowsT, fontsize = 14, labelpad = 10)

    # Column titles
    colsTitles = ['Injection', 'Dilation']
    for ax, colsT in zip(axs[0, :], colsTitles):
        ax.set_title(colsT, fontsize = 18)

    # Overall title of all subfigures
    fig.suptitle(title, fontsize = 16)
    fig.savefig(pathPlots + fileName, dpi = 400, bbox_inches = 'tight')
    #plt.close(fig) # Many large figures, free each one once saved

# Matrix size of the histograms with one row per number of processors
histSizeByP = [2**17, 2**9]
i2ByP = [i2 for i2 in range(nSizes) if list(sizesV[i2]) == histSizeByP]

for lToPlot in range(nLs):
    limsInj = limsInjFixed if limsInjFixed is not None else autoLims(0, lToPlot)
    limsDil = limsDilFixed if limsDilFixed is not None else autoLims(1, lToPlot)
    if dataTime['k_fracs'][lToPlot] in limsByKfrac:
        limsInj, limsDil = limsByKfrac[dataTime['k_fracs'][lToPlot]]
    # One figure per p and l = k_frac * n, one row per matrix size
    for pToPlot in range(len(ps)):
        histFigure([ (i2, pToPlot) for i2 in range(nSizes) ], [sizeStr(mn) for mn in sizesV], lToPlot,
                   limsInj, limsDil,
                   'Injection and dilation for $p = ' + ps[pToPlot][1:] + '$, ' + lStr(lToPlot),
                   'injDil_hist_' + ps[pToPlot] + '_' + kfracName(lToPlot) + '.png')
    # One figure per l = k_frac * n for the histSizeByP matrices, one row per p
    if len(i2ByP) > 0:
        histFigure([ (i2ByP[0], i3) for i3 in range(len(ps)) ], ['$p = ' + p[1:] + '$' for p in ps], lToPlot,
                   limsInj, limsDil,
                   'Injection and dilation for ' + sizeStr(histSizeByP) + ' matrices, ' + lStr(lToPlot),
                   'injDil_histByP_m' + str(histSizeByP[0]) + '_n' + str(histSizeByP[1]) + '_'
                   + kfracName(lToPlot) + '.png')
