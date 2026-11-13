# We plot the sketch and solve residuals norm(A @ x_sketch - b) (or their ratio to the optimal
# residual norm(A @ x_exact - b)) for the least squares problems of sketchsolve_test.py,
# for different sketching matrices, sketch dimensions l and numbers of processors p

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
from math import log
import matplotlib.pyplot as plt
import json
import warnings
from src.block_hlsh.utils import darjeeling, runFile
from src.block_hlsh.hlsh import rkw_tag, RKW_FACTORS

# TeX fonts in every figure (as in injection_dilation_plot.py)
plt.rcParams.update({ 'text.usetex': True, 'font.family': 'serif', 'font.serif': ['Computer Modern Roman'] })
# Faint grid lines (drawn below the data), use ax.grid(True, **gridKw)
gridKw = dict(color = '#C9C9C9', linewidth = 0.75)
os.makedirs(pathPlots, exist_ok = True)


####### PARAMETERS

# Test matrices (A and rhs) to plot, as saved by sketchsolve_test.py ({m} x {n} from data['sizesA'])
matKeyFormats = ['A17m{m}n{n}b-1', 'V1m{m}n{n}b-1', 'V1m{m}n{n}b3', 'V0m{m}n{n}b-2']
matTitles = ['Gaussian $A$, $b = Ax_{*} + e_{6}$',
             'Mixed rows of identity A, $b = Ax_{*} + e_{6}$',
             'Mixed rows of identity A, $b = e_6$',
             'Identity and block of zeros A, $b = Ax_{*} + e_{m}$']
ps = ['p1', 'p2', 'p4', 'p8', 'p16', 'p32', 'p64'] # Those that were not run are skipped
plotAbsRes = True # Residual vs l figures. True: residual norm(A @ x_sketch - b), False: ratio to the optimal residual
pctBand = [10, 90] # Percentiles of the experiments shown as bands / error bars
ylims = [ [5*1e-7, 1e-3], [5*1e-7, 1e-3], [1, 1e2], [5*1e-7, 1e-4] ]

# Error bar and histogram grids (residual ratios): one row per test matrix, one column per sketch dimension
pGrid = 'p4'                       # Number of processors
sketchDims = [1, 2, 3, 4, 5, 6, 7] # Indices into data['k_fracs']
x_max_displays = None # Right x limit of each column (larger values get an arrow), e.g. [12, 6, 2, 1.7, 1.5, 1.35, 1.35].
                      # None: from the data
nBins = 150
hist_height = 0.8 # Height of the tallest bin, spacing between y positions is 1


####### READ DATA

filePathIn = runFile("./data/SketchSolve/sketchSolve_errs.json")
with open(filePathIn, 'r') as f:
    data = json.load(f)

nRes = data['sizesA'][0][1]
matKeys = [f.format(m = data['sizesA'][0][0], n = nRes) for f in matKeyFormats]
# Only the sketch dimensions that were run (n = 512 has 3: 512, 576, 640)
sketchDims = [iL for iL in sketchDims if iL < len(data['k_fracs'])]
# Sketch dimensions that were not run are NaN: medians / percentiles over them warn
warnings.filterwarnings('ignore', message = 'All-NaN slice encountered')

def lsOf(pp):
    # Sketch dimensions used in sketchsolve_test.py with pp = 'p<k>' processors
    nProcs = int(pp[1:])
    return [nProcs*round((k*nRes)/nProcs) for k in data['k_fracs']]

def errsRatio(errs):
    '''
    Residual ratios norm(A @ x_sketch - b)/norm(A @ x_exact - b), shape (nExp, len(ls)).
    Saved arrays are (nExp, 2, len(ls)) with the residual ratio at index 0 (index 1 is
    norm(x_sketch - x_exact), or the identical Frobenius ratio in older files).
    Arrays of shape (nExp, len(ls)) hold the residual ratio only.
    '''
    errs = np.array(errs)
    return errs[:, 0, :] if errs.ndim == 3 else errs

def resData(sketch, tag, mat, pp, absolute):
    # Residual ratios (nExp, len(ls)), or residuals if absolute (the ratios times the saved optimal
    # residual, the same one they were divided by). None if this sketch / matrix / p was not run
    # Only values > 0 are plotted: -1 (sketch dimension not run, see sketchsolve_test.py) becomes NaN,
    # so the lines of those sketches end earlier
    try:
        here = data['tests'][sketch][mat][pp]
        errs = errsRatio(here if tag is None else here[tag])
    except KeyError:
        return None
    errs = np.where(errs > 0, errs, np.nan)
    return errs*data['res_opt'][mat] if absolute else errs


####### STYLES: one line per sketching matrix, colors, markers and labels as in injection_dilation_plot.py

c_D = darjeeling()
# Sparsities to plot: every 's<k>' saved for the sparse sketches (data['s_values'] is only written
# when the file is created, so it can miss values added later), smallest first
sResList = sorted({ tg.split('_')[-1] for sk in ['bhlsh', 'bd-hrht', 'sparseStack', 'rkw'] if sk in data['tests']
                    for mat in data['tests'][sk].values() for pd in mat.values() for tg in pd
                    if tg.split('_')[-1][0] == 's' }, key = lambda t: int(t[1:]))
# Largest s: solid line, darker shade (as s4 in injection_dilation_plot.py); smaller s: lighter shades
# (as s1 there) and dashed / dotted lines. 1D-rkw keeps one shade per nRounds factor, only the line style changes
styleS = { sR: ([3, 1, 0][i], ['-', '--', ':'][i]) for i, sR in enumerate(reversed(sResList[-3:])) }

# (sketch, tag, color, marker, line style, label), grouped by sketching method, Gaussian last
linesRes = []
for sR in sResList[-3:]:
    shade, ls = styleS[sR]
    linesRes += [ ('bhlsh', sR, c_D[0][shade], '^', ls, '1D HRHT ' + sR),
                  ('bd-hrht', sR, c_D[6][shade], 's', ls, 'bd-HRHT ' + sR),
                  ('sparseStack', sR, c_D[2][shade], '+', ls, 'SparseStack ' + sR[1:]) ]
    linesRes += [ ('rkw', rkw_tag(f) + '_' + sR, c_D[1][RKW_FACTORS.index(f)], 'd', ls, '1D HMKW $ c = ' + str(f) + '$ ' + sR)
                  for f in data.get('rkw_factors', []) ]
orderRes = ['bhlsh', 'bd-hrht', 'sparseStack', 'rkw']
linesRes.sort(key = lambda line: orderRes.index(line[0]))
linesRes += [ ('gaussian', None, 'black', 'o', '-', 'Gaussian') ]
labels = [line[5] for line in linesRes]


##########################################################################
# Residual (ratio) vs sketch dimension l: one plot per test matrix (side by side), one line per
# sketching matrix (median and pctBand band of the experiments), one figure per p

for pp in ps:
    lsRes = lsOf(pp)
    if all(resData(sk, tg, mat, pp, plotAbsRes) is None for (sk, tg, _, _, _, _) in linesRes for mat in matKeys):
        continue # Not run with this number of processors
    figR, axsR = plt.subplots(1, len(matKeys), squeeze = False, layout = 'constrained', figsize = (15, 4.5))
    for iM, mat in enumerate(matKeys):
        ax = axsR[0, iM]
        for (sk, tg, col, mk, ls, lab) in linesRes:
            errs = resData(sk, tg, mat, pp, plotAbsRes)
            if errs is None:
                continue
            low, high = np.nanpercentile(errs, pctBand, axis = 0)
            ax.plot(lsRes, np.nanmedian(errs, axis = 0), color = col, marker = mk, linestyle = ls, markersize = 4, label = lab)
            ax.fill_between(lsRes, low, high, color = col, alpha = 0.2, linewidth = 0)
        if plotAbsRes and mat in data['res_opt']:
            ax.axhline(data['res_opt'][mat], color = 'k', linestyle = '--', linewidth = 0.75, label = '$\\|A x_{\\star} - b\\|_2$')
        ax.set_yscale('log')
        ax.set_ylim(ylims[iM])
        ax.set_xlabel('sketch dimension $\\ell$')
        ax.set_title(matTitles[iM])
        ax.grid(True, **gridKw)
    if plotAbsRes:
        axsR[0, 0].set_ylabel('Residual $\\|A \\hat{x} - b\\|_2$')
    else:
        axsR[0, 0].set_ylabel('Residual ratio $\\|A \\hat{x} - b\\|_2 / \\|A x_{\\star} - b\\|_2$')
    # One legend entry per sketching matrix, from every axes (a sketch may be missing in some)
    handles = {}
    for ax in axsR[0]:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab, h)
    figR.legend(handles.values(), handles.keys(), loc = 'outside right center', fontsize = 9)
    figR.suptitle('Sketch and solve, for $ 2^{' + str(int(log( data['sizesA'][0][0] )/log(2)) ) + '} \\times 2^{' + str(int(log(nRes) /log(2)))
                  + '}$, $p = ' + pp[1:] + '$', fontsize = 16)
    figR.savefig(pathPlots + 'sketchSolve_' + ('res' if plotAbsRes else 'resRatio') + '_vs_l_' + pp + '.png',
                 dpi = 400, bbox_inches = 'tight')


##########################################################################
# Residual ratios with pGrid processors: one row per test matrix, one column per sketch dimension
# sketchDims, one y position per sketching matrix. Figure 1: median with pctBand error bars,
# figure 2: histograms of the experiments

lsGrid = lsOf(pGrid)
if x_max_displays is None:
    # 95th percentile (over sketches and matrices) of the upper end of the pctBand band, padded by 10%
    x_max_displays = []
    for iL in sketchDims:
        highs = []
        for (sk, tg, _, _, _, _) in linesRes:
            for mat in matKeys:
                errs = resData(sk, tg, mat, pGrid, False)
                if errs is not None and not np.all(np.isnan(errs[:, iL])):
                    highs.append(np.nanpercentile(errs[:, iL], pctBand[1]))
        x_max_displays.append(1 + 1.1*(np.nanpercentile(highs, 95) - 1) if len(highs) > 0 else 2.0)
colsTitles = ['$l = ' + str(lsGrid[i]) + '$' for i in sketchDims]

def offPageArrow(ax, x_max_display, y, col):
    # Arrow at the right edge: (part of) the data is beyond x_max_display
    ax.annotate("", xy = (x_max_display, y), xytext = (x_max_display - 0.03, y),
                arrowprops = dict(arrowstyle = "-|>", color = col, lw = 2))

def gridFigure():
    fig, axs = plt.subplots(len(matKeys), len(sketchDims), squeeze = False, layout = 'constrained',
                            figsize = (20, len(matKeys)*(0.3*len(linesRes) + 0.8)))
    return fig, axs

def formatGrid(fig, axs, title, fileName):
    for i1 in range(len(matKeys)):
        for i3 in range(len(sketchDims)):
            axs[i1, i3].set_yticks(range(len(linesRes)))
            axs[i1, i3].set_yticklabels(labels if i3 == 0 else len(labels)*[''])
            axs[i1, i3].set_xlim(1.00, x_max_displays[i3])
            axs[i1, i3].spines[["top", "right"]].set_visible(False)
            axs[i1, i3].grid(True, **gridKw)
    for ax, rowsT in zip(axs[:, -1], matTitles):
        ax.yaxis.set_label_position('right')
        ax.set_ylabel(rowsT, fontsize = 12)
    for ax, colsT in zip(axs[0, :], colsTitles):
        ax.set_title(colsT, fontsize = 16)
    fig.suptitle(title + ', $p = ' + pGrid[1:] + '$', fontsize = 16)
    fig.savefig(pathPlots + fileName, dpi = 400, bbox_inches = 'tight')

# Figure 1: medians with error bars
fig, axs = gridFigure()
for y, (sk, tg, col, mk, ls, lab) in enumerate(linesRes):
    for i1, mat in enumerate(matKeys):
        errs = resData(sk, tg, mat, pGrid, False)
        if errs is None:
            continue
        med = np.nanmedian(errs, axis = 0)
        low, high = np.nanpercentile(errs, pctBand, axis = 0)
        for i3, iL in enumerate(sketchDims):
            ax = axs[i1, i3]
            if np.isnan(med[iL]):
                continue # Not run with this sketch dimension
            if med[iL] > x_max_displays[i3]:
                offPageArrow(ax, x_max_displays[i3], y, col)
                continue
            # xerr are distances from the median
            ax.errorbar(med[iL], y, xerr = [[med[iL] - low[iL]], [high[iL] - med[iL]]], fmt = mk, color = col,
                        ecolor = col, elinewidth = 2, capsize = 4, markersize = 4, zorder = 3)
            if high[iL] > x_max_displays[i3]:
                offPageArrow(ax, x_max_displays[i3], y, col)
formatGrid(fig, axs, 'Residual ratio $\\|A \\hat{x} - b\\|_2 / \\|A x_{\\star} - b\\|_2$',
           'sketchSolve_resRatio_errorbars_' + pGrid + '.png')

# Figure 2: histograms (the ratios are >= 1)
fig2, axs2 = gridFigure()
for y, (sk, tg, col, mk, ls, lab) in enumerate(linesRes):
    for i1, mat in enumerate(matKeys):
        errs = resData(sk, tg, mat, pGrid, False)
        if errs is None:
            continue
        for i3, iL in enumerate(sketchDims):
            errsThisDim = errs[:, iL][errs[:, iL] > 0]
            if errsThisDim.size == 0:
                continue # Not run with this sketch dimension
            counts, binEdges = np.histogram(errsThisDim, bins = nBins, range = (1.0, x_max_displays[i3]))
            if counts.max() > 0:
                axs2[i1, i3].stairs(y + hist_height*counts/counts.max(), binEdges, baseline = y, fill = True,
                                    color = col, alpha = 0.8, zorder = 3)
            if np.nanmax(errsThisDim) > x_max_displays[i3]:
                offPageArrow(axs2[i1, i3], x_max_displays[i3], y, col)
formatGrid(fig2, axs2, 'Histograms of the residual ratio $\\|A \\hat{x} - b\\|_2 / \\|A x_{\\star} - b\\|_2$',
           'sketchSolve_resRatio_hist_' + pGrid + '.png')

plt.show()
