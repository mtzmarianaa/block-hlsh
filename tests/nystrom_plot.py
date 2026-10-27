# We plot the results of nystrom_test.py: relative errors ||A - A_nyst|| / ||A|| in 2 and Frobenius norm
# and run times of the Nystrom approximation, for different sketching matrices, sketch dimensions l
# (rank k = l - const) and numbers of processors p. Only one sparsity s is tested.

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
pathPlots += "Documents-MarianasMacBookPro/EPFL/Block HRHT/Figures/Nystrom/"

import numpy as np
import matplotlib.pyplot as plt
import json
from src.block_hlsh.utils import darjeeling
from src.block_hlsh.hlsh import rkw_tag, RKW_FACTORS

# TeX fonts in every figure (as in injection_dilation_plot.py)
plt.rcParams.update({ 'text.usetex': True, 'font.family': 'serif', 'font.serif': ['Computer Modern Roman'] })
# Faint grid lines (drawn below the data), use ax.grid(True, **gridKw)
gridKw = dict(color = '#C9C9C9', linewidth = 0.75)
os.makedirs(pathPlots, exist_ok = True)


####### PARAMETERS

filePathIn = "./data/Nystrom/nystrom_A14_11.json" # As saved by nystrom_test.py
pctBand = [10, 90] # Percentiles of the experiments shown as bands
ylims = None       # [[low, high] 2 norm error, [low, high] Frobenius error], None: from the data
iLTime = -1        # Index into ls of the sketch dimension used in the run time vs p figure


####### READ DATA

with open(filePathIn, 'r') as f:
    data = json.load(f)

params = data['params']
ls = np.array(params['ls'])
kOffset = params['ranks'][0] - params['ls'][0] # rank k = l + kOffset
s = params['ss'][0] # Only one sparsity
ps = sorted([key for key in data if key[0] == 'p' and key[1:].isdigit()], key = lambda pp: int(pp[1:]))
bestErrors = np.array(data['best_errors']) # (2, len(ls)): [0] 2 norm, [1] Frobenius norm

def errsOf(pp, key, iNorm):
    # Relative errors (nExp, len(ls)) in 2 norm (iNorm = 0) or Frobenius norm (iNorm = 1), None if not run.
    # Zeros (rank k larger than the approximation) are left out
    try:
        errs = np.array(data[pp][key]['errors'])[:, iNorm, 0, :]
    except KeyError:
        return None
    return np.where(errs > 0, errs, np.nan)

def timesOf(pp, key):
    # Run times (nExp, len(ls)) in seconds, None if not run
    try:
        return np.array(data[pp][key]['times'])[:, 0, :]
    except KeyError:
        return None


####### STYLES: one line per sketching matrix, colors, markers and labels as in sketchsolve_plot.py
# (one s: solid line and darker shade, as the largest s there)

c_D = darjeeling()
shade = 3
# (key, color, marker, line style, label), Gaussian last
lines = [ ('bhlsh', c_D[0][shade], '^', '-', '1D HRHT s' + str(s)),
          ('bd-hrht', c_D[6][shade], 's', '-', 'bd HRHT s' + str(s)),
          ('ss', c_D[2][shade], '+', '-', 'SparseStack ' + str(s)) ]
lines += [ (rkw_tag(f), c_D[1][RKW_FACTORS.index(f)], 'd', '-', '1D HRGR $ N = ' + str(f) + '$ s' + str(s))
           for f in params['rkw_factors'] ]
lines += [ ('gaussian', 'black', 'o', '-', 'Gaussian') ]

def plotBand(ax, x, vals, col, mk, ls_, lab):
    # Median and pctBand band of the experiments (rows of vals)
    low, high = np.nanpercentile(vals, pctBand, axis = 0)
    ax.plot(x, np.nanmedian(vals, axis = 0), color = col, marker = mk, linestyle = ls_, markersize = 4, label = lab)
    ax.fill_between(x, low, high, color = col, alpha = 0.2, linewidth = 0)

def figureLegend(fig, axs):
    # One legend entry per line, from every axes (a sketch may be missing in some)
    handles = {}
    for ax in axs:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab, h)
    fig.legend(handles.values(), handles.keys(), loc = 'outside right center', fontsize = 9)

sizeTitle = '$A_{14}$, $n = 2^{' + str(int(np.log2(params['n']))) + '}$, $k = l ' + ('+' if kOffset >= 0 else '-') + ' ' + str(abs(kOffset)) + '$'


##########################################################################
# Errors and run time vs sketch dimension l: 2 norm error, Frobenius error, run time side by side,
# one line per sketching matrix (median and pctBand band of the experiments), one figure per p

normLabels = ['relative error $\\|A - \\hat{A}\\|_2 / \\|A\\|_2$', 'relative error $\\|A - \\hat{A}\\|_F / \\|A\\|_F$']
for pp in ps:
    fig, axs = plt.subplots(1, 3, squeeze = False, layout = 'constrained', figsize = (15, 4.5))
    axs = axs[0]
    for iNorm in range(2):
        ax = axs[iNorm]
        for (key, col, mk, ls_, lab) in lines:
            errs = errsOf(pp, key, iNorm)
            if errs is not None:
                plotBand(ax, ls, errs, col, mk, ls_, lab)
        ax.plot(ls, bestErrors[iNorm], color = 'k', linestyle = '--', linewidth = 0.75, label = 'Best rank $k$')
        ax.set_yscale('log')
        if ylims is not None:
            ax.set_ylim(ylims[iNorm])
        ax.set_ylabel(normLabels[iNorm])
    for (key, col, mk, ls_, lab) in lines:
        times = timesOf(pp, key)
        if times is not None:
            plotBand(axs[2], ls, times, col, mk, ls_, lab)
    axs[2].set_yscale('log')
    axs[2].set_ylabel('run time (s)')
    for ax in axs:
        ax.set_xlabel('sketch dimension $l$')
        ax.grid(True, **gridKw)
    figureLegend(fig, axs)
    fig.suptitle('Nystr\\"om, ' + sizeTitle + ', $p = ' + pp[1:] + '$', fontsize = 16)
    fig.savefig(pathPlots + 'nystrom_errors_times_vs_l_' + pp + '.png', dpi = 400, bbox_inches = 'tight')


##########################################################################
# Run time vs number of processors p for the sketch dimension ls[iLTime]: one line per sketching
# matrix (median and pctBand band of the experiments)

if len(ps) > 1:
    pVals = [int(pp[1:]) for pp in ps]
    figT, axT = plt.subplots(layout = 'constrained', figsize = (7, 4.5))
    for (key, col, mk, ls_, lab) in lines:
        timesP = [timesOf(pp, key) for pp in ps]
        if any(t is None for t in timesP):
            continue # Not run for every p
        plotBand(axT, pVals, np.array([t[:, iLTime] for t in timesP]).T, col, mk, ls_, lab)
    axT.set_xscale('log', base = 2)
    axT.set_xticks(pVals, [str(pv) for pv in pVals])
    axT.set_yscale('log')
    axT.set_xlabel('number of processors $p$')
    axT.set_ylabel('run time (s)')
    axT.grid(True, **gridKw)
    figureLegend(figT, [axT])
    figT.suptitle('Nystr\\"om run time, ' + sizeTitle + ', $l = ' + str(ls[iLTime]) + '$', fontsize = 16)
    figT.savefig(pathPlots + 'nystrom_times_vs_p_l' + str(ls[iLTime]) + '.png', dpi = 400, bbox_inches = 'tight')

plt.show()
