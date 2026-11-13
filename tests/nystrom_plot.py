# We plot the results of nystrom_test.py: relative errors ||A - A_nyst|| / ||A|| in 2 and Frobenius norm
# and run times of the Nystrom approximation, for different test matrices, sketching matrices,
# ranks k (sketch dimension l = k + oversampling, rounded up to a multiple of p) and numbers of
# processors p. Only one sparsity s is plotted.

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
import warnings
from src.block_hlsh.utils import darjeeling, runFile
from src.block_hlsh.hlsh import rkw_tag, RKW_FACTORS

# TeX fonts in every figure (as in injection_dilation_plot.py)
plt.rcParams.update({ 'text.usetex': True, 'font.family': 'serif', 'font.serif': ['Computer Modern Roman'] })
# Faint grid lines (drawn below the data), use ax.grid(True, **gridKw)
gridKw = dict(color = '#C9C9C9', linewidth = 0.75)
os.makedirs(pathPlots, exist_ok = True)


####### PARAMETERS

filePathIn = runFile("./data/Nystrom/nystrom_errs.json") # As saved by nystrom_test.py
matKeys = None     # Test matrices to plot (one row each), as saved by nystrom_test.py. None: every saved one
matTitles = None   # Row titles, same order as matKeys. None: the saved descriptions
sPlot = None       # Sparsity to plot. None: the largest saved one
pctBand = [10, 90] # Percentiles of the experiments shown as bands
iKTime = -1        # Index into data['ranks'] of the rank used in the run time vs p figure


####### READ DATA

with open(filePathIn, 'r') as f:
    data = json.load(f)

ranks = np.array(data['ranks'])
n = data['n']
if matKeys is None:
    matKeys = data['matKeys']
if matTitles is None:
    matTitles = [data['description'][mat] for mat in matKeys]
if sPlot is None:
    sPlot = data['s_values'][-1]
ps = sorted(data['ls'].keys(), key = lambda pp: int(pp[1:]))
# Ranks that were not run are NaN: medians / percentiles over them warn
warnings.filterwarnings('ignore', message = 'All-NaN slice encountered')

def entryOf(sketch, tag, mat, pp):
    # Saved {'errors', 'times'} of this sketch / tag / matrix / p, None if not run
    try:
        here = data['tests'][sketch][mat][pp]
        here = here if tag is None else here[tag]
        return here if 'errors' in here else None
    except KeyError:
        return None

def errsOf(sketch, tag, mat, pp, iNorm):
    # Relative errors (nExp, len(ranks)) in 2 norm (iNorm = 0) or Frobenius norm (iNorm = 1), None if not run.
    # Only values > 0 are plotted: zeros (rank k larger than the approximation) and -1 (rank k > n / p, not run
    # with bhlsh and 1D-rkw, see nystrom_test.py) become NaN, so those lines end earlier
    here = entryOf(sketch, tag, mat, pp)
    if here is None:
        return None
    errs = np.array(here['errors'])[:, iNorm, :]
    return np.where(errs > 0, errs, np.nan)

def timesOf(sketch, tag, mat, pp):
    # Run times (nExp, len(ranks)) in seconds, None if not run. -1 (rank not run) becomes NaN
    here = entryOf(sketch, tag, mat, pp)
    if here is None:
        return None
    times = np.array(here['times'])
    return np.where(times > 0, times, np.nan)


####### STYLES: one line per sketching matrix, colors, markers and labels as in sketchsolve_plot.py
# (one s: solid line and darker shade, as the largest s there)

c_D = darjeeling()
shade = 3
sR = 's' + str(sPlot)
# (sketch, tag, color, marker, line style, label), Gaussian last
lines = [ ('bhlsh', sR, c_D[0][shade], '^', '-', '1D HRHT ' + sR),
          ('bd-hrht', sR, c_D[6][shade], 's', '-', 'bd HRHT ' + sR),
          ('sparseStack', sR, c_D[2][shade], '+', '-', 'SparseStack ' + sR[1:]) ]
lines += [ ('rkw', rkw_tag(f) + '_' + sR, c_D[1][RKW_FACTORS.index(f)], 'd', '-', '1D HRGR $ N = ' + str(f) + '$ ' + sR)
           for f in data['rkw_factors'] ]
lines += [ ('gaussian', None, 'black', 'o', '-', 'Gaussian') ]

def plotBand(ax, x, vals, col, mk, ls_, lab):
    # Median and pctBand band of the experiments (rows of vals)
    low, high = np.nanpercentile(vals, pctBand, axis = 0)
    ax.plot(x, np.nanmedian(vals, axis = 0), color = col, marker = mk, linestyle = ls_, markersize = 4, label = lab)
    ax.fill_between(x, low, high, color = col, alpha = 0.2, linewidth = 0)

def figureLegend(fig, axs):
    # One legend entry per line, from every axes (a sketch may be missing in some)
    handles = {}
    for ax in axs.flat:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab, h)
    fig.legend(handles.values(), handles.keys(), loc = 'outside right center', fontsize = 9)

def rowTitles(axs):
    for ax, rowT in zip(axs[:, -1], matTitles):
        ax.yaxis.set_label_position('right')
        ax.set_ylabel(rowT, fontsize = 12)

sizeTitle = '$n = 2^{' + str(int(np.log2(n))) + '}$, $l = k + ' + str(data['oversampling']) + '$ (multiple of $p$)'


##########################################################################
# Errors and run time vs rank k: one row per test matrix, columns 2 norm error, Frobenius error and
# run time, one line per sketching matrix (median and pctBand band of the experiments), one figure per p

normLabels = ['relative error $\\|A - \\hat{A}\\|_2 / \\|A\\|_2$', 'relative error $\\|A - \\hat{A}\\|_F / \\|A\\|_F$']
for pp in ps:
    if all(entryOf(sk, tg, mat, pp) is None for (sk, tg, _, _, _, _) in lines for mat in matKeys):
        continue # Not run with this number of processors
    fig, axs = plt.subplots(len(matKeys), 3, squeeze = False, layout = 'constrained', figsize = (15, 3.8*len(matKeys)))
    for iM, mat in enumerate(matKeys):
        for iNorm in range(2):
            ax = axs[iM, iNorm]
            for (sk, tg, col, mk, ls_, lab) in lines:
                errs = errsOf(sk, tg, mat, pp, iNorm)
                if errs is not None:
                    plotBand(ax, ranks, errs, col, mk, ls_, lab)
            ax.plot(ranks, data['best_errors'][mat][iNorm], color = 'k', linestyle = '--', linewidth = 0.75, label = 'Best rank $k$')
            ax.set_ylabel(normLabels[iNorm])
        for (sk, tg, col, mk, ls_, lab) in lines:
            times = timesOf(sk, tg, mat, pp)
            if times is not None:
                plotBand(axs[iM, 2], ranks, times, col, mk, ls_, lab)
        axs[iM, 2].set_ylabel('run time (s)')
    for ax in axs.flat:
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.grid(True, **gridKw)
    for ax in axs[-1, :]:
        ax.set_xlabel('rank $k$')
    rowTitles(axs)
    figureLegend(fig, axs)
    fig.suptitle('Nystr\\"om, ' + sizeTitle + ', $p = ' + pp[1:] + '$', fontsize = 16)
    fig.savefig(pathPlots + 'nystrom_errors_times_vs_k_' + pp + '.png', dpi = 400, bbox_inches = 'tight')


##########################################################################
# Run time vs number of processors p for the rank ranks[iKTime]: one plot per test matrix (side by
# side), one line per sketching matrix (median and pctBand band of the experiments)

if len(ps) > 1:
    pVals = [int(pp[1:]) for pp in ps]
    figT, axsT = plt.subplots(1, len(matKeys), squeeze = False, layout = 'constrained', figsize = (5*len(matKeys), 4.5))
    for iM, mat in enumerate(matKeys):
        ax = axsT[0, iM]
        for (sk, tg, col, mk, ls_, lab) in lines:
            timesP = [timesOf(sk, tg, mat, pp) for pp in ps]
            if any(t is None for t in timesP):
                continue # Not run for every p
            plotBand(ax, pVals, np.array([t[:, iKTime] for t in timesP]).T, col, mk, ls_, lab)
        ax.set_xscale('log', base = 2)
        ax.set_xticks(pVals, [str(pv) for pv in pVals])
        ax.set_yscale('log')
        ax.set_xlabel('number of processors $p$')
        ax.set_title(matTitles[iM])
        ax.grid(True, **gridKw)
    axsT[0, 0].set_ylabel('run time (s)')
    figureLegend(figT, axsT)
    figT.suptitle('Nystr\\"om run time, ' + sizeTitle + ', $k = ' + str(ranks[iKTime]) + '$', fontsize = 16)
    figT.savefig(pathPlots + 'nystrom_times_vs_p_k' + str(ranks[iKTime]) + '.png', dpi = 400, bbox_inches = 'tight')

plt.show()
