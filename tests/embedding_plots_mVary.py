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
pathPlots = "/Users/mmartine/Library/Mobile Documents/com~apple~CloudDocs/Documents/Documents-MarianasMacBookPro/EPFL/Block HRHT/Figures/ExperimentsEmbedding/"

import numpy as np
import matplotlib.pyplot as plt
import json
from src.block_hlsh.hlsh import rkw_tag
from src.block_hlsh.utils import colorFader, colorFader3, runFile
from math import sqrt
from numpy.linalg import norm

loglog = False
mainName = "Embedding_SumSqrt_"

ms = [2**12, 2**13, 2**14, 2**15, 2**16]
p = '8'
nExp = 5
#si_plot = [0, 2, 3]
si_plot = [0, 2, 5]
AllErrors = np.zeros((nExp, len(si_plot), len(ms)))
RkwErrors = {} # 1D-rkw: nRounds factor -> list over ms of (nExp,) errors with s = ss[si_plot[0]]
rkwFactors = []

if loglog:
    pltF = plt.loglog
else:
    pltF = plt.plot

colorsSS = ["#ffda33", "#FF5733", "#C70039", 
            "#8100a7", "#1500e7", "#00077a"]

for mi in range(len(ms)):
    m = ms[mi]
    inName = mainName + str(m)
    loglog = False
    ylog = True

    # Read data
    filePathIn = runFile("./data/Embedding/" + inName + ".json")
    with open(filePathIn, 'r') as f:
        dataEmbedding = json.load(f)
    f.close()
    matName = dataEmbedding["Matrix name"]
    ls = dataEmbedding["ls"]
    nl = len(ls)
    ss = dataEmbedding["ss"]
    ns = len(ss)
    nExp = dataEmbedding["nExp"]
    ps = list(dataEmbedding.keys())[4:]
    SA = np.array(dataEmbedding["1"]["SA"]) # Exact singular values of the matrix
    n = len(SA)
    Error_here = (np.array(dataEmbedding[p]["Sigma " + str(ls[1])])[:, si_plot, :] - SA)
    AllErrors[:, :, mi] = norm(Error_here, axis = 2)/norm(SA)
    rkwFactors = dataEmbedding.get("rkw_factors", [])
    for f in rkwFactors:
        keyRkw = "Sigma " + str(ls[1]) + " " + rkw_tag(f)
        if keyRkw in dataEmbedding[p]:
            Error_rkw = np.array(dataEmbedding[p][keyRkw])[:, si_plot[0], :] - SA
            RkwErrors.setdefault(f, [np.full(nExp, np.nan) for _ in ms])[mi] = norm(Error_rkw, axis = 1)/norm(SA)

ss = [ss[i] for i in si_plot]
meanErrors = np.mean(AllErrors, axis = 0)
sdErrors = np.sqrt(np.var(AllErrors, axis = 0))

# Plot Errors
plt.figure()
for si in range(len(si_plot)):
    s = ss[si]
    pltF( ms, meanErrors[si, :], linewidth = 0.9,
         marker = "*",
         c =  colorsSS[si], label = "s = " + str(s))
plt.title("Mean errors")
plt.xlabel("m")
plt.ylabel("Relative Frobenius error")
plt.legend()
plt.savefig(pathPlots + mainName + "_MeanErrorsPerM" + ".png" )

# Plot Errors and variance
plt.figure()
for si in range(len(si_plot)):
    s = ss[si]
    pltF( ms, meanErrors[si, :], c =  colorsSS[si], linewidth = 0.9,
         marker = "*", label = "s = " + str(s))
    plt.fill_between(ms, meanErrors[si, :] - sdErrors[si, :],
                     meanErrors[si, :] + sdErrors[si, :],
                    facecolor =  colorsSS[si], edgecolor = colorsSS[si],
                    alpha = 0.1, linewidth = 0) 
plt.title("Mean errors")
plt.xlabel("m")
plt.ylabel("Relative Frobenius error")
plt.legend()
plt.savefig(pathPlots + mainName + "_ErrorsPerM" + ".png" )

# 1D-rkw: mean errors per m for every nRounds (light to dark purple), c-hrht with the same s for reference
if len(RkwErrors) > 0:
    colsRkw = plt.cm.Purples(np.linspace(0.45, 0.95, max(len(rkwFactors), 1)))
    plt.figure()
    pltF( ms, meanErrors[0, :], c = "black", linewidth = 0.9, linestyle = "--",
         marker = "*", label = "c-hrht s = " + str(ss[0]))
    for i_f, f in enumerate(rkwFactors):
        if f in RkwErrors:
            pltF( ms, [np.mean(e) for e in RkwErrors[f]], c = colsRkw[i_f], linewidth = 0.9,
                 marker = "*", label = "rkw " + str(f) + " $r \\log r$, s = " + str(ss[0]))
    plt.title("Mean errors, 1D-rkw")
    plt.xlabel("m")
    plt.ylabel("Relative Frobenius error")
    plt.legend()
    plt.savefig(pathPlots + mainName + "_MeanErrorsPerM_rkw" + ".png" )
