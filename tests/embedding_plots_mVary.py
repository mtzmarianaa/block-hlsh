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
pathPlots = "/Users/mmartine/Library/Mobile Documents/com~apple~CloudDocs/Documents/Documents - Mariana’s MacBook Pro/EPFL/Block HRHT/Figures/ExperimentsEmbedding/"

import numpy as np
import matplotlib.pyplot as plt
import json
from src.block_hlsh.utils import colorFader, colorFader3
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
    filePathIn = "./data/Embedding/" + inName + ".json"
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
