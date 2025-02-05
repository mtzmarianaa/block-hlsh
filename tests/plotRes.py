# Testing matrices with the Nystrom method. For each changing parameter
# we measure the following:
#    - time taken to perform the Nystrom approximation
#    - Relative Frobenius error
#    - Condition number of the Nystrom approximation

import os
import sys
PROJECT_PATH = os.getcwd()
SOURCE_PATH = os.path.join(
    PROJECT_PATH,"src/block_hlsh"
)
SCRIPTS_PATH = os.path.join(
    PROJECT_PATH,"scripts/"
)

sys.path.append(SOURCE_PATH)
sys.path.append(SCRIPTS_PATH)

import numpy as np
import matplotlib.pyplot as plt
from src.block_hlsh.utils import colorFader
import pickle
import json

plt.ion()

matrixName = os.environ["BSRHT_MATRIX_FILE"]
ns = json.loads(os.environ["NS"])
ps = json.loads(os.environ["PS"])
ss = json.loads(os.environ["SS"])
ranks = json.loads(os.environ["RANKS"])
l = json.loads(os.environ["L"])
n = json.loads(os.environ["N"])
ls = json.loads(os.environ["LS"])
s = json.loads(os.environ["S"])
lenS = len(ns)
lenps = len(ps)
nRanks = len(ranks)
lenLs = len(ls)
lenSS = len(ss)

# Import everything from the pickled objects
file = open("./results_mnist_l.pkl", "rb")
results_n = pickle.load(file)
file.close()
times, nyErr_l, svdErr_l = results_n
ranks = np.array(ranks)


# Generate plots for time (ax0), relative error (ax1) and condition number (ax2)
fig, (ax1) = plt.subplots(1, 1)

# # ax0: size of A vs time (for each amount of p)
# colorsL = colorFader( "#009bff", "#0d1573", lenLs )
# for i in range(lenLs):
#     ax0.loglog(ranks, times[i], label = 'l =' + str(ls[i]), c = colorsL[i], linewidth = 0.9)

#Plot the errors from the exact svd rank k approximation
ax1.loglog(ranks, svdErr_l, c="black", label = "exact svd", linewidth = 0.9)

#ax1: approximation rank vs relative error (for each size of A and amount of p)
#ax2: approximation rank vs condition number (for each size of A and amount of p)
varColorsN = colorFader("#ff8700", "#bd00ff", lenLs)
colorsPR = []
for j in range(lenLs):
    colorsPR += [colorFader("#0027ff", varColorsN[j], lenLs)]

for i in range(lenLs):
    corrIndex = np.where(ranks <= ls[i])[0]
    if(np.all(nyErr_l[i, corrIndex]<1e3 ) and len(corrIndex)>0):
        ax1.loglog(ranks[corrIndex], nyErr_l[i, corrIndex], c =colorsPR[i][-1], label = 'l=' + str(ls[i]), linewidth = 0.9, alpha = 0.8)

fig.suptitle("Nystrom approximation with c-block HRHT p = 4, s = ", s, " n = " + str(n))
# ax0.set_title("Time sketching and sketching size")
# ax0.set_xlabel("Sketching size, l")
# ax0.set_ylabel("Time (s) to sketch")
# ax0.legend()
ax1.set_title("Relative Frobenius error")
ax1.set_xlabel("Approximation rank")
ax1.set_ylabel("Relative Frobenius error")
ax1.legend()
plt.rcParams['figure.figsize'] = [8, 6]
plt.savefig("/Users/mmartine/Library/Mobile Documents/com~apple~CloudDocs/Documents/Documents - Mariana’s MacBook Pro/EPFL/Block HRHT/Figures/ExperimentsClusterMPI/Sketch_frobErr_mnist_changeL.png")
