### Plot results from Embedding testing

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
from src.block_hlsh.utils import colorFader

inName = "Embedding_YPMSD_7**10_8192"

# Read data
filePathIn = "./data/Embedding/" + inName + ".json"
dataEmbedding = json.load(filePathIn)
matName = dataEmbedding["Matrix name"]
ls = dataEmbedding["ls"]
nl = len(ls)
ss = dataEmbedding["ss"]
ns = len(ss)
nExp = dataEmbedding["nExp"]
SA = dataEmbedding["SA"] # Exact singular values of the matrix
ps = list(dataEmbedding.keys())[5:]
n = len(SA)

meanSigmas = np.zeros((len(ps), nl, ns, n))
varSigmas = np.zeros((len(ps), nl, ns, n))
for pi in range(len(ps)):
    for li in range(nl):
        l = ls[li]
        meanSigmas[pi, li, :, :] = np.mean( dataEmbedding[ps[pi]]["Sigma " + str(l)] , axis = 0)
        varSigmas[pi, li, :, :] = np.var( dataEmbedding[ps[pi]]["Sigma " + str(l)] , axis = 0)

colorsPerLi = colorFader("#003eff", "#581845", nl)
colorsPerPi = ["#fac92c", "#2178ae", "#ef3c23", "#f7b0be"]
colorsPerLiSi =[]
for li in range(nl):
    col = colorFader(colorsPerLi[li], "#dedede", ns+1)
    colorsPerLiSi += [col[:-1]]
maxSigma = max(np.max(meanSigmas), np.max(SA))
minSigma = min(np.min(meanSigmas), np.min(SA))
ind = np.arange(n)

# Plot everything for each p
for pi in range(len(ps)):
    p = ps[pi]
    plt.figure()
    plt.loglog(ind, SA, c = "black", label = "$\sigma_{i}(A)$")
    for li in range(nl):
        l = ls[li]
        for si in range(ns):
            s = ss[si]
            plt.loglog(ind, meanSigmas[pi, li, si, :], 
                       c = colorsPerLiSi[li][si], 
                       label = "l = " + str(l) + " s = " + str(s) )
    plt.title("Sketched singular values, p = " + str(p))
    plt.xlabel("i")
    plt.ylabel("$\sigma_{i}(\Omega A)$")
    plt.legend()
    plt.ylim(0.8*minSigma, 1.2*maxSigma)
    plt.savefig(pathPlots + matName + "_MeanSketchedSigma_l_s_p"+str(p) )


# For a fix value of l plot two different s for all ps, one plot per p
l = ls[0]
colorsPerPiSS = [["#fac92c", "#c7b26d"], 
                 ["#2178ae", "#14405b"], 
                 ["#ef3c23", "#85271a"],
                 ["#f7b0be", "#975e6a"]]
for pi in range(len(ps)):
    plt.figure()
    plt.loglog(ind, SA, c = "black", label = "$\sigma_{i}(A)$")
    p = ps[pi]
    plt.loglog(ind, meanSigmas[pi, 0, 0, :], 
               c = colorsPerPiSS[pi][0],
               label = "p = " + p + " s = " + str(ss[0]) )
    plt.loglog(ind, meanSigmas[pi, 0, 1, :], 
               c = colorsPerPiSS[pi][1],
               label = "p = " + p + " s = " + str(ss[1]) )
    plt.title("Sketched singular values, l = " + str(l) + ", p = " + p)
    plt.xlabel("i")
    plt.ylabel("$\sigma_{i}(\Omega A)$")
    plt.legend()
    plt.ylim(0.8*minSigma, 1.2*maxSigma)
    plt.savefig(pathPlots + matName + "_MeanSketchedSigma_s_l"+str(l) + "p" + p )


# For a fix value of l plot two different s for all ps all in the same plot
l = ls[0]
plt.figure()
plt.loglog(ind, SA, c = "black", label = "$\sigma_{i}(A)$")
for pi in range(len(ps)):
    p = ps[pi]
    plt.loglog(ind, meanSigmas[pi, 0, 0, :], 
               c = colorsPerPiSS[pi][0],
               label = "p = " + p + " s = " + str(ss[0]) )
    plt.loglog(ind, meanSigmas[pi, 0, 1, :], 
               c = colorsPerPiSS[pi][1],
               label = "p = " + p + " s = " + str(ss[1]) )
plt.title("Sketched singular values, l = " + str(l))
plt.xlabel("i")
plt.ylabel("$\sigma_{i}(\Omega A)$")
plt.legend()
plt.ylim(0.8*minSigma, 1.2*maxSigma)
plt.savefig(pathPlots + matName + "_MeanSketchedSigma_p_s_l"+str(l) )


# For a fix value of l plot two different s for all ps all in the same plot and variance
l = ls[0]
plt.figure()
plt.loglog(ind, SA, c = "black", label = "$\sigma_{i}(A)$")
for pi in range(len(ps)):
    p = ps[pi]
    plt.loglog(ind, meanSigmas[pi, 0, 0, :], 
               c = colorsPerPiSS[pi][0],
               label = "p = " + p + " s = " + str(ss[0]) )
    plt.fill_between(ind, meanSigmas[pi, 0, 0, :] - varSigmas[pi, 0, 0, :],
                     meanSigmas[pi, 0, 0, :] + varSigmas[pi, 0, 0, :],
                      facecolor =  colorsPerPiSS[pi][0], edgecolor = colorsPerPiSS[pi][0],
                      alpha = 0.25, linewidth = 0)
    plt.loglog(ind, meanSigmas[pi, 0, 1, :], 
               c = colorsPerPiSS[pi][1],
               label = "p = " + p + " s = " + str(ss[1]) )
    plt.fill_between(ind, meanSigmas[pi, 0, 1, :] - varSigmas[pi, 0, 1, :],
                     meanSigmas[pi, 0, 1, :] + varSigmas[pi, 0, 1, :],
                      facecolor =  colorsPerPiSS[pi][1], edgecolor = colorsPerPiSS[pi][1],
                      alpha = 0.25, linewidth = 0)
plt.title("Sketched singular values, l = " + str(l))
plt.xlabel("i")
plt.ylabel("$\sigma_{i}(\Omega A)$")
plt.legend()
plt.ylim(0.8*minSigma, 1.2*maxSigma)
plt.savefig(pathPlots + matName + "_SketchedSigma_p_s_l"+str(l) )



# For a fix value of l and a fix value of s plot for all ps in the same plot
colorsPerPi
plt.figure()
plt.loglog(ind, SA, c = "black", label = "$\sigma_{i}(A)$")
for pi in range(len(ps)):
    p = ps[pi]
    plt.loglog(ind, meanSigmas[pi, 0, 1, :], c = colorsPerPi[pi],
               label = "p = " + p)
plt.title("Sketched singular values, l = " + str(l) + " s = ", str(ss[1]) )
plt.xlabel("i")
plt.ylabel("$\sigma_{i}(\Omega A)$")
plt.legend()
plt.ylim(0.8*minSigma, 1.2*maxSigma)
plt.savefig(pathPlots + matName + "_MeanSketchedSigma_p_l"+str(l) + "s" + str(ss[1]) )


# For a fix value of l and a fix value of s plot for all ps and variance in the same plot
colorsPerPi
plt.figure()
plt.loglog(ind, SA, c = "black", label = "$\sigma_{i}(A)$")
for pi in range(len(ps)):
    p = ps[pi]
    plt.loglog(ind, meanSigmas[pi, 0, 1, :], c = colorsPerPi[pi],
               label = "p = " + p)
    plt.fill_between(ind, meanSigmas[pi, 0, 1, :] - varSigmas[pi, 0, 1, :],
                     meanSigmas[pi, 0, 1, :] + varSigmas[pi, 0, 1, :],
                    facecolor =  colorsPerPi[pi], edgecolor = colorsPerPi[pi],
                    alpha = 0.25, linewidth = 0)
plt.title("Sketched singular values, l = " + str(l) + " s = ", str(ss[1]) )
plt.xlabel("i")
plt.ylabel("$\sigma_{i}(\Omega A)$")
plt.legend()
plt.ylim(0.8*minSigma, 1.2*maxSigma)
plt.savefig(pathPlots + matName + "_SketchedSigma_p_l"+str(l) + "s" + str(ss[1]) )

