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
pathPlots = "/Users/mmartine/Library/Mobile Documents/com~apple~CloudDocs/Documents/Documents-MarianasMacBookPro/EPFL/Block HRHT/Figures/ExperimentsEmbedding/"

import numpy as np
import matplotlib.pyplot as plt
import json
from src.block_hlsh.utils import colorFader, colorFader3, runFile
from src.block_hlsh.hlsh import rkw_tag
from numpy.linalg import norm

m = 2**16
inName = "Embedding_SumSqrt_" + str(m)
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
ps = [k for k in dataEmbedding.keys() if k.isdigit()] # Numbers of processors (the other keys are metadata)
rkwFactors = dataEmbedding.get("rkw_factors", []) # 1D-rkw nRounds = factor * r * log(r)
SA = np.array(dataEmbedding["1"]["SA"]) # Exact singular values of the matrix
n = len(SA)

if loglog:
    pltF = plt.loglog
else:
    pltF = plt.plot

meanSigmas = np.zeros((len(ps), nl, ns, n))
varSigmas = np.zeros((len(ps), nl, ns, n))
for pi in range(len(ps)):
    for li in range(nl):
        l = ls[li]
        meanSigmas[pi, li, :, :] = np.mean( dataEmbedding[ps[pi]]["Sigma " + str(l)] , axis = 0)
        varSigmas[pi, li, :, :] = np.var( dataEmbedding[ps[pi]]["Sigma " + str(l)] , axis = 0)

colorsPerLi = colorFader3("#003eff", "#FF5733", "#6a00b9", nl)
colorsPerPi = ["#fac92c", "#2178ae", "#ef3c23", "#f7b0be"]
colorsPerLiSi =[]
for li in range(nl):
    col = colorFader(colorsPerLi[li], "#dedede", ns+1)
    colorsPerLiSi += [col[:-1]]
maxSigma = max(np.max(meanSigmas), np.max(SA))
minSigma = min(np.min(meanSigmas), np.min(SA))
ind = np.arange(n)

# # Plot everything for each p
# for pi in range(len(ps)):
#     p = ps[pi]
#     plt.figure()
#     pltF(ind, SA, c = "black", label = "$\sigma_{i}(A)$")
#     for li in range(nl):
#         l = ls[li]
#         for si in range(ns):
#             s = ss[si]
#             pltF(ind, meanSigmas[pi, li, si, :], 
#                        c = colorsPerLiSi[li][si], 
#                        label = "l = " + str(l) + " s = " + str(s) )
#     plt.title("Sketched singular values, p = " + str(p))
#     plt.xlabel("i")
#     plt.ylabel("$\sigma_{i}(\Omega A)$")
#     plt.legend()
#     plt.ylim(0.8*minSigma, 1.2*maxSigma)
#     if ylog:
#         plt.yscale('log')
#     plt.savefig(pathPlots + matName + "_MeanSketchedSigma_l_s_p"+str(p) + ".png" )

# For each p create a figure, plot the point wise error of the singular values, one line per s (fix l)
colorsSS = ["#ffda33", "#FF5733", "#C70039", 
            "#8100a7", "#1500e7", "#00077a"]
si_plot = [0, 2, 3]
for pi in range(len(ps)):
    p = ps[pi]
    plt.figure()
    l = ls[0]
    for si in si_plot:
        s = ss[si]
        pltF(ind, np.abs(meanSigmas[pi, li, si, :] - SA)/SA, 
                    c = colorsSS[si], linewidth = 0.8,
                    label = "l = " + str(l) + " s = " + str(s) )
    plt.title("Errors in singular values, p = " + str(p))
    plt.xlabel("i")
    plt.ylabel("$\sigma_{i}(\Omega A)$")
    plt.legend()
    if ylog:
        plt.yscale('log')
    plt.savefig(pathPlots + matName + "_MeanErrorsSigma_s_p"+str(p) + ".png" )

# For each p create a figure, plot the point wise error of the singular values pm svd, one line per s (fix l)
for pi in range(len(ps)):
    p = ps[pi]
    plt.figure()
    l = ls[0]
    for si in si_plot:
        s = ss[si]
        pltF(ind, np.abs(meanSigmas[pi, li, si, :] - SA)/SA, 
                    c = colorsSS[si], linewidth = 0.8,
                    label = "l = " + str(l) + " s = " + str(s) )
        plt.fill_between(ind, np.abs(meanSigmas[pi, li, si, :] - varSigmas[pi, li, si, :] - SA)/SA, 
                         np.abs(meanSigmas[pi, li, si, :] + varSigmas[pi, li, si, :] - SA)/SA,
                        facecolor =  colorsSS[si], edgecolor = colorsSS[si],
                        alpha = 0.25, linewidth = 0) 
    plt.title("Errors in singular values, p = " + str(p))
    plt.xlabel("i")
    plt.ylabel("$\sigma_{i}(\Omega A)$")
    plt.legend()
    if ylog:
        plt.yscale('log')
    plt.savefig(pathPlots + matName + "_ErrorsSigma_s_p"+str(p) + ".png" )

### x axis: p, y axis: relative error for each s
si_plot = [0, 1, 2, 3, 4, 5]
p = ps[2]
AllErrors = np.zeros((nl, nExp, len(si_plot)))
for li in range(nl):
    l = ls[li]
    Sigma_here = np.array(dataEmbedding[p]["Sigma " + str(l)])[:, si_plot, :]
    AllErrors[li, :, :] = norm(Sigma_here - SA, axis = 2)/( norm(SA) )

meanErrors_per_p = np.mean(AllErrors, axis = 1)
plt.figure()
for si in range(len(si_plot)):
    s = ss[si_plot[si]]
    plt.plot(ls, meanErrors_per_p[:, si]*(np.max(ss)/s), color = colorsSS[si], 
             label = "s =" + str(s), marker = "*")
plt.title("Relative Frobenius error")
plt.xlabel("l")
plt.ylabel("Relative Frobenius error")  
plt.legend()
plt.savefig(pathPlots + matName + "_RelErrorsFro_perL" + ".png" )


# # For a fix value of l plot the point wise error two different s for all ps, one plot per p
# l = ls[0]
# colorsPerPiSS = [["#fac92c", "#c7b26d"], 
#                  ["#2178ae", "#14405b"], 
#                  ["#ef3c23", "#85271a"],
#                  ["#f7b0be", "#975e6a"]]
# for pi in range(len(ps)):
#     plt.figure()
#     pltF(ind, SA, c = "black", label = "$\sigma_{i}(A)$")
#     p = ps[pi]
#     pltF(ind, meanSigmas[pi, 0, 0, :], 
#                c = colorsPerPiSS[pi][0],
#                label = "p = " + p + " s = " + str(ss[0]) )
#     pltF(ind, meanSigmas[pi, 0, 1, :], 
#                c = colorsPerPiSS[pi][1],
#                label = "p = " + p + " s = " + str(ss[2]) )
#     plt.title("Sketched singular values, l = " + str(l) + ", p = " + p)
#     plt.xlabel("i")
#     plt.ylabel("$\sigma_{i}(\Omega A)$")
#     plt.legend()
#     if ylog:
#         plt.yscale('log')
#     plt.ylim(0.8*minSigma, 1.2*maxSigma)
#     plt.savefig(pathPlots + matName + "_MeanSketchedSigma_s_l"+str(l) + "p" + p + ".png" )     


# # For a fix value of l plot two different s for all ps all in the same plot
# l = ls[0]
# plt.figure()
# pltF(ind, SA, c = "black", label = "$\sigma_{i}(A)$")
# for pi in range(len(ps)):
#     p = ps[pi]
#     pltF(ind, meanSigmas[pi, 0, 0, :], 
#                c = colorsPerPiSS[pi][0],
#                label = "p = " + p + " s = " + str(ss[0]) )
#     pltF(ind, meanSigmas[pi, 0, 1, :], 
#                c = colorsPerPiSS[pi][1],
#                label = "p = " + p + " s = " + str(ss[2]) )
# plt.title("Sketched singular values, l = " + str(l))
# plt.xlabel("i")
# plt.ylabel("$\sigma_{i}(\Omega A)$")
# plt.legend()
# if ylog:
#     plt.yscale('log')
# plt.ylim(0.8*minSigma, 1.2*maxSigma)
# plt.savefig(pathPlots + matName + "_MeanSketchedSigma_p_s_l"+str(l) + ".png" )


# # For a fix value of l plot two different s for all ps all in the same plot and variance
# l = ls[0]
# plt.figure()
# pltF(ind, SA, c = "black", label = "$\sigma_{i}(A)$")
# for pi in range(len(ps)):
#     p = ps[pi]
#     pltF(ind, meanSigmas[pi, 0, 0, :], 
#                c = colorsPerPiSS[pi][0],
#                label = "p = " + p + " s = " + str(ss[0]) )
#     plt.fill_between(ind, meanSigmas[pi, 0, 0, :] - varSigmas[pi, 0, 0, :],
#                      meanSigmas[pi, 0, 0, :] + varSigmas[pi, 0, 0, :],
#                       facecolor =  colorsPerPiSS[pi][0], edgecolor = colorsPerPiSS[pi][0],
#                       alpha = 0.25, linewidth = 0)
#     pltF(ind, meanSigmas[pi, 0, 1, :], 
#                c = colorsPerPiSS[pi][1],
#                label = "p = " + p + " s = " + str(ss[2]) )
#     plt.fill_between(ind, meanSigmas[pi, 0, 1, :] - varSigmas[pi, 0, 1, :],
#                      meanSigmas[pi, 0, 1, :] + varSigmas[pi, 0, 1, :],
#                       facecolor =  colorsPerPiSS[pi][1], edgecolor = colorsPerPiSS[pi][1],
#                       alpha = 0.25, linewidth = 0)
# plt.title("Sketched singular values, l = " + str(l))
# plt.xlabel("i")
# plt.ylabel("$\sigma_{i}(\Omega A)$")
# plt.legend()
# if ylog:
#     plt.yscale('log')
# plt.ylim(0.8*minSigma, 1.2*maxSigma)
# plt.savefig(pathPlots + matName + "_SketchedSigma_p_s_l"+str(l) + ".png" )



# # For a fix value of l and a fix value of s plot for all ps in the same plot
# colorsPerPi
# plt.figure()
# pltF(ind, SA, c = "black", label = "$\sigma_{i}(A)$")
# for pi in range(len(ps)):
#     p = ps[pi]
#     pltF(ind, meanSigmas[pi, 0, 1, :], c = colorsPerPi[pi],
#                label = "p = " + p)
# plt.title("Sketched singular values, l = " + str(l) + " s = " + str(ss[2]) )
# plt.xlabel("i")
# plt.ylabel("$\sigma_{i}(\Omega A)$")
# plt.legend()
# if ylog:
#     plt.yscale('log')
# plt.ylim(0.8*minSigma, 1.2*maxSigma)
# plt.savefig(pathPlots + matName + "_MeanSketchedSigma_p_l"+str(l) + "s" + str(ss[2]) + ".png" )


# # For a fix value of l and a fix value of s plot for all ps and variance in the same plot
# colorsPerPi
# plt.figure()
# pltF(ind, SA, c = "black", label = "$\sigma_{i}(A)$")
# for pi in range(len(ps)):
#     p = ps[pi]
#     pltF(ind, meanSigmas[pi, 0, 1, :], c = colorsPerPi[pi],
#                label = "p = " + p)
#     plt.fill_between(ind, meanSigmas[pi, 0, 1, :] - varSigmas[pi, 0, 1, :],
#                      meanSigmas[pi, 0, 1, :] + varSigmas[pi, 0, 1, :],
#                     facecolor =  colorsPerPi[pi], edgecolor = colorsPerPi[pi],
#                     alpha = 0.25, linewidth = 0)
# plt.title("Sketched singular values, l = " + str(l) + " s = " + str(ss[2]) )
# plt.xlabel("i")
# plt.ylabel("$\sigma_{i}(\Omega A)$")
# plt.legend()
# if ylog:
#     plt.yscale('log')
# plt.ylim(0.8*minSigma, 1.2*maxSigma)
# plt.savefig(pathPlots + matName + "_SketchedSigma_p_l"+str(l) + "s" + str(ss[2]) + ".png" )



### Plot sketching times
plt.figure()
si = 1
times_to_plot = np.zeros((nl, len(ps)))
for pi in range(len(ps)):
    p = ps[pi]
    times_here = np.array(dataEmbedding[p]["times"])
    times_to_plot[:, pi] = times_here[:, si]

ps_int = np.array(ps, dtype = int)
for li in range(nl):
    plt.plot(ps_int, times_to_plot[li, :], c = colorsPerPi[li],
             label = "l = " + str(ls[li]) )
plt.title("Average run times, m =" + str(m) + ", n = " + str(n) + " s = " + str(ss[si]))
plt.xlabel("p")
plt.ylabel("s")
plt.legend()
if ylog:
    plt.yscale('log')
plt.savefig(pathPlots + matName + "_times_s" + str(ss[si])  + ".png" )





# ##########################
# ######## IF NECESSARY
# # Plot Gaussian just for comparison
# from tests.createTestMatrices import create_A3
# from numpy.linalg import svd
# m, n = 2**15, 90
# A, _ = create_A3(m,n)

# # Plot mean
# plt.figure()
# pltF(ind, SA, c = "black", label = "$\sigma_{i}(A)$")
# for li in range(nl):
#     l = ls[li]
#     SGA_mat = np.zeros((nExp, n))
#     for k in range(nExp):
#         np.random.seed(166297+k*10)
#         G = (1/sqrt(l))*np.random.normal(size = (l, m))
#         _, SGA, _ = svd(G@A, full_matrices = False)
#         SGA_mat[k, :] = SGA
#     pltF(ind, np.mean(SGA_mat, axis = 0), c = colorsPerLi[li], label = "l = " + str(l), linewidth = 0.8 )
# plt.title("Sketched singular values using Gaussian matrix")
# plt.xlabel("i")
# plt.ylabel("$\sigma_{i}(\Omega A)$")
# plt.legend()
# plt.savefig(pathPlots + matName + "_GaussianMeanSketchedSigma.png" )


# # Plot mean and variance
# plt.figure()
# pltF(ind, SA, c = "black", label = "$\sigma_{i}(A)$")
# for li in range(nl):
#     l = ls[li]
#     SGA_mat = np.zeros((nExp, n))
#     for k in range(nExp):
#         np.random.seed(166297+k*10)
#         G = (1/sqrt(l))*np.random.normal(size = (l, m))
#         _, SGA, _ = svd(G@A, full_matrices = False)
#         #pltF(ind, SGA, c = colorsPerLi[li], alpha = 0.6)
#         SGA_mat[k, :] = SGA
#     meanSigmas = np.mean(SGA_mat, axis = 0)
#     devSigmas = 2*np.sqrt(np.var(SGA_mat, axis = 0, mean = meanSigmas))
#     pltF(ind, meanSigmas, c = colorsPerLi[li], label = "l = " + str(l) )
#     plt.fill_between(ind, meanSigmas - devSigmas, meanSigmas + devSigmas,
#                      facecolor = colorsPerLi[li], edgecolor = colorsPerLi[li],
#                       alpha = 0.25, linewidth = 0 )
# plt.title("Sketched singular values using Gaussian matrix")
# plt.xlabel("i")
# plt.ylabel("$\sigma_{i}(\Omega A)$")
# plt.legend()
# plt.savefig(pathPlots + matName + "_GaussianSketchedSigma.png" )

# # Zoom to mean and variance top singular values
# plt.figure()
# pltF(ind[0:10], SA[0:10], c = "black", label = "$\sigma_{i}(A)$")
# for li in range(nl):
#     l = ls[li]
#     SGA_mat = np.zeros((nExp, n))
#     for k in range(nExp):
#         np.random.seed(166297+k*10)
#         G = (1/sqrt(l))*np.random.normal(size = (l, m))
#         _, SGA, _ = svd(G@A, full_matrices = False)
#         #pltF(ind, SGA, c = colorsPerLi[li], alpha = 0.6)
#         SGA_mat[k, :] = SGA
#     meanSigmas = np.mean(SGA_mat, axis = 0)
#     devSigmas = 2*np.sqrt(np.var(SGA_mat, axis = 0, mean = meanSigmas))
#     pltF(ind[0:10], meanSigmas[0:10], c = colorsPerLi[li], label = "l = " + str(l) )
#     plt.fill_between(ind[0:10], meanSigmas[0:10] - devSigmas[0:10], 
#                      meanSigmas[0:10] + devSigmas[0:10],
#                      facecolor = colorsPerLi[li], edgecolor = colorsPerLi[li],
#                       alpha = 0.25, linewidth = 0 )
# plt.title("Sketched singular values using Gaussian matrix")
# plt.xlabel("i")
# plt.ylabel("$\sigma_{i}(\Omega A)$")
# plt.legend()
# plt.savefig(pathPlots + matName + "_ZOOM1GaussianSketchedSigma.png" )

# # Zoom to mean and variance last singular values
# plt.figure()
# pltF(ind[-10:], SA[-10:], c = "black", label = "$\sigma_{i}(A)$")
# for li in range(nl):
#     l = ls[li]
#     SGA_mat = np.zeros((nExp, n))
#     for k in range(nExp):
#         np.random.seed(166297+k*10)
#         G = (1/sqrt(l))*np.random.normal(size = (l, m))
#         _, SGA, _ = svd(G@A, full_matrices = False)
#         #pltF(ind, SGA, c = colorsPerLi[li], alpha = 0.6)
#         SGA_mat[k, :] = SGA
#     meanSigmas = np.mean(SGA_mat, axis = 0)
#     devSigmas = 2*np.sqrt(np.var(SGA_mat, axis = 0, mean = meanSigmas))
#     pltF(ind[-10:], meanSigmas[-10:], c = colorsPerLi[li], label = "l = " + str(l) )
#     plt.fill_between(ind[-10:], meanSigmas[-10:] - devSigmas[-10:], 
#                      meanSigmas[-10:] + devSigmas[-10:],
#                      facecolor = colorsPerLi[li], edgecolor = colorsPerLi[li],
#                       alpha = 0.25, linewidth = 0 )
# plt.title("Sketched singular values using Gaussian matrix")
# plt.xlabel("i")
# plt.ylabel("$\sigma_{i}(\Omega A)$")
# plt.legend()
# plt.savefig(pathPlots + matName + "_ZOOM2GaussianSketchedSigma.png" )


# 1D-rkw: for each p, point wise error of the singular values for every nRounds (light to dark
# purple), c-hrht with the same l and s for reference (fix l = ls[0], s = ss[si_rkw])
si_rkw = 0
colsRkw = plt.cm.Purples(np.linspace(0.45, 0.95, max(len(rkwFactors), 1)))
for pi in range(len(ps)):
    p = ps[pi]
    l = ls[0]
    if not any("Sigma " + str(l) + " " + rkw_tag(f) in dataEmbedding[p] for f in rkwFactors):
        continue
    plt.figure()
    pltF(ind, np.abs(meanSigmas[pi, 0, si_rkw, :] - SA)/SA, c = "black", linewidth = 0.8, linestyle = "--",
         label = "c-hrht l = " + str(l) + " s = " + str(ss[si_rkw]) )
    for i_f, f in enumerate(rkwFactors):
        keyRkw = "Sigma " + str(l) + " " + rkw_tag(f)
        if keyRkw not in dataEmbedding[p]:
            continue
        meanRkw = np.mean( np.array(dataEmbedding[p][keyRkw])[:, si_rkw, :], axis = 0 )
        pltF(ind, np.abs(meanRkw - SA)/SA, c = colsRkw[i_f], linewidth = 0.8,
             label = "rkw " + str(f) + " $r \\log r$, l = " + str(l) + " s = " + str(ss[si_rkw]) )
    plt.title("Errors in singular values, 1D-rkw, p = " + str(p))
    plt.xlabel("i")
    plt.ylabel("$|\\sigma_{i}(\\Omega A) - \\sigma_{i}(A)| / \\sigma_{i}(A)$")
    plt.legend()
    if ylog:
        plt.yscale('log')
    plt.savefig(pathPlots + matName + "_MeanErrorsSigma_rkw_p"+str(p) + ".png" )
