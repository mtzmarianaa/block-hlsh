### Plot results from Nystrom testing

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
pathPlots = "/Users/mmartine/Library/Mobile Documents/com~apple~CloudDocs/Documents/Documents - Mariana’s MacBook Pro/EPFL/Block HRHT/Figures/ExperimentsNystrom/"

import numpy as np
import matplotlib.pyplot as plt
import json
from src.block_hlsh.utils import colorFader

inName = "Nystrom_YPMSD_7**10_8192"

# Read data
filePathIn = "./data/Nystrom/" + inName + ".json"
dataNystrom = json.load(filePathIn)
matName = dataNystrom["Matrix name"]

ps = list(dataNystrom.keys())[2:]
ls = dataNystrom[ps[0]]['ls']

maxErr = np.max( np.array( [ np.mean( dataNystrom[p][ str(ls[0])]["Errors Approx Ranks"], 
                                     axis = 0) for p in ps] ) )
colorsPerLi = colorFader("#003eff", "#581845", len(ls))
colorsPerPi = ["#fac92c", "#2178ae", "#ef3c23", "#f7b0be"]

# For each p we plot separately, varying l and the approximation rank
for pi in range(len(ps)):
    p = ps[pi]
    plt.figure()
    for li in range(len(ls)):
        l = ls[li]
        meanError = np.mean( dataNystrom[p][str(l)]["Errors Approx Ranks"], axis = 0 )
        plt.plot( dataNystrom[p][str(l)]["Ranks"], meanError, c = colorsPerLi[li], 
                 marker = "*", label = "l = " + str(l) )
    plt.title("Rank k approximation using Nystrom, p = " + p)
    plt.xlabel("Approximation rank")
    plt.ylabel("Relative l2 error")
    plt.legend()
    plt.ylim(0, 1.1*maxErr)
    plt.savefig(pathPlots + matName + "_MeanErrorsApproxRankDifferent_l_p"+p)


ranks_p = dataNystrom[p][str(ls[1])]["Ranks"]
meanErrors_p = np.zeros((len(ps), len(ranks_p)))
varErrors_p = np.zeros((len(ps), len(ranks_p)))
for pi in range(len(ps)):
    p = ps[pi]
    meanErrors_p[pi, :] = np.mean( dataNystrom[p][str(ls[1])]["Errors Approx Ranks"], axis = 0 )
    varErrors_p[pi, :] = np.var( dataNystrom[p][str(ls[1])]["Errors Approx Ranks"], axis = 0 )

# For a fix l we plot the approximation rank vs mean error
plt.figure()
for pi in range(len(ps)):
    p = ps[pi]
    plt.plot( ranks_p, meanErrors_p[pi, :], c = colorsPerPi[pi], 
                 marker = "*", label = "p = " + str(p) )
plt.title("Rank k approximation using Nystrom, l = " + str(ls[1]))
plt.xlabel("Approximation rank")
plt.ylabel("Relative l2 error")
plt.legend()
plt.ylim(0, 1.1*maxErr)
plt.savefig(pathPlots + matName + "_MeanErrorsApproxRankDifferent_p_l"+str(ls[1]))

# For a fix l we plot the approximation rank vs all errors
plt.figure()
for pi in range(len(ps)):
    p = ps[pi]
    rks = dataNystrom[p][str(ls[1])]["Ranks"]
    # Plot the mean
    plt.plot( rks, meanErrors_p[pi, :], c = colorsPerPi[pi], 
                 marker = "*", label = "p = " + str(p) )
    # Plot the variance transparent
    plt.fill_between( rks, meanErrors_p[pi, :] - varErrors_p[pi, :], 
                     meanErrors_p[pi, :] + varErrors_p[pi, :], 
                     facecolor = colorsPerPi[pi], alpha = 0.25,
                     edgecolor = colorsPerPi[pi], linewidth = 0)
plt.title("Rank k approximation using Nystrom, l = " + str(ls[1]))
plt.xlabel("Approximation rank")
plt.ylabel("Relative l2 error")
plt.legend()
plt.ylim(0, 1.1*maxErr)
plt.savefig(pathPlots + matName + "_ErrorsApproxRankDifferent_p_l"+str(ls[1]))
