import numpy as np
import matplotlib.pyplot as plt
from math import sqrt
import json


ps = [1, 2, 4, 8]
c_ps = ["#003eff", "#FF5733", "#900C3F", "#581845"]
nP = len(ps)
pathPlots = "/Users/mmartine/Library/Mobile Documents/com~apple~CloudDocs/Documents/Documents - Mariana’s MacBook Pro/EPFL/Block HRHT/Figures/ExperimentsLeverageScores/"
plt.rcParams.update({
    "text.usetex": True
})

plotLevGaps = True # If plot information regarding leverage scores gaps
plotSVDH = False # If plot the singular values of the preconditioner
plotSPrecond = True # If plot the singular values of \hat{H}V and S\hat{H}V
plotGauss = True # If true plot information regarding GV, G being a Gaussian matrix

def plotLevGapsInfo(ps, data, i, title, max_lossOrth, Gauss = False):
    '''
    Plots the leverage score gaps and loss of orthogonality of \hat{H}V
    '''
    # Gaps
    plt.figure()
    plt.plot( ps, data[1, :], label = "lev gap $V_{"+ str(i) + "}$", marker = "*", c = "#00ffe8")
    if Gauss == 'Gauss':
        plt.plot( ps, data[2, :], label = "lev gap $GV_{"+ str(i) + "}$", marker = "*", c = "#009eff")
        plt.plot( ps, data[3, :], label = "row norms gap $GV_{"+ str(i) + "}$", marker = "*", c = "#900032")
    elif Gauss == 'dGaussHat' or Gauss == 'dG':
        plt.plot( ps, data[2, :], label = "lev gap $\hat{G}\hat{H}V_{"+ str(i) + "}$", marker = "*", c = "#009eff")
        plt.plot( ps, data[3, :], label = "row norms gap $\hat{G}\hat{H}V_{"+ str(i) + "}$", marker = "*", c = "#900032")
    else:
        plt.plot( ps, data[2, :], label = "lev gap $\hat{H}V_{"+ str(i) + "}$", marker = "*", c = "#009eff")
        plt.plot( ps, data[3, :], label = "row norms gap $\hat{H}V_{"+ str(i) + "}$", marker = "*", c = "#900032")
    plt.ylim([0,1.05])
    plt.xlabel("p")
    plt.ylabel("Gap")
    plt.legend()
    if Gauss == 'Gauss':
        plt.savefig(pathPlots + "gaps_VGauss" + str(i) + ".png")
        plt.title("Gaps for Gaussian," + title)
    elif Gauss == 'dGaussHat' or Gauss == 'dG':
        plt.savefig(pathPlots + "gaps_VdGaussHat" + str(i) + ".png")
        plt.title("Gaps for \hat{G}\hat{H}V," + title)
    else:
        plt.savefig(pathPlots + "gaps_V" + str(i) + ".png")
        plt.title("Gaps for " + title)
    # Loss in orthogonality
    plt.figure()
    plt.plot( ps, data[0, :], marker = "*", c = "#900032")
    plt.ylim([0, max_lossOrth + 0.05])
    plt.xlabel("p")
    plt.ylabel("Loss in orthogonality")
    if Gauss == 'Gauss' or Gauss = 'g':
        plt.title("Loss in orthogonality $GV_{" + str(i) + "}$")
        plt.savefig(pathPlots + "orthLoss_VGauss" + str(i) + ".png")
    elif Gauss == 'dGaussHat' or Gauss == 'dG':
        plt.title("Loss in orthogonality $\hat{G}\hat{H}V_{" + str(i) + "}$")
        plt.savefig(pathPlots + "orthLoss_VdGaussHat" + str(i) + ".png")
    else:
        plt.title("Loss in orthogonality $\hat{H}V_{" + str(i) + "}$")
        plt.savefig(pathPlots + "orthLoss_V" + str(i) + ".png")

def plotSInfo(ps, dataSU, datahashSU, i, title, max_singV, n, Gauss = False):
    '''
    Plot the singular values of the preconditioned matrix and the hashed preconditioned matrix
    for each different amounts of processors.
    '''
    # Just preconditioned matrix
    plt.figure()
    nP = len(ps)
    for k in range(nP):
        p = ps[k]
        SU_p = dataSU[k]
        plt.plot(np.arange(len(SU_p)), SU_p, label = p, c = c_ps[k])
    plt.hlines(y = 1.0, color = "#666666", linestyle='--', label = "$\sigma_{i} = 0$", xmax=n, xmin = 0)
    plt.title("$\sigma_{i}$ for" + title)
    plt.xlabel("i")
    plt.legend()
    plt.xlim(0, n )
    plt.ylim(0, max_singV + 0.05)
    if Gauss == 'Gauss' or Gauss == 'g':
        plt.ylabel("$\sigma_{i}(GV_{"+ str(i) + "})$")
        plt.savefig(pathPlots + "SPrecond_VGauss" + str(i) + ".png")
    elif Gauss == 'dGaussHat' or Gauss == 'dG':
        plt.ylabel("$\sigma_{i}(\hat{G}\hat{G}V_{"+ str(i) + "})$")
        plt.savefig(pathPlots + "SPrecond_VdGaussHat" + str(i) + ".png")
    else:
        plt.ylabel("$\sigma_{i}(\hat{H}V_{"+ str(i) + "})$")
        plt.savefig(pathPlots + "SPrecond_V" + str(i) + ".png")
    # Hashed and preconditioned matrix
    plt.figure()
    nP = len(ps)
    for k in range(nP):
        p = ps[k]
        hashSU_p = datahashSU[k]
        plt.plot(np.arange(len(hashSU_p)), hashSU_p, label = p, c = c_ps[k])
    plt.hlines(y = 1.0, color = "#666666", linestyle='--', label = "$\sigma_{i} = 0$", xmax=n, xmin = 0)
    plt.title("$\sigma_{i}$ for" + title)
    plt.xlabel("i")
    plt.legend()
    plt.xlim(0, n )
    plt.ylim(0, max_singV + 0.05)
    if Gauss == 'Gauss' or Gauss == 'g':
        plt.ylabel("$\sigma_{i}(GV_{"+ str(i) + "})$")
        plt.savefig(pathPlots + "hashSPrecond_VGauss" + str(i) + ".png")
    elif Gauss == 'dGaussHat' or Gauss == 'dG':
        plt.ylabel("$\sigma_{i}(\hat{G}\hat{H}V_{"+ str(i) + "})$")
        plt.savefig(pathPlots + "hashSPrecond_VdGaussHat" + str(i) + ".png")
    else:
        plt.ylabel("$\sigma_{i}(\hat{H}V_{"+ str(i) + "})$")
        plt.savefig(pathPlots + "hashSPrecond_V" + str(i) + ".png")
    plt.close("all")

##########################################
#################
### Set up things
# Set up the dictionary dataLevGaps with info for leverage gaps
if plotLevGaps:
    # Load the data we have
    with open('./data/levGap' + str(ps[0]) + '.json', 'r') as f:
        data = json.load(f)
    tests = data["tests"] # Names of matrices we tested on
    listDes = data["test desc"] # Description of what those matrices are
    m = data["m"]
    n = data["n"]
    dataLevGaps = {}
    max_lossOrth = 0.0
    max_lossOrthGauss = 0.0
    # Set up, declare the dictionary we're going to use
    for i in range(nP):
        p = ps[i]
        p_st = "p" + str(p)
        # Subdictionary for each number of processors
        dataLevGaps[p_st] = {}
        ## Sub sub dictionary for each test matrix
        for k in range(len(tests)):
            dataLevGaps[p_st]["V"+str(tests[k])] = {}
    # Fill in that dictionary
    for i in range(nP):
        p = ps[i]
        p_st = "p"+str(p)
        with open('./data/levGap' + str(p) + '.json', 'r') as f:
            data = json.load(f)
        for k in range(len(tests)):
            dataLevGaps[p_st]["V"+str(tests[k])]["Orth loss"] = data["V"+str(tests[k])][0]
            dataLevGaps[p_st]["V"+str(tests[k])]["levGap_V"] = data["V"+str(tests[k])][1]
            dataLevGaps[p_st]["V"+str(tests[k])]["levGap_U"] = data["V"+str(tests[k])][2]
            dataLevGaps[p_st]["V"+str(tests[k])]["normsGap"] = data["V"+str(tests[k])][3]
        # Calculate the maximum loss in orthogonality to make plots comparable
        max_lossOrth_here = np.max( np.array([dataLevGaps[p_st][subsubdict]["Orth loss"] for subsubdict in dataLevGaps[p_st] ] ) )
        max_lossOrth = max(max_lossOrth, max_lossOrth_here )

# Set up the dictionaries dataSU and datahashSU for the singular values
if plotSPrecond:
    # Declare the dictionaries to use
    with open('./data/dataSU_' + str(ps[0]) + '.json', 'r') as f:
        data = json.load(f)
    tests = data["tests"] # Names of matrices we tested on
    listDes = data["test desc"] # Description of what those matrices are
    m = data["m"]
    n = data["n"]
    dataSU = {}
    datahashSU = {}
    max_singV = 1.0
    max_singVGauss = 1.0
    for i in range(nP):
        p = ps[i]
        p_st = "p" + str(p)
        # Subdictionary for each number of processors
        dataSU[p_st] = {}
        datahashSU[p_st] = {}
        ## Sub sub dictionary for each test matrix
        for k in range(len(tests)):
            dataSU[p_st]["V"+str(tests[k])] = {}
            datahashSU[p_st]["V"+str(tests[k])] = {}
    # Fill in those dictionaries
    for i in range(nP):
        p = ps[i]
        p_st = "p" + str(p)
        with open('./data/dataSU_' + str(p) + '.json', 'r') as f:
            fileSU = json.load(f)
        with open('./data/datahashSU_' + str(p) + '.json', 'r') as f:
            filehashSU = json.load(f)
        for k in range(len(tests)):
            dataSU[p_st]["V"+str(tests[k])] = fileSU["V"+str(tests[k])]
            datahashSU[p_st]["V"+str(tests[k])] = filehashSU["V"+str(tests[k])]
        # To make plots comparable calculate the maximum singular value
        max_singV_here = np.max( np.array( [ [dataSU[p_st][subsubdict] for subsubdict in dataSU[p_st] ], 
                                             [datahashSU[p_st][subsubdict] for subsubdict in datahashSU[p_st] ]] ) )
        max_singV = max(max_singV, max_singV_here )


### Set up things GAUSSIAN
# Set up the dictionary dataLevGaps with info for leverage gaps
if plotLevGaps and plotGauss:
    # Load the data we have
    with open('./data/levGapGauss' + str(ps[0]) + '.json', 'r') as f:
        data = json.load(f)
    tests = data["tests"] # Names of matrices we tested on
    listDes = data["test desc"] # Description of what those matrices are
    m = data["m"]
    n = data["n"]
    dataLevGapsGauss = {}
    max_lossOrthGauss = 0.0
    # Set up, declare the dictionary we're going to use
    for i in range(nP):
        p = ps[i]
        p_st = "p" + str(p)
        # Subdictionary for each number of processors
        dataLevGapsGauss[p_st] = {}
        ## Sub sub dictionary for each test matrix
        for k in range(len(tests)):
            dataLevGapsGauss[p_st]["V"+str(tests[k])] = {}
    # Fill in that dictionary
    for i in range(nP):
        p = ps[i]
        p_st = "p"+str(p)
        with open('./data/levGapGauss' + str(p) + '.json', 'r') as f:
            data = json.load(f)
        for k in range(len(tests)):
            dataLevGapsGauss[p_st]["V"+str(tests[k])]["Orth loss"] = data["V"+str(tests[k])][0]
            dataLevGapsGauss[p_st]["V"+str(tests[k])]["levGap_V"] = data["V"+str(tests[k])][1]
            dataLevGapsGauss[p_st]["V"+str(tests[k])]["levGap_U"] = data["V"+str(tests[k])][2]
            dataLevGapsGauss[p_st]["V"+str(tests[k])]["normsGap"] = data["V"+str(tests[k])][3]
        # Calculate the maximum loss in orthogonality to make plots comparable
        max_lossOrth_here = np.max( np.array([dataLevGapsGauss[p_st][subsubdict]["Orth loss"] for subsubdict in dataLevGapsGauss[p_st] ] ) )
        max_lossOrthGauss = max(max_lossOrthGauss, max_lossOrth_here )

# Set up the dictionaries dataSU and datahashSU for the singular values
if plotSPrecond and plotGauss:
    # Declare the dictionaries to use
    with open('./data/dataSUGauss_' + str(ps[0]) + '.json', 'r') as f:
        data = json.load(f)
    tests = data["tests"] # Names of matrices we tested on
    listDes = data["test desc"] # Description of what those matrices are
    m = data["m"]
    n = data["n"]
    dataSUGauss = {}
    datahashSUGauss = {}
    max_singVGauss = 1.0
    for i in range(nP):
        p = ps[i]
        p_st = "p" + str(p)
        # Subdictionary for each number of processors
        dataSUGauss[p_st] = {}
        datahashSUGauss[p_st] = {}
        ## Sub sub dictionary for each test matrix
        for k in range(len(tests)):
            dataSUGauss[p_st]["V"+str(tests[k])] = {}
            datahashSUGauss[p_st]["V"+str(tests[k])] = {}
    # Fill in those dictionaries
    for i in range(nP):
        p = ps[i]
        p_st = "p" + str(p)
        with open('./data/dataSUGauss_' + str(p) + '.json', 'r') as f:
            fileSU = json.load(f)
        with open('./data/datahashSUGauss_' + str(p) + '.json', 'r') as f:
            filehashSU = json.load(f)
        for k in range(len(tests)):
            dataSUGauss[p_st]["V"+str(tests[k])] = fileSU["V"+str(tests[k])]
            datahashSUGauss[p_st]["V"+str(tests[k])] = filehashSU["V"+str(tests[k])]
        # To make plots comparable calculate the maximum singular value
        max_singV_here = np.max( np.array( [ [dataSUGauss[p_st][subsubdict] for subsubdict in dataSUGauss[p_st] ], 
                                             [datahashSUGauss[p_st][subsubdict] for subsubdict in datahashSUGauss[p_st] ]] ) )
        max_singVGauss = max(max_singVGauss, max_singV_here )

##########################################
# Plot using the set up dictionaries and pre defined functions
if plotLevGaps:
    max_lossOrth = max(max_lossOrth, max_lossOrthGauss)
    for i in range(len(tests)):
        Vi = "V" + str(tests[i])
        dataPlot = np.array( [ [dataLevGaps[key][Vi]["Orth loss"] for key in dataLevGaps ],
                            [dataLevGaps[key][Vi]["levGap_V"] for key in dataLevGaps ],
                            [dataLevGaps[key][Vi]["levGap_U"] for key in dataLevGaps ],
                            [dataLevGaps[key][Vi]["normsGap"] for key in dataLevGaps ] ] )
        plotLevGapsInfo(ps, dataPlot, tests[i], listDes[i], max_lossOrth)
    if plotGauss:
        for i in range(len(tests)):
            Vi = "V" + str(tests[i])
            dataPlotGauss = np.array( [ [dataLevGapsGauss[key][Vi]["Orth loss"] for key in dataLevGapsGauss ],
                                [dataLevGapsGauss[key][Vi]["levGap_V"] for key in dataLevGapsGauss ],
                                [dataLevGapsGauss[key][Vi]["levGap_U"] for key in dataLevGapsGauss ],
                                [dataLevGapsGauss[key][Vi]["normsGap"] for key in dataLevGapsGauss ] ] )
            plotLevGapsInfo(ps, dataPlotGauss, tests[i], listDes[i], max_lossOrth, Gauss = True)

if plotSPrecond:
    max_singV = max(max_singV, max_singVGauss)
    for i in range(len(tests)):
        Vi = "V" + str(tests[i])
        dataSU_plot = [ dataSU[key][Vi] for key in dataSU ]
        datahashSU_plot = [ datahashSU[key][Vi] for key in datahashSU ]
        plotSInfo(ps, dataSU_plot, datahashSU_plot, tests[i], listDes[i], max_singV, n)
    if plotGauss:
        for i in range(len(tests)):
            Vi = "V" + str(tests[i])
            dataSUGauss_plot = [ dataSUGauss[key][Vi] for key in dataSUGauss ]
            datahashSUGauss_plot = [ datahashSUGauss[key][Vi] for key in datahashSUGauss ]
            plotSInfo(ps, dataSUGauss_plot, datahashSUGauss_plot, tests[i], listDes[i], max_singV, n, Gauss = True)
    
    


