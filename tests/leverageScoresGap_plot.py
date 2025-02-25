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
plotdGaussHat = True # Id true plot information regarding $\hat{G}\hat{H}V$

def plotLevGapsInfo(ps, data, i, title, max_lossOrth, Gauss = False, nExp = 1):
    '''
    Plots the leverage score gaps and loss of orthogonality of \hat{H}V
    '''
    transp = 1/(nExp**0.3)
    if nExp == 1:
        data = data.reshape((4, len(ps), 1))
    # Gaps
    plt.figure()
    for i in range(nExp):
        plt.plot( ps, data[1, :, i], label = "lev gap $V_{"+ str(i) + "}$", marker = "*", c = "#00ffe8", alpha = transp)
    if Gauss == 'Gauss':
        for i in range(nExp):
            plt.plot( ps, data[2, :, i], label = "lev gap $GV_{"+ str(i) + "}$", marker = "*", c = "#009eff", alpha = transp)
            plt.plot( ps, data[3, :, i], label = "row norms gap $GV_{"+ str(i) + "}$", marker = "*", c = "#900032", alpha = transp)
    elif Gauss == 'dGaussHat' or Gauss == 'dG':
        for i in range(nExp):
            plt.plot( ps, data[2, :, i], label = "lev gap $\hat{G}\hat{H}V_{"+ str(i) + "}$", marker = "*", c = "#009eff", alpha = transp)
            plt.plot( ps, data[3, :, i], label = "row norms gap $\hat{G}\hat{H}V_{"+ str(i) + "}$", marker = "*", c = "#900032", alpha = transp)
    else:
        for i in range(nExp):
            plt.plot( ps, data[2, :, i], label = "lev gap $\hat{H}V_{"+ str(i) + "}$", marker = "*", c = "#009eff", alpha = transp)
            plt.plot( ps, data[3, :, i], label = "row norms gap $\hat{H}V_{"+ str(i) + "}$", marker = "*", c = "#900032", alpha = transp)
    plt.ylim([0,1.05])
    plt.xlabel("p")
    plt.ylabel("Gap")
    plt.legend()
    if Gauss == 'Gauss':
        plt.title("Gaps for Gaussian," + title)
        plt.savefig(pathPlots + "gaps_VGauss" + str(i) + ".png")
    elif Gauss == 'dGaussHat' or Gauss == 'dG':
        plt.title("Gaps for $\hat{G}\hat{H}V$," + title)
        plt.savefig(pathPlots + "gaps_VdGaussHat" + str(i) + ".png")
    else:
        plt.title("Gaps for " + title)
        plt.savefig(pathPlots + "gaps_V" + str(i) + ".png")
    # Loss in orthogonality
    plt.figure()
    for i in range(nExp):
        plt.plot( ps, data[0, :, i], marker = "*", c = "#900032", alpha = transp)
    plt.ylim([0, max_lossOrth + 0.05])
    plt.xlabel("p")
    plt.ylabel("Loss in orthogonality")
    if Gauss == 'Gauss' or Gauss == 'g':
        plt.title("Loss in orthogonality $GV_{" + str(i) + "}$")
        plt.savefig(pathPlots + "orthLoss_VGauss" + str(i) + ".png")
    elif Gauss == 'dGaussHat' or Gauss == 'dG':
        plt.title("Loss in orthogonality $\hat{G}\hat{H}V_{" + str(i) + "}$")
        plt.savefig(pathPlots + "orthLoss_VdGaussHat" + str(i) + ".png")
    else:
        plt.title("Loss in orthogonality $\hat{H}V_{" + str(i) + "}$")
        plt.savefig(pathPlots + "orthLoss_V" + str(i) + ".png")

def plotSInfo(ps, dataSU, datahashSU, i, title, max_singV, n, Gauss = False, nExp = 1):
    '''
    Plot the singular values of the preconditioned matrix and the hashed preconditioned matrix
    for each different amounts of processors.
    '''
    transp = 1/(nExp**0.3)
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
max_lossOrth = 0.0
max_lossOrthGauss = 0.0
max_lossOrthdGaussHat = 0.0
max_singV = 1.0
max_singVGauss = 1.0
max_singVdGaussHat = 1.0

def setLevGapsInfo(ps, type):
    '''
    Set up the necessary directories for the leverage scores info.
    '''
    if type == 'randHadamard' or type == 'rHad':
        sF = ''
    elif type == 'Gauss' or type == 'g':
        sF = "Gauss"
    elif type == 'dGaussHat' or type == 'dG':
        sF = 'dGaussHat'
    with open('./data/levGap' + sF + str(ps[0]) + '.json', 'r') as f:
        data = json.load(f)
    dataLevGaps = {}
    dataLevGaps["test desc"] = data["test desc"]
    dataLevGaps["tests"] = data["tests"]
    tests = dataLevGaps["tests"]
    dataLevGaps["nExp"] = data.pop("nExp", 1)
    max_lossOrthHere = 0.0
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
        with open('./data/levGap' + sF + str(p) + '.json', 'r') as f:
            data = json.load(f)
        for k in range(len(tests)):
            dataLevGaps[p_st]["V"+str(tests[k])]["Orth loss"] = [ d[0] for d in data["V"+str(tests[k])]]
            dataLevGaps[p_st]["V"+str(tests[k])]["levGap_V"] = [ d[1] for d in data["V"+str(tests[k])]]
            dataLevGaps[p_st]["V"+str(tests[k])]["levGap_U"] = [ d[2] for d in data["V"+str(tests[k])]]
            dataLevGaps[p_st]["V"+str(tests[k])]["normsGap"] = [ d[3] for d in data["V"+str(tests[k])]]
        # Calculate the maximum loss in orthogonality to make plots comparable
        max_lossOrth_here = np.max( np.array([dataLevGaps[p_st][subsubdict]["Orth loss"] for subsubdict in dataLevGaps[p_st] ] ) )
        max_lossOrthHere = max(max_lossOrthHere, max_lossOrth_here )
    return dataLevGaps, max_lossOrth_here

def setSPrecondInfo(ps, type):
    '''
    Set up the information to plot the singular values of the preconditioned matrix
    '''
    if type == 'randHadamard' or type == 'rHad':
        sF = ''
    elif type == 'Gauss' or type == 'g':
        sF = "Gauss"
    elif type == 'dGaussHat' or type == 'dG':
        sF = 'dGaussHat'
    # Declare the dictionaries to use
    with open('./data/dataSU' + sF + "_" + str(ps[0]) + '.json', 'r') as f:
        data = json.load(f)
    dataSU = {}
    datahashSU = {}
    dataSU["m"] = data["m"]
    dataSU["n"] = data["n"]
    dataSU["tests"] = data["tests"] 
    dataSU["test desc"] = data["test desc"]
    max_singV_here = 1.0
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
        with open('./data/dataSU' + sF + "_" + str(p) + '.json', 'r') as f:
            fileSU = json.load(f)
        with open('./data/datahashSU' + sF + "_" + str(p) + '.json', 'r') as f:
            filehashSU = json.load(f)
        for k in range(len(tests)):
            dataSU[p_st]["V"+str(tests[k])] = fileSU["V"+str(tests[k])]
            datahashSU[p_st]["V"+str(tests[k])] = filehashSU["V"+str(tests[k])]
        # To make plots comparable calculate the maximum singular value
        max_singV_ = np.max( np.array( [ [dataSU[p_st][subsubdict] for subsubdict in dataSU[p_st] ], 
                                             [datahashSU[p_st][subsubdict] for subsubdict in datahashSU[p_st] ]] ) )
        max_singV_here = max(max_singV_here, max_singV_ )
    return dataSU, datahashSU, max_singV_here


##########################################
# Plot using the set up dictionaries and pre defined functions
if plotLevGaps:
    dataLevGaps, max_lossOrthrH = setLevGapsInfo(ps, 'randHadamard')
    tests = dataLevGaps.pop("tests")
    listDes = dataLevGaps.pop("test desc")
    nExp = dataLevGaps.pop("nExp")
    if plotGauss:
        dataLevGapsGauss, max_lossOrthGauss = setLevGapsInfo(ps, 'Gauss')
        del dataLevGapsGauss["tests"]
        del dataLevGapsGauss["test desc"]
        nExpG = dataLevGapsGauss.pop("nExp")
    if plotdGaussHat:
        dataLevGapsdGaussHat, max_lossOrthdGaussHat = setLevGapsInfo(ps, 'dGaussHat')
        del dataLevGapsdGaussHat["tests"]
        del dataLevGapsdGaussHat["test desc"]
        nExpdGHat = dataLevGapsdGaussHat.pop("nExp")
    max_lossOrth = max( max_lossOrthrH, max(max_lossOrthGauss, max_lossOrthdGaussHat) )
    # After computing the maximum orthogonality loss we plot (we compute the maximum
    # orthogonality loss among all different preconditioners to compare the plots later on)
    for i in range(len(tests)):
        Vi = "V" + str(tests[i])
        dataPlot = np.array( [ [dataLevGaps[key][Vi]["Orth loss"] for key in dataLevGaps ],
                            [dataLevGaps[key][Vi]["levGap_V"] for key in dataLevGaps ],
                            [dataLevGaps[key][Vi]["levGap_U"] for key in dataLevGaps ],
                            [dataLevGaps[key][Vi]["normsGap"] for key in dataLevGaps ] ] )
        plotLevGapsInfo(ps, dataPlot, tests[i], listDes[i], max_lossOrth, nExp = nExp)
    if plotGauss:
        for i in range(len(tests)):
            Vi = "V" + str(tests[i])
            dataPlotGauss = np.array( [ [dataLevGapsGauss[key][Vi]["Orth loss"] for key in dataLevGapsGauss ],
                                [dataLevGapsGauss[key][Vi]["levGap_V"] for key in dataLevGapsGauss ],
                                [dataLevGapsGauss[key][Vi]["levGap_U"] for key in dataLevGapsGauss ],
                                [dataLevGapsGauss[key][Vi]["normsGap"] for key in dataLevGapsGauss ] ] )
            plotLevGapsInfo(ps, dataPlotGauss, tests[i], listDes[i], max_lossOrth, Gauss = "Gauss", nExp = nExpG)
    if plotdGaussHat:
        for i in range(len(tests)):
            Vi = "V" + str(tests[i])
            dataPlotdGaussHat = np.array( [ [dataLevGapsdGaussHat[key][Vi]["Orth loss"] for key in dataLevGapsdGaussHat ],
                                [dataLevGapsdGaussHat[key][Vi]["levGap_V"] for key in dataLevGapsdGaussHat ],
                                [dataLevGapsdGaussHat[key][Vi]["levGap_U"] for key in dataLevGapsdGaussHat ],
                                [dataLevGapsdGaussHat[key][Vi]["normsGap"] for key in dataLevGapsdGaussHat ] ] )
            plotLevGapsInfo(ps, dataPlotdGaussHat, tests[i], listDes[i], max_lossOrth, Gauss = "dGaussHat", nExp = nExpdGHat)

if plotSPrecond:
    dataSU, datahashSU, max_singVH = setSPrecondInfo(ps, 'randHadamard')
    tests = dataSU.pop("tests")
    listDes = dataSU.pop("test desc")
    nExp = dataSU.pop("nExp", None)
    n = dataSU.pop("n")
    m = dataSU.pop("m")
    if plotGauss:
        dataSUGauss, datahashSUGauss, max_singVGauss = setSPrecondInfo(ps, 'Gauss')
        del dataSUGauss["tests"]
        del dataSUGauss["test desc"]
        del dataSUGauss["m"]
        del dataSUGauss["n"]
    if plotdGaussHat:
        dataSUdGaussHat, datahashSUdGaussHat, max_singVdGaussHat = setSPrecondInfo(ps, 'dGaussHat')
        del dataSUdGaussHat["tests"]
        del dataSUdGaussHat["test desc"]
        del dataSUdGaussHat["m"]
        del dataSUdGaussHat["n"]
    max_singV = max(max_singVH, max(max_singVdGaussHat, max_singVGauss) )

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
            plotSInfo(ps, dataSUGauss_plot, datahashSUGauss_plot, tests[i], listDes[i], max_singV, n, Gauss = 'Gauss')
    if plotdGaussHat:
        for i in range(len(tests)):
            Vi = "V" + str(tests[i])
            dataSUdGaussHat_plot = [ dataSUdGaussHat[key][Vi] for key in dataSUdGaussHat ]
            datahashSUdGaussHat_plot = [ datahashSUdGaussHat[key][Vi] for key in datahashSUdGaussHat ]
            plotSInfo(ps, dataSUdGaussHat_plot, datahashSUdGaussHat_plot, tests[i], listDes[i], max_singV, n, Gauss = 'dGaussHat')
    
    


