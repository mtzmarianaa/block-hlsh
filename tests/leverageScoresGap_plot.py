import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from math import sqrt


ps = [1, 2, 4, 8]
c_ps = ["#003eff", "#FF5733", "#900C3F", "#581845"]
nP = len(ps)
pathPlots = "/Users/mmartine/Library/Mobile Documents/com~apple~CloudDocs/Documents/Documents - Mariana’s MacBook Pro/EPFL/Block HRHT/Figures/ExperimentsLeverageScores/"
plt.rcParams.update({
    "text.usetex": True
})

plotLevGaps = True # If plot information regarding leverage scores gaps
plotSVDH = False # If plot the singular values of the preconditioner
plotSPrecond = True # If plot the singular values of \hat{H}V
n = (2**8)*4

data_1 = np.empty((4,nP))
data_2 = np.empty((4,nP))
data_3 = np.empty((4,nP))
data_4 = np.empty((4,nP))
data_5 = np.empty((4,nP))
data_6 = np.empty((4,nP))
data_7 = np.empty((4,nP))
data_8 = np.empty((4,nP))
data_9 = np.empty((4,nP))
data_11 = np.empty((4,nP))
data_12 = np.empty((4,nP))
data_13 = np.empty((4,nP))
data_14 = np.empty((4,nP))
data_15 = np.empty((4,nP))

if plotSPrecond:
    dataSU_1 = np.zeros((nP, n))
    dataSU_2 = np.zeros((nP, n))
    dataSU_3 = np.zeros((nP, n))
    dataSU_4 = np.zeros((nP, n))
    dataSU_5 = np.zeros((nP, n))
    dataSU_6 = np.zeros((nP, n))
    dataSU_7 = np.zeros((nP, n))
    dataSU_8 = np.zeros((nP, n))
    dataSU_9 = np.zeros((nP, n))
    dataSU_11 = np.zeros((nP, n))
    dataSU_12 = np.zeros((nP, n))
    dataSU_13 = np.zeros((nP, n))
    dataSU_14 = np.zeros((nP, n))
    dataSU_15 = np.zeros((nP, n))
    nSS = []
    sMin = 0.0
    sMax = 1.0


for i in range(nP):
    p = ps[i]
    data = pd.read_csv("./data/levGap" + str(p) + ".csv", delimiter = ",", 
                       dtype = float, header = None).values
    data_1[:, i] = data[0, :]
    data_2[:, i] = data[1, :]
    data_3[:, i] = data[2, :]
    data_4[:, i] = data[3, :]
    data_5[:, i] = data[4, :]
    data_6[:, i] = data[5, :]
    data_7[:, i] = data[6, :]
    data_8[:, i] = data[7, :]
    data_9[:, i] = data[8, :]
    data_11[:, i] = data[9, :]
    data_12[:, i] = data[10, :]
    data_13[:, i] = data[11, :]
    data_14[:, i] = data[12, :]
    data_15[:, i] = data[13, :]
    if plotSPrecond:
        dataSU = pd.read_csv("./data/dataSU_" + str(p) + ".csv", delimiter = ",", 
                       dtype = float, header = None).values
        nSU = dataSU.shape[1]
        nSS += [nSU]
        dataSU_1[i, 0:nSU] = dataSU[0, :]
        dataSU_2[i, 0:nSU] = dataSU[1, :]
        dataSU_3[i, 0:nSU] = dataSU[2, :]
        dataSU_4[i, 0:nSU] = dataSU[3, :]
        dataSU_5[i, 0:nSU] = dataSU[4, :]
        dataSU_6[i, 0:nSU] = dataSU[5, :]
        dataSU_7[i, 0:nSU] = dataSU[6, :]
        dataSU_8[i, 0:nSU] = dataSU[7, :]
        dataSU_9[i, 0:nSU] = dataSU[8, :]
        dataSU_11[i, 0:nSU] = dataSU[9, :]
        dataSU_12[i, 0:nSU] = dataSU[10, :]
        dataSU_13[i, 0:nSU] = dataSU[11, :]
        dataSU_14[i, 0:nSU] = dataSU[12, :]
        dataSU_15[i, 0:nSU] = dataSU[13, :]
        sMin = min( np.min(dataSU), sMin )
        sMax = max( np.max(dataSU), sMax )
        

max_lossOrth = np.max( [data_1[0, :], data_2[0, :], data_3[0, :],
                        data_4[0, :], data_5[0, :], data_6[0, :],
                         data_7[0, :], data_8[0, :], data_9[0, :],
                          data_11[0, :], data_12[0, :], data_13[0, :], data_14[0, :],
                           data_15[0, :] ] )


def plotLevGapsInfo(ps, data, i, title):
    '''
    Plots the leverage score gaps and loss of orthogonality of \hat{H}V
    '''
    # Gaps
    plt.figure()
    plt.plot( ps, data[1, :], label = "lev gap $V_"+ str(i) + "$", marker = "*", c = "#00ffe8")
    plt.plot( ps, data[2, :], label = "lev gap $\hat{H}V_"+ str(i) + "$", marker = "*", c = "#009eff")
    plt.plot( ps, data[3, :], label = "row norms gap $\hat{H}V_"+ str(i) + "$", marker = "*", c = "#900032")
    plt.ylim([0,1.05])
    plt.xlabel("p")
    plt.ylabel("Gap")
    plt.title("Gaps for " + title)
    plt.legend()
    plt.savefig(pathPlots + "gaps_V" + str(i) + ".png")
    # Loss in orthogonality
    plt.figure()
    plt.plot( ps, data[0, :], marker = "*", c = "#900032")
    plt.ylim([0, max_lossOrth + 0.05])
    plt.xlabel("p")
    plt.ylabel("Loss in orthogonality")
    plt.title("Loss in orthogonality $\hat{H}V_" + str(i) + "$")
    plt.savefig(pathPlots + "orthLoss_V" + str(i) + ".png")

def plotSInfo(ps, nSS, dataSU, i, title):
    '''
    Plot the singular values of the preconditioned matrix
    for each different amounts of processors
    '''
    plt.figure()
    nP = len(ps)
    for k in range(nP):
        p = ps[k]
        nS = nSS[k]
        plt.plot(np.arange(nS), dataSU[k, 0:nS], label = p, c = c_ps[k])
    plt.title("$\sigma_{i}$ for" + title)
    plt.xlabel("i")
    plt.ylabel("$\sigma_{i}(\hat{H}V_ "+ str(i) + ")$")
    plt.legend()
    plt.xlim(0, nSS[-1])
    plt.ylim(sMin - 0.05, sMax + 0.05)
    plt.savefig(pathPlots + "SPrecond_V" + str(i) + ".png")

infoPlot = [[data_1, 1, "rows of identity matrix scattered evenly"],
            [data_2, 2, "U factor from the svd of a Gaussian matrix"], 
            [data_3, 3, "first columns of a DCT"],
            [data_4, 4, "rows of the DCT scattered evenly"],
            [data_5, 5, "first columns from MNIST data set"],
            [data_6, 6, "rows of nxn identity scattered at random"],
            [data_7, 7, "blocks of MNIST data set"],
            [data_8, 8, "blocks of MNIST scattered at random"],
            [data_9, 9, "Vandermonde using Legendre nodes"],
            [data_11, 11, "k49_norm_10NN"],
            [data_12, 12, "Goodwin_071"],
            [data_13, 13, "windtunnel_evap3d"],
            [data_14, 14, "Vico-Greengard"],
            [data_15, 15, "CDMX picture"] ]

if plotSPrecond:
    infoSPrecond = [[dataSU_1, 1, "rows of identity matrix scattered evenly"],
                    [dataSU_2, 2, "U factor from the svd of a Gaussian matrix"], 
                    [dataSU_3, 3, "first columns of a DCT"],
                    [dataSU_4, 4, "rows of the DCT scattered evenly"],
                    [dataSU_5, 5, "first columns from MNIST data set"],
                    [dataSU_6, 6, "rows of nxn identity scattered at random"],
                    [dataSU_7, 7, "blocks of MNIST data set"],
                    [dataSU_8, 8, "blocks of MNIST scattered at random"],
                    [dataSU_9, 9, "Vandermonde using Legendre nodes"],
                    [dataSU_11, 11, "k49_norm_10NN"],
                    [dataSU_12, 12, "Goodwin_071"],
                    [dataSU_13, 13, "windtunnel_evap3d"],
                    [dataSU_14, 14, "Vico-Greengard"] ]

#### Plot
if plotLevGaps:
    for d in infoPlot:
        plotLevGapsInfo(ps, *d)

# If plotSVDH is true then we plot the singular values of the preconditioner
if plotSVDH:
    plt.figure()
    for i in range(1, len(ps)):
        p = ps[i]
        print("p = " + str(p))
        S_hhat = pd.read_csv("./data/S_hhat_" + str(p) + ".csv", delimiter = ",", 
                        dtype = float, header = None).values
        plt.plot( np.arange(len(S_hhat)), 1/sqrt(p)*S_hhat, color = c_ps[i], label = str(p) )
    plt.title("Singular values of $1/\sqrt{p} \hat{H}$")
    plt.xlabel("i")
    plt.ylabel("$\sigma_{i}(\hat{H})$")
    plt.legend()
    plt.savefig(pathPlots + "S_hhat_norm.png")

# If plotSPrecond is true then we plot the singular values of the preconditioned matrix
if plotSPrecond:
    for d in infoSPrecond:
        plotSInfo(ps, nSS, *d)
    


