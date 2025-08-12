# /* 
# Plotting the singular values of U and \Psi_{k}*U, where 
# U is an mxn tall skinny orthonormal matrix and \Psi_{k} is:
#          \Psi_{0} = H[ D1  D2      Dp ]
#          \Psi_{1} = H[ R11*D1  R12*D2      R1p*Dp ]
#          \Psi_{2} = H[ G1*R11*D1  G2*R12*D2      Gp*R1p*Dp ]
#          \Psi_{3} = H[ R21*G1*R11*D1  R22*G2*R12*D2      R2p*Gp*R1p*Dp ]
# Data was created using singularValues_lsh_test.py
# The color pallete for rotation levels is blue/purple, the one for number of processors is pink/purple
# */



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

import numpy as np
from numpy.linalg import svd, norm
import matplotlib.pyplot as plt
import json
import re
from math import sqrt
from src.block_hlsh.utils import wesAndersonColors

fName = './data/rotLevel/singVals_16_10.json' # Where to save the results in json format
pathPlots = "/Users/mmartine/Library/Mobile Documents/com~apple~CloudDocs/Documents/"
pathPlots += "Documents - Mariana’s MacBook Pro/EPFL/Block HRHT/Figures/Paper_extended/"


# Read data
with open(fName, 'r') as f:
    data = json.load(f)
f.close()

m = data.pop('m')
n = data.pop('n')
tests = data.pop('tests')
rotLevs = data.pop('rotLevs') # integers
cWA = wesAndersonColors() # Wes Anderson color pallete
colsRotLevs = [ cWA[0], cWA[2], cWA[4], cWA[6], cWA[10], cWA[11] ] # Warms
colsProcs = [cWA[20], cWA[21], cWA[22], cWA[23], cWA[26], cWA[28], cWA[29]]
oneS = n*[1]
maxP = 64 # Maximum number of processors considered
rangeN = np.arange(n)
# We're just left with the subdictionaries of the matrices
listMat = list(data.keys())
matsChosen = ['1', '3', '36'] # Matrix chosen to give a detail view on the paper
descChosen = [data[c]['description'] for c in matsChosen] # Description of the chosen matrices
# rowsTitles = ['$\| U - \Psi_{j}U \|_{2} $', '$\sigma_{\min} ( \Psi_{5}U ) $', 
#               '$ \sigma_{i}( \Psi_{0}U ) $', '$ \sigma_{i}( \Psi_{1}U ) $',
#               '$ \sigma_{i}( \Psi_{3}U ) $', '$ \sigma_{i}( \Psi_{5}U ) $'] # OPTION 1
rowsTitles = ['$\| U - \Psi_{j}U \|_{2} $', '$\kappa ( \Psi_{5}U ) $', 
              '$ \sigma_{i}( \Psi_{0}U ) $', '$ \sigma_{i}( \Psi_{1}U ) $',
              '$ \sigma_{i}( \Psi_{3}U ) $', '$ \sigma_{i}( \Psi_{5}U ) $'] # OPTION 2
# For each matrix for each rotation level plot the singular values

# Grid of 5 x 4
fig, axs = plt.subplots(6, 3, figsize=(20, 10))
for i in range(len(matsChosen)):
    infoHere = data[matsChosen[i]] # Sub dictionary for the chosen matrix
    desc = infoHere['description'] # Description of what this matrix is
    ps = list(infoHere.keys())[1:-1] # The rest of the keys correspond to the number of processors
    ps_n = [ int(re.sub('p', '', p)) for p in ps] # Integer form
    ##### SUBPLOT 1: ORTHOGONALITY LOSS IN 2 NORM
    errors2 = np.zeros((len(ps), len(rotLevs)))
    for j in range(len(ps)):
        p = ps[j]
        for k in range(len(rotLevs)):
            rot = 'rL' + str(rotLevs[k])
            errors2[j, k] = np.max( np.abs( oneS - np.average( np.array(infoHere[p][rot]), axis = 0 )  ) )
    # Plot for each rotation level
    for k in range(len(rotLevs)):
        rot = 'rL' + str(rotLevs[k])
        axs[0, i].plot(ps_n, errors2[:, k], color = colsRotLevs[k], label = rot)
    axs[0, i].set_xlabel("p")
    # axs[0, i].set_ylabel("$\| U - \Psi_{j}U \|_{2} $")
    axs[0, i].legend(loc="upper right", fontsize="6")
    # axs[0, i].set_ylim(0, sqrt(maxP))
    # ##### SUBPLOT 2 (option 1): AVERAGE MINIMUM SINGULAR VALUE 
    # avs_min = np.zeros((len(ps), len(rotLevs)))
    # std_min = np.zeros((len(ps), len(rotLevs)))
    # for j in range(len(ps)):
    #     p = ps[j]
    #     for k in range(len(rotLevs)):
    #         rot = 'rL' + str(rotLevs[k])
    #         avs_min[j, k] = np.average( np.array(infoHere[p][rot])[:, -1] ) 
    #         std_min[j, k] = np.std( np.array(infoHere[p][rot])[:, -1] )
    # # Plot for each rotation level
    # for k in range(len(rotLevs)):
    #     rot = 'rL' + str(rotLevs[k])
    #     axs[1, i].plot(ps_n, avs_min[:, k], color = colsRotLevs[k], label = rot, linewidth = 1, alpha = 0.8)
    #     axs[1, i].errorbar(ps_n, avs_min[:, k], yerr = 2*std_min[:, k], 
    #                        markersize=6, fmt = 'o', color = colsRotLevs[k], alpha = 0.5)
    # axs[1, i].set_xlabel("p")
    # # axs[1, i].set_ylabel("$ \sigma_{\min} ( \Psi_{" + str(j) + "}U ) $")
    # axs[1, i].legend(loc="upper right", fontsize="6")
    # # axs[1, i].set_ylim(0, 0.5)
    ##### SUBPLOT 2 (option 2): AVERAGE CONDITION NUMBER
    avs_cond = np.zeros((len(ps), len(rotLevs)))
    # std_cond = np.zeros((len(ps), len(rotLevs)))
    for j in range(len(ps)):
        p = ps[j]
        for k in range(len(rotLevs)):
            rot = 'rL' + str(rotLevs[k])
            avs_cond[j, k] = np.average( np.array(infoHere[p][rot])[:, 0]/np.array(infoHere[p][rot])[:, -1] ) 
            # std_cond[j, k] = np.std( np.array(infoHere[p][rot])[:, 0]/np.array(infoHere[p][rot])[:, -1] )
    # Plot for each rotation level
    for k in range(len(rotLevs)):
        rot = 'rL' + str(rotLevs[k])
        axs[1, i].plot(ps_n, avs_cond[:, k], color = colsRotLevs[k], label = rot, alpha = 0.8)
        # axs[1, i].errorbar(ps_n, avs_cond[:, k], yerr = 2*std_cond[:, k], 
        #                    markersize=6, fmt = 'o', color = colsRotLevs[k], alpha = 0.5)
    axs[1, i].set_xlabel("p")
    axs[1, i].set_yscale("log") # Logarithmic scale for better visibility
    # axs[1, i].set_ylabel("$ \sigma_{\min} ( \Psi_{" + str(j) + "}U ) $")
    axs[1, i].legend(loc="upper right", fontsize="6")
    # axs[1, i].set_ylim(0, 0.5)
    ##### SUBPLOT 3: Singular values of rot0
    sing0 = np.zeros((len(ps), n))
    sing1 = np.zeros((len(ps), n))
    sing3 = np.zeros((len(ps), n))
    sing5 = np.zeros((len(ps), n))
    for j in range(len(ps)):
        p = ps[j]
        sing0[j, :] = np.average( np.array(infoHere[p]['rL0']), axis = 0 )
        sing1[j, :] = np.average( np.array(infoHere[p]['rL1']), axis = 0 )
        sing3[j, :] = np.average( np.array(infoHere[p]['rL3']), axis = 0 )
        sing5[j, :] = np.average( np.array(infoHere[p]['rL5']), axis = 0 )
    # Plot for each rotation level
    for j in range(len(ps)):
        p = ps[j]
        axs[2, i].plot(rangeN, sing0[j, :], color = colsProcs[j], label = p, alpha = 0.8)
    axs[2, i].set_xlabel("i")
    # axs[2, i].set_ylabel("$ \sigma ( \Psi_{0}U ) $")
    axs[2, i].legend(loc="upper right", fontsize="6")
    # axs[2, i].set_ylim(0, sqrt(maxP))
    ##### SUBPLOT 4: Singular values of rot3
    # Plot for each rotation level
    for j in range(len(ps)):
        p = ps[j]
        axs[3, i].plot(rangeN, sing1[j, :], color = colsProcs[j], label = p, alpha = 0.8)
    axs[3, i].set_xlabel("i")
    # axs[3, i].set_ylabel("$ \sigma ( \Psi_{3}U ) $")
    axs[3, i].legend(loc="upper right", fontsize="6")
    # axs[3, i].set_ylim(0, sqrt(maxP))
    ##### SUBPLOT 5: Singular values of rot3
    # Plot for each rotation level
    for j in range(len(ps)):
        p = ps[j]
        axs[4, i].plot(rangeN, sing3[j, :], color = colsProcs[j], label = p, alpha = 0.8)
    axs[4, i].set_xlabel("i")
    # axs[3, i].set_ylabel("$ \sigma ( \Psi_{3}U ) $")
    axs[4, i].legend(loc="upper right", fontsize="6")
    # axs[3, i].set_ylim(0, sqrt(maxP))
    ##### SUBPLOT 6: Singular values of rot5
    # Plot for each rotation level
    for j in range(len(ps)):
        p = ps[j]
        axs[5, i].plot(rangeN, sing5[j, :], color = colsProcs[j], label = p, alpha = 0.8)
    axs[5, i].set_xlabel("i")
    # axs[4, i].set_ylabel("$ \sigma ( \Psi_{5}U ) $")
    axs[5, i].legend(loc="upper right", fontsize="6")
    # axs[4, i].set_ylim(0, sqrt(maxP))

for ax, desc in zip(axs[0, :], descChosen):
    ax.set_title(desc)

for ax, rowsT in zip(axs[:, 0], rowsTitles):
    ax.set_ylabel(rowsT) 

plt.savefig(pathPlots + "singularValues_rotLevels.png", dpi = 400, bbox_inches='tight')


# #################
# ### IF YOU WANT TO PLOT ALL THE INFORMATION FOR ALL THE MATRICES UNCOMMENT THIS
# for i in range(len(listMat)):
#     plt.close("all")
#     infoHere = data[listMat[i]]
#     desc = infoHere.pop('description') # Description of what this matrix is
#     ps = list(infoHere.keys()) # The rest of the keys correspond to the number of processors
#     rotLevsHere = list(infoHere[ps[0]].keys()) # The rotation levels STRINGS
#     # Plot singular values average for different rotation levels
#     for j in range(len(rotLevsHere)):
#         plt.figure()
#         plt.plot(rangeN, oneS, color = "black", label = "U")
#         for k in range(len(ps)):
#             p = ps[k]
#             colP = colsProcs[k]
#             sAv = np.average( np.array(infoHere[p][rotLevsHere[j]]), axis = 0 )
#             plt.plot(rangeN, sAv, c = colP, label = p)
#         plt.title(desc + "\n Singular values of U and $\Psi_{" + str(j) + "} U$")
#         plt.xlabel("i")
#         plt.ylabel("$ \sigma_{i}$")
#         plt.legend(loc="upper right", fontsize="6")
#         plt.ylim(0, sqrt(8) + 0.01)
#         plt.savefig(pathPlots + "U" + listMat[i] + "_singVals_rotLevel_" + str(j) + ".png", dpi = 400)
#     # Plot loss in orthogonality in 2 norm (x axis processors, y axis error in 2 norm)
#     ps_ints = [ int(pi.replace("p", "")) for pi in ps ]
#     plt.figure()
#     for j in range(len(rotLevsHere)):
#         errors2 = np.zeros((len(ps), 1))
#         colR = colsRotLevs[j]
#         for k in range(len(ps)):
#             p = ps[k]
#             errors2[k] = np.max( np.abs( oneS - np.average( np.array(infoHere[p][rotLevsHere[j]]), axis = 0 )  ) )
#         plt.plot(ps_ints, errors2, c = colR, label = rotLevsHere[j])
#     plt.title(desc + "\n Loss in orthogonality 2 norm")
#     plt.xlabel("p")
#     plt.ylabel("$\| U - \Psi_{j}U \|_{2} $")
#     plt.legend(loc="upper right", fontsize="6")
#     plt.savefig(pathPlots + "U" + listMat[i] + "_lossOrth2_rotLevel.png", dpi = 400)
#     # Plot loss in orthogonality in Frobenius norm (x axis processors, y axis error in Frobenius norm)
#     plt.figure()
#     for j in range(len(rotLevsHere)):
#         errors2 = np.zeros((len(ps), 1))
#         colR = colsRotLevs[j]
#         for k in range(len(ps)):
#             p = ps[k]
#             errors2[k] = norm( oneS - np.average( np.array(infoHere[p][rotLevsHere[j]]), axis = 0 )  )
#         plt.plot(ps_ints, errors2, c = colR, label = rotLevsHere[j])
#     plt.title(desc + "\n Loss in orthogonality Frobenius norm")
#     plt.xlabel("p")
#     plt.ylabel("$ \| U - \Psi_{" + str(j) + "}U \|_{F} $")
#     plt.legend(loc="upper right", fontsize="6")
#     plt.savefig(pathPlots + "U" + listMat[i] + "_lossOrthFro_rotLevel.png", dpi = 400)
#     # Plot the minimum singular values squares (because this is what we want to bound in the end)
#     # x axis processors, y axis minimum singular values
#     plt.figure()
#     for j in range(len(rotLevsHere)):
#         avs_min = np.zeros((len(ps), ))
#         std_min = np.zeros((len(ps), ))
#         colR = colsRotLevs[j]
#         for k in range(len(ps)):
#             p = ps[k]
#             svd_arr = np.array(infoHere[p][rotLevsHere[j]])
#             avs_min[k] = np.average( svd_arr[:, -1] )
#             std_min[k] = np.std( svd_arr[:, -1] )
#         plt.plot(ps_ints, avs_min, c = colR, label = rotLevsHere[j])
#         plt.errorbar(ps_ints, avs_min, yerr = 2*std_min, fmt = 'o', color = colR, alpha = 0.6)
#     plt.title(desc + "\n Average minimum singular values")
#     plt.xlabel("p")
#     plt.ylim(0, 1.01)
#     plt.ylabel("$ \sigma_{\min} ( \Psi_{" + str(j) + "}U ) $")
#     plt.legend(loc="upper right", fontsize="6")
#     plt.savefig(pathPlots + "U" + listMat[i] + "_minSingVals.png", dpi = 400)




