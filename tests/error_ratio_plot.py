# We use different matrices to test the block HLSH, Gaussian, and sparse sketching matrices.
# We compute the mean error ratio and sample variance error ratio of these
# low rank approximations in contrast with the SVD low rank approximation

#### PLOTTING SCRIPT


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
pathPlots = "/Users/mmartine/Library/Mobile Documents/com~apple~CloudDocs/Documents/"
pathPlots += "Documents-MarianasMacBookPro/EPFL/Block HRHT/Figures/error_ratio/"

import numpy as np
import matplotlib.pyplot as plt
import json
from src.block_hlsh.utils import wesAndersonColors, runFile
from src.block_hlsh.hlsh import rkw_tag

typeErr = 'fro'
s_toUse = ['s1', 's4'] # Select only 2
ps = ['p8'] # Number of processors to use
threshold_fr = 1e2
shift = 1 # How much we shift the data to the left 

cWA = wesAndersonColors()

# Declare the file names 
matNames = ['AParam'] # List with the ending of the file names to read


# Read data
list_data_errSVD = []
list_dataT = []
list_data_injectivity = []
list_data_levScores = []

for i in range(len(matNames)):
    lastPart = matNames[i]
    # Read data error ratios
    filePathIn = runFile("./data/ErrorRatio/error_ratio_new_" + lastPart + ".json")
    with open(filePathIn, 'r') as f:
        data_errSVD = json.load(f)
    f.close()
    list_data_errSVD.append(data_errSVD)
    # Read data timings
    filePathIn = runFile("./data/ErrorRatio/time_new_" + lastPart + ".json")
    with open(filePathIn, 'r') as f:
        dataT = json.load(f)
    f.close()
    list_dataT.append(dataT)
    # Read data injectivity
    filePathIn = runFile("./data/ErrorRatio/injectivity_dilation_" + lastPart + ".json")
    with open(filePathIn, 'r') as f:
        data_injectivity = json.load(f)
    f.close()
    list_data_injectivity.append(data_injectivity)
    # Read data levScores
    filePathIn = runFile("./data/ErrorRatio/leverage_scores_chrht_" + lastPart + ".json")
    with open(filePathIn, 'r') as f:
        data_levScores = json.load(f)
    f.close()
    list(data_levScores).append(data_levScores)



# Histogram for errors in the randSVD (one histogram per sketching type)
errs_bhlsh = [[], []]
errs_bd_hrht = [[], []]
errs_sparseStack = [[], []]
errs_gaussian = []
errs_rkw = {} # 1D-rkw: (nRounds factor, s) -> list of error ratios
rkwFactors = [] # nRounds = factor * r * log(r), read from the data

if typeErr == 'fro':
    iErr = 1
else:
    iErr = 0

for i0 in range(len(matNames)):
    data_errSVD = list_data_errSVD[i0]
    l_fracs = data_errSVD['l_fracs'] # Sketch sizes l = l_fracs * n, target ranks k = l - data_errSVD['oversample']
    if 'bhlsh' in data_errSVD['tests'].keys():
        # These experiments were done with bhlsh
        keysMats = list( data_errSVD['tests']['bhlsh'].keys() )
        for i1 in range( len(keysMats) ):
            # Iterate through the different matrices we tested on
            mName = keysMats[i1] # Name of the matrix
            errs_SVD = np.array(data_errSVD['tests']['bhlsh'][mName]['SVD'])[iErr, :]
            errs_SVD[errs_SVD <= 1e-14] = 1e-14
            for i2 in range(len(s_toUse)):
                # Iterate through the sparsity we want in bhlsh
                s = s_toUse[i2] 
                errs = np.array( data_errSVD['tests']['bhlsh'][mName]['p8'][s] )
                errs = np.where(errs < 0, np.nan, errs) # -1: not run (k or l > n / p), left out
                errs[errs <= 1e-14] = 1e-14
                for i3 in range(errs.shape[0]):
                    # Iterate through the number of experiments done, append them individually
                    errs_nExp = errs[i3, iErr, :]
                    fr = errs_nExp/errs_SVD
                    fr[ fr < 1] = 1
                    fr = fr - shift
                    errs_bhlsh[i2] = errs_bhlsh[i2] + (fr[fr <= threshold_fr]).tolist() 
    if 'bd-hrht' in data_errSVD['tests'].keys():
        # These experiments were done with bd-hrht
        keysMats = list( data_errSVD['tests']['bd-hrht'].keys() )
        for i1 in range( len(keysMats) ):
            # Iterate through the different matrices we tested on
            mName = keysMats[i1] # Name of the matrix
            errs_SVD = np.array(data_errSVD['tests']['bd-hrht'][mName]['SVD'])[iErr, :]
            errs_SVD[errs_SVD <= 1e-14] = 1e-14
            for i2 in range(len(s_toUse)):
                # Iterate through the sparsity we want in bd-hrht
                s = s_toUse[i2] 
                errs = np.array( data_errSVD['tests']['bd-hrht'][mName]['p8'][s] )
                errs = np.where(errs < 0, np.nan, errs) # -1: not run (k or l > n / p), left out
                errs[errs <= 1e-14] = 1e-14
                for i3 in range(errs.shape[0]):
                    # Iterate through the number of experiments done, append them individually
                    errs_nExp = errs[i3, iErr, :]
                    fr = errs_nExp/errs_SVD
                    fr[ fr < 1] = 1
                    fr = fr - shift
                    errs_bd_hrht[i2] = errs_bd_hrht[i2] + (fr[fr <= threshold_fr]).tolist() 
    if 'sparseStack' in data_errSVD['tests'].keys():
        # These experiments were done with bd-hrht
        keysMats = list( data_errSVD['tests']['sparseStack'].keys() )
        for i1 in range( len(keysMats) ):
            # Iterate through the different matrices we tested on
            mName = keysMats[i1] # Name of the matrix
            errs_SVD = np.array(data_errSVD['tests']['sparseStack'][mName]['SVD'])[iErr, :]
            errs_SVD[errs_SVD <= 1e-14] = 1e-14
            for i2 in range(len(s_toUse)):
                # Iterate through the sparsity we want in sparseStack
                s = s_toUse[i2] 
                errs = np.array( data_errSVD['tests']['sparseStack'][mName]['p8'][s] )
                errs = np.where(errs < 0, np.nan, errs) # -1: not run (k or l > n / p), left out
                errs[errs <= 1e-14] = 1e-14
                for i3 in range(errs.shape[0]):
                    # Iterate through the number of experiments done, append them individually
                    errs_nExp = errs[i3, iErr, :]
                    fr = errs_nExp/errs_SVD
                    fr[ fr < 1 ] = 1
                    fr = fr - shift
                    errs_sparseStack[i2] = errs_sparseStack[i2] + (fr[fr <= threshold_fr]).tolist()
    if 'gaussian' in data_errSVD['tests'].keys():
        # These experiments were done with bd-hrht
        keysMats = list( data_errSVD['tests']['gaussian'].keys() )
        for i1 in range( len(keysMats) ):
            # Iterate through the different matrices we tested on
            mName = keysMats[i1] # Name of the matrix
            errs_SVD = np.array(data_errSVD['tests']['gaussian'][mName]['SVD'])[iErr, :]
            errs_SVD[errs_SVD <= 1e-14] = 1e-14
            errs = np.array( data_errSVD['tests']['gaussian'][mName]['p8'] )
            errs = np.where(errs < 0, np.nan, errs) # -1: not run (k or l > n / p), left out
            errs[errs <= 1e-14] = 1e-14
            for i3 in range(errs.shape[0]):
                # Iterate through the number of experiments done, append them individually
                errs_nExp = errs[i3, iErr, :]
                fr = errs_nExp/errs_SVD
                fr[ fr < 1 ] = 1
                fr = fr - shift
                errs_gaussian = errs_gaussian + (fr[fr <= threshold_fr]).tolist() 

    if 'rkw' in data_errSVD['tests'].keys() and 'rkw_factors' in data_errSVD:
        # These experiments were done with 1D-rkw, one result per nRounds factor
        rkwFactors = data_errSVD['rkw_factors']
        keysMats = list( data_errSVD['tests']['rkw'].keys() )
        for i1 in range( len(keysMats) ):
            # Iterate through the different matrices we tested on
            mName = keysMats[i1] # Name of the matrix
            dataMat = data_errSVD['tests']['rkw'][mName]
            if 'p8' not in dataMat:
                continue
            errs_SVD = np.array(dataMat['SVD'])[iErr, :]
            errs_SVD[errs_SVD <= 1e-14] = 1e-14
            for s in s_toUse:
                for f in rkwFactors:
                    # Iterate through the sparsity and number of rotations we want in 1D-rkw
                    tag = rkw_tag(f) + '_' + s
                    if tag not in dataMat['p8']:
                        continue
                    errs = np.array( dataMat['p8'][tag] )
                    errs = np.where(errs < 0, np.nan, errs) # -1: not run (k or l > n / p), left out
                    errs[errs <= 1e-14] = 1e-14
                    for i3 in range(errs.shape[0]):
                        # Iterate through the number of experiments done, append them individually
                        errs_nExp = errs[i3, iErr, :]
                        fr = errs_nExp/errs_SVD
                        fr[ fr < 1 ] = 1
                        fr = fr - shift
                        errs_rkw[(f, s)] = errs_rkw.get((f, s), []) + (fr[fr <= threshold_fr]).tolist()

###################
# Plot the histograms
# BHLSH
plt.figure()
plt.hist( errs_bhlsh[0], 100, range = [0, 3], color = cWA[21] )
plt.ylabel('Counts')
if shift > 0:
    plt.xlabel('Ratio rSVD/SVD - '+ str(shift) + ' error, bhlsh, s = 1')
else:
    plt.xlabel('Ratio rSVD/SVD error, bhlsh, s = 1')

plt.figure()
plt.hist( errs_bhlsh[1], 100, range = [0, 3], color = cWA[21] )
plt.ylabel('Counts')
if shift > 0:
    plt.xlabel('Ratio rSVD/SVD - '+ str(shift) + ' error, bhlsh, s = 4')
else:
    plt.xlabel('Ratio rSVD/SVD error, bhlsh, s = 4')


# 1D-rkw, one figure per s with one histogram per nRounds (light to dark purple)
rkwCols = plt.cm.Purples(np.linspace(0.45, 0.95, max(len(rkwFactors), 1)))
for s in s_toUse:
    if not any((f, s) in errs_rkw for f in rkwFactors):
        continue
    plt.figure()
    for i_f, f in enumerate(rkwFactors):
        if (f, s) in errs_rkw:
            plt.hist( errs_rkw[(f, s)], 100, range = [0, 3], histtype = 'step', linewidth = 1.5,
                      color = rkwCols[i_f], label = 'nRounds = ' + str(f) + ' r log r' )
    plt.ylabel('Counts')
    plt.legend()
    if shift > 0:
        plt.xlabel('Ratio rSVD/SVD - '+ str(shift) + ' error, rkw, s = ' + s[1:])
    else:
        plt.xlabel('Ratio rSVD/SVD error, rkw, s = ' + s[1:])


# bd_hrht
plt.figure()
plt.hist( errs_bd_hrht[0], 100, range = [0, 3], color = cWA[20] )
plt.ylabel('Counts')
if shift > 0:
    plt.xlabel('Ratio rSVD/SVD - '+ str(shift) + ' error, bd-hrht, s = 1')
else:
    plt.xlabel('Ratio rSVD/SVD error, bd-hrht, s = 1')

plt.figure()
plt.hist( errs_bd_hrht[1], 100, range = [0, 3], color = cWA[20] )
plt.ylabel('Counts')
if shift > 0:
    plt.xlabel('Ratio rSVD/SVD - '+ str(shift) + ' error, bd-hrht, s = 4')
else:
    plt.xlabel('Ratio rSVD/SVD error, bd-hrht, s = 4')


# SparseStack
plt.figure()
plt.hist( errs_sparseStack[0], 100, range = [0, 3], color = cWA[22] )
plt.ylabel('Counts')
if shift > 0:
    plt.xlabel('Ratio rSVD/SVD - '+ str(shift) + ' error, sparseStack, s = 1')
else:
    plt.xlabel('Ratio rSVD/SVD error, sparseStack, s = 1')

plt.figure()
plt.hist( errs_sparseStack[1], 100, range = [0, 3], color = cWA[22] )
plt.ylabel('Counts')
if shift > 0:
    plt.xlabel('Ratio rSVD/SVD - '+ str(shift) + ' error, sparseStack, s = 4')
else:
    plt.xlabel('Ratio rSVD/SVD error, sparseStack, s = 4')


# Gaussian
plt.figure()
plt.hist( errs_gaussian, 100, range = [0, 3], color = cWA[23] )
plt.ylabel('Counts')
if shift > 0:
    plt.xlabel('Ratio rSVD/SVD - '+ str(shift) + ' error, gaussian')
else:
    plt.xlabel('Ratio rSVD/SVD error, gaussian')


