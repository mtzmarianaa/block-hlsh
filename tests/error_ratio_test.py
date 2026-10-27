# We use different matrices to test the block HLSH, Gaussian, and sparse sketching matrices.
# We compute the mean error ratio and sample variance error ratio of these
# low rank approximations in contrast with the SVD low rank approximation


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
from numpy.linalg import svd, norm, qr
from tests.createTestMatrices import *
import json
from mpi4py import MPI
import random
from src.block_hlsh.utils import blockPrint
from src.block_hlsh.other_sketches import gaussian_sketch_1d, sparse_stack
from src.block_hlsh.cpp_interface import c_hrht_cpp, bd_hrht_cpp, c_rand_hadamard_cpp, rkw_1d_cpp
from src.block_hlsh.hlsh import RKW_FACTORS, rkw_nRounds, rkw_tag
from tests.createTestMatrices import createTestMatrix
import time


fName = "./data/ErrorRatio/error_ratio_new.json"
fNameT = "./data/ErrorRatio/time_new.json"
fNameLev = "./data/ErrorRatio/leverage_scores_chrht.json"
fNameDil = "./data/ErrorRatio/injectivity_dilation.json"

verbose = True
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
nBlocks = 'p' + str(size)

sketchings = ['bhlsh', 'rkw', 'bd-hrht', 'sparseStack', 'gaussian']
# 1D-rkw: nRounds = factor * r * log(r) for factor in RKW_FACTORS, r = n / size
# (the sketched matrix is AT, n x m, sketched from the left)
nExp = 2

# Target ranks as fractions of m: k = int(k_frac * m)
k_fracs = [2**(-5), 2**(-6), 2**(-7), 2**(-8)]
# k_fracs = [2**(-4), 2**(-5), 2**(-6), 2**(-7)]

# Sparsity values for sparse sign sketching matrix (non-zeros per column)
s_values = [1, 2, 4, 8]

# V matrices (semi-orthogonal test matrices)
matsV = [1, 2, 3, 4, 6, 8, 10, 12, 14, 15, 19, 34, 36, 37, 38]

# A matrices with no extra parameters
matsA = [10]

# A matrices with polynomial/exponential decay (p and r parameters)
# matsAparam = [13, 14, 15]
rs = [500, 1000]
ps = [0.1, 2.5]
matsAparam = [] 

# A16: coherence-controlled matrix; r depends on m
rs_A16_fracs = [0.9, 0.5]  # r = int(frac * m)
# coherence_ts = [0.1, 0.25, 0.5, 0.75]
coherence_ts = [0.001]

# S matrices (SuiteSparse collection): S1 through S25
matsS = list(range(1, 26))

# Sizes for V and A matrices
# sizesA = [[2**14, 2**10], [2**15, 2**13], [2**16, 2**14]]
sizesA = [[2**13, 2**12]]
sizesV = [[2**15, 2**10], [2**16, 2**9]]

def saveFiles(data, dataTime, fName = fName, fNameT = fNameT):
    # Save the json file
    with open(fName, 'w') as f:
        json.dump(data, f)
    f.close()
    with open(fNameT, 'w') as f:
        json.dump(dataTime, f)
    f.close()

def saveLev(dataLev):
    with open(fNameLev, 'w') as f:
        json.dump(dataLev, f)

def saveDil(dataDil):
    with open(fNameDil, 'w') as f:
        json.dump(dataDil, f)


####### SET UP DICTIONARY
data = {}
dataTime = {}
if rank == 0:
    print("Testing various matrices for Error Ratios")
    if os.path.exists(fName):
        with open(fName, 'r') as f:
            data = json.load(f)
        with open(fNameT, 'r') as f:
            dataTime = json.load(f)
    else:
        data = {}
        data['matsV'] = matsV
        data['matsS'] = matsS
        data['matsA'] = matsA
        data['matsAparam'] = matsAparam
        data['sizesA'] = sizesA
        data['rs'] = rs
        data['ps'] = ps
        data['k_fracs'] = k_fracs
        data['s_values'] = s_values
        data['rs_A16_fracs'] = rs_A16_fracs
        data['coherence_ts'] = coherence_ts
        data['tests'] = {}
        data['tests']['bhlsh'] = {}
        data['tests']['gaussian'] = {}
        data['tests']['sparseStack'] = {}
        data['tests']['bd-hrht'] = {}
        dataTime = {}
        dataTime['tests'] = {}
        dataTime['tests']['bhlsh'] = {}
        dataTime['tests']['gaussian'] = {}
        dataTime['tests']['sparseStack'] = {}
        dataTime['tests']['bd-hrht'] = {}

# Init leverage scores and injectivity/dilation dicts
dataLev = {}
dataDil = {'tests': {'bhlsh': {}, 'bd-hrht': {}, 'sparseStack': {}, 'gaussian': {}}}
if rank == 0:
    if os.path.exists(fNameLev):
        with open(fNameLev, 'r') as f:
            dataLev = json.load(f)
    if os.path.exists(fNameDil):
        with open(fNameDil, 'r') as f:
            dataDil = json.load(f)
    # 1D-rkw entries (also added to files written before 1D-rkw existed)
    for dX in (data, dataTime, dataDil):
        dX['tests'].setdefault('rkw', {})
        if dX.setdefault('rkw_factors', RKW_FACTORS) != RKW_FACTORS:
            raise ValueError("Saved 1D-rkw results use factors " + str(dX['rkw_factors']) + ", not " + str(RKW_FACTORS))

####### RUN EXPERIMENTS

####################################################
####################################################
### Start by testing the A matrices with parameters

flag = True
flagExcept = False


for i1 in range(len(matsAparam)):
    for i2 in range(len(sizesA)):
        for i3 in range(len(ps)):
            p = ps[i3]
            for i4 in range(len(rs)):
                r = rs[i4]
                m, n = sizesA[i2]
                ls = [int(k_frac * m) for k_frac in k_fracs]
                A = np.zeros((1,1), dtype = np.float64)
                AT = np.zeros((1,1), dtype = np.float64)
                if rank == 0:
                    print("\n\n\nTesting param matrix A" + str(matsAparam[i1]) + 
                        " of size " + str(sizesA[i2]) + 
                        " with = p " + str(p) + " and r " + str(r) + "\n")
                    A, _ = createTestMatrix(m = m, n = n, test = int( matsAparam[i1] ), mode = "A", p = p, r = r)
                    AT = np.ascontiguousarray(A.T)
                    if( np.isnan(A).any() ):
                        print("\n\n\n\nThere are nans in A! \n\n\n\n")
                    if( np.isinf(A).any() ):
                        print("\n\n\n\nThere are infs in A! \n\n\n\n")
                    A = np.nan_to_num(A) # Just in case there are nans in the matrix, we replace them by zeros
                    # See if we've done experiments with this matrix before, if so we skip the SVD computation and just load the best errors from the data frame
                    # if ('A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r) in data['tests']['bhlsh']):
                    #     errBest = np.array( data['tests']['bhlsh']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)]['SVD'] )
                    #     norm2 = data['tests']['bhlsh']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)]['norm2']
                    #     normFro = data['tests']['bhlsh']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)]['normFro']
                    # elif( 'A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r) in data['tests']['sparseStack']):
                    #         errBest = np.array( data['tests']['sparseStack']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)]['SVD'] )
                    #         norm2 = data['tests']['sparseStack']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)]['norm2']
                    #         normFro = data['tests']['sparseStack']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)]['normFro']
                    # elif( 'A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r) in data['tests']['gaussian']):
                    #         errBest = np.array( data['tests']['gaussian']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)]['SVD'] )
                    #         norm2 = data['tests']['gaussian']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)]['norm2']
                    #         normFro = data['tests']['gaussian']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)]['normFro']
                    # elif( 'A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r) in data['tests']['bd-hrht']):
                    #         errBest = np.array( data['tests']['bd-hrht']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)]['SVD'] )
                    #         norm2 = data['tests']['bd-hrht']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)]['norm2']
                    #         normFro = data['tests']['bd-hrht']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)]['normFro']
                    # A13, A14, A15 are all diagonal matrices; diagonal shortcut avoids full SVD
                    errBest = np.zeros( (2, len(ls) ) )
                    diag_vals = np.abs(np.diag(A))
                    S = np.sort(diag_vals)[::-1]
                    norm2 = float(S[0])
                    normFro = float(sqrt( np.sum(S**2) ))
                    errBest[0, :] = np.array( [ S[k+1] for k in ls ] )
                    errBest[1, :] = np.array( [ sqrt( np.sum(S[k:]**2) ) for k in ls ] )
                    print("Finished computing SVD of matrix (diagonal shortcut)")
                comm.Barrier() # Other processors wait
                # Leverage scores of A after block Hadamard (c_hrht first step)
                if m % size == 0 and ((m // size) & (m // size - 1)) == 0: # FWHT needs a power of two block size
                    _lev_key = 'A' + str(matsAparam[i1]) + 'm' + str(m) + 'n' + str(n) + 'p' + str(p) + 'r' + str(r)
                    A_had_lev, _ = c_rand_hadamard_cpp(A, m, n, comm, seedLocal=166297)
                    if rank == 0:
                        try:
                            if not np.all(np.isfinite(A_had_lev)):
                                raise np.linalg.LinAlgError('non-finite values')
                            U_lev, _, _ = svd(A_had_lev, full_matrices=False)
                            if _lev_key not in dataLev:
                                dataLev[_lev_key] = {}
                            levScores = (U_lev**2).sum(axis=1).tolist()
                            dataLev[_lev_key][nBlocks] = np.max(levScores) - np.min(levScores)
                            saveLev(dataLev)
                        except np.linalg.LinAlgError:
                            print('SVD for leverage scores did not converge, skipping')
                # Now we start iterating over the different experiments
                if 'bhlsh' in sketchings:
                    if rank == 0:
                        print(" \n\n       BHLSH \n\n ")
                        if 'A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + "r" + str(r) in data['tests']['bhlsh']:
                            # flag = False # We've already done this experiment, leave
                            print("\n\nWe already did this experiment for ", 
                                   'A', str(i1 + len(sizesA)*(i2-1)), "p", str(p), "r", 
                                   ", append to another round of experiments \n\n")
                        else:
                            data['tests']['bhlsh']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)] = {}
                            dataTime['tests']['bhlsh']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)] = {}
                            data['tests']['bhlsh']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)]['SVD'] = errBest.tolist()
                            data['tests']['bhlsh']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)]['norm2'] = norm2
                            data['tests']['bhlsh']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)]['normFro'] = normFro
                        dataHere = data['tests']['bhlsh']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)] 
                        dataHereTime = dataTime['tests']['bhlsh']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)] 
                        # We now check if we've already done experiments with this number of blocks, if not we create the dictionary for it, if so we just append to it
                        if nBlocks not in dataHere:
                            data['tests']['bhlsh']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)][nBlocks] = {}
                            dataTime['tests']['bhlsh']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)] [nBlocks] = {}
                        dataHere = dataHere[nBlocks]
                        dataHereTime = dataHereTime[nBlocks]
                    flag = comm.bcast(flag, root=0)
                    if flag:
                        for s in s_values:
                            if rank == 0:
                                errRand = np.zeros((nExp, 2, len(ls))) # Here we save the error from the random rank j approx
                                timeRand = np.zeros((nExp, len(ls)))
                                if 's' + str(s) in dataHere:
                                    print("\n\nWe already did this s, appending to more experiments\n\n")
                                    flagS = False # We've already done this experiment, append
                                    errRandPrev = np.array( dataHere['s' + str(s)] )
                                    timeRandPrev = np.array( dataHereTime['s' + str(s)]['times'] )
                                    errRand = np.zeros(( nExp + errRandPrev.shape[0], 2, len(ls) ))
                                    timeRand = np.zeros(( nExp + timeRandPrev.shape[0], len(ls) ))
                                    errRand[-errRandPrev.shape[0]:, :, :] = errRandPrev
                                    timeRand[-timeRandPrev.shape[0]:, :] = timeRandPrev
                                else:
                                    flagS = True
                                    dataHere['s' + str(s)] = {}
                                    dataHereTime['s' + str(s)] = {}
                            flag = comm.bcast(flag, root=0)
                            if flag:
                                for i3 in range(nExp):
                                    for i4 in range(len(ls)):
                                        seedLocal = random.randint(0, 100000)
                                        seedGlobal = random.randint(0, 100000)
                                        Asketch, t_c_hrht = c_hrht_cpp(AT, n, m, ls[i4], comm, seedLocal=seedLocal, seedGlobal=seedGlobal, zeta=s)
                                        if rank == 0:
                                            if not np.all(np.isfinite(Asketch)):
                                                print("\n\n\n\nThere are nans in Asketch! \n\n\n\n")
                                            Asketch = Asketch.T
                                            # Compute the RSVD low rank approximation and its error
                                            Q, _ = qr(Asketch, mode = 'reduced')
                                            if not np.all(np.isfinite(Q)):
                                                print("\n\n\n\nThere are nans in Q! \n\n\n\n")
                                            B = Q.T @ A
                                            try:
                                                if not np.all(np.isfinite(B)):
                                                    raise np.linalg.LinAlgError('non-finite values in sketch')
                                                U, S, V = svd(B, full_matrices=False)
                                                U = Q @ U
                                                # Compute the errors
                                                errRand[i3, 0, i4] = norm( A - U@np.diag(S)@V, 2 )
                                                errRand[i3, 1, i4] = norm( A - U@np.diag(S)@V, 'fro' )
                                            except np.linalg.LinAlgError:
                                                errRand[i3, 0, i4] = np.nan
                                                errRand[i3, 1, i4] = np.nan
                                                print('SVD did not converge, errors set to NaN')
                                            timeRand[i3, i4] = t_c_hrht
                                            print("s: ", str(s),  
                                                ", rank ", str(ls[i4]), "  2 NORM ",
                                                "\n error 2: ", errRand[i3, 0, i4], 
                                                "\n best   : ", errBest[0, i4],
                                                "\n rel   2: ", errRand[i3, 0, i4]/norm2,
                                                "\n relbest: ", errBest[0, i4]/norm2, "\n")
                                            print("s: ", str(s),  
                                                ", rank ", str(ls[i4]), " FROBENIUS NORM ",
                                                "\n error fro: ", errRand[i3, 1, i4], 
                                                "\n best     : ", errBest[1, i4],
                                                "\n rel   fro: ", errRand[i3, 1, i4]/normFro,
                                                "\n rel best : ", errBest[1, i4]/normFro, "\n")
                                            print(" Time to sketch ", t_c_hrht, " seconds\n")
                                if rank == 0:
                                    # Save our results in the data frame
                                    if flagS:
                                        # Append from start
                                        dataHere['s' + str(s)] = errRand.tolist()
                                        dataHereTime['s' + str(s)]['m'] = m
                                        dataHereTime['s' + str(s)]['n'] = n
                                        dataHereTime['s' + str(s)]['times'] = timeRand.tolist()
                                    else:
                                        # Append to previous results
                                        dataHere['s' + str(s)] = errRand.tolist()
                                        dataHereTime['s' + str(s)]['times'] = timeRand.tolist()
                        if rank == 0:
                            # Save to data and dataTime
                            data['tests']['bhlsh']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)][nBlocks] = dataHere
                            dataTime['tests']['bhlsh']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)][nBlocks] = dataHereTime
                            # Save intermediate dataframes to avoid losing everything in case of crash
                            saveFiles(data, dataTime)
                            print("Saved intermediate results to json files\n")
                if 'rkw' in sketchings:
                    nRoundsList = rkw_nRounds(n // size) # Same order as RKW_FACTORS, AT has n rows
                    if rank == 0:
                        print(" \n\n       1D-RKW, nRounds = " + str(nRoundsList) + " \n\n ")
                        if 'A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + "r" + str(r) in data['tests']['rkw']:
                            # flag = False # We've already done this experiment, leave
                            print("\n\nWe already did this experiment for ", 
                                   'A', str(i1 + len(sizesA)*(i2-1)), "p", str(p), "r", 
                                   ", append to another round of experiments \n\n")
                        else:
                            data['tests']['rkw']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)] = {}
                            dataTime['tests']['rkw']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)] = {}
                            data['tests']['rkw']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)]['SVD'] = errBest.tolist()
                            data['tests']['rkw']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)]['norm2'] = norm2
                            data['tests']['rkw']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)]['normFro'] = normFro
                        dataHere = data['tests']['rkw']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)] 
                        dataHereTime = dataTime['tests']['rkw']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)] 
                        # We now check if we've already done experiments with this number of blocks, if not we create the dictionary for it, if so we just append to it
                        if nBlocks not in dataHere:
                            data['tests']['rkw']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)][nBlocks] = {}
                            dataTime['tests']['rkw']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)] [nBlocks] = {}
                        dataHere = dataHere[nBlocks]
                        dataHereTime = dataHereTime[nBlocks]
                        dataHere['nRounds'] = nRoundsList
                        dataHereTime['nRounds'] = nRoundsList
                    flag = comm.bcast(flag, root=0)
                    if flag:
                        for i_f in range(len(RKW_FACTORS)):
                            nRounds = nRoundsList[i_f]
                            for s in s_values:
                                if rank == 0:
                                    errRand = np.zeros((nExp, 2, len(ls))) # Here we save the error from the random rank j approx
                                    timeRand = np.zeros((nExp, len(ls)))
                                    if rkw_tag(RKW_FACTORS[i_f]) + '_s' + str(s) in dataHere:
                                        print("\n\nWe already did this nRounds and s, appending to more experiments\n\n")
                                        flagS = False # We've already done this experiment, append
                                        errRandPrev = np.array( dataHere[rkw_tag(RKW_FACTORS[i_f]) + '_s' + str(s)] )
                                        timeRandPrev = np.array( dataHereTime[rkw_tag(RKW_FACTORS[i_f]) + '_s' + str(s)]['times'] )
                                        errRand = np.zeros(( nExp + errRandPrev.shape[0], 2, len(ls) ))
                                        timeRand = np.zeros(( nExp + timeRandPrev.shape[0], len(ls) ))
                                        errRand[-errRandPrev.shape[0]:, :, :] = errRandPrev
                                        timeRand[-timeRandPrev.shape[0]:, :] = timeRandPrev
                                    else:
                                        flagS = True
                                        dataHere[rkw_tag(RKW_FACTORS[i_f]) + '_s' + str(s)] = {}
                                        dataHereTime[rkw_tag(RKW_FACTORS[i_f]) + '_s' + str(s)] = {}
                                flag = comm.bcast(flag, root=0)
                                if flag:
                                    for i3 in range(nExp):
                                        for i4 in range(len(ls)):
                                            seedLocal = random.randint(0, 100000)
                                            seedGlobal = random.randint(0, 100000)
                                            Asketch, t_rkw = rkw_1d_cpp(AT, n, m, ls[i4], comm, nRounds, seedLocal=seedLocal, seedGlobal=seedGlobal, zeta=s)
                                            if rank == 0:
                                                if not np.all(np.isfinite(Asketch)):
                                                    print("\n\n\n\nThere are nans in Asketch! \n\n\n\n")
                                                Asketch = Asketch.T
                                                # Compute the RSVD low rank approximation and its error
                                                Q, _ = qr(Asketch, mode = 'reduced')
                                                if not np.all(np.isfinite(Q)):
                                                    print("\n\n\n\nThere are nans in Q! \n\n\n\n")
                                                B = Q.T @ A
                                                try:
                                                    if not np.all(np.isfinite(B)):
                                                        raise np.linalg.LinAlgError('non-finite values in sketch')
                                                    U, S, V = svd(B, full_matrices=False)
                                                    U = Q @ U
                                                    # Compute the errors
                                                    errRand[i3, 0, i4] = norm( A - U@np.diag(S)@V, 2 )
                                                    errRand[i3, 1, i4] = norm( A - U@np.diag(S)@V, 'fro' )
                                                except np.linalg.LinAlgError:
                                                    errRand[i3, 0, i4] = np.nan
                                                    errRand[i3, 1, i4] = np.nan
                                                    print('SVD did not converge, errors set to NaN')
                                                timeRand[i3, i4] = t_rkw
                                                print("nRounds: ", nRounds, " s: ", str(s),  
                                                    ", rank ", str(ls[i4]), "  2 NORM ",
                                                    "\n error 2: ", errRand[i3, 0, i4], 
                                                    "\n best   : ", errBest[0, i4],
                                                    "\n rel   2: ", errRand[i3, 0, i4]/norm2,
                                                    "\n relbest: ", errBest[0, i4]/norm2, "\n")
                                                print("nRounds: ", nRounds, " s: ", str(s),  
                                                    ", rank ", str(ls[i4]), " FROBENIUS NORM ",
                                                    "\n error fro: ", errRand[i3, 1, i4], 
                                                    "\n best     : ", errBest[1, i4],
                                                    "\n rel   fro: ", errRand[i3, 1, i4]/normFro,
                                                    "\n rel best : ", errBest[1, i4]/normFro, "\n")
                                                print(" Time to sketch ", t_rkw, " seconds\n")
                                    if rank == 0:
                                        # Save our results in the data frame
                                        if flagS:
                                            # Append from start
                                            dataHere[rkw_tag(RKW_FACTORS[i_f]) + '_s' + str(s)] = errRand.tolist()
                                            dataHereTime[rkw_tag(RKW_FACTORS[i_f]) + '_s' + str(s)]['m'] = m
                                            dataHereTime[rkw_tag(RKW_FACTORS[i_f]) + '_s' + str(s)]['n'] = n
                                            dataHereTime[rkw_tag(RKW_FACTORS[i_f]) + '_s' + str(s)]['times'] = timeRand.tolist()
                                        else:
                                            # Append to previous results
                                            dataHere[rkw_tag(RKW_FACTORS[i_f]) + '_s' + str(s)] = errRand.tolist()
                                            dataHereTime[rkw_tag(RKW_FACTORS[i_f]) + '_s' + str(s)]['times'] = timeRand.tolist()
                        if rank == 0:
                            # Save to data and dataTime
                            data['tests']['rkw']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)][nBlocks] = dataHere
                            dataTime['tests']['rkw']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)][nBlocks] = dataHereTime
                            # Save intermediate dataframes to avoid losing everything in case of crash
                            saveFiles(data, dataTime)
                            print("Saved intermediate results to json files\n")
                if 'bd-hrht' in sketchings:
                    if rank == 0:
                        print(" \n\n       bd-hrht \n\n ")
                        if 'A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r) in data['tests']['bd-hrht']:
                            # flag = False # We've already done this experiment, leave
                            print("\n\nWe already did this experiment, append to another round of experiments \n\n")
                            dataHere = data['tests']['bd-hrht']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)] 
                            dataHereTime = dataTime['tests']['bd-hrht']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)] 
                            dataHere['m'] = m
                            dataHere['n'] = n
                            errRandPrev = np.array( dataHere )
                            timeRandPrev = np.array( dataHereTime['times'] )
                            errRand = np.zeros(( nExp + errRandPrev.shape[0], 2, len(ls) ))
                            timeRand = np.zeros(( nExp + timeRandPrev.shape[0], len(ls) ))
                            errRand[-errRandPrev.shape[0]:, :, :] = errRandPrev
                            timeRand[-timeRandPrev.shape[0]:, :] = timeRandPrev
                        else:
                            data['tests']['bd-hrht']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)] = {}
                            dataTime['tests']['bd-hrht']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)] = {}
                            data['tests']['bd-hrht']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)]['SVD'] = errBest.tolist()
                            data['tests']['bd-hrht']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)]['norm2'] = norm2
                            data['tests']['bd-hrht']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)]['normFro'] = normFro
                            dataHere = data['tests']['bd-hrht']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)] 
                            dataHereTime = dataTime['tests']['bd-hrht']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)] 
                            errRand = np.zeros((nExp, 2, len(ls))) # Here we save the error from the random rank j approx
                            timeRand = np.zeros((nExp, len(ls)))
                        # Check if we have done the number of blocks experiment, otherwise create it
                        if nBlocks not in dataHere:
                            data['tests']['bd-hrht']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)][nBlocks] = {}
                            dataTime['tests']['bd-hrht']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)] [nBlocks] = {}
                        dataHere = dataHere[nBlocks]
                        dataHereTime = dataHereTime[nBlocks]    
                    for s in s_values:
                        if rank == 0:
                            errRand = np.zeros((nExp, 2, len(ls)))
                            timeRand = np.zeros((nExp, len(ls)))
                        for i3 in range(nExp):
                            for i4 in range(len(ls)):
                                seedLocal = random.randint(0, 100000)
                                seedGlobal = random.randint(0, 100000)
                                comm.Barrier()
                                Asketch, t_BD = bd_hrht_cpp(AT, n, m, ls[i4], comm, seedLocal=seedLocal, seedGlobal=seedGlobal, zeta=s)
                                comm.Barrier()
                                if rank == 0:
                                    Asketch = Asketch.T
                                    if not np.all(np.isfinite(Asketch)):
                                        print("\n\n\n\nThere are nans in Asketch! \n\n\n\n")
                                    # Compute the RSVD low rank approximation and its error
                                    Q, _ = qr(Asketch, mode = 'reduced')
                                    if not np.all(np.isfinite(Q)):
                                        print("\n\n\n\nThere are nans in Q! \n\n\n\n")
                                    B = Q.T @ A
                                    try:
                                        if not np.all(np.isfinite(B)):
                                            raise np.linalg.LinAlgError('non-finite values in sketch')
                                        U, S, V = svd(B, full_matrices=False)
                                        U = Q @ U
                                        # Compute the errors
                                        errRand[i3, 0, i4] = norm( A - U@np.diag(S)@V, 2 )
                                        errRand[i3, 1, i4] = norm( A - U@np.diag(S)@V, 'fro' )
                                    except np.linalg.LinAlgError:
                                        errRand[i3, 0, i4] = np.nan
                                        errRand[i3, 1, i4] = np.nan
                                        print('SVD did not converge, errors set to NaN')
                                    timeRand[i3, i4] = t_BD
                                    print("bd-hrht",  
                                        ", rank ", str(ls[i4]), "  2 NORM ",
                                        "\n error 2: ", errRand[i3, 0, i4], 
                                        "\n best   : ", errBest[0, i4],
                                        "\n rel   2: ", errRand[i3, 0, i4]/norm2,
                                        "\n relbest: ", errBest[0, i4]/norm2, "\n")
                                    print("bd-hrht",  
                                        ", rank ", str(ls[i4]), " FROBENIUS NORM ",
                                        "\n error fro: ", errRand[i3, 1, i4], 
                                        "\n best     : ", errBest[1, i4],
                                        "\n rel   fro: ", errRand[i3, 1, i4]/normFro,
                                        "\n rel best : ", errBest[1, i4]/normFro, "\n")
                                    print(" Time to sketch ", t_BD, " seconds\n")
                        if rank == 0:
                            # Save our results in the data frame
                            s_key = 's' + str(s)
                            dataHere[s_key] = errRand.tolist()
                            dataHereTime[s_key] = {'times': timeRand.tolist()}
                            # Save to data and dataTime
                            data['tests']['bd-hrht']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)][nBlocks] = dataHere
                            dataTime['tests']['bd-hrht']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)][nBlocks] = dataHereTime
                            # Save intermediate dataframes to avoid losing everything in case of crash
                            saveFiles(data, dataTime)
                            print("Saved intermediate results to json files\n")
                if 'sparseStack' in sketchings:
                    if rank == 0:
                        print(" \n\n       sparseStack \n\n ")
                        if 'A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r) in data['tests']['sparseStack']:
                            # flag = False # We've already done this experiment, leave
                            print("\n\nWe already did this experiment, append to another round of experiments \n\n")
                            dataHere = data['tests']['sparseStack']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)] 
                            dataHereTime = dataTime['tests']['sparseStack']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)] 
                            dataHere['m'] = m
                            dataHere['n'] = n
                            errRandPrev = np.array( dataHere )
                            timeRandPrev = np.array( dataHereTime['times'] )
                            errRand = np.zeros(( nExp + errRandPrev.shape[0], 2, len(ls) ))
                            timeRand = np.zeros(( nExp + timeRandPrev.shape[0], len(ls) ))
                            errRand[-errRandPrev.shape[0]:, :, :] = errRandPrev
                            timeRand[-timeRandPrev.shape[0]:, :] = timeRandPrev
                        else:
                            data['tests']['sparseStack']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)] = {}
                            dataTime['tests']['sparseStack']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)] = {}
                            data['tests']['sparseStack']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)]['SVD'] = errBest.tolist()
                            data['tests']['sparseStack']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)]['norm2'] = norm2
                            data['tests']['sparseStack']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)]['normFro'] = normFro
                            dataHere = data['tests']['sparseStack']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)] 
                            dataHereTime = dataTime['tests']['sparseStack']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)] 
                            errRand = np.zeros((nExp, 2, len(ls))) # Here we save the error from the random rank j approx
                            timeRand = np.zeros((nExp, len(ls)))
                        # Check if we have done the number of blocks experiment, otherwise create it
                        if nBlocks not in dataHere:
                            data['tests']['sparseStack']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)][nBlocks] = {}
                            dataTime['tests']['sparseStack']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)] [nBlocks] = {}
                        dataHere = dataHere[nBlocks]
                        dataHereTime = dataHereTime[nBlocks]    
                    for s in s_values:
                        if rank == 0:
                            errRand = np.zeros((nExp, 2, len(ls)))
                            timeRand = np.zeros((nExp, len(ls)))
                        for i3 in range(nExp):
                            for i4 in range(len(ls)):
                                seedLocal = random.randint(0, 100000)
                                seedGlobal = random.randint(0, 100000)
                                comm.Barrier()
                                Asketch, _, t_S = sparse_stack(AT, n, m, ls[i4], comm, side = 'left',
                                                    zeta=s, seed = seedLocal, testing = False, timings = True)
                                comm.Barrier()
                                if rank == 0:
                                    Asketch = Asketch.T
                                    if not np.all(np.isfinite(Asketch)):
                                        print("\n\n\n\nThere are nans in Asketch! \n\n\n\n")
                                    # Compute the RSVD low rank approximation and its error
                                    Q, _ = qr(Asketch, mode = 'reduced')
                                    if not np.all(np.isfinite(Q)):
                                        print("\n\n\n\nThere are nans in Q! \n\n\n\n")
                                    B = Q.T @ A
                                    try:
                                        if not np.all(np.isfinite(B)):
                                            raise np.linalg.LinAlgError('non-finite values in sketch')
                                        U, S, V = svd(B, full_matrices=False)
                                        U = Q @ U
                                        # Compute the errors
                                        errRand[i3, 0, i4] = norm( A - U@np.diag(S)@V, 2 )
                                        errRand[i3, 1, i4] = norm( A - U@np.diag(S)@V, 'fro' )
                                    except np.linalg.LinAlgError:
                                        errRand[i3, 0, i4] = np.nan
                                        errRand[i3, 1, i4] = np.nan
                                        print('SVD did not converge, errors set to NaN')
                                    timeRand[i3, i4] = t_S
                                    print("SPARSE STACK",  
                                        ", rank ", str(ls[i4]), "  2 NORM ",
                                        "\n error 2: ", errRand[i3, 0, i4], 
                                        "\n best   : ", errBest[0, i4],
                                        "\n rel   2: ", errRand[i3, 0, i4]/norm2,
                                        "\n relbest: ", errBest[0, i4]/norm2, "\n")
                                    print("SPARSE STACK",  
                                        ", rank ", str(ls[i4]), " FROBENIUS NORM ",
                                        "\n error fro: ", errRand[i3, 1, i4], 
                                        "\n best     : ", errBest[1, i4],
                                        "\n rel   fro: ", errRand[i3, 1, i4]/normFro,
                                        "\n rel best : ", errBest[1, i4]/normFro, "\n")
                                    print(" Time to sketch ", t_S, " seconds\n")
                        if rank == 0:
                            # Save our results in the data frame
                            s_key = 's' + str(s)
                            dataHere[s_key] = errRand.tolist()
                            dataHereTime[s_key] = {'times': timeRand.tolist()}
                            # Save to data and dataTime
                            data['tests']['sparseStack']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)][nBlocks] = dataHere
                            dataTime['tests']['sparseStack']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)][nBlocks] = dataHereTime
                            # Save intermediate dataframes to avoid losing everything in case of crash
                            saveFiles(data, dataTime)
                            print("Saved intermediate results to json files\n")
                if 'gaussian' in sketchings:
                    if rank == 0:
                        print(" \n\n       gaussian \n\n ")
                        if 'A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r) in data['tests']['gaussian']:
                            # flag = False # We've already done this experiment, leave
                            print("\n\nWe already did this experiment, append to another round of experiments \n\n")
                            dataHere = data['tests']['gaussian']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)] 
                            dataHereTime = dataTime['tests']['gaussian']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)] 
                            dataHere['m'] = m
                            dataHere['n'] = n
                            errRandPrev = np.array( dataHere )
                            timeRandPrev = np.array( dataHereTime['times'] )
                            errRand = np.zeros(( nExp + errRandPrev.shape[0], 2, len(ls) ))
                            timeRand = np.zeros(( nExp + timeRandPrev.shape[0], len(ls) ))
                            errRand[-errRandPrev.shape[0]:, :, :] = errRandPrev
                            timeRand[-timeRandPrev.shape[0]:, :] = timeRandPrev
                        else:
                            data['tests']['gaussian']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)] = {}
                            dataTime['tests']['gaussian']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)] = {}
                            data['tests']['gaussian']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)]['SVD'] = errBest.tolist()
                            data['tests']['gaussian']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)]['norm2'] = norm2
                            data['tests']['gaussian']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)]['normFro'] = normFro
                            dataHere = data['tests']['gaussian']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)] 
                            dataHereTime = dataTime['tests']['gaussian']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)] 
                            errRand = np.zeros((nExp, 2, len(ls))) # Here we save the error from the random rank j approx
                            timeRand = np.zeros((nExp, len(ls)))
                        # Check if we have done the number of blocks experiment, otherwise create it
                        if nBlocks not in dataHere:
                            data['tests']['gaussian']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)][nBlocks] = {}
                            dataTime['tests']['gaussian']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)][nBlocks] = {}
                        dataHere = dataHere[nBlocks]
                        dataHereTime = dataHereTime[nBlocks]
                    for i3 in range(nExp):
                        for i4 in range(len(ls)):
                            seedLocal = random.randint(0, 100000)
                            seedGlobal = random.randint(0, 100000)
                            comm.Barrier()
                            Asketch, _, t_G = gaussian_sketch_1d(np.ascontiguousarray( A ), ls[i4], comm, 
                                                            side = 'right', seed = seedLocal, timings = True)
                            comm.Barrier()
                            if rank == 0:
                                if not np.all(np.isfinite(Asketch)):
                                    print("\n\n\n\nThere are nans in Asketch! \n\n\n\n")
                                # Compute the RSVD low rank approximation and its error
                                Q, _ = qr(Asketch, mode = 'reduced')
                                if not np.all(np.isfinite(Q)):
                                    print("\n\n\n\nThere are nans in Q! \n\n\n\n")
                                B = Q.T @ A
                                try:
                                    if not np.all(np.isfinite(B)):
                                        raise np.linalg.LinAlgError('non-finite values in sketch')
                                    U, S, V = svd(B, full_matrices=False)
                                    U = Q @ U
                                    # Compute the errors
                                    errRand[i3, 0, i4] = norm( A - U@np.diag(S)@V, 2 )
                                    errRand[i3, 1, i4] = norm( A - U@np.diag(S)@V, 'fro' )
                                except np.linalg.LinAlgError:
                                    errRand[i3, 0, i4] = np.nan
                                    errRand[i3, 1, i4] = np.nan
                                    print('SVD did not converge, errors set to NaN')
                                timeRand[i3, i4] = t_G
                                print("GAUSSIAN",  
                                    ", rank ", str(ls[i4]), "  2 NORM ",
                                    "\n error 2: ", errRand[i3, 0, i4], 
                                    "\n best   : ", errBest[0, i4],
                                    "\n rel   2: ", errRand[i3, 0, i4]/norm2,
                                    "\n relbest: ", errBest[0, i4]/norm2, "\n")
                                print("GAUSSIAN",  
                                    ", rank ", str(ls[i4]), " FROBENIUS NORM ",
                                    "\n error fro: ", errRand[i3, 1, i4], 
                                    "\n best     : ", errBest[1, i4],
                                    "\n rel   fro: ", errRand[i3, 1, i4]/normFro,
                                    "\n rel best : ", errBest[1, i4]/normFro, "\n")
                                print(" Time to sketch ", t_G, " seconds\n")
                    if rank == 0:
                        # Save our results in the data frame
                        dataHere = errRand.tolist()
                        dataHereTime['times'] = timeRand.tolist()
                        # Save to data and dataTime
                        data['tests']['gaussian']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)][nBlocks] = dataHere
                        dataTime['tests']['gaussian']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)][nBlocks] = dataHereTime
                        # Save intermediate dataframes to avoid losing everything in case of crash
                        saveFiles(data, dataTime)
                        print("Saved intermediate results to json files\n")







# ####################################################
# ####################################################
# ### A16 MATRICES (coherence-controlled)

# flag = True
# flagExcept = False

# for i2 in range(len(sizesA)):
#     for r_frac in rs_A16_fracs:
#         for ct in coherence_ts:
#             m, n = sizesA[i2]
#             r_A16 = int(r_frac * n)
#             ls = [int(k_frac * m) for k_frac in k_fracs]
#             A = np.zeros((1,1), dtype = np.float64)
#             AT = np.zeros((1,1), dtype = np.float64)
#             mat_key = 'A16m' + str(m) + 'n' + str(n) + 'rfrac' + str(round(r_frac,6)) + 'ct' + str(ct)
#             if rank == 0:
#                 print("\n\n\nTesting A16 of size " + str(sizesA[i2]) +
#                       " r_frac=" + str(r_frac) + " (r=" + str(r_A16) + ") ct=" + str(ct) + "\n")
#                 try:
#                     A, _ = create_A16(m, n, r=r_A16, coherence_t=ct)
#                 except Exception as e:
#                     print("\n\nError creating A16:", str(e), "\n\n")
#                     flagExcept = True
#                 if not flagExcept:
#                     AT = np.ascontiguousarray(A.T)
#                     A = np.nan_to_num(A)
#                     errBest = np.zeros( (2, len(ls)) )
#                     U_a16, S_a16, _ = svd(A, full_matrices=False)
#                     lev_a16 = norm(U_a16, axis = 1)
#                     print("\n\n Leverage score gap: ", np.max(lev_a16) - np.min(lev_a16), ' coherence: ', np.max(lev_a16))
#                     norm2 = float(S_a16[0])
#                     normFro = float(sqrt( np.sum(S_a16**2) ))
#                     errBest[0, :] = np.array( [ S_a16[k+1] for k in ls ] )
#                     errBest[1, :] = np.array( [ sqrt( np.sum(S_a16[k:]**2) ) for k in ls ] )
#                     print("Finished SVD for A16")
#             flagExcept = comm.bcast(flagExcept, root=0)
#             if flagExcept:
#                 flagExcept = False
#                 continue
#             m = comm.bcast(m, root=0)
#             n = comm.bcast(n, root=0)
#             comm.Barrier()
#             # Leverage scores of A after block Hadamard (c_hrht first step)
#             if m % size == 0 and ((m // size) & (m // size - 1)) == 0: # FWHT needs a power of two block size
#                 A_had_lev, _ = c_rand_hadamard_cpp(A, m, n, comm, seedLocal=166297)
#                 if rank == 0:
#                     try:
#                         if not np.all(np.isfinite(A_had_lev)):
#                             raise np.linalg.LinAlgError('non-finite values')
#                         U_lev, _, _ = svd(A_had_lev, full_matrices=False)
#                         if mat_key not in dataLev:
#                             dataLev[mat_key] = {}
#                         levScores = (U_lev**2).sum(axis=1)
#                         dataLev[mat_key][nBlocks] = np.max(levScores) - np.min(levScores)
#                         saveLev(dataLev)
#                     except np.linalg.LinAlgError:
#                         print('SVD for leverage scores did not converge, skipping')
#             if 'bhlsh' in sketchings:
#                 if rank == 0:
#                     print(" \n\n       BHLSH \n\n ")
#                     if mat_key not in data['tests']['bhlsh']:
#                         data['tests']['bhlsh'][mat_key] = {}
#                         dataTime['tests']['bhlsh'][mat_key] = {}
#                         data['tests']['bhlsh'][mat_key]['SVD'] = errBest.tolist()
#                         data['tests']['bhlsh'][mat_key]['norm2'] = norm2
#                         data['tests']['bhlsh'][mat_key]['normFro'] = normFro
#                     dataHere = data['tests']['bhlsh'][mat_key]
#                     dataHereTime = dataTime['tests']['bhlsh'][mat_key]
#                     if nBlocks not in dataHere:
#                         data['tests']['bhlsh'][mat_key][nBlocks] = {}
#                         dataTime['tests']['bhlsh'][mat_key][nBlocks] = {}
#                     dataHere = dataHere[nBlocks]
#                     dataHereTime = dataHereTime[nBlocks]
#                 flag = comm.bcast(flag, root=0)
#                 if flag:
#                     for s in s_values:
#                         if rank == 0:
#                             errRand = np.zeros((nExp, 2, len(ls)))
#                             timeRand = np.zeros((nExp, len(ls)))
#                             if 's' + str(s) not in dataHere:
#                                 dataHere['s' + str(s)] = {}
#                                 dataHereTime['s' + str(s)] = {}
#                         flag = comm.bcast(flag, root=0)
#                         if flag:
#                             for i3 in range(nExp):
#                                 for i4 in range(len(ls)):
#                                     seedLocal = random.randint(0, 100000)
#                                     seedGlobal = random.randint(0, 100000)
#                                     Asketch, t_c_hrht = c_hrht_cpp(AT, n, m, min(n, ls[i4]), comm, seedLocal=seedLocal, seedGlobal=seedGlobal, zeta=s)
#                                     if rank == 0:
#                                         Asketch = Asketch.T
#                                         Q, _ = qr(Asketch, mode='reduced')
#                                         B = Q.T @ A
#                                         try:
#                                             if not np.all(np.isfinite(B)):
#                                                 raise np.linalg.LinAlgError('non-finite values in sketch')
#                                             U_b, S_b, V_b = svd(B, full_matrices=False)
#                                             U_b = Q @ U_b
#                                             errRand[i3, 0, i4] = norm(A - U_b@np.diag(S_b)@V_b, 2)
#                                             errRand[i3, 1, i4] = norm(A - U_b@np.diag(S_b)@V_b, 'fro')
#                                         except np.linalg.LinAlgError:
#                                             errRand[i3, 0, i4] = np.nan
#                                             errRand[i3, 1, i4] = np.nan
#                                             print('SVD did not converge, errors set to NaN')
#                                         timeRand[i3, i4] = t_c_hrht
#                                         print("s: ", str(s),  
#                                             ", rank ", str(ls[i4]), "  2 NORM ",
#                                             "\n error 2: ", errRand[i3, 0, i4], 
#                                             "\n best   : ", errBest[0, i4],
#                                             "\n rel   2: ", errRand[i3, 0, i4]/norm2,
#                                             "\n relbest: ", errBest[0, i4]/norm2, "\n")
#                                         print("s: ", str(s),  
#                                             ", rank ", str(ls[i4]), " FROBENIUS NORM ",
#                                             "\n error fro: ", errRand[i3, 1, i4], 
#                                             "\n best     : ", errBest[1, i4],
#                                             "\n rel   fro: ", errRand[i3, 1, i4]/normFro,
#                                             "\n rel best : ", errBest[1, i4]/normFro, "\n")
#                                         print(" Time to sketch ", t_c_hrht, " seconds\n")
#                         if rank == 0:
#                             dataHere['s' + str(s)] = errRand.tolist()
#                             dataHereTime['s' + str(s)]['m'] = m
#                             dataHereTime['s' + str(s)]['n'] = n
#                             dataHereTime['s' + str(s)]['times'] = timeRand.tolist()
#                 if rank == 0:
#                     data['tests']['bhlsh'][mat_key][nBlocks] = dataHere
#                     dataTime['tests']['bhlsh'][mat_key][nBlocks] = dataHereTime
#                     saveFiles(data, dataTime)
#                     print("Saved intermediate results\n")
#             if 'bd-hrht' in sketchings:
#                 if rank == 0:
#                     print(" \n\n       bd-hrht \n\n ")
#                     if mat_key not in data['tests']['bd-hrht']:
#                         data['tests']['bd-hrht'][mat_key] = {}
#                         dataTime['tests']['bd-hrht'][mat_key] = {}
#                         data['tests']['bd-hrht'][mat_key]['SVD'] = errBest.tolist()
#                         data['tests']['bd-hrht'][mat_key]['norm2'] = norm2
#                         data['tests']['bd-hrht'][mat_key]['normFro'] = normFro
#                     dataHere = data['tests']['bd-hrht'][mat_key]
#                     dataHereTime = dataTime['tests']['bd-hrht'][mat_key]
#                     if nBlocks not in dataHere:
#                         data['tests']['bd-hrht'][mat_key][nBlocks] = {}
#                         dataTime['tests']['bd-hrht'][mat_key][nBlocks] = {}
#                     dataHere = dataHere[nBlocks]
#                     dataHereTime = dataHereTime[nBlocks]
#                 for s in s_values:
#                     if rank == 0:
#                         errRand = np.zeros((nExp, 2, len(ls)))
#                         timeRand = np.zeros((nExp, len(ls)))
#                     for i3 in range(nExp):
#                         for i4 in range(len(ls)):
#                             seedLocal = random.randint(0, 100000)
#                             seedGlobal = random.randint(0, 100000)
#                             comm.Barrier()
#                             Asketch, t_BD = bd_hrht_cpp(AT, n, m, min(n, ls[i4]), comm, seedLocal=seedLocal, seedGlobal=seedGlobal, zeta=s)
#                             comm.Barrier()
#                             if rank == 0:
#                                 Asketch = Asketch.T
#                                 Q, _ = qr(Asketch, mode='reduced')
#                                 B = Q.T @ A
#                                 try:
#                                     if not np.all(np.isfinite(B)):
#                                         raise np.linalg.LinAlgError('non-finite values in sketch')
#                                     U_b, S_b, V_b = svd(B, full_matrices=False)
#                                     U_b = Q @ U_b
#                                     errRand[i3, 0, i4] = norm(A - U_b@np.diag(S_b)@V_b, 2)
#                                     errRand[i3, 1, i4] = norm(A - U_b@np.diag(S_b)@V_b, 'fro')
#                                 except np.linalg.LinAlgError:
#                                     errRand[i3, 0, i4] = np.nan
#                                     errRand[i3, 1, i4] = np.nan
#                                     print('SVD did not converge, errors set to NaN')
#                                 timeRand[i3, i4] = t_BD
#                     if rank == 0:
#                         s_key = 's' + str(s)
#                         data['tests']['bd-hrht'][mat_key][nBlocks][s_key] = errRand.tolist()
#                         dataTime['tests']['bd-hrht'][mat_key][nBlocks][s_key] = {'times': timeRand.tolist()}
#                         saveFiles(data, dataTime)
#                         print("Saved intermediate results\n")
#             if 'sparseStack' in sketchings:
#                 if rank == 0:
#                     print(" \n\n       sparseStack \n\n ")
#                     if mat_key not in data['tests']['sparseStack']:
#                         data['tests']['sparseStack'][mat_key] = {}
#                         dataTime['tests']['sparseStack'][mat_key] = {}
#                         data['tests']['sparseStack'][mat_key]['SVD'] = errBest.tolist()
#                         data['tests']['sparseStack'][mat_key]['norm2'] = norm2
#                         data['tests']['sparseStack'][mat_key]['normFro'] = normFro
#                     dataHere = data['tests']['sparseStack'][mat_key]
#                     dataHereTime = dataTime['tests']['sparseStack'][mat_key]
#                     if nBlocks not in dataHere:
#                         data['tests']['sparseStack'][mat_key][nBlocks] = {}
#                         dataTime['tests']['sparseStack'][mat_key][nBlocks] = {}
#                     dataHere = dataHere[nBlocks]
#                     dataHereTime = dataHereTime[nBlocks]
#                 for s in s_values:
#                     if rank == 0:
#                         errRand = np.zeros((nExp, 2, len(ls)))
#                         timeRand = np.zeros((nExp, len(ls)))
#                     for i3 in range(nExp):
#                         for i4 in range(len(ls)):
#                             seedLocal = random.randint(0, 100000)
#                             seedGlobal = random.randint(0, 100000)
#                             comm.Barrier()
#                             Asketch, _, t_S = sparse_stack(AT, n, m, min(n, ls[i4]), comm, side='left',
#                                                            zeta=s, seed=seedLocal, testing=False, timings=True)
#                             comm.Barrier()
#                             if rank == 0:
#                                 Asketch = Asketch.T
#                                 Q, _ = qr(Asketch, mode='reduced')
#                                 B = Q.T @ A
#                                 try:
#                                     if not np.all(np.isfinite(B)):
#                                         raise np.linalg.LinAlgError('non-finite values in sketch')
#                                     U_b, S_b, V_b = svd(B, full_matrices=False)
#                                     U_b = Q @ U_b
#                                     errRand[i3, 0, i4] = norm(A - U_b@np.diag(S_b)@V_b, 2)
#                                     errRand[i3, 1, i4] = norm(A - U_b@np.diag(S_b)@V_b, 'fro')
#                                 except np.linalg.LinAlgError:
#                                     errRand[i3, 0, i4] = np.nan
#                                     errRand[i3, 1, i4] = np.nan
#                                     print('SVD did not converge, errors set to NaN')
#                                 timeRand[i3, i4] = t_S
#                                 print("SPARSE STACK",  
#                                         ", rank ", str(ls[i4]), "  2 NORM ",
#                                         "\n error 2: ", errRand[i3, 0, i4], 
#                                         "\n best   : ", errBest[0, i4],
#                                         "\n rel   2: ", errRand[i3, 0, i4]/norm2,
#                                         "\n relbest: ", errBest[0, i4]/norm2, "\n")
#                                 print("SPARSE STACK",  
#                                     ", rank ", str(ls[i4]), " FROBENIUS NORM ",
#                                     "\n error fro: ", errRand[i3, 1, i4], 
#                                     "\n best     : ", errBest[1, i4],
#                                     "\n rel   fro: ", errRand[i3, 1, i4]/normFro,
#                                     "\n rel best : ", errBest[1, i4]/normFro, "\n")
#                                 print(" Time to sketch ", t_S, " seconds\n")
#                     if rank == 0:
#                         s_key = 's' + str(s)
#                         data['tests']['sparseStack'][mat_key][nBlocks][s_key] = errRand.tolist()
#                         dataTime['tests']['sparseStack'][mat_key][nBlocks][s_key] = {'times': timeRand.tolist()}
#                         saveFiles(data, dataTime)
#                         print("Saved intermediate results\n")
#             if 'gaussian' in sketchings:
#                 if rank == 0:
#                     print(" \n\n       gaussian \n\n ")
#                     if mat_key not in data['tests']['gaussian']:
#                         data['tests']['gaussian'][mat_key] = {}
#                         dataTime['tests']['gaussian'][mat_key] = {}
#                         data['tests']['gaussian'][mat_key]['SVD'] = errBest.tolist()
#                         data['tests']['gaussian'][mat_key]['norm2'] = norm2
#                         data['tests']['gaussian'][mat_key]['normFro'] = normFro
#                     dataHere = data['tests']['gaussian'][mat_key]
#                     dataHereTime = dataTime['tests']['gaussian'][mat_key]
#                     if nBlocks not in dataHere:
#                         data['tests']['gaussian'][mat_key][nBlocks] = {}
#                         dataTime['tests']['gaussian'][mat_key][nBlocks] = {}
#                     dataHere = dataHere[nBlocks]
#                     dataHereTime = dataHereTime[nBlocks]
#                 for i3 in range(nExp):
#                     for i4 in range(len(ls)):
#                         seedLocal = random.randint(0, 100000)
#                         seedGlobal = random.randint(0, 100000)
#                         comm.Barrier()
#                         Asketch, _, t_G = gaussian_sketch_1d(np.ascontiguousarray(A), min(n, ls[i4]), comm,
#                                                              side='right', seed=seedLocal, timings=True)
#                         comm.Barrier()
#                         if rank == 0:
#                             Q, _ = qr(Asketch, mode='reduced')
#                             B = Q.T @ A
#                             try:
#                                 if not np.all(np.isfinite(B)):
#                                     raise np.linalg.LinAlgError('non-finite values in sketch')
#                                 U_b, S_b, V_b = svd(B, full_matrices=False)
#                                 U_b = Q @ U_b
#                                 errRand[i3, 0, i4] = norm(A - U_b@np.diag(S_b)@V_b, 2)
#                                 errRand[i3, 1, i4] = norm(A - U_b@np.diag(S_b)@V_b, 'fro')
#                             except np.linalg.LinAlgError:
#                                 errRand[i3, 0, i4] = np.nan
#                                 errRand[i3, 1, i4] = np.nan
#                                 print('SVD did not converge, errors set to NaN')
#                             timeRand[i3, i4] = t_G
#                             print("GAUSSIAN",  
#                                 ", rank ", str(ls[i4]), "  2 NORM ",
#                                 "\n error 2: ", errRand[i3, 0, i4], 
#                                 "\n best   : ", errBest[0, i4],
#                                 "\n rel   2: ", errRand[i3, 0, i4]/norm2,
#                                 "\n relbest: ", errBest[0, i4]/norm2, "\n")
#                             print("GAUSSIAN",  
#                                 ", rank ", str(ls[i4]), " FROBENIUS NORM ",
#                                 "\n error fro: ", errRand[i3, 1, i4], 
#                                 "\n best     : ", errBest[1, i4],
#                                 "\n rel   fro: ", errRand[i3, 1, i4]/normFro,
#                                 "\n rel best : ", errBest[1, i4]/normFro, "\n")
#                             print(" Time to sketch ", t_G, " seconds\n")
#                 if rank == 0:
#                     data['tests']['gaussian'][mat_key][nBlocks] = errRand.tolist()
#                     dataTime['tests']['gaussian'][mat_key][nBlocks] = {'times': timeRand.tolist()}
#                     saveFiles(data, dataTime)
#                     print("Saved intermediate results\n")



####################################################
####################################################
### V MATRICES (semi-orthogonal test matrices)

flag = True
flagExcept = False

for i1 in range(len(matsV)):
    for i2 in range(len(sizesV)):
        m, n = sizesV[i2]
        ls = [int(k_frac * m) for k_frac in k_fracs]
        A = np.zeros((1,1), dtype = np.float64)
        AT = np.zeros((1,1), dtype = np.float64)
        mat_key = 'V' + str(matsV[i1]) + 'm' + str(m) + 'n' + str(n)
        if rank == 0:
            print("\n\n\nTesting V matrix V" + str(matsV[i1]) + " of size " + str(sizesV[i2]) + "\n")
            try:
                A, _ = createTestMatrix(m=m, n=n, test=matsV[i1], mode='orth')
                m, n = A.shape
            except Exception as e:
                print("Error creating V" + str(matsV[i1]) + ": " + str(e) + "\n")
                flagExcept = True
            if not flagExcept:
                AT = np.ascontiguousarray(A.T)
                A = np.nan_to_num(A)
                # Semi-orthogonal: all singular values = 1
                norm2 = 1.0
                normFro = float(sqrt(float(n)))
                errBest = np.zeros( (2, len(ls)) )
                errBest[0, :] = np.array( [ 1.0 for k in ls ] )
                errBest[1, :] = np.array( [ sqrt(max(0.0, float(n - k))) for k in ls ] )
                print("V" + str(matsV[i1]) + " norm2=" + str(norm2) + " normFro=" + str(normFro))
        flagExcept = comm.bcast(flagExcept, root=0)
        if flagExcept:
            flagExcept = False
            continue
        m = comm.bcast(m, root=0)
        n = comm.bcast(n, root=0)
        ls = [int(k_frac * m) for k_frac in k_fracs]
        comm.Barrier()
        # Leverage scores of A after block Hadamard (c_hrht first step)
        if m % size == 0 and ((m // size) & (m // size - 1)) == 0: # FWHT needs a power of two block size
            A_had_lev, _ = c_rand_hadamard_cpp(A, m, n, comm, seedLocal=166297)
            if rank == 0:
                try:
                    if not np.all(np.isfinite(A_had_lev)):
                        raise np.linalg.LinAlgError('non-finite values')
                    U_lev, _, _ = svd(A_had_lev, full_matrices=False)
                    if mat_key not in dataLev:
                        dataLev[mat_key] = {}
                    levScores = (U_lev**2).sum(axis=1)
                    dataLev[mat_key][nBlocks] = np.max(levScores) - np.min(levScores)
                    saveLev(dataLev)
                except np.linalg.LinAlgError:
                    print('SVD for leverage scores did not converge, skipping')
        if 'bhlsh' in sketchings:
            if rank == 0:
                print(" \n\n       BHLSH \n\n ")
                if mat_key not in data['tests']['bhlsh']:
                    data['tests']['bhlsh'][mat_key] = {}
                    dataTime['tests']['bhlsh'][mat_key] = {}
                    data['tests']['bhlsh'][mat_key]['SVD'] = errBest.tolist()
                    data['tests']['bhlsh'][mat_key]['norm2'] = norm2
                    data['tests']['bhlsh'][mat_key]['normFro'] = normFro
                dataHere = data['tests']['bhlsh'][mat_key]
                dataHereTime = dataTime['tests']['bhlsh'][mat_key]
                if nBlocks not in dataHere:
                    data['tests']['bhlsh'][mat_key][nBlocks] = {}
                    dataTime['tests']['bhlsh'][mat_key][nBlocks] = {}
                dataHere = dataHere[nBlocks]
                dataHereTime = dataHereTime[nBlocks]
            flag = comm.bcast(flag, root=0)
            if flag:
                for s in s_values:
                    if rank == 0:
                        errRand = np.zeros((nExp, 2, len(ls)))
                        timeRand = np.zeros((nExp, len(ls)))
                        dilRand = np.zeros((nExp, 2, len(ls)))
                        if 's' + str(s) not in dataHere:
                            dataHere['s' + str(s)] = {}
                            dataHereTime['s' + str(s)] = {}
                    flag = comm.bcast(flag, root=0)
                    if flag:
                        for i3 in range(nExp):
                            for i4 in range(len(ls)):
                                seedLocal = random.randint(0, 100000)
                                seedGlobal = random.randint(0, 100000)
                                Asketch, t_c_hrht = c_hrht_cpp(AT, n, m, min(n, ls[i4]), comm, seedLocal=seedLocal, seedGlobal=seedGlobal, zeta=s)
                                if rank == 0:
                                    try:
                                        if not np.all(np.isfinite(Asketch)):
                                            raise np.linalg.LinAlgError('non-finite values in Asketch')
                                        sv_sk = np.linalg.svd(Asketch, compute_uv=False)
                                        dilRand[i3, 0, i4] = float(sv_sk[-1])
                                        dilRand[i3, 1, i4] = float(sv_sk[0])
                                        if len(sv_sk) < min( Asketch.shape ):
                                            dilRand[i3, 0, i4] = 0.0 # Means we lost singular values
                                    except np.linalg.LinAlgError:
                                        dilRand[i3, 0, i4] = np.nan
                                        dilRand[i3, 1, i4] = np.nan
                                        print('SVD of sketch did not converge, dilation set to NaN')
                                    Asketch = Asketch.T
                                    Q, _ = qr(Asketch, mode='reduced')
                                    B = Q.T @ A
                                    try:
                                        if not np.all(np.isfinite(B)):
                                            raise np.linalg.LinAlgError('non-finite values in sketch')
                                        U_b, S_b, V_b = svd(B, full_matrices=False)
                                        U_b = Q @ U_b
                                        errRand[i3, 0, i4] = norm(A - U_b@np.diag(S_b)@V_b, 2)
                                        errRand[i3, 1, i4] = norm(A - U_b@np.diag(S_b)@V_b, 'fro')
                                    except np.linalg.LinAlgError:
                                        errRand[i3, 0, i4] = np.nan
                                        errRand[i3, 1, i4] = np.nan
                                        print('SVD did not converge, errors set to NaN')
                                    timeRand[i3, i4] = t_c_hrht
                                    print("s: ", str(s),  
                                        ", rank ", str(ls[i4]), "  2 NORM ",
                                        "\n error 2: ", errRand[i3, 0, i4], 
                                        "\n best   : ", errBest[0, i4],
                                        "\n rel   2: ", errRand[i3, 0, i4]/norm2,
                                        "\n relbest: ", errBest[0, i4]/norm2, "\n")
                                    print("s: ", str(s),  
                                        ", rank ", str(ls[i4]), " FROBENIUS NORM ",
                                        "\n error fro: ", errRand[i3, 1, i4], 
                                        "\n best     : ", errBest[1, i4],
                                        "\n rel   fro: ", errRand[i3, 1, i4]/normFro,
                                        "\n rel best : ", errBest[1, i4]/normFro, "\n")
                                    print("Dilation: ", dilRand[i3, 0, i4], " | ", dilRand[i3, 1, i4])
                                    print("\n Time to sketch ", t_c_hrht, " seconds\n")
                    if rank == 0:
                        dataHere['s' + str(s)] = errRand.tolist()
                        dataHereTime['s' + str(s)]['m'] = m
                        dataHereTime['s' + str(s)]['n'] = n
                        dataHereTime['s' + str(s)]['times'] = timeRand.tolist()
                        if mat_key not in dataDil['tests']['bhlsh']:
                            dataDil['tests']['bhlsh'][mat_key] = {}
                        if nBlocks not in dataDil['tests']['bhlsh'][mat_key]:
                            dataDil['tests']['bhlsh'][mat_key][nBlocks] = {}
                        dataDil['tests']['bhlsh'][mat_key][nBlocks]['s' + str(s)] = dilRand.tolist()
            if rank == 0:
                data['tests']['bhlsh'][mat_key][nBlocks] = dataHere
                dataTime['tests']['bhlsh'][mat_key][nBlocks] = dataHereTime
                saveFiles(data, dataTime)
                saveDil(dataDil)
                print("Saved intermediate results\n")
        if 'rkw' in sketchings:
            nRoundsList = rkw_nRounds(n // size) # Same order as RKW_FACTORS, AT has n rows
            if rank == 0:
                print(" \n\n       1D-RKW, nRounds = " + str(nRoundsList) + " \n\n ")
                if mat_key not in data['tests']['rkw']:
                    data['tests']['rkw'][mat_key] = {}
                    dataTime['tests']['rkw'][mat_key] = {}
                    data['tests']['rkw'][mat_key]['SVD'] = errBest.tolist()
                    data['tests']['rkw'][mat_key]['norm2'] = norm2
                    data['tests']['rkw'][mat_key]['normFro'] = normFro
                dataHere = data['tests']['rkw'][mat_key]
                dataHereTime = dataTime['tests']['rkw'][mat_key]
                if nBlocks not in dataHere:
                    data['tests']['rkw'][mat_key][nBlocks] = {}
                    dataTime['tests']['rkw'][mat_key][nBlocks] = {}
                dataHere = dataHere[nBlocks]
                dataHereTime = dataHereTime[nBlocks]
                dataHere['nRounds'] = nRoundsList
                dataHereTime['nRounds'] = nRoundsList
            flag = comm.bcast(flag, root=0)
            if flag:
                for i_f in range(len(RKW_FACTORS)):
                    nRounds = nRoundsList[i_f]
                    for s in s_values:
                        if rank == 0:
                            errRand = np.zeros((nExp, 2, len(ls)))
                            timeRand = np.zeros((nExp, len(ls)))
                            dilRand = np.zeros((nExp, 2, len(ls)))
                            if rkw_tag(RKW_FACTORS[i_f]) + '_s' + str(s) not in dataHere:
                                dataHere[rkw_tag(RKW_FACTORS[i_f]) + '_s' + str(s)] = {}
                                dataHereTime[rkw_tag(RKW_FACTORS[i_f]) + '_s' + str(s)] = {}
                        flag = comm.bcast(flag, root=0)
                        if flag:
                            for i3 in range(nExp):
                                for i4 in range(len(ls)):
                                    seedLocal = random.randint(0, 100000)
                                    seedGlobal = random.randint(0, 100000)
                                    Asketch, t_rkw = rkw_1d_cpp(AT, n, m, min(n, ls[i4]), comm, nRounds, seedLocal=seedLocal, seedGlobal=seedGlobal, zeta=s)
                                    if rank == 0:
                                        try:
                                            if not np.all(np.isfinite(Asketch)):
                                                raise np.linalg.LinAlgError('non-finite values in Asketch')
                                            sv_sk = np.linalg.svd(Asketch, compute_uv=False)
                                            dilRand[i3, 0, i4] = float(sv_sk[-1])
                                            dilRand[i3, 1, i4] = float(sv_sk[0])
                                            if len(sv_sk) < min( Asketch.shape ):
                                                dilRand[i3, 0, i4] = 0.0 # Means we lost singular values
                                        except np.linalg.LinAlgError:
                                            dilRand[i3, 0, i4] = np.nan
                                            dilRand[i3, 1, i4] = np.nan
                                            print('SVD of sketch did not converge, dilation set to NaN')
                                        Asketch = Asketch.T
                                        Q, _ = qr(Asketch, mode='reduced')
                                        B = Q.T @ A
                                        try:
                                            if not np.all(np.isfinite(B)):
                                                raise np.linalg.LinAlgError('non-finite values in sketch')
                                            U_b, S_b, V_b = svd(B, full_matrices=False)
                                            U_b = Q @ U_b
                                            errRand[i3, 0, i4] = norm(A - U_b@np.diag(S_b)@V_b, 2)
                                            errRand[i3, 1, i4] = norm(A - U_b@np.diag(S_b)@V_b, 'fro')
                                        except np.linalg.LinAlgError:
                                            errRand[i3, 0, i4] = np.nan
                                            errRand[i3, 1, i4] = np.nan
                                            print('SVD did not converge, errors set to NaN')
                                        timeRand[i3, i4] = t_rkw
                                        print("nRounds: ", nRounds, " s: ", str(s),  
                                            ", rank ", str(ls[i4]), "  2 NORM ",
                                            "\n error 2: ", errRand[i3, 0, i4], 
                                            "\n best   : ", errBest[0, i4],
                                            "\n rel   2: ", errRand[i3, 0, i4]/norm2,
                                            "\n relbest: ", errBest[0, i4]/norm2, "\n")
                                        print("nRounds: ", nRounds, " s: ", str(s),  
                                            ", rank ", str(ls[i4]), " FROBENIUS NORM ",
                                            "\n error fro: ", errRand[i3, 1, i4], 
                                            "\n best     : ", errBest[1, i4],
                                            "\n rel   fro: ", errRand[i3, 1, i4]/normFro,
                                            "\n rel best : ", errBest[1, i4]/normFro, "\n")
                                        print("Dilation: ", dilRand[i3, 0, i4], " | ", dilRand[i3, 1, i4])
                                        print("\n Time to sketch ", t_rkw, " seconds\n")
                        if rank == 0:
                            dataHere[rkw_tag(RKW_FACTORS[i_f]) + '_s' + str(s)] = errRand.tolist()
                            dataHereTime[rkw_tag(RKW_FACTORS[i_f]) + '_s' + str(s)]['m'] = m
                            dataHereTime[rkw_tag(RKW_FACTORS[i_f]) + '_s' + str(s)]['n'] = n
                            dataHereTime[rkw_tag(RKW_FACTORS[i_f]) + '_s' + str(s)]['times'] = timeRand.tolist()
                            if mat_key not in dataDil['tests']['rkw']:
                                dataDil['tests']['rkw'][mat_key] = {}
                            if nBlocks not in dataDil['tests']['rkw'][mat_key]:
                                dataDil['tests']['rkw'][mat_key][nBlocks] = {}
                            dataDil['tests']['rkw'][mat_key][nBlocks][rkw_tag(RKW_FACTORS[i_f]) + '_s' + str(s)] = dilRand.tolist()
                            dataDil['tests']['rkw'][mat_key][nBlocks]['nRounds'] = nRoundsList
            if rank == 0:
                data['tests']['rkw'][mat_key][nBlocks] = dataHere
                dataTime['tests']['rkw'][mat_key][nBlocks] = dataHereTime
                saveFiles(data, dataTime)
                saveDil(dataDil)
                print("Saved intermediate results\n")
        if 'bd-hrht' in sketchings:
            if rank == 0:
                print(" \n\n       bd-hrht \n\n ")
                if mat_key not in data['tests']['bd-hrht']:
                    data['tests']['bd-hrht'][mat_key] = {}
                    dataTime['tests']['bd-hrht'][mat_key] = {}
                    data['tests']['bd-hrht'][mat_key]['SVD'] = errBest.tolist()
                    data['tests']['bd-hrht'][mat_key]['norm2'] = norm2
                    data['tests']['bd-hrht'][mat_key]['normFro'] = normFro
                dataHere = data['tests']['bd-hrht'][mat_key]
                dataHereTime = dataTime['tests']['bd-hrht'][mat_key]
                if nBlocks not in dataHere:
                    data['tests']['bd-hrht'][mat_key][nBlocks] = {}
                    dataTime['tests']['bd-hrht'][mat_key][nBlocks] = {}
                dataHere = dataHere[nBlocks]
                dataHereTime = dataHereTime[nBlocks]
            if rank == 0:
                dilRand = np.zeros((nExp, 2, len(ls)))
            for s in s_values:
                if rank == 0:
                    errRand = np.zeros((nExp, 2, len(ls)))
                    timeRand = np.zeros((nExp, len(ls)))
                for i3 in range(nExp):
                    for i4 in range(len(ls)):
                        seedLocal = random.randint(0, 100000)
                        seedGlobal = random.randint(0, 100000)
                        comm.Barrier()
                        Asketch, t_BD = bd_hrht_cpp(AT, n, m, min(n, ls[i4]), comm, seedLocal=seedLocal, seedGlobal=seedGlobal, zeta=s)
                        comm.Barrier()
                        if rank == 0:
                            try:
                                if not np.all(np.isfinite(Asketch)):
                                    raise np.linalg.LinAlgError('non-finite values in Asketch')
                                sv_sk = np.linalg.svd(Asketch, compute_uv=False)
                                dilRand[i3, 0, i4] = float(sv_sk[-1])
                                dilRand[i3, 1, i4] = float(sv_sk[0])
                                if len(sv_sk) < min( Asketch.shape ):
                                            dilRand[i3, 0, i4] = 0.0 # Means we lost singular values
                            except np.linalg.LinAlgError:
                                dilRand[i3, 0, i4] = np.nan
                                dilRand[i3, 1, i4] = np.nan
                                print('SVD of sketch did not converge, dilation set to NaN')
                            Asketch = Asketch.T
                            Q, _ = qr(Asketch, mode='reduced')
                            B = Q.T @ A
                            try:
                                if not np.all(np.isfinite(B)):
                                    raise np.linalg.LinAlgError('non-finite values in sketch')
                                U_b, S_b, V_b = svd(B, full_matrices=False)
                                U_b = Q @ U_b
                                errRand[i3, 0, i4] = norm(A - U_b@np.diag(S_b)@V_b, 2)
                                errRand[i3, 1, i4] = norm(A - U_b@np.diag(S_b)@V_b, 'fro')
                            except np.linalg.LinAlgError:
                                errRand[i3, 0, i4] = np.nan
                                errRand[i3, 1, i4] = np.nan
                                print('SVD did not converge, errors set to NaN')
                            timeRand[i3, i4] = t_BD
                            print("bd-hrht",  
                                ", rank ", str(ls[i4]), "  2 NORM ",
                                "\n error 2: ", errRand[i3, 0, i4], 
                                "\n best   : ", errBest[0, i4],
                                "\n rel   2: ", errRand[i3, 0, i4]/norm2,
                                "\n relbest: ", errBest[0, i4]/norm2, "\n")
                            print("bd-hrht",  
                                ", rank ", str(ls[i4]), " FROBENIUS NORM ",
                                "\n error fro: ", errRand[i3, 1, i4], 
                                "\n best     : ", errBest[1, i4],
                                "\n rel   fro: ", errRand[i3, 1, i4]/normFro,
                                "\n rel best : ", errBest[1, i4]/normFro, "\n")
                            print("Dilation: ", dilRand[i3, 0, i4], " | ", dilRand[i3, 1, i4])
                            print("\n Time to sketch ", t_BD, " seconds\n")
                if rank == 0:
                    s_key = 's' + str(s)
                    data['tests']['bd-hrht'][mat_key][nBlocks][s_key] = errRand.tolist()
                    dataTime['tests']['bd-hrht'][mat_key][nBlocks][s_key] = {'times': timeRand.tolist()}
                    if mat_key not in dataDil['tests']['bd-hrht']:
                        dataDil['tests']['bd-hrht'][mat_key] = {}
                    dataDil['tests']['bd-hrht'][mat_key][nBlocks] = dilRand.tolist()
                    saveFiles(data, dataTime)
                    saveDil(dataDil)
                    print("Saved intermediate results\n")
        if 'sparseStack' in sketchings:
            if rank == 0:
                print(" \n\n       sparseStack \n\n ")
                if mat_key not in data['tests']['sparseStack']:
                    data['tests']['sparseStack'][mat_key] = {}
                    dataTime['tests']['sparseStack'][mat_key] = {}
                    data['tests']['sparseStack'][mat_key]['SVD'] = errBest.tolist()
                    data['tests']['sparseStack'][mat_key]['norm2'] = norm2
                    data['tests']['sparseStack'][mat_key]['normFro'] = normFro
                dataHere = data['tests']['sparseStack'][mat_key]
                dataHereTime = dataTime['tests']['sparseStack'][mat_key]
                if nBlocks not in dataHere:
                    data['tests']['sparseStack'][mat_key][nBlocks] = {}
                    dataTime['tests']['sparseStack'][mat_key][nBlocks] = {}
                dataHere = dataHere[nBlocks]
                dataHereTime = dataHereTime[nBlocks]
            if rank == 0:
                dilRand = np.zeros((nExp, 2, len(ls)))
            for s in s_values:
                if rank == 0:
                    errRand = np.zeros((nExp, 2, len(ls)))
                    timeRand = np.zeros((nExp, len(ls)))
                for i3 in range(nExp):
                    for i4 in range(len(ls)):
                        seedLocal = random.randint(0, 100000)
                        seedGlobal = random.randint(0, 100000)
                        comm.Barrier()
                        Asketch, _, t_S = sparse_stack(AT, n, m, min(n, ls[i4]), comm, side='left',
                                                       zeta=s, seed=seedLocal, testing=False, timings=True)
                        comm.Barrier()
                        if rank == 0:
                            try:
                                if not np.all(np.isfinite(Asketch)):
                                    raise np.linalg.LinAlgError('non-finite values in Asketch')
                                sv_sk = np.linalg.svd(Asketch, compute_uv=False)
                                dilRand[i3, 0, i4] = float(sv_sk[-1])
                                dilRand[i3, 1, i4] = float(sv_sk[0])
                                if len(sv_sk) < min( Asketch.shape ):
                                            dilRand[i3, 0, i4] = 0.0 # Means we lost singular values
                            except np.linalg.LinAlgError:
                                dilRand[i3, 0, i4] = np.nan
                                dilRand[i3, 1, i4] = np.nan
                                print('SVD of sketch did not converge, dilation set to NaN')
                            Asketch = Asketch.T
                            Q, _ = qr(Asketch, mode='reduced')
                            B = Q.T @ A
                            try:
                                if not np.all(np.isfinite(B)):
                                    raise np.linalg.LinAlgError('non-finite values in sketch')
                                U_b, S_b, V_b = svd(B, full_matrices=False)
                                U_b = Q @ U_b
                                errRand[i3, 0, i4] = norm(A - U_b@np.diag(S_b)@V_b, 2)
                                errRand[i3, 1, i4] = norm(A - U_b@np.diag(S_b)@V_b, 'fro')
                            except np.linalg.LinAlgError:
                                errRand[i3, 0, i4] = np.nan
                                errRand[i3, 1, i4] = np.nan
                                print('SVD did not converge, errors set to NaN')
                            timeRand[i3, i4] = t_S
                            print("SPARSE STACK",  
                                ", rank ", str(ls[i4]), "  2 NORM ",
                                "\n error 2: ", errRand[i3, 0, i4], 
                                "\n best   : ", errBest[0, i4],
                                "\n rel   2: ", errRand[i3, 0, i4]/norm2,
                                "\n relbest: ", errBest[0, i4]/norm2, "\n")
                            print("SPARSE STACK",  
                                ", rank ", str(ls[i4]), " FROBENIUS NORM ",
                                "\n error fro: ", errRand[i3, 1, i4], 
                                "\n best     : ", errBest[1, i4],
                                "\n rel   fro: ", errRand[i3, 1, i4]/normFro,
                                "\n rel best : ", errBest[1, i4]/normFro, "\n")
                            print("Dilation: ", dilRand[i3, 0, i4], " | ", dilRand[i3, 1, i4])
                            print("\n Time to sketch ", t_S, " seconds\n")
                if rank == 0:
                    s_key = 's' + str(s)
                    data['tests']['sparseStack'][mat_key][nBlocks][s_key] = errRand.tolist()
                    dataTime['tests']['sparseStack'][mat_key][nBlocks][s_key] = {'times': timeRand.tolist()}
                    if mat_key not in dataDil['tests']['sparseStack']:
                        dataDil['tests']['sparseStack'][mat_key] = {}
                    dataDil['tests']['sparseStack'][mat_key][nBlocks] = dilRand.tolist()
                    saveFiles(data, dataTime)
                    saveDil(dataDil)
                    print("Saved intermediate results\n")
        if 'gaussian' in sketchings:
            if rank == 0:
                print(" \n\n       gaussian \n\n ")
                if mat_key not in data['tests']['gaussian']:
                    data['tests']['gaussian'][mat_key] = {}
                    dataTime['tests']['gaussian'][mat_key] = {}
                    data['tests']['gaussian'][mat_key]['SVD'] = errBest.tolist()
                    data['tests']['gaussian'][mat_key]['norm2'] = norm2
                    data['tests']['gaussian'][mat_key]['normFro'] = normFro
                dataHere = data['tests']['gaussian'][mat_key]
                dataHereTime = dataTime['tests']['gaussian'][mat_key]
                if nBlocks not in dataHere:
                    data['tests']['gaussian'][mat_key][nBlocks] = {}
                    dataTime['tests']['gaussian'][mat_key][nBlocks] = {}
                dataHere = dataHere[nBlocks]
                dataHereTime = dataHereTime[nBlocks]
            if rank == 0:
                dilRand = np.zeros((nExp, 2, len(ls)))
            for i3 in range(nExp):
                for i4 in range(len(ls)):
                    seedLocal = random.randint(0, 100000)
                    seedGlobal = random.randint(0, 100000)
                    comm.Barrier()
                    Asketch, _, t_G = gaussian_sketch_1d(np.ascontiguousarray(A), min(n, ls[i4]), comm,
                                                         side='right', seed=seedLocal, timings=True)
                    comm.Barrier()
                    if rank == 0:
                        try:
                            if not np.all(np.isfinite(Asketch)):
                                raise np.linalg.LinAlgError('non-finite values in Asketch')
                            sv_sk = np.linalg.svd(Asketch, compute_uv=False)
                            dilRand[i3, 0, i4] = float(sv_sk[-1])
                            dilRand[i3, 1, i4] = float(sv_sk[0])
                            if len(sv_sk) < min( Asketch.shape ):
                                            dilRand[i3, 0, i4] = 0.0 # Means we lost singular values
                        except np.linalg.LinAlgError:
                            dilRand[i3, 0, i4] = np.nan
                            dilRand[i3, 1, i4] = np.nan
                            print('SVD of sketch did not converge, dilation set to NaN')
                        Q, _ = qr(Asketch, mode='reduced')
                        B = Q.T @ A
                        try:
                            if not np.all(np.isfinite(B)):
                                raise np.linalg.LinAlgError('non-finite values in sketch')
                            U_b, S_b, V_b = svd(B, full_matrices=False)
                            U_b = Q @ U_b
                            errRand[i3, 0, i4] = norm(A - U_b@np.diag(S_b)@V_b, 2)
                            errRand[i3, 1, i4] = norm(A - U_b@np.diag(S_b)@V_b, 'fro')
                        except np.linalg.LinAlgError:
                            errRand[i3, 0, i4] = np.nan
                            errRand[i3, 1, i4] = np.nan
                            print('SVD did not converge, errors set to NaN')
                        timeRand[i3, i4] = t_G
                        print("GAUSSIAN",  
                            ", rank ", str(ls[i4]), "  2 NORM ",
                            "\n error 2: ", errRand[i3, 0, i4], 
                            "\n best   : ", errBest[0, i4],
                            "\n rel   2: ", errRand[i3, 0, i4]/norm2,
                            "\n relbest: ", errBest[0, i4]/norm2, "\n")
                        print("GAUSSIAN",  
                            ", rank ", str(ls[i4]), " FROBENIUS NORM ",
                            "\n error fro: ", errRand[i3, 1, i4], 
                            "\n best     : ", errBest[1, i4],
                            "\n rel   fro: ", errRand[i3, 1, i4]/normFro,
                            "\n rel best : ", errBest[1, i4]/normFro, "\n")
                        print("Dilation: ", dilRand[i3, 0, i4], " | ", dilRand[i3, 1, i4])
                        print("\n Time to sketch ", t_G, " seconds\n")
            if rank == 0:
                data['tests']['gaussian'][mat_key][nBlocks] = errRand.tolist()
                dataTime['tests']['gaussian'][mat_key][nBlocks] = {'times': timeRand.tolist()}
                if mat_key not in dataDil['tests']['gaussian']:
                    dataDil['tests']['gaussian'][mat_key] = {}
                dataDil['tests']['gaussian'][mat_key][nBlocks] = dilRand.tolist()
                saveFiles(data, dataTime)
                saveDil(dataDil)
                print("Saved intermediate results\n")

####################################################
####################################################
### MATRICES FROM SUITESPARSE

flag = True
flagExcept = False
m, n = 0, 0


for i1 in range(len(matsS)):
    A = np.zeros((1,1), dtype = np.float64)
    AT = np.zeros((1,1), dtype = np.float64)
    if rank == 0:
        print("\n\n\nTesting matrix from SuiteSparse S" + str(matsS[i1]) + "\n")
        A, _ = createTestMatrix(test = int( matsS[i1] ), mode = "ss")
        m, n = A.shape
        ls = [int(k_frac * m) for k_frac in k_fracs]
        print("Matrix loaded of size ", A.shape, ", target ranks:", ls, "\n\n")
        if( np.isnan(A).any() ):
            print("\n\n\n\nThere are nans in A! \n\n\n\n")
        if( np.isinf(A).any() ):
            print("\n\n\n\nThere are infs in A! \n\n\n\n")
        A = np.nan_to_num(A) # Just in case there are nans in the matrix, we replace them by zeros
        AT = np.ascontiguousarray(A.T)
        # See if we've done experiments with this matrix before, if so we skip the SVD computation and just load the best errors from the data frame
        # if ('S' + str( matsS[i1] ) in data['tests']['bhlsh']):
        #     errBest = np.array( data['tests']['bhlsh']['S' + str( matsS[i1] )]['SVD'] )
        #     norm2 = data['tests']['bhlsh']['S' + str( matsS[i1] )]['norm2']
        #     normFro = data['tests']['bhlsh']['S' + str( matsS[i1] )]['normFro']
        # elif( 'S' + str( matsS[i1] ) in data['tests']['sparseStack']):
        #         errBest = np.array( data['tests']['sparseStack']['S' + str( matsS[i1] )]['SVD'] )
        #         norm2 = data['tests']['sparseStack']['S' + str( matsS[i1] )]['norm2']
        #         normFro = data['tests']['sparseStack']['S' + str( matsS[i1] )]['normFro']
        # elif( 'S' + str( matsS[i1] ) in data['tests']['gaussian']):
        #         errBest = np.array( data['tests']['gaussian']['S' + str( matsS[i1] )]['SVD'] )
        #         norm2 = data['tests']['gaussian']['S' + str( matsS[i1] )]['norm2']
        #         normFro = data['tests']['gaussian']['S' + str( matsS[i1] )]['normFro']
        # elif( 'S' + str( matsS[i1] ) in data['tests']['bd-hrht']):
        #         errBest = np.array( data['tests']['bd-hrht']['S' + str( matsS[i1] )]['SVD'] )
        #         norm2 = data['tests']['bd-hrht']['S' + str( matsS[i1] )]['norm2']
        #         normFro = data['tests']['bd-hrht']['S' + str( matsS[i1] )]['normFro']
        if True:
            errBest = np.zeros( (2, len(ls) ) ) # Here we save the error from the best rank j approx via SVD
            norm2 = norm(A, 2)
            normFro = norm(A, 'fro')
            try:
                start = time.time()
                U, S, Vt = svd(A, full_matrices=False)
                end = time.time() - start
                print("SVD done in ", end, " seconds")
                print("2 Norm: ", norm2, " Frobenius norm: ", normFro, "\n")
                flagExcept = False
            except Exception as e:
                print("\n\n\n\nSVD failed with error: ", str(e), "\nTrying with QR\n\n\n\n\n")
                try:
                    start = time.time()
                    Q, R = qr(A)
                    nz = np.where(np.diag(R) == 0 )[0] # Where in the diagonal we have zeros
                    R_nz = R[0:nz[0], 0:nz[0]] # Remove those zero blocks
                    U, S, Vt = svd(R, full_matrices=False)
                    U = Q @ U
                    end = time.time() - start
                    print("QR + SVD done in ", end, " seconds")
                    print("2 Norm: ", norm2, " Frobenius norm: ", normFro, "\n")
                    flagExcept = False
                except Exception:
                    flagExcept = True
                    continue
            errBest[0, :] = np.array( [ S[k+1] for k in ls  ] )
            errBest[1, :] = np.array( [ sqrt( np.sum(S[k:]**2) ) for k in ls ] )
    flagExcept = comm.bcast(flagExcept, root=0)
    m = comm.bcast(m, root=0)
    n = comm.bcast(n, root=0)
    ls = [int(k_frac * m) for k_frac in k_fracs]  # broadcast to all ranks
    if flagExcept:
        continue # There was an error with the SVD computation, we skip this experiment
    comm.Barrier() # Other processors wait
    # Leverage scores of A after block Hadamard (c_hrht first step)
    if m % size == 0 and ((m // size) & (m // size - 1)) == 0: # FWHT needs a power of two block size
        _lev_key_s = 'S' + str(matsS[i1])
        A_had_lev, _ = c_rand_hadamard_cpp(A, m, n, comm, seedLocal=166297)
        if rank == 0:
            try:
                if not np.all(np.isfinite(A_had_lev)):
                    raise np.linalg.LinAlgError('non-finite values')
                U_lev, _, _ = svd(A_had_lev, full_matrices=False)
                if _lev_key_s not in dataLev:
                    dataLev[_lev_key_s] = {}
                levScores = (U_lev**2).sum(axis=1)
                dataLev[_lev_key_s][nBlocks] = np.max(levScores) - np.min(levScores)
                saveLev(dataLev)
            except np.linalg.LinAlgError:
                print('SVD for leverage scores did not converge, skipping')
    # Now we start iterating over the different experiments
    if 'bhlsh' in sketchings:
        if rank == 0:
            print(" \n\n       BHLSH \n\n ")
            # if 'S' + str( matsS[i1] ) in data['tests']['bhlsh']:
            if False:
                # flag = False # We've already done this experiment, leave
                print("\n\nWe already did this experiment, append to another round of experiments \n\n")
            else:
                data['tests']['bhlsh']['S' + str( matsS[i1] )] = {}
                dataTime['tests']['bhlsh']['S' + str( matsS[i1] )] = {}
                data['tests']['bhlsh']['S' + str( matsS[i1] )]['SVD'] = errBest.tolist()
                data['tests']['bhlsh']['S' + str( matsS[i1] )]['norm2'] = norm2
                data['tests']['bhlsh']['S' + str( matsS[i1] )]['normFro'] = normFro
            dataHere = data['tests']['bhlsh']['S' + str( matsS[i1] )] 
            dataHereTime = dataTime['tests']['bhlsh']['S' + str( matsS[i1] )] 
            # We now check if we've already done experiments with this number of blocks, if not we create the dictionary for it, if so we just append to it
            if nBlocks not in dataHere:
                data['tests']['bhlsh']['S' + str( matsS[i1] )][nBlocks] = {}
                dataTime['tests']['bhlsh']['S' + str( matsS[i1] )][nBlocks] = {}
            dataHere = dataHere[nBlocks]
            dataHereTime = dataHereTime[nBlocks]
        flag = comm.bcast(flag, root=0)
        if flag:
            for s in s_values:
                if rank == 0:
                    errRand = np.zeros((nExp, 2, len(ls))) # Here we save the error from the random rank j approx
                    timeRand = np.zeros((nExp, len(ls)))
                    if 's' + str(s) in dataHere:
                        print("\n\nWe already did this s, appending to more experiments\n\n")
                        flagS = False # We've already done this experiment, append
                        errRandPrev = np.array( dataHere['s' + str(s)] )
                        timeRandPrev = np.array( dataHereTime['s' + str(s)]['times'] )
                        errRand = np.zeros(( nExp + errRandPrev.shape[0], 2, len(ls) ))
                        timeRand = np.zeros(( nExp + timeRandPrev.shape[0], len(ls) ))
                        errRand[-errRandPrev.shape[0]:, :, :] = errRandPrev
                        timeRand[-timeRandPrev.shape[0]:, :] = timeRandPrev
                    else:
                        flagS = True
                        dataHere['s' + str(s)] = {}
                        dataHereTime['s' + str(s)] = {}
                flag = comm.bcast(flag, root=0)
                if flag:
                    for i3 in range(nExp):
                        for i4 in range(len(ls)):
                            seedLocal = random.randint(0, 100000)
                            seedGlobal = random.randint(0, 100000)
                            Asketch, t_c_hrht = c_hrht_cpp(AT, n, m, min(n, ls[i4]), comm, seedLocal=seedLocal, seedGlobal=seedGlobal, zeta=s)
                            if rank == 0:
                                if not np.all(np.isfinite(Asketch)):
                                    print("\n\n\n\nThere are nans in Asketch! \n\n\n\n")
                                Asketch = Asketch.T
                                # Compute the RSVD low rank approximation and its error
                                Q, _ = qr(Asketch, mode = 'reduced')
                                if not np.all(np.isfinite(Q)):
                                    print("\n\n\n\nThere are nans in Q! \n\n\n\n")
                                B = Q.T @ A
                                try:
                                    if not np.all(np.isfinite(B)):
                                        raise np.linalg.LinAlgError('non-finite values in sketch')
                                    U, S, V = svd(B, full_matrices=False)
                                    U = Q @ U
                                    # Compute the errors
                                    errRand[i3, 0, i4] = norm( A - U@np.diag(S)@V, 2 )
                                    errRand[i3, 1, i4] = norm( A - U@np.diag(S)@V, 'fro' )
                                except np.linalg.LinAlgError:
                                    errRand[i3, 0, i4] = np.nan
                                    errRand[i3, 1, i4] = np.nan
                                    print('SVD did not converge, errors set to NaN')
                                timeRand[i3, i4] = t_c_hrht
                                print("s: ", str(s),  
                                    ", rank ", str(min( n, ls[i4] )), "  2 NORM ",
                                    "\n error 2: ", errRand[i3, 0, i4], 
                                    "\n best   : ", errBest[0, i4],
                                    "\n rel   2: ", errRand[i3, 0, i4]/norm2,
                                    "\n relbest: ", errBest[0, i4]/norm2, "\n")
                                print("s: ", str(s),  
                                    ", rank ", str(min( n, ls[i4] )), " FROBENIUS NORM ",
                                    "\n error fro: ", errRand[i3, 1, i4], 
                                    "\n best     : ", errBest[1, i4],
                                    "\n rel   fro: ", errRand[i3, 1, i4]/normFro,
                                    "\n rel best : ", errBest[1, i4]/normFro, "\n")
                                print(" Time to sketch ", t_c_hrht, " seconds\n")
                    if rank == 0:
                        # Save our results in the data frame
                        if flagS:
                            # Append from start
                            dataHere['s' + str(s)] = errRand.tolist()
                            dataHereTime['s' + str(s)]['m'] = m
                            dataHereTime['s' + str(s)]['n'] = n
                            dataHereTime['s' + str(s)]['times'] = timeRand.tolist()
                        else:
                            # Append to previous results
                            dataHere['s' + str(s)] = errRand.tolist()
                            dataHereTime['s' + str(s)]['times'] = timeRand.tolist()
            if rank == 0:
                # Save to data and dataTime
                data['tests']['bhlsh']['S' + str( matsS[i1] )][nBlocks] = dataHere
                dataTime['tests']['bhlsh']['S' + str( matsS[i1] )][nBlocks] = dataHereTime
                # Save intermediate dataframes to avoid losing everything in case of crash
                saveFiles(data, dataTime)
                print("Saved intermediate results to json files\n")
    if 'rkw' in sketchings:
        nRoundsList = rkw_nRounds(n // size) # Same order as RKW_FACTORS, AT has n rows
        if rank == 0:
            print(" \n\n       1D-RKW, nRounds = " + str(nRoundsList) + " \n\n ")
            # Keep the results of other numbers of processors for this matrix
            data['tests']['rkw'].setdefault('S' + str( matsS[i1] ), {})
            dataTime['tests']['rkw'].setdefault('S' + str( matsS[i1] ), {})
            data['tests']['rkw']['S' + str( matsS[i1] )]['SVD'] = errBest.tolist()
            data['tests']['rkw']['S' + str( matsS[i1] )]['norm2'] = norm2
            data['tests']['rkw']['S' + str( matsS[i1] )]['normFro'] = normFro
            dataHere = data['tests']['rkw']['S' + str( matsS[i1] )] 
            dataHereTime = dataTime['tests']['rkw']['S' + str( matsS[i1] )] 
            # We now check if we've already done experiments with this number of blocks, if not we create the dictionary for it, if so we just append to it
            if nBlocks not in dataHere:
                data['tests']['rkw']['S' + str( matsS[i1] )][nBlocks] = {}
                dataTime['tests']['rkw']['S' + str( matsS[i1] )][nBlocks] = {}
            dataHere = dataHere[nBlocks]
            dataHereTime = dataHereTime[nBlocks]
            dataHere['nRounds'] = nRoundsList
            dataHereTime['nRounds'] = nRoundsList
        flag = comm.bcast(flag, root=0)
        if flag:
            for i_f in range(len(RKW_FACTORS)):
                nRounds = nRoundsList[i_f]
                for s in s_values:
                    if rank == 0:
                        errRand = np.zeros((nExp, 2, len(ls))) # Here we save the error from the random rank j approx
                        timeRand = np.zeros((nExp, len(ls)))
                        if rkw_tag(RKW_FACTORS[i_f]) + '_s' + str(s) in dataHere:
                            print("\n\nWe already did this nRounds and s, appending to more experiments\n\n")
                            flagS = False # We've already done this experiment, append
                            errRandPrev = np.array( dataHere[rkw_tag(RKW_FACTORS[i_f]) + '_s' + str(s)] )
                            timeRandPrev = np.array( dataHereTime[rkw_tag(RKW_FACTORS[i_f]) + '_s' + str(s)]['times'] )
                            errRand = np.zeros(( nExp + errRandPrev.shape[0], 2, len(ls) ))
                            timeRand = np.zeros(( nExp + timeRandPrev.shape[0], len(ls) ))
                            errRand[-errRandPrev.shape[0]:, :, :] = errRandPrev
                            timeRand[-timeRandPrev.shape[0]:, :] = timeRandPrev
                        else:
                            flagS = True
                            dataHere[rkw_tag(RKW_FACTORS[i_f]) + '_s' + str(s)] = {}
                            dataHereTime[rkw_tag(RKW_FACTORS[i_f]) + '_s' + str(s)] = {}
                    flag = comm.bcast(flag, root=0)
                    if flag:
                        for i3 in range(nExp):
                            for i4 in range(len(ls)):
                                seedLocal = random.randint(0, 100000)
                                seedGlobal = random.randint(0, 100000)
                                Asketch, t_rkw = rkw_1d_cpp(AT, n, m, min(n, ls[i4]), comm, nRounds, seedLocal=seedLocal, seedGlobal=seedGlobal, zeta=s)
                                if rank == 0:
                                    if not np.all(np.isfinite(Asketch)):
                                        print("\n\n\n\nThere are nans in Asketch! \n\n\n\n")
                                    Asketch = Asketch.T
                                    # Compute the RSVD low rank approximation and its error
                                    Q, _ = qr(Asketch, mode = 'reduced')
                                    if not np.all(np.isfinite(Q)):
                                        print("\n\n\n\nThere are nans in Q! \n\n\n\n")
                                    B = Q.T @ A
                                    try:
                                        if not np.all(np.isfinite(B)):
                                            raise np.linalg.LinAlgError('non-finite values in sketch')
                                        U, S, V = svd(B, full_matrices=False)
                                        U = Q @ U
                                        # Compute the errors
                                        errRand[i3, 0, i4] = norm( A - U@np.diag(S)@V, 2 )
                                        errRand[i3, 1, i4] = norm( A - U@np.diag(S)@V, 'fro' )
                                    except np.linalg.LinAlgError:
                                        errRand[i3, 0, i4] = np.nan
                                        errRand[i3, 1, i4] = np.nan
                                        print('SVD did not converge, errors set to NaN')
                                    timeRand[i3, i4] = t_rkw
                                    print("nRounds: ", nRounds, " s: ", str(s),  
                                        ", rank ", str(min( n, ls[i4] )), "  2 NORM ",
                                        "\n error 2: ", errRand[i3, 0, i4], 
                                        "\n best   : ", errBest[0, i4],
                                        "\n rel   2: ", errRand[i3, 0, i4]/norm2,
                                        "\n relbest: ", errBest[0, i4]/norm2, "\n")
                                    print("nRounds: ", nRounds, " s: ", str(s),  
                                        ", rank ", str(min( n, ls[i4] )), " FROBENIUS NORM ",
                                        "\n error fro: ", errRand[i3, 1, i4], 
                                        "\n best     : ", errBest[1, i4],
                                        "\n rel   fro: ", errRand[i3, 1, i4]/normFro,
                                        "\n rel best : ", errBest[1, i4]/normFro, "\n")
                                    print(" Time to sketch ", t_rkw, " seconds\n")
                        if rank == 0:
                            # Save our results in the data frame
                            if flagS:
                                # Append from start
                                dataHere[rkw_tag(RKW_FACTORS[i_f]) + '_s' + str(s)] = errRand.tolist()
                                dataHereTime[rkw_tag(RKW_FACTORS[i_f]) + '_s' + str(s)]['m'] = m
                                dataHereTime[rkw_tag(RKW_FACTORS[i_f]) + '_s' + str(s)]['n'] = n
                                dataHereTime[rkw_tag(RKW_FACTORS[i_f]) + '_s' + str(s)]['times'] = timeRand.tolist()
                            else:
                                # Append to previous results
                                dataHere[rkw_tag(RKW_FACTORS[i_f]) + '_s' + str(s)] = errRand.tolist()
                                dataHereTime[rkw_tag(RKW_FACTORS[i_f]) + '_s' + str(s)]['times'] = timeRand.tolist()
            if rank == 0:
                # Save to data and dataTime
                data['tests']['rkw']['S' + str( matsS[i1] )][nBlocks] = dataHere
                dataTime['tests']['rkw']['S' + str( matsS[i1] )][nBlocks] = dataHereTime
                # Save intermediate dataframes to avoid losing everything in case of crash
                saveFiles(data, dataTime)
                print("Saved intermediate results to json files\n")
    if 'bd-hrht' in sketchings:
        if rank == 0:
            print(" \n\n       bd-hrht \n\n ")
            if 'S' + str( matsS[i1] ) in data['tests']['bd-hrht']:
                # flag = False # We've already done this experiment, leave
                print("\n\nWe already did this experiment, append to another round of experiments \n\n")
                dataHere = data['tests']['bd-hrht']['S' + str( matsS[i1] )] 
                dataHereTime = dataTime['tests']['bd-hrht']['S' + str( matsS[i1] )] 
                dataHere['m'] = m
                dataHere['n'] = n
                errRandPrev = np.array( dataHere )
                timeRandPrev = np.array( dataHereTime['times'] )
                errRand = np.zeros(( nExp + errRandPrev.shape[0], 2, len(ls) ))
                timeRand = np.zeros(( nExp + timeRandPrev.shape[0], len(ls) ))
                errRand[-errRandPrev.shape[0]:, :, :] = errRandPrev
                timeRand[-timeRandPrev.shape[0]:, :] = timeRandPrev
            else:
                data['tests']['bd-hrht']['S' + str( matsS[i1] )] = {}
                dataTime['tests']['bd-hrht']['S' + str( matsS[i1] )] = {}
                data['tests']['bd-hrht']['S' + str( matsS[i1] )]['SVD'] = errBest.tolist()
                data['tests']['bd-hrht']['S' + str( matsS[i1] )]['norm2'] = norm2
                data['tests']['bd-hrht']['S' + str( matsS[i1] )]['normFro'] = normFro
                dataHere = data['tests']['bd-hrht']['S' + str( matsS[i1] )] 
                dataHereTime = dataTime['tests']['bd-hrht']['S' + str( matsS[i1] )] 
                errRand = np.zeros((nExp, 2, len(ls))) # Here we save the error from the random rank j approx
                timeRand = np.zeros((nExp, len(ls)))
            # Check if we have done the number of blocks experiment, otherwise create it
            if nBlocks not in dataHere:
                data['tests']['bd-hrht']['S' + str( matsS[i1] )][nBlocks] = {}
                dataTime['tests']['bd-hrht']['S' + str( matsS[i1] )] [nBlocks] = {}
            dataHere = dataHere[nBlocks]
            dataHereTime = dataHereTime[nBlocks]
        for s in s_values:
            if rank == 0:
                errRand = np.zeros((nExp, 2, len(ls)))
                timeRand = np.zeros((nExp, len(ls)))
            for i3 in range(nExp):
                for i4 in range(len(ls)):
                    seedLocal = random.randint(0, 100000)
                    seedGlobal = random.randint(0, 100000)
                    comm.Barrier()
                    Asketch, t_BD = bd_hrht_cpp(AT, n, m, min(n, ls[i4]), comm, seedLocal=seedLocal, seedGlobal=seedGlobal, zeta=s)
                    comm.Barrier()
                    if rank == 0:
                        Asketch = Asketch.T
                        if not np.all(np.isfinite(Asketch)):
                            print("\n\n\n\nThere are nans in Asketch! \n\n\n\n")
                        # Compute the RSVD low rank approximation and its error
                        Q, _ = qr(Asketch, mode = 'reduced')
                        if not np.all(np.isfinite(Q)):
                            print("\n\n\n\nThere are nans in Q! \n\n\n\n")
                        B = Q.T @ A
                        try:
                            if not np.all(np.isfinite(B)):
                                raise np.linalg.LinAlgError('non-finite values in sketch')
                            U, S, V = svd(B, full_matrices=False)
                            U = Q @ U
                            # Compute the errors
                            errRand[i3, 0, i4] = norm( A - U@np.diag(S)@V, 2 )
                            errRand[i3, 1, i4] = norm( A - U@np.diag(S)@V, 'fro' )
                        except np.linalg.LinAlgError:
                            errRand[i3, 0, i4] = np.nan
                            errRand[i3, 1, i4] = np.nan
                            print('SVD did not converge, errors set to NaN')
                        timeRand[i3, i4] = t_BD
                        print("bd-hrht",  
                            ", rank ", str(min( n, ls[i4] )), "  2 NORM ",
                            "\n error 2: ", errRand[i3, 0, i4], 
                            "\n best   : ", errBest[0, i4],
                            "\n rel   2: ", errRand[i3, 0, i4]/norm2,
                            "\n relbest: ", errBest[0, i4]/norm2, "\n")
                        print("bd-hrht",  
                            ", rank ", str(min( n, ls[i4] )), " FROBENIUS NORM ",
                            "\n error fro: ", errRand[i3, 1, i4], 
                            "\n best     : ", errBest[1, i4],
                            "\n rel   fro: ", errRand[i3, 1, i4]/normFro,
                            "\n rel best : ", errBest[1, i4]/normFro, "\n")
                        print(" Time to sketch ", t_BD, " seconds\n")
            if rank == 0:
                # Save our results in the data frame
                s_key = 's' + str(s)
                dataHere[s_key] = errRand.tolist()
                dataHereTime[s_key] = {'times': timeRand.tolist()}
                # Save to data and dataTime
                data['tests']['bd-hrht']['S' + str( matsS[i1] )][nBlocks] = dataHere
                dataTime['tests']['bd-hrht']['S' + str( matsS[i1] )][nBlocks] = dataHereTime
                # Save intermediate dataframes to avoid losing everything in case of crash
                saveFiles(data, dataTime)
                print("Saved intermediate results to json files\n")
    if 'sparseStack' in sketchings:
        if rank == 0:
            print(" \n\n       sparseStack \n\n ")
            if 'S' + str( matsS[i1] ) in data['tests']['sparseStack']:
                # flag = False # We've already done this experiment, leave
                print("\n\nWe already did this experiment, append to another round of experiments \n\n")
                dataHere = data['tests']['sparseStack']['S' + str( matsS[i1] )] 
                dataHereTime = dataTime['tests']['sparseStack']['S' + str( matsS[i1] )] 
                dataHere['m'] = m
                dataHere['n'] = n
                errRandPrev = np.array( dataHere )
                timeRandPrev = np.array( dataHereTime['times'] )
                errRand = np.zeros(( nExp + errRandPrev.shape[0], 2, len(ls) ))
                timeRand = np.zeros(( nExp + timeRandPrev.shape[0], len(ls) ))
                errRand[-errRandPrev.shape[0]:, :, :] = errRandPrev
                timeRand[-timeRandPrev.shape[0]:, :] = timeRandPrev
            else:
                data['tests']['sparseStack']['S' + str( matsS[i1] )] = {}
                dataTime['tests']['sparseStack']['S' + str( matsS[i1] )] = {}
                data['tests']['sparseStack']['S' + str( matsS[i1] )]['SVD'] = errBest.tolist()
                data['tests']['sparseStack']['S' + str( matsS[i1] )]['norm2'] = norm2
                data['tests']['sparseStack']['S' + str( matsS[i1] )]['normFro'] = normFro
                dataHere = data['tests']['sparseStack']['S' + str( matsS[i1] )] 
                dataHereTime = dataTime['tests']['sparseStack']['S' + str( matsS[i1] )] 
                errRand = np.zeros((nExp, 2, len(ls))) # Here we save the error from the random rank j approx
                timeRand = np.zeros((nExp, len(ls)))
            # Check if we have done the number of blocks experiment, otherwise create it
            if nBlocks not in dataHere:
                data['tests']['sparseStack']['S' + str( matsS[i1] )][nBlocks] = {}
                dataTime['tests']['sparseStack']['S' + str( matsS[i1] )] [nBlocks] = {}
            dataHere = dataHere[nBlocks]
            dataHereTime = dataHereTime[nBlocks]
        for s in s_values:
            if rank == 0:
                errRand = np.zeros((nExp, 2, len(ls)))
                timeRand = np.zeros((nExp, len(ls)))
            for i3 in range(nExp):
                for i4 in range(len(ls)):
                    seedLocal = random.randint(0, 100000)
                    seedGlobal = random.randint(0, 100000)
                    comm.Barrier()
                    Asketch, _, t_S = sparse_stack(AT, n, m, min( n, ls[i4] ), comm, side = 'left',
                                                    zeta=s, seed = seedLocal, testing = False, timings = True)
                    comm.Barrier()
                    if rank == 0:
                        Asketch = Asketch.T
                        if not np.all(np.isfinite(Asketch)):
                            print("\n\n\n\nThere are nans in Asketch! \n\n\n\n")
                        # Compute the RSVD low rank approximation and its error
                        Q, _ = qr(Asketch, mode = 'reduced')
                        if not np.all(np.isfinite(Q)):
                            print("\n\n\n\nThere are nans in Q! \n\n\n\n")
                        B = Q.T @ A
                        try:
                            if not np.all(np.isfinite(B)):
                                raise np.linalg.LinAlgError('non-finite values in sketch')
                            U, S, V = svd(B, full_matrices=False)
                            U = Q @ U
                            # Compute the errors
                            errRand[i3, 0, i4] = norm( A - U@np.diag(S)@V, 2 )
                            errRand[i3, 1, i4] = norm( A - U@np.diag(S)@V, 'fro' )
                        except np.linalg.LinAlgError:
                            errRand[i3, 0, i4] = np.nan
                            errRand[i3, 1, i4] = np.nan
                            print('SVD did not converge, errors set to NaN')
                        timeRand[i3, i4] = t_S
                        print("SPARSE STACK",  
                            ", rank ", str(min( n, ls[i4] )), "  2 NORM ",
                            "\n error 2: ", errRand[i3, 0, i4], 
                            "\n best   : ", errBest[0, i4],
                            "\n rel   2: ", errRand[i3, 0, i4]/norm2,
                            "\n relbest: ", errBest[0, i4]/norm2, "\n")
                        print("SPARSE STACK",  
                            ", rank ", str(min( n, ls[i4] )), " FROBENIUS NORM ",
                            "\n error fro: ", errRand[i3, 1, i4], 
                            "\n best     : ", errBest[1, i4],
                            "\n rel   fro: ", errRand[i3, 1, i4]/normFro,
                            "\n rel best : ", errBest[1, i4]/normFro, "\n")
                        print(" Time to sketch ", t_S, " seconds\n")
            if rank == 0:
                # Save our results in the data frame
                s_key = 's' + str(s)
                dataHere[s_key] = errRand.tolist()
                dataHereTime[s_key] = {'times': timeRand.tolist()}
                # Save to data and dataTime
                data['tests']['sparseStack']['S' + str( matsS[i1] )][nBlocks] = dataHere
                dataTime['tests']['sparseStack']['S' + str( matsS[i1] )][nBlocks] = dataHereTime
                # Save intermediate dataframes to avoid losing everything in case of crash
                saveFiles(data, dataTime)
                print("Saved intermediate results to json files\n")
    if 'gaussian' in sketchings:
        if rank == 0:
            print(" \n\n       gaussian \n\n ")
            if 'S' + str( matsS[i1] ) in data['tests']['gaussian']:
                # flag = False # We've already done this experiment, leave
                print("\n\nWe already did this experiment, append to another round of experiments \n\n")
                dataHere = data['tests']['gaussian']['S' + str( matsS[i1] )] 
                dataHereTime = dataTime['tests']['gaussian']['S' + str( matsS[i1] )] 
                dataHere['m'] = m
                dataHere['n'] = n
                errRandPrev = np.array( dataHere )
                timeRandPrev = np.array( dataHereTime['times'] )
                errRand = np.zeros(( nExp + errRandPrev.shape[0], 2, len(ls) ))
                timeRand = np.zeros(( nExp + timeRandPrev.shape[0], len(ls) ))
                errRand[-errRandPrev.shape[0]:, :, :] = errRandPrev
                timeRand[-timeRandPrev.shape[0]:, :] = timeRandPrev
            else:
                data['tests']['gaussian']['S' + str( matsS[i1] )] = {}
                dataTime['tests']['gaussian']['S' + str( matsS[i1] )] = {}
                data['tests']['gaussian']['S' + str( matsS[i1] )]['SVD'] = errBest.tolist()
                data['tests']['gaussian']['S' + str( matsS[i1] )]['norm2'] = norm2
                data['tests']['gaussian']['S' + str( matsS[i1] )]['normFro'] = normFro
                dataHere = data['tests']['gaussian']['S' + str( matsS[i1] )] 
                dataHereTime = dataTime['tests']['gaussian']['S' + str( matsS[i1] )] 
                errRand = np.zeros((nExp, 2, len(ls))) # Here we save the error from the random rank j approx
                timeRand = np.zeros((nExp, len(ls)))
            # Check if we have done the number of blocks experiment, otherwise create it
            if nBlocks not in dataHere:
                data['tests']['gaussian']['S' + str( matsS[i1] )][nBlocks] = {}
                dataTime['tests']['gaussian']['S' + str( matsS[i1] )][nBlocks] = {}
            dataHere = dataHere[nBlocks]
            dataHereTime = dataHereTime[nBlocks]
        for i3 in range(nExp):
            for i4 in range(len(ls)):
                seedLocal = random.randint(0, 100000)
                seedGlobal = random.randint(0, 100000)
                comm.Barrier()
                Asketch, _, t_G = gaussian_sketch_1d(np.ascontiguousarray( A ), min( n, ls[i4] ), comm, 
                                                    side = 'right', seed = seedLocal, timings = True)
                comm.Barrier()
                if rank == 0:
                    if not np.all(np.isfinite(Asketch)):
                        print("\n\n\n\nThere are nans in Asketch! \n\n\n\n")
                    # Compute the RSVD low rank approximation and its error
                    Q, _ = qr(Asketch, mode = 'reduced')
                    if not np.all(np.isfinite(Q)):
                        print("\n\n\n\nThere are nans in Q! \n\n\n\n")
                    B = Q.T @ A
                    try:
                        if not np.all(np.isfinite(B)):
                            raise np.linalg.LinAlgError('non-finite values in sketch')
                        U, S, V = svd(B, full_matrices=False)
                        U = Q @ U
                        # Compute the errors
                        errRand[i3, 0, i4] = norm( A - U@np.diag(S)@V, 2 )
                        errRand[i3, 1, i4] = norm( A - U@np.diag(S)@V, 'fro' )
                    except np.linalg.LinAlgError:
                        errRand[i3, 0, i4] = np.nan
                        errRand[i3, 1, i4] = np.nan
                        print('SVD did not converge, errors set to NaN')
                    timeRand[i3, i4] = t_G
                    print("GAUSSIAN",  
                        ", rank ", str(min( n, ls[i4] )), "  2 NORM ",
                        "\n error 2: ", errRand[i3, 0, i4], 
                        "\n best   : ", errBest[0, i4],
                        "\n rel   2: ", errRand[i3, 0, i4]/norm2,
                        "\n relbest: ", errBest[0, i4]/norm2, "\n")
                    print("GAUSSIAN",  
                        ", rank ", str(min( n, ls[i4] )), " FROBENIUS NORM ",
                        "\n error fro: ", errRand[i3, 1, i4], 
                        "\n best     : ", errBest[1, i4],
                        "\n rel   fro: ", errRand[i3, 1, i4]/normFro,
                        "\n rel best : ", errBest[1, i4]/normFro, "\n")
                    print(" Time to sketch ", t_G, " seconds\n")
        if rank == 0:
            # Save our results in the data frame
            dataHere = errRand.tolist()
            dataHereTime['times'] = timeRand.tolist()
            # Save to data and dataTime
            data['tests']['gaussian']['S' + str( matsS[i1] )][nBlocks] = dataHere
            dataTime['tests']['gaussian']['S' + str( matsS[i1] )][nBlocks] = dataHereTime
            # Save intermediate dataframes to avoid losing everything in case of crash
            saveFiles(data, dataTime)
            print("Saved intermediate results to json files\n")



MPI.Finalize()