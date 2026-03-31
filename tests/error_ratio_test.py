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
from src.block_hlsh.hlsh import c_hrht, bd_hrht
from tests.createTestMatrices import createTestMatrix
import time


fName = "./data/ErrorRatio/error_ratio_l8_1d_loc.json" # sketching size, which sketch, local or not
fNameT = "./data/ErrorRatio/time_l8_1d_loc.json" # sketching size, which sketch, local or not
# l = 2**9 # Sketching size
# ls = [2**5, 2**6, 2**7, 2**8, 2**9, 2**10]
ls = [ 100, 250, 500, 750, 1000]
sketchings = ['bhlsh', 'bd-hrht', 'sparseStack', 'gaussian'] # 'bhlsh', 'gaussian', 'sparseStack', 'bd-hrht'
# sketchings = ['bd-hrht']
verbose = True
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
nBlocks = 'p' + str(size) # For the dictionary
# rs = [ 25, 50, 100, 150] 
# ps = [ 0.5, 1.1, 1.5, 2.1, 3.0 ]
rs = [25, 150]
ps = [0.5, 2.5]
# sizesA = [ [2**14, 2**11], [2**14, 2**12], [2**14, 2**13],
#            [2**15, 2**11], [2**15, 2**12], [2**15, 2**13],
#            [2**16, 2**11], [2**16, 2**12], [2**16, 2**13] ] # Sizes for the synthetic data
# sizesA = [ [2**14, 2**11], [2**15, 2**12], [2**16, 2**13] ]
sizesA = [ [2**15, 2**13], [2**14, 2**14] ]
# sizesA = [ [2**13, 2**11] ] # Debugging size 
matsS = [i for i in range(1, 31)]
# matsA = [7, 8, 10, 11] # A matrices who only need m and n as inputs
matsA = [] # No experiments here
# matsAparam = [12, 13, 14, 15] # A matrices who also need p and r as parameters
matsAparam = []
# rotLevels = [0, 2, 4, 8] # Rotation levels to consider
# rotLevels = [0, 1, 4]
rotLevels = [0, 4]
nExp = 2 # Number experiments to do per random matrix, each time we generate a new random matrix (different seed)



def saveFiles(data, dataTime, fName = fName, fNameT = fNameT):
    # Save the json file
    with open(fName, 'w') as f:
        json.dump(data, f)
    f.close()
    with open(fNameT, 'w') as f:
        json.dump(dataTime, f)
    f.close()


####### SET UP DICTIONARY
data = {}
if rank == 0:
    print("Testing various matrices for Error Ratios")
    if os.path.exists(fName):
        with open(fName, 'r') as f:
            data = json.load(f)
        f.close()
        with open(fNameT, 'r') as f:
            dataTime = json.load(f)
        f.close()
    else:
        # Dictionary for the errors
        data = {} # Here we save the meta data of these experiments
        data['matsS'] = matsS
        data['matsA'] = matsA
        data['matsAparam'] = matsAparam
        data['sizesA'] = sizesA
        data['rs'] = rs
        data['ps'] = ps
        data['ls'] = ls
        data['tests'] = {} # Here is where we save the actual experiments
        data['tests']['bhlsh'] = {}
        data['tests']['gaussian'] = {}
        data['tests']['sparseStack'] = {}
        data['tests']['bd-hrht'] = {}
        # Dictionary for the timings
        dataTime = {}
        dataTime['matsS'] = matsS
        dataTime['matsA'] = matsA
        dataTime['matsAparam'] = matsAparam
        dataTime['sizesA'] = sizesA
        dataTime['rs'] = rs
        dataTime['ps'] = ps
        dataTime['ls'] = ls
        dataTime['tests'] = {}
        dataTime['tests']['bhlsh'] = {}
        dataTime['tests']['gaussian'] = {}
        dataTime['tests']['sparseStack'] = {}
        dataTime['tests']['bd-hrht'] = {}

####### RUN EXPERIMENTS

####################################################
####################################################
### Start by testing the A matrices with parameters

flag = True
flagExcept = False


for i1 in range(len(matsAparam)):
    if i1 >= 2:
        for i2 in range(len(sizesA)):
            for i3 in range(len(ps)):
                p = ps[i3]
                for i4 in range(len(rs)):
                    r = rs[i4]
                    m, n = sizesA[i2]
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
                        if i1 < 2:
                            errBest = np.zeros( (2, len(ls) ) ) # Here we save the error from the best rank j approx via SVD
                            norm2 = norm(A, 2)
                            normFro = norm(A, 'fro')
                            # In this case we know the SVD because this is a diagonal matrix, using this here to save time
                            U = np.eye(m, n)
                            S = np.diag(A)
                            V = np.eye(n, n)
                            errBest[0, :] = np.array( [ S[k+1] for k in ls  ] )
                            errBest[1, :] = np.array( [ sqrt( np.sum(S[k:]**2) ) for k in ls ] )
                            print("Finished computing svd of matrix (diagonal)")
                        else:
                            errBest = np.zeros( (2, len(ls) ) ) # Here we save the error from the best rank j approx via SVD
                            S = svd(A, full_matrices = False, compute_uv = False)
                            norm2 = S[0]
                            normFro = sqrt( np.sum(S**2) )
                            errBest[0, :] = np.array( [ S[k + 1] for k in ls  ] )
                            errBest[1, :] = np.array( [ sqrt( np.sum(S[k:]**2) ) for k in ls ] )
                            print("Finished computing svd of matrix (svd numpy)")
                    comm.Barrier() # Other processors wait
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
                            for rotLevel in rotLevels:
                                if rank == 0:
                                    errRand = np.zeros((nExp, 2, len(ls))) # Here we save the error from the random rank j approx
                                    timeRand = np.zeros((nExp, len(ls)))
                                    if 'rL' + str(rotLevel) in dataHere:
                                        print("\n\nWe already did this rotation level, appending to more experiments\n\n")
                                        flagS = False # We've already done this experiment, append
                                        errRandPrev = np.array( dataHere['rL' + str(rotLevel)] )
                                        timeRandPrev = np.array( dataHereTime['rL' + str(rotLevel)]['times'] )
                                        errRand = np.zeros(( nExp + errRandPrev.shape[0], 2, len(ls) ))
                                        timeRand = np.zeros(( nExp + timeRandPrev.shape[0], len(ls) ))
                                        errRand[-errRandPrev.shape[0]:, :, :] = errRandPrev
                                        timeRand[-timeRandPrev.shape[0]:, :] = timeRandPrev
                                    else:
                                        flagS = True
                                        dataHere['rL' + str(rotLevel)] = {}
                                        dataHereTime['rL' + str(rotLevel)] = {}
                                flag = comm.bcast(flag, root=0)
                                if flag:
                                    for i3 in range(nExp):
                                        for i4 in range(len(ls)):
                                            seedLocal = random.randint(0, 100000)
                                            seedGlobal = random.randint(0, 100000)
                                            Asketch, t_c_hrht = c_hrht(AT, n, m, ls[i4], comm, seedLocal = seedLocal,
                                                            seedGlobal = seedGlobal, side = 'left',
                                                            rotLevel = rotLevel, timings = True)
                                            if rank == 0:
                                                if( np.isnan(Asketch).any() ):
                                                    print("\n\n\n\nThere are nans in Asketch! \n\n\n\n")
                                                Asketch = Asketch.T
                                                # Compute the RSVD low rank approximation and its error
                                                Q, _ = qr(Asketch, mode = 'reduced')
                                                if( np.isnan(Q).any() ):
                                                    print("\n\n\n\nThere are nans in Q! \n\n\n\n")
                                                B = Q.T @ A
                                                U, S, V = svd(B, full_matrices=False)
                                                U = Q @ U
                                                # Compute the errors
                                                errRand[i3, 0, i4] = norm( A - U@np.diag(S)@V, 2 )
                                                errRand[i3, 1, i4] = norm( A - U@np.diag(S)@V, 'fro' )
                                                timeRand[i3, i4] = t_c_hrht
                                                print("RotLevel: ", str(rotLevel),  
                                                    ", rank ", str(ls[i4]), "  2 NORM ",
                                                    "\n error 2: ", errRand[i3, 0, i4], 
                                                    "\n best   : ", errBest[0, i4],
                                                    "\n rel   2: ", errRand[i3, 0, i4]/norm2,
                                                    "\n relbest: ", errBest[0, i4]/norm2, "\n")
                                                print("RotLevel: ", str(rotLevel),  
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
                                            dataHere['rL' + str(rotLevel)] = errRand.tolist()
                                            dataHereTime['rL' + str(rotLevel)]['m'] = m
                                            dataHereTime['rL' + str(rotLevel)]['n'] = n
                                            dataHereTime['rL' + str(rotLevel)]['times'] = timeRand.tolist()
                                        else:
                                            # Append to previous results
                                            dataHere['rL' + str(rotLevel)] = errRand.tolist()
                                            dataHereTime['rL' + str(rotLevel)]['times'] = timeRand.tolist()
                            if rank == 0:
                                # Save to data and dataTime
                                data['tests']['bhlsh']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)][nBlocks] = dataHere
                                dataTime['tests']['bhlsh']['A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)][nBlocks] = dataHereTime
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
                        for i3 in range(nExp):
                            for i4 in range(len(ls)):
                                seedLocal = random.randint(0, 100000)
                                seedGlobal = random.randint(0, 100000)
                                comm.Barrier()
                                Asketch, t_BD = bd_hrht(AT, n, m, ls[i4], comm, seedLocal = seedLocal,
                                                        seedGlobal = seedGlobal, side = 'left', timings = True)
                                comm.Barrier()
                                if rank == 0:
                                    Asketch = Asketch.T
                                    if( np.isnan(Asketch).any() ):
                                        print("\n\n\n\nThere are nans in Asketch! \n\n\n\n")
                                    # Compute the RSVD low rank approximation and its error
                                    Q, _ = qr(Asketch, mode = 'reduced')
                                    if( np.isnan(Q).any() ):
                                        print("\n\n\n\nThere are nans in Q! \n\n\n\n")
                                    B = Q.T @ A
                                    U, S, V = svd(B, full_matrices=False)
                                    U = Q @ U
                                    # Compute the errors
                                    errRand[i3, 0, i4] = norm( A - U@np.diag(S)@V, 2 )
                                    errRand[i3, 1, i4] = norm( A - U@np.diag(S)@V, 'fro' )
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
                            dataHere = errRand.tolist()
                            dataHereTime['times'] = timeRand.tolist()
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
                        for i3 in range(nExp):
                            for i4 in range(len(ls)):
                                seedLocal = random.randint(0, 100000)
                                seedGlobal = random.randint(0, 100000)
                                comm.Barrier()
                                Asketch, _, t_S = sparse_stack(AT, n, m, ls[i4], comm, side = 'left',
                                                    seed = seedLocal, testing = False, timings = True)
                                comm.Barrier()
                                if rank == 0:
                                    Asketch = Asketch.T
                                    if( np.isnan(Asketch).any() ):
                                        print("\n\n\n\nThere are nans in Asketch! \n\n\n\n")
                                    # Compute the RSVD low rank approximation and its error
                                    Q, _ = qr(Asketch, mode = 'reduced')
                                    if( np.isnan(Q).any() ):
                                        print("\n\n\n\nThere are nans in Q! \n\n\n\n")
                                    B = Q.T @ A
                                    U, S, V = svd(B, full_matrices=False)
                                    U = Q @ U
                                    # Compute the errors
                                    errRand[i3, 0, i4] = norm( A - U@np.diag(S)@V, 2 )
                                    errRand[i3, 1, i4] = norm( A - U@np.diag(S)@V, 'fro' )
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
                            dataHere = errRand.tolist()
                            dataHereTime['times'] = timeRand.tolist()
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
                                    if( np.isnan(Asketch).any() ):
                                        print("\n\n\n\nThere are nans in Asketch! \n\n\n\n")
                                    # Compute the RSVD low rank approximation and its error
                                    Q, _ = qr(Asketch, mode = 'reduced')
                                    if( np.isnan(Q).any() ):
                                        print("\n\n\n\nThere are nans in Q! \n\n\n\n")
                                    B = Q.T @ A
                                    U, S, V = svd(B, full_matrices=False)
                                    U = Q @ U
                                    # Compute the errors
                                    errRand[i3, 0, i4] = norm( A - U@np.diag(S)@V, 2 )
                                    errRand[i3, 1, i4] = norm( A - U@np.diag(S)@V, 'fro' )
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
        print("Matrix loaded of size ", A.shape, "\n\n")
        if( np.isnan(A).any() ):
            print("\n\n\n\nThere are nans in A! \n\n\n\n")
        if( np.isinf(A).any() ):
            print("\n\n\n\nThere are infs in A! \n\n\n\n")
        A = np.nan_to_num(A) # Just in case there are nans in the matrix, we replace them by zeros
        AT = np.ascontiguousarray(A.T)
        # See if we've done experiments with this matrix before, if so we skip the SVD computation and just load the best errors from the data frame
        if ('S' + str( matsS[i1] ) in data['tests']['bhlsh']):
            errBest = np.array( data['tests']['bhlsh']['S' + str( matsS[i1] )]['SVD'] )
            norm2 = data['tests']['bhlsh']['S' + str( matsS[i1] )]['norm2']
            normFro = data['tests']['bhlsh']['S' + str( matsS[i1] )]['normFro']
        elif( 'S' + str( matsS[i1] ) in data['tests']['sparseStack']):
                errBest = np.array( data['tests']['sparseStack']['S' + str( matsS[i1] )]['SVD'] )
                norm2 = data['tests']['sparseStack']['S' + str( matsS[i1] )]['norm2']
                normFro = data['tests']['sparseStack']['S' + str( matsS[i1] )]['normFro']
        elif( 'S' + str( matsS[i1] ) in data['tests']['gaussian']):
                errBest = np.array( data['tests']['gaussian']['S' + str( matsS[i1] )]['SVD'] )
                norm2 = data['tests']['gaussian']['S' + str( matsS[i1] )]['norm2']
                normFro = data['tests']['gaussian']['S' + str( matsS[i1] )]['normFro']
        elif( 'S' + str( matsS[i1] ) in data['tests']['bd-hrht']):
                errBest = np.array( data['tests']['bd-hrht']['S' + str( matsS[i1] )]['SVD'] )
                norm2 = data['tests']['bd-hrht']['S' + str( matsS[i1] )]['norm2']
                normFro = data['tests']['bd-hrht']['S' + str( matsS[i1] )]['normFro']
        else:
            errBest = np.zeros( (2, len(ls) ) ) # Here we save the error from the best rank j approx via SVD
            norm2 = norm(A, 2)
            normFro = norm(A, 'fro')
            try:
                start = time.time()
                U, S, Vt = svd(A, full_matrices=False)
                end = time.time() - start
                print("SVD done in ", end, " seconds")
                print("2 Norm: ", norm2, " Frobenius norm: ", normFro, "\n")
            except Exception as e:
                print("\n\n\n\nSVD failed with error: ", str(e), "\n\n\n\n")
                flagExcept = True
                continue
            errBest[0, :] = np.array( [ S[k+1] for k in ls  ] )
            errBest[1, :] = np.array( [ sqrt( np.sum(S[k:]**2) ) for k in ls ] )
    flagExcept = comm.bcast(flagExcept, root=0)
    m = comm.bcast(m, root=0)
    n = comm.bcast(n, root=0)
    if flagExcept:
        continue # There was an error with the SVD computation, we skip this experiment
    comm.Barrier() # Other processors wait
    # Now we start iterating over the different experiments
    if 'bhlsh' in sketchings:
        if rank == 0:
            print(" \n\n       BHLSH \n\n ")
            if 'S' + str( matsS[i1] ) in data['tests']['bhlsh']:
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
            for rotLevel in rotLevels:
                if rank == 0:
                    errRand = np.zeros((nExp, 2, len(ls))) # Here we save the error from the random rank j approx
                    timeRand = np.zeros((nExp, len(ls)))
                    if 'rL' + str(rotLevel) in dataHere:
                        print("\n\nWe already did this rotation level, appending to more experiments\n\n")
                        flagS = False # We've already done this experiment, append
                        errRandPrev = np.array( dataHere['rL' + str(rotLevel)] )
                        timeRandPrev = np.array( dataHereTime['rL' + str(rotLevel)]['times'] )
                        errRand = np.zeros(( nExp + errRandPrev.shape[0], 2, len(ls) ))
                        timeRand = np.zeros(( nExp + timeRandPrev.shape[0], len(ls) ))
                        errRand[-errRandPrev.shape[0]:, :, :] = errRandPrev
                        timeRand[-timeRandPrev.shape[0]:, :] = timeRandPrev
                    else:
                        flagS = True
                        dataHere['rL' + str(rotLevel)] = {}
                        dataHereTime['rL' + str(rotLevel)] = {}
                flag = comm.bcast(flag, root=0)
                if flag:
                    for i3 in range(nExp):
                        for i4 in range(len(ls)):
                            seedLocal = random.randint(0, 100000)
                            seedGlobal = random.randint(0, 100000)
                            Asketch, t_c_hrht = c_hrht(AT, n, m, ls[i4], comm, seedLocal = seedLocal,
                                                            seedGlobal = seedGlobal, side = 'left',
                                                            rotLevel = rotLevel, timings = True)
                            if rank == 0:
                                if( np.isnan(Asketch).any() ):
                                    print("\n\n\n\nThere are nans in Asketch! \n\n\n\n")
                                Asketch = Asketch.T
                                # Compute the RSVD low rank approximation and its error
                                Q, _ = qr(Asketch, mode = 'reduced')
                                if( np.isnan(Q).any() ):
                                    print("\n\n\n\nThere are nans in Q! \n\n\n\n")
                                B = Q.T @ A
                                U, S, V = svd(B, full_matrices=False)
                                U = Q @ U
                                # Compute the errors
                                errRand[i3, 0, i4] = norm( A - U@np.diag(S)@V, 2 )
                                errRand[i3, 1, i4] = norm( A - U@np.diag(S)@V, 'fro' )
                                timeRand[i3, i4] = t_c_hrht
                                print("RotLevel: ", str(rotLevel),  
                                    ", rank ", str(ls[i4]), "  2 NORM ",
                                    "\n error 2: ", errRand[i3, 0, i4], 
                                    "\n best   : ", errBest[0, i4],
                                    "\n rel   2: ", errRand[i3, 0, i4]/norm2,
                                    "\n relbest: ", errBest[0, i4]/norm2, "\n")
                                print("RotLevel: ", str(rotLevel),  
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
                            dataHere['rL' + str(rotLevel)] = errRand.tolist()
                            dataHereTime['rL' + str(rotLevel)]['m'] = m
                            dataHereTime['rL' + str(rotLevel)]['n'] = n
                            dataHereTime['rL' + str(rotLevel)]['times'] = timeRand.tolist()
                        else:
                            # Append to previous results
                            dataHere['rL' + str(rotLevel)] = errRand.tolist()
                            dataHereTime['rL' + str(rotLevel)]['times'] = timeRand.tolist()
            if rank == 0:
                # Save to data and dataTime
                data['tests']['bhlsh']['S' + str( matsS[i1] )][nBlocks] = dataHere
                dataTime['tests']['bhlsh']['S' + str( matsS[i1] )][nBlocks] = dataHereTime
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
        for i3 in range(nExp):
            for i4 in range(len(ls)):
                seedLocal = random.randint(0, 100000)
                seedGlobal = random.randint(0, 100000)
                comm.Barrier()
                Asketch, t_BD = bd_hrht(AT, n, m, ls[i4], comm, seedLocal = seedLocal,
                                        seedGlobal = seedGlobal, side = 'left', timings = True)
                comm.Barrier()
                if rank == 0:
                    Asketch = Asketch.T
                    if( np.isnan(Asketch).any() ):
                        print("\n\n\n\nThere are nans in Asketch! \n\n\n\n")
                    # Compute the RSVD low rank approximation and its error
                    Q, _ = qr(Asketch, mode = 'reduced')
                    if( np.isnan(Q).any() ):
                        print("\n\n\n\nThere are nans in Q! \n\n\n\n")
                    B = Q.T @ A
                    U, S, V = svd(B, full_matrices=False)
                    U = Q @ U
                    # Compute the errors
                    errRand[i3, 0, i4] = norm( A - U@np.diag(S)@V, 2 )
                    errRand[i3, 1, i4] = norm( A - U@np.diag(S)@V, 'fro' )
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
            dataHere = errRand.tolist()
            dataHereTime['times'] = timeRand.tolist()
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
        for i3 in range(nExp):
            for i4 in range(len(ls)):
                seedLocal = random.randint(0, 100000)
                seedGlobal = random.randint(0, 100000)
                comm.Barrier()
                Asketch, _, t_S = sparse_stack(AT, n, m, ls[i4], comm, side = 'left',
                                                seed = seedLocal, testing = False, timings = True)
                comm.Barrier()
                if rank == 0:
                    Asketch = Asketch.T
                    if( np.isnan(Asketch).any() ):
                        print("\n\n\n\nThere are nans in Asketch! \n\n\n\n")
                    # Compute the RSVD low rank approximation and its error
                    Q, _ = qr(Asketch, mode = 'reduced')
                    if( np.isnan(Q).any() ):
                        print("\n\n\n\nThere are nans in Q! \n\n\n\n")
                    B = Q.T @ A
                    U, S, V = svd(B, full_matrices=False)
                    U = Q @ U
                    # Compute the errors
                    errRand[i3, 0, i4] = norm( A - U@np.diag(S)@V, 2 )
                    errRand[i3, 1, i4] = norm( A - U@np.diag(S)@V, 'fro' )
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
            dataHere = errRand.tolist()
            dataHereTime['times'] = timeRand.tolist()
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
                Asketch, _, t_G = gaussian_sketch_1d(np.ascontiguousarray( A ), ls[i4], comm, 
                                                    side = 'right', seed = seedLocal, timings = True)
                comm.Barrier()
                if rank == 0:
                    if( np.isnan(Asketch).any() ):
                        print("\n\n\n\nThere are nans in Asketch! \n\n\n\n")
                    # Compute the RSVD low rank approximation and its error
                    Q, _ = qr(Asketch, mode = 'reduced')
                    if( np.isnan(Q).any() ):
                        print("\n\n\n\nThere are nans in Q! \n\n\n\n")
                    B = Q.T @ A
                    U, S, V = svd(B, full_matrices=False)
                    U = Q @ U
                    # Compute the errors
                    errRand[i3, 0, i4] = norm( A - U@np.diag(S)@V, 2 )
                    errRand[i3, 1, i4] = norm( A - U@np.diag(S)@V, 'fro' )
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
            data['tests']['gaussian']['S' + str( matsS[i1] )][nBlocks] = dataHere
            dataTime['tests']['gaussian']['S' + str( matsS[i1] )][nBlocks] = dataHereTime
            # Save intermediate dataframes to avoid losing everything in case of crash
            saveFiles(data, dataTime)
            print("Saved intermediate results to json files\n")



MPI.Finalize()