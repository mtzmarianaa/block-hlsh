# We plot the empirical injectivity and dilation of various random sketching matrices
# We plot the empirical injectivity and dilation of various random sketching matrices
# Given an orthogonal matrix V \in \R^{m \times n} we compute its sketch \Omega V
# then we get the sketched matrix's lowest and highest singular values. For different
# values of n we plot these values. We plot the run time of sketching these tall and
# skinny matrices: for different values of n we plot the sketching run time. We plot the
# leverage scores of the different matrices before sketching and after sketching
# for each different value of n. The sketching size is set to 1.5*n

#### TEST GENERATION SCRIPT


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
from src.block_hlsh.cpp_interface import c_hrht_cpp as c_hrht
from src.block_hlsh.cpp_interface import bd_hrht_cpp as bd_hrht
# from src.block_hlsh.hlsh import c_hrht
# from src.block_hlsh.hlsh import bd_hrht
from src.block_hlsh.cpp_interface import c_rand_hadamard_cpp as c_rand_hadamard
from tests.createTestMatrices import createTestMatrix
import time


fNameDil = "./data/ErrorRatio/injectivity_dilation_orth.json"
fNameTime = "./data/ErrorRatio/time_new_orth.json"
fNameLev = "./data/ErrorRatio/leverage_scores_orth.json"

verbose = True
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
nBlocks = 'p' + str(size)

sketchings = ['bhlsh', 'bd-hrht', 'sparseStack', 'gaussian']
rotLevels = [0, 8, 16]
nExp = 3

# Target ranks as fractions of m: k = int(k_frac * n)
k_fracs = [1.5, 2, 3, 4, 5]

# Sparsity values for sparse sign sketching matrix (non-zeros per column)
# s_values = [1, 2, 4]
s_values = [1, 4]

# V matrices (semi-orthogonal test matrices)
matsV = [2, 3, 4, 6, 8, 10, 13, 14, 15, 19, 20, 36, 37, 38]

# Sizes for V 
sizesV = [ [2**15, 2**7], [2**15, 2**8], [2**15, 2**9], [2**15, 2**10] ]

def saveFiles(data, fName):
    # Save the json file
    with open(fName, 'w') as f:
        json.dump(data, f)
    f.close()


####### SET UP DICTIONARY
data = {}
dataTime = {}
if rank == 0:
    print("Testing various matrices for injectivity, dilation, leverage scores, and run times")
    if os.path.exists(fNameDil) and os.path.exists(fNameTime) and os.path.exists(fNameLev):
        with open(fNameDil, 'r') as f:
            dataDil = json.load(f)
        with open(fNameTime, 'r') as f:
            dataTime = json.load(f)
        with open(fNameLev, 'r') as f:
            dataLev = json.load(f)
    else:
        # The meta data in all of the data frames is going to be the same
        data = {}
        data['matsV'] = matsV
        data['sizesV'] = sizesV
        data['k_fracs'] = k_fracs
        data['s_values'] = s_values
        data['tests'] = {}
        data['tests']['bhlsh'] = {}
        data['tests']['gaussian'] = {}
        data['tests']['sparseStack'] = {}
        data['tests']['bd-hrht'] = {}
        dataDil = data
        dataTime = data
        dataLev = data
        dataLev['c-hadamard'] = {} # Leverage scores after just applying the 1d hadamard


####################################################
####################################################
### V MATRICES (semi-orthogonal test matrices)

flag = True
flagExcept = False

for i1 in range(len(matsV)):
    for i2 in range(len(sizesV)):
        m, n = sizesV[i2]
        ls = [int(k_frac * n) for k_frac in k_fracs]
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
                A = np.nan_to_num(A)
                # Semi-orthogonal: all singular values = 1, the U in the SVD is itself
                norm2 = 1.0
                normFro = float(sqrt(float(n)))
                # Get the leverage scores gap pre sketch
                levScores = (A**2).sum(axis=1)
                levScores_gap = np.max( levScores ) - np.min( levScores )
                print("V" + str(matsV[i1]) + " norm2=" + str(norm2) + " normFro=" + str(normFro) + " leverage scores gap=" + str(levScores_gap) + "\n" )
        flagExcept = comm.bcast(flagExcept, root=0)
        if flagExcept:
            flagExcept = False
            continue
        m = comm.bcast(m, root=0)
        n = comm.bcast(n, root=0)
        ls = [int(k_frac * n) for k_frac in k_fracs]
        comm.Barrier()
        # Leverage scores of A after block Hadamard (c_hrht first step)
        if m % size == 0:
            if rank == 0:
                levScores_gap_randHad = np.zeros((nExp, len(rotLevels)))
                if mat_key not in dataLev['c-hadamard']:
                    dataLev['c-hadamard'][mat_key] = {}
            for i_rl in range(len(rotLevels)):
                rl = rotLevels[i_rl]
                for i_exp in range(nExp):
                    A_had_lev, _ = c_rand_hadamard(A, m, n, comm, seedLocal=166297, rotLevel=rl)
                    if rank == 0:
                        try:
                            if not np.all(np.isfinite(A_had_lev)):
                                raise np.linalg.LinAlgError('non-finite values')
                            U_lev, S_lev, _ = svd(A_had_lev, full_matrices=False)
                            if mat_key not in dataLev:
                                dataLev[mat_key] = {}
                            levScores = (U_lev**2).sum(axis=1)
                            levScores_gap_randHad[i_exp, i_rl] = np.max(levScores) - np.min(levScores)
                            print("Leverage scores gap with rotation level : ", rl, " = ", levScores_gap_randHad[i_exp, i_rl])
                            print("Injectivity of c_rand_hadamard: ", S_lev[-1], "  , dilation: ", S_lev[0])
                        except np.linalg.LinAlgError:
                            print('SVD for leverage scores did not converge, skipping')
                        
            if rank == 0:
                dataLev['c-hadamard'][mat_key][nBlocks] = levScores_gap_randHad.tolist()
                saveFiles(dataLev, fNameLev)
                print("Saving intermediate leverage scores data to disk")
        if 'bhlsh' in sketchings:
            if rank == 0:
                print(" \n\n       BHLSH \n\n ")
                if mat_key not in dataDil['tests']['bhlsh']:
                    dataDil['tests']['bhlsh'][mat_key] = {}
                    dataLev['tests']['bhlsh'][mat_key] = {}
                    dataTime['tests']['bhlsh'][mat_key] = {}
                if nBlocks not in dataDil['tests']['bhlsh'][mat_key]:
                    dataDil['tests']['bhlsh'][mat_key][nBlocks] = {}
                    dataLev['tests']['bhlsh'][mat_key][nBlocks] = {}
                    dataTime['tests']['bhlsh'][mat_key][nBlocks] = {}
                dataHereDil = dataDil['tests']['bhlsh'][mat_key][nBlocks]
                dataHereLev = dataLev['tests']['bhlsh'][mat_key][nBlocks]
                dataHereTime = dataTime['tests']['bhlsh'][mat_key][nBlocks]
            flag = comm.bcast(flag, root=0)
            if flag:
                for _rotS in [(rl, sv) for rl in rotLevels for sv in s_values]:
                    rotLevel, s = _rotS
                    if rank == 0:
                        dilRand = np.zeros((nExp, 2, len(ls)))
                        levRand = np.zeros((nExp, len(ls)))
                        timeRand = np.zeros((nExp, len(ls)))
                        if 'rL' + str(rotLevel) + '_s' + str(s) not in dataHereDil:
                            dataHereDil['rL' + str(rotLevel) + '_s' + str(s)] = {}
                            dataHereLev['rL' + str(rotLevel) + '_s' + str(s)] = {}
                            dataHereTime['rL' + str(rotLevel) + '_s' + str(s)] = {}
                    for i3 in range(nExp):
                        for i4 in range(len(ls)):
                            seedLocal = random.randint(0, 100000)
                            seedGlobal = random.randint(0, 100000)
                            Asketch, t_c_hrht = c_hrht(A, n, m, ls[i4], comm, seedLocal=seedLocal, seedGlobal=seedGlobal, rotLevel=rotLevel, zeta=s)
                            if rank == 0:
                                try:
                                    if not np.all(np.isfinite(Asketch)):
                                        raise np.linalg.LinAlgError('non-finite values in Asketch')
                                    u_sketch, sv_sk, _ = np.linalg.svd(Asketch, full_matrices=False)
                                    dilRand[i3, 0, i4] = float(sv_sk[n-1])
                                    dilRand[i3, 1, i4] = float(sv_sk[0])
                                    lev_sketch = (u_sketch**2).sum(axis = 1)
                                    levRand[i3, i4] = np.max(lev_sketch) - np.min(lev_sketch)
                                    if len(sv_sk) < min( Asketch.shape ):
                                        dilRand[i3, 0, i4] = 0.0 # Means we lost singular values
                                except np.linalg.LinAlgError:
                                    dilRand[i3, 0, i4] = np.nan
                                    dilRand[i3, 1, i4] = np.nan
                                    levRand[i3, i4] = np.nan
                                    sv_sk = np.zeros((ls[i4]))
                                    print('SVD of sketch did not converge, dilation set to NaN')
                                timeRand[i3, i4] = t_c_hrht
                                print("RotLevel: ", str(rotLevel), 
                                      " s: ", s,
                                      " l: ", ls[i4],
                                        "\n  Dilation: ", dilRand[i3, 0, i4], " | ", dilRand[i3, 1, i4],
                                        "Leverage scores gap: ", levRand[i3, i4])
                                print("\n Time to sketch ", t_c_hrht, " seconds\n")
                    if rank == 0:
                        dataHereLev['rL' + str(rotLevel) + '_s' + str(s)] = levRand.tolist()
                        dataHereDil['rL' + str(rotLevel) + '_s' + str(s)] = dilRand.tolist()
                        dataHereTime['rL' + str(rotLevel) + '_s' + str(s)] = timeRand.tolist()
            if rank == 0:
                dataDil['tests']['bhlsh'][mat_key][nBlocks] = dataHereDil
                print("Datadil here: ", dilRand)
                dataLev['tests']['bhlsh'][mat_key][nBlocks] = dataHereLev
                dataTime['tests']['bhlsh'][mat_key][nBlocks] = dataHereTime
                saveFiles(dataDil, fNameDil)
                saveFiles(dataLev, fNameLev)
                saveFiles(dataTime, fNameTime)
                print("Saved intermediate results\n")
        if 'bd-hrht' in sketchings:
            if rank == 0:
                print(" \n\n       BD-HRHT \n\n ")
                if mat_key not in dataDil['tests']['bd-hrht']:
                    dataDil['tests']['bd-hrht'][mat_key] = {}
                    dataLev['tests']['bd-hrht'][mat_key] = {}
                    dataTime['tests']['bd-hrht'][mat_key] = {}
                if nBlocks not in dataDil['tests']['bd-hrht'][mat_key]:
                    dataDil['tests']['bd-hrht'][mat_key][nBlocks] = {}
                    dataLev['tests']['bd-hrht'][mat_key][nBlocks] = {}
                    dataTime['tests']['bd-hrht'][mat_key][nBlocks] = {}
                dataHereDil = dataDil['tests']['bd-hrht'][mat_key][nBlocks]
                dataHereLev = dataLev['tests']['bd-hrht'][mat_key][nBlocks]
                dataHereTime = dataTime['tests']['bd-hrht'][mat_key][nBlocks]
            flag = comm.bcast(flag, root=0)
            if flag:
                for s in s_values:
                    if rank == 0:
                        dilRand = np.zeros((nExp, 2, len(ls)))
                        levRand = np.zeros((nExp, len(ls)))
                        timeRand = np.zeros((nExp, len(ls)))
                        if 's' + str(s) not in dataHereDil:
                            dataHereDil['s' + str(s)] = {}
                            dataHereLev['s' + str(s)] = {}
                            dataHereTime['s' + str(s)] = {}
                    for i3 in range(nExp):
                        for i4 in range(len(ls)):
                            seedLocal = random.randint(0, 100000)
                            seedGlobal = random.randint(0, 100000)
                            Asketch, t_BD = bd_hrht(A, n, m, ls[i4], comm, seedLocal=seedLocal, seedGlobal=seedGlobal, zeta=s)
                            if rank == 0:
                                try:
                                    if not np.all(np.isfinite(Asketch)):
                                        raise np.linalg.LinAlgError('non-finite values in Asketch')
                                    u_sketch, sv_sk, _ = np.linalg.svd(Asketch, full_matrices=False)
                                    dilRand[i3, 0, i4] = float(sv_sk[n-1])
                                    dilRand[i3, 1, i4] = float(sv_sk[0])
                                    lev_sketch = (u_sketch**2).sum(axis = 1)
                                    levRand[i3, i4] = np.max(lev_sketch) - np.min(lev_sketch)
                                    if len(sv_sk) < min( Asketch.shape ):
                                        dilRand[i3, 0, i4] = 0.0 # Means we lost singular values
                                except np.linalg.LinAlgError:
                                    dilRand[i3, 0, i4] = np.nan
                                    dilRand[i3, 1, i4] = np.nan
                                    levRand[i3, i4] = np.nan
                                    print('SVD of sketch did not converge, dilation set to NaN')
                                timeRand[i3, i4] = t_BD
                                print(" s: ", s,
                                      " l: ", ls[i4],
                                        "\n  Dilation: ", dilRand[i3, 0, i4], " | ", dilRand[i3, 1, i4],
                                        "Leverage scores gap: ", levRand[i3, i4])
                                print("\n Time to sketch ", t_BD, " seconds\n")
                    if rank == 0:
                        dataHereLev['s' + str(s)] = levRand.tolist()
                        dataHereDil['s' + str(s)] = dilRand.tolist()
                        dataHereTime['s' + str(s)] = timeRand.tolist()
            if rank == 0:
                dataDil['tests']['bd-hrht'][mat_key][nBlocks] = dataHereDil
                dataLev['tests']['bd-hrht'][mat_key][nBlocks] = dataHereLev
                dataTime['tests']['bd-hrht'][mat_key][nBlocks] = dataHereTime
                saveFiles(dataDil, fNameDil)
                saveFiles(dataLev, fNameLev)
                saveFiles(dataTime, fNameTime)
                print("Saved intermediate results\n")
        if 'sparseStack' in sketchings:
            if rank == 0:
                print(" \n\n       SPARSE STACK \n\n ")
                if mat_key not in dataDil['tests']['sparseStack']:
                    dataDil['tests']['sparseStack'][mat_key] = {}
                    dataLev['tests']['sparseStack'][mat_key] = {}
                    dataTime['tests']['sparseStack'][mat_key] = {}
                if nBlocks not in dataDil['tests']['sparseStack'][mat_key]:
                    dataDil['tests']['sparseStack'][mat_key][nBlocks] = {}
                    dataLev['tests']['sparseStack'][mat_key][nBlocks] = {}
                    dataTime['tests']['sparseStack'][mat_key][nBlocks] = {}
                dataHereDil = dataDil['tests']['sparseStack'][mat_key][nBlocks]
                dataHereLev = dataLev['tests']['sparseStack'][mat_key][nBlocks]
                dataHereTime = dataTime['tests']['sparseStack'][mat_key][nBlocks]
            flag = comm.bcast(flag, root=0)
            if flag:
                for s in s_values:
                    if rank == 0:
                        dilRand = np.zeros((nExp, 2, len(ls)))
                        levRand = np.zeros((nExp, len(ls)))
                        timeRand = np.zeros((nExp, len(ls)))
                        if 's' + str(s) not in dataHereDil:
                            dataHereDil['s' + str(s)] = {}
                            dataHereLev['s' + str(s)] = {}
                            dataHereTime['s' + str(s)] = {}
                    for i3 in range(nExp):
                        for i4 in range(len(ls)):
                            seedLocal = random.randint(0, 100000)
                            seedGlobal = random.randint(0, 100000)
                            Asketch, _, t_S = sparse_stack(A, n, m, min( n, ls[i4] ), comm, side = 'left',
                                                    zeta = s, seed = seedLocal, testing = False, timings = True)
                            if rank == 0:
                                try:
                                    if not np.all(np.isfinite(Asketch)):
                                        raise np.linalg.LinAlgError('non-finite values in Asketch')
                                    u_sketch, sv_sk, _ = np.linalg.svd(Asketch, full_matrices=False)
                                    dilRand[i3, 0, i4] = float(sv_sk[n-1])
                                    dilRand[i3, 1, i4] = float(sv_sk[0])
                                    lev_sketch = (u_sketch**2).sum(axis = 1)
                                    levRand[i3, i4] = np.max(lev_sketch) - np.min(lev_sketch)
                                    if len(sv_sk) < min( Asketch.shape ):
                                        dilRand[i3, 0, i4] = 0.0 # Means we lost singular values
                                except np.linalg.LinAlgError:
                                    dilRand[i3, 0, i4] = np.nan
                                    dilRand[i3, 1, i4] = np.nan
                                    levRand[i3, i4] = np.nan
                                    print('SVD of sketch did not converge, dilation set to NaN')
                                timeRand[i3, i4] = t_S
                                print(" s: ", s,
                                      " l: ", ls[i4],
                                        "\n  Dilation: ", dilRand[i3, 0, i4], " | ", dilRand[i3, 1, i4],
                                        "Leverage scores gap: ", levRand[i3, i4])
                                print("\n Time to sketch ", t_S, " seconds\n")
                    if rank == 0:
                        dataHereLev['s' + str(s)] = levRand.tolist()
                        dataHereDil['s' + str(s)] = dilRand.tolist()
                        dataHereTime['s' + str(s)] = timeRand.tolist()
            if rank == 0:
                dataDil['tests']['sparseStack'][mat_key][nBlocks] = dataHereDil
                dataLev['tests']['sparseStack'][mat_key][nBlocks] = dataHereLev
                dataTime['tests']['sparseStack'][mat_key][nBlocks] = dataHereTime
                saveFiles(dataDil, fNameDil)
                saveFiles(dataLev, fNameLev)
                saveFiles(dataTime, fNameTime)
                print("Saved intermediate results\n")
        if 'gaussian' in sketchings:
            if rank == 0:
                print(" \n\n       GAUSSIAN \n\n ")
                if mat_key not in dataDil['tests']['gaussian']:
                    dataDil['tests']['gaussian'][mat_key] = {}
                    dataLev['tests']['gaussian'][mat_key] = {}
                    dataTime['tests']['gaussian'][mat_key] = {}
                if nBlocks not in dataDil['tests']['gaussian'][mat_key]:
                    dataDil['tests']['gaussian'][mat_key][nBlocks] = {}
                    dataLev['tests']['gaussian'][mat_key][nBlocks] = {}
                    dataTime['tests']['gaussian'][mat_key][nBlocks] = {}
                dataHereDil = dataDil['tests']['gaussian'][mat_key][nBlocks]
                dataHereLev = dataLev['tests']['gaussian'][mat_key][nBlocks]
                dataHereTime = dataTime['tests']['gaussian'][mat_key][nBlocks]
            flag = comm.bcast(flag, root=0)
            if flag:
                if rank == 0:
                    dilRand = np.zeros((nExp, 2, len(ls)))
                    levRand = np.zeros((nExp, len(ls)))
                    timeRand = np.zeros((nExp, len(ls)))
                for i3 in range(nExp):
                    for i4 in range(len(ls)):
                        seedLocal = random.randint(0, 100000)
                        seedGlobal = random.randint(0, 100000)
                        Asketch, _, t_G = gaussian_sketch_1d(A, min( n, ls[i4] ), comm, 
                                                side = 'left', seed = seedLocal, timings = True)
                        if rank == 0:
                            try:
                                if not np.all(np.isfinite(Asketch)):
                                    raise np.linalg.LinAlgError('non-finite values in Asketch')
                                u_sketch, sv_sk, _ = np.linalg.svd(Asketch, full_matrices=False)
                                dilRand[i3, 0, i4] = float(sv_sk[n-1])
                                dilRand[i3, 1, i4] = float(sv_sk[0])
                                lev_sketch = (u_sketch**2).sum(axis = 1)
                                levRand[i3, i4] = np.max(lev_sketch) - np.min(lev_sketch)
                                if len(sv_sk) < min( Asketch.shape ):
                                    dilRand[i3, 0, i4] = 0.0 # Means we lost singular values
                            except np.linalg.LinAlgError:
                                dilRand[i3, 0, i4] = np.nan
                                dilRand[i3, 1, i4] = np.nan
                                levRand[i3, i4] = np.nan
                                print('SVD of sketch did not converge, dilation set to NaN')
                            timeRand[i3, i4] = t_G
                            print(" l: ", ls[i4],
                                        "\n  Dilation: ", dilRand[i3, 0, i4], " | ", dilRand[i3, 1, i4],
                                    "Leverage scores gap: ", levRand[i3, i4])
                            print("\n Time to sketch ", t_G, " seconds\n")
                    if rank == 0:
                        dataHereLev = levRand.tolist()
                        dataHereDil = dilRand.tolist()
                        dataHereTime = timeRand.tolist()
            if rank == 0:
                dataDil['tests']['gaussian'][mat_key][nBlocks] = dataHereDil
                dataLev['tests']['gaussian'][mat_key][nBlocks] = dataHereLev
                dataTime['tests']['gaussian'][mat_key][nBlocks] = dataHereTime
                saveFiles(dataDil, fNameDil)
                saveFiles(dataLev, fNameLev)
                saveFiles(dataTime, fNameTime)
                print("Saved intermediate results\n")



MPI.Finalize()