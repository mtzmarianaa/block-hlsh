# We plot the empirical injectivity and dilation of various random sketching matrices
# We plot the empirical injectivity and dilation of various random sketching matrices
# Given an orthogonal matrix V \in \R^{m \times n} we compute its sketch \Omega V
# then we get the sketched matrix's lowest and highest singular values. For different
# values of n we plot these values. We plot the run time of sketching these tall and
# skinny matrices: for different values of n we plot the sketching run time. We plot the
# leverage scores of the different matrices before sketching and after sketching
# for each different value of n. The sketching size is set to 1.5*n

#### TEST GENERATION SCRIPT - TO BE RUN IN A CLUSTER ENVIRONMENT (MPI)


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
from src.block_hlsh.utils import blockPrint, runFile
from src.block_hlsh.other_sketches import gaussian_sketch_1d, sparse_stack
from src.block_hlsh.cpp_interface import c_hrht_cpp as c_hrht
from src.block_hlsh.cpp_interface import bd_hrht_cpp as bd_hrht
# from src.block_hlsh.hlsh import c_hrht
# from src.block_hlsh.hlsh import bd_hrht
from src.block_hlsh.cpp_interface import c_rand_hadamard_cpp as c_rand_hadamard
from src.block_hlsh.cpp_interface import rkw_1d_cpp as rkw_1d
from src.block_hlsh.hlsh import RKW_FACTORS, rkw_nRounds, rkw_tag
from tests.createTestMatrices import createTestMatrix
import copy


# c_hrht blocks are now D~ H D (no rotations / mixing). 
fNameDil = runFile("./data/ErrorRatio/injectivity_dilation_orth_dhd.json")
fNameTime = runFile("./data/ErrorRatio/time_new_orth_dhd.json")
fNameLev = runFile("./data/ErrorRatio/leverage_scores_orth_dhd.json")

verbose = True
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
nBlocks = 'p' + str(size)

sketchings = ['bhlsh', 'rkw', 'bd-hrht', 'sparseStack', 'gaussian']
# 1D-rkw: nRounds = factor * r * log(r) for factor in RKW_FACTORS, r = m / size (left sketch)
nExp = 3 # Experiments added to the ones already saved in the json files by every run (see nTarget)

# Target ranks as fractions of m: k = int(k_frac * n)
k_fracs = [1.1, 1.5, 2, 4]

# Sparsity values for sparse sign sketching matrix (non-zeros per column)
# s_values = [1, 2, 4]
s_values = [1, 4]

# V matrices (semi-orthogonal test matrices)
# matsV = [0, 1, 2, 3, 4, 6, 8, 10, 13, 14, 15, 19, 20, 36, 37, 38]
matsV = [0, 1, 2, 4, 6, 13, 15, 19, 20]

# Sizes for V 
# sizesV = [ [2**15, 2**7], [2**15, 2**8], 
#           [2**15, 2**9], [2**15, 2**10] ] # Local runs only
sizesV = [ [2**16, 2**9], [2**17, 2**9], 
          [2**18, 2**9] ] # Cluster runs only

def saveFiles(data, fName):
    # Save the json file: to a temporary file first, so a job killed while saving keeps the previous file
    with open(fName + '.tmp', 'w') as f:
        json.dump(data, f)
    os.replace(fName + '.tmp', fName)


def appendOrCreate(container, key, newArr):
    # If key already holds experiments from a previous run, append the new
    # experiments along axis 0 (the experiment axis); otherwise store them.
    if key in container and isinstance(container[key], list) and len(container[key]) > 0:
        container[key] = np.concatenate([np.array(container[key]), newArr], axis=0).tolist()
    else:
        container[key] = newArr.tolist()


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
        dataDil = copy.deepcopy(data)
        dataTime = copy.deepcopy(data)
        dataLev = copy.deepcopy(data)
        dataLev['c-hadamard'] = {} # Leverage scores after just applying the 1d hadamard
    # 1D-rkw entries (also added to files written before 1D-rkw existed)
    for dX in (dataDil, dataTime, dataLev):
        dX['tests'].setdefault('rkw', {})
        if dX.setdefault('rkw_factors', RKW_FACTORS) != RKW_FACTORS:
            raise ValueError("Saved 1D-rkw results use factors " + str(dX['rkw_factors']) + ", not " + str(RKW_FACTORS))
        # New experiments are appended to the saved ones (appendOrCreate), so the sketch dimensions must be the same
        if dX.get('k_fracs', k_fracs) != k_fracs:
            raise ValueError("Saved results use k_fracs " + str(dX['k_fracs']) + ", not " + str(k_fracs) + ". Change the file names or k_fracs")


def sketchSettings():
    # (sketch, key) of every sketch setting: experiments in dataX['tests'][sketch][mat_key][nBlocks][key]
    # (key None: Gaussian, saved in dataX['tests']['gaussian'][mat_key][nBlocks])
    settings = []
    for sketch in sketchings:
        if sketch == 'gaussian':
            settings.append((sketch, None))
        elif sketch == 'rkw':
            settings += [(sketch, rkw_tag(f) + '_s' + str(s)) for f in RKW_FACTORS for s in s_values]
        else:
            settings += [(sketch, 's' + str(s)) for s in s_values]
    return settings

def matSettings(m):
    # Settings of a matrix with m rows: the leverage scores after the block Hadamard ('c-hadamard', only if size
    # divides m) and every sketch setting
    return ([('c-hadamard', None)] if m % size == 0 else []) + sketchSettings()

def savedCount(sketch, mat_key, key):
    # Experiments saved for one setting with this number of ranks (rank 0): the fewest over the three files
    if sketch == 'c-hadamard':
        here = dataLev['c-hadamard'].get(mat_key, {}).get(nBlocks)
        return len(here) if isinstance(here, list) else 0
    counts = []
    for dX in (dataDil, dataLev, dataTime):
        here = dX['tests'].get(sketch, {}).get(mat_key, {}).get(nBlocks)
        if key is not None:
            here = here.get(key) if isinstance(here, dict) else None
        counts.append(len(here) if isinstance(here, list) else 0)
    return min(counts)

# Every run adds nExp experiments to the saved ones: every setting is run until it has nTarget = (fewest
# experiments saved for any setting of this run with this number of ranks) + nExp. A run that was stopped is
# completed first: the settings it already finished have nTarget experiments and are skipped
nTarget = None
if rank == 0:
    nTarget = nExp + min(savedCount(sketch, 'V' + str(mV) + 'm' + str(m) + 'n' + str(n), key)
                         for mV in matsV for m, n in sizesV for sketch, key in matSettings(m))
    print("Saved experiments are kept; every setting is run until it has", nTarget, "experiments with", nBlocks)
nTarget = comm.bcast(nTarget, root = 0)

def nToRun(sketch, mat_key, key):
    # Experiments to run for one setting in this run, broadcast from rank 0
    nRun = 0
    if rank == 0:
        nRun = max(0, nTarget - savedCount(sketch, mat_key, key))
        if nRun == 0:
            print("Already", nTarget, "experiments of", sketch, key, "with", nBlocks)
    return comm.bcast(nRun, root = 0)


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
        left = sum(max(0, nTarget - savedCount(sk, mat_key, key)) for sk, key in matSettings(m)) if rank == 0 else 0
        if comm.bcast(left, root = 0) == 0:
            if rank == 0:
                print("\nAll experiments of " + mat_key + " with " + nBlocks + " already saved, skipping\n")
            continue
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
        ls = [64*round((k_frac * n)/64) for k_frac in k_fracs]
        comm.Barrier()
        # Leverage scores of A after block Hadamard (c_hrht first step)
        if m % size == 0:
            nRun = nToRun('c-hadamard', mat_key, None)
            if rank == 0:
                levScores_gap_randHad = np.zeros(nRun)
                if mat_key not in dataLev['c-hadamard']:
                    dataLev['c-hadamard'][mat_key] = {}
            for i_exp in range(nRun):
                seedLocal = random.randint(0, 100000) if rank == 0 else None
                seedLocal = comm.bcast(seedLocal, root=0) # Same seed on every rank, new one per experiment
                A_had_lev, _ = c_rand_hadamard(A, m, n, comm, seedLocal=seedLocal)
                if rank == 0:
                    try:
                        if not np.all(np.isfinite(A_had_lev)):
                            raise np.linalg.LinAlgError('non-finite values')
                        U_lev, S_lev, _ = svd(A_had_lev, full_matrices=False)
                        if mat_key not in dataLev:
                            dataLev[mat_key] = {}
                        levScores = (U_lev**2).sum(axis=1)
                        levScores_gap_randHad[i_exp] = np.max(levScores) - np.min(levScores)
                        print("Leverage scores gap : ", levScores_gap_randHad[i_exp])
                        print("Injectivity of c_rand_hadamard: ", S_lev[-1], "  , dilation: ", S_lev[0])
                    except np.linalg.LinAlgError:
                        print('SVD for leverage scores did not converge, skipping')
                    
            if rank == 0:
                appendOrCreate(dataLev['c-hadamard'][mat_key], nBlocks, levScores_gap_randHad)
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
                for s in s_values:
                    nRun = nToRun('bhlsh', mat_key, 's' + str(s))
                    if rank == 0:
                        dilRand = np.zeros((nRun, 2, len(ls)))
                        levRand = np.zeros((nRun, len(ls)))
                        timeRand = np.zeros((nRun, len(ls)))
                    for i3 in range(nRun):
                        for i4 in range(len(ls)):
                            seedLocal = random.randint(0, 100000)
                            seedGlobal = random.randint(0, 100000)
                            Asketch, t_c_hrht = c_hrht(A, m, n, ls[i4], comm, seedLocal=seedLocal, 
                                                       seedGlobal=seedGlobal, zeta=s)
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
                                print("s: ", s,
                                    " l: ", ls[i4],
                                        "\n  Dilation: ", dilRand[i3, 0, i4], " | ", dilRand[i3, 1, i4],
                                        "Leverage scores gap: ", levRand[i3, i4])
                                print("\n Time to sketch ", t_c_hrht, " seconds\n")
                    if rank == 0:
                        appendOrCreate(dataHereLev, 's' + str(s), levRand)
                        appendOrCreate(dataHereDil, 's' + str(s), dilRand)
                        appendOrCreate(dataHereTime, 's' + str(s), timeRand)
            if rank == 0:
                dataDil['tests']['bhlsh'][mat_key][nBlocks] = dataHereDil
                print("Datadil here: ", dilRand)
                dataLev['tests']['bhlsh'][mat_key][nBlocks] = dataHereLev
                dataTime['tests']['bhlsh'][mat_key][nBlocks] = dataHereTime
                saveFiles(dataDil, fNameDil)
                saveFiles(dataLev, fNameLev)
                saveFiles(dataTime, fNameTime)
                print("Saved intermediate results\n")
        if 'rkw' in sketchings:
            nRoundsList = rkw_nRounds(m // size) # Same order as RKW_FACTORS
            if rank == 0:
                print(" \n\n       1D-RKW, nRounds = " + str(nRoundsList) + " \n\n ")
                for dX in (dataDil, dataLev, dataTime):
                    dX['tests']['rkw'].setdefault(mat_key, {}).setdefault(nBlocks, {})['nRounds'] = nRoundsList
                dataHereDil = dataDil['tests']['rkw'][mat_key][nBlocks]
                dataHereLev = dataLev['tests']['rkw'][mat_key][nBlocks]
                dataHereTime = dataTime['tests']['rkw'][mat_key][nBlocks]
            flag = comm.bcast(flag, root=0)
            if flag:
                for i_f in range(len(RKW_FACTORS)):
                    nRounds = nRoundsList[i_f]
                    for s in s_values:
                        nRun = nToRun('rkw', mat_key, rkw_tag(RKW_FACTORS[i_f]) + '_s' + str(s))
                        if rank == 0:
                            dilRand = np.zeros((nRun, 2, len(ls)))
                            levRand = np.zeros((nRun, len(ls)))
                            timeRand = np.zeros((nRun, len(ls)))
                        for i3 in range(nRun):
                            for i4 in range(len(ls)):
                                seedLocal = random.randint(0, 100000)
                                seedGlobal = random.randint(0, 100000)
                                Asketch, t_rkw = rkw_1d(A, m, n, ls[i4], comm, nRounds, seedLocal=seedLocal, 
                                                        seedGlobal=seedGlobal, zeta=s)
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
                                    timeRand[i3, i4] = t_rkw
                                    print("nRounds: ", nRounds, " s: ", s,
                                        " l: ", ls[i4],
                                            "\n  Dilation: ", dilRand[i3, 0, i4], " | ", dilRand[i3, 1, i4],
                                            "Leverage scores gap: ", levRand[i3, i4])
                                    print("\n Time to sketch ", t_rkw, " seconds\n")
                        if rank == 0:
                            tag = rkw_tag(RKW_FACTORS[i_f]) + '_s' + str(s)
                            appendOrCreate(dataHereLev, tag, levRand)
                            appendOrCreate(dataHereDil, tag, dilRand)
                            appendOrCreate(dataHereTime, tag, timeRand)
            if rank == 0:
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
                    nRun = nToRun('bd-hrht', mat_key, 's' + str(s))
                    if rank == 0:
                        dilRand = np.zeros((nRun, 2, len(ls)))
                        levRand = np.zeros((nRun, len(ls)))
                        timeRand = np.zeros((nRun, len(ls)))
                    for i3 in range(nRun):
                        for i4 in range(len(ls)):
                            seedLocal = random.randint(0, 100000)
                            seedGlobal = random.randint(0, 100000)
                            Asketch, t_BD = bd_hrht(A, m, n, ls[i4], comm, seedLocal=seedLocal, seedGlobal=seedGlobal, zeta=s)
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
                        appendOrCreate(dataHereLev, 's' + str(s), levRand)
                        appendOrCreate(dataHereDil, 's' + str(s), dilRand)
                        appendOrCreate(dataHereTime, 's' + str(s), timeRand)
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
                    nRun = nToRun('sparseStack', mat_key, 's' + str(s))
                    if rank == 0:
                        dilRand = np.zeros((nRun, 2, len(ls)))
                        levRand = np.zeros((nRun, len(ls)))
                        timeRand = np.zeros((nRun, len(ls)))
                    for i3 in range(nRun):
                        for i4 in range(len(ls)):
                            seedLocal = random.randint(0, 100000)
                            seedGlobal = random.randint(0, 100000)
                            Asketch, _, t_S = sparse_stack(A, m, n, ls[i4], comm, side = 'left',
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
                        appendOrCreate(dataHereLev, 's' + str(s), levRand)
                        appendOrCreate(dataHereDil, 's' + str(s), dilRand)
                        appendOrCreate(dataHereTime, 's' + str(s), timeRand)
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
                nRun = nToRun('gaussian', mat_key, None)
                if rank == 0:
                    dilRand = np.zeros((nRun, 2, len(ls)))
                    levRand = np.zeros((nRun, len(ls)))
                    timeRand = np.zeros((nRun, len(ls)))
                for i3 in range(nRun):
                    for i4 in range(len(ls)):
                        seedLocal = random.randint(0, 100000)
                        seedGlobal = random.randint(0, 100000)
                        Asketch, _, t_G = gaussian_sketch_1d(A, ls[i4], comm, 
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
                appendOrCreate(dataDil['tests']['gaussian'][mat_key], nBlocks, dilRand)
                appendOrCreate(dataLev['tests']['gaussian'][mat_key], nBlocks, levRand)
                appendOrCreate(dataTime['tests']['gaussian'][mat_key], nBlocks, timeRand)
                saveFiles(dataDil, fNameDil)
                saveFiles(dataLev, fNameLev)
                saveFiles(dataTime, fNameTime)
                print("Saved intermediate results\n")



MPI.Finalize()