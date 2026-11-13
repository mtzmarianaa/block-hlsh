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
from scipy.linalg import eigh
from tests.createTestMatrices import *
import json
from mpi4py import MPI
import random
from src.block_hlsh.utils import blockPrint, runFile
from src.block_hlsh.other_sketches import gaussian_sketch_1d, sparse_stack
from src.block_hlsh.cpp_interface import c_hrht_cpp, bd_hrht_cpp, c_rand_hadamard_cpp, rkw_1d_cpp
from src.block_hlsh.hlsh import rkw_nRounds, rkw_tag
from tests.createTestMatrices import createTestMatrix
import time
from contextlib import nullcontext
from threadpoolctl import threadpool_limits


fName = runFile("./data/ErrorRatio/error_ratio_new.json")
fNameT = runFile("./data/ErrorRatio/time_new.json")
fNameLev = runFile("./data/ErrorRatio/leverage_scores_chrht.json")
fNameDil = runFile("./data/ErrorRatio/injectivity_dilation.json")

verbose = True
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
nBlocks = 'p' + str(size)

sketchings = ['bhlsh', 'rkw', 'bd-hrht', 'sparseStack', 'gaussian']
# 1D-rkw: nRounds = factor * r * log(r) for factor in rkw_factors, r = m / size
# Every sketch contracts the long dimension m (A is sketched from the left: S A, l x n), so the block
# sketches (rank <= m / size) can reach the target ranks; the RSVD then works on the row space of A
rkw_factors = [0.5, 1.5]
nExp = 1 # Experiments added to the ones already saved in fName by every run (see nTarget)

# BLAS threads of rank 0 while sketching (set by merlin7/run_error_ratio.sh; not set: no limit), so the
# sketch times stay comparable across the number of ranks. Rank 0 is started with every core of the
# node, which the RSVD errors and the SVDs use while the other ranks sleep (idleBarrier)
SKETCH_THREADS = os.environ.get('RANK0_THREADS')

# Sketch sizes as fractions of n: l = l_frac * n, the same for every number of ranks. They must be multiples
# of 64, so that every number of ranks up to 64 divides them (c_hrht, rkw_1d and sparse_stack need it):
# with n = 8192, l = 64, 128, 256, 512, 1024, 2048
l_fracs = [2**(-7), 2**(-6), 2**(-5), 2**(-4), 2**(-3), 2**(-2)]
# Oversampling: target rank k = l - OVERSAMPLE, the RSVD is truncated to rank k
OVERSAMPLE = 8

def targetRanks(n):
    # Target ranks ks and sketch sizes ls = l_fracs * n, ks = ls - OVERSAMPLE
    ls = [round(l_frac * n) for l_frac in l_fracs]
    if any(l % 64 != 0 or l % size != 0 for l in ls):
        raise ValueError("n = " + str(n) + ": sketch sizes " + str(ls) + " must be multiples of 64 and of the number of ranks")
    ks = [l - OVERSAMPLE for l in ls]
    return ks, ls

# Sparsity values for sparse sign sketching matrix (non-zeros per column)
s_values = [2]

# V matrices (semi-orthogonal test matrices)
# matsV = [1, 2, 3, 4, 6, 8, 10, 12, 14, 15, 19, 34, 36, 37, 38]
matsV = []

# A matrices with no extra parameters
matsA = [10]

# A matrices with polynomial/exponential decay (p and r parameters)
matsAparam = [13, 14]
rs = [50, 200]
ps = [0.1, 2.5]

# A16: coherence-controlled matrix; r depends on m
# rs_A16_fracs = [0.5]  # r = int(frac * m)
rs_A16_fracs = []
# coherence_ts = [0.1, 0.25, 0.5, 0.75]
coherence_ts = [0.001]

# S matrices (SuiteSparse collection): S1 through S25
matsS = [ 1,  2,  3,  5,  6,  7,  8, 12, 13, 14]

# Sizes for V and A matrices
# sizesA = [[2**14, 2**10], [2**15, 2**13], [2**16, 2**14]]
# sizesA = [[2**13, 2**12]]
sizesA = [ [2**17, 2**11] ] # Cluster runs only
sizesV = [ [2**17, 2**11] ] # Cluster runs only
# sizesV = [[2**15, 2**10], [2**16, 2**9]]

def saveJson(obj, fName):
    # Write to a temporary file first, so a job killed while saving keeps the previous file
    with open(fName + '.tmp', 'w') as f:
        json.dump(obj, f)
    os.replace(fName + '.tmp', fName)

def saveFiles(data, dataTime, fName = fName, fNameT = fNameT):
    saveJson(data, fName)
    saveJson(dataTime, fNameT)

def saveLev(dataLev):
    saveJson(dataLev, fNameLev)

def saveDil(dataDil):
    saveJson(dataDil, fNameDil)


####### RANDOMIZED SVD AND RESUMABLE EXPERIMENTS

def rsvdErrors(A, Asketch, k):
    '''
    Exact errors of the rank k randomized SVD of A from the sketch Asketch = S A (l x n, l >= k): the
    randomized SVD of A^T, Q = orth(Asketch^T) spans the row space, A Q = U S W^T and A_k = U_k S_k (Q W_k)^T.
    The residual R = A - A_k is formed once: ||R||_F from R, and ||R||_2^2 as the largest
    eigenvalue of the smaller Gram matrix of R (direct LAPACK eigensolver; the largest eigenvalue is
    computed to working precision relative to ||R||_2^2, so this is not an estimate). All eigenvalues
    are computed with dsyev: dsyevr (subset_by_index) fails on clustered eigenvalues, e.g. V matrices
        :param A: matrix (m x n)
        :param Asketch: sketch of the row space of A (l x n)
        :param k: target rank
    Returns (spectral error, Frobenius error)
    '''
    Q, _ = qr(Asketch.T, mode = 'reduced')
    B = A @ Q
    if not np.all(np.isfinite(B)):
        raise np.linalg.LinAlgError('non-finite values in sketch')
    U, S, Wt = svd(B, full_matrices=False)
    # Truncate to the target rank k (the sketch has l >= k + OVERSAMPLE rows)
    R = A - (U[:, :k] * S[:k]) @ (Wt[:k, :] @ Q.T)
    G = R.T @ R if R.shape[0] >= R.shape[1] else R @ R.T
    lmax = eigh(G, eigvals_only = True, driver = 'ev', overwrite_a = True, check_finite = False)[-1]
    return np.sqrt(max(lmax, 0.0)), norm(R, 'fro')

def sketchThreads():
    # Limits rank 0's BLAS threads to SKETCH_THREADS while sketching (the other ranks keep their 1 thread)
    if rank == 0 and SKETCH_THREADS is not None:
        return threadpool_limits(limits = int(SKETCH_THREADS), user_api = 'blas')
    return nullcontext()

def idleBarrier():
    # Barrier where the waiting ranks sleep instead of spinning in MPI, so rank 0's BLAS threads
    # get every core of the node while it computes alone (errors, SVDs, saving)
    req = comm.Ibarrier()
    while not req.Test():
        time.sleep(0.005)

def sketchConfigs(method):
    # (result key, s, index in rkw_factors) of every setting of a sketch; Gaussian has one setting without key
    if method == 'gaussian':
        return [(None, None, None)]
    if method == 'rkw':
        return [(rkw_tag(rkw_factors[i_f]) + '_s' + str(s), s, i_f) for i_f in range(len(rkw_factors)) for s in s_values]
    return [('s' + str(s), s, None) for s in s_values]

def sketch(method, A, m, n, l, s, nRounds):
    '''
    Sketch S A (l x n) of A (m x n, row blocks across the ranks), contracting m. Collective: every rank calls it.
    Returns (l x n sketch on rank 0, None elsewhere; time to sketch)
    '''
    seedLocal = random.randint(0, 100000)
    seedGlobal = random.randint(0, 100000)
    if method == 'bhlsh':
        Asketch, t = c_hrht_cpp(A, m, n, l, comm, seedLocal=seedLocal, seedGlobal=seedGlobal, zeta=s)
    elif method == 'rkw':
        Asketch, t = rkw_1d_cpp(A, m, n, l, comm, nRounds, seedLocal=seedLocal, seedGlobal=seedGlobal, zeta=s)
    elif method == 'bd-hrht':
        comm.Barrier()
        Asketch, t = bd_hrht_cpp(A, m, n, l, comm, seedLocal=seedLocal, seedGlobal=seedGlobal, zeta=s)
        comm.Barrier()
    elif method == 'sparseStack':
        comm.Barrier()
        Asketch, _, t = sparse_stack(A, m, n, l, comm, side = 'left',
                                     zeta=s, seed = seedLocal, testing = False, timings = True)
        comm.Barrier()
    else: # gaussian
        comm.Barrier()
        Asketch, _, t = gaussian_sketch_1d(A, l, comm, side = 'left', seed = seedLocal, timings = True)
        comm.Barrier()
    return (Asketch if rank == 0 else None), t

def savedList(dX, method, mat_key, key):
    # Saved experiments of one sketch setting in data or dataDil: [nBlocks][key], or [nBlocks] for Gaussian
    here = dX['tests'][method].get(mat_key, {}).get(nBlocks)
    if key is not None:
        here = here.get(key) if isinstance(here, dict) else None
    return here if isinstance(here, list) else []

def savedTimes(method, mat_key, key):
    # Saved sketch times of one sketch setting: dataTime[nBlocks][key]['times'], or [nBlocks]['times'] for Gaussian
    here = dataTime['tests'][method].get(mat_key, {}).get(nBlocks, {})
    if key is not None and isinstance(here, dict):
        here = here.get(key, {})
    times = here.get('times') if isinstance(here, dict) else None
    return times if isinstance(times, list) else []

def nDone(method, mat_key, key, withDil):
    # Experiments already saved for one sketch setting with this number of ranks (rank 0)
    lists = [savedList(data, method, mat_key, key), savedTimes(method, mat_key, key)]
    if withDil:
        lists.append(savedList(dataDil, method, mat_key, key))
    return min(len(x) for x in lists)

def nLeft(mat_key, withDil):
    # Experiments still to run on one matrix with this number of ranks, broadcast from rank 0
    left = 0
    if rank == 0:
        left = sum(max(0, nTarget - nDone(method, mat_key, key, withDil))
                   for method in sketchings for key, _, _ in sketchConfigs(method))
    return comm.bcast(left, root=0)

def savedBest(mat_key, nRanks):
    # Best rank-k errors and norms of a matrix saved by an earlier run (rank 0), or None
    for method in data['tests']:
        here = data['tests'][method].get(mat_key, {})
        if 'SVD' in here and len(here['SVD'][0]) == nRanks:
            return np.array(here['SVD']), here['norm2'], here['normFro']
    return None

def appendExperiment(method, mat_key, key, done, m, n, errRand, timeRand, dilRand):
    '''
    Saves one experiment of one sketch setting after the first done ones, then writes the files (rank 0).
    Layout read by error_ratio_plot.py: data['tests'][method][mat_key][nBlocks][key] (list of experiments,
    each 2 x len(ks)), or data['tests']['gaussian'][mat_key][nBlocks]; same for dataDil; sketch times in
    dataTime['tests'][method][mat_key][nBlocks][key]['times'] (or [nBlocks]['times'] for Gaussian)
    '''
    def append(here, name, value):
        prev = here.get(name)
        here[name] = (prev if isinstance(prev, list) else [])[:done] + [value.tolist()]
    for dX, value in ((data, errRand), (dataDil, dilRand)):
        if value is None:
            continue
        here = dX['tests'][method].setdefault(mat_key, {})
        if key is None:
            append(here, nBlocks, value)
        else:
            if not isinstance(here.get(nBlocks), dict):
                here[nBlocks] = {}
            append(here[nBlocks], key, value)
            if method == 'rkw':
                here[nBlocks]['nRounds'] = rkw_nRounds(m // size, factors = rkw_factors)
    here = dataTime['tests'][method].setdefault(mat_key, {})
    if not isinstance(here.get(nBlocks), dict):
        here[nBlocks] = {}
    here = here[nBlocks]
    if key is not None:
        if method == 'rkw':
            here['nRounds'] = rkw_nRounds(m // size, factors = rkw_factors)
        if not isinstance(here.get(key), dict):
            here[key] = {}
        here = here[key]
    here['m'] = m
    here['n'] = n
    append(here, 'times', timeRand)
    saveFiles(data, dataTime)
    if dilRand is not None:
        saveDil(dataDil)

def leverageScores(mat_key, A, m, n):
    # Leverage scores gap of A after block Hadamard (c_hrht first step), once per number of ranks. Collective
    if m % size != 0 or ((m // size) & (m // size - 1)) != 0: # FWHT needs a power of two block size
        return
    done = comm.bcast(rank == 0 and nBlocks in dataLev.get(mat_key, {}), root=0)
    if done:
        return
    A_had_lev, _ = c_rand_hadamard_cpp(A, m, n, comm, seedLocal=166297)
    if rank == 0:
        try:
            if not np.all(np.isfinite(A_had_lev)):
                raise np.linalg.LinAlgError('non-finite values')
            U_lev, _, _ = svd(A_had_lev, full_matrices=False)
            levScores = (U_lev**2).sum(axis=1)
            dataLev.setdefault(mat_key, {})[nBlocks] = float(np.max(levScores) - np.min(levScores))
            saveLev(dataLev)
        except np.linalg.LinAlgError:
            print('SVD for leverage scores did not converge, skipping')
    idleBarrier()

def runSketches(mat_key, A, m, n, errBest, norm2, normFro, withDil = False, mReal = None):
    '''
    Runs every sketch setting on A until it has nTarget experiments with this number of ranks, saving
    after each experiment, so a killed job resumes where it stopped. Collective: every rank calls it.
        :param A: matrix (m x n, C-contiguous), valid on rank 0
        :param errBest: best rank-k errors (2 x len(ks), spectral and Frobenius), valid on rank 0
        :param norm2, normFro: norms of A, valid on rank 0
        :param withDil: also save the extreme singular values of each sketch (dataDil)
        :param mReal: rows m - mReal and below are zero padding (None: no padding); the RSVD errors are
            computed on the first mReal rows only, which is exact (zero rows of A give zero rows of A Q, U and R)
    '''
    # The FWHT in bhlsh and bd-hrht needs blocks of m / size rows with a power of two size (otherwise it
    # writes out of bounds)
    if m % size != 0 or ((m // size) & (m // size - 1)) != 0:
        raise ValueError(mat_key + ": m / size = " + str(m / size) + " must be a power of two")
    ks, ls = targetRanks(n)
    nRoundsList = rkw_nRounds(m // size, factors = rkw_factors) # Same order as rkw_factors, A has m rows
    for method in sketchings:
        if rank == 0:
            print(" \n\n       " + method + " \n\n ")
            here = data['tests'][method].setdefault(mat_key, {})
            here['SVD'] = errBest.tolist()
            here['norm2'] = float(norm2)
            here['normFro'] = float(normFro)
        for key, s, i_f in sketchConfigs(method):
            nRounds = nRoundsList[i_f] if method == 'rkw' else None
            done = comm.bcast(nDone(method, mat_key, key, withDil) if rank == 0 else 0, root=0)
            if rank == 0 and done >= nTarget:
                print(method, key, ": all", nTarget, "experiments already saved, skipping")
            for i3 in range(done, nTarget):
                errRand = np.zeros((2, len(ks)))
                timeRand = np.zeros(len(ks))
                dilRand = np.zeros((2, len(ks))) if withDil else None
                for i4 in range(len(ks)):
                    if method in ('bhlsh', 'rkw') and ls[i4] > n // size:
                        # Block sketches with a sketch size (so also a target rank) above n / size: not run, saved as -1
                        if rank == 0:
                            errRand[:, i4] = -1
                            timeRand[i4] = -1
                            if withDil:
                                dilRand[:, i4] = -1
                        continue
                    with sketchThreads():
                        Asketch, t = sketch(method, A, m, n, ls[i4], s, nRounds)
                    if rank == 0:
                        timeRand[i4] = t
                        if withDil:
                            try:
                                if not np.all(np.isfinite(Asketch)):
                                    raise np.linalg.LinAlgError('non-finite values in Asketch')
                                sv_sk = svd(Asketch, compute_uv=False)
                                dilRand[:, i4] = sv_sk[-1], sv_sk[0]
                            except np.linalg.LinAlgError:
                                dilRand[:, i4] = np.nan
                                print('SVD of sketch did not converge, dilation set to NaN')
                        start = time.time()
                        try:
                            errRand[:, i4] = rsvdErrors(A[:mReal], Asketch, ks[i4])
                        except np.linalg.LinAlgError:
                            errRand[:, i4] = np.nan
                            print('SVD did not converge, errors set to NaN')
                        print(method, "" if key is None else key, ", experiment ", i3, ", rank ", ks[i4], ", l ", ls[i4],
                              "\n error 2  : ", errRand[0, i4], "   best: ", errBest[0, i4],
                              "\n rel 2    : ", errRand[0, i4]/norm2, "   relbest: ", errBest[0, i4]/norm2,
                              "\n error fro: ", errRand[1, i4], "   best: ", errBest[1, i4],
                              "\n rel fro  : ", errRand[1, i4]/normFro, "   relbest: ", errBest[1, i4]/normFro)
                        if withDil:
                            print(" Dilation: ", dilRand[0, i4], " | ", dilRand[1, i4])
                        print(" Time to sketch ", t, " seconds, RSVD errors ", time.time() - start, " seconds\n")
                    idleBarrier()
                if rank == 0:
                    appendExperiment(method, mat_key, key, i3, m, n, errRand, timeRand, dilRand)
                    print("Saved experiment", i3, "of", method, "" if key is None else key, "\n")
                idleBarrier()


if rank == 0:
    print("Rank 0 can run on", len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count(),
          "cores; BLAS threads while sketching:", SKETCH_THREADS)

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
        data['l_fracs'] = l_fracs
        data['oversample'] = OVERSAMPLE
        data['sketch_side'] = 'rows'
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
        if dX.setdefault('rkw_factors', rkw_factors) != rkw_factors:
            raise ValueError("Saved 1D-rkw results use factors " + str(dX['rkw_factors']) + ", not " + str(rkw_factors))
    # Files written before 2026-11-09 used k = l = int(k_frac * m) without oversampling
    # Files written before 2026-11-10 sketched the column space (contracting n)
    if data.get('sketch_side') != 'rows':
        raise ValueError("Saved results in " + fName + " sketch the column space of A (contracting n); move the file away")
    if data.get('l_fracs') != l_fracs or data.get('oversample') != OVERSAMPLE:
        raise ValueError("Saved results in " + fName + " use l_fracs " + str(data.get('l_fracs')) + " and oversample " +
                         str(data.get('oversample')) + ", not " + str(l_fracs) + " and " + str(OVERSAMPLE))

####### NUMBER OF EXPERIMENTS
# Every run adds nExp experiments to the ones saved in fName: each sketch setting of every matrix is run until it
# has nTarget = (fewest experiments saved for any of them with this number of ranks) + nExp. A run that was stopped
# is completed first: the settings it already finished have nTarget experiments and are skipped

def allMatrices():
    # (mat_key, withDil) of every test matrix of this run, as the sections below name them
    mats = [('A' + str(mA) + 'm' + str(m) + 'n' + str(n) + 'p' + str(p) + 'r' + str(r), False)
            for mA in matsAparam for m, n in sizesA for p in ps for r in rs]
    mats += [('V' + str(mV) + 'm' + str(m) + 'n' + str(n), True) for mV in matsV for m, n in sizesV]
    mats += [('S' + str(mS), False) for mS in matsS]
    return mats

nTarget = None
if rank == 0:
    nTarget = nExp + min([nDone(method, mat_key, key, withDil) for mat_key, withDil in allMatrices()
                          for method in sketchings for key, _, _ in sketchConfigs(method)] or [0])
    print("Saved experiments are kept; every sketch setting is run until it has", nTarget, "experiments with", nBlocks)
nTarget = comm.bcast(nTarget, root=0)

####### RUN EXPERIMENTS

####################################################
####################################################
### Start by testing the A matrices with parameters

for i1 in range(len(matsAparam)):
    for i2 in range(len(sizesA)):
        for p in ps:
            for r in rs:
                m, n = sizesA[i2]
                mat_key = 'A' + str( matsAparam[i1] ) + 'm' + str( m) + 'n' + str( n ) + 'p' + str(p) + 'r' + str(r)
                if nLeft(mat_key, False) == 0:
                    if rank == 0:
                        print("\nAll experiments of " + mat_key + " with " + nBlocks + " already saved, skipping\n")
                    continue
                A = np.zeros((1,1), dtype = np.float64)
                errBest, norm2, normFro = None, None, None
                mReal = None
                if rank == 0:
                    print("\n\n\nTesting param matrix A" + str(matsAparam[i1]) +
                        " of size " + str(sizesA[i2]) +
                        " with = p " + str(p) + " and r " + str(r) + "\n")
                    A, _ = createTestMatrix(m = m, n = n, test = int( matsAparam[i1] ), mode = "A", p = p, r = r)
                    if( np.isnan(A).any() ):
                        print("\n\n\n\nThere are nans in A! \n\n\n\n")
                    if( np.isinf(A).any() ):
                        print("\n\n\n\nThere are infs in A! \n\n\n\n")
                    A = np.ascontiguousarray(np.nan_to_num(A)) # Just in case there are nans in the matrix, we replace them by zeros
                    # A13, A14, A15 are all diagonal matrices; diagonal shortcut avoids full SVD
                    ks, _ = targetRanks(n)
                    S = np.sort(np.abs(np.diag(A)))[::-1]
                    norm2 = float(S[0])
                    normFro = float(sqrt( np.sum(S**2) ))
                    errBest = np.array( [ [ S[k] for k in ks ], [ sqrt( np.sum(S[k:]**2) ) for k in ks ] ] )
                    print("Finished computing SVD of matrix (diagonal shortcut)")
                    # Diagonal m x n: rows n and below are zero, so the RSVD errors are computed on the first n rows (exact)
                    mReal = m if A[n:].any() else n
                idleBarrier() # Other processors wait
                leverageScores(mat_key, A, m, n)
                runSketches(mat_key, A, m, n, errBest, norm2, normFro, mReal = mReal)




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
#             ks, ls = targetRanks(n)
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
#                     errBest[0, :] = np.array( [ S_a16[k] for k in ks ] )
#                     errBest[1, :] = np.array( [ sqrt( np.sum(S_a16[k:]**2) ) for k in ks ] )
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
#                                             # Truncate to the target rank k (the sketch has l >= k + OVERSAMPLE columns)
#                                             U_b, S_b, V_b = svd(B, full_matrices=False)
#                                             U_b = Q @ U_b[:, :ks[i4]]
#                                             S_b = S_b[:ks[i4]]
#                                             V_b = V_b[:ks[i4], :]
#                                             errRand[i3, 0, i4] = norm(A - U_b@np.diag(S_b)@V_b, 2)
#                                             errRand[i3, 1, i4] = norm(A - U_b@np.diag(S_b)@V_b, 'fro')
#                                         except np.linalg.LinAlgError:
#                                             errRand[i3, 0, i4] = np.nan
#                                             errRand[i3, 1, i4] = np.nan
#                                             print('SVD did not converge, errors set to NaN')
#                                         timeRand[i3, i4] = t_c_hrht
#                                         print("s: ", str(s),  
#                                             ", rank ", str(ks[i4]), ", l ", str(ls[i4]), "  2 NORM ",
#                                             "\n error 2: ", errRand[i3, 0, i4], 
#                                             "\n best   : ", errBest[0, i4],
#                                             "\n rel   2: ", errRand[i3, 0, i4]/norm2,
#                                             "\n relbest: ", errBest[0, i4]/norm2, "\n")
#                                         print("s: ", str(s),  
#                                             ", rank ", str(ks[i4]), ", l ", str(ls[i4]), " FROBENIUS NORM ",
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
#                                     # Truncate to the target rank k (the sketch has l >= k + OVERSAMPLE columns)
#                                     U_b, S_b, V_b = svd(B, full_matrices=False)
#                                     U_b = Q @ U_b[:, :ks[i4]]
#                                     S_b = S_b[:ks[i4]]
#                                     V_b = V_b[:ks[i4], :]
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
#                                     # Truncate to the target rank k (the sketch has l >= k + OVERSAMPLE columns)
#                                     U_b, S_b, V_b = svd(B, full_matrices=False)
#                                     U_b = Q @ U_b[:, :ks[i4]]
#                                     S_b = S_b[:ks[i4]]
#                                     V_b = V_b[:ks[i4], :]
#                                     errRand[i3, 0, i4] = norm(A - U_b@np.diag(S_b)@V_b, 2)
#                                     errRand[i3, 1, i4] = norm(A - U_b@np.diag(S_b)@V_b, 'fro')
#                                 except np.linalg.LinAlgError:
#                                     errRand[i3, 0, i4] = np.nan
#                                     errRand[i3, 1, i4] = np.nan
#                                     print('SVD did not converge, errors set to NaN')
#                                 timeRand[i3, i4] = t_S
#                                 print("SPARSE STACK",  
#                                         ", rank ", str(ks[i4]), ", l ", str(ls[i4]), "  2 NORM ",
#                                         "\n error 2: ", errRand[i3, 0, i4], 
#                                         "\n best   : ", errBest[0, i4],
#                                         "\n rel   2: ", errRand[i3, 0, i4]/norm2,
#                                         "\n relbest: ", errBest[0, i4]/norm2, "\n")
#                                 print("SPARSE STACK",  
#                                     ", rank ", str(ks[i4]), ", l ", str(ls[i4]), " FROBENIUS NORM ",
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
#                                 # Truncate to the target rank k (the sketch has l >= k + OVERSAMPLE columns)
#                                 U_b, S_b, V_b = svd(B, full_matrices=False)
#                                 U_b = Q @ U_b[:, :ks[i4]]
#                                 S_b = S_b[:ks[i4]]
#                                 V_b = V_b[:ks[i4], :]
#                                 errRand[i3, 0, i4] = norm(A - U_b@np.diag(S_b)@V_b, 2)
#                                 errRand[i3, 1, i4] = norm(A - U_b@np.diag(S_b)@V_b, 'fro')
#                             except np.linalg.LinAlgError:
#                                 errRand[i3, 0, i4] = np.nan
#                                 errRand[i3, 1, i4] = np.nan
#                                 print('SVD did not converge, errors set to NaN')
#                             timeRand[i3, i4] = t_G
#                             print("GAUSSIAN",  
#                                 ", rank ", str(ks[i4]), ", l ", str(ls[i4]), "  2 NORM ",
#                                 "\n error 2: ", errRand[i3, 0, i4], 
#                                 "\n best   : ", errBest[0, i4],
#                                 "\n rel   2: ", errRand[i3, 0, i4]/norm2,
#                                 "\n relbest: ", errBest[0, i4]/norm2, "\n")
#                             print("GAUSSIAN",  
#                                 ", rank ", str(ks[i4]), ", l ", str(ls[i4]), " FROBENIUS NORM ",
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

for i1 in range(len(matsV)):
    for i2 in range(len(sizesV)):
        m, n = sizesV[i2]
        mat_key = 'V' + str(matsV[i1]) + 'm' + str(m) + 'n' + str(n)
        if nLeft(mat_key, True) == 0:
            if rank == 0:
                print("\nAll experiments of " + mat_key + " with " + nBlocks + " already saved, skipping\n")
            continue
        A = np.zeros((1,1), dtype = np.float64)
        errBest, norm2, normFro = None, None, None
        flagExcept = False
        if rank == 0:
            print("\n\n\nTesting V matrix V" + str(matsV[i1]) + " of size " + str(sizesV[i2]) + "\n")
            try:
                A, _ = createTestMatrix(m=m, n=n, test=matsV[i1], mode='orth')
                m, n = A.shape
            except Exception as e:
                print("Error creating V" + str(matsV[i1]) + ": " + str(e) + "\n")
                flagExcept = True
            if not flagExcept:
                A = np.ascontiguousarray(np.nan_to_num(A))
                # Semi-orthogonal: all singular values = 1
                ks, _ = targetRanks(n)
                norm2 = 1.0
                normFro = float(sqrt(float(n)))
                errBest = np.array( [ [ 1.0 for k in ks ], [ sqrt(max(0.0, float(n - k))) for k in ks ] ] )
                print("V" + str(matsV[i1]) + " norm2=" + str(norm2) + " normFro=" + str(normFro))
        idleBarrier()
        flagExcept = comm.bcast(flagExcept, root=0)
        if flagExcept:
            continue
        m = comm.bcast(m, root=0)
        n = comm.bcast(n, root=0)
        comm.Barrier()
        leverageScores(mat_key, A, m, n)
        runSketches(mat_key, A, m, n, errBest, norm2, normFro, withDil = True)


####################################################
####################################################
### MATRICES FROM SUITESPARSE

for i1 in range(len(matsS)):
    mat_key = 'S' + str( matsS[i1] )
    if nLeft(mat_key, False) == 0:
        if rank == 0:
            print("\nAll experiments of " + mat_key + " with " + nBlocks + " already saved, skipping\n")
        continue
    A = np.zeros((1,1), dtype = np.float64)
    errBest, norm2, normFro = None, None, None
    m, n = 0, 0
    flagExcept = False
    if rank == 0:
        print("\n\n\nTesting matrix from SuiteSparse S" + str(matsS[i1]) + "\n")
        A0, _ = createTestMatrix(test = int( matsS[i1] ), mode = "ss")
        if( np.isnan(A0).any() ):
            print("\n\n\n\nThere are nans in A! \n\n\n\n")
        if( np.isinf(A0).any() ):
            print("\n\n\n\nThere are infs in A! \n\n\n\n")
        A0 = np.nan_to_num(A0) # Just in case there are nans in the matrix, we replace them by zeros
        # Zero padding (zero rows/columns keep the singular values): n up to a multiple of 64, m (the
        # contracted dimension) up to the next power of two, as the FWHT in bhlsh and bd-hrht needs blocks of
        # m / size rows with a power of two size. The zero rows go at the bottom
        mReal = A0.shape[0]
        n = -(-A0.shape[1] // 64) * 64
        ks, ls = targetRanks(n)
        m = 1 << (mReal - 1).bit_length()
        A = np.zeros((m, n), dtype = np.float64)
        A[:mReal, :A0.shape[1]] = A0
        del A0
        print("Matrix loaded of size ", (mReal, n), ", padded with zero rows to ", A.shape,
              ", target ranks:", ks, ", sketch sizes:", ls, "\n\n")
        saved = savedBest(mat_key, len(ks))
        if saved is not None:
            # Done by an earlier run: skip the SVD of A
            errBest, norm2, normFro = saved
            print("Best errors read from " + fName + "\n")
        else:
            # Only the singular values of A are needed: best rank-k errors and norm2 = S[0]
            try:
                start = time.time()
                S = svd(A[:mReal], compute_uv=False)
                print("SVD done in ", time.time() - start, " seconds")
            except Exception as e:
                print("\n\n\n\nSVD failed with error: ", str(e), "\nTrying with QR\n\n\n\n\n")
                try:
                    start = time.time()
                    R = qr(A[:mReal], mode = 'r')
                    S = svd(R, compute_uv=False)
                    print("QR + SVD done in ", time.time() - start, " seconds")
                except Exception:
                    flagExcept = True
            if not flagExcept:
                norm2 = float(S[0])
                normFro = float(norm(A[:mReal], 'fro'))
                errBest = np.array( [ [ S[k] for k in ks ], [ sqrt( np.sum(S[k:]**2) ) for k in ks ] ] )
        if not flagExcept:
            print("2 Norm: ", norm2, " Frobenius norm: ", normFro, "\n")
    idleBarrier() # Other processors wait while rank 0 loads A and computes its SVD
    flagExcept = comm.bcast(flagExcept, root=0)
    if flagExcept:
        continue # There was an error with the SVD computation, we skip this matrix
    m = comm.bcast(m, root=0)
    n = comm.bcast(n, root=0)
    comm.Barrier() # Other processors wait
    leverageScores(mat_key, A, m, n)
    runSketches(mat_key, A, m, n, errBest, norm2, normFro, mReal = mReal if rank == 0 else None)



MPI.Finalize()
