# We test the sketch and solve relative Frobenius and 2 errors
# we test this least squares set up with different sketching matrices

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
from numpy.linalg import svd, norm
from scipy.linalg import lstsq as sp_lstsq
from tests.createTestMatrices import *
import json
from mpi4py import MPI
import random
from src.block_hlsh.other_sketches import gaussian_sketch_1d, sparse_stack
from src.block_hlsh.utils import runFile
from src.block_hlsh.cpp_interface import c_hrht_cpp as c_hrht
from src.block_hlsh.cpp_interface import bd_hrht_cpp as bd_hrht
# from src.block_hlsh.hlsh import c_hrht
# from src.block_hlsh.hlsh import bd_hrht
from src.block_hlsh.cpp_interface import c_rand_hadamard_cpp as c_rand_hadamard
from src.block_hlsh.cpp_interface import rkw_1d_cpp as rkw_1d
from src.block_hlsh.hlsh import RKW_FACTORS, rkw_nRounds, rkw_tag
from tests.createTestMatrices import createTestMatrix, createRightHandSide
import time


fName = runFile("./data/SketchSolve/sketchSolve_errs.json")

verbose = True
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
nBlocks = 'p' + str(size)

sketchings = ['bhlsh', 'rkw', 'bd-hrht', 'sparseStack', 'gaussian']
# 1D-rkw: nRounds = factor * r * log(r) for factor in rkw_factors, r = m / size (left sketch)
rkw_factors = [1] # Subset of RKW_FACTORS
# sketchings = ['gaussian']
nExp = 6 # Experiments added to the ones already saved in fName by every run (see nTarget)

# Sketch dimensions: multiples of 64 from n to 1.35 n, the same for every number of ranks (up to 64)
def sketchSizes(n):
    return list(range(n, int(1.35 * n) + 1, 64))
# k_fracs = [1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3]
# k_fracs = [1.01, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2]

# Sparsity values for sparse sign sketching matrix (non-zeros per column)
# s_values = [1, 2, 4]
s_values = [3, 4]

# A matrices and rhs:  
#  - Gaussian + orthogonal residual
#  - V15 (repeated rows of identity) + orthogonal residual
#  - V15 (repeated rows of identity) + e_6, orthogonal to range(V15) (x_exact = 0)
#  - V0 (identity) + orthogonal residual
matsA = [17, 1, 1, 0]
rhs = [-1, -1, 3, -2] # -1 is for create_rhs_resOrth

# Saved errors have shape (nExp, 2, len(ls)):
#  [:, 0, :] residual ratio norm(A @ x_sketch - b)/norm(A @ x_exact - b) (2 = Frobenius norm, b has one column)
#  [:, 1, :] solution error norm(x_sketch - x_exact) (norm(x_exact) is saved in data['x_norm'][mat_key])
#  bhlsh and 1D-rkw sketch blocks of m / size rows (rank <= m / size): sketch dimensions l > m / size are not
#  run with them and saved as -1

# Sizes for V 
sizesA = [ [2**19, 2**10] ]
# Sketch dimensions as fractions of n (sketchsolve_plot.py rebuilds the sketch dimensions from them)
k_fracs = [l / sizesA[0][1] for l in sketchSizes(sizesA[0][1])]

def solveLS(Asketch, bsketch):
    # QR with column pivoting (LAPACK gelsy): same solution as the SVD based solver, 1-3x faster
    return sp_lstsq(Asketch, bsketch, lapack_driver = 'gelsy', check_finite = False)[0]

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
    print("Testing Sketch and Solve set up")
    if os.path.exists(fName):
        with open(fName, 'r') as f:
            data = json.load(f)
    else:
        # The meta data in all of the data frames is going to be the same
        data = {}
        data['matsA'] = matsA
        data['sizesA'] = sizesA
        data['k_fracs'] = k_fracs
        data['s_values'] = s_values
        data['tests'] = {}
        data['tests']['bhlsh'] = {}
        data['tests']['gaussian'] = {}
        data['tests']['sparseStack'] = {}
        data['tests']['bd-hrht'] = {}
    # Optimal residual norm(A @ x_exact - b) per test matrix, shared by all sketches and processor counts
    data.setdefault('res_opt', {})
    # Norm of the least squares solution norm(x_exact) per test matrix (to get relative solution errors)
    data.setdefault('x_norm', {})
    # 1D-rkw entries (also added to files written before 1D-rkw existed)
    data['tests'].setdefault('rkw', {})
    if data.setdefault('rkw_factors', rkw_factors) != rkw_factors:
        raise ValueError("Saved 1D-rkw results use factors " + str(data['rkw_factors']) + ", not " + str(rkw_factors))
    # New experiments are appended to the saved ones, so the sketch dimensions must be the same
    if data['sizesA'] != sizesA or len(data['k_fracs']) != len(k_fracs) or not np.allclose(data['k_fracs'], k_fracs):
        raise ValueError(fName + " was written with sizesA " + str(data['sizesA']) + " and other sketch dimensions; change fName or the parameters")


def matKeyOf(i1, m, n):
    # Key of a test matrix (A and rhs) in fName: the same A is tested with different b
    return ('V' if i1 > 0 else 'A') + str(matsA[i1]) + 'm' + str(m) + 'n' + str(n) + 'b' + str(rhs[i1])

def sketchSettings():
    # (sketch, key) of every sketch setting: experiments in data['tests'][sketch][mat_key][nBlocks][key]
    # (key None: Gaussian, saved in data['tests']['gaussian'][mat_key][nBlocks])
    settings = []
    for sketch in sketchings:
        if sketch == 'gaussian':
            settings.append((sketch, None))
        elif sketch == 'rkw':
            settings += [(sketch, rkw_tag(f) + '_s' + str(s)) for f in rkw_factors for s in s_values]
        else:
            settings += [(sketch, 's' + str(s)) for s in s_values]
    return settings

def savedCount(sketch, mat_key, key):
    # Experiments saved for one sketch setting with this number of ranks (rank 0)
    here = data['tests'].get(sketch, {}).get(mat_key, {}).get(nBlocks)
    if key is not None:
        here = here.get(key) if isinstance(here, dict) else None
    return len(here) if isinstance(here, list) else 0

# Every run adds nExp experiments to the saved ones: every sketch setting is run until it has nTarget = (fewest
# experiments saved for any setting of this run with this number of ranks) + nExp. A run that was stopped is
# completed first: the settings it already finished have nTarget experiments and are skipped
nTarget = None
if rank == 0:
    nTarget = nExp + min(savedCount(sketch, matKeyOf(i1, m, n), key)
                         for i1 in range(len(matsA)) for m, n in sizesA for sketch, key in sketchSettings())
    print("Saved experiments are kept; every sketch setting is run until it has", nTarget, "experiments with", nBlocks)
nTarget = comm.bcast(nTarget, root = 0)

def nToRun(sketch, mat_key, key):
    # Experiments to run for one sketch setting in this run, broadcast from rank 0
    nRun = 0
    if rank == 0:
        nRun = max(0, nTarget - savedCount(sketch, mat_key, key))
        if nRun == 0:
            print("Already", nTarget, "experiments of", sketch, key, "with", nBlocks)
    return comm.bcast(nRun, root = 0)


####################################################
####################################################
### START THE TESTS

flag = True
flagExcept = False

for i1 in range(len(matsA)):
    for i2 in range(len(sizesA)):
        m, n = sizesA[i2]
        mat_key = matKeyOf(i1, m, n)
        left = sum(max(0, nTarget - savedCount(sk, mat_key, key)) for sk, key in sketchSettings()) if rank == 0 else 0
        if comm.bcast(left, root = 0) == 0:
            if rank == 0:
                print("\nAll experiments of " + mat_key + " with " + nBlocks + " already saved, skipping\n")
            continue
        A = np.zeros((1,1), dtype = np.float64)
        AT = np.zeros((1,1), dtype = np.float64)
        b = np.zeros((m,1), dtype = np.float64)
        if rank == 0:
            print("\n\n\nTesting V matrix V" + str(matsA[i1]) + " of size " + str(sizesA[i2]) + "\n")
            try:
                # The rhs is part of the key: the same A is tested with different b
                if i1 > 0:
                    mat_key = 'V' + str(matsA[i1]) + 'm' + str(m) + 'n' + str(n) + 'b' + str(rhs[i1])
                    A, _ = createTestMatrix(m=m, n=n, test=matsA[i1], mode='orth')
                else:
                    mat_key = 'A' + str(matsA[i1]) + 'm' + str(m) + 'n' + str(n) + 'b' + str(rhs[i1])
                    A, _ = createTestMatrix(m=m, n=n, test=matsA[i1], mode='')
                b, x_exact, res_opt = createRightHandSide(m = m, test = rhs[i1], n = n, A = A)
                m, n = A.shape
                # The rhs generator knows the optimal residual exactly; reuse the saved one if this matrix was already run
                res_opt = data['res_opt'].setdefault(mat_key, res_opt)
                data['x_norm'][mat_key] = float(norm(x_exact))
                print("Size of A: ", A.shape, " size of b: ", b.shape, " optimal residual: ", res_opt)
            except Exception as e:
                print("Error creating V" + str(matsA[i1]) + ": " + str(e) + "\n")
                flagExcept = True
            if not flagExcept:
                A = np.nan_to_num(A)
                b = np.nan_to_num(b)
        flagExcept = comm.bcast(flagExcept, root=0)
        if flagExcept:
            flagExcept = False
            continue
        m = comm.bcast(m, root=0)
        n = comm.bcast(n, root=0)
        ls = sketchSizes(n)
        comm.Barrier()
        if 'bhlsh' in sketchings:
            if rank == 0:
                print(" \n\n       BHLSH \n\n ")
                if mat_key not in data['tests']['bhlsh']:
                    data['tests']['bhlsh'][mat_key] = {}
                if nBlocks not in data['tests']['bhlsh'][mat_key]:
                    data['tests']['bhlsh'][mat_key][nBlocks] = {}
                dataHere = data['tests']['bhlsh'][mat_key][nBlocks]
            flag = comm.bcast(flag, root=0)
            if flag:
                for s in s_values:
                    nRun = nToRun('bhlsh', mat_key, 's' + str(s))
                    if rank == 0:
                        errs_SketchSolve = np.zeros((nRun, 2, len(ls)))
                        if 's' + str(s) not in dataHere:
                            dataHere['s' + str(s)] = {}
                    for i3 in range(nRun):
                        for i4 in range(len(ls)):
                            if ls[i4] > m // size:
                                # The block sketch has rank <= m / size: no result for this l
                                if rank == 0:
                                    errs_SketchSolve[i3, :, i4] = -1
                                continue
                            seedLocal = random.randint(0, 100000)
                            seedGlobal = random.randint(0, 100000)
                            Asketch, t_c_hrht = c_hrht(A, m, n, ls[i4], comm, seedLocal=seedLocal, seedGlobal=seedGlobal, zeta=s)
                            bsketch, t_c_hrht_b = c_hrht(b, m, 1, ls[i4], comm, seedLocal=seedLocal, seedGlobal=seedGlobal, zeta=s)
                            if rank == 0:
                                print("Size of Asketch: ", Asketch.shape, " size of bsketch: ", bsketch.shape)
                                t_c_hrht = t_c_hrht + t_c_hrht_b # Total time to sketch everything
                                try:
                                    if not np.all(np.isfinite(Asketch)):
                                        raise np.linalg.LinAlgError('non-finite values in Asketch')
                                    # Solve the sketched system
                                    x_star_sketch = solveLS(Asketch, bsketch)
                                    print("Size of x_star_sketch: ", x_star_sketch.shape)
                                    errs_SketchSolve[i3, 0, i4] = norm(A @ x_star_sketch - b)/res_opt
                                    errs_SketchSolve[i3, 1, i4] = norm(x_star_sketch - x_exact)
                                except np.linalg.LinAlgError:
                                    errs_SketchSolve[i3, :, i4] = np.nan
                                    print('Problems with sketch, least squares errror set to NaN')
                                print("s: ", s,
                                      " l: ", ls[i4],
                                        "\n  Residual ratio: ", errs_SketchSolve[i3, 0, i4], "\n  Solution error: ", errs_SketchSolve[i3, 1, i4], "\n")
                                print("\n Time to sketch ", t_c_hrht, " seconds\n")
                    if rank == 0:
                        appendOrCreate(dataHere, 's' + str(s), errs_SketchSolve)
            if rank == 0:
                data['tests']['bhlsh'][mat_key][nBlocks] = dataHere
                saveFiles(data, fName)
                print("Saved intermediate results\n")
        if 'rkw' in sketchings:
            nRoundsList = rkw_nRounds(m // size, factors = rkw_factors) # Same order as rkw_factors
            if rank == 0:
                print(" \n\n       1D-RKW, nRounds = " + str(nRoundsList) + " \n\n ")
                dataHere = data['tests']['rkw'].setdefault(mat_key, {}).setdefault(nBlocks, {})
                dataHere['nRounds'] = nRoundsList
            flag = comm.bcast(flag, root=0)
            if flag:
                for i_f in range(len(rkw_factors)):
                    nRounds = nRoundsList[i_f]
                    for s in s_values:
                        nRun = nToRun('rkw', mat_key, rkw_tag(rkw_factors[i_f]) + '_s' + str(s))
                        if rank == 0:
                            errs_SketchSolve = np.zeros((nRun, 2, len(ls)))
                        for i3 in range(nRun):
                            for i4 in range(len(ls)):
                                if ls[i4] > m // size:
                                    # The block sketch has rank <= m / size: no result for this l
                                    if rank == 0:
                                        errs_SketchSolve[i3, :, i4] = -1
                                    continue
                                seedLocal = random.randint(0, 100000)
                                seedGlobal = random.randint(0, 100000)
                                # Same seeds and nRounds for A and b, so both are sketched with the same Omega
                                Asketch, t_rkw = rkw_1d(A, m, n, ls[i4], comm, nRounds, seedLocal=seedLocal, seedGlobal=seedGlobal, zeta=s)
                                bsketch, t_rkw_b = rkw_1d(b, m, 1, ls[i4], comm, nRounds, seedLocal=seedLocal, seedGlobal=seedGlobal, zeta=s)
                                if rank == 0:
                                    t_rkw = t_rkw + t_rkw_b # Total time to sketch everything
                                    try:
                                        if not np.all(np.isfinite(Asketch)):
                                            raise np.linalg.LinAlgError('non-finite values in Asketch')
                                        # Solve the sketched system
                                        x_star_sketch = solveLS(Asketch, bsketch)
                                        errs_SketchSolve[i3, 0, i4] = norm(A @ x_star_sketch - b)/res_opt
                                        errs_SketchSolve[i3, 1, i4] = norm(x_star_sketch - x_exact)
                                    except np.linalg.LinAlgError:
                                        errs_SketchSolve[i3, :, i4] = np.nan
                                        print('Problems with sketch, least squares errror set to NaN')
                                    print("nRounds: ", nRounds, " s: ", s,
                                          " l: ", ls[i4],
                                            "\n  Residual ratio: ", errs_SketchSolve[i3, 0, i4], "\n  Solution error: ", errs_SketchSolve[i3, 1, i4], "\n")
                                    print("\n Time to sketch ", t_rkw, " seconds\n")
                        if rank == 0:
                            appendOrCreate(dataHere, rkw_tag(rkw_factors[i_f]) + '_s' + str(s), errs_SketchSolve)
            if rank == 0:
                saveFiles(data, fName)
                print("Saved intermediate results\n")
        if 'bd-hrht' in sketchings:
            if rank == 0:
                print(" \n\n       BD-HRHT \n\n ")
                if mat_key not in data['tests']['bd-hrht']:
                    data['tests']['bd-hrht'][mat_key] = {}
                if nBlocks not in data['tests']['bd-hrht'][mat_key]:
                    data['tests']['bd-hrht'][mat_key][nBlocks] = {}
                dataHere = data['tests']['bd-hrht'][mat_key][nBlocks]
            flag = comm.bcast(flag, root=0)
            if flag:
                for s in s_values:
                    nRun = nToRun('bd-hrht', mat_key, 's' + str(s))
                    if rank == 0:
                        errs_SketchSolve = np.zeros((nRun, 2, len(ls)))
                        if 's' + str(s) not in dataHere:
                            dataHere['s' + str(s)] = {}
                    for i3 in range(nRun):
                        for i4 in range(len(ls)):
                            seedLocal = random.randint(0, 100000)
                            seedGlobal = random.randint(0, 100000)
                            Asketch, t_BD = bd_hrht(A, m, n, ls[i4], comm, seedLocal=seedLocal, seedGlobal=seedGlobal, zeta=s)
                            bsketch, t_BD_b = bd_hrht(b, m, 1, ls[i4], comm, seedLocal=seedLocal, seedGlobal=seedGlobal, zeta=s)
                            if rank == 0:
                                t_BD = t_BD + t_BD_b # Total time to sketch everything
                                try:
                                    if not np.all(np.isfinite(Asketch)):
                                        raise np.linalg.LinAlgError('non-finite values in Asketch')
                                    # Solve the sketched system
                                    x_star_sketch = solveLS(Asketch, bsketch)
                                    errs_SketchSolve[i3, 0, i4] = norm(A @ x_star_sketch - b)/res_opt
                                    errs_SketchSolve[i3, 1, i4] = norm(x_star_sketch - x_exact)
                                except np.linalg.LinAlgError:
                                    errs_SketchSolve[i3, :, i4] = np.nan
                                    print('Problems with sketch, least squares errror set to NaN')
                                print(" s: ", s,
                                      " l: ", ls[i4],
                                        "\n  Residual ratio: ", errs_SketchSolve[i3, 0, i4], "\n  Solution error: ", errs_SketchSolve[i3, 1, i4], "\n")
                                print("\n Time to sketch ", t_BD, " seconds\n")
                    if rank == 0:
                        appendOrCreate(dataHere, 's' + str(s), errs_SketchSolve)
            if rank == 0:
                data['tests']['bd-hrht'][mat_key][nBlocks] = dataHere
                saveFiles(data, fName)
                print("Saved intermediate results\n")
        if 'sparseStack' in sketchings:
            if rank == 0:
                print(" \n\n       SPARSE STACK \n\n ")
                if mat_key not in data['tests']['sparseStack']:
                    data['tests']['sparseStack'][mat_key] = {}
                if nBlocks not in data['tests']['sparseStack'][mat_key]:
                    data['tests']['sparseStack'][mat_key][nBlocks] = {}
                dataHere = data['tests']['sparseStack'][mat_key][nBlocks]
            flag = comm.bcast(flag, root=0)
            if flag:
                for s in s_values:
                    nRun = nToRun('sparseStack', mat_key, 's' + str(s))
                    if rank == 0:
                        errs_SketchSolve = np.zeros((nRun, 2, len(ls)))
                        if 's' + str(s) not in dataHere:
                            dataHere['s' + str(s)] = {}
                    for i3 in range(nRun):
                        for i4 in range(len(ls)):
                            seedLocal = random.randint(0, 100000)
                            seedGlobal = random.randint(0, 100000)
                            Asketch, _, t_S = sparse_stack(A, m, n, ls[i4], comm, side = 'left',
                                                    zeta = s, seed = seedLocal, testing = False, timings = True)
                            bsketch, _, t_S_b = sparse_stack(b, m, 1, ls[i4], comm, side = 'left',
                                                    zeta = s, seed = seedLocal, testing = False, timings = True)
                            if rank == 0:
                                t_S = t_S + t_S_b # Total time to sketch everything
                                try:
                                    if not np.all(np.isfinite(Asketch)):
                                        raise np.linalg.LinAlgError('non-finite values in Asketch')
                                    # Solve the sketched system
                                    x_star_sketch = solveLS(Asketch, bsketch)
                                    errs_SketchSolve[i3, 0, i4] = norm(A @ x_star_sketch - b)/res_opt
                                    errs_SketchSolve[i3, 1, i4] = norm(x_star_sketch - x_exact)
                                except np.linalg.LinAlgError:
                                    errs_SketchSolve[i3, :, i4] = np.nan
                                    print('Problems with sketch, least squares errror set to NaN')
                                print(" s: ", s,
                                      " l: ", ls[i4],
                                        "\n  Residual ratio: ", errs_SketchSolve[i3, 0, i4], "\n  Solution error: ", errs_SketchSolve[i3, 1, i4], "\n")
                                print("\n Time to sketch ", t_S, " seconds\n")
                    if rank == 0:
                        appendOrCreate(dataHere, 's' + str(s), errs_SketchSolve)
            if rank == 0:
                data['tests']['sparseStack'][mat_key][nBlocks] = dataHere
                saveFiles(data, fName)
                print("Saved intermediate results\n")
        if 'gaussian' in sketchings:
            if rank == 0:
                print(" \n\n       GAUSSIAN \n\n ")
                if mat_key not in data['tests']['gaussian']:
                    data['tests']['gaussian'][mat_key] = {}
                if nBlocks not in data['tests']['gaussian'][mat_key]:
                    data['tests']['gaussian'][mat_key][nBlocks] = {}
                dataHere = data['tests']['gaussian'][mat_key][nBlocks]
            flag = comm.bcast(flag, root=0)
            if flag:
                nRun = nToRun('gaussian', mat_key, None)
                if rank == 0:
                    errs_SketchSolve = np.zeros((nRun, 2, len(ls)))
                for i3 in range(nRun):
                    for i4 in range(len(ls)):
                        seedLocal = random.randint(0, 100000)
                        seedGlobal = random.randint(0, 100000)
                        Asketch, _, t_G = gaussian_sketch_1d(A, ls[i4], comm, 
                                                side = 'left', seed = seedLocal, timings = True)
                        if rank == 0:
                            print("Size of Asketch: ", Asketch.shape)
                        bsketch, _, t_G_b = gaussian_sketch_1d(b, ls[i4], comm, 
                                                side = 'left', seed = seedLocal, timings = True)
                        if rank == 0:
                            t_G = t_G + t_G_b # Total time to sketch everything
                            try:
                                if not np.all(np.isfinite(Asketch)):
                                    raise np.linalg.LinAlgError('non-finite values in Asketch')
                                # Solve the sketched system
                                x_star_sketch = solveLS(Asketch, bsketch)
                                errs_SketchSolve[i3, 0, i4] = norm(A @ x_star_sketch - b)/res_opt
                                errs_SketchSolve[i3, 1, i4] = norm(x_star_sketch - x_exact)
                            except np.linalg.LinAlgError:
                                errs_SketchSolve[i3, :, i4] = np.nan
                                print('Problems with sketch, least squares errror set to NaN')
                            print(" l: ", ls[i4],
                                        "\n  Residual ratio: ", errs_SketchSolve[i3, 0, i4], "\n  Solution error: ", errs_SketchSolve[i3, 1, i4], "\n")
                            print("\n Time to sketch ", t_G, " seconds\n")
                    if rank == 0:
                        appendOrCreate(data['tests']['gaussian'][mat_key], nBlocks, errs_SketchSolve)
            if rank == 0:
                saveFiles(data, fName)
                print("Saved intermediate results\n")



MPI.Finalize()