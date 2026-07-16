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
from numpy.linalg import svd, norm, lstsq
from tests.createTestMatrices import *
import json
from mpi4py import MPI
import random
from src.block_hlsh.other_sketches import gaussian_sketch_1d, sparse_stack
from src.block_hlsh.cpp_interface import c_hrht_cpp as c_hrht
from src.block_hlsh.cpp_interface import bd_hrht_cpp as bd_hrht
# from src.block_hlsh.hlsh import c_hrht
# from src.block_hlsh.hlsh import bd_hrht
from src.block_hlsh.cpp_interface import c_rand_hadamard_cpp as c_rand_hadamard
from tests.createTestMatrices import createTestMatrix, createRightHandSide
import time


fName = "./data/SketchSolve/sketchSolve_errs.json"

verbose = True
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
nBlocks = 'p' + str(size)

sketchings = ['bhlsh', 'bd-hrht', 'sparseStack', 'gaussian']
# sketchings = ['gaussian']
rotLevels = [0, 8, 16]
nExp = 25

# Target ranks as fractions of m: k = int(k_frac * n)
k_fracs = [1, 1.05, 1.1, 1.5, 2, 3, 4, 5]

# Sparsity values for sparse sign sketching matrix (non-zeros per column)
# s_values = [1, 2, 4]
s_values = [1, 2, 4]

# A matrices
matsA = [0, 1, 2, 3, 8]
rhs = [0, 1, 2, 1, 1]

# Sizes for V 
sizesA = [ [2**14, 2**10] ]

def saveFiles(data, fName):
    # Save the json file
    with open(fName, 'w') as f:
        json.dump(data, f)
    f.close()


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


####################################################
####################################################
### V MATRICES (semi-orthogonal test matrices)

flag = True
flagExcept = False

for i1 in range(len(matsA)):
    for i2 in range(len(sizesA)):
        m, n = sizesA[i2]
        A = np.zeros((1,1), dtype = np.float64)
        AT = np.zeros((1,1), dtype = np.float64)
        b = np.zeros((m,1), dtype = np.float64)
        mat_key = 'V' + str(matsA[i1]) + 'm' + str(m) + 'n' + str(n)
        if rank == 0:
            print("\n\n\nTesting V matrix V" + str(matsA[i1]) + " of size " + str(sizesA[i2]) + "\n")
            try:
                if i1 == 4:
                    A, _ = createTestMatrix(m=m, n=n, test=matsA[i1], mode='')
                else:
                    A, _ = createTestMatrix(m=m, n=n, test=matsA[i1], mode='orth')
                b, _ = createRightHandSide(m = m, test = rhs[i1])
                m, n = A.shape
            except Exception as e:
                print("Error creating V" + str(matsA[i1]) + ": " + str(e) + "\n")
                flagExcept = True
            try:
                print("Size of A: ", A.shape, " size of b: ", b.shape)
                # Solve the linear system
                x_star = lstsq(A, b)[0]
                res_opt2 = norm(A @ x_star - b) # 2 norm of optimum residual
                res_optfro = norm(A @ x_star - b, 'fro') # frobenius norm of optimum residual
            except Exception as e:
                print("Error solving" + str(matsA[i1]) + ": " + str(e) + "\n")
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
        ls = [size*round((k_frac * n)/size) for k_frac in k_fracs]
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
                for _rotS in [(rl, sv) for rl in rotLevels for sv in s_values]:
                    rotLevel, s = _rotS
                    if rank == 0:
                        errs_SketchSolve = np.zeros((nExp, 2, len(ls)))
                        if 'rL' + str(rotLevel) + '_s' + str(s) not in dataHere:
                            dataHere['rL' + str(rotLevel) + '_s' + str(s)] = {}
                    for i3 in range(nExp):
                        for i4 in range(len(ls)):
                            seedLocal = random.randint(0, 100000)
                            seedGlobal = random.randint(0, 100000)
                            Asketch, t_c_hrht = c_hrht(A, m, n, ls[i4], comm, seedLocal=seedLocal, seedGlobal=seedGlobal, rotLevel=rotLevel, zeta=s)
                            bsketch, t_c_hrht_b = c_hrht(b, m, 1, ls[i4], comm, seedLocal=seedLocal, seedGlobal=seedGlobal, rotLevel=rotLevel, zeta=s)
                            if rank == 0:
                                print("Size of Asketch: ", Asketch.shape, " size of bsketch: ", bsketch.shape)
                                t_c_hrht = t_c_hrht + t_c_hrht_b # Total time to sketch everything
                                try:
                                    if not np.all(np.isfinite(Asketch)):
                                        raise np.linalg.LinAlgError('non-finite values in Asketch')
                                    # Solve the sketched system
                                    x_star_sketch = lstsq(Asketch, bsketch)[0]
                                    print("Size of x_star_sketch: ", x_star_sketch.shape)
                                    errs_SketchSolve[i3, 0, i4] = norm(A @ x_star_sketch - b, 2)/res_opt2
                                    errs_SketchSolve[i3, 1, i4] = norm(A @ x_star_sketch - b, 'fro')/res_optfro
                                except np.linalg.LinAlgError:
                                    errs_SketchSolve[i3, 0, i4] = np.nan
                                    errs_SketchSolve[i3, 1, i4] = np.nan
                                    print('Problems with sketch, least squares errror set to NaN')
                                print("RotLevel: ", str(rotLevel), 
                                      " s: ", s,
                                      " l: ", ls[i4],
                                        "\n  Error ratio 2 norm: ", errs_SketchSolve[i3, 0, i4], "\n Error ratio fro norm", errs_SketchSolve[i3, 1, i4], "\n")
                                print("\n Time to sketch ", t_c_hrht, " seconds\n")
                    if rank == 0:
                        dataHere['rL' + str(rotLevel) + '_s' + str(s)] = errs_SketchSolve.tolist()
            if rank == 0:
                data['tests']['bhlsh'][mat_key][nBlocks] = dataHere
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
                    if rank == 0:
                        errs_SketchSolve = np.zeros((nExp, 2, len(ls)))
                        if 's' + str(s) not in dataHere:
                            dataHere['s' + str(s)] = {}
                    for i3 in range(nExp):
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
                                    x_star_sketch = lstsq(Asketch, bsketch)[0]
                                    errs_SketchSolve[i3, 0, i4] = norm(A @ x_star_sketch - b, 2)/res_opt2
                                    errs_SketchSolve[i3, 1, i4] = norm(A @ x_star_sketch - b, 'fro')/res_optfro
                                except np.linalg.LinAlgError:
                                    errs_SketchSolve[i3, 0, i4] = np.nan
                                    errs_SketchSolve[i3, 1, i4] = np.nan
                                    print('Problems with sketch, least squares errror set to NaN')
                                print(" s: ", s,
                                      " l: ", ls[i4],
                                        "\n  Error ratio 2 norm: ", errs_SketchSolve[i3, 0, i4], "\n Error ratio fro norm", errs_SketchSolve[i3, 1, i4], "\n")
                                print("\n Time to sketch ", t_BD, " seconds\n")
                    if rank == 0:
                        dataHere['s' + str(s)] = errs_SketchSolve.tolist()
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
                    if rank == 0:
                        errs_SketchSolve = np.zeros((nExp, 2, len(ls)))
                        if 's' + str(s) not in dataHere:
                            dataHere['s' + str(s)] = {}
                    for i3 in range(nExp):
                        for i4 in range(len(ls)):
                            seedLocal = random.randint(0, 100000)
                            seedGlobal = random.randint(0, 100000)
                            Asketch, _, t_S = sparse_stack(A, m, n, min( n, ls[i4] ), comm, side = 'left',
                                                    zeta = s, seed = seedLocal, testing = False, timings = True)
                            bsketch, _, t_S_b = sparse_stack(b, m, 1, min( n, ls[i4] ), comm, side = 'left',
                                                    zeta = s, seed = seedLocal, testing = False, timings = True)
                            if rank == 0:
                                t_S = t_S + t_S_b # Total time to sketch everything
                                try:
                                    if not np.all(np.isfinite(Asketch)):
                                        raise np.linalg.LinAlgError('non-finite values in Asketch')
                                    # Solve the sketched system
                                    x_star_sketch = lstsq(Asketch, bsketch)[0]
                                    errs_SketchSolve[i3, 0, i4] = norm(A @ x_star_sketch - b, 2)/res_opt2
                                    errs_SketchSolve[i3, 1, i4] = norm(A @ x_star_sketch - b, 'fro')/res_optfro
                                except np.linalg.LinAlgError:
                                    errs_SketchSolve[i3, 0, i4] = np.nan
                                    errs_SketchSolve[i3, 1, i4] = np.nan
                                    print('Problems with sketch, least squares errror set to NaN')
                                print(" s: ", s,
                                      " l: ", ls[i4],
                                        "\n  Error ratio 2 norm: ", errs_SketchSolve[i3, 0, i4], "\n Error ratio fro norm", errs_SketchSolve[i3, 1, i4], "\n")
                                print("\n Time to sketch ", t_S, " seconds\n")
                    if rank == 0:
                        dataHere['s' + str(s)] = errs_SketchSolve.tolist()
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
                if rank == 0:
                    errs_SketchSolve = np.zeros((nExp, 2, len(ls)))
                for i3 in range(nExp):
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
                                x_star_sketch = lstsq(Asketch, bsketch)[0]
                                errs_SketchSolve[i3, 0, i4] = norm(A @ x_star_sketch - b, 2)/res_opt2
                                errs_SketchSolve[i3, 1, i4] = norm(A @ x_star_sketch - b, 'fro')/res_optfro
                            except np.linalg.LinAlgError:
                                errs_SketchSolve[i3, 0, i4] = np.nan
                                errs_SketchSolve[i3, 1, i4] = np.nan
                                print('Problems with sketch, least squares errror set to NaN')
                            print(" l: ", ls[i4],
                                        "\n  Error ratio 2 norm: ", errs_SketchSolve[i3, 0, i4], "\n Error ratio fro norm", errs_SketchSolve[i3, 1, i4], "\n")
                            print("\n Time to sketch ", t_G, " seconds\n")
                    if rank == 0:
                        dataHere = errs_SketchSolve.tolist()
            if rank == 0:
                data['tests']['gaussian'][mat_key][nBlocks] = dataHere
                saveFiles(data, fName)
                print("Saved intermediate results\n")



MPI.Finalize()