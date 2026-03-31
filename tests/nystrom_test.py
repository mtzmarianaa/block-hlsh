# Testing matrices with the Nystrom method. For each changing parameter
# we measure the following:
#    - time taken to perform the Nystrom approximation
#    - Relative Frobenius error
#    - Condition number of the Nystrom approximation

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
from tests.createTestMatrices import *
import json
from src.block_hlsh.nystrom import run_nystrom
from mpi4py import MPI
from src.block_hlsh.utils import blockPrint
import random


fName = "./data/Nystrom/nystrom_mnist_10_1d_s2_loc.json"
test = '1'
verbose = True
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
# r = 100 # For big size
r = 25 # For small size
p = 2.7
# n = 2**14 # Size of the matrix to test, 2^13 = 8192 # Big
n = 2**11 # Small
# ls =[ 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200, 210, 220, 230, 240, 250, 260 ] # l's to match with the small size
ls =[ 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260 ]
# ls = [50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 800]
ss = [2]
ranks = [l-10 for l in ls]
rotLevels = [0, 2, 8, 16, 32, 64, 128, 256] # Rotation levels to consider
compute_gaussian = False # Just for first experiment
compute_sparseStack = False # Sparse stack depending on the number of processors
compute_blockHLSH = False # Block HLSH for different rotation levels
nExp = 50 # Number experiments to do per random matrix, each time we generate a new random matrix (different seed)

flag_p = False
p_string = 'p' + str(size)

if not verbose:
    blockPrint()

####### SET UP DICTIONARY
data = {}
if rank == 0:
    print("Testing polynomial diagonal for size: ", size, " on matrix size: ", n)
    if os.path.exists(fName):
        # Means we already have 'some' results
        with open(fName, 'r') as f:
            data = json.load(f)
        f.close()
        if(int(test) not in data['tests']):
            data['tests'] += [int(test)] # We add the one here, we have not calculated anything for this matrix
        else:
            # Means that we've done this experiment
            print("We've done this experiment, appending")
            dataHere = data[test] # Local subdict
            # data['ls'] = list(set(data['ls'] + ls)).sort()
            # data['ss'] = list(set(data['ss'] + ss)).sort()
            # data['ranks'] = list(set(data['ranks'] + ranks)).sort()
            # data['rotLevs'] = list(set(data['rotLevs'] + rotLevels)).sort()
            if p_string in dataHere.keys():
                flag_p = True
                print("We've done this experiment with this p")
    else:
        data = {} # Create dictionary
        data['n'] = n
        data['ls'] = ls
        data['ss'] = ss
        data['ranks'] = ranks
        data['tests'] = [ int(test) ]
        data['rotLevs'] = rotLevels
        data[test] = {}


A = np.zeros((n, n))
desc = ''
if rank == 0:
    A, desc = create_A14(n, n, procs = 32, r = r, p = p) # Generate the rbf transformed MNIST data set
    # A, dec = create_A1(n,n)
    # A, dec = create_A13(n, n, p = p, r = r)
    # A, dec = create_A15(n, n, p = p, r = r, procs = size)
    # A, dec = create_A12( n, n, p = 1.5, r = r) # Polynomial diagonal matrix
    # A, dec = np.eye(n), 'identity'
    SA = np.sort( np.diag(A) )[::-1]
    data[test]['description'] = desc

comm.Barrier()


########## Best rank k approximation via SVD
mem_dec = {}
svd_errors = np.zeros((2, len(ranks) ))
if rank == 0:
    mem_dec["A_decomposition"] = (np.eye(n), SA, np.eye(n))
    # U, SA, VT = svd(A, full_matrices=False)
    # mem_dec["A_decomposition"] = (U, SA, VT)
    mem_dec["A_nuclear_norm"] = max(sqrt( np.sum(SA**2) ), np.finfo(float).eps)
    mem_dec["A_spectral_norm"] = max(np.max(SA), np.finfo(float).eps)
    mem_dec["A_best_rank_k_nuclear_error"] = np.zeros((len(ranks), ))
    mem_dec["A_best_rank_k_spectral_error"] = np.zeros((len(ranks), ))
    for i in range(len(ranks)):
        mem_dec["A_best_rank_k_nuclear_error"][i] = sqrt( np.sum(SA[ranks[i]:]**2) )/mem_dec["A_nuclear_norm"]
        mem_dec["A_best_rank_k_spectral_error"][i] = SA[ranks[i]]/mem_dec["A_spectral_norm"]
    svd_errors[0, :] = mem_dec["A_best_rank_k_spectral_error"]
    svd_errors[1, :] = mem_dec["A_best_rank_k_nuclear_error"]
comm.Barrier


########## If desiered, compute errors with Nystrom + Gaussian (equivalent for different values of p)
if compute_gaussian:
    if rank == 0:
        gaussian_errors = np.zeros( (nExp, 2, len(ss), len(ranks) ) )
    for i_ranks in range(len(ranks)):
        for i_ss in range(len(ss)):
            for i_exp in range(nExp):
                comm.Barrier()
                memorized_decompositions = run_nystrom( A, ls[i_ranks], 
                                                       k = [ ranks[i_ranks] ],
                                                       s = ss[i_ss], 
                                                       sketching = 'gaussian', 
                                                       test_mode = True, 
                                                       memorized_decompositions = mem_dec,
                                                       seedGlobal = random.randint(1, 500000) ,
                                                       seedLocal = random.randint(1, 500000) )
                if rank == 0:
                    gaussian_errors[i_exp, 0, i_ss, i_ranks] = memorized_decompositions["A_rank_k_spectral_error"]
                    gaussian_errors[i_exp, 1, i_ss, i_ranks] = memorized_decompositions["A_rank_k_nuclear_error"]
                    # svd_errors[0, :] = memorized_decompositions["A_best_rank_k_spectral_error"]
                    # svd_errors[1, :] = memorized_decompositions["A_best_rank_k_nuclear_error"]
    if rank == 0:
        # JSON friendly format
        # data[test]['svd_errors'] = svd_errors.tolist()
        data[test]['gaussian'] = gaussian_errors.tolist()

##### NOW WITH THE BLOCK STRUCTURES
if rank == 0 and not flag_p:
    print("Finished with Gaussian Nystrom, starting with 1D Nystrom")
    data[test][p_string] = {}

comm.Barrier()

flag = False


########## If desired compute errors with Nystrom + Sparse Stack (number of CountSketch depends on number of processors)

if rank == 0:
    errors_here = np.zeros( (nExp, 2, len(ss), len(ranks) ) )
    if flag_p and 'ss' + p_string in data[test].keys():
        flag = True
comm.bcast(flag, root = 0)
if flag and not compute_sparseStack:
    print("Already done this experiment with SparseStack p = ", size)
else:
    for i_exp in range(nExp):
        for i_ranks in range(len(ranks)):
            for i_ss in range(len(ss)):
                if rank == 0:
                    print("\nNystrom for SparseStack l = ", ls[i_ranks], " p = ", size, " for experiment = ", i_exp)
                comm.Barrier()
                memorized_decompositions = run_nystrom(A, ls[i_ranks], k = [ ranks[i_ranks] ], 
                                                        sketching = 'ss', test_mode = True,
                                                        seedLocal = random.randint(1, 500000), 
                                                        seedGlobal = random.randint(1, 500000),
                                                        memorized_decompositions = mem_dec)
                if rank == 0:
                    errors_here[i_exp, 0, i_ss, i_ranks] = memorized_decompositions["A_rank_k_spectral_error"]
                    errors_here[i_exp, 1, i_ss, i_ranks] = memorized_decompositions["A_rank_k_nuclear_error"]
                    # svd_errors[0, :] = memorized_decompositions["A_best_rank_k_spectral_error"]
                    # svd_errors[1, :] = memorized_decompositions["A_best_rank_k_nuclear_error"]
    if rank == 0:
        # JSON friedly format
        data[test]['ss' + p_string ] = errors_here.tolist()


########## BLOCK HLSH

comm.Barrier()

flag = False

for i0 in range(len(rotLevels)):
    rotLevel = rotLevels[i0]
    if rank == 0:
        errors_here = np.zeros( (nExp, 2, len(ss), len(ranks) ) )
        if flag_p and 'rL' + str(rotLevel) in data[test][p_string].keys():
            flag = True
    comm.bcast(flag, root = 0)
    if flag:
        print("Already done this experiment with p = ", size, " and rotLevel = ", rotLevel)
        break
    for i_exp in range(nExp):
        for i_ranks in range(len(ranks)):
            for i_ss in range(len(ss)):
                if rank == 0:
                    print("\nNystrom for l = ", ls[i_ranks], " s = ", ss[i_ss], " and rotLevel = ", rotLevel, " for experiment = ", i_exp)
                comm.Barrier()
                memorized_decompositions = run_nystrom(A, ls[i_ranks], k = [ ranks[i_ranks] ], s = ss[i_ss], 
                                                        sketching = 'bhlsh', test_mode = True,
                                                        rotLevel = rotLevel,
                                                        seedLocal = random.randint(1, 500000), 
                                                        seedGlobal = random.randint(1, 500000),
                                                        memorized_decompositions = mem_dec)
                if rank == 0:
                    errors_here[i_exp, 0, i_ss, i_ranks] = memorized_decompositions["A_rank_k_spectral_error"]
                    errors_here[i_exp, 1, i_ss, i_ranks] = memorized_decompositions["A_rank_k_nuclear_error"]
                    # svd_errors[0, :] = memorized_decompositions["A_best_rank_k_spectral_error"]
                    # svd_errors[1, :] = memorized_decompositions["A_best_rank_k_nuclear_error"]
    if rank == 0:
        # JSON friedly format
        data[test][p_string ]['rL' + str(rotLevel) ] = errors_here.tolist()
        if 'svd_errors' not in data[test].keys():
            # Means that we don't have the best k rank approximation saved, we save it
            data[test]['svd_errors'] = svd_errors.tolist()
                

if rank == 0:
    # Save the json file
    with open(fName, 'w') as f:
        json.dump(data, f)
    f.close()

MPI.Finalize()
