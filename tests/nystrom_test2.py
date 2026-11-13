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
from src.block_hlsh.hlsh import RKW_FACTORS, rkw_nRounds, rkw_tag
from mpi4py import MPI
from src.block_hlsh.utils import blockPrint, runFile


fName = runFile("./data/Nystrom/nystrom_polynomial_13_bd_loc.json")
test = '1'
verbose = True
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
n = 2**12 # Size of the matrix to test, 2^13 = 8192
ls = [2**8, 2**9, 2**10]
ss = [1, 2]
ranks = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
compute_gaussian = False
nExp = 5 # Number experiments to do per random matrix, each time we generate a new random matrix (different seed)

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
            data['ls'] = list(set(data['ls'] + ls))
            data['ss'] = list(set(data['ss'] + ss))
            data['ranks'] = list(set(data['ranks'] + ranks))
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
        data[test] = {}


if rank == 0:
    # 1D-rkw factors (also added to files written before 1D-rkw existed)
    if data.setdefault('rkw_factors', RKW_FACTORS) != RKW_FACTORS:
        raise ValueError("Saved 1D-rkw results use factors " + str(data['rkw_factors']) + ", not " + str(RKW_FACTORS))


A = np.zeros((n, n))
desc = ''
if rank == 0:
    A, desc = create_A14(n, n, procs = 2, p = 1.5) # Generate the rbf transformed MNIST data set
    data[test]['description'] = desc
    print("Starting with Gaussian Nystrom")

# Start with Gaussian, set compute_gaussian to false if not needed or already calculated
if compute_gaussian:
    if rank == 0:
        svd_errors = np.zeros((2, len(ls), len(ss), len(ranks) ))
        gaussian_errors = np.zeros( (nExp, 2, len(ls), len(ss), len(ranks) ) )
    for i2 in range(len(ls)):
        for i3 in range(len(ss)):
            for i1 in range(nExp):
                comm.Barrier()
                memorized_decompositions = run_nystrom( A, ls[i2], k = ranks,
                s = ss[i3], sketching = 'gaussian', test_mode = True )
                if rank == 0:
                    gaussian_errors[i1, 0, i2, i3, :] = memorized_decompositions["A_rank_k_spectral_error"]
                    gaussian_errors[i1, 1, i2, i3, :] = memorized_decompositions["A_rank_k_frobenius_error"]
            # Only set the deterministic errors once
            if rank == 0:
                svd_errors[0, i2, i3, :] = memorized_decompositions["A_best_rank_k_spectral_error"]
                svd_errors[1, i2, i3, :] = memorized_decompositions["A_best_rank_k_frobenius_error"]
    if rank == 0:
        # JSON friendly format
        data[test]['svd_errors'] = svd_errors.tolist()
        data[test]['gaussian'] = gaussian_errors.tolist()

##### NOW WITH THE BLOCK STRUCTURES
if rank == 0 and not flag_p:
    print("Finished with Gaussian Nystrom, starting with BD Nystrom")
    data[test][p_string] = {}

comm.Barrier()

flag = False

if rank == 0:
    errors_here = np.zeros( (nExp, 2, len(ls), len(ss), len(ranks) ) )
    if flag_p and 'bd-hrht' in data[test][p_string].keys():
        flag = True
flag = comm.bcast(flag, root = 0)
if flag:
    if rank == 0:
        print("Already done this experiment with p = ", size)
else:
    for i1 in range(nExp):
        for i2 in range(len(ls)):
            for i3 in range(len(ss)):
                if rank == 0:
                    print("\nNystrom for l = ", ls[i2], " s = ", ss[i3], " for experiment = ", i1)
                comm.Barrier()
                memorized_decompositions = run_nystrom(A, ls[i2], k = ranks, s = ss[i3], 
                                                        sketching = 'bd-hrht', test_mode = True,
                                                        seedLocal = (ls[i2] + ss[i3] + i1 + 1)*166297, 
                                                        seedGlobal = (ls[i2] + ss[i3] + i1 + 3)*257)
                if rank == 0:
                    errors_here[i1, 0, i2, i3, :] = memorized_decompositions["A_rank_k_spectral_error"]
                    errors_here[i1, 1, i2, i3, :] = memorized_decompositions["A_rank_k_frobenius_error"]
    if rank == 0:
        # JSON friedly format
        data[test][p_string]['bd-hrht'] = errors_here.tolist()
        if 'svd_errors' not in data[test].keys():
            # Means that we don't have the best k rank approximation saved, we save it
            svd_errors = np.zeros( (2, len(ranks) ) )
            svd_errors[0, :] = memorized_decompositions["A_best_rank_k_spectral_error"]
            svd_errors[1, :] = memorized_decompositions["A_best_rank_k_frobenius_error"]
            data[test]['svd_errors'] = svd_errors.tolist()
                

##### 1D-RKW
# nRounds = factor * r * log(r) for factor in RKW_FACTORS, r = n / size (both Nystrom
# sketches, A*Omega' and Omega*C, contract the n rows of A)

comm.Barrier()

nRoundsList = rkw_nRounds(n // size) # Same order as RKW_FACTORS
mem_dec_rkw = {} # Keeps the SVD of A between calls
flag = False
if rank == 0:
    data[test][p_string]['nRounds'] = nRoundsList
    if flag_p and all(rkw_tag(f) in data[test][p_string].keys() for f in RKW_FACTORS):
        flag = True
flag = comm.bcast(flag, root = 0)
if flag:
    if rank == 0:
        print("Already done the 1D-rkw experiments with p = ", size)
else:
    for i_f in range(len(RKW_FACTORS)):
        nRounds = nRoundsList[i_f]
        if rank == 0:
            errors_here = np.zeros( (nExp, 2, len(ls), len(ss), len(ranks) ) )
        for i1 in range(nExp):
            for i2 in range(len(ls)):
                for i3 in range(len(ss)):
                    if rank == 0:
                        print("\nNystrom 1D-rkw for l = ", ls[i2], " s = ", ss[i3], " nRounds = ", nRounds, " for experiment = ", i1)
                    comm.Barrier()
                    memorized_decompositions = run_nystrom(A, ls[i2], k = ranks, s = ss[i3], 
                                                            sketching = 'rkw', nRounds = nRounds, test_mode = True,
                                                            seedLocal = (ls[i2] + ss[i3] + i1 + 1)*166297, 
                                                            seedGlobal = (ls[i2] + ss[i3] + i1 + 3)*257,
                                                            memorized_decompositions = mem_dec_rkw)
                    if rank == 0:
                        errors_here[i1, 0, i2, i3, :] = memorized_decompositions["A_rank_k_spectral_error"]
                        errors_here[i1, 1, i2, i3, :] = memorized_decompositions["A_rank_k_frobenius_error"]
        if rank == 0:
            # JSON friedly format
            data[test][p_string][rkw_tag(RKW_FACTORS[i_f])] = errors_here.tolist()


if rank == 0:
    # Save the json file
    with open(fName, 'w') as f:
        json.dump(data, f)
    f.close()

MPI.Finalize()