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
import time
from numpy.linalg import norm, cond, svd
from tests.createTestMatrices import createTestMatrices
import os
import json
from src.block_hlsh.hlsh import *
from mpi4py import MPI
from src.block_hlsh.nystrom import *



comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
m, n = (2**11)*4, (2**11)*4
r = m//size
l = n//8
s = 50
nExp = 10 # Number experiments to do per random matrix, each time we generate a new random matrix (different seed)
tests = [2]
nTests = len(tests)
tNorm = 'fro'

listMat, listDes = nTests*[0], nTests*[0]
I = None
if rank == 0:
    listMat, listDes = createTestMatrices(m,n, tests, mode = "gen")
    normA = norm(listMat[0], tNorm)

comm.Barrier()

#################
### Initialize what we're going to save to plot later
if rank == 0:
    dataNystrom = {}
    dataNystrom["Matrix name"] = "YPMSD"
    _, SA, _ = svd(listMat[0], full_matrices=False)
    dataNystrom["SA"] = SA
    dataNystrom[str(size)] = {}


for k in range(nExp):
    A = listMat[0]
    r = int(m/size)
    # Asketch = c_hrht(A, m, n, l, comm, s, seedGlobal = 257 + k, seedLocal = 166297 + 2*k)
    # AsketchRight = c_hrht(A, m, n, l, comm, s, seedGlobal = 257 + k, seedLocal = 166297 + 2*k, side = "right")
    # H_hat = c_randHadamard(np.eye(m), m, n, comm, seedLocal = 166297 + 2*k)
    start = time.time()
    Q, U_t, Sigma = rand_nystrom_svdTesting(A = A, m = m, n = n, l = l, comm = comm, 
                                            s = s, seedLocal = 166297 + 2*k)
    end = time.time()
    if rank == 0:
        U = Q@U_t
        print("Error rand Nystrom full: ", norm(A - U@Sigma@(U.T), tNorm )/normA )
        print("Time taken: ", end - start)
        for i in range(10):
            Uk = Q@U_t[:, 0:(i+1)*50]
            Sigma_k = Sigma[0:(i+1)*50, 0:(i+1)*50]
            print("Error rank " + str((i+1)*20), norm(A - Uk@Sigma_k@(Uk.T), tNorm )/normA  )
    comm.Barrier()
    