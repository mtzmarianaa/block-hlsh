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
from numpy.linalg import norm
from tests.createTestMatrices import createTestMatrices
import os
import json
from src.block_hlsh.hlsh import *
from mpi4py import MPI
from src.block_hlsh.nystrom import *
from src.block_hlsh.utils import blockPrint


outName = "Nystrom_YPMSD_7**10_8192"
verbose = True
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
m, n = (2**11)*4, (2**11)*4
r = m//size
l = n//8
ls = [n//64, n//32, n//16, n//8]
s = 20
nExp = 5 # Number experiments to do per random matrix, each time we generate a new random matrix (different seed)
tests = [2]
nTests = len(tests)
tNorm = 2

if not verbose:
    blockPrint()

listMat, listDes = nTests*[0], nTests*[0]
I = None
if rank == 0:
    listMat, listDes = createTestMatrices(m,n, tests, mode = "gen")
    normA = norm(listMat[0], tNorm)

comm.Barrier()

#################
### Initialize what we're going to save to plot later
if rank == 0:
    dataNystromHere = {}
    dataNystromHere["ls"] = ls
    times = np.empty((nExp, ))
    totalTime = 0


#####################################
####### TEST 1: For each l, increase the approximation rank, run this nExp times
#######         in this case s is fixed

for li in range(len(ls)):
    l = ls[li]
    print("\nl = ", l)
    timeThisL = 0
    if rank == 0:
        dataNystromHere[str(l)] = {}
        ranks = 50*np.arange(1, l//50+1)
        dataNystromHere[str(l)]["Ranks"] = ranks.tolist()
        ErrorsApproxRanks = np.empty((nExp, l//50))
        condThisL = np.empty((nExp, l//50))
    for k in range(nExp):
        A = listMat[0]
        r = int(m/size)
        start = time.time()
        Q, U_t, Sigma = rand_nystrom_svdTesting(A = A, m = m, n = n, l = l, comm = comm, 
                                                s = s, seedLocal = 166297 + 2*k)
        end = time.time()
        if rank == 0:
            U = Q@U_t
            print("Error rand Nystrom full: ", norm(A - U@Sigma@(U.T), tNorm )/normA )
            print("Time taken: ", end - start)
            timeThisL += end - start
            for i in range(l//50):
                Uk = Q@U_t[:, 0:(i+1)*50]
                Sigma_k = Sigma[0:(i+1)*50, 0:(i+1)*50]
                ErrR = norm(A - Uk@Sigma_k@(Uk.T), tNorm )/normA
                ErrorsApproxRanks[k, i] = ErrR
                condThisL[k, i] = Sigma_k[0,0]/Sigma_k[-1,-1]
                print("Error rank " + str((i+1)*50), ErrR  )
        comm.Barrier()
    # Save into the directory
    if rank == 0:
        dataNystromHere[str(l)]["Average time"] = timeThisL/nExp
        dataNystromHere[str(l)]["Errors Approx Ranks"] = ErrorsApproxRanks.tolist()
        dataNystromHere[str(l)]["Average condition"] = np.mean(condThisL, axis = 0).tolist()


#####################################
#####################################
#####################################
##### SAVE TO DISC

if rank == 0:
    # See if we have run this experiment but with different processors
    filePathOut = "./data/Nystrom/" + outName + ".json"
    if os.path.isfile(filePathOut):
        with open(filePathOut, 'r') as f:
            dataNystrom = json.load(f)
        f.close()
        if str(size) in dataNystrom:
            del dataNystrom[str(size)] # Delete the past experiment ran with this amount of procs
    else:
        # We have not run this experiment with this many processors
        dataNystrom = {}
        dataNystrom["Matrix name"] = "YPMSD"
        dataNystrom["tNorm"] = tNorm
    dataNystrom[str(size)] = dataNystromHere #Put
    with open(filePathOut, 'w') as f:
        json.dump(dataNystrom, f, indent = 4)
    f.close()
