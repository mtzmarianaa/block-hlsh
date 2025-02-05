# Testing the MPI4PY changing s (number of non zero elements per column)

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
import matplotlib.pyplot as plt
import time
from numpy.linalg import norm, svd
import pickle
from scripts.gen_artif import createTestMatrix
import os
from src.block_hlsh.nystrom import *
from src.block_hlsh.hlsh import *
from scripts.gen_mnist import createMNISTMatrix
import json
from mpi4py import MPI
from src.block_hlsh.utils import *


plt.ion()

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

if rank == 0:
    matrixName = os.environ["BSRHT_MATRIX_FILE"]
    ranks = json.loads(os.environ["RANKS"])
    l = json.loads(os.environ["L"])
    ss = json.loads(os.environ["SS"])
    n = json.loads(os.environ["N"])
    nexp = json.loads(os.environ["NEXP"])
    nRanks = len(ranks)
    lenSS = len(ss)

    matrixName = matrixName.lower()
    if matrixName == 'exponential decay noisy':
        generator = createTestMatrix
        name = 'exp decay noisy'
    elif matrixName == 'exponential decay':
        generator = createTestMatrix
        name = 'exp decay'
    elif matrixName == 'polynomial decay noisy':
        generator = createTestMatrix
        name = 'poly decay noisy'
    elif matrixName == 'polynomial decay':
        generator = createTestMatrix
        name = 'poly decay'
    elif matrixName == 'mnist':
        generator = createMNISTMatrix
        name = 'mnist'

    A = generator(n, name)
    m, n = A.shape
    nyErr_s = np.empty((lenSS, nexp, nRanks))
    times = np.empty((lenSS, nexp, nRanks))
    svdErr_s = np.empty((nRanks,))
    normA = norm(A, 'fro')
    UA, SA, VA = svd(A)
else:
    A = None
    m, n = 0, 0
    At = None
    l = json.loads(os.environ["L"])
    ss = json.loads(os.environ["SS"])
    ranks = json.loads(os.environ["RANKS"])
    nexp = json.loads(os.environ["NEXP"])
    lenSS = len(ss)
    nRanks = len(ranks)

comm.Barrier()

for j in range(nRanks):
    k = ranks[j]
    if rank == 0:
        A_svd = UA[:, 0:k]@np.diag(SA[0:k])@VA[0:k, :]
        svdErr_s[j] = norm(A - A_svd, 'fro')/normA
        print("Error exact svd k = ", k, " :", svdErr_s[j])
    for w in range(nexp):
        for i in range(lenSS):
            s = ss[i]
            t0 = time.perf_counter()
            U_nys, Sigma_nys = rand_nystrom_svd(A = A, k = k, l = l, comm = comm, s = s, 
                                                seedGlobal = w*15, seedLocal = w*257)
            t1 = time.perf_counter()
            comm.Barrier()
            if rank == 0:
                times[i,w,j] = t1 - t0
                A_nys = U_nys@np.diag(Sigma_nys)@U_nys.T
                nyErr_s[i,w,j] = norm(A - A_nys, 'fro')/normA
                #print("    Error l = ", l, " k = ", k, " s = ", s, " :", nyErr_s[i,w,j])

if rank == 0:
    # We save the results
    results_s = [times, nyErr_s, svdErr_s]
    file = open("./results_mnist_s.pkl", "wb")
    pickle.dump(results_s, file)
    file.close()