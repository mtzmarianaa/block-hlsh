# Testing the MPI4PY implementation of the block hlsh
# and block lsh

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
    ns = json.loads(os.environ["NS"])
    ps = json.loads(os.environ["PS"])
    ranks = json.loads(os.environ["RANKS"])
    l = json.loads(os.environ["L"])
    ls = json.loads(os.environ["LS"])
    s = json.loads(os.environ["S"])
    ss = json.loads(os.environ["SS"])
    n = json.loads(os.environ["N"])
    lenLS = len(ls)
    lenps = len(ps)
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
    nyErr_l = np.empty((lenLS, nRanks))
    times = np.empty((lenLS, nRanks))
    svdErr_l = np.empty((nRanks,))
    normA = norm(A, 'fro')
    UA, SA, VA = svd(A)
else:
    A = None
    m, n = 0, 0
    At = None
    ls = json.loads(os.environ["LS"])
    lenLS = len(ls)
    ranks = json.loads(os.environ["RANKS"])
    nRanks = len(ranks)

comm.Barrier()

for j in range(nRanks):
    k = ranks[j]
    if rank == 0:
        A_svd = UA[:, 0:k]@np.diag(SA[0:k])@VA[0:k, :]
        svdErr_l[j] = norm(A - A_svd, 'fro')/normA
        print("Error exact svd k = ", k, " :", svdErr_l[j])
    for i in range(lenLS):
        l = ls[i]
        t0 = time.perf_counter()
        U_nys, Sigma_nys = rand_nystrom_svd(A = A, k = k, l = l, comm = comm, s = s)
        t1 = time.perf_counter()
        comm.Barrier()
        if rank == 0:
            times[i,j] = t1 - t0
            A_nys = U_nys@np.diag(Sigma_nys)@U_nys.T
            nyErr_l[i,j] = norm(A - A_nys, 'fro')/normA
            print("    Error l = ", l, " k = ", k, " :", nyErr_l[i,j])

if rank == 0:
    # We save the results
    results_l = [times, nyErr_l, svdErr_l]
    file = open("./results_mnist_l.pkl", "wb")
    pickle.dump(results_l, file)
    file.close()
