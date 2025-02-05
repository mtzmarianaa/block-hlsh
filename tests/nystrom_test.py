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
import matplotlib.pyplot as plt
import time
from numpy.linalg import norm, cond, svd
from src.block_hlsh.nystrom import rand_nystrom_svdTesting
from scripts.gen_artif import createTestMatrix
import ray
import pickle
import os
import json
from src.block_hlsh.hlsh import *
from scripts.gen_mnist import createMNISTMatrix

plt.ion()
ray.init()

matrixName = os.environ["BSRHT_MATRIX_FILE"]
ns = json.loads(os.environ["NS"])
ps = json.loads(os.environ["PS"])
ranks = json.loads(os.environ["RANKS"])
l = json.loads(os.environ["L"])
s = json.loads(os.environ["S"])
ss = json.loads(os.environ["SS"])
lenS = len(ns)
lenps = len(ps)
nRanks = len(ranks)

from os import cpu_count
availableCPUs = cpu_count()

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


# ''''
# Part 1: Vary the size of the matrix to sketch. Here more than the accuracy we want
# to test how fast our method is. Things we need to save to disc so we can plot them later

#    - nyErr_n : Nystrom relative errors
#    - times : time taken to build the Nystrom approximation
#    - nyCond_n : condition number of the Nystrom approximation
#    - condA : condition number of A

# '''
# times = np.empty((lenS, lenps))
# nyErr_n = np.empty((lenS, lenps, nRanks))
# nyCond_n = np.empty((lenS, lenps, nRanks))
# condA = np.empty((lenS,))

# for i in range(lenS):
#     n = ns[i]
#     A = generator(n, name = name)
#     condA[i] = cond(A)
#     normA = norm(A, 'fro')
#     print("Test matrix generated of size ", A.shape)
#     for j in range(lenps):
#         t0 = time.perf_counter()
#         Q, U_t, Sigma = rand_nystrom_svdTesting(A, l, p = ps[j], s = 10)
#         t1 = time.perf_counter()
#         print("Time taken for full Nystrom with " + str(ps[j]) + " processors: ", t1-t0)
#         times[i, j] = t1-t0
#         # Then we make the rank-k approximation
#         for k in range(nRanks):
#             r = min(ranks[k], Sigma.shape[0])
#             U = Q@U_t[:, 0:r]
#             Sigmak = Sigma[0:r, 0:r]
#             A_nys = U@Sigmak@(U.T)
#             nyErr_n[i, j, k] = norm(A - A_nys, 'fro')/normA
#             nyCond_n[i, j, k] = cond(A_nys)
#         print("Nystrom errors: ", nyErr_n[:, j, k])


# results_n = [times, nyErr_n, nyCond_n, condA]
# file = open("./results.pkl", "wb")
# pickle.dump(results_n, file)
# file.close()





# ''''
# Part 2: Vary the size of the sketching size l. Things we need to save to disc so we can plot
# later:

#    - nyErr_n : Nystrom relative errors
#    - times : time taken to build the Nystrom approximation
#    - nyCond_n : condition number of the Nystrom approximation
#    - condA : condition number of A

# '''
# n = json.loads(os.environ["N"])
# ls = json.loads(os.environ["LS"])
# lenLs = len(ls)
# times = np.empty((lenLs, lenps))
# nyErr_n = np.empty((lenLs, lenps, nRanks))
# nyCond_n = np.empty((lenLs, lenps, nRanks))
# svdErr_n = np.empty((nRanks,))

# A = generator(n, name)
# UA, SA, VA = svd(A) # To get the best possible rank k approximation
# normA = norm(A, 'fro')
# print("Test matrix generated of size ", A.shape)

# # Exact svd errors
# for k in range(nRanks):
#     r = ranks[k]
#     Ak_exact = UA[:,0:r]@np.diag(SA[0:r])@VA[0:r, :]
#     svdErr_n[k] = norm(Ak_exact - A)/normA

# print("Errors from exact svd: \n", svdErr_n)

# for i in range(lenLs):
#     l = ls[i]
#     for j in range(lenps):
#         t0 = time.perf_counter()
#         Omega = c_hrht(np.eye(A.shape[0], A.shape[1]), l = l, p = ps[j], s = s, seedLocal = 166297, seedGlobal = 257)
#         Q, U_t, Sigma = rand_nystrom_svdTesting(A, l, p = ps[j], s = 10, name=Omega)
#         t1 = time.perf_counter()
#         print("Time taken for full Nystrom with " + str(ps[j]) + " processors: ", t1-t0)
#         times[i, j] = t1-t0
#         # Then we make the rank-k approximation
#         for k in range(nRanks):
#             r = min(ranks[k], Sigma.shape[0])
#             U = Q@U_t[:, 0:r]
#             Sigmak = Sigma[0:r, 0:r]
#             A_nys = U@Sigmak@(U.T)
#             nyErr_n[i, j, k] = norm(A - A_nys, 'fro')/normA
#             nyCond_n[i, j, k] = cond(A_nys)
#         print("Nystrom errors: ", nyErr_n[i, j, :])


# results_n = [times, nyErr_n, nyCond_n, svdErr_n]
# file = open("./results.pkl", "wb")
# pickle.dump(results_n, file)
# file.close()





''''
Part 3: Vary the number of non zero entries s. Things we need to save to disc so we can plot
later:

   - nyErr_n : Nystrom relative errors
   - times : time taken to build the Nystrom approximation
   - nyCond_n : condition number of the Nystrom approximation
   - condA : condition number of A

'''
n = json.loads(os.environ["N"])
l = json.loads(os.environ["L"])
ss = json.loads(os.environ["SS"])
lenSS = len(ss)
times = np.empty((lenSS, lenps))
nyErr_n = np.empty((lenSS, lenps, nRanks))
nyCond_n = np.empty((lenSS, lenps, nRanks))
svdErr_n = np.empty((nRanks,))

A = generator(n, name)
UA, SA, VA = svd(A) # To get the best possible rank k approximation
normA = norm(A, 'fro')
print("Test matrix generated of size ", A.shape)

# Exact svd errors
for k in range(nRanks):
    r = ranks[k]
    Ak_exact = UA[:,0:r]@np.diag(SA[0:r])@VA[0:r, :]
    svdErr_n[k] = norm(Ak_exact - A)/normA

print("Errors from exact svd: \n", svdErr_n)

for i in range(lenSS):
    s = ss[i]
    for j in range(lenps):
        t0 = time.perf_counter()
        Omega = c_hrht(np.eye(A.shape[0], A.shape[1]), l = l, p = ps[j], s = s, seedLocal = 166297, seedGlobal = 257)
        Q, U_t, Sigma = rand_nystrom_svdTesting(A, l, p = ps[j], s = 10, name=Omega)
        t1 = time.perf_counter()
        print("Time taken for full Nystrom with " + str(ps[j]) + " processors: ", t1-t0)
        times[i, j] = t1-t0
        # Then we make the rank-k approximation
        for k in range(nRanks):
            r = min(ranks[k], Sigma.shape[0])
            U = Q@U_t[:, 0:r]
            Sigmak = Sigma[0:r, 0:r]
            A_nys = U@Sigmak@(U.T)
            nyErr_n[i, j, k] = norm(A - A_nys, 'fro')/normA
            nyCond_n[i, j, k] = cond(A_nys)
        print("Nystrom errors: ", nyErr_n[i, j, :])


results_n = [times, nyErr_n, nyCond_n, svdErr_n]
file = open("./results_mnist_s.pkl", "wb")
pickle.dump(results_n, file)
file.close()




