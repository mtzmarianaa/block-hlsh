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
import copy
from numpy.linalg import svd, eigh, qr, norm
from src.block_hlsh.lsh_blocks import *
import matplotlib.pyplot as plt
from src.block_hlsh.sampling import *
from src.block_hlsh.utils import wesAndersonColors
import pdb

# n = 2**13 # Size of the matrix to test, 2^13 = 8192
# ls = [2**10]
n = 2**5
ls = [2**3]
ss = [1]
# ranks = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
ranks = [2]
rotLevels = [0, 100, 200] # Rotation levels to consider
cWA = wesAndersonColors() # Wes Anderson color pallete
colsRotLevs = [ cWA[0], cWA[2], cWA[4], cWA[6], cWA[10], cWA[11] ] # Warms
colG = cWA[20] # Blue

# A_rot0, desc = create_A14(n, n, procs = 2, r = 2**9, p = 1.5)
# A_rot10, _ = create_A14(n, n, procs = 2, r = 2**9, p = 1.5)
# A_rot20, _ = create_A14(n, n, procs = 2, r = 2**9, p = 1.5)
# A_rot50, _ = create_A14(n, n, procs = 2, r = 2**9, p = 1.5)
# A_rot100, _ = create_A14(n, n, procs = 2, r = 2**9, p = 1.5)
# A_rot200, _ = create_A14(n, n, procs = 2, r = 2**9, p = 1.5)
# A_rot1000, _ = create_A14(n, n, procs = 2, r = 2**9, p = 1.5)
A_rot0, desc = np.eye(n), 'Identity'
A_rot10, _ = np.eye(n), 'Identity'
A_rot20, _ = np.eye(n), 'Identity'
A_rot50, _ = np.eye(n), 'Identity'
A_rot100, _ = np.eye(n), 'Identity'
A_rot200, _ = np.eye(n), 'Identity'
A_rot1000, _ = np.eye(n), 'Identity'

SA = np.sort( np.diag(A_rot0) )[::-1]  # Singular values of the original matrix

# For sanity check purpuses we compare with Gaussian
np.random.seed(166297)
G = (1/sqrt(ls[0]))*np.random.normal(size = (ls[0], n))

for k in range(10//2):
    A_rot10 = mixRows(A_rot10, seedLocal = 166297 + 10 + k)
    A_rot10 = randGivens(A_rot10, seedLocal = 166297 + 10 + k)

for k in range(20//2):
    A_rot20 = mixRows(A_rot20, seedLocal = 166297 + 10 + k)
    A_rot20 = randGivens(A_rot20, seedLocal = 166297 + 10 + k)

for k in range(50//2):
    A_rot50 = mixRows(A_rot50, seedLocal = 166297 + 10 + k)
    A_rot50 = randGivens(A_rot50, seedLocal = 166297 + 10 + k)

for k in range(100//2):
    A_rot100 = mixRows(A_rot100, seedLocal = 166297 + 10 + k)
    A_rot100 = randGivens(A_rot100, seedLocal = 166297 + 10 + k)

for k in range(100//2):
    A_rot200 = mixRows(A_rot200, seedLocal = 166297 + 10 + k)
    A_rot200 = randGivens(A_rot200, seedLocal = 166297 + 10 + k)

for k in range(1000//2):
    A_rot1000 = mixRows(A_rot1000, seedLocal = 166297 + 10 + k)
    A_rot1000 = randGivens(A_rot1000, seedLocal = 166297 + 10 + k)

# plt.figure()
# plt.imshow(A_rot0)

# plt.figure()
# plt.imshow(A_rot10)

# plt.figure()
# plt.imshow(A_rot20)

# plt.figure()
# plt.imshow(A_rot50)

# plt.figure() 
# plt.imshow(A_rot100)

# plt.figure()
# plt.imshow(A_rot200)

# plt.figure() 
# plt.imshow(A_rot1000)

# # plt.show()

# s_rot0 = svd(A_rot0, compute_uv = False)
# s_rot10 = svd(A_rot10, compute_uv = False)
# s_rot20 = svd(A_rot20, compute_uv = False)
# s_rot50 = svd(A_rot50, compute_uv = False)
# s_rot100 = svd(A_rot100, compute_uv = False)
# s_rot200 = svd(A_rot200, compute_uv = False)
# s_rot1000 = svd(A_rot1000, compute_uv = False)

# plt.figure()
# plt.plot( range(n), s_rot0, label = 'rot0')
# plt.plot( range(n), s_rot10, label = 'rot10')
# plt.plot( range(n), s_rot20, label = 'rot20')
# plt.plot( range(n), s_rot50, label = 'rot50')
# plt.plot( range(n), s_rot100, label = 'rot100')
# plt.plot( range(n), s_rot200, label = 'rot200')
# plt.plot( range(n), s_rot1000, label = 'rot1000')
# plt.show()

# Lets have the same sampling matrix for all
# S = s_hashing(l = ls[0], r = n//2, s = 2, seedGlobal = 257)
S = np.eye(ls[0], n//2)

C_G = (G@A_rot0.T).T  # Gaussian Nystrom approximation

A_rot0_0 = A_rot0[0:n//2, :]
locH_0 = randHadamard(A_rot0_0, seedLocal = 166297 + 0, rotLevel = 0)
A_rot0_1 = A_rot0[n//2:, :]
locH_1 = randHadamard(A_rot0_1, seedLocal = 166297 + 1, rotLevel = 0)
A_had = locH_0 + locH_1
C_0 = (S@A_had).T

A_rot10_0 = A_rot10[0:n//2, :]
locH_0 = randHadamard(A_rot10_0, seedLocal = 166297 + 0, rotLevel = 10//2)
A_rot10_1 = A_rot10[n//2:, :]
locH_1 = randHadamard(A_rot10_1, seedLocal = 166297 + 1, rotLevel = 10//2)
A_had = locH_0 + locH_1
C_10 = (S@A_had).T

A_rot20_0 = A_rot20[0:n//2, :]
locH_0 = randHadamard(A_rot20_0, seedLocal = 166297 + 0, rotLevel = 20//2)
A_rot20_1 = A_rot20[n//2:, :]
locH_1 = randHadamard(A_rot20_1, seedLocal = 166297 + 1, rotLevel = 20//2)
A_had = locH_0 + locH_1
C_20 = (S@A_had).T


A_rot50_0 = A_rot50[0:n//2, :]
locH_0 = randHadamard(A_rot50_0, seedLocal = 166297 + 0, rotLevel = 50//2)
A_rot50_1 = A_rot50[n//2:, :]
locH_1 = randHadamard(A_rot50_1, seedLocal = 166297 + 1, rotLevel = 50//2)
A_had = locH_0 + locH_1
C_50 = (S@A_had).T


A_rot100_0 = A_rot100[0:n//2, :]
locH_0 = randHadamard(A_rot100_0, seedLocal = 166297 + 0, rotLevel = 100//2)
A_rot100_1 = A_rot100[n//2:, :]
locH_1 = randHadamard(A_rot100_1, seedLocal = 166297 + 1, rotLevel = 100//2)
A_had = locH_0 + locH_1
C_100 = (S@A_had).T


A_rot200_0 = A_rot200[0:n//2, :]
locH_0 = randHadamard(A_rot200_0, seedLocal = 166297 + 0, rotLevel = 200//2)
A_rot200_1 = A_rot200[n//2:, :]
locH_1 = randHadamard(A_rot200_1, seedLocal = 166297 + 1, rotLevel = 200//2)
A_had = locH_0 + locH_1
C_200 = (S@A_had).T


A_rot1000_0 = A_rot1000[0:n//2, :]
locH_0 = randHadamard(A_rot1000_0, seedLocal = 166297 + 0, rotLevel = 1000//2)
A_rot1000_1 = A_rot1000[n//2:, :]
locH_1 = randHadamard(A_rot1000_1, seedLocal = 166297 + 1, rotLevel = 1000//2)
A_had = locH_0 + locH_1
C_1000 = (S@A_had).T

# # Check the singular values of the C's
# s_rotC0 = svd(C_0, compute_uv = False)
# s_rotC10 = svd(C_10, compute_uv = False)
# s_rotC20 = svd(C_20, compute_uv = False)
# s_rotC50 = svd(C_50, compute_uv = False)
# s_rotC100 = svd(C_100, compute_uv = False)
# s_rotC200 = svd(C_200, compute_uv = False)
# s_rotC1000 = svd(C_1000, compute_uv = False)

# plt.figure()
# plt.plot( range(n//4), s_rotC0, label = 'rot0')
# plt.plot( range(n//4), s_rotC10, label = 'rot10')
# plt.plot( range(n//4), s_rotC20, label = 'rot20')
# plt.plot( range(n//4), s_rotC50, label = 'rot50')
# plt.plot( range(n//4), s_rotC100, label = 'rot100')
# plt.plot( range(n//4), s_rotC200, label = 'rot200')
# plt.plot( range(n//4), s_rotC1000, label = 'rot1000')
# plt.legend()
# plt.yscale('log')
# # plt.show()


# We get B
C_rot0 = copy.deepcopy(C_0)
C_rot10 = copy.deepcopy(C_10)
C_rot20 = copy.deepcopy(C_20)
C_rot50 = copy.deepcopy(C_50)
C_rot100 = copy.deepcopy(C_100)
C_rot200 = copy.deepcopy(C_200)
C_rot1000 = copy.deepcopy(C_1000)

for k in range(10//2):
    C_rot10 = mixRows(C_rot10, seedLocal = 166297 + 10 + k)
    C_rot10 = randGivens(C_rot10, seedLocal = 166297 + 10 + k)

for k in range(20//2):
    C_rot20 = mixRows(C_rot20, seedLocal = 166297 + 10 + k)
    C_rot20 = randGivens(C_rot20, seedLocal = 166297 + 10 + k)

for k in range(50//2):
    C_rot20 = mixRows(C_rot20, seedLocal = 166297 + 10 + k)
    C_rot20 = randGivens(C_rot20, seedLocal = 166297 + 10 + k)

for k in range(100//2):
    C_rot100 = mixRows(C_rot100, seedLocal = 166297 + 10 + k)
    C_rot100 = randGivens(C_rot100, seedLocal = 166297 + 10 + k)

for k in range(100//2):
    C_200 = mixRows(C_200, seedLocal = 166297 + 10 + k)
    C_200 = randGivens(C_200, seedLocal = 166297 + 10 + k)

for k in range(1000//2):
    C_rot1000 = mixRows(C_rot1000, seedLocal = 166297 + 10 + k)
    C_rot1000 = randGivens(C_rot1000, seedLocal = 166297 + 10 + k)

B_G = G@C_G

C_rot0_0 = C_rot0[0:n//2, :]
locH_0 = randHadamard(C_rot0_0, seedLocal = 166297 + 0, rotLevel = 0)
C_rot0_1 = C_rot0[n//2:, :]
locH_1 = randHadamard(C_rot0_1, seedLocal = 166297 + 1, rotLevel = 0)
C_had = locH_0 + locH_1
B_0 = S@C_had

C_rot10_0 = C_rot10[0:n//2, :]
locH_0 = randHadamard(C_rot10_0, seedLocal = 166297 + 0, rotLevel = 10//2)
C_rot10_1 = C_rot10[n//2:, :]
locH_1 = randHadamard(C_rot10_1, seedLocal = 166297 + 1, rotLevel = 10//2)
C_had = locH_0 + locH_1
B_10 = S@C_had

C_rot20_0 = C_rot20[0:n//2, :]
locH_0 = randHadamard(C_rot20_0, seedLocal = 166297 + 0, rotLevel = 20//2)
C_rot20_1 = C_rot20[n//2:, :]
locH_1 = randHadamard(C_rot20_1, seedLocal = 166297 + 1, rotLevel = 20//2)
C_had = locH_0 + locH_1
B_20 = S@C_had

C_rot50_0 = C_rot50[0:n//2, :]
locH_0 = randHadamard(C_rot50_0, seedLocal = 166297 + 0, rotLevel = 50//2)
C_rot50_1 = C_rot50[n//2:, :]
locH_1 = randHadamard(C_rot50_1, seedLocal = 166297 + 1, rotLevel = 50//2)
C_had = locH_0 + locH_1
B_50 = S@C_had

C_rot100_0 = C_rot100[0:n//2, :]
locH_0 = randHadamard(C_rot100_0, seedLocal = 166297 + 0, rotLevel = 100//2)
C_rot100_1 = C_rot100[n//2:, :]
locH_1 = randHadamard(C_rot100_1, seedLocal = 166297 + 1, rotLevel = 100//2)
C_had = locH_0 + locH_1
B_100 = S@C_had

C_rot200_0 = C_rot200[0:n//2, :]
locH_0 = randHadamard(C_rot200_0, seedLocal = 166297 + 0, rotLevel = 200//2)
C_rot200_1 = C_rot200[n//2:, :]
locH_1 = randHadamard(C_rot200_1, seedLocal = 166297 + 1, rotLevel = 200//2)
C_had = locH_0 + locH_1
B_200 = S@C_had

C_rot1000_0 = C_rot1000[0:n//2, :]
locH_0 = randHadamard(C_rot1000_0, seedLocal = 166297 + 0, rotLevel = 1000//2)
C_rot1000_1 = C_rot1000[n//2:, :]
locH_1 = randHadamard(C_rot1000_1, seedLocal = 166297 + 1, rotLevel = 1000//2)
C_had = locH_0 + locH_1
B_1000 = S@C_had

# # Check singular values of the B's
# s_rotB0 = svd(B_0, compute_uv = False)
# s_rotB10 = svd(B_10, compute_uv = False)
# s_rotB20 = svd(B_20, compute_uv = False)
# s_rotB50 = svd(B_50, compute_uv = False)
# s_rotB100 = svd(B_100, compute_uv = False)
# s_rotB200 = svd(B_200, compute_uv = False)
# s_rotB1000 = svd(B_1000, compute_uv = False)

# plt.figure()
# plt.plot( range(n//4), s_rotB0, label = 'rot0')
# plt.plot( range(n//4), s_rotB10, label = 'rot10')
# plt.plot( range(n//4), s_rotB20, label = 'rot20')
# plt.plot( range(n//4), s_rotB50, label = 'rot50')
# plt.plot( range(n//4), s_rotB100, label = 'rot100')
# plt.plot( range(n//4), s_rotB200, label = 'rot200')
# plt.plot( range(n//4), s_rotB1000, label = 'rot1000')
# plt.legend()
# plt.yscale('log')
# # plt.show()


### Proceed to build the Nystrom approximation in each rotation level
# data = {}
# data['n'] = n
# data['ls'] = ls
# data['ss'] = ss
# data['ranks'] = ranks
# data['tests'] = [1]
# data['rotLevs'] = rotLevels
# data['1'] = {}
# data['1']['description'] = desc
# data['1']['p2'] = {}
# data[]

norm2 = np.max(SA)
normFro = sqrt(np.sum(SA**2))

errs_0 = np.zeros((len(ranks), 2))
errs_10 = np.zeros((len(ranks), 2))
errs_20 = np.zeros((len(ranks), 2))
errs_50 = np.zeros((len(ranks), 2))
errs_100 = np.zeros((len(ranks), 2))
errs_200 = np.zeros((len(ranks), 2))
errs_1000 = np.zeros((len(ranks), 2))
errs_exact = np.zeros((len(ranks), 2))
errs_exact[:, 0] = [ SA[k+1]/norm2 for k in ranks ]
errs_exact[:, 1] = [ sqrt(np.sum(SA[k+1:]))/normFro for k in ranks ]
errs_G = np.zeros((len(ranks), 2))

eigenvalues_full_G, eigenvectors_full_G = eigh(B_G)
idx = eigenvalues_full_G.argsort()[::-1]
eigenvalues_full_G = eigenvalues_full_G[idx]
eigenvectors_full_G = eigenvectors_full_G[:, idx]
eigvals_inv_0 = np.zeros_like(eigenvalues_full_G)
eigvals_inv_0[eigenvalues_full_G > 1e-8] = 1/eigenvalues_full_G[eigenvalues_full_G > 1e-8]
Y_inv_G = np.diag(np.sqrt(eigvals_inv_0))@eigenvectors_full_G.T
Z = C_G @ Y_inv_G
Q_G, R_G = qr( Z )
Ur_G, Sr_G, Vr_G = svd(R_G, full_matrices = False)


eigenvalues_full_0, eigenvectors_full_0 = eigh(B_0)
idx = eigenvalues_full_0.argsort()[::-1]
eigenvalues_full_0 = eigenvalues_full_0[idx]
eigenvectors_full_0 = eigenvectors_full_0[:, idx]
eigvals_inv_0 = np.zeros_like(eigenvalues_full_0)
eigvals_inv_0[eigenvalues_full_0 > 1e-8] = 1/eigenvalues_full_0[eigenvalues_full_0 > 1e-8]
Y_inv_0 = np.diag(np.sqrt(eigvals_inv_0))@eigenvectors_full_0.T
Z = C_0 @ Y_inv_0
Q_0, R_0 = qr( Z )
Ur_0, Sr_0, Vr_0 = svd(R_0, full_matrices = False)


eigenvalues_full_10, eigenvectors_full_10 = eigh(B_10)
idx = eigenvalues_full_10.argsort()[::-1]
eigenvalues_full_10 = eigenvalues_full_10[idx]
eigenvectors_full_10 = eigenvectors_full_10[:, idx]
eigvals_inv_10 = np.zeros_like(eigenvalues_full_10)
eigvals_inv_10[eigenvalues_full_10 > 1e-8] = 1/eigenvalues_full_10[eigenvalues_full_10 > 1e-8]
Y_inv_10 = np.diag(np.sqrt(eigvals_inv_10))@eigenvectors_full_10.T
Z = C_10 @ Y_inv_10
Q_10, R_10 = qr( Z )
Ur_10, Sr_10, Vr_10 = svd(R_10, full_matrices = False)


eigenvalues_full_20, eigenvectors_full_20 = eigh(B_20)
idx = eigenvalues_full_20.argsort()[::-1]
eigenvalues_full_20 = eigenvalues_full_20[idx]
eigenvectors_full_20 = eigenvectors_full_20[:, idx]
eigvals_inv_20 = np.zeros_like(eigenvalues_full_20)
eigvals_inv_20[eigenvalues_full_20 > 1e-8] = 1/eigenvalues_full_20[eigenvalues_full_20 > 1e-8]
Y_inv_20 = np.diag(np.sqrt(eigvals_inv_20))@eigenvectors_full_20.T
Z = C_20 @ Y_inv_20
Q_20, R_20 = qr( Z )
Ur_20, Sr_20, Vr_20 = svd(R_20, full_matrices = False)


eigenvalues_full_50, eigenvectors_full_50 = eigh(B_50)
idx = eigenvalues_full_50.argsort()[::-1]
eigenvalues_full_50 = eigenvalues_full_50[idx]
eigenvectors_full_50 = eigenvectors_full_50[:, idx]
eigvals_inv_50 = np.zeros_like(eigenvalues_full_50)
eigvals_inv_50[eigenvalues_full_50 > 1e-8] = 1/eigenvalues_full_50[eigenvalues_full_50 > 1e-8]
Y_inv_50 = np.diag(np.sqrt(eigvals_inv_50))@eigenvectors_full_50.T
Z = C_50 @ Y_inv_50
Q_50, R_50 = qr( Z )
Ur_50, Sr_50, Vr_50 = svd(R_0, full_matrices = False)


eigenvalues_full_100, eigenvectors_full_100 = eigh(B_100)
idx = eigenvalues_full_100.argsort()[::-1]
eigenvalues_full_100 = eigenvalues_full_100[idx]
eigenvectors_full_100 = eigenvectors_full_100[:, idx]
eigvals_inv_100 = np.zeros_like(eigenvalues_full_100)
eigvals_inv_100[eigenvalues_full_100 > 1e-8] = 1/eigenvalues_full_100[eigenvalues_full_100 > 1e-8]
Y_inv_100 = np.diag(np.sqrt(eigvals_inv_100))@eigenvectors_full_100.T
Z = C_100 @ Y_inv_100
Q_100, R_100 = qr( Z )
Ur_100, Sr_100, Vr_100 = svd(R_100, full_matrices = False)


eigenvalues_full_200, eigenvectors_full_200 = eigh(B_200)
idx = eigenvalues_full_200.argsort()[::-1]
eigenvalues_full_200 = eigenvalues_full_200[idx]
eigenvectors_full_200 = eigenvectors_full_200[:, idx]
eigvals_inv_200 = np.zeros_like(eigenvalues_full_200)
eigvals_inv_200[eigenvalues_full_200 > 1e-8] = 1/eigenvalues_full_200[eigenvalues_full_200 > 1e-8]
Y_inv_200 = np.diag(np.sqrt(eigvals_inv_200))@eigenvectors_full_200.T
Z = C_200 @ Y_inv_200
Q_200, R_200 = qr( Z )
Ur_200, Sr_200, Vr_200 = svd(R_200, full_matrices = False)


eigenvalues_full_1000, eigenvectors_full_1000 = eigh(B_1000)
idx = eigenvalues_full_1000.argsort()[::-1]
eigenvalues_full_1000 = eigenvalues_full_1000[idx]
eigenvectors_full_1000 = eigenvectors_full_1000[:, idx]
eigvals_inv_1000 = np.zeros_like(eigenvalues_full_1000)
eigvals_inv_1000[eigenvalues_full_1000 > 1e-8] = 1/eigenvalues_full_1000[eigenvalues_full_1000 > 1e-8]
Y_inv_1000 = np.diag(np.sqrt(eigvals_inv_1000))@eigenvectors_full_1000.T
Z = C_1000 @ Y_inv_1000
Q_1000, R_1000 = qr( Z )
Ur_1000, Sr_1000, Vr_1000 = svd(R_1000, full_matrices = False)


for i in range(len(ranks)):
    k = ranks[i]
    # Nystrom approximation for Gaussian
    S_G = Sr_G[0:k]
    V_G = Vr_G[0:k, :]
    U_G = C_G@V_G.T
    A_Nyst_k_G = (U_G * S_G) @ (U_G).T
    Err_k_G = np.copy(A_Nyst_k_G)
    np.fill_diagonal(Err_k_G, np.diag(Err_k_G) - SA )
    errs_G[i, 0] = norm(Err_k_G, ord = 2) / norm2
    errs_G[i, 1] = norm(Err_k_G, ord = 'fro') / normFro

    # Nystrom approximation for rotation level 0
    S_0 = Sr_0[0:k]
    V_0 = Vr_0[0:k, :]
    U_0 = C_0@V_0.T
    A_Nyst_k_0 = (U_0 * S_0) @ (U_0).T
    Err_k_0 = np.copy(A_Nyst_k_0)
    np.fill_diagonal(Err_k_0, np.diag(Err_k_0) - SA )
    errs_0[i, 0] = norm(Err_k_0, ord = 2) / norm2
    errs_0[i, 1] = norm(Err_k_0, ord = 'fro') / normFro

    # Nystrom approximation for rotation level 10
    V_10 = Vr_10[0:k, :]
    S_10 = Sr_10[0:k]
    S_inv_10 = np.zeros(S_10.shape)
    S_inv_10[S_10 > 1e-8] = 1/S_10[S_10 > 1e-8]
    U_10 = C_10@(V_10.T * S_inv_10)
    A_Nyst_k_10 = (U_10 * S_10**2) @ (U_10).T
    Err_k_10 = np.copy(A_Nyst_k_10)
    np.fill_diagonal(Err_k_10, np.diag(Err_k_10) - SA )
    errs_10[i, 0] = norm(Err_k_10, ord = 2) / norm2
    errs_10[i, 1] = norm(Err_k_10, ord = 'fro') / normFro

    # Nystrom approximation for rotation level 20
    V_20 = Vr_20[0:k, :]
    S_20 = Sr_20[0:k]
    S_inv_20 = np.zeros(S_20.shape)
    S_inv_20[S_20 > 1e-8] = 1/S_20[S_20 > 1e-8]
    U_20 = C_20@(V_20.T * S_inv_20)
    A_Nyst_k_20 = (U_20 * S_20**2) @ (U_20).T
    Err_k_20 = np.copy(A_Nyst_k_20)
    np.fill_diagonal(Err_k_20, np.diag(Err_k_20) - SA )
    errs_20[i, 0] = norm(Err_k_20, ord = 2) / norm2
    errs_20[i, 1] = norm(Err_k_20, ord = 'fro') / normFro

    # Nystrom approximation for rotation level 10
    V_50 = Vr_50[0:k, :]
    S_50 = Sr_50[0:k]
    S_inv_50 = np.zeros(S_50.shape)
    S_inv_50[S_50 > 1e-8] = 1/S_50[S_50 > 1e-8]
    U_50 = C_50@(V_50.T * S_inv_50)
    A_Nyst_k_50 = (U_50 * S_50**2) @ (U_50).T
    Err_k_50 = np.copy(A_Nyst_k_50)
    np.fill_diagonal(Err_k_50, np.diag(Err_k_50) - SA )
    errs_50[i, 0] = norm(Err_k_50, ord = 2) / norm2
    errs_50[i, 1] = norm(Err_k_50, ord = 'fro') / normFro

    # Nystrom approximation for rotation level 10
    V_100 = Vr_100[0:k, :]
    S_100 = Sr_100[0:k]
    S_inv_100 = np.zeros(S_100.shape)
    S_inv_100[S_100 > 1e-8] = 1/S_100[S_100 > 1e-8]
    U_100 = C_100@(V_100.T * S_inv_100)
    A_Nyst_k_100 = (U_100 * S_100**2) @ (U_100).T
    Err_k_100 = np.copy(A_Nyst_k_100)
    np.fill_diagonal(Err_k_100, np.diag(Err_k_100) - SA )
    errs_100[i, 0] = norm(Err_k_100, ord = 2) / norm2
    errs_100[i, 1] = norm(Err_k_100, ord = 'fro') / normFro

    # Nystrom approximation for rotation level 10
    V_200 = Vr_200[0:k, :]
    S_200 = Sr_200[0:k]
    S_inv_200 = np.zeros(S_200.shape)
    S_inv_200[S_200 > 1e-8] = 1/S_200[S_200 > 1e-8]
    U_200 = C_200@(V_200.T * S_inv_200)
    A_Nyst_k_200 = (U_200 * S_200**2) @ (U_200).T
    Err_k_200 = np.copy(A_Nyst_k_200)
    np.fill_diagonal(Err_k_200, np.diag(Err_k_200) - SA )
    errs_200[i, 0] = norm(Err_k_200, ord = 2) / norm2
    errs_200[i, 1] = norm(Err_k_200, ord = 'fro') / normFro

    # Nystrom approximation for rotation level 10
    V_1000 = Vr_1000[0:k, :]
    S_1000 = Sr_1000[0:k]
    S_inv_1000 = np.zeros(S_1000.shape)
    S_inv_1000[S_1000 > 1e-8] = 1/S_1000[S_1000 > 1e-8]
    U_1000 = C_1000@(V_1000.T * S_inv_1000)
    A_Nyst_k_1000 = (U_1000 * S_1000**2) @ (U_1000).T
    Err_k_1000 = np.copy(A_Nyst_k_1000)
    np.fill_diagonal(Err_k_1000, np.diag(Err_k_1000) - SA )
    errs_1000[i, 0] = norm(Err_k_1000, ord = 2) / norm2
    errs_1000[i, 1] = norm(Err_k_1000, ord = 'fro') / normFro

# Plot everything
plt.figure()
plt.plot(ranks, errs_0[:, 0], label = '$\Phi_{' + str(0) + '}$', 
         color = colsRotLevs[0], marker = '+')
plt.plot(ranks, errs_10[:, 0], label = '$\Phi_{' + str(10) + '}$', 
         color = colsRotLevs[1], marker = '+')
plt.plot(ranks, errs_20[:, 0], label = '$\Phi_{' + str(20) + '}$', 
         color = colsRotLevs[2], marker = '+')
plt.plot(ranks, errs_50[:, 0], label = '$\Phi_{' + str(50) + '}$', 
         color = colsRotLevs[3], marker = '+')
plt.plot(ranks, errs_100[:, 0], label = '$\Phi_{' + str(100) + '}$', 
         color = colsRotLevs[4], marker = '+')
plt.plot(ranks, errs_1000[:, 0], label = '$\Phi_{' + str(1000) + '}$', 
         color = colsRotLevs[5], marker = '+')
plt.plot(ranks, errs_G[:, 0], label = 'Gaussian', 
         marker = 'd', alpha = 0.5, color = colG)
plt.plot(ranks, errs_exact[:, 0], label = 'Best rank $k$ via SVD', 
         marker = 'o', alpha = 0.5, color = 'black')
plt.legend()
plt.xlabel('Rank $k$')
plt.ylabel('Relative error (2-norm)')
plt.title('Nystrom approximation l = ' + str(ls[0]) + ' s = ' + str(ss[0]) )
plt.yscale('log')


plt.figure()
plt.plot(ranks, errs_0[:, 1], label = '$\Phi_{' + str(0) + '}$', 
         color = colsRotLevs[0], marker = '+')
plt.plot(ranks, errs_10[:, 1], label = '$\Phi_{' + str(10) + '}$', 
         color = colsRotLevs[1], marker = '+')
plt.plot(ranks, errs_20[:, 1], label = '$\Phi_{' + str(20) + '}$', 
         color = colsRotLevs[2], marker = '+')
plt.plot(ranks, errs_50[:, 1], label = '$\Phi_{' + str(50) + '}$', 
         color = colsRotLevs[3], marker = '+')
plt.plot(ranks, errs_100[:, 1], label = '$\Phi_{' + str(100) + '}$', 
         color = colsRotLevs[4], marker = '+')
plt.plot(ranks, errs_1000[:, 1], label = '$\Phi_{' + str(1000) + '}$', 
         color = colsRotLevs[5], marker = '+')
plt.plot(ranks, errs_G[:, 1], label = 'Gaussian', 
         marker = 'd', alpha = 0.5, color = colG)
plt.plot(ranks, errs_exact[:, 1], label = 'Best rank $k$ via SVD', 
         marker = 'o', alpha = 0.5, color = 'black')
plt.legend()
plt.xlabel('Rank $k$')
plt.ylabel('Relative error (Frobenius-norm)')
plt.title('Nystrom approximation l = ' + str(ls[0]) + ' s = ' + str(ss[0]) )
plt.yscale('log')