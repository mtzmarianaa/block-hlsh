# Testing how orthogonal \hat{H}V is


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
from src.block_hlsh.lsh import *
from src.block_hlsh.utils import *
from scripts.gen_mnist import createMNISTMatrix
from numpy.linalg import norm, svd
import os
from mpi4py import MPI
import scipy
import matplotlib.pyplot as plt
from math import log
from src.block_hlsh.cpp_interface import c_rand_kac_cpp
from src.block_hlsh.hlsh import RKW_FACTORS, rkw_nRounds

'''
TESTING ON MATRICES WITH DIFFERENT LEVERAGE SCORE STRUCTURE:

U1: rows of the identity matrix sacattered evenly accross m/n sections
U2: U factor from the svd of a Gaussian matrix
U3: First columns of a DCT
U4: rows of the DCT matrix scattered evenly accross m/n sections
U5: first columns from the MNIST data set
U6: rows of the nxn identity matrix scattered at random accross m rows
U7: blocks of the left singular values of the MNIST data set, blocks scaled
U8: blocks of the left singular values of the MNIST data set, blocks scaled and rows scattered at random
'''


comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
# m, n = (2**11)*4, (2**7)*4
m, n = 2**16, 2**7 # Small size
r = int(m/size)
pathPlots = "/Users/mmartine/Library/Mobile Documents/com~apple~CloudDocs/Documents/Documents-MarianasMacBookPro/EPFL/Block HRHT/Figures/ExperimentsLeverageScores/"

if rank == 0:
    # First test: rows of the identity sprinkled on a zero matrix
    E1 = np.eye(n,n)
    V1 = np.zeros((m,n))
    ind = np.arange(0, m, int(m/n))
    V1[ind, :] = E1
    print("Check V1 is orthogonal: ", norm(V1.T@V1 - np.eye(n)))
    lev_V1 = lev_scoresi(V1)
    # Second test: singular vectors from a Gaussian
    G = np.random.normal(size = (m,n))
    V2, _, _ = svd(G, full_matrices=False)
    lev_V2 = lev_scoresi(V2)
    print("Check V2 is orthogonal: ", norm(V2.T@V2 - np.eye(n)))
    # Third test: first columns of a Fourier matrix (real part)
    D = scipy.fft.dct(np.eye(m), axis = 0, norm='ortho')
    V3 = D[:, 0:n]
    lev_V3 = lev_scoresi(V3)
    print("Check V3 is orthogonal: ", norm(V3.T@V3 - np.eye(n)))
    I = np.eye(n,n)
    # Fourth test: some rows are from the DCT
    E2 = scipy.fft.dct(np.eye(n), axis = 0, norm='ortho')
    V4 = np.zeros((m,n))
    V4[ind, :] = E2
    lev_V4 = lev_scoresi(V4)
    print("Check V4 is orthogonal: ", norm(V4.T@V4 - np.eye(n)))
    ## Approximation of the leverage scores with delta
    delta = 0.1
    approx_lev = (sqrt(n/r) + sqrt(8*log(r/delta)/r) )**2
    # From the MNIST data set
    A = createMNISTMatrix(m, 'mnist')
    A = A[0:m, 0:n]
    V5, _, _ = svd(A, full_matrices=False)
    lev_V5 = lev_scoresi(V5)
    print("Check V5 is orthogonal: ", norm(V5.T@V5 - np.eye(n)))
    # Scattering rows "at random" from the identity matrix
    np.random.seed(166297)
    ind = np.random.choice(np.arange(m), size = n, replace = False)
    V6 = np.zeros((m,n))
    V6[ind, :] = E1
    lev_V6 = lev_scoresi(V6)
    print("Check V6 is orthogonal: ", norm(V6.T@V6 - np.eye(n)))
    # Dense matrix but different row norms, increasing leverage scores
    space = int(m/n)
    weights = np.exp(np.arange(1,2*space, 2))
    weights = np.sqrt(weights/np.sum(weights))
    A = createMNISTMatrix(n, 'mnist')
    A, _, _ = svd(A, full_matrices=False)
    V7 = np.zeros((m,n))
    for i in range(space):
        V7[i*n:(i+1)*n, :] = weights[i]*A
    lev_V7 = lev_scoresi(V7)
    print("Check V7 is orthogonal: ", norm(V7.T@V7 - np.eye(n)))
    # Dense matrix but different row norms, leverage scores at random
    space = int(m/n)
    weights = np.exp(np.arange(1,2*space, 2))
    weights = np.sqrt(weights/np.sum(weights))
    V8 = np.zeros((m,n))
    for i in range(space):
        V8[i*n:(i+1)*n, :] = weights[i]*A
    ind = np.random.choice(np.arange(m), size = m, replace = False)
    np.random.seed(166197)
    V8[ind, :] = V8
    lev_V8 = lev_scoresi(V8)
    print("Check V8 is orthogonal: ", norm(V8.T@V8 - np.eye(n)))
    print("\n\n\n")

comm.Barrier()

H_hat = c_randHadamard(A = np.eye(m), m = m, n = m, comm = comm)

comm.Barrier()

if rank == 0:
    U1 = H_hat@V1
    U2 = H_hat@V2
    U3 = H_hat@V3
    U4 = H_hat@V4
    U5 = H_hat@V5
    U6 = H_hat@V6
    U7 = H_hat@V7
    U8 = H_hat@V8
    print("Orthogonality loss U1: ", norm(U1.T@U1 - I) )
    print("Orthogonality loss U2: ", norm(U2.T@U2 - I) )
    print("Orthogonality loss U3: ", norm(U3.T@U3 - I) )
    print("Orthogonality loss U4: ", norm(U4.T@U4 - I) )
    print("Orthogonality loss U5: ", norm(U5.T@U5 - I) )
    print("Orthogonality loss U6: ", norm(U6.T@U6 - I) )
    print("Orthogonality loss U7: ", norm(U7.T@U7 - I) )
    print("Orthogonality loss U8: ", norm(U8.T@U8 - I) )
    print("\n\n\n")
    # Calculate the exact leverage scores and row norms of U1, U2, U3
    UU1, _, _ = svd(U1, full_matrices=False)
    UU2, _, _ = svd(U2, full_matrices=False)
    UU3, _, _ = svd(U3, full_matrices=False)
    UU4, _, _ = svd(U4, full_matrices=False)
    UU5, _, _ = svd(U5, full_matrices=False)
    UU6, _, _ = svd(U6, full_matrices=False)
    UU7, _, _ = svd(U7, full_matrices=False)
    UU8, _, _ = svd(U8, full_matrices=False)
    lev_U1 = lev_scoresi(UU1)
    lev_U2 = lev_scoresi(UU2)
    lev_U3 = lev_scoresi(UU3)
    lev_U4 = lev_scoresi(UU4)
    lev_U5 = lev_scoresi(UU5)
    lev_U6 = lev_scoresi(UU6)
    lev_U7 = lev_scoresi(UU7)
    lev_U8 = lev_scoresi(UU8)
    norms_U1 = lev_scoresi(U1)
    norms_U2 = lev_scoresi(U2)
    norms_U3 = lev_scoresi(U3)
    norms_U4 = lev_scoresi(U4)
    norms_U5 = lev_scoresi(U5)
    norms_U6 = lev_scoresi(U6)
    norms_U7 = lev_scoresi(U7)
    norms_U8 = lev_scoresi(U8)
    print("Difference in leverage scores and row norms U1: ", norm(lev_U1 - norms_U1)/norm(lev_U1))
    print("Average difference in leverage scores and row norms U1: ", np.average(np.abs(lev_U1 - norms_U1)))
    print("Median difference in leverage scores and row norms U1: ", np.median(np.abs(lev_U1 - norms_U1)))
    print("\n")
    print("Difference in leverage scores and row norms U2: ", norm(lev_U2 - norms_U2)/norm(lev_U2))
    print("Average difference in leverage scores and row norms U2: ", np.average(np.abs(lev_U2 - norms_U2)))
    print("Median difference in leverage scores and row norms U2: ", np.median(np.abs(lev_U2 - norms_U2)))
    print("\n")
    print("Difference in leverage scores and row norms U3: ", norm(lev_U3 - norms_U3)/norm(lev_U3))
    print("Average difference in leverage scores and row norms U3: ", np.average(np.abs(lev_U3 - norms_U3)))
    print("Median difference in leverage scores and row norms U3: ", np.median(np.abs(lev_U3 - norms_U3)))
    print("\n")
    print("Difference in leverage scores and row norms U4: ", norm(lev_U4 - norms_U4)/norm(lev_U4))
    print("Average difference in leverage scores and row norms U4: ", np.average(np.abs(lev_U4 - norms_U4)))
    print("Median difference in leverage scores and row norms U4: ", np.median(np.abs(lev_U4 - norms_U4)))
    print("\n")
    print("Difference in leverage scores and row norms U5: ", norm(lev_U5 - norms_U5)/norm(lev_U5))
    print("Average difference in leverage scores and row norms U5: ", np.average(np.abs(lev_U5 - norms_U5)))
    print("Median difference in leverage scores and row norms U5: ", np.median(np.abs(lev_U5 - norms_U5)))
    print("\n")
    print("Difference in leverage scores and row norms U6: ", norm(lev_U6 - norms_U6)/norm(lev_U6))
    print("Average difference in leverage scores and row norms U6: ", np.average(np.abs(lev_U6 - norms_U6)))
    print("Median difference in leverage scores and row norms U6: ", np.median(np.abs(lev_U6 - norms_U6)))
    print("\n")
    print("Difference in leverage scores and row norms U7: ", norm(lev_U7 - norms_U7)/norm(lev_U7))
    print("Average difference in leverage scores and row norms U7: ", np.average(np.abs(lev_U7 - norms_U7)))
    print("Median difference in leverage scores and row norms U7: ", np.median(np.abs(lev_U7 - norms_U7)))
    print("\n")
    print("Difference in leverage scores and row norms U8: ", norm(lev_U8 - norms_U8)/norm(lev_U8))
    print("Average difference in leverage scores and row norms U8: ", np.average(np.abs(lev_U8 - norms_U8)))
    print("Median difference in leverage scores and row norms U8: ", np.median(np.abs(lev_U8 - norms_U8)))
    #####
    #Plot the leverage scores
    index = np.arange(0, int(m/size))
    plt.figure()
    plt.plot(index, lev_U1, label = "Exact leverage scores", c = "#8700ff", linewidth = 0.9, alpha = 0.7)
    plt.plot(index, norms_U1, label = "Row norms", c = "#009eff", linewidth = 0.9, alpha = 0.7)
    plt.ylim(0.9*min(np.min(lev_U1), np.min(norms_U1)), 1.1*max(np.max(lev_U1), np.max(norms_U1)) )
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.title("Exact leverage scores and row norms comparison, U1")
    plt.yscale('log')
    plt.legend()
    plt.savefig(pathPlots + "levScoresApprox_U1.png")
    plt.figure()
    plt.plot(index, lev_U2, label = "Exact leverage scores", c = "#8700ff", linewidth = 0.9, alpha = 0.7)
    plt.plot(index, norms_U2, label = "Row norms", c = "#009eff", linewidth = 0.9, alpha = 0.7)
    plt.ylim(0.9*min(np.min(lev_U2), np.min(norms_U2)), 1.1*max(np.max(lev_U2), np.max(norms_U2)) )
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.title("Exact leverage scores and row norms comparison, U2")
    plt.yscale('log')
    plt.legend()
    plt.savefig(pathPlots + "levScoresApprox_U2.png")
    plt.figure()
    plt.plot(index, lev_U3, label = "Exact leverage scores", c = "#8700ff", linewidth = 0.9, alpha = 0.7)
    plt.plot(index, norms_U3, label = "Row norms", c = "#009eff", linewidth = 0.9, alpha = 0.7)
    plt.ylim(0.9*min(np.min(lev_U3), np.min(norms_U3)), 1.1*max(np.max(lev_U3), np.max(norms_U3)) )
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.title("Exact leverage scores and row norms comparison, U3")
    plt.yscale('log')
    plt.legend()
    plt.savefig(pathPlots + "levScoresApprox_U3.png")
    plt.figure()
    plt.plot(index, lev_U4, label = "Exact leverage scores", c = "#8700ff", linewidth = 0.9, alpha = 0.7)
    plt.plot(index, norms_U4, label = "Row norms", c = "#009eff", linewidth = 0.9, alpha = 0.7)
    plt.ylim(0.9*min(np.min(lev_U4), np.min(norms_U4)), 1.1*max(np.max(lev_U4), np.max(norms_U4)) )
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.title("Exact leverage scores and row norms comparison, U4")
    plt.yscale('log')
    plt.legend()
    plt.savefig(pathPlots + "levScoresApprox_U4.png")
    plt.figure()
    plt.plot(index, lev_U5, label = "Exact leverage scores", c = "#8700ff", linewidth = 0.9, alpha = 0.7)
    plt.plot(index, norms_U5, label = "Row norms", c = "#009eff", linewidth = 0.9, alpha = 0.7)
    plt.ylim(0.9*min(np.min(lev_U5), np.min(norms_U5)), 1.1*max(np.max(lev_U5), np.max(norms_U5)) )
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.title("Exact leverage scores and row norms comparison, U5")
    plt.yscale('log')
    plt.legend()
    plt.savefig(pathPlots + "levScoresApprox_U5.png")
    plt.figure()
    plt.plot(index, lev_U6, label = "Exact leverage scores", c = "#8700ff", linewidth = 0.9, alpha = 0.7)
    plt.plot(index, norms_U6, label = "Row norms", c = "#009eff", linewidth = 0.9, alpha = 0.7)
    plt.ylim(0.9*min(np.min(lev_U6), np.min(norms_U6)), 1.1*max(np.max(lev_U6), np.max(norms_U6)) )
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.title("Exact leverage scores and row norms comparison, U6")
    plt.yscale('log')
    plt.legend()
    plt.savefig(pathPlots + "levScoresApprox_U6.png")
    plt.figure()
    plt.plot(index, lev_U7, label = "Exact leverage scores", c = "#8700ff", linewidth = 0.9, alpha = 0.7)
    plt.plot(index, norms_U7, label = "Row norms", c = "#009eff", linewidth = 0.9, alpha = 0.7)
    plt.ylim(0.9*min(np.min(lev_U7), np.min(norms_U7)), 1.1*max(np.max(lev_U7), np.max(norms_U7)) )
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.title("Exact leverage scores and row norms comparison, U7")
    plt.yscale('log')
    plt.legend()
    plt.savefig(pathPlots + "levScoresApprox_U7.png")
    plt.figure()
    plt.plot(index, lev_U8, label = "Exact leverage scores", c = "#8700ff", linewidth = 0.9, alpha = 0.7)
    plt.plot(index, norms_U8, label = "Row norms", c = "#009eff", linewidth = 0.9, alpha = 0.7)
    plt.ylim(0.9*min(np.min(lev_U8), np.min(norms_U8)), 1.1*max(np.max(lev_U8), np.max(norms_U8)) )
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.title("Exact leverage scores and row norms comparison, U8")
    plt.yscale('log')
    plt.legend()
    plt.savefig(pathPlots + "levScoresApprox_U8.png")
    #####
    # Plot the errors in the approximation
    plt.figure()
    dif_U1 = np.abs(lev_U1 - norms_U1)
    plt.plot(index, dif_U1, c = "#8700ff", linewidth = 0.9)
    plt.ylim(np.min(dif_U1), 1.1*np.max(dif_U1) )
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.title("Difference leverage scores and row norms, U1")
    plt.yscale('log')
    plt.savefig(pathPlots + "DifLevScoresApprox_U1.png")
    plt.figure()
    dif_U2 = np.abs(lev_U2 - norms_U2)
    plt.plot(index, dif_U2, c = "#8700ff", linewidth = 0.9)
    plt.ylim(0.9*np.min(dif_U2), 1.1*np.max(dif_U2) )
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.title("Difference leverage scores and row norms, U2")
    plt.yscale('log')
    plt.savefig(pathPlots + "DifLevScoresApprox_U2.png")
    plt.figure()
    dif_U3 = np.abs(lev_U3 - norms_U3)
    plt.plot(index, dif_U3, c = "#8700ff", linewidth = 0.9)
    plt.ylim(0.9*np.min(dif_U3), 1.1*np.max(dif_U3) )
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.title("Difference leverage scores and row norms, U3")
    plt.yscale('log')
    plt.savefig(pathPlots + "DifLevScoresApprox_U3.png")
    plt.figure()
    dif_U4 = np.abs(lev_U4 - norms_U4)
    plt.plot(index, dif_U4, c = "#8700ff", linewidth = 0.9)
    plt.ylim(0.9*np.min(dif_U4), 1.1*np.max(dif_U4) )
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.title("Difference leverage scores and row norms, U4")
    plt.yscale('log')
    plt.savefig(pathPlots + "DifLevScoresApprox_U4.png")
    plt.figure()
    dif_U5 = np.abs(lev_U5 - norms_U5)
    plt.plot(index, dif_U5, c = "#8700ff", linewidth = 0.9)
    plt.ylim(0.9*np.min(dif_U5), 1.1*np.max(dif_U4) )
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.title("Difference leverage scores and row norms, U5")
    plt.yscale('log')
    plt.savefig(pathPlots + "DifLevScoresApprox_U5.png")
    plt.figure()
    dif_U6 = np.abs(lev_U6 - norms_U6)
    plt.plot(index, dif_U6, c = "#8700ff", linewidth = 0.9)
    plt.ylim(0.9*np.min(dif_U6), 1.1*np.max(dif_U6) )
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.title("Difference leverage scores and row norms, U6")
    plt.yscale('log')
    plt.savefig(pathPlots + "DifLevScoresApprox_U6.png")
    plt.figure()
    dif_U7 = np.abs(lev_U7 - norms_U7)
    plt.plot(index, dif_U7, c = "#8700ff", linewidth = 0.9)
    plt.ylim(0.9*np.min(dif_U7), 1.1*np.max(dif_U7) )
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.title("Difference leverage scores and row norms, U7")
    plt.yscale('log')
    plt.savefig(pathPlots + "DifLevScoresApprox_U7.png")
    plt.figure()
    dif_U8 = np.abs(lev_U8 - norms_U8)
    plt.plot(index, dif_U8, c = "#8700ff", linewidth = 0.9)
    plt.ylim(0.9*np.min(dif_U8), 1.1*np.max(dif_U6) )
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.title("Difference leverage scores and row norms, U8")
    plt.yscale('log')
    plt.savefig(pathPlots + "DifLevScoresApprox_U8.png")
    #####
    # Plot the change on leverage scores
    plt.figure()
    plt.plot(np.arange(m), lev_V1, label = "Leverage scores V1", c ="#900032", linewidth = 0.9)
    plt.plot(index, lev_U1, label = "Leverage scores U1", c = "#8700ff", linewidth = 0.9)
    plt.plot(index, norms_U1, label = "Row norms U1", c = "#009eff", linewidth = 0.9)
    plt.plot(index, len(index)*[approx_lev], label = "Approximation row norms", c = "#00ffe8", linewidth = 0.9)
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.title("Exact leverage scores and row norms comparison, U1")
    plt.yscale('log')
    plt.legend()
    plt.savefig(pathPlots + "levScoresHom_U1.png")
    plt.figure()
    plt.plot(np.arange(m), lev_V2, label = "Leverage scores V2", c ="#900032", linewidth = 0.9)
    plt.plot(index, lev_U2, label = "Exact leverage scores", c = "#8700ff", linewidth = 0.9)
    plt.plot(index, norms_U2, label = "Row norms", c = "#009eff", linewidth = 0.9)
    plt.plot(index, len(index)*[approx_lev], label = "Approximation row norms", c = "#00ffe8", linewidth = 0.9)
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.title("Exact leverage scores and row norms comparison, U2")
    plt.yscale('log')
    plt.legend()
    plt.savefig(pathPlots + "levScoresHom_U2.png")
    plt.figure()
    plt.plot(np.arange(m), lev_V3, label = "Leverage scores V3", c ="#900032", linewidth = 0.9)
    plt.plot(index, lev_U3, label = "Exact leverage scores", c = "#8700ff", linewidth = 0.9)
    plt.plot(index, norms_U3, label = "Row norms", c = "#009eff", linewidth = 0.9)
    plt.plot(index, len(index)*[approx_lev], label = "Approximation row norms", c = "#00ffe8", linewidth = 0.9)
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.title("Exact leverage scores and row norms comparison, U3")
    plt.yscale('log')
    plt.legend()
    plt.savefig(pathPlots + "levScoresHom_U3.png")
    plt.figure()
    plt.plot(np.arange(m), lev_V4, label = "Leverage scores V4", c ="#900032", linewidth = 0.9)
    plt.plot(index, lev_U4, label = "Exact leverage scores", c = "#8700ff", linewidth = 0.9)
    plt.plot(index, norms_U4, label = "Row norms", c = "#009eff", linewidth = 0.9)
    plt.plot(index, len(index)*[approx_lev], label = "Approximation row norms", c = "#00ffe8", linewidth = 0.9)
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.title("Exact leverage scores and row norms comparison, U4")
    plt.yscale('log')
    plt.legend()
    plt.savefig(pathPlots + "levScoresHom_U4.png")
    plt.figure()
    plt.plot(np.arange(m), lev_V5, label = "Leverage scores V5", c ="#900032", linewidth = 0.9)
    plt.plot(index, lev_U5, label = "Exact leverage scores", c = "#8700ff", linewidth = 0.9)
    plt.plot(index, norms_U5, label = "Row norms", c = "#009eff", linewidth = 0.9)
    plt.plot(index, len(index)*[approx_lev], label = "Approximation row norms", c = "#00ffe8", linewidth = 0.9)
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.title("Exact leverage scores and row norms comparison, U5")
    plt.yscale('log')
    plt.legend()
    plt.savefig(pathPlots + "levScoresHom_U5.png")
    plt.figure()
    plt.plot(np.arange(m), lev_V6, label = "Leverage scores V6", c ="#900032", linewidth = 0.9)
    plt.plot(index, lev_U6, label = "Exact leverage scores", c = "#8700ff", linewidth = 0.9)
    plt.plot(index, norms_U6, label = "Row norms", c = "#009eff", linewidth = 0.9)
    plt.plot(index, len(index)*[approx_lev], label = "Approximation row norms", c = "#00ffe8", linewidth = 0.9)
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.title("Exact leverage scores and row norms comparison, U6")
    plt.yscale('log')
    plt.legend()
    plt.savefig(pathPlots + "levScoresHom_U6.png")
    plt.figure()
    plt.plot(np.arange(m), lev_V7, label = "Leverage scores V7", c ="#900032", linewidth = 0.9)
    plt.plot(index, lev_U7, label = "Exact leverage scores", c = "#8700ff", linewidth = 0.9)
    plt.plot(index, norms_U7, label = "Row norms", c = "#009eff", linewidth = 0.9)
    plt.plot(index, len(index)*[approx_lev], label = "Approximation row norms", c = "#00ffe8", linewidth = 0.9)
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.title("Exact leverage scores and row norms comparison, U7")
    plt.yscale('log')
    plt.legend()
    plt.savefig(pathPlots + "levScoresHom_U7.png")
    plt.figure()
    plt.plot(np.arange(m), lev_V8, label = "Leverage scores V8", c ="#900032", linewidth = 0.9)
    plt.plot(index, lev_U8, label = "Exact leverage scores", c = "#8700ff", linewidth = 0.9)
    plt.plot(index, norms_U8, label = "Row norms", c = "#009eff", linewidth = 0.9)
    plt.plot(index, len(index)*[approx_lev], label = "Approximation row norms", c = "#00ffe8", linewidth = 0.9)
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.title("Exact leverage scores and row norms comparison, U8")
    plt.yscale('log')
    plt.legend()
    plt.savefig(pathPlots + "levScoresHom_U8.png")


#####
# Same diagnostics with the 1D-rkw transform [K_1 ... K_p] for every nRounds = factor * r * log(r),
# r = m / size. Applied to the V's directly, without forming the m x m transform.
nRoundsList = rkw_nRounds(r) # Same order as RKW_FACTORS
Vs = [V1, V2, V3, V4, V5, V6, V7, V8] if rank == 0 else None
Vzero = np.zeros((m, n)) if rank != 0 else None # Only rank 0's matrix is used
for i_f in range(len(RKW_FACTORS)):
    nRounds = nRoundsList[i_f]
    if rank == 0:
        print("\n\n1D-rkw with nRounds = ", nRounds, " (", RKW_FACTORS[i_f], " r log r )")
    for j in range(8):
        U_kac, _ = c_rand_kac_cpp(Vs[j] if rank == 0 else Vzero, m, n, comm, nRounds, seedLocal = 166297)
        if rank == 0:
            UU_kac, _, _ = svd(U_kac, full_matrices=False)
            lev_U_kac = lev_scoresi(UU_kac)
            norms_U_kac = lev_scoresi(U_kac)
            print("  U" + str(j+1) + ": orthogonality loss ", norm(U_kac.T@U_kac - I),
                  ", leverage scores gap ", np.max(lev_U_kac) - np.min(lev_U_kac),
                  ", difference in leverage scores and row norms ", norm(lev_U_kac - norms_U_kac)/norm(lev_U_kac))
