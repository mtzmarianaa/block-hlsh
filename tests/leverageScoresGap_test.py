# Testing the difference in leverage scores as we loose the orthogonality in \hat{H}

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
from tests.createTestMatrices import createTestMatrices
from numpy.linalg import norm, svd
import os
from mpi4py import MPI
import matplotlib.pyplot as plt
import cmasher as cmr
from src.block_hlsh.sampling import s_hashing
import json

'''
TESTING ON MATRICES WITH DIFFERENT LEVERAGE SCORE STRUCTURE, 1-10 SYNTHETIC EXAMPLES, 10-20 REAL LIFE

U1: rows of the identity matrix sacattered evenly accross m/n sections
U2: U factor from the svd of a Gaussian matrix
U3: First columns of a DCT
U4: rows of the DCT matrix scattered evenly accross m/n sections
U5: first columns from the MNIST data set
U6: rows of the nxn identity matrix scattered at random accross m rows
U7: blocks of the left singular values of the MNIST data set, blocks scaled
U8: blocks of the left singular values of the MNIST data set, blocks scaled and rows scattered at random
U9: Vandermonde matrix using Legendre nodes
U10: Blocks of identity matrix scaled by 1/sqrt(p)
U11: Blocks of diagonal matrices +-1 scaled by 1/sqrt(p)
U12: Last columns of the DCT matrix
U13: Evaluation of the Legendre polynomials of degree n at m points
U14: Blocks (scaled by 1/sqrt(p)) of evaluations of Legendre polynomials of degree n at n points
U31: suitsparse sparse undirected weighted graph from ML, symmetrix (k49_norm_10NN)
U32: suitsparse Finite element discretization of the Navier-Stokes and similar transport equations, band diagonal (Goodwin_071)
U33: suitsparse Wind tunnel evaporation (windtunnel_evap3d)
U34: matrix from the Vico-Greengard paper (https://arxiv.org/pdf/1604.03155)
U35: picture
U36: suitsparse matrix 3-D spectral-element elastic wave modelling in freq. domain (3Dspectralwave2)
'''

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
m, n = (2**12)*4, (2**7)*4
r = int(m/size)
l = n*4
tNorm = 2
s = 25
nExp = 10 # Number experiments to do per random matrix, each time we generate a new random matrix (different seed)
saveRandHad = False # If to save the leverage/row norms gap information or not
saveOrt = False  # If save a imshow of the orthogonal matrices tested or not
saveHhat = False # If we should save Hhat or not
saveSing = True # If save the singular values of \hat{H}V
saveGauss = False # If true, save the singular values and leverage scores of GV, G is Gaussian
saveGaussDiag = True # If true, save the singular values and lev scores of diag(g)*\hat{H}V, g Gaussian vector
pathPlots = "/Users/mmartine/Library/Mobile Documents/com~apple~CloudDocs/Documents/Documents - Mariana’s MacBook Pro/EPFL/Block HRHT/Figures/ExperimentsLeverageScores/TestMatricesStructure/"
tests = [1,  2,  3,  4,  5,  6,  7,  8,  9, 10,
        11, 12, 13, 14, 15, 16, 17, 18, 19,
        31, 32, 33, 34, 36, 37, 38, 39] # matrices to test from createTestMatrices.py
#tests = [31] # matrices to test from createTestMatrices.py

if rank == 0:
    # Create the test matrices and their labels
    ##########
    listMat, listDes = createTestMatrices(m,n, tests = tests)
    ## Define identity matrix to use
    I = np.eye(n)
    print("\n\n\n")

comm.Barrier()

def createPreconditioner(type, nExp, seed = 166297):
    '''
    Depending on the type wanted creates a preconditioner.
    Returns a list of the type of random matrices asked and
    the string to save the necessary files
    '''
    mats = []
    if type == 'randHadamard' or type == 'rHad':
        sF = ''
        for i in range(nExp):
            H_hat = c_randHadamard(A = np.eye(m), m = m, n = m, comm = comm, seedLocal=seed + 342*i)
            mats += [H_hat]
    elif type == 'Gauss' or type == 'g':
        sF = "Gauss"
        for i in range(nExp):
            np.random.seed(166297 + nExp)
            mats += [1/sqrt(r)*np.random.normal(size=(r,m))]
    elif type == 'dGaussHat' or type == 'dG':
        sF = 'dGaussHat'
        for i in range(nExp):
            np.random.seed(1297*i)
            print("Starting to create the Hadamard matrix")
            H_hat = c_randHadamard(A = np.eye(m), m = m, n = m, comm = comm, seedLocal=seed + 342*i)
            print("Starting to assemble")
            mats += [1/sqrt(r)*np.diag(np.random.normal(size = r))@H_hat]
    return mats, sF
        
H_hats, sF_hats = createPreconditioner('randHadamard', nExp)
#H_hat = c_randHadamard(A = np.eye(m), m = m, n = m, comm = comm)
# if rank == 0 and saveHhat:
#     _, S_hhat, _ = svd(H_hat, full_matrices = False)
#     np.savetxt('./data/S_hhat_' + str(size) + '.csv', S_hhat, delimiter= ",")


def levAnalysis(V, mat, saveSing = False):
    '''
    Leverage scores and row norms analysis. Returns
    a list with: 
         - orthogonality loss of the preconditioned matrix
         - gap in the leverage scores of the original matrix
         - gap in the leverage scores of the preconditioned matrix
         - gap in the ROW NORMS of the preconditioned matrix
    If saveSing is set to true also save the singular values of the preconditioned matrix and
    the singular values of the hashed preconditioned matrix.
    Mat can be either the block randomized Hadamard transform, a Gaussian matrix
    or diagonal Gaussian times block randomized Hadamard.
    '''
    lev_V = lev_scoresi(V)
    levGap_V = np.max(lev_V) - np.min(lev_V)
    U = mat@V
    orthLoss_U = norm(U.T@U - I, tNorm)/norm(I, tNorm)
    if saveSing:
        UU, SU, _ = svd(U, full_matrices=False)
        S = s_hashing(l, r, s = s)
        _, hashSU, _ = svd(S@U, full_matrices = False)
    else:
        UU, _, _ = svd(U, full_matrices=False)
    lev_U = lev_scoresi(UU)
    levGap_U = np.max(lev_U) - np.min(lev_U)
    norms_U = lev_scoresi(U)
    normsGap_U = np.max(norms_U) - np.min(norms_U)
    data_U = [ orthLoss_U, levGap_V, levGap_U, normsGap_U ]
    if saveSing:
        return data_U, SU.tolist(), hashSU.tolist()
    else:
        return data_U, [], []

def testMatrices(listMat, type):
    '''
    Function to compute the necessary outputs given the type of matrix we want. Type can be
    randHadamard, Gauss, dGaussHat
    '''
    if type == 'randHadamard' or type == 'rHad':
        mats, sF = H_hats, sF_hats
    elif type == 'Gauss' or type == 'g':
        mats, sF = createPreconditioner('Gauss', nExp)
    elif type == 'dGaussHat' or type == 'dG':
        mats, sF = createPreconditioner('dGaussHat', nExp)
    # Use the levAnalysis function to get the desired information
    data = dict()
    data["m"] = m
    data["n"] = n
    data["p"] = size
    data["l"] = l
    data["tests"] = tests
    data["test desc"] = listDes
    data["nExp"] = nExp
    dataSU = dict()
    dataSU["m"] = m
    dataSU["n"] = n
    dataSU["p"] = size
    dataSU["l"] = l
    dataSU["tests"] = tests
    dataSU["test desc"] = listDes
    dataSU['nExp'] = nExp
    datahashSU = dict()
    datahashSU["m"] = m
    datahashSU["n"] = n
    datahashSU["p"] = size
    datahashSU["l"] = l
    datahashSU["tests"] = tests
    datahashSU["test desc"] = listDes
    datahashSU['nExp'] = nExp
    for i in range(len(listMat)):
        print("Lev analysis for test matrix: ", tests[i])
        V = listMat[i]
        data["V" + str(tests[i])] = []
        dataSU["V" + str(tests[i])] = []
        datahashSU["V" + str(tests[i])] = []
        for k in range(nExp):
            mat = mats[k]
            data_Ui, SU, hashSU = levAnalysis(V, mat, saveSing = saveSing)
            data["V" + str(tests[i])] += [data_Ui]
            dataSU["V" + str(tests[i])] += [SU]
            datahashSU["V" + str(tests[i])] += [hashSU]
    # Save the information regarding the leverage scores
    with open('./data/levGap' + sF + str(size) + '.json', 'w') as f:
        json.dump(data, f, indent = 4)
    f.close()
    # If asked, save the data regarding the singular values
    if saveSing:
        with open('./data/dataSU' + sF + '_' + str(size) + '.json', 'w') as f:
            json.dump(dataSU, f, indent = 4)
        f.close()
        with open('./data/datahashSU' + sF + '_' + str(size) + '.json', 'w') as f:
            json.dump(datahashSU, f, indent = 4)
        f.close()

comm.Barrier()

if rank == 0 and saveRandHad:
    testMatrices(listMat, 'randHadamard')

if rank == 0 and saveGauss:
    # Use the levAnalysis function to get the desired information
    testMatrices(listMat, 'Gauss')

if rank == 0 and saveGaussDiag:
    testMatrices(listMat, 'dGaussHat')

if rank == 0 and saveOrt:
    cmap = cmr.wildfire  
    plt.figure()
    plt.imshow(H_hat)
    plt.colorbar()
    plt.title("$\hat{H}$")
    plt.savefig(pathPlots + "H_hat" + str(size) + ".png")
    i_S = [1, 2, 3, 4, 5, 6, 7, 8, 9,
         11, 12, 13, 14, 15]
    for k in range(len(i_S)):
        i = i_S[k]
        V = listMat[k]
        U = H_hat@V
        U[np.abs(U) < 1e-13] = 0.0
        V[np.abs(V) < 1e-13] = 0.0
        # Imshow original matrix
        qV = np.quantile(np.abs(V.flatten()), 0.75) # Plot quantiles because otherwise most entries are too small
        plt.figure()
        plt.imshow(V, cmap = cmap, vmax = qV, vmin = -qV, aspect = 0.75, extent = (0, V.shape[1], V.shape[0], 0) )
        plt.title("$V" + "_{"+ str(i) + "}$")
        plt.colorbar()
        plt.savefig(pathPlots + "V" + str(i) + ".png")
        # Imshow transformed matrix
        qU = np.quantile(np.abs(U.flatten()), 0.75) # Plot quantiles because otherwise most entries are too small
        plt.figure()
        plt.imshow(U, cmap = cmap, vmax = qU, vmin = -qU, aspect = 0.75, extent = (0, U.shape[1], U.shape[0], 0) )
        plt.title("$\hat{H}V" + "_{"+ str(i) + "}$")
        plt.colorbar()
        plt.savefig(pathPlots + "HV" + str(i) + "_p" + str(size) + ".png")
        # # Show the sparsity pattern
        # Of V
        plt.figure()
        plt.spy(V, aspect = 0.75, extent = (0, V.shape[1], V.shape[0], 0) )
        plt.title("Sparsity pattern of " + "$V" + "_{"+ str(i) + "}$")
        plt.savefig(pathPlots + "V_sparsity_" + str(i) + ".png")
        # Of U
        plt.figure()
        plt.spy(U, aspect = 0.75, extent = (0, U.shape[1], U.shape[0], 0) )
        plt.title("Sparsity pattern of " + "$\hat{H}V" + "_{"+ str(i) + "}$")
        plt.savefig(pathPlots + "HV" + str(i) + "sparsity_p" + str(size) + ".png")
        plt.close("all")




