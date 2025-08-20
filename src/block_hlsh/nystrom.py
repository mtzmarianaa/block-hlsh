# NYSTROM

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
import scipy
import scipy.sparse
from hlsh import *
from numpy.linalg import svd, qr, cholesky, eig, eigh, matrix_rank
import pdb
import matplotlib.pyplot as plt
from mpi4py import MPI
import time
import math
from math import sqrt
from scipy.linalg import hadamard, pinv, inv
from threadpoolctl import threadpool_info, threadpool_limits
from copy import deepcopy

# We allow parallelism in numpy operations
from os import environ, cpu_count
threads_to_use = cpu_count()
environ['OMP_NUM_THREADS'] = str(threads_to_use)


#############################################
###### TSQR

def block_diag_matmul(A_diag0, A_diag1, B):
    result = np.zeros((A_diag0.shape[0] + A_diag1.shape[0], B.shape[1]))
    result[:A_diag0.shape[0]] = A_diag0 @ B[:A_diag0.shape[1]]
    result[A_diag0.shape[0]:] = A_diag1 @ B[A_diag0.shape[1]:]
    return result

## tsqr implementation, 
def run_tsqr(A_local, comm):
    rank = comm.Get_rank()
    size = comm.Get_size()
    k = int(np.log2(size))
    # Local QR decomposition
    Q_local, R_local = np.linalg.qr(A_local)
    for i in range(k):
        # butterfly reduction
        partner = rank ^ (1 << i)
        R_partner = comm.sendrecv(R_local, dest=partner) 
        Q_partner = comm.sendrecv(Q_local, dest=partner)
        if rank < partner:
            R_stacked = np.vstack([R_local, R_partner])
        else:
            R_stacked = np.vstack([R_partner, R_local])
        Q_prime_local, R_local = np.linalg.qr(R_stacked)
        if rank < partner:
            Q_local = block_diag_matmul(Q_local, Q_partner, Q_prime_local)
        else:
            Q_local = block_diag_matmul(Q_partner, Q_local, Q_prime_local)
      
        comm.Barrier()
        # synchronize at the end of each level

    Q_global = Q_local
    R_global = R_local
    return Q_global, R_global 


#############################################
###### RANDOMIZED NYSTROM APPROXIMATION FOR PD MATRICES

# ## run the nystrom low rank approximation algorithm

# ## run the nystrom low rank approximation algorithm
# def run_nystrom(A: np.array, l: int, k, s: int = 1, 
#                 sketching: str = 'bhlsh', 
#                 seedLocal: int = 166297, 
#                 seedGlobal: int = 257, 
#                 rotLevel: int = 5,
#                 test_mode = False,
#                 memorized_decompositions = None,
#                 shift = 0.0):
#     '''
#     Two sided randomized Nystrom approximation for symmetric positive definite matrices.

#     :param A: matrix to sketch
#     :param l: sketching dimension INT
#     :param k: desired rank for the low rank approximation or LIST of ranks if test_mode activated
#     :param s: parameter for s-hashing INT
#     :param sketching: type of sketching matrix to use options: 'gaussian', 'bhlsh'
#     :param seedLocal: local seed, specifically for the block hlsh sketching matrix
#     :param seedGlobal: global seed, specifically for the block hlsh sketching matrix
#     :param test_mode: if test mode activated try differen l, s, k, just one svd per s and l
#     '''
#     sketching = sketching.lower()
#     n = A.shape[0]
#     A = A + shift * np.eye(n) # we shift the matrix to make it positive definite, this is necessary for the Nystrom approximation
#     # set up mpi
#     comm = MPI.COMM_WORLD
#     rank = comm.Get_rank()
#     P = comm.Get_size()
#     if(not test_mode and type(k) != int):
#         raise ValueError("You're not in testing mode, just one desired rank possible")

#     ## If the sketching matrix is a Gaussian then sample it here once. Split kernel matrix into blocks
#     if sketching != 'bhlsh' and sketching != 'bd-hrht' and sketching != 'gaussian':   
#         print(f"Unknown sketching matrix type: {sketching}")  
#         MPI.Finalize()

#     ## distribute A among all processors
#     ## we run over 2 gigabytes, so we have to use isend and irecv instead of scatter unfortunately
#     ## A_ij = grid_comm.scatter(A_blocks)

#     if sketching == "gaussian":
#         Ai = np.zeros((n//P, n), dtype = np.float64) # we will receive the rows of A
#         A_T = deep_transpose(A, n) # we need the transpose of A for the Gaussian sketching matrix
#         comm.Scatterv(A_T, Ai, root = 0) # distribute the rows of A
#         np.random.seed(seedGlobal + rank) # set the global seed for the Gaussian sketching matrix
#         Omega_i = (1/sqrt(l))*np.random.normal(size=(l, n//P)) # we will receive the rows of the sketching matrix
#         Omega = (1/sqrt(l))*np.random.normal(size=(l, n)) # we will receive the rows of the sketching matrix
    
#     ## now we can start with the algorithm
#     start_time = time.time()
#     ## step 1: Compute C
#     if sketching == "bhlsh":
#         ### CHANGE HERE WITH OUR BLOCK HLSH CODE, side = 'right'
#         C = c_hrht(A, n, n, l, comm, s, seedLocal, seedGlobal, side = 'right', rotLevel = rotLevel)
#         C_j = np.zeros((n//P, l), dtype = np.float64)
#         # print("After c_hrht C.shape: ", C.shape, " C_j shape: ", C_j.shape)
#         comm.Scatterv(C, C_j, root = 0)
#     elif sketching == 'bd-hrht':
#         C = bd_hrht(A, n, n, l, comm, s, seedLocal, seedGlobal, side = 'right', rotLevel = rotLevel)
#         C_j = np.zeros((n//P, l), dtype = np.float64)
#         comm.Scatterv(C, C_j, root = 0)
#     else: 
#         ### ELSE OMEGA IS A GAUSSIAN (KEEP THIS)
#         # C_i_T = Omega_i @ Ai
#         # C_i = np.reshape( deep_transpose(C_i_T, n), (n, l)) # we need the transpose of C_i for the allreduce operation
#         # C = np.zeros_like(C_i)
#         # comm.Reduce(C_i, C, op = MPI.SUM, root = 0) # we sum the rows of C_i to get C_ij
#         C = A@Omega.T
#         C_j = np.zeros((n//P, l), dtype = np.float64) # we will receive the rows of C
#         comm.Scatterv(C, C_j, root = 0)
#     step_1_time = time.time()

#     ## step 2: compute B
#     if sketching == "bhlsh":
#         B = c_hrht(C, n, l, l, comm, s, seedLocal, seedGlobal, side = 'left', rotLevel = rotLevel)
#         B = comm.bcast(B, root = 0)
#     elif sketching == 'bd-hrht':
#         B = bd_hrht(C, n, l, l, comm, s, seedLocal, seedGlobal, side = 'left', rotLevel = rotLevel)
#         B = comm.bcast(B, root = 0)
#     else:
#         ### ELSE OMEGA IS A GAUSSIAN
#         # C_j = np.zeros((n//P, l), dtype = np.float64)
#         # comm.Scatterv(C, C_j, root = 0)
#         # B_i = Omega_i @ C_j
#         # B = np.zeros((l, l), dtype = np.float64)
#         # comm.Allreduce(B_i, B, op = MPI.SUM) # we sum the rows of B_i to get B_ij
#         B = Omega@C
        
#     step_2_time = time.time()

#     ####### AFTER THIS IT'S ALL THE SAME, KEEP
#     ## step 3: compute truncated rank-k eigen decomposition of B
#     k_max = k
#     if(type(k) != int):
#         k_max = k[-1]
#     # print("Loss of symmetry in 2 norm = ", norm(B - B.T, 2), " frobenius norm = ", norm(B - B.T, 'fro'))    

#     eigenvalues, eigenvectors = eigh(B)
#     idx = eigenvalues.argsort()[::-1] # sort by largest eignevalue (eigh returns them in ascending order)
#     eigenvalues = eigenvalues[idx][:k_max]
#     eigenvectors = eigenvectors[:, idx][:, :k_max]
#     step_3_time = time.time()
#     ## step 4: compute B_k^*
#     B_k_pinv =  (eigenvectors * (1 / eigenvalues)) @ eigenvectors.T # this is equivalent to: eigenvectors @ np.diag(1.0 / eigenvalues) @ eigenvectors.T
#     B_k_pinv = np.nan_to_num(B_k_pinv, nan=0.0, posinf=0.0, neginf=0.0) # replace NaN and inf values with 0
#     step_4_time = time.time()
#     ## step 5: compute the QR factorization of C. because its already distributed, we can immediately use tsqr.
#     Q, R = run_tsqr(C_j, comm) # we use the column communicator from before. this means that all processors in the whole grid will have Q and R at the end.
#     # print("Rank: ", rank, " C_j shape: ", C_j.shape, " Q shape: ", Q.shape, " R shape: ", R.shape)
#     step_5_time = time.time()
#     ## step 6: compute eigendecomposition
#     RBkR = R @ B_k_pinv @ R.T
#     S, U_k = eigh(RBkR)
#     step_6_time = time.time()
#     ## step 7: compute U_hat_k
#     U_hat = Q @ U_k
#     step_7_time = time.time()
#     ## step 8: assemble the low rank approximation, we dont do it because it is very slow and we dont need to assemble the matrix here
#     #  A_Nyst_k = (U_hat_k * lambdas_k) @ U_hat_k.T 
#     end_time = time.time()


#     if test_mode == False:
#         return U_hat, S
#     elif memorized_decompositions is None: 
#         print("No memorized decompositions provided, initializing empty dictionary")
#         memorized_decompositions = {} # Initialize dictionary to save results

#     ## calcuate the error and norms, here we dont apply a threadlimit, because otherwise svd will take forever on large matrices (thats the whole point of the project)
#     if rank == 0:
#         if test_mode:
#             if(type(k) == int ):
#                 k = [k] # We only want to test one rank but we need an iterable data type here
#             # Otherwise we have a list of ranks to try out
#             # Try with jax because it's faster
#             try:
#                 from jax.numpy.linalg import svd
#             except:
#                 print("jax is not available, falling back to numpy svd")
#                 from numpy.linalg import svd
#             ## we do it like this so we dont have to call svd multiple times (if we used the helper functions above)
#             # we save decompositions temporarily, so we dont have to recompute, because svd on big matrices takes a very long time
#             # care has to be taken, we only shuffle at the beginning, so we are sure that we actually have the correct data here
#             # this allows us to try more values of l, and different sketching matrices and only compute one svd afterwards
#             try:
#                 A_U, A_singular_values, A_Vh = memorized_decompositions["A_decomposition"]
#                 A_nuclear_norm = memorized_decompositions["A_nuclear_norm"]
#                 A_spectral_norm = memorized_decompositions["A_spectral_norm"]
#             except:
#                 A_U, A_singular_values, A_Vh = svd(A, full_matrices=False, compute_uv=True, hermitian=False) # svd not saved, compute it
#                 A_nuclear_norm = np.sum(A_singular_values)
#                 A_spectral_norm = np.max(A_singular_values)
#                 memorized_decompositions["A_decomposition"] = (A_U, A_singular_values, A_Vh) # Saved
#                 memorized_decompositions["A_nuclear_norm"] = A_nuclear_norm
#                 memorized_decompositions["A_spectral_norm"] = A_spectral_norm
#                 for i in range(len(k)):
#                     ki = k[i]
#                     memorized_decompositions["A_best_rank_k_nuclear_error"][i] = sqrt( np.sum( A_singular_values[-(n - ki):]**2 ) ) / A_nuclear_norm 
#                     memorized_decompositions["A_best_rank_k_spectral_error"][i] = A_singular_values[ki + 1] / A_spectral_norm

#             # ITERATE through the possible ranks we want to compute
#             memorized_decompositions["A_rank_k_nuclear_error"] = np.zeros((len(k), ))
#             memorized_decompositions["A_rank_k_spectral_error"] = np.zeros((len(k), ))
#             for i in range(len(k)):
#                 ki = k[i] # Desired rank
#                 if( ki <= U_hat.shape[1] ):
#                     A_Nyst_k = (U_hat[:, 0:ki] * S[0:ki]) @ (U_hat[:, 0:ki]).T # Rank ki approximation via Nystrom
#                     memorized_decompositions["A_rank_k_nuclear_error"][i] = norm(A - A_Nyst_k, 'fro') / A_nuclear_norm 
#                     memorized_decompositions["A_rank_k_spectral_error"][i] = norm(A - A_Nyst_k, 2) / A_spectral_norm
#                     print("Nystrom error 2 norm for rank ", ki, " = ", memorized_decompositions["A_rank_k_spectral_error"][i],
#                         " and nuclear norm = ", memorized_decompositions["A_rank_k_nuclear_error"][i], 
#                         " | best error 2 norm = ", memorized_decompositions["A_best_rank_k_spectral_error"][i],
#                         " and best nuclear norm = ", memorized_decompositions["A_best_rank_k_nuclear_error"][i], )
#         step_7_time = time.time()
#         print("\n\nOverall time: " , end_time - start_time, "   | Time sketch C ", step_1_time - start_time, "   | Time sketch B ", step_2_time - step_1_time, 
#                 "   | Time chol + solve or eigenvalues ", step_3_time - step_2_time, "   | Time tsqr ", step_4_time - step_3_time, 
#                 "   | Time get U ", step_5_time - step_4_time, " | Time eigendecomposition ", step_6_time - step_5_time,
#                 "   | Time get errors ", step_7_time - step_6_time, "\n\n\n")
    
#     comm.Barrier() ## we wait at the end of the function
#     return memorized_decompositions




#     # eigenvalues, eigenvectors = eigh(B)
#     # idx = eigenvalues.argsort()[::-1] # sort by largest eignevalue (eigh returns them in ascending order)
#     # eigenvalues = eigenvalues[idx][:k_max]
#     # eigenvectors = eigenvectors[:, idx][:, :k_max]
#     # step_3_time = time.time()
#     # ## step 4: compute B_k^*
#     # eigenvalues_inv = np.zeros_like(eigenvalues)
#     # eigenvalues_inv[eigenvalues > 1e-30] = 1.0 / eigenvalues[eigenvalues > 1e-30] # avoid division by zero
#     # B_k_pinv =  (eigenvectors * eigenvalues_inv) @ eigenvectors.T  # this is equivalent to: eigenvectors @ np.diag(1.0 / eigenvalues) @ eigenvectors.T
#     # B_k_pinv = np.nan_to_num(B_k_pinv, nan=0.0, posinf=0.0, neginf=0.0) # replace NaN and inf values with 0
#     # step_4_time = time.time()
#     # ## step 5: compute the QR factorization of C. because its already distributed, we can immediately use tsqr.
#     # Q, R = run_tsqr(C_j, comm_tsqr) # we use the column communicator from before. this means that all processors in the whole grid will have Q and R at the end.
#     # # print("Rank: ", rank, " C_j shape: ", C_j.shape, " Q shape: ", Q.shape, " R shape: ", R.shape)
#     # step_5_time = time.time()
#     # ## step 6: compute eigendecomposition
#     # RBkR = R @ B_k_pinv @ R.T
#     # lambdas_k, U_k = eigh(RBkR)
#     # step_6_time = time.time()
#     # ## step 7: compute U_hat_k
#     # U_hat_k = Q @ U_k
#     # step_7_time = time.time()
#     # ## step 8: assemble the low rank approximation, we dont do it because it is very slow and we dont need to assemble the matrix here
#     # #  A_Nyst_k = (U_hat_k * lambdas_k) @ U_hat_k.T 
#     # end_time = time.time()


def run_nystrom(A: np.array, l: int, k, s: int = 1, 
                sketching: str = 'bhlsh', 
                seedLocal: int = 166297, 
                seedGlobal: int = 257, 
                rotLevel: int = 5,
                test_mode = False,
                shift = 3*1e-11,
                memorized_decompositions = {} ):
    '''
    Two sided randomized Nystrom approximation for symmetric positive definite matrices.

    :param A: matrix to sketch
    :param l: sketching dimension INT
    :param k: desired rank for the low rank approximation or LIST of ranks if test_mode activated
    :param s: parameter for s-hashing INT
    :param sketching: type of sketching matrix to use options: 'gaussian', 'bhlsh'
    :param seedLocal: local seed, specifically for the block hlsh sketching matrix
    :param seedGlobal: global seed, specifically for the block hlsh sketching matrix
    :param test_mode: if test mode activated try differen l, s, k, just one svd per s and l
    '''
    sketching = sketching.lower()
    n = A.shape[0]
    A_original = deepcopy(A)
    A = np.ascontiguousarray( A + shift*np.eye(n, dtype = np.float64), dtype = np.float64 ) # Add a small shift to the diagonal to avoid numerical issues
    # set up mpi
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    P = comm.Get_size()
    p = int(math.sqrt(P))
    if ( p**2 != P or 2**(int(math.log2(p))) != p) and sketching == "gaussian":
        MPI.Finalize()
        raise ValueError("You need to launch a square of a power of two number of processors, but you launched {P} processes. Recommended values: 4, 16, 64")
    if(not test_mode and type(k) != int):
        raise ValueError("You're not in testing mode, just one desired rank possible")

    # set up cartesian sqrt(P) x sqrt(P) grid communicator in case of gaussian sketching
    if sketching == "gaussian":
        dims = [p,p]
        grid_comm = comm.Create_cart(dims)
        coords = grid_comm.Get_coords(rank)
        # set up row and column communicators
        row_comm = comm.Split(color=coords[0], key=coords[1])
        col_comm = comm.Split(color=coords[1], key=coords[0])
        n_local = n // dims[0]

    ## If the sketching matrix is a Gaussian then sample it here once. Split kernel matrix into blocks
    if rank == 0:       
        # sample gaussian ONCE on the root processor
        if sketching =="gaussian":
            A_blocks = [np.hsplit(row, dims[1]) for row in np.vsplit(A, dims[0])]
            A_blocks = [block for row in A_blocks for block in row]
            Omega_blocks = np.array_split(1/math.sqrt(l) * np.random.normal(size=(l,n)), p, axis=1)
        elif sketching != 'bhlsh' and sketching != 'bd-hrht':
            MPI.Finalize()
            raise ValueError(f"Unknown sketching matrix type: {sketching}")
    
    ## set up the variables as none on other ranks
    else:
        A = None
        A_blocks = None
        if sketching == "gaussian":
            Omega_blocks = None

    ## distribute A among all processors
    ## we run over 2 gigabytes, so we have to use isend and irecv instead of scatter unfortunately
    ## A_ij = grid_comm.scatter(A_blocks)

    if sketching == "gaussian":
        requests = []
        if rank == 0:
            for i, block in enumerate(A_blocks):
                block = np.ascontiguousarray(block)
                if i == 0:
                    A_ij = block
                else:
                    req = comm.Isend(block, dest=i)
                    requests.append(req)
        else:
            A_ij = np.empty((n_local, n_local), dtype=np.float64)
            req = comm.Irecv(A_ij, source=0)
            requests.append(req)
        MPI.Request.Waitall(requests)

    ### If Gaussian option chosen then also distribute the sketching matrix
    ### We don't have to do this for bhlsh because we sketch on the fly
    if sketching == "gaussian":
        Omega_blocks = comm.bcast(Omega_blocks, root=0) # this could be done more efficiently, but we think the performance gain is negligable for now
        Omega_i = Omega_blocks[coords[0]]
        Omega_j = Omega_blocks[coords[1]]
    
    ## now we can start with the algorithm
    start_time = time.time()
    ## step 1: Compute C
    if sketching == "bhlsh":
        ### CHANGE HERE WITH OUR BLOCK HLSH CODE, side = 'right'
        C = c_hrht(A, n, n, l, comm, s, seedLocal, seedGlobal, side = 'right', rotLevel = rotLevel)
        # if rank == 0:
        #     SA = np.linalg.svd(A, full_matrices = False, compute_uv = False)
        #     SC = np.linalg.svd(C, full_matrices = False, compute_uv = False)
        #     print( "Singular values of A: ", SA , "\n" )
        #     print( "Singular values of C: ", SC )
        C_j = np.zeros((n//P, l), dtype = 'float')
        # print("After c_hrht C.shape: ", C.shape, " C_j shape: ", C_j.shape)
        comm.Scatterv(C, C_j, root = 0)
    elif sketching == 'bd-hrht':
        C = bd_hrht(A, n, n, l, comm, s, seedLocal, seedGlobal, side = 'right', rotLevel = rotLevel)
        C_j = np.zeros((n//P, l), dtype = 'float')
        comm.Scatterv(C, C_j, root = 0)
    else: 
        ### ELSE OMEGA IS A GAUSSIAN (KEEP THIS)
        C_ij = A_ij @ Omega_j.T
        C_j = np.empty_like(C_ij)
        row_comm.Allreduce(C_ij, C_j, MPI.SUM)
    step_1_time = time.time()
    ## step 2: compute B
    if sketching == "bhlsh":
        comm_tsqr = comm
        B = c_hrht(C, n, l, l, comm, s, seedLocal, seedGlobal, side = 'left', rotLevel = rotLevel, scattered = False)
        # if rank == 0:
        #     SB = np.linalg.svd(B, compute_uv = False)
        #     print( "Singular values (", len(SB) ,") of B of shape : ", B.shape, " : ", SB )
        B = comm.bcast(B, root = 0)
    elif sketching == 'bd-hrht':
        comm_tsqr = comm
        B = bd_hrht(C_j, n, l, l, comm, s, seedLocal, seedGlobal, side = 'left', rotLevel = rotLevel, scattered = True)
        B = comm.bcast(B, root = 0)
    else:
        ### ELSE OMEGA IS A GAUSSIAN (KEEP THIS)
        comm_tsqr = col_comm
        B_ij = Omega_i @ C_ij
        B = np.empty_like(B_ij)
        grid_comm.Allreduce(B_ij, B, MPI.SUM)
    step_2_time = time.time()
    
    ####### AFTER THIS IT'S ALL THE SAME, KEEP
    ## step 3: compute truncated rank-k eigen decomposition of B
    k_max = k
    if(type(k) != int):
        k_max = l
    eigenvalues, eigenvectors = eigh(B)
    idx = eigenvalues.argsort()[::-1] # sort by largest eignevalue (eigh returns them in ascending order)
    eigenvalues = eigenvalues[idx][:k_max]
    eigenvectors = eigenvectors[:, idx][:, :k_max]
    step_3_time = time.time()
    ## step 4: compute B_k^*
    B_k_pinv =  (eigenvectors * (1 / eigenvalues)) @ eigenvectors.T  # this is equivalent to: eigenvectors @ np.diag(1.0 / eigenvalues) @ eigenvectors.T
    B_k_pinv = np.nan_to_num(B_k_pinv, nan=0.0, posinf=0.0, neginf=0.0) # replace NaN and inf values with 0
    step_4_time = time.time()
    ## step 5: compute the QR factorization of C. because its already distributed, we can immediately use tsqr.
    Q, R = run_tsqr(C_j, comm_tsqr) # we use the column communicator from before. this means that all processors in the whole grid will have Q and R at the end.
    # print("Rank: ", rank, " C_j shape: ", C_j.shape, " Q shape: ", Q.shape, " R shape: ", R.shape)
    step_5_time = time.time()
    ## step 6: compute eigendecomposition
    RBkR = R @ B_k_pinv @ R.T
    lambdas_k, U_k = eigh(RBkR)
    idx = lambdas_k.argsort()[::-1]
    U_k = U_k[:, idx] # sort by largest eigenvalue (eigh returns them in ascending order)
    lambdas_k = lambdas_k[idx] - shift # sort by largest eigenvalue (eigh returns them in ascending order)
    lambdas_k[lambdas_k < 0.0] = 0.0
    step_6_time = time.time()
    ## step 7: compute U_hat_k
    U_hat_k = Q @ U_k
    step_7_time = time.time()
    ## step 8: assemble the low rank approximation, we dont do it because it is very slow and we dont need to assemble the matrix here
    #  A_Nyst_k = (U_hat_k * lambdas_k) @ U_hat_k.T 
    end_time = time.time()
    
    if(not test_mode):
        comm.Barrier() 
        return U_hat_k[:, 0:k], lambdas_k[0:k] # Just return the unassembled low rank decomposition
    # else: 
    #     memorized_decompositions = {} # Initialize dictionary to save results

    ## calcuate the error and norms, here we dont apply a threadlimit, because otherwise svd will take forever on large matrices (thats the whole point of the project)
    if rank == 0:
        if test_mode:
            if(type(k) == int ):
                k = [k] # We only want to test one rank but we need an iterable data type here
            # Otherwise we have a list of ranks to try out
            # Try with jax because it's faster
            try:
                from jax.numpy.linalg import svd
            except:
                print("jax is not available, falling back to numpy svd")
                from numpy.linalg import svd
            ## we do it like this so we dont have to call svd multiple times (if we used the helper functions above)
            # we save decompositions temporarily, so we dont have to recompute, because svd on big matrices takes a very long time
            # care has to be taken, we only shuffle at the beginning, so we are sure that we actually have the correct data here
            # this allows us to try more values of l, and different sketching matrices and only compute one svd afterwards
            try:
                print("memorized decompositions for deterministic errors known")
                A_U, A_singular_values, A_Vh = memorized_decompositions["A_decomposition"]
                A_nuclear_norm = memorized_decompositions["A_nuclear_norm"]
                A_spectral_norm = memorized_decompositions["A_spectral_norm"]
            except:
                A_U, A_singular_values, A_Vh = svd(A, full_matrices=False, compute_uv=True, hermitian=False) # svd not saved, compute it
                A_singular_values = A_singular_values - shift
                A_nuclear_norm = np.sum(A_singular_values)
                A_spectral_norm = np.max(A_singular_values)
                memorized_decompositions["A_decomposition"] = (A_U, A_singular_values, A_Vh) # Saved
                memorized_decompositions["A_nuclear_norm"] = A_nuclear_norm
                memorized_decompositions["A_spectral_norm"] = A_spectral_norm

            # ITERATE through the possible ranks we want to compute
            memorized_decompositions["A_best_rank_k_nuclear_error"] = np.zeros((len(k), ))
            memorized_decompositions["A_best_rank_k_spectral_error"] = np.zeros((len(k), ))
            memorized_decompositions["A_rank_k_nuclear_error"] = np.zeros((len(k), ))
            memorized_decompositions["A_rank_k_spectral_error"] = np.zeros((len(k), ))
            for i in range(len(k)):
                ki = k[i] # Desired rank
                if( ki <= U_hat_k.shape[1] ):
                    # print(lambdas_k[0:ki])
                    # print(A_singular_values[0:len(lambdas_k)])
                    # A_Nyst_k = (U_hat_k[:, 0:ki] * (lambdas_k[0:ki] + shift)) @ (U_hat_k[:, 0:ki]).T # Rank ki approximation via Nystrom
                    # Difference_singular_values_svd = svd((A - A_Nyst_k), full_matrices=False, compute_uv=False, hermitian=False) # Error from Nystrom
                    lambdas_full = np.zeros((n,), dtype = np.float64)
                    lambdas_full[:ki] = lambdas_k[0:ki]
                    Difference_singular_values_svd = np.sort( np.abs( lambdas_full - A_singular_values ) )[::-1] # Error from Nystrom
                    # print("Difference singular values: ", Difference_singular_values_svd)
                    memorized_decompositions["A_best_rank_k_nuclear_error"][i] = sqrt( np.sum( A_singular_values[(ki+2):]**2 )) / A_nuclear_norm
                    memorized_decompositions["A_best_rank_k_spectral_error"][i] = A_singular_values[ki] / A_spectral_norm
                    memorized_decompositions["A_rank_k_nuclear_error"][i] = sqrt( np.sum( Difference_singular_values_svd**2 ) ) / A_nuclear_norm 
                    memorized_decompositions["A_rank_k_spectral_error"][i] = Difference_singular_values_svd[0] / A_spectral_norm
                    print("Nystrom error 2 norm for rank ", ki, " = ", memorized_decompositions["A_rank_k_spectral_error"][i],
                        " and spectral norm = ", memorized_decompositions["A_rank_k_nuclear_error"][i], 
                        " | best error 2 norm = ", memorized_decompositions["A_best_rank_k_spectral_error"][i],
                        " and best nuclear norm = ", memorized_decompositions["A_best_rank_k_nuclear_error"][i] )
        # print("\n\nOverall time: " , end_time - start_time, "   | Time sketch C ", step_1_time - start_time, "   | Time sketch B ", step_2_time - step_1_time, 
        #         "   | Time eigenvalues ", step_3_time - step_2_time, "   | Time inverse diagonal ", step_4_time - step_3_time, 
        #         "   | Time tsqr ", step_5_time - step_4_time, " | Time eigendecomposition ", step_6_time - step_5_time,
        #         "   | Time matrix multiply for U_hat ", step_7_time - step_6_time, "\n\n\n")
    
    comm.Barrier() ## we wait at the end of the function
    return memorized_decompositions





    #     # Nystrom via cholsky if possible
    # S = None
    # U_hat = None
    # U = None
    # Q = None
    # Z = None
    # lambdas = None
    # flag_chol = True

    # if rank == 0:
    #     k_max = min(k_max, l) # we cannot compute more than l eigenvalues

    #     try: 
    #         L = np.linalg.cholesky(B)
    #         Z = np.linalg.solve_triangular(L, C.T, lower = True).T
    #         step_3_time = time.time()
    #     except:
    #         lambdas, U = np.linalg.eigh(B)
    #         lambdas = lambdas - shift
    #         lambdas[lambdas < 0] = 0.0
    #         step_3_time = time.time()
    #         flag_chol = False
    
    # if flag_chol:
    #     Z_j = np.zeros((n//P, l), dtype = np.float64) # we will receive the rows of Z
    #     step_4_time = time.time()
    #     comm.Scatterv(Z, Z_j, root = 0)
    #     Q, R = run_tsqr(Z_j, comm)
    #     if rank == 0:
    #         U, s, _ = svd(R, full_matrices=False, compute_uv=True)
    #         step_5_time = time.time()
    #         S = s[0:k_max]**2
    #         S = S - shift
    #         S[S < 0] = 0.0 # we set negative eigenvalues to 0
    #         U_hat = Q@U[:, 0:k_max]
    #         step_6_time = time.time()
    # else:
    #     C_j = np.zeros((n//P, l), dtype = np.float64)
    #     comm.Scatterv(C, C_j, root = 0)
    #     step_4_time = time.time()
    #     Q, R = run_tsqr(C_j, comm)
    #     step_5_time = time.time()
    #     if rank == 0:
    #         S = lambdas[:k_max]
    #         U_hat = Q@U[:, :k_max]
    #         step_6_time = time.time()

    # end_time = time.time()