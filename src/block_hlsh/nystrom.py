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

## run the nystrom low rank approximation algorithm
def run_nystrom(A: np.array, l: int, k, s: int = 1, 
                sketching: str = 'bhlsh', 
                seedLocal: int = 166297, 
                seedGlobal: int = 257, 
                rotLevel: int = 5,
                test_mode = False,
                computeDeterministicErrors = False):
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

    comm.Barrier()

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
        # MPI.Request.Waitall(requests)
        comm.Barrier()  # Ensure all processes have received their blocks before proceeding

    ### If Gaussian option chosen then also distribute the sketching matrix
    ### We don't have to do this for bhlsh because we sketch on the fly
    if sketching == "gaussian":
        Omega_blocks = comm.bcast(Omega_blocks, root=0) # this could be done more efficiently, but we think the performance gain is negligable for now
        Omega_i = Omega_blocks[coords[0]]
        Omega_j = Omega_blocks[coords[1]]
        print("Size Omega_i: ", Omega_i.shape, " Size Omega_j: ", Omega_j.shape)
    
    ## now we can start with the algorithm
    start_time = time.time()
    ## step 1: Compute C
    if sketching == "bhlsh":
        ### CHANGE HERE WITH OUR BLOCK HLSH CODE, side = 'right'
        C = c_hrht(A, n, n, l, comm, s, seedLocal, seedGlobal, side = 'right', rotLevel = rotLevel)
        C_j = np.zeros((n//P, l), dtype = 'float')
        # print("After c_hrht C.shape: ", C.shape, " C_j shape: ", C_j.shape)
        comm.Scatterv(C, C_j, root = 0)
    elif sketching == 'bd-hrht':
        C = bd_hrht(A, n, n, l, comm, s, seedLocal, seedGlobal, side = 'right')
        C_j = np.zeros((n//P, l), dtype = 'float')
        comm.Scatterv(C, C_j, root = 0)
    else: 
        ### ELSE OMEGA IS A GAUSSIAN (KEEP THIS)
        C_ij = A_ij @ Omega_j.T
        C_j = np.empty_like(C_ij)
        row_comm.Allreduce(C_ij, C_j, MPI.SUM)
    step_1_time = time.time()
    comm.Barrier()
    ## step 2: compute B
    if sketching == "bhlsh":
        comm_tsqr = comm
        B = c_hrht(C, n, l, l, comm, s, seedLocal, seedGlobal, side = 'left', rotLevel = rotLevel)
        B = comm.bcast(B, root = 0)
    elif sketching == 'bd-hrht':
        comm_tsqr = comm
        B = bd_hrht(C_j, n, l, l, comm, s, seedLocal, seedGlobal, side = 'left')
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
        k_max = min( k[-1], l )
    if not test_mode:
        print("Size of B: ", B.shape)
        eigenvalues, eigenvectors = eigh(B)
        idx = eigenvalues.argsort()[::-1] # sort by largest eignevalue (eigh returns them in ascending order)
        eigenvalues = eigenvalues[idx][:k_max]
        eigvals_inv = np.zeros_like(eigenvalues)
        eigvals_inv[eigenvalues > 1e-12] = 1/eigenvalues[eigenvalues > 1e-12]
        eigenvectors = eigenvectors[:, idx][:, :k_max]
        step_3_time = time.time()
        ## step 4: compute B_k^*
        B_k_pinv =  (eigenvectors * (eigvals_inv)) @ eigenvectors.T  # this is equivalent to: eigenvectors @ np.diag(1.0 / eigenvalues) @ eigenvectors.T
        B_k_pinv = np.nan_to_num(B_k_pinv, nan=0.0, posinf=0.0, neginf=0.0) # replace NaN and inf values with 0
        step_4_time = time.time()
        ## step 5: compute the QR factorization of C. because its already distributed, we can immediately use tsqr.
        Q, R = run_tsqr(C_j, comm_tsqr) # we use the column communicator from before. this means that all processors in the whole grid will have Q and R at the end.
        # print("Rank: ", rank, " C_j shape: ", C_j.shape, " Q shape: ", Q.shape, " R shape: ", R.shape)
        step_5_time = time.time()
        ## step 6: compute eigendecomposition
        RBkR = R @ B_k_pinv @ R.T
        lambdas_k, U_k = eigh(RBkR)
        step_6_time = time.time()
        ## step 7: compute U_hat_k
        U_hat_k = Q @ U_k
        step_7_time = time.time()
        ## step 8: assemble the low rank approximation, we dont do it because it is very slow and we dont need to assemble the matrix here
        #  A_Nyst_k = (U_hat_k * lambdas_k) @ U_hat_k.T 
        end_time = time.time()
        comm.Barrier() 
        return U_hat_k[:, 0:k], lambdas_k[0:k] # Just return the unassembled low rank decomposition
    else:
        ## step 3: compute the QR factorization of C. because its already distributed, we can immediately use tsqr.
        Q, R = run_tsqr(C_j, comm_tsqr) # we use the column communicator from before. this means that all processors in the whole grid will have Q and R at the end.
        step_3_time = time.time()
        memorized_decompositions = {} # Initialize dictionary to save results
    ## calcuate the error and norms, here we dont apply a threadlimit, because otherwise svd will take forever on large matrices (thats the whole point of the project)
        if rank == 0:
            memorized_decompositions['U_hat_k'] = len(k) * [0]
            memorized_decompositions['lambdas_k'] = len(k) * [0]
            eigenvalues, eigenvectors = eigh(B)
            k_i = l
            idx = eigenvalues.argsort()[::-1] # sort by largest eignevalue (eigh returns them in ascending order)
            eigenvalues = eigenvalues[idx][:k_i]
            eigvals_inv = np.zeros_like(eigenvalues)
            eigvals_inv[eigenvalues > 1e-12] = 1/eigenvalues[eigenvalues > 1e-12]
            eigenvectors = eigenvectors[:, idx][:, :k_i]
            step_4_time = time.time()
            ## step 4: compute B_k^*
            B_k_pinv =  (eigenvectors * (eigvals_inv)) @ eigenvectors.T  # this is equivalent to: eigenvectors @ np.diag(1.0 / eigenvalues) @ eigenvectors.T
            B_k_pinv = np.nan_to_num(B_k_pinv, nan=0.0, posinf=0.0, neginf=0.0) # replace NaN and inf values with 0
            step_5_time = time.time()
            ## step 6: compute eigendecomposition
            RBkR = R @ B_k_pinv @ R.T
            lambdas_k, U_k = eigh(RBkR)
            step_6_time = time.time()
            ## step 7: compute U_hat_k
            U_hat_k = Q @ U_k
            step_7_time = time.time()
            end_time = time.time()
            for ki in range(len(k)):
                memorized_decompositions['U_hat_k'][ki] = U_hat_k[:, 0:k_i] # Save the U_hat_k
                memorized_decompositions['lambdas_k'][ki] = lambdas_k[0:k_i]
            stepdet_time = time.time()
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
            if computeDeterministicErrors:
                try:
                    A_U, A_singular_values, A_Vh = memorized_decompositions["A_decomposition"]
                    A_nuclear_norm = memorized_decompositions["A_nuclear_norm"]
                    A_spectral_norm = memorized_decompositions["A_spectral_norm"]
                except:
                    A_U, A_singular_values, A_Vh = svd(A, full_matrices=False) # svd not saved, compute it
                    A_nuclear_norm = np.sum(A_singular_values)
                    A_spectral_norm = np.max(A_singular_values)
                    memorized_decompositions["A_decomposition"] = (A_U, A_singular_values, A_Vh) # Saved
                    memorized_decompositions["A_nuclear_norm"] = A_nuclear_norm
                    memorized_decompositions["A_spectral_norm"] = A_spectral_norm
                memorized_decompositions["A_best_rank_k_nuclear_error"] = np.zeros((len(k), ))
                memorized_decompositions["A_best_rank_k_spectral_error"] = np.zeros((len(k), ))
                for i in range(len(k)):
                    ki = k[i]
                    memorized_decompositions["A_best_rank_k_nuclear_error"][i] = sqrt( np.sum( A_singular_values[-(n - ki):] ) / A_nuclear_norm )
                    memorized_decompositions["A_best_rank_k_spectral_error"][i] = A_singular_values[ki + 1] / A_spectral_norm
            else:
                A_nuclear_norm = norm(A, 'fro')
                A_spectral_norm = norm(A)
                memorized_decompositions["A_nuclear_norm"] = A_nuclear_norm
                memorized_decompositions["A_spectral_norm"] = A_spectral_norm
            stepdet_time = time.time() - stepdet_time

            stepErr_time = time.time()
            # ITERATE through the possible ranks we want to compute
            memorized_decompositions["A_rank_k_nuclear_error"] = np.zeros((len(k), ))
            memorized_decompositions["A_rank_k_spectral_error"] = np.zeros((len(k), ))
            for i in range(len(k)):
                ki = k[i] # Desired rank
                if( ki <= l ):
                    U_hat_k = memorized_decompositions['U_hat_k'][i] # Get the U_hat_k for this rank
                    lambdas_k = memorized_decompositions['lambdas_k'][i] # Get the lambdas_k for this rank
                    A_Nyst_k = (U_hat_k[:, 0:ki] * lambdas_k[0:ki]) @ (U_hat_k[:, 0:ki]).T # Rank ki approximation via Nystrom
                    # Difference_singular_values_svd = svd((A - A_Nyst_k), full_matrices=False, compute_uv=False, hermitian=False) # Error from Nystrom
                    memorized_decompositions["A_rank_k_nuclear_error"][i] = norm(A - A_Nyst_k, 'fro') / A_nuclear_norm 
                    memorized_decompositions["A_rank_k_spectral_error"][i] = norm(A - A_Nyst_k) / A_spectral_norm
                    print("Nystrom error 2 norm for rank ", ki, " = ", memorized_decompositions["A_rank_k_spectral_error"][i],
                        " and spectral norm = ", memorized_decompositions["A_rank_k_nuclear_error"][i])
            stepErr_time = time.time() - stepErr_time

            print("\n\nOverall time: " , end_time - start_time, "   | Time sketch C ", step_1_time - start_time, "   | Time sketch B ", step_2_time - step_1_time, 
                    "   | Time eigenvalues ", step_3_time - step_2_time, "   | Time inverse diagonal ", step_4_time - step_3_time, 
                    "   | Time tsqr ", step_5_time - step_4_time, " | Time eigendecomposition ", step_6_time - step_5_time,
                    "   | Time matrix multiply for U_hat ", step_7_time - step_6_time, 
                    "   | Time error exact svd computation time ", stepdet_time, 
                    "   | Time randomized error computation time ", stepErr_time, "\n\n\n")
    
    comm.Barrier() ## we wait at the end of the function
    return memorized_decompositions



# Depending on the application use different methods described here

def rand_nystrom_svd(A: np.array, k: int, l: int, comm: MPI.Comm, name = 'c-block hrht', 
                     s: int = 4, seedLocal: int = 166297, seedGlobal: int = 257):
    """
    Compute the randomized Nyström rank k approximation given the name of a sketching
    matrix Omega (uses SVD instead of Cholesky). The method relies on the
    Nyström approximation which incorporates the 'Q' factor of QR decomposition.

    :param A: matrix to sketch
    :param k: rank needed in the approximtion
    :param l: sketching size
    :param name: name of the sketching matrix currently it supports
                    - 'c-block hrht'
    :param s: number of nonzero elements in the hashing matrix (if needed)
    :param p: number of processors to use
    :param seedLocal: local seed for the processors
    :param seedGlobale: global seed on all of the processors
    """
    rank = comm.Get_rank()
    m, n = 0, 0
    if rank == 0:
        m, n = A.shape
    comm.Barrier()
    m = comm.bcast(m, root = 0)
    n = comm.bcast(n, root = 0)
    # Sketching section
    if type(name) != str and rank == 0:
        Omega = name
        C = A@Omega.T
        B = Omega@C
    elif type(name) == str:
        name = name.lower()
        if name == 'gaussian':
            Omega = (1/sqrt(l))*np.random.standard_normal((l, n))
            C = A @ Omega
            B = Omega.T @ C
        else:
            if name == 'c-block hrht':
                sketchMethod = c_hrht
            Omega = sketchMethod(A = np.eye(m), m = m, n = m, l = l, comm = comm,
                                 s = s, seedLocal = seedLocal, seedGlobal = seedGlobal, side = "left")
            # C_direct = sketchMethod(A = A, m = m, n = n, l = l, comm = comm,
            #                  s = s, seedLocal = seedLocal, seedGlobal = seedGlobal,
            #                  side = "right")
            # comm.Barrier()
            # B_direct = sketchMethod(A = C, m = m, n = l, l = l, comm = comm,
            #                  s = s, seedLocal = seedLocal, seedGlobal = seedGlobal,
            #                  side = "left")
    comm.Barrier()
    if rank == 0:
        C = A@Omega.T
        B = Omega@C
        # breakpoint()
        # Proceed with Nystrom only in the first rank
        Ub, Sb, Vb = svd(B)
        L = Ub@np.diag(np.sqrt(Sb))@Vb
        Z = np.linalg.solve(L, C.T).T
        Q, R = np.linalg.qr(Z)
        trunc = min(k, min(R.shape))
        U_t, Sigma, _ = svd(R)
        U_t = U_t[:, 0:trunc]
        Sigma = Sigma[0:trunc]
        U = Q @ U_t
    else:
        U = 0
        Sigma = 0
    comm.Barrier()
    return U, Sigma**2



def rand_nystrom_svdTesting(A: np.array, m: int, n:int, l: int, comm: MPI.Comm, name: str = 'c-block hrht', s: int = 4, seedLocal: int = 166297, seedGlobal: int = 257):
    """
    Compute the randomized Nyström rank k approximation given the name of a sketching
    matrix Omega (uses SVD instead of Cholesky). The method relies on the
    Nyström approximation which incorporates the 'Q' factor of QR decomposition. 

    FOR TESTING ONLY - FULL RANK

    :param A: matrix to sketch
    :param rank: rank needed in the approximtion
    :param l: sketching size
    :param name: name of the sketching matrix currently it supports
                    - 'c-block hrht'
    :param s: number of nonzero elements in the hashing matrix (if needed)
    :param p: number of processors to use
    :param seedLocal: local seed for the processors
    :param seedGlobale: global seed on all of the processors
    """
    rank = comm.Get_rank()
    # Sketching section
    if type(name) != str:
        Omega = name
        C = A@Omega.T
        B = Omega@C
    else:
        name = name.lower()
        if name == 'gaussian':
            Omega = (1/sqrt(l))*np.random.standard_normal((l, n))
            C = A @ Omega
            B = Omega.T @ C
        else:
            if name == 'c-block hrht':
                sketchMethod = c_hrht
            C = sketchMethod(A = A, m = m, n = n, l = l, comm = comm, s = s, seedGlobal = seedGlobal, seedLocal = seedLocal, side = "right")
            comm.Barrier()
            B = sketchMethod(A = C, m = n, n = l, l = l, comm = comm, s = s, seedGlobal = seedGlobal, seedLocal = seedLocal)
    # Assembling section
    Q = np.ones((1,1))
    U_t = np.ones((1,1))
    Sigma = np.ones((1,1))
    if rank == 0:
        Ub, Sb, Vb = svd(B, full_matrices=False)
        Linv = Ub@np.diag(np.sqrt(1/Sb))
        Z = C@Linv
        Q, R = qr(Z)
        U_t, Sigma, _ = svd(R, full_matrices=False)
        # Z = np.linalg.solve(L, C.T).T
        # Q, R = np.linalg.qr(Z)
        # U_t, Sigma, _ = svd(R)
    return Q, U_t, np.diag(Sigma**2)
