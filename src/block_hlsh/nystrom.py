# NYSTROM

import os

import numpy as np
from numpy.linalg import eigh
from mpi4py import MPI
import math
import time
from math import sqrt
try:
    from .hlsh import bd_hrht, c_hrht
    from .utils import deep_transpose
except ImportError:  # Support direct module execution during local debugging.
    from hlsh import bd_hrht, c_hrht
    from utils import deep_transpose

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


def gaussian_sketch_1d(A, l, comm, side="left", seed=257):
    """
    Apply a Gaussian sketch to `A` via row-wise scattering.

    When `side=='left'` this computes Omega*A. When `side=='right'` it returns
    A*Omega. Returns the assembled matrix on rank 0 plus the local chunk that
    each process computed (useful for distributing the result).
    """
    rank = comm.Get_rank()
    size = comm.Get_size()
    if side == 'left' and rank == 0:
        m,n = A.shape
        # A = deep_transpose(A, A.shape[1])  # Transpose to scatter columns
        # A = A.reshape((n, m))  # Reshape to (n, m) for scattering
        A = A.T
        print("Reshaped A for left multiplication: ", A.shape)
    if rank == 0:
        rows, cols = A.shape
    else:
        rows = cols = None
    rows = comm.bcast(rows, root=0)
    cols = comm.bcast(cols, root=0)
    if rows % size != 0:
        raise ValueError("Matrix rows must be divisible by the number of MPI ranks")
    block_rows = rows // size
    sendcounts = np.full(size, block_rows * cols, dtype=int)
    displs = np.arange(size, dtype=int) * block_rows * cols
    localA = np.empty((block_rows, cols), dtype=np.float64)
    flat_send = A if rank == 0 else None
    comm.Scatterv([flat_send, sendcounts, displs, MPI.DOUBLE], localA, root=0)

    np.random.seed(seed)
    omega = 1/sqrt(cols)*np.random.normal(scale=1.0, size=(cols, l)) if rank == 0 else None
    omega = comm.bcast(omega, root=0)
    local_result = localA @ omega
    gather_counts = np.full(size, block_rows * l, dtype=int)
    gather_displs = np.arange(size, dtype=int) * block_rows * l
    recv_buffer = np.zeros((rows, l), dtype=np.float64) if rank == 0 else None
    comm.Barrier()
    comm.Gatherv(local_result, [recv_buffer, gather_counts, gather_displs, MPI.DOUBLE], root=0)
    if rank == 0:
        if side == 'left':
            # print("Before transpose, recv_buffer shape: ", recv_buffer.shape)
            # recv_buffer = deep_transpose(recv_buffer.reshape((rows, l)), l)  # Transpose back to original orientation
            # recv_buffer = recv_buffer.reshape((l, rows))
            recv_buffer = recv_buffer.reshape((rows, l))
            # print("Error in multiplication left: ", np.linalg.norm(A@omega - recv_buffer.T, 'fro')/np.linalg.norm( A@omega, 'fro') )
        else:
            recv_buffer = recv_buffer.reshape((rows, l))
            # print("Error in multiplication right: ", np.linalg.norm(A@omega - recv_buffer, 'fro')/np.linalg.norm( A@omega, 'fro') )
    # if side == 'left':
    #     local_result = comm.Scatterv(recv_buffer, local_result, root=0)
    comm.Barrier()
    return recv_buffer, local_result


def run_nystrom(A: np.array, l: int, k, s: int = 1, 
                sketching: str = 'bhlsh', 
                seedLocal: int = 166297, 
                seedGlobal: int = 257, 
                rotLevel: int = 5,
                test_mode = False,
                shift = 3*1e-11,
                memorized_decompositions = None ):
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
    if memorized_decompositions is None:
        memorized_decompositions = {}
    A = np.ascontiguousarray( A + shift*np.eye(n, dtype = np.float64), dtype = np.float64 ) # Add a small shift to the diagonal to avoid numerical issues
    # set up mpi
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    P = comm.Get_size()
    p = int(math.sqrt(P))
    if(not test_mode and type(k) != int):
        raise ValueError("You're not in testing mode, just one desired rank possible")

    if sketching == "gaussian":
        grid_comm = comm
        row_comm = comm
        col_comm = comm
        n_local = n // P

    if sketching not in ("gaussian", "bhlsh", "bd-hrht"):
        raise ValueError(f"Unknown sketching matrix type: {sketching}")
    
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
        C_full, C_j = gaussian_sketch_1d(A, l, comm, side = 'right', seed = seedGlobal)
        np.random.seed(seedGlobal)
        omega = 1/sqrt(n)*np.random.normal(scale=1.0, size=(n, l))
        C_full = A @ omega
        C_j = C_full
        comm.Barrier()
    step_1_time = time.time()
    ## step 2: compute B
    if sketching == "bhlsh":
        B = c_hrht(C, n, l, l, comm, s, seedLocal, seedGlobal, side = 'left', rotLevel = rotLevel, scattered = False)
        # if rank == 0:
        #     SB = np.linalg.svd(B, compute_uv = False)
        #     print( "Singular values (", len(SB) ,") of B of shape : ", B.shape, " : ", SB )
        B = comm.bcast(B, root = 0)
    elif sketching == 'bd-hrht':
        B = bd_hrht(C_j, n, l, l, comm, s, seedLocal, seedGlobal, side = 'left', rotLevel = rotLevel, scattered = True)
        B = comm.bcast(B, root = 0)
    else:
        ### ELSE OMEGA IS A GAUSSIAN 
        # B_full, _ = gaussian_sketch_1d(C_full if rank == 0 else None, l, comm, side = 'left', seed = seedGlobal)
        # B_full = B_full.T if rank == 0 else None
        # comm.Barrier() 
        # B = comm.bcast(B_full, root = 0)
        # print(" Error in multiplication left: ", np.linalg.norm(B - omega.T@C_full, 'fro')/np.linalg.norm(omega.T@C_full, 'fro') )
        B = omega.T @ C_full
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
    Q, R = run_tsqr(C_j, comm) # we use the column communicator from before. this means that all processors in the whole grid will have Q and R at the end.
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
            except ImportError:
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
            except KeyError:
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
