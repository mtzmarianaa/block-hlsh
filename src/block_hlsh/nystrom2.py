import os
import sys
from pathlib import Path

PROJECT_PATH = Path(__file__).resolve().parents[2]
if str(PROJECT_PATH) not in sys.path:
    sys.path.insert(0, str(PROJECT_PATH))

import numpy as np
from mpi4py import MPI


from scripts.gen_mnist import read_data as read_mnist
from scripts.gen_YPMSD import read_data as read_ypmsd

from threadpoolctl import threadpool_limits
import math
from numpy.linalg import LinAlgError
from scipy.linalg import cholesky, solve_triangular, svd, eigh, eigvalsh
from scipy.sparse.linalg import eigsh
import time
import ffht

# Precision of the kernel matrix, the sketches and the Nystrom computations: np.float32 or np.float64
DTYPE = np.float64

# cache dict for error analysis
memorized_decompositions = {}

## data loading and parsing function
def parse(l, cols):
    id, *vals = l.strip().split(" ")
    vec = np.zeros(cols, dtype=np.float64)
    for v in vals:
        if not v: continue
        loc, p = v.split(":")
        loc = int(loc)
        p = float(p)
        vec[loc-1] = p
    return vec

## block diag matmul is the culprit for bad scaling behavior of tsqr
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



## block srht helper functions 

def apply_dl(A, vals): return vals[:, np.newaxis] * A
def apply_rl(A, idxs): return A[idxs,:]

def apply_hadamard_l(X, n):
    d = np.log2(n)
    inp = X.T.copy()
    ffht.fht_(inp)
    inp /= 2**(d/2)
    return inp.T

def apply_omega_l(X, i, n, l, p, dl_values, dr_values, r_values):
    X = apply_dl(X, dr_values[i])
    X = apply_hadamard_l(X, n)
    X = apply_rl(X, r_values[i])
    X = math.sqrt(n/(p*l)) * apply_dl(X, dl_values[i])
    return X


def apply_dr(A, vals): return A * vals
def apply_rr(A, idxs): return A[:, idxs]
def apply_hadamard_r(X, n):
    d = np.log2(n)
    inp = X.copy()
    ffht.fht_(inp)
    inp /= 2**(d/2)
    return inp
def apply_omega_r(X, i, n, l, p, dl_values, dr_values, r_values):
    X = apply_dr(X, dr_values[i])
    X = apply_hadamard_r(X, n)
    X = apply_rr(X, r_values[i])
    X = math.sqrt(n/(p*l)) * apply_dr(X, dl_values[i])
    return X


## alternative functions to apply the block srht_matrix if ffht is not available
# def apply_dl(vals, A):
#     return vals[:, np.newaxis] * A
# def apply_dr(A, vals):
#     return A * vals
# def apply_r(A, idxs):
#     return A[idxs,:]
# def get_omega(i,m,l,p, dl_values, dr_values, r_values):
#     X = 1/math.sqrt(m//p) * hadamard(m//p)
#     X = apply_dr(X, dr_values[i])
#     X = apply_r(X, r_values[i])
#     X = apply_dl(dl_values[i], X)
#     return math.sqrt(m/(p*l)) * X

# calculate rbf kernel matrix
# both versions adapted from  https://stackoverflow.com/questions/47271662/what-is-the-fastest-way-to-compute-an-rbf-kernel-in-python
def create_rbf_kernel_matrix(data, num_samples, c=100):
    X = data[:num_samples, :]
    gamma = 1/(c**2)
    X_norm = np.sum(X ** 2, axis = -1)
    K = np.exp(-gamma * (X_norm[:,None] + X_norm[None,:] - 2 * np.dot(X, X.T)))
    return K.astype(DTYPE)

## optimzied version that uses numexpr
def create_rbf_kernel_matrix_opt(data, num_samples, c=100):
    import numexpr as ne
    from scipy.linalg.blas import sgemm, dgemm
    X = data[:num_samples, :]
    gamma = 1/(c**2)
    X_norm = -gamma*np.einsum('ij,ij->i',X,X)
    res =  ne.evaluate('exp(A + B + C)', {\
        'A' : X_norm[:,None],\
        'B' : X_norm[None,:],\
        'C' : sgemm(alpha=2.0*gamma, a=X, b=X, trans_b=True),\
        'g' : gamma
    })
    return res.astype(DTYPE)

## run the nystrom low rank approximation algorithm
def run_nystrom(dataset_name, data, sketching_matrix, n, l, k, c, seed, test_mode, outfile):
    # set up mpi
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    P = comm.Get_size()
    p = int(math.sqrt(P))
    if ( p**2 != P or 2**(int(math.log2(p))) != p):
        raise ValueError(
            f"You need to launch a square of a power of two number of processors, "
            f"but you launched {P} processes. Recommended values: 4, 16, 64"
        )

    # set up cartesian sqrt(P) x sqrt(P) grid communicator
    dims = [p,p]
    grid_comm = comm.Create_cart(dims)
    coords = grid_comm.Get_coords(rank)

    # set up row and column communicators
    row_comm = comm.Split(color=coords[0], key=coords[1])
    col_comm = comm.Split(color=coords[1], key=coords[0])
    n_local = n // dims[0]

    ## load data, sample Omega 
    ## CHANGE THIS SO THAT GIVEN A MATRIX WE DO THIS (we want to sample from block hlsh and Gaussian)
    if rank == 0:       
        try: # try the optimized rbf kernel, as it gets very slow on large matrices
            A = create_rbf_kernel_matrix_opt(data, n, c=c)
        except (ImportError, ModuleNotFoundError): # if it fails (maybe numexpr not installed) use the slower implementation
            A = create_rbf_kernel_matrix(data, n, c=c)
        # split the kernel matrix into blocks
        A_blocks = [np.hsplit(row, dims[1]) for row in np.vsplit(A, dims[0])]
        A_blocks = [block for row in A_blocks for block in row]
        # sample the random values ONCE on the root processor
        if sketching_matrix=="block_srht":
            dl_values = [np.random.choice(np.array([-1.0, 1.0], dtype=DTYPE), size=l) for _ in range(p)]
            dr_values = [np.random.choice(np.array([-1.0, 1.0], dtype=DTYPE), size=n//p) for _ in range(p)]
            r_values = [np.random.choice(list(range(n//p)), size=l) for _ in range(p)]
        # sample gaussian ONCE on the root processor
        elif sketching_matrix=="gaussian":
            Omega_blocks = np.array_split((1/math.sqrt(l) * np.random.normal(size=(l,n))).astype(DTYPE), p, axis=1)
        else:
            raise ValueError(f"Unknown sketching matrix type: {sketching_matrix}")
    
    ## set up the variables as none on other ranks
    else:
        A = None
        A_blocks = None
        dl_values = None
        dr_values = None
        r_values = None
        Omega_blocks = None

    ## distribute A and Omega among all processors
    ## we run over 2 gigabytes, so we have to use isend and irecv instead of scatter unfortunately
    ## A_ij = grid_comm.scatter(A_blocks)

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
        A_ij = np.empty((n_local, n_local), dtype=DTYPE)
        req = comm.Irecv(A_ij, source=0)
        requests.append(req)

    MPI.Request.Waitall(requests)

    
    
    if sketching_matrix == "block_srht":
        dl_values = comm.bcast(dl_values, root=0)
        dr_values = comm.bcast(dr_values, root=0)
        r_values  = comm.bcast(r_values, root=0)
        # this is how we did it before we changed to ffht
        #Omega_i = get_omega(coords[0], n, l, p, dl_values, dr_values, r_values)
        #Omega_j = get_omega(coords[1], n, l, p, dl_values, dr_values, r_values)
    elif sketching_matrix == "gaussian":
        Omega_blocks = comm.bcast(Omega_blocks, root=0) # this could be done more efficiently, but we think the performance gain is negligable for now
        Omega_i = Omega_blocks[coords[0]]
        Omega_j = Omega_blocks[coords[1]]
    else:
        raise ValueError(f"Unknown sketching matrix type: {sketching_matrix}") 
    
    with threadpool_limits(limits=1): # we limit the nystrom computation to 1 thread, because we parallelize with mpi
        ## now we can start with the algorithm. Stable version of Tropp, Yurtsever, Udell, Cevher (2017), Alg. 3
        start_time = time.time()
        ## step 1: Compute C = (A + nu I) Omega^T with the shift nu = sqrt(n) eps ||A||_F, added to the diagonal blocks of A
        nu = math.sqrt(n) * np.finfo(DTYPE).eps * math.sqrt(comm.allreduce(float(np.vdot(A_ij, A_ij))))
        if coords[0] == coords[1]:
            A_ij = A_ij + nu * np.eye(n_local, dtype=DTYPE) # new array, A stays unshifted
        if sketching_matrix == "block_srht":
            ### CHANGE HERE WITH OUR BLOCK HLSH CODE, side = 'right'
            C_ij = apply_omega_r(A_ij, coords[1], n_local, l, p, dl_values, dr_values, r_values)
        else: 
            ### ELSE OMEGA IS A GAUSSIAN (KEEP THIS)
            C_ij = A_ij @ Omega_j.T
        C_j = np.empty_like(C_ij)
        row_comm.Allreduce(C_ij, C_j, MPI.SUM)
        step_1_time = time.time()
        ## step 2: compute B
        if sketching_matrix == "block_srht":
            ### CHANGE HERE WITH OUR BLOCK HLSH CODE, side = 'left'
            B_ij = apply_omega_l(C_ij, coords[0], n_local, l, p, dl_values, dr_values, r_values)
        else:
            ### ELSE OMEGA IS A GAUSSIAN (KEEP THIS)
            B_ij = Omega_i @ C_ij
        B = np.empty_like(B_ij)
        grid_comm.Allreduce(B_ij, B, MPI.SUM)
        step_2_time = time.time()
        ## step 3: Cholesky B = L L^T
        B = (B + B.T) / 2
        try:
            L = cholesky(B, lower=True)
            step_3_time = time.time()
            ## step 4: Z = C L^{-T}, so Z Z^T = C B^{-1} C^T. Z_j are the rows of Z of this rank
            Z_j = solve_triangular(L, C_j.T, lower=True).T
        except LinAlgError:
            # B singular because Omega is rank deficient (e.g. block_srht with p = 1 samples repeated rows): Z = C (B^+)^{1/2} with the eps-pseudoinverse
            w, V = eigh(B)
            keep = w > l * np.finfo(DTYPE).eps * w[-1]
            step_3_time = time.time()
            Z_j = C_j @ (V[:, keep] / np.sqrt(w[keep]))
        step_4_time = time.time()
        ## step 5: compute the QR factorization of Z. because its already distributed, we can immediately use tsqr.
        Q, R = run_tsqr(Z_j, col_comm) # we use the column communicator from before. this means that all processors in the whole grid will have Q and R at the end.
        step_5_time = time.time()
        ## step 6: R = U_R Sigma V^T, the eigenvalues are Sigma^2 without the shift
        U_R, sigma, _ = svd(R, full_matrices=False)
        lambdas_k = np.maximum(sigma[:k]**2 - nu, 0.0)
        step_6_time = time.time()
        ## step 7: compute U_hat_k = Q U_R (best rank k of C B^{-1} C^T)
        U_hat_k = Q.astype(DTYPE, copy=False) @ U_R[:, :k] # tsqr returns a float64 Q when P > 1
        step_7_time = time.time()
        ## step 8: assemble the low rank approximation, we dont do it because it is very slow and we dont need to assemble the matrix here
        #  A_Nyst_k = (U_hat_k * lambdas_k) @ U_hat_k.T 
        end_time = time.time()

    ## calcuate the error and norms, here we dont apply a threadlimit, because otherwise the eigenvalues will take forever on large matrices (thats the whole point of the project)
    if rank == 0:
        if test_mode == "error_analysis":
            ## true relative errors ||A - A_Nyst_k||/||A|| in 2 and Frobenius norm, computed in float64
            A64 = np.asarray(A, dtype=np.float64)
            key = f"A_singular_values_{dataset_name}_{n}_{c}"
            if key not in memorized_decompositions:
                # A is symmetric PSD: singular values = eigenvalues. Cached since this is O(n^3)
                memorized_decompositions[key] = np.sort(np.abs(eigvalsh(A64)))[::-1]
            A_singular_values = memorized_decompositions[key]
            A_spectral_norm = A_singular_values[0]
            A_frobenius_norm = np.linalg.norm(A_singular_values)
            Difference = A64 - (U_hat_k * lambdas_k) @ U_hat_k.T # symmetric, its 2 norm is its largest |eigenvalue|
            error_spectral = np.abs(eigsh(Difference, k=1, which='LM', return_eigenvectors=False)[0]) / A_spectral_norm
            error_frobenius = np.linalg.norm(Difference) / A_frobenius_norm
            error_spectral_svd = A_singular_values[k] / A_spectral_norm # best rank k
            error_frobenius_svd = np.linalg.norm(A_singular_values[k:]) / A_frobenius_norm
            A_Nyst_k_frobenius_norm = np.linalg.norm(lambdas_k)
            A_Nyst_k_spectral_norm = np.max(lambdas_k)
            outfile.write(f"{P},{p},{dataset_name},{sketching_matrix},{n},{l},{k},{c},{seed},{A_Nyst_k_frobenius_norm},{A_Nyst_k_spectral_norm},{A_frobenius_norm},{A_spectral_norm},{error_frobenius_svd},{error_spectral_svd},{error_frobenius},{error_spectral},{step_1_time-start_time:.4f},{step_2_time-step_1_time:.4f},{step_3_time-step_2_time:.4f},{step_4_time-step_3_time:.4f},{step_5_time-step_4_time:.4f},{step_6_time-step_5_time:.4f},{step_7_time-step_6_time:.4f},{end_time-start_time:.4f}\n")
            outfile.flush()
        else:
            outfile.write(f"{P},{p},{dataset_name},{sketching_matrix},{n},{l},{k},{c},{seed},{step_1_time-start_time:.4f},{step_2_time-step_1_time:.4f},{step_3_time-step_2_time:.4f},{step_4_time-step_3_time:.4f},{step_5_time-step_4_time:.4f},{step_6_time-step_5_time:.4f},{step_7_time-step_6_time:.4f},{end_time-start_time:.4f}\n")
            outfile.flush()
    
    comm.Barrier() ## we wait at the end of the function
