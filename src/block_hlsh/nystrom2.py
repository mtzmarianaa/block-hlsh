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
from mpi4py import MPI
from hlsh import *
from numpy.linalg import svd


from scripts.gen_mnist import read_data as read_mnist
from script.gen_YPMSD import read_data as read_ypmsd

from threadpoolctl import threadpool_info, threadpool_limits
import math
import numpy as np
from scipy.linalg import hadamard, pinv, inv
from numpy.linalg import qr, eigh, matrix_rank
from pathlib import Path
from scipy.spatial.distance import cdist
import time
from sklearn.preprocessing import MinMaxScaler
import ffht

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



## norm and error calculation functions 

def nuclear_norm(A):
    s = np.linalg.svd(A, full_matrices=False, compute_uv=False, hermitian=True)
    return s.sum()
    
def spectral_norm(A):
    s = np.linalg.svd(A, full_matrices=False, compute_uv=False, hermitian=True)
    return s.max()

def get_error_nuclear(A, A_nyst):
    return nuclear_norm(A - A_nyst) / nuclear_norm(A)

def get_error_spectral(A, A_nyst):
    return spectral_norm(A - A_nyst) / spectral_norm(A)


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
    return K.astype(np.float32)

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
    return res.astype(np.float32)

## run the nystrom low rank approximation algorithm
def run_nystrom(dataset_name, data, sketching_matrix, n, l, k, c, seed, test_mode, outfile):
    # set up mpi
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    P = comm.Get_size()
    p = int(math.sqrt(P))
    if ( p**2 != P or 2**(int(math.log2(p))) != p):
        MPI.Finalize()
        raise ValueError("You need to launch a square of a power of two number of processors, but you launched {P} processes. Recommended values: 4, 16, 64")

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
        except: # if it fails (maybe numexpr not installed) use the slower implementation
            A = create_rbf_kernel_matrix(data, n, c=c)
        # split the kernel matrix into blocks
        A_blocks = [np.hsplit(row, dims[1]) for row in np.vsplit(A, dims[0])]
        A_blocks = [block for row in A_blocks for block in row]
        # sample the random values ONCE on the root processor
        if sketching_matrix=="block_srht":
            dl_values = [np.random.choice(np.array([-1.0, 1.0]), size=l) for _ in range(p)]
            dr_values = [np.random.choice(np.array([-1.0, 1.0]), size=n//p) for _ in range(p)]
            r_values = [np.random.choice(list(range(n//p)), size=l) for _ in range(p)]
        # sample gaussian ONCE on the root processor
        elif sketching_matrix=="gaussian":
            Omega_blocks = np.array_split(1/math.sqrt(l) * np.random.normal(size=(l,n)), p, axis=1)
        else:
            MPI.Finalize()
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
        A_ij = np.empty((n_local, n_local), dtype=np.float32)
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
        MPI.Finalize()
        raise ValueError(f"Unknown sketching matrix type: {sketching_matrix}") 
    
    with threadpool_limits(limits=1): # we limit the nystrom computation to 1 thread, because we parallelize with mpi
        ## now we can start with the algorithm
        start_time = time.time()
        ## step 1: Compute C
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
        ####### AFTER THIS IT'S ALL THE SAME, KEEP
        ## step 3: compute truncated rank-k eigen decomposition of B
        eigenvalues, eigenvectors = eigh(B)
        idx = eigenvalues.argsort()[::-1] # sort by largest eignevalue (eigh returns them in ascending order)
        eigenvalues = eigenvalues[idx][:k]
        eigenvectors = eigenvectors[:, idx][:, :k]
        step_3_time = time.time()
        ## step 4: compute B_k^*
        B_k_pinv =  (eigenvectors * (1 / eigenvalues)) @ eigenvectors.T  # this is equivalent to: eigenvectors @ np.diag(1.0 / eigenvalues) @ eigenvectors.T
        step_4_time = time.time()
        ## step 5: compute the QR factorization of C. because its already distributed, we can immediately use tsqr.
        Q, R = run_tsqr(C_j, col_comm) # we use the column communicator from before. this means that all processors in the whole grid will have Q and R at the end.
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

    ## calcuate the error and norms, here we dont apply a threadlimit, because otherwise svd will take forever on large matrices (thats the whole point of the project)
    if rank == 0:
        if test_mode == "error_analysis":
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
                A_U, A_singular_values, A_Vh = memorized_decompositions[f"A_decomposition_{dataset_name}_{n}_{k}_{c}"]
                A_svd_k = memorized_decompositions[f"A_svd_k_{dataset_name}_{n}_{k}_{c}"]
                Difference_singular_values_svd = memorized_decompositions[f"Difference_singular_values_svd_{dataset_name}_{n}_{k}_{c}"]
                print("hit in the dictionary")
            except:
                print("didnt hit in the dictionary, recomputing")
                A_U, A_singular_values, A_Vh = svd(A, full_matrices=False, compute_uv=True, hermitian=False)
                A_svd_k = (A_U[:, :k] * A_singular_values[:k]) @ A_Vh[:k, :]
                Difference_singular_values_svd = svd((A - A_svd_k), full_matrices=False, compute_uv=False, hermitian=False)
                memorized_decompositions[f"Difference_singular_values_svd_{dataset_name}_{n}_{k}_{c}"] = Difference_singular_values_svd
                memorized_decompositions[f"A_decomposition_{dataset_name}_{n}_{k}_{c}"] = (A_U, A_singular_values, A_Vh)
                memorized_decompositions[f"A_svd_k_{dataset_name}_{n}_{k}_{c}"] = A_svd_k

            A_Nyst_k = (U_hat_k * lambdas_k) @ U_hat_k.T
            A_Nyst_k_singular_values = lambdas_k
            Difference_singular_values = svd((A - A_Nyst_k), full_matrices=False, compute_uv=False, hermitian=False)
            A_Nyst_k_nuclear_norm = np.sum(A_Nyst_k_singular_values)
            A_Nyst_k_spectral_norm = np.max(A_Nyst_k_singular_values)
            A_nuclear_norm = np.sum(A_singular_values)
            A_spectral_norm = np.max(A_singular_values)
            error_nuclear = np.sum(Difference_singular_values) / A_nuclear_norm
            error_spectral = np.max(Difference_singular_values) / A_spectral_norm
            error_nuclear_svd = np.sum(Difference_singular_values_svd) / A_nuclear_norm
            error_spectral_svd = np.max(Difference_singular_values_svd) / A_spectral_norm
            outfile.write(f"{P},{p},{dataset_name},{sketching_matrix},{n},{l},{k},{c},{seed},{A_Nyst_k_nuclear_norm},{A_Nyst_k_spectral_norm},{A_nuclear_norm},{A_spectral_norm},{error_nuclear_svd},{error_spectral_svd},{error_nuclear},{error_spectral},{step_1_time-start_time:.4f},{step_2_time-step_1_time:.4f},{step_3_time-step_2_time:.4f},{step_4_time-step_3_time:.4f},{step_5_time-step_4_time:.4f},{step_6_time-step_5_time:.4f},{step_7_time-step_6_time:.4f},{end_time-start_time:.4f}\n")
            outfile.flush()
        else:
            outfile.write(f"{P},{p},{dataset_name},{sketching_matrix},{n},{l},{k},{c},{seed},{step_1_time-start_time:.4f},{step_2_time-step_1_time:.4f},{step_3_time-step_2_time:.4f},{step_4_time-step_3_time:.4f},{step_5_time-step_4_time:.4f},{step_6_time-step_5_time:.4f},{step_7_time-step_6_time:.4f},{end_time-start_time:.4f}\n")
            outfile.flush()
    
    comm.Barrier() ## we wait at the end of the function