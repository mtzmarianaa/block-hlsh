# NYSTROM

import numpy as np
from numpy.linalg import LinAlgError
from scipy.linalg import cholesky, solve_triangular, svd, eigh, eigvalsh
from scipy.sparse.linalg import eigsh
from mpi4py import MPI
try:
    from .cpp_interface import bd_hrht_cpp, c_hrht_cpp, rkw_1d_cpp
    from .other_sketches import gaussian_sketch_1d, sparse_stack
except ImportError:  # Support direct module execution during local debugging.
    from cpp_interface import bd_hrht_cpp, c_hrht_cpp, rkw_1d_cpp
    from other_sketches import gaussian_sketch_1d, sparse_stack

# Precision of the Nystrom computations after sketching (Cholesky, TSQR, SVD) and of the outputs:
# np.float32 or np.float64. The sketching kernels always work in float64, their outputs are cast to DTYPE.
DTYPE = np.float64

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
###### ERRORS

def singular_values(A):
    ''' Singular values of the symmetric matrix A (its |eigenvalues|) in decreasing order, O(n^3) '''
    return np.sort(np.abs(eigvalsh(A)))[::-1]

def best_rank_k_errors(A_singular_values, ks):
    ''' Relative errors ||A - A_k|| / ||A|| of the best rank k approximations A_k: [0] 2 norm, [1] Frobenius norm (2 x len(ks)) '''
    sv = np.asarray(A_singular_values)
    return np.array([[sv[k] / sv[0] for k in ks], [np.linalg.norm(sv[k:]) / np.linalg.norm(sv) for k in ks]])

def nystrom_errors(A, U, lambdas, ks, A_singular_values):
    '''
    Relative errors ||A - U_k diag(lambdas_k) U_k^T|| / ||A|| for a symmetric A: [0] 2 norm, [1] Frobenius norm (2 x len(ks)).
    Ranks k larger than the approximation get 0
    '''
    errors = np.zeros((2, len(ks)))
    for i, k in enumerate(ks):
        if k > len(lambdas):
            continue
        Difference = A - (U[:, :k] * lambdas[:k]) @ U[:, :k].T # symmetric, its 2 norm is its largest |eigenvalue|
        errors[0, i] = np.abs(eigsh(Difference, k = 1, which = 'LM', return_eigenvectors = False)[0]) / A_singular_values[0]
        errors[1, i] = np.linalg.norm(Difference) / np.linalg.norm(A_singular_values)
    return errors



def run_nystrom(A: np.array, l: int, k, s: int = 1,
                sketching: str = 'bhlsh',
                seedLocal: int = 166297,
                seedGlobal: int = 257,
                nRounds: int = None,
                test_mode = False,
                memorized_decompositions = None ):
    '''
    Two sided randomized Nystrom approximation A ~ U diag(lambdas) U^T for symmetric positive semidefinite matrices.
    Stable version of Tropp, Yurtsever, Udell, Cevher (2017), Alg. 3, with the shift nu = sqrt(n) eps ||A||_F:
        C = (A + nu I) Omega,  B = Omega^T C = L L^T,  Z = C L^{-T} = Q R (tsqr),  R = U_R Sigma V^T,
        U = Q U_R,  lambdas = max(Sigma^2 - nu, 0)
    so U diag(lambdas) U^T = C B^{-1} C^T - nu Q Q^T, and the rank k approximation keeps its k largest eigenvalues.

    :param A: matrix to sketch (n x n, on rank 0)
    :param l: sketching dimension INT
    :param k: desired rank for the low rank approximation or LIST of ranks if test_mode activated
    :param s: number of nonzeros per column of the sparse sign matrix (zeta) INT
    :param sketching: type of sketching matrix to use options: 'gaussian', 'bhlsh', 'rkw', 'bd-hrht', 'ss'
    :param seedLocal: local seed, specifically for the block hlsh / 1D-rkw sketching matrix
    :param seedGlobal: global seed, specifically for the block hlsh / 1D-rkw sketching matrix
    :param nRounds: number of Kac rotations per block, required for sketching = 'rkw'
    :param test_mode: if True return the relative errors in 2 and Frobenius norm for every rank in k
    :param memorized_decompositions: dict, caches the singular values of A ("A_singular_values") between calls
    :return: (U (n x k, on every rank), lambdas (k,)) or, in test mode, memorized_decompositions with
        "A_rank_k_spectral_error", "A_rank_k_frobenius_error": ||A - U_k diag(lambdas_k) U_k^T|| / ||A||
        "A_best_rank_k_spectral_error", "A_best_rank_k_frobenius_error": ||A - A_k|| / ||A||, A_k best rank k
    '''
    sketching = sketching.lower()
    if sketching not in ("gaussian", "bhlsh", "rkw", "bd-hrht", 'ss'):
        raise ValueError(f"Unknown sketching matrix type: {sketching}")
    if sketching == 'rkw' and nRounds is None:
        raise ValueError("sketching = 'rkw' needs nRounds")
    if not test_mode and type(k) != int:
        raise ValueError("You're not in testing mode, just one desired rank possible")
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    P = comm.Get_size()
    n = A.shape[0]

    def sketch(X, m, side):
        # side = 'right': X Omega with X (n x m) | side = 'left': Omega^T X with X (n x m). Same seeds -> same Omega
        if sketching in ("bhlsh", "rkw", "bd-hrht"):
            # C++ sketches, only from the left: Omega^T X (l x m). For side = 'right' X = A + nu I is symmetric, X Omega = (Omega^T X)^T
            if sketching == "bhlsh":
                Y, _ = c_hrht_cpp(X, n, m, l, comm, seedLocal = seedLocal, seedGlobal = seedGlobal, zeta = s)
            elif sketching == "rkw":
                Y, _ = rkw_1d_cpp(X, n, m, l, comm, nRounds, seedLocal = seedLocal, seedGlobal = seedGlobal, zeta = s)
            else:
                Y, _ = bd_hrht_cpp(X, n, m, l, comm, seedLocal = seedLocal, seedGlobal = seedGlobal, zeta = s)
            return np.ascontiguousarray(Y.T) if side == 'right' and rank == 0 else Y
        if sketching == "gaussian":
            return gaussian_sketch_1d(X, l, comm, side = side, seed = seedGlobal)[0]
        return sparse_stack(X, n, m, l, comm, side = side, seed = seedGlobal, zeta = s, testing = False)[0]

    ## step 1: shifted sketch C = (A + nu I) Omega (on rank 0), C_j is this rank's row block of C
    nu = comm.bcast(np.sqrt(n) * np.finfo(DTYPE).eps * np.linalg.norm(A) if rank == 0 else None, root = 0)
    A_nu = np.array(A, dtype = np.float64) # copy, A stays unshifted
    A_nu[np.diag_indices(n)] += nu
    C = sketch(A_nu, n, 'right')
    del A_nu
    C_j = np.zeros((n//P, l), dtype = np.float64)
    comm.Scatterv(C, C_j, root = 0)
    C_j = C_j.astype(DTYPE)
    ## step 2: B = Omega^T C (l x l, on every rank)
    B = comm.bcast(sketch(C, l, 'left'), root = 0).astype(DTYPE)
    B = (B + B.T) / 2
    ## step 3: Z = C L^{-T} with B = L L^T, so Z Z^T = C B^{-1} C^T
    try:
        L = cholesky(B, lower = True)
        Z_j = solve_triangular(L, C_j.T, lower = True).T
    except LinAlgError:
        # B singular because Omega is rank deficient (e.g. c-hrht with n/P <= l): Z = C (B^+)^{1/2} with the eps-pseudoinverse
        w, V = eigh(B)
        keep = w > l * np.finfo(DTYPE).eps * w[-1]
        Z_j = C_j @ (V[:, keep] / np.sqrt(w[keep]))
    ## step 4: Z = Q R with tsqr (every rank gets all of Q), R = U_R Sigma V^T, U = Q U_R
    Q, R = run_tsqr(Z_j, comm)
    U_R, sigma, _ = svd(R, full_matrices = False)
    U = Q.astype(DTYPE, copy = False) @ U_R # tsqr returns a float64 Q when P > 1
    lambdas = np.maximum(sigma**2 - nu, 0.0) # remove the shift

    if not test_mode:
        comm.Barrier()
        return U[:, :k], lambdas[:k] # Just return the unassembled low rank decomposition

    ## test mode: true relative errors ||A - A_nyst||/||A|| in 2 and Frobenius norm, on rank 0
    if memorized_decompositions is None:
        memorized_decompositions = {}
    if rank == 0:
        if "A_singular_values" not in memorized_decompositions:
            memorized_decompositions["A_singular_values"] = singular_values(A) # cached since this is O(n^3)
        A_sv = memorized_decompositions["A_singular_values"]
        ks = [k] if type(k) == int else list(k)
        errors = nystrom_errors(A, U, lambdas, ks, A_sv)
        best = best_rank_k_errors(A_sv, ks)
        print("Nystrom ranks ", ks, ": errors (2, Frobenius) = ", errors, " | best = ", best)
        memorized_decompositions.update({"A_rank_k_spectral_error": errors[0], "A_rank_k_frobenius_error": errors[1],
                                         "A_best_rank_k_spectral_error": best[0], "A_best_rank_k_frobenius_error": best[1]})

    comm.Barrier() ## we wait at the end of the function
    return memorized_decompositions
