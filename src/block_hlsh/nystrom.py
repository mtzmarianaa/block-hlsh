# NYSTROM
import numpy as np
import scipy
import scipy.sparse
from hlsh import *
from numpy.linalg import svd, qr, cholesky, eig
import pdb
import matplotlib.pyplot as plt
from mpi4py import MPI

# We allow parallelism in numpy operations
from os import environ, cpu_count
threads_to_use = cpu_count()
environ['OMP_NUM_THREADS'] = str(threads_to_use)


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
