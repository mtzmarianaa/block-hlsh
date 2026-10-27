# We allow parallelism in numpy operations
from os import environ, cpu_count
threads_to_use = cpu_count()
environ['OMP_NUM_THREADS'] = str(threads_to_use)


import numpy as np
from mpi4py import MPI
import time
try:
    from .lsh import bd_randHadamard, c_randHadamard, c_randKac
    from .sampling import s_hashing
    from .utils import deep_transpose
    from .other_sketches import sparse_stack, sparse_stack_bcast, sparse_stack_local
except ImportError:  # Support direct module execution during local debugging.
    from lsh import bd_randHadamard, c_randHadamard, c_randKac
    from sampling import s_hashing
    from utils import deep_transpose
    from other_sketches import sparse_stack, sparse_stack_bcast, sparse_stack_local


'''
All the block hashed leverage scores homogenizers have the following structure:
            Omega = S*F
Where S is a sparse sampling matrix, F is a matrix which allows fast nlog(n) matrix
matrix multiplication and A is the matrix to sketch. We need to pass the matrix
to sketch in this situation (as oppose to sketching with a Gaussian matrix for example)
because of the fast nlog(n) matrix matrix multiplication, which in practice is a 
transform.
'''


def c_hrht(A: np.array, m: int, n: int, l: int, comm: MPI.Comm,
            seedLocal: int = 166297, seedGlobal: int = 257, side: str = "left", 
            timings = True, zeta = 1):
    r'''
    Column block hashed randomized Hadamard transform (c-block HRHT) distributed among p processors
        Omega = S*[\tilde{D}^1 H D^1  \tilde{D}^2 H D^2 ... \tilde{D}^p H D^p]
    where \tilde{D}^i and D^i are independent diagonal matrices with entries +1 or -1 and
    H is scaled by 1/sqrt(r), so every block is orthogonal
    Can be right or left sketching (i.e. Omega*A or A*Omega.T) 

    IN PLACE

        :param A: matrix to sketch (mxn)
        :param m: number of rows in the matrix
        :param n: number of nonzero elements per column in the S matrix
        :param l: sketching size
        :param comm: MPI communicator
        :param s: number of nonzero elements per column in S
        :param seedLocal: seed to use for the randomized Hadamard transforms
        :param seedGlobal: seed to use for the s-hashing/OSNAP matrix
        :param side: string, right or left sketching
        :param reduce: whether to reduce to root or if every processor has a piece of the rand transform
        :param scattered: wheather A is already scattered among processors or not
        :param timings: whether to return timings or not
    '''
    rank = comm.Get_rank()
    size = comm.Get_size()
    side = side.lower()
    if( l % size != 0 ):
        raise ValueError("Sketching dimension l must be divisible by the number of MPI ranks")
    if side == 'right':
        if rank == 0:
            A = deep_transpose(A, A.shape[1]).reshape((A.shape[1], A.shape[0]))
        m, n = n, m
    comm.Barrier()
    # Sketch
    if timings:
        A_had, t_H = c_randHadamard(A, m = m, n = n, comm = comm, 
                        seedLocal = seedLocal, timings = True)
        A_sketch, _, t_S = sparse_stack(A_had, m//size, n, l, comm, 
                                              seed = seedGlobal, testing = False,
                                              timings = True, zeta = zeta)
        comm.Barrier()
        # if rank == 0:
        #     _, S_had, _ = np.linalg.svd(A_had, full_matrices = False)
        #     print("Max singular value S_had: ", S_had[0], " Min singular value S_had: ", S_had[-1])
        #     print("Difference between bcast and no bcast: ", 
        #           np.linalg.norm(A_sketchBcast - A_sketch, 'fro')/np.linalg.norm(A_sketch),
        #            "  time bcast: ", t_SBcast, "  time no bcast: ", t_S)
        #     _, SB, _ = np.linalg.svd(A_sketchBcast, full_matrices=False)
        #     _, S, _ = np.linalg.svd(A_sketch, full_matrices=False)
        #     print("Max singular value bcast: ", SB[0], " no bcast: ", S[0], 
        #           "  Min singular value bcast: ", SB[-1], " no bcast: ", S[-1])
        if side == 'right':
            A_sketch = deep_transpose(A_sketch, A_sketch.shape[1]).reshape((A_sketch.shape[1], A_sketch.shape[0])) if rank == 0 else None
        return A_sketch, t_H + t_S
    else:
        A_had = c_randHadamard(A, m = m, n = n, comm = comm, 
                        seedLocal = seedLocal, timings = False)
        A_sketch, _ = sparse_stack_bcast(A_had, m//size, n, l, comm, 
                                              seed = seedGlobal, 
                                              zeta = zeta,
                                              timings = False)
        if side == 'right':
            A_sketch = deep_transpose(A_sketch, A_sketch.shape[1]).reshape((A_sketch.shape[1], A_sketch.shape[0])) if rank == 0 else None
        return A_sketch


def rkw_1d(A: np.array, m: int, n: int, l: int, comm: MPI.Comm, nRounds: int,
           seedLocal: int = 166297, seedGlobal: int = 257, side: str = "left", 
           timings = True, zeta = 1):
    r'''
    1D block randomized Kac walk sketch (1D-rkw) distributed among p processors
        Omega = S*[K^1  K^2 ... K^p]
    where K^i (r x r, r = m/p) is a randomized Kac walk of nRounds single pair rotations
    (randKac in lsh_blocks.py), so every block is orthogonal, and the blocks are independent.
    Same 1D structure as c_hrht with the blocks \tilde{D}^i H D^i replaced by K^i.
    Can be right or left sketching (i.e. Omega*A or A*Omega.T) 

        :param A: matrix to sketch (mxn)
        :param m: number of rows in the matrix
        :param n: number of columns in the matrix
        :param l: sketching size
        :param comm: MPI communicator
        :param nRounds: number of Kac rotations in every block
        :param seedLocal: seed to use for the Kac walks
        :param seedGlobal: seed to use for the sparse sign matrix S
        :param side: string, right or left sketching
        :param timings: whether to return timings or not
        :param zeta: number of nonzero elements per column in S
    '''
    rank = comm.Get_rank()
    size = comm.Get_size()
    side = side.lower()
    if( l % size != 0 ):
        raise ValueError("Sketching dimension l must be divisible by the number of MPI ranks")
    if side == 'right':
        if rank == 0:
            A = deep_transpose(A, A.shape[1]).reshape((A.shape[1], A.shape[0]))
        m, n = n, m
    comm.Barrier()
    # Sketch: [K^1 ... K^p] A on rank 0, then S (same S with or without timings)
    A_kac, t_K = c_randKac(A, m = m, n = n, comm = comm, nRounds = nRounds,
                           seedLocal = seedLocal, timings = True)
    A_sketch, _, t_S = sparse_stack_bcast(A_kac, m//size, n, l, comm, 
                                          seed = seedGlobal, 
                                          zeta = zeta,
                                          timings = True)
    if side == 'right':
        A_sketch = deep_transpose(A_sketch, A_sketch.shape[1]).reshape((A_sketch.shape[1], A_sketch.shape[0])) if rank == 0 else None
    if timings:
        return A_sketch, t_K + t_S
    else:
        return A_sketch


# Number of Kac rotations used in the 1D-rkw tests: nRounds = factor * r * log(r),
# natural log, r = (rows of the matrix sketched from the left) / (number of processors)
RKW_FACTORS = [0.25, 0.5, 1, 2, 4]

def rkw_nRounds(r: int, factors = RKW_FACTORS):
    '''
    nRounds for each factor, in the same order as factors: round(factor * r * log(r))
        :param r: rows of the matrix sketched from the left divided by the number of processors
        :param factors: list of factors multiplying r*log(r)
    '''
    return [int(round(f * r * np.log(r))) for f in factors]

def rkw_tag(factor):
    '''
    Key prefix used to save 1D-rkw results computed with nRounds = factor * r * log(r)
    '''
    return 'nR' + str(factor)



def bd_hrht(A: np.array, m: int, n: int, l: int, comm: MPI.Comm,
            seedLocal: int = 166297, 
            seedGlobal: int = 257, 
            side: str = "left", 
            timings = True, zeta = 1):
    '''
    Block diagonal hashed randomized Hadamard transform (bd-HRHT) distributed among p processors
        Omega = S*diag(H D1_1, H D1_2, ..., H D1_p)
    with independent Rademacher diagonals D1_i (seedLocal + i) and H scaled by 1/sqrt(r).
    Can be right or left sketching (i.e. Omega*A or A*Omega.T) 

    IN PLACE

    :param A: matrix to sketch (mxn)
    :param m: number of rows in the matrix
    :param n: number of nonzero elements per column in the S matrix
    :param l: sketching size
    :param comm: MPI communicator
    :param side: string, right or left sketching
    :param timings: whether to return timings or not
    '''
    side = side.lower()
    rank = comm.Get_rank()
    size = comm.Get_size()

    if( side == 'right' or side == 'r' ):
        if rank == 0:
            A = deep_transpose(A, A.shape[1]).reshape((A.shape[1], A.shape[0]))
        m, n = n, m

    m_local = m // size

    if timings:
        A_had, t_had = bd_randHadamard(A = A, m = m, n = n, comm = comm,
                           seedLocal = seedLocal,
                           gather = False, timings = True)
        # A_had is scattered, so apply the sparse stack on the local blocks
        # directly (it rank-offsets the seed and reduces to the root itself)
        A_sketch, _, t_S = sparse_stack_local(A_had, m_local, n, l, comm,
                                    seed = seedGlobal, testing = False,
                                    timings = True, zeta = zeta)
        if side == 'right':
            A_sketch = deep_transpose(A_sketch, A_sketch.shape[1]).reshape((A_sketch.shape[1], A_sketch.shape[0])) if rank == 0 else None
        return A_sketch, t_had + t_S
    else:
        A_had = bd_randHadamard(A = A, m = m, n = n, comm = comm,
                           seedLocal = seedLocal,
                           gather = False, timings = False)
        # A_had is scattered, so apply the sparse stack on the local blocks
        # directly (it rank-offsets the seed and reduces to the root itself)
        A_sketch, _ = sparse_stack_local(A_had, m_local, n, l, comm,
                                    seed = seedGlobal, testing = False,
                                    timings = False, zeta = zeta)
        if side == 'right':
            A_sketch = deep_transpose(A_sketch, A_sketch.shape[1]).reshape((A_sketch.shape[1], A_sketch.shape[0])) if rank == 0 else None
        return A_sketch

def cart_hrht(A: np.array, m: int, n:int, l:int, comm: MPI.Comm, s:int = 4,
              seedLocal: int = 166297, seedGlobal: int = 257, side: str = 'left',
              scattered = False):
    '''
    2d block structured hashed randomized Hadamard transform (cart-block HRHT) distributed 
    among sqrt(p) x sqrt(p) processors

    Omega = S * [ HD  HD  ... HD 
                  ... ... ... ...
                  HD  HD  ... HD  ]

    :param A: matrix to sketch (mxn)
    :param m: number of rows in the matrix
    :param n: number of nonzero elements per column in the S matrix
    :param l: sketching size
    :param comm: MPI communicator
    :param s: number of nonzero elements per column in S
    :param seedLocal: seed to use for the randomized Hadamard transforms
    :param seedGlobal: seed to use for the s-hashing/OSNAP matrix
    :param side: string, right or left sketching
    :param scattered: wheather A is already scattered among processors or not
    '''

