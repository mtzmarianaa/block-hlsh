# We allow parallelism in numpy operations
from os import environ, cpu_count
threads_to_use = cpu_count()
environ['OMP_NUM_THREADS'] = str(threads_to_use)


import numpy as np
from mpi4py import MPI
import time
try:
    from .lsh import bd_randHadamard, c_randHadamard
    from .sampling import s_hashing
    from .utils import deep_transpose
    from .other_sketches import sparse_stack, sparse_stack_bcast
except ImportError:  # Support direct module execution during local debugging.
    from lsh import bd_randHadamard, c_randHadamard
    from sampling import s_hashing
    from utils import deep_transpose
    from other_sketches import sparse_stack, sparse_stack_bcast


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
            rotLevel: int = 5, timings = False):
    '''
    Column block hashed randomized Hadamard transform (c-block HRHT) distributed among p processors
        Omega = S*[HD HD ... HD]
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
                        seedLocal = seedLocal, rotLevel = rotLevel, timings = True)
        A_sketch, _, t_S = sparse_stack(A_had, m//size, n, l, comm, 
                                              seed = seedGlobal, testing = False,
                                              timings = True)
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
                        seedLocal = seedLocal, rotLevel = rotLevel, timings = False)
        A_sketch, _ = sparse_stack_bcast(A_had, m//size, n, l, comm, 
                                              seed = seedGlobal, 
                                              timings = False)
        if side == 'right':
            A_sketch = deep_transpose(A_sketch, A_sketch.shape[1]).reshape((A_sketch.shape[1], A_sketch.shape[0])) if rank == 0 else None
        return A_sketch



def bd_hrht(A: np.array, m: int, n: int, l: int, comm: MPI.Comm,
            seedLocal: int = 166297, 
            seedGlobal: int = 257, 
            side: str = "left", 
            timings = False):
    '''
    Column block hashed randomized Hadamard transform (c-block HRHT) distributed among p processors
        Omega = S*[HD HD ... HD]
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
        # But A_had is scattered so we apply the sparse stack also scattered
        A_sketch_local, _, t_S = sparse_stack(A_had, m_local, n, l, comm, 
                                    seed = seedGlobal + rank, testing = False,
                                    timings = True)
        # Then we need to reduce the sketch to the root
        t_start = time.time()
        A_sketch = np.zeros((l, n), dtype=np.float64) if rank == 0 else None
        comm.Reduce(A_sketch_local, A_sketch, op = MPI.SUM, root = 0)
        t_end = time.time() - t_start
        if side == 'right':
            A_sketch = deep_transpose(A_sketch, A_sketch.shape[1]).reshape((A_sketch.shape[1], A_sketch.shape[0])) if rank == 0 else None
        return A_sketch, t_had + t_S + t_end
    else:
        A_had = bd_randHadamard(A = A, m = m, n = n, comm = comm, 
                           seedLocal = seedLocal,
                           gather = False, timings = False)
        # But A_had is scattered so we apply the sparse stack also scattered
        A_sketch_local = sparse_stack(A_had, m_local, n, l, comm, 
                                    seed = seedGlobal + rank, testing = False,
                                    timings = False)
        # Then we need to reduce the sketch to the root
        A_sketch = np.zeros((l, n), dtype=np.float64) if rank == 0 else None
        comm.Reduce(A_sketch_local, A_sketch, op = MPI.SUM, root = 0)
        if side == 'right':
            A_sketch = deep_transpose(A_sketch, A_sketch.shape[1]).reshape((A_sketch.shape[1], A_sketch.shape[0])) if rank == 0 else None
        return A_sketch

def cart_hrht(A: np.array, m: int, n:int, l:int, comm: MPI.Comm, s:int = 4,
              seedLocal: int = 166297, seedGlobal: int = 257, side: str = 'left',
              rotLevel: int = 5,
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

