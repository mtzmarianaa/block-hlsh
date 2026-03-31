import numpy as np
import os
import time
from mpi4py import MPI
try:
    from .lsh_blocks import mixRows, randGivens, randHadamard
    from .utils import deep_transpose
except ImportError:  # Support direct module execution during local debugging.
    from lsh_blocks import mixRows, randGivens, randHadamard
    from utils import deep_transpose

# Application of a chosen LSH to a full matrix. Parallelization
# enabled with mpi4py


def c_randHadamard(A: np.array, m: int, n: int, comm: MPI.Comm, 
                   seedLocal: int = 166297, 
                   rotLevel: int = 5, timings = False):
    '''
    1D Block column randomized Hadamard transform with desired rotation level. We scatter A along p
    processors row wise. 
    :param A: matrix to which the block LSH is going to be applied to
    :param m: number of rows in the matrix
    :param n: number of columns in the matrix
    :param comm: MPI communicator
    :param seedLocal: local seed for each of the randomized Hadamard transform blocks
    :param side: left or right sketching
    :param rotLevel: level of rotation, check lsh_blocks.py for more details
    :param timings: if timings should  be in the output or not
    '''
    rank = comm.Get_rank()
    size = comm.Get_size()
    # Scatter A
    t_start = time.time()
    m_local = m // size
    A_local = np.zeros((m_local, n), dtype=np.float64)
    sendcounts = [m_local * n] * size
    displs = [i * m_local * n for i in range(size)]
    comm.Scatterv([A, sendcounts, displs, MPI.DOUBLE], A_local, root=0) 
    locH = randHadamard(A_local, m_local, seedLocal = seedLocal + rank , rotLevel = rotLevel) # size (m_local, n)
    comm.Barrier()
    A_had = np.zeros((m_local, n), dtype=np.float64) if rank == 0 else None
    comm.Reduce(locH, A_had, op = MPI.SUM, root = 0)
    t_end = time.time()
    if timings:
        return A_had, t_end - t_start
    else:
        return A_had

def bd_randHadamard(A: np.array, m: int, n:int, comm: MPI.Comm, 
                    seedLocal: int = 166297, 
                    gather = False,
                    timings = False):
    '''
    Block diagonal randomized Hadamard transform with desired rotation level. We scatter A along p
    processors row wise. 
    :param A: matrix to which the block LSH is going to be applied to
    :param m: number of rows in the matrix
    :param n: number of columns in the matrix
    :param comm: MPI communicator
    :param seedLocal: local seed for each of the randomized Hadamard transform blocks
    :param rotLevel: level of rotation, check lsh_blocks.py for more details
    :param timings: if timings should  be in the output or not
    IF THE MATRIX WAS GIVEN SCATTERED, WE ASSUME THAT IT WAS SCATTERED CORRECTLY FOR LEFT OR RIGHT 
    '''
    size = comm.Get_size()
    rank = comm.Get_rank()

    assert m%size == 0, "Matrix size not compatible with number of processors used"

    m_local = m//size

    t_start = time.time()
    # Scatter the matrix
    A_local = np.zeros((m_local, n), dtype = np.float64) # Local matrix to which we apply the block LSH
    comm.Scatterv(A, A_local, root = 0) # Distribute the rows of A accordingly
    # Apply block wise Hadamard transform
    A_had = randHadamard(np.ascontiguousarray( A_local ), m_local, seedLocal = seedLocal + rank , rotLevel = 0) # size (m_local, n)
    # If we need to gather it, gather it
    if gather:
        A_temp = np.zeros((m, n), dtype=np.float64) if rank == 0 else None
        comm.Gatherv(A_temp, A_had, root = 0)
        A_had = A_temp
    t_end = time.time() - t_start
    if timings:
        return A_had, t_end
    else:
        return A_had

