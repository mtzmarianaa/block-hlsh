import numpy as np
import os
import time
from mpi4py import MPI
try:
    from .lsh_blocks import mixRows, randGivens, randHadamard, randHadamardDHD, randKac
    from .utils import deep_transpose
except ImportError:  # Support direct module execution during local debugging.
    from lsh_blocks import mixRows, randGivens, randHadamard, randHadamardDHD, randKac
    from utils import deep_transpose

# Application of a chosen LSH to a full matrix. Parallelization
# enabled with mpi4py


def c_randHadamard(A: np.array, m: int, n: int, comm: MPI.Comm, 
                   seedLocal: int = 166297, 
                   timings = False):
    r'''
    1D Block column randomized Hadamard transform. We scatter A along p
    processors row wise. Each block is \tilde{D}^{i} (1/sqrt(r)) H D^{i} (orthogonal), where
    \tilde{D}^{i} and D^{i} are independent diagonal matrices with entries +1 or -1 (r = m/p),
    check randHadamardDHD in lsh_blocks.py.
        :param A: matrix to which the block LSH is going to be applied to
        :param m: number of rows in the matrix
        :param n: number of columns in the matrix
        :param comm: MPI communicator
        :param seedLocal: local seed for each of the randomized Hadamard transform blocks
                          (rank 0's value is broadcast, block i uses seedLocal + i)
        :param timings: if timings should  be in the output or not
    '''
    rank = comm.Get_rank()
    size = comm.Get_size()
    seedLocal = comm.bcast(seedLocal, root=0)
    # Scatter A
    t_start = time.time()
    m_local = m // size
    A_local = np.zeros((m_local, n), dtype=np.float64)
    sendcounts = [m_local * n] * size
    displs = [i * m_local * n for i in range(size)]
    comm.Scatterv([A, sendcounts, displs, MPI.DOUBLE], A_local, root=0) 
    locH = randHadamardDHD(A_local, m_local, seedLocal = seedLocal + rank) # size (m_local, n)
    comm.Barrier()
    A_had = np.zeros((m_local, n), dtype=np.float64) if rank == 0 else None
    comm.Reduce(locH, A_had, op = MPI.SUM, root = 0)
    t_end = time.time()
    if timings:
        return A_had, t_end - t_start
    else:
        return A_had

def c_randKac(A: np.array, m: int, n: int, comm: MPI.Comm, nRounds: int,
              seedLocal: int = 166297, 
              timings = False):
    r'''
    1D Block column randomized Kac walk. We scatter A along p processors row wise.
    Each block K^{i} (r x r, r = m/p) is a randomized Kac walk of nRounds single pair
    rotations (orthogonal), check randKac in lsh_blocks.py. The output is
    sum_i K^{i} A_i = [K^{1} ... K^{p}] A, of size (m/p, n) on rank 0.
        :param A: matrix to which the block LSH is going to be applied to
        :param m: number of rows in the matrix
        :param n: number of columns in the matrix
        :param comm: MPI communicator
        :param nRounds: number of Kac rotations in every block
        :param seedLocal: local seed for the Kac walks (rank 0's value is broadcast).
                          randKac reseeds round k at seed + 1000*k, so block i uses
                          seed = seedLocal + 1000*nRounds*i and no two blocks share a round seed
        :param timings: if timings should  be in the output or not
    '''
    rank = comm.Get_rank()
    size = comm.Get_size()
    seedLocal = comm.bcast(seedLocal, root=0)
    nRounds = comm.bcast(nRounds, root=0)
    # Scatter A
    t_start = time.time()
    m_local = m // size
    A_local = np.zeros((m_local, n), dtype=np.float64)
    sendcounts = [m_local * n] * size
    displs = [i * m_local * n for i in range(size)]
    comm.Scatterv([A, sendcounts, displs, MPI.DOUBLE], A_local, root=0) 
    locK = randKac(A_local, m_local, seedLocal = seedLocal + 1000*nRounds*rank, nRounds = nRounds) # size (m_local, n)
    comm.Barrier()
    A_kac = np.zeros((m_local, n), dtype=np.float64) if rank == 0 else None
    comm.Reduce(locK, A_kac, op = MPI.SUM, root = 0)
    t_end = time.time()
    if timings:
        return A_kac, t_end - t_start
    else:
        return A_kac

def bd_randHadamard(A: np.array, m: int, n:int, comm: MPI.Comm, 
                    seedLocal: int = 166297, 
                    gather = False,
                    timings = False):
    '''
    Block diagonal randomized Hadamard transform (blocks H D1_i). We scatter A along p
    processors row wise. 
    :param A: matrix to which the block LSH is going to be applied to
    :param m: number of rows in the matrix
    :param n: number of columns in the matrix
    :param comm: MPI communicator
    :param seedLocal: local seed for each of the randomized Hadamard transform blocks
                      (rank 0's value is broadcast, block i uses seedLocal + i)
    :param timings: if timings should  be in the output or not
    IF THE MATRIX WAS GIVEN SCATTERED, WE ASSUME THAT IT WAS SCATTERED CORRECTLY FOR LEFT OR RIGHT 
    '''
    size = comm.Get_size()
    rank = comm.Get_rank()

    assert m%size == 0, "Matrix size not compatible with number of processors used"

    m_local = m//size
    seedLocal = comm.bcast(seedLocal, root=0) # Block i uses seedLocal + i, never a shared seed

    t_start = time.time()
    # Scatter the matrix
    A_local = np.zeros((m_local, n), dtype = np.float64) # Local matrix to which we apply the block LSH
    comm.Scatterv(A, A_local, root = 0) # Distribute the rows of A accordingly
    # Apply block wise Hadamard transform
    A_had = randHadamard(np.ascontiguousarray( A_local ), m_local, seedLocal = seedLocal + rank) # size (m_local, n)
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

