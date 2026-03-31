# This is the file that incorporates other sketching matrices that we're going to use
# to compare our block hlsh method with. So far
# Gaussian sketching matrix - both left and right, 1D matrix matrix multiply
# SparseStack - both left and right, 1D matrix matrix multiply

import numpy as np
from mpi4py import MPI
from math import sqrt
from scipy.sparse import csr_matrix, coo_matrix, vstack
try:
    from .sampling import sparsesign
    from .utils import deep_transpose
except ImportError:  # Support direct module execution during local debugging.
    from sampling import sparsesign
    from utils import deep_transpose


import time


def gaussian_sketch_1d(A, l, comm, side="left", seed=257, timings = False):
    """
    Apply a Gaussian sketch to `A` via row-wise scattering - 1D matrix matrix multiply.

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
    t_start = time.time()
    rows = comm.bcast(rows, root=0)
    cols = comm.bcast(cols, root=0)
    t_setup = time.time() - t_start
    if rows % size != 0:
        raise ValueError("Matrix rows must be divisible by the number of MPI ranks")
    t_start = time.time()
    block_rows = rows // size
    sendcounts = [block_rows * cols] * size
    displs = np.arange(size, dtype=int) * block_rows * cols
    localA = np.empty((block_rows, cols), dtype=np.float64)
    flat_send = A if rank == 0 else None
    comm.Barrier()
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
    t_endSketch = time.time() - t_start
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
    if timings:
        return recv_buffer, local_result, t_setup + t_endSketch
    else:
        return recv_buffer, local_result


def sparse_stack(A, m, n, l, comm, side = "left", seed = 257, testing = True, timings = False):
    '''
    Sketches A using a sparse stack matrix. 

    :param A: matrix to sketch (mxn)
    :param l: sketching dimension INT
    :param comm: MPI communicator
    :param side: string, left or right sketching
    :param seed: random seed to use
    :param testing: if to output the sketching matrix or not (debugging)
    :param timings: if timings should be in the output or not

    NOTE: this might not be the best implementation ever but at least
    it should be somehow comparable with the way I've been implementing other things

    NOTE 2: This is done 
    '''
    rank = comm.Get_rank()
    size = comm.Get_size()
    if( l % size != 0):
        raise ValueError("Sketching dimension l must be divisible by the number of MPI ranks")
    A_sketch = np.zeros((1,1), dtype = np.float64)
    if rank == 0:
        if side == 'right':
            A = deep_transpose(A, A.shape[1]).reshape((A.shape[1], A.shape[0]))
        A_sketch = np.zeros((l, n), dtype=np.float64)
    # comm.Barrier()
    # Get the sizes of the individual sparsesign matrices (l/size)
    t_start = time.time()
    l_local = int( l / size ) 
    m_local = int( m / size )
    # Now we scatter A_ among the processors (row wise)
    A_local = np.zeros((m_local, n), dtype=np.float64)
    sendcounts = [m_local * n] * size
    displs = [i * m_local * n for i in range(size)]
    comm.Scatterv([A, sendcounts, displs, MPI.DOUBLE], A_local, root=0) # Row blocks of A_
    t_setup = time.time() - t_start
    # Then in each processor we apply the local sketching matrix. But each one
    # needs to be applied row block wise
    if testing:
        t_start = time.time()
        S_local_col = np.zeros((l, m_local), dtype=np.float64) # Whole block column
        for i in range(size):
            C_local_local = sparsesign( l_local, m_local, 1, seed = seed + rank + i*size, return_S = True) # Sub sub row column block
            S_local_col[i*l_local:(i+1)*l_local, :] = (1/sqrt(size))*C_local_local.toarray()
        Asketch_local = S_local_col @ A_local
        S_local_col_T = deep_transpose(S_local_col, m_local).reshape((m_local, l)) # To do the gather
        gather_counts_S = np.full(size, l * m_local, dtype=int)
        gather_displs_S = np.arange(size, dtype=int) * l * m_local
        ST = np.zeros((m, l), dtype=np.float64) if rank == 0 else None
        # comm.Barrier()
        comm.Gatherv(S_local_col_T, [ST, gather_counts_S, gather_displs_S, MPI.DOUBLE], root=0) # Big S
        S = ST.T if rank == 0 else None
        t_end = time.time() - t_start
    else:
        S_local_col = coo_matrix( (0, m_local) )
        t_start = time.time()
        for i in range(size):
            C_local_local = sparsesign( l_local, m_local, 1, seed = seed + rank + i*size, return_S = True) # Sub sub row column block
            S_local_col = vstack( [S_local_col, C_local_local], format = 'coo' )
        Asketch_local = S_local_col.tocsr() @ A_local
        t_end = time.time() - t_start
    # comm.Barrier()
    t_start = time.time()
    comm.Reduce(Asketch_local, A_sketch, op = MPI.SUM, root = 0)
    t_reduce = time.time() - t_start
    if side == "right" and rank == 0:
        A_sketch = deep_transpose(A_sketch, n).reshape((n, l))
    # comm.Barrier()
    if testing:
        if timings:
            return A_sketch, Asketch_local, S, t_setup + t_end + t_reduce
        else:
            return A_sketch, Asketch_local, S
    else:
        if timings:
            return A_sketch, Asketch_local, t_setup + t_end + t_reduce
        else:
            return A_sketch, Asketch_local
    

def sparse_stack_bcast(A, m, n, l, comm, seed = 257, timings = False):
    '''
    Sketches A using a sparse stack matrix. SKETCH FROM LEFT

    :param A: local matrix to sketch (mxn)
    :param m: rows in A
    :param l: sketching dimension INT
    :param comm: MPI communicator
    :param seed: random seed to use

    NOTE: this might not be the best implementation ever but at least
    it should be somehow comparable with the way I've been implementing other things

    NOTE 2: This is done using a broadcast in A and then a gather
    '''
    rank = comm.Get_rank()
    size = comm.Get_size()
    if( l % size != 0):
        raise ValueError("Sketching dimension l must be divisible by the number of MPI ranks")
    A = np.zeros((m,n), dtype=np.float64) if rank != 0 else A
    t_start = time.time()
    comm.Bcast(A, root=0)
    l_local = l//size
    A_sketch_local = np.zeros((l_local, n), dtype=np.float64) # Local part of sketch (row blocks)
    entries, rows, cols = sparsesign( l_local, m, 1, seed = seed + rank, return_S = False) # Local part of S
    np.add.at(A_sketch_local, rows, entries[:, None]*A[cols] ) # Local sketching
    A_sketch = np.zeros((l, n), dtype=np.float64) if rank == 0 else None
    gather_counts = np.full(size, l_local * n, dtype=int)
    gather_displs = np.arange(size, dtype=int) * l_local * n
    comm.Gatherv(A_sketch_local, [A_sketch, gather_counts, gather_displs, MPI.DOUBLE], root=0)
    t_end = time.time() - t_start
    if timings:
        return A_sketch, A_sketch_local, t_end
    else:
        return A_sketch, A_sketch_local


