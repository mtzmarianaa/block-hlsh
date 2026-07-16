# This is the file that incorporates other sketching matrices that we're going to use
# to compare our block hlsh method with. So far
# Gaussian sketching matrix - both left and right, 1D matrix matrix multiply
# SparseStack - both left and right, 1D matrix matrix multiply

import numpy as np
from mpi4py import MPI
from math import sqrt
from scipy.sparse import coo_matrix, vstack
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

    When `side=='left'`, A is (m x n) and this computes Omega*A with Omega
    (l x m) Gaussian, returning an (l x n) sketch. Requires n divisible by
    the number of ranks. Internally A.T is scattered by rows and the gathered
    (n x l) product A.T*Omega.T is transposed back before returning.

    When `side=='right'`, A is (n x m) and this computes A*Omega with Omega
    (m x l) Gaussian, returning an (n x l) sketch. Requires n divisible by
    the number of ranks.

    Vector inputs are also supported. For 'left', b of shape (m,) or (m, 1)
    yields Omega*b of shape (l,) or (l, 1); for 'right', v of shape (m,) or
    (1, m) yields v*Omega of shape (l,) or (1, l). Vectors are sketched by
    splitting the contracted dimension m across ranks and summing partial
    products, so they carry no divisibility requirement. The same seed draws
    the same Omega as the matrix path.

    Returns the assembled matrix on rank 0 plus the local chunk that each
    process computed (for 'right' a row block of the result; for 'left' a
    row block of the transposed result, i.e. a column block of Omega*A; for
    vectors the local partial product).
    """
    rank = comm.Get_rank()
    size = comm.Get_size()
    if rank == 0:
        if side == 'left':
            is_vec = A.ndim == 1 or A.shape[1] == 1
        else:
            is_vec = A.ndim == 1 or A.shape[0] == 1
    else:
        is_vec = None
    is_vec = comm.bcast(is_vec, root=0)
    if is_vec:
        return _gaussian_sketch_1d_vector(A, l, comm, side, seed, timings)
    if side == 'left' and rank == 0:
        # Scatterv sends raw buffer memory, so the transpose must be
        # materialized contiguously before scattering.
        A = np.ascontiguousarray(A.T)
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
    if rank == 0 and side == 'left':
        # Gathered buffer holds A.T @ Omega.T of shape (n, l); the left
        # sketch Omega @ A is its transpose.
        recv_buffer = np.ascontiguousarray(recv_buffer.T)
    comm.Barrier()
    if timings:
        return recv_buffer, local_result, t_setup + t_endSketch
    else:
        return recv_buffer, local_result


def _gaussian_sketch_1d_vector(A, l, comm, side, seed, timings):
    """
    Gaussian-sketch a vector by splitting the contracted dimension m across
    ranks: each rank multiplies its block of the vector with its row block of
    omega (m x l) and the partial (l,) products are Reduce-summed on rank 0.

    Omega is drawn on rank 0 exactly as in the matrix path (shape (m, l),
    scale 1/sqrt(m)), so the same seed yields the same Omega for a matrix
    and a vector sketch. Uneven block sizes are allowed, so m need not be
    divisible by the number of ranks.
    """
    rank = comm.Get_rank()
    size = comm.Get_size()
    t_start = time.time()
    if rank == 0:
        orig_ndim = A.ndim
        v = np.ascontiguousarray(A, dtype=np.float64).reshape(-1)
        m = v.shape[0]
    else:
        v = None
        m = None
    m = comm.bcast(m, root=0)
    t_setup = time.time() - t_start
    t_start = time.time()
    counts = np.full(size, m // size, dtype=int)
    counts[: m % size] += 1
    displs = np.concatenate(([0], np.cumsum(counts[:-1])))
    local_v = np.empty(counts[rank], dtype=np.float64)
    comm.Barrier()
    comm.Scatterv([v, counts, displs, MPI.DOUBLE], local_v, root=0)
    if rank == 0:
        np.random.seed(seed)
        omega = 1/sqrt(m)*np.random.normal(scale=1.0, size=(m, l))
    else:
        omega = None
    local_omega = np.empty((counts[rank], l), dtype=np.float64)
    comm.Scatterv([omega, counts * l, displs * l, MPI.DOUBLE], local_omega, root=0)
    local_result = local_v @ local_omega
    result = np.zeros(l, dtype=np.float64) if rank == 0 else None
    comm.Barrier()
    comm.Reduce(local_result, result, op=MPI.SUM, root=0)
    t_endSketch = time.time() - t_start
    if rank == 0 and orig_ndim == 2:
        # Match the orientation of the sketched input: Omega@b is a column
        # for side='left', v@Omega is a row for side='right'.
        result = result.reshape((l, 1)) if side == 'left' else result.reshape((1, l))
    comm.Barrier()
    if timings:
        return result, local_result, t_setup + t_endSketch
    else:
        return result, local_result


def sparse_stack(A, m, n, l, comm, side="left", seed=257, zeta=1, testing=True, timings=False):
    '''
    Sketches A with a sparse stack matrix S (l x m): S*A for side='left',
    A*S' for side='right' (A is then (n x m) on entry and the result (n x l)).

    S has l rows split into min(zeta, l) blocks of size ~ l//zeta; every
    column has exactly one nonzero per block, at a uniformly random row
    within the block, equal to +-1/sqrt(zeta) with equal probability
    (Camano/Epperly structure). S is assembled column-block-wise: rank r
    builds S_r (l x m/p) from seed + rank, so S = [S_0 | ... | S_{p-1}]
    and every column of S keeps exactly min(zeta, l) nonzeros no matter
    how many ranks are used.

    :param A: matrix to sketch, valid on rank 0 ((m x n) for 'left', (n x m) for 'right')
    :param m: contracted dimension (must be divisible by the number of ranks)
    :param n: remaining dimension
    :param l: sketching dimension INT
    :param comm: MPI communicator
    :param side: string, left or right sketching
    :param seed: base random seed (each rank adds its rank internally)
    :param zeta: number of nonzeros per column of S
    :param testing: if True, also output the full sketching matrix S
    :param timings: if timings should be in the output or not
    '''
    rank = comm.Get_rank()
    size = comm.Get_size()
    if m % size != 0:
        raise ValueError("Contracted dimension m must be divisible by the number of MPI ranks")
    A_sketch = np.zeros((1, 1), dtype=np.float64)
    if rank == 0:
        if side == 'right':
            A = deep_transpose(A, A.shape[1]).reshape((A.shape[1], A.shape[0]))
        A_sketch = np.zeros((l, n), dtype=np.float64)
    t_start = time.time()
    m_local = m // size

    A_local = np.zeros((m_local, n), dtype=np.float64)
    sendcounts = [m_local * n] * size
    displs = [i * m_local * n for i in range(size)]
    comm.Scatterv([A, sendcounts, displs, MPI.DOUBLE], A_local, root=0)
    t_setup = time.time() - t_start

    out = _sparse_stack_apply_local(A_local, m_local, n, l, comm, seed, zeta, testing)
    if testing:
        A_sketch_root, Asketch_local, S, t_end = out
    else:
        A_sketch_root, Asketch_local, t_end = out
    if rank == 0:
        A_sketch = A_sketch_root
        if side == "right":
            A_sketch = deep_transpose(A_sketch, n).reshape((n, l))

    if testing:
        if timings:
            return A_sketch, Asketch_local, S, t_setup + t_end
        else:
            return A_sketch, Asketch_local, S
    else:
        if timings:
            return A_sketch, Asketch_local, t_setup + t_end
        else:
            return A_sketch, Asketch_local


def _sparse_stack_apply_local(A_local, m_local, n, l, comm, seed, zeta, testing):
    '''
    Shared core of the sparse stack: rank r builds its column block
    S_r (l x m_local) from seed + rank, applies it to its local row block
    and the partial sketches are Reduce-summed on rank 0, yielding
    sum_r S_r A_r = [S_0 | ... | S_{p-1}] * A on rank 0.

    Returns (A_sketch@root, Asketch_local[, S@root], elapsed).
    '''
    rank = comm.Get_rank()
    size = comm.Get_size()
    zeta_eff = min(int(zeta), l)
    total_scale = 1.0 / sqrt(zeta_eff)
    seed_r = seed + rank if seed is not None else None

    t_start = time.time()
    C = sparsesign(l, m_local, zeta_eff, seed=seed_r, scale=total_scale, return_S=True)
    if testing:
        S_local_col = C.toarray()
        Asketch_local = S_local_col @ A_local
        S_local_col_T = deep_transpose(S_local_col, m_local).reshape((m_local, l))
        gather_counts_S = np.full(size, l * m_local, dtype=int)
        gather_displs_S = np.arange(size, dtype=int) * l * m_local
        ST = np.zeros((size * m_local, l), dtype=np.float64) if rank == 0 else None
        comm.Gatherv(S_local_col_T, [ST, gather_counts_S, gather_displs_S, MPI.DOUBLE], root=0)
        S = ST.T if rank == 0 else None
    else:
        Asketch_local = C.tocsr() @ A_local

    A_sketch = np.zeros((l, n), dtype=np.float64) if rank == 0 else None
    comm.Reduce(Asketch_local, A_sketch, op=MPI.SUM, root=0)
    t_end = time.time() - t_start

    if testing:
        return A_sketch, Asketch_local, S, t_end
    else:
        return A_sketch, Asketch_local, t_end


def sparse_stack_local(A_local, m_local, n, l, comm, side="left", seed=257, zeta=1,
                       testing=False, timings=False):
    '''
    Sparse stack for an ALREADY-DISTRIBUTED matrix (no scatter). Mirrors the
    C++ sparse_stack_local().

    Rank r holds A_local (m_local x n), its row block of the (m x n) matrix
    being contracted (m = p*m_local; for side='right' the caller distributes
    the transpose of its (n x m) matrix). Rank r builds S_r (l x m_local)
    from seed + rank with the same block structure as sparse_stack, and the
    partial products S_r @ A_local are summed on rank 0:
        sum_r S_r A_r = S*A,   S = [S_0 | ... | S_{p-1}]  (l x m).
    Every column of S has exactly min(zeta, l) nonzeros, +-1/sqrt(zeta),
    regardless of the number of ranks. For side='right' the root result is
    returned transposed, (n x l) = A*S'.

    :param A_local: this rank's (m_local x n) block
    :param m_local: rows of the local block (same on every rank)
    :param n: columns of the local block
    :param l: sketching dimension INT
    :param comm: MPI communicator
    :param side: 'left' returns S*A (l x n), 'right' returns A*S' (n x l)
    :param seed: base random seed (each rank adds its rank internally)
    :param zeta: number of nonzeros per column of S
    :param testing: if True, also output the full sketching matrix S
    :param timings: if timings should be in the output or not
    '''
    rank = comm.Get_rank()

    out = _sparse_stack_apply_local(np.ascontiguousarray(A_local, dtype=np.float64),
                                    m_local, n, l, comm, seed, zeta, testing)
    if testing:
        A_sketch, Asketch_local, S, t_end = out
    else:
        A_sketch, Asketch_local, t_end = out

    if side == "right" and rank == 0:
        A_sketch = deep_transpose(A_sketch, n).reshape((n, l))

    if testing:
        if timings:
            return A_sketch, Asketch_local, S, t_end
        else:
            return A_sketch, Asketch_local, S
    else:
        if timings:
            return A_sketch, Asketch_local, t_end
        else:
            return A_sketch, Asketch_local


def sparse_stack_bcast(A, m, n, l, comm, side="left", seed=257, zeta=1, timings=False):
    '''
    Sketches A using a sparse stack matrix via broadcast strategy:
    S*A for side='left', A*S' for side='right' (A is then (n x m) on entry
    and the result (n x l)).

    Builds a global S (l x m) with exactly min(zeta, l) NZs per column using
    the Camano/Epperly block structure (l rows split into ~l//zeta-sized
    blocks, one +-1/sqrt(zeta) entry per column per block). All ranks use the
    same seed to construct the global structure; each rank filters to its own
    l/size row range, so S is identical regardless of the number of ranks.

    :param A: matrix to sketch, valid on rank 0 ((m x n) for 'left', (n x m) for 'right')
    :param m: contracted dimension
    :param n: remaining dimension
    :param l: sketching dimension (must be divisible by size)
    :param comm: MPI communicator
    :param side: string, left or right sketching
    :param seed: random seed (same on all ranks)
    :param zeta: number of nonzeros per column in full S
    '''
    rank = comm.Get_rank()
    size = comm.Get_size()
    if l % size != 0:
        raise ValueError("Sketching dimension l must be divisible by the number of MPI ranks")

    if rank == 0 and side == 'right':
        A = deep_transpose(A, A.shape[1]).reshape((A.shape[1], A.shape[0]))
    A = np.zeros((m, n), dtype=np.float64) if rank != 0 else A
    t_start = time.time()
    comm.Bcast(A, root=0)

    l_local    = l // size
    zeta_eff   = min(int(zeta), l)
    total_scale = 1.0 / sqrt(zeta_eff)

    A_sketch_local = np.zeros((l_local, n), dtype=np.float64)
    # All ranks use the same seed; global_d=l filters each rank to its row range
    entries, rows, cols = sparsesign(l_local, m, zeta_eff,
                                     seed=seed, scale=total_scale,
                                     global_d=l, row_start=rank * l_local)
    np.add.at(A_sketch_local, rows, entries[:, None] * A[cols])

    A_sketch = np.zeros((l, n), dtype=np.float64) if rank == 0 else None
    gather_counts = np.full(size, l_local * n, dtype=int)
    gather_displs = np.arange(size, dtype=int) * l_local * n
    comm.Gatherv(A_sketch_local, [A_sketch, gather_counts, gather_displs, MPI.DOUBLE], root=0)
    t_end = time.time() - t_start

    if side == 'right' and rank == 0:
        A_sketch = deep_transpose(A_sketch, n).reshape((n, l))

    if timings:
        return A_sketch, A_sketch_local, t_end
    else:
        return A_sketch, A_sketch_local
