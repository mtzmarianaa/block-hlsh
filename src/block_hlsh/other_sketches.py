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
    Apply a Gaussian sketch to `A` - 1D matrix matrix multiply split along the
    contracted dimension m.

    When `side=='left'`, A is (m x n) and this computes Omega.T*A with Omega
    (m x l) Gaussian, returning an (l x n) sketch.

    When `side=='right'`, A is (n x m) and this computes A*Omega with Omega
    (m x l) Gaussian, returning an (n x l) sketch.

    Vector inputs are also supported. For 'left', b of shape (m,) or (m, 1)
    yields Omega*b of shape (l,) or (l, 1); for 'right', v of shape (m,) or
    (1, m) yields v*Omega of shape (l,) or (1, l). The same seed and m draw
    the same Omega for a matrix and a vector.

    The contracted dimension m is split across ranks (uneven blocks allowed,
    so nothing has to be divisible by the number of ranks): rank r gets its
    rows X_r of X = A ('left') or X = A.T ('right'), draws its own rows
    Omega_r of the (m x l) Gaussian locally and the partial products
    Omega_r.T * X_r (l x n) are Reduce-summed on rank 0. Omega is never
    broadcast nor held in full: it is drawn in chunks of _GAUSS_CHUNK rows,
    chunk c from the generator default_rng([seed, c]), so Omega only depends
    on the seed (rank 0's, broadcast) and not on the number of ranks.

    Returns the assembled matrix on rank 0 plus the local chunk of each
    process: for a 'right' matrix sketch the rank's row block of the
    (n x l) result (row blocks as evenly split as possible), otherwise the
    rank's partial product Omega_r.T * X_r (l x n).
    """
    rank = comm.Get_rank()
    size = comm.Get_size()
    t_start = time.time()
    if rank == 0:
        A = np.asarray(A, dtype=np.float64)
        in_ndim = A.ndim
        if A.ndim == 1:
            X = A.reshape((-1, 1))
        else:
            X = A if side == 'left' else A.T
        # Scatterv sends raw buffer memory, so X must be contiguous
        X = np.ascontiguousarray(X)
        m, n = X.shape
    else:
        X = in_ndim = m = n = None
    m, n, in_ndim, seed = comm.bcast((m, n, in_ndim, seed), root=0)
    t_setup = time.time() - t_start
    t_start = time.time()
    counts, displs = _even_split(m, size)
    X_local = np.empty((counts[rank], n), dtype=np.float64)
    comm.Barrier()
    comm.Scatterv([X, counts * n, displs * n, MPI.DOUBLE], X_local, root=0)
    local_result = _gaussian_rows_T_times(X_local, displs[rank], l, seed)
    result = np.empty((l, n), dtype=np.float64) if rank == 0 else None
    comm.Barrier()
    comm.Reduce(local_result, result, op=MPI.SUM, root=0)
    t_endSketch = time.time() - t_start
    if rank == 0:
        # result = Omega.T * X: (l x n) is already Omega*A for 'left',
        # 'right' wants A*Omega = (Omega.T * A.T).T
        if side != 'left':
            result = np.ascontiguousarray(result.T)
        if in_ndim == 1:
            result = result.reshape(-1)
    if side != 'left' and in_ndim == 2 and n > 1:
        # Every rank keeps its row block of the (n x l) sketch A*Omega
        rcounts, rdispls = _even_split(n, size)
        local_result = np.empty((rcounts[rank], l), dtype=np.float64)
        comm.Scatterv([result, rcounts * l, rdispls * l, MPI.DOUBLE], local_result, root=0)
    comm.Barrier()
    if timings:
        return result, local_result, t_setup + t_endSketch
    else:
        return result, local_result


# Rows of the Gaussian Omega drawn per generator call in gaussian_sketch_1d
_GAUSS_CHUNK = 4096

def _even_split(m, size):
    '''
    Counts and displacements splitting m rows among size ranks as evenly as possible
    '''
    counts = np.full(size, m // size, dtype=np.int64)
    counts[: m % size] += 1
    displs = np.concatenate(([0], np.cumsum(counts[:-1]))).astype(np.int64)
    return counts, displs

def _gaussian_rows_T_times(X_local, row_start, l, seed, chunk = _GAUSS_CHUNK):
    '''
    Omega[row_start:row_start + r, :].T * X_local (l x n) for X_local (r x n), where
    Omega (m x l) has i.i.d. N(0, 1/l) entries and chunk c (rows c*chunk to
    (c+1)*chunk - 1) is drawn from default_rng([seed, c]). Full chunks are always
    drawn, so row i of Omega only depends on (seed, i), and only one chunk of
    Omega is held at a time.
    '''
    r, n = X_local.shape
    out = np.zeros((l, n), dtype=np.float64)
    row_end = row_start + r
    c = row_start // chunk
    while c * chunk < row_end:
        c0 = c * chunk
        lo, hi = max(c0, row_start), min(c0 + chunk, row_end)
        G = np.random.default_rng([seed, c]).standard_normal((chunk, l))
        out += G[lo - c0 : hi - c0].T @ X_local[lo - row_start : hi - row_start]
        c += 1
    out *= 1/sqrt(l)
    return out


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
    seed = comm.bcast(seed, root=0) # Column block r uses seed + r, never a shared seed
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
    :param seed: random seed (rank 0's value is broadcast to all ranks)
    :param zeta: number of nonzeros per column in full S
    '''
    rank = comm.Get_rank()
    size = comm.Get_size()
    if l % size != 0:
        raise ValueError("Sketching dimension l must be divisible by the number of MPI ranks")
    # Every rank rebuilds the same global S and keeps its rows, so the seed must
    # match everywhere, otherwise columns don't have exactly zeta nonzeros
    seed = comm.bcast(seed, root=0)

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
