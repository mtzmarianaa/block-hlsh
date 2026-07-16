# Sampling matrices

import numpy as np
from math import sqrt
from scipy.sparse import coo_matrix


def sparsesign(
    d: int,
    m: int,
    zeta: int,
    *,
    seed=None,
    scale=None,
    return_S: bool = False,
    reproducible: bool = False,  # kept for API compatibility, ignored
    global_d=None,
    row_start: int = 0,
):
    """
    Sparse sign matrix (OSNAP) using the Camano/Epperly block structure.

    Standard mode (global_d=None):
      The d rows are divided into `zeta` blocks of roughly equal size.
      Each column gets exactly one NZ per block. scale defaults to 1/sqrt(zeta).

    Distributed mode (global_d given):
      Block structure is built for global_d rows but only NZs whose global row
      falls in [row_start, row_start+d) are emitted; output rows are re-indexed
      to [0, d). Use the same seed on every rank for consistent global structure.

    Returns (data_array, rows_list, cols_list) unless return_S=True.
    """
    d, m, zeta = int(d), int(m), int(zeta)
    if zeta <= 0 or d <= 0 or m <= 0:
        empty = np.array([], dtype=np.float64)
        if return_S:
            return coo_matrix((d, m), dtype=np.float64)
        return empty, [], []

    l_total = int(global_d) if global_d is not None else d
    nnz = min(zeta, l_total)
    if scale is None:
        scale = 1.0 / sqrt(nnz)

    # Block boundaries for l_total rows: first r blocks have size q+1, rest q
    q, r = divmod(l_total, nnz)
    blk_sizes  = np.where(np.arange(nnz) < r, q + 1, q)
    blk_starts = np.empty(nnz, dtype=np.intp)
    if r > 0:
        blk_starts[:r] = np.arange(r) * (q + 1)
    blk_starts[r:] = r * (q + 1) + np.arange(nnz - r) * q

    rng = np.random.default_rng(seed)
    offsets   = rng.integers(0, blk_sizes[:, None], size=(nnz, m))  # (nnz, m)
    global_rows = blk_starts[:, None] + offsets                      # (nnz, m)
    sign_bits = rng.integers(0, 2, size=(nnz, m), dtype=np.int8)
    vals = np.where(sign_bits, scale, -scale).astype(np.float64)

    if global_d is not None:
        # Filter to this rank's row range and re-index
        row_end = row_start + d
        mask     = (global_rows >= row_start) & (global_rows < row_end)
        loc_rows = (global_rows[mask] - row_start)
        col_arr  = np.tile(np.arange(m, dtype=np.intp), nnz).reshape(nnz, m)[mask]
        fvals    = vals[mask]
        if return_S:
            return coo_matrix((fvals, (loc_rows, col_arr)), shape=(d, m))
        return fvals, loc_rows.tolist(), col_arr.tolist()
    else:
        row_arr = global_rows.ravel()
        col_arr = np.tile(np.arange(m, dtype=np.intp), nnz)
        fvals   = vals.ravel()
        if return_S:
            return coo_matrix((fvals, (row_arr, col_arr)), shape=(d, m))
        return fvals, row_arr.tolist(), col_arr.tolist()


def s_hashing(l: int, r: int, s: int, seedGlobal: int = 257, return_S=False):
    '''
    Constructs an s hashing matrix, i.e. an l x r sparse matrix
    with s nonzero elements per column THIS IS A SCIPY COO SPARSE MATRIX

    :param l: number of rows in the matrix
    :param r: number of columns in the matrix
    :param s: number of nonzero elements per column
    :param seedGlobal: seed for the location of the nonzero elements
    '''
    rng_entries = np.random.default_rng(seedGlobal)
    entries = np.where(rng_entries.random(r * s) < 0.5, 1 / sqrt(s), -1 / sqrt(s))
    rng_locations = np.random.default_rng(seedGlobal)  # Keep previous deterministic behavior.
    locations = np.array([np.sort(rng_locations.choice(l, s, replace=False)) for _ in range(r)]).transpose()
    rows = locations.flatten().tolist()
    cols = s*np.arange(r).tolist()
    if return_S:
        return coo_matrix( (entries, (rows, cols)), shape = (l, r) )
    else:
        return entries, rows, cols

def lss_s_hashing(l: int, r: int, s: int, lev_scores: list, seedGlobal: int = 257):
    '''
    Constructs an lss aware s hashing matrix or OSNAP, i.e. an l x r
    sparse matrix that in the j-th column has s*l_j nonzero elements
    where l_j is the j-th given leverage score
    '''
    assert len(lev_scores) == r, "Number of leverage scores has to be the same as number of columns in the LSS-OSNAP"
    S = np.zeros((l, r), dtype='d')
    ceil_lev_scores = np.ceil(lev_scores).astype('int')
    ceil_lev_scores[ lev_scores <= 1e-9 ] = 0
    rng_locations = np.random.default_rng(seedGlobal)
    locations = [list(rng_locations.choice(l, min(l, s * ceil_lev_scores[i]), replace=False)) for i in range(r)]
    for j in range(r):
        if(lev_scores[j] > 1e-9):
            rng_signs = np.random.default_rng(seedGlobal + j)
            S[locations[j], j] = rng_signs.choice(np.array([-1.0, 1.0]), size=min(l, s * ceil_lev_scores[j]))
    return S
