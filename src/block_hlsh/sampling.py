# Sampling matrices


import numpy as np
from math import sqrt
from scipy.sparse import coo_matrix

def sparsesign(
    d: int,
    m: int,
    zeta: int,
    *,
    seed: int | None = None,
    reproducible: bool = False,
    return_S: bool = False,
) -> tuple[np.ndarray, list[int], list[int]] | coo_matrix:
    """
    Build the sparse sign embedding described in Iterative-Sketching-Is-Stable
    (their MATLAB MEX `sparsesign`). citeturn5view0

    If `return_S` is False, the `(data, rows, cols)` tuple is returned so it can
    be consumed exactly like `s_hashing`.
    """
    if zeta <= 0:
        raise ValueError("zeta must be positive")
    if d <= 0 or m <= 0:
        raise ValueError("d and m must be positive integers")
    rng = np.random.default_rng(seed)
    base_seed = seed if seed is not None else 0
    data: list[float] = []
    rows: list[int] = []
    cols: list[int] = []
    nonzeros = min(zeta, d)

    for j in range(m):
        if reproducible:
            column_rng = np.random.default_rng(base_seed + j)
        else:
            column_rng = rng
        indices = column_rng.choice(d, size=nonzeros, replace=False)
        signs = column_rng.choice([-1.0, 1.0], size=nonzeros)
        scaling = 1.0 / sqrt(zeta)
        data.extend(signs * scaling)
        rows.extend(indices.tolist())
        cols.extend([j] * nonzeros)

    if return_S:
        return coo_matrix(
            (np.array(data, dtype=np.float64), (rows, cols)), shape=(d, m)
        )
    return np.array(data, dtype=np.float64), rows, cols

def s_hashing(l: int, r: int, s: int, seedGlobal: int = 257, return_S = False):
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
    
