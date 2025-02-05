# Sampling matrices


import numpy as np
from numpy.random import seed, random, choice
from math import ceil, sqrt

def s_hashing(l: int, r: int, s: int, seedGlobal: int = 257):
    '''
    Constructs an s hashing matrix, i.e. an l x r sparse matrix
    with s nonzero elements per column

    :param l: number of rows in the matrix
    :param r: number of columns in the matrix
    :param s: number of nonzero elements per column
    :param seedGlobal: seed for the location of the nonzero elements
    '''
    S = np.zeros((l, r), dtype='d')
    seed(seedGlobal)
    entries = np.array( [1/sqrt(s) if np.random.random()< 0.5 else -1/sqrt(s) for i in range(r*s)]  )
    seed(seedGlobal) # Seed to generate the same hashing matrix
    locations = np.array( [ np.sort(choice(range(l), s, replace = False)) for _ in range(r)   ] ).transpose()
    lenS = np.arange(r)
    for j in range(s):
        S[ locations[j], lenS ] = entries[j*r:(j+1)*r]
    return S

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
    sumLj = np.sum(ceil_lev_scores).astype('int')
    seed(seedGlobal) # Seed to generate the same hashing matrix
    locations = [ list( choice(range(l), min(l, s*ceil_lev_scores[i]), replace = False) ) for i in range(r)    ]
    for j in range(r):
        if(lev_scores[j] > 1e-9):
            seed(seedGlobal + j)
            S[locations[j], j ] = [1 if random()< 0.5 else -1 for _ in range(min(l,s*ceil_lev_scores[j]))]
    return S
    