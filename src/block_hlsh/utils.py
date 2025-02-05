import numpy as np
import ray
from numpy.linalg import norm
import os
from math import floor
import matplotlib as mpl

# Utils
 
def addRemote(A: np.array, B: np.array):
    '''
    Adds remotely two matrices A and B
    '''
    return A + B


def lev_scoresi(Ai: np.array):
    '''
    Calculates the leverage scores of a sub matrix A
    '''
    mi = Ai.shape[0]
    lev_scoresi = [norm(Ai[i, :])**2 for i in range(mi)]
    return np.array(lev_scoresi)

def lev_scores(A: np.array):
    '''
    Parallel way of computing the leverage scores of a matrix A
    '''
    p = os.cpu_count()
    lev_scores_parts = list(range(p))
    m, _ = A.shape
    mi = floor(m/p)
    for i in range(p-1):
        lev_scores_parts[i] = lev_scoresi.remote( A[i*mi:(i+1)*mi, :] )
    lev_scores_parts[-1] =  lev_scoresi.remote( A[(p-1)*mi:] )
    lev_scores = []
    for i in range(p):
        lev_scores += ray.get(lev_scores_parts[i] )
    return lev_scores

def deep_transpose(X: np.array, size: int):
    '''
    Transposes a matrix. This is helpful when using mpi4py, when
    we want to scatter the columns of a matrix and not its rows.
    '''
    arrs = np.split(X, size, axis=1)
    # Flatten the sub-arrays
    raveled = [np.ravel(arr) for arr in arrs]
    # Join them back up into a 1D array
    return np.concatenate(raveled)

def colorFader(c1: str, c2: str, nCol: int): #fade (linear interpolate) from color c1 (at mix=0) to c2 (mix=1)
    if nCol == 1:
        return [c2]
    c1=np.array(mpl.colors.to_rgb(c1))
    c2=np.array(mpl.colors.to_rgb(c2))
    rg = np.arange(0, 1 + 1/(nCol ) , 1/(nCol-1))
    return [mpl.colors.to_hex( (1-r)*c1 + r*c2 ) for r in rg ]

def colorFader3(c1: str, c2: str, c3: str, nCol: int): #fade (linear interpolate) from color c1 (at mix=0) to c2 (mix=1)
    n1 = floor(nCol/2)
    col1 = colorFader(c1, c2, n1)
    col2 = colorFader(c2, c3, nCol - n1 + 1)[1:]
    return col1 + col2