# Generates artificial tests matrices

import numpy as np
from numpy.linalg import svd
from scipy.linalg import hadamard as sp_hadamard


def createTestMatrix(m, n = None, name = 1, param = 0.2):
    '''
    Creates different name of tall skinny tests matrices.
    name 1: ORTHOGONAL V factor from SVD of a gaussian matrix
    name 2: ORTHOGONAL first columns of a hadamard matrix
    name 3: ORTHOGONAL first rows are Hadamard, rest are zeros
    name 4: ORTHOGONAL rows of identity matrix scatter along
    name 5: ORTHOGONAL + SPD diagonal with polynomial decay
    name 5: (noisy) ORTHOGONAL + SPD diagonal with polynomial decay and gaussian noise
    name 7: ORTHOGONAL + SPD diagonal with exponential decay
    name 8: (noisy) ORTHOGONAL + SPD diagonal with exponential decay and gaussian noise
    '''
    if n is None:
        n = m
    # Depending on the name we generate
    if type(name) == str:
        name = name.lower()
    if name == 1 or name == "svd gaussian":
        V = np.random.normal(size = (m, n))
        V, _, _ = svd(V, full_matrices=False)
    elif name == 2 or name == "columns hadamard":
        V = sp_hadamard(m, dname="d") / np.sqrt(m)
        V = V[:, 0:n]
    elif name == 3 or name == "rows hadamard":
        V = np.zeros((m,n))
        V[0:n, :] = sp_hadamard(n, dname="d") / np.sqrt(n)
    elif name == 4 or name == "mixed identity":
        I = np.eye(n)
        V = np.zeros((m,n))
        np.random.seed(166297)
        ind = np.random.choice(range(m), n, replace=False)
        V[ind, :] = I
    elif name == 5 or name == "poly decay":
        nOnes = int(n/15)
        d = [1.0 for _ in range(nOnes)] + [(2.0 + o) ** (-param) for o in range(n-nOnes)]
        V = np.zeros((m, n))
        np.fill_diagonal(V, d)
    elif name == 6 or name == "poly decay noisy":
        nOnes = int(n/15)
        d = [1.0 for _ in range(nOnes)] + [(2.0 + o) ** (-param) for o in range(n-nOnes)]
        V = np.zeros((m, n))
        np.fill_diagonal(V, d)
        V += np.random.normal(scale = 0.15, size = V.shape)
    elif name == 7 or name == "exp decay":
        nOnes = 20
        d = np.array([1.0 for _ in range(nOnes)] + [(3) ** (-(o + 1)/100) for o in range(n-nOnes)])
        d[d<= 1e-15] = 0
        V = np.zeros((m, n))
        np.fill_diagonal(V, d)
    elif name == 8 or name == "exp decay noisy":
        nOnes = int(n/15)
        d = np.array([1.0 for _ in range(nOnes)] + [(2.5) ** (-(o + 1)/15) for o in range(n-nOnes)])
        d[d<= 1e-15] = 0
        V = np.zeros((m, n))
        np.fill_diagonal(V, d)
        V += np.random.normal(scale = 0.15, size = V.shape)
    return V