import numpy as np
from math import sqrt
from numpy.fft import fft
import time
from fht_cpu import fht
from random import getrandbits

# Different subblocks of the LSH class of preconditioners
# Uses ray to be able to parallelize when possible


def randHadamard(Ai: np.array, r, seedLocal: int = 166297):
    '''
    Randomized Hadamard transform performed on the (sub)matrix Ai.
    This matrix is defined as:
        C = (1/sqrt(r))*H*D1*Ai
    where D1 is a diagonal Rademacher matrix. Nothing else (no rotations).
        :param Ai: rxc matrix to which the transform is going to be applied to
        :param seedLocal: local seed for D1
    '''
    Ai = randSignFlip(Ai, r, seedLocal = seedLocal)
    Ai = fht( 1/sqrt(r)*Ai, axis = 0, num_threads = 0 ) # Johanne's implementation (black bock almost)
    return Ai


def randHadamardDHD(Ai: np.array, r, seedLocal: int = 166297):
    r'''
    Two sided randomized Hadamard transform performed on the (sub)matrix Ai.
    This matrix is defined as:
        C = \tilde{D}*(1/sqrt(r))*H*D*Ai
    In this definition H is the rxr (unscaled) Walsh-Hadamard matrix, and D and
    \tilde{D} are independent rxr diagonal Rademacher matrices (entries +1 or -1
    with equal probability). The total 1/sqrt(r) makes C orthogonal, so the
    column block [C_1 ... C_p] preserves norms in expectation. No rotations or mixing.
        :param Ai: rxc matrix to which the transform is going to be applied to
        :param seedLocal: local seed for D, \tilde{D} uses seedLocal + 2904192
    '''
    rng = np.random.default_rng(seedLocal)
    D = np.where(rng.random(r) < 0.5, 1.0, -1.0)
    Ai = fht( (1/sqrt(r)*(Ai.T*D)).T, axis = 0, num_threads = 0 )
    rng = np.random.default_rng(seedLocal + 2904192)
    Dtilde = np.where(rng.random(r) < 0.5, 1.0, -1.0)
    Ai = (Ai.T*Dtilde).T
    return Ai


def randFourier(Ai: np.array, seedLocal: int = 166297):
    '''
    Randomized Fourier transform performed on the (sub)matrix Ai.
    This matrix is defined as:
        C = F*D*Ai
    In this definition F is an rxr scaled Fourier matrix, D is a 
    diagonal Rademacher matrix, and Ai is the (sub)matrix to which the
    transform is going to be applied to.
    :param Ai: rxc matrix to which the transform is going to be applied to
    :param seedLocal: local seed for the diagonal Rademacher matrix
    '''
    r = Ai.shape[0]
    rng = np.random.default_rng(seedLocal)
    D = np.where(rng.random(r) < 0.5, 1.0, -1.0)
    C = fft(D*Ai, norm = "ortho")
    return C

def randGivens(Ai: np.array, r: int, seedLocal: int = 166297, nRounds = 4):
    '''
    Randomized Givens rotations + mixing: D1, then nRounds rounds of
    (block Givens rotation + row permutation)
    '''
    rng = np.random.default_rng(seedLocal)
    D1 = np.where(rng.random(r) < 0.5, 1.0, -1.0)
    Ai = (Ai.T*D1).T
    if nRounds >= 0:
        for k in range(nRounds):
            Ai = applyGivens(Ai, seedLocal = seedLocal + 1000*k)
            Ai = mixRows(Ai, seedLocal = seedLocal + 100*k)
    return Ai

def randKac(Ai: np.array, r: int, seedLocal: int = 166297, nRounds = 4):
    '''
    Randomized Kac rotations: nRounds single pair rotations
    '''
    if nRounds >= 0:
        for k in range(nRounds):
            rng = np.random.default_rng(seedLocal + 1000*k)
            Ai = givens_refrot_apply(Ai, nSteps = 1, rng = rng)
    return Ai

def randSignFlip(Ai: np.array, r: int, seedLocal: int = 166297):
    '''
    Randomized Sign Flip
    '''
    rng = np.random.default_rng(seedLocal)
    D1 = np.where(rng.random(r) < 0.5, 1.0, -1.0)
    Ai = (Ai.T*D1).T
    return Ai


def applyGivens(Bi: np.array, seedLocal: int = 166297, inplace = False):
    '''
    Applies block Givens rotation (pairwise to the rows of Bi), each
    one with a random angle uniformly distributed on [0, 2*pi].
    '''
    r, n = Bi.shape
    if not inplace:
        B_i = np.copy(Bi)
    else:
        B_i = Bi
    a = np.arange(0, r, 2)
    b = np.arange(1, r, 2)
    rng = np.random.default_rng(seedLocal)
    thetas = rng.uniform(0.0, 2 * np.pi, size=r//2)
    for i in range(r//2):
        theta = thetas[i]
        c, s = np.cos(theta), np.sin(theta)
        rowA = np.copy( B_i[a[i], :] )
        rowB = np.copy( B_i[b[i], :])
        B_i[a[i], :] = c*rowA + s*rowB
        B_i[b[i], :] = -s*rowA + c*rowB
    return B_i

def mixRows(Bi: np.array, seedLocal: int = 112, inplace = False):
    '''
    Given Bi, an r x n matrix we return a matrix B_i which has the 
    same rows as Bi but in random locations. Equivalent to R Bi, where
    R are rows of the identity matrix scattered at random rows.
    '''
    r, n = Bi.shape
    if not inplace:
        B_i = np.copy(Bi)
    else:
        B_i = Bi
    rng = np.random.default_rng(seedLocal)
    R = rng.permutation(r)
    return B_i[R, :]

def kac_apply(Bi, nSteps, rng, inplace = False):
    '''
    Kac walk applied to the rows of Bi. The Kac walk is a random
    walk on the special orthogonal group SO that converges to
    the Haar measure. It is defined as follows: at each step,
    we choose two rows of Bi uniformly at random and apply a
    random rotation to them. We repeat this process nSteps times.
    '''
    r = Bi.shape[0]
    if not inplace:
        B_i = np.copy(Bi)
    else:
        B_i = Bi
    for _ in range(nSteps):
        i, j = rng.choice(r, 2, replace=False)
        c, s = np.cos(t := rng.uniform(0, 2*np.pi)), np.sin(t)
        Mi, Mj = B_i[i].copy(), B_i[j].copy()
        B_i[i] = c*Mi - s*Mj
        B_i[j] = s*Mi + c*Mj
    return B_i


def givens_refrot_apply(Bi, nSteps, rng, inplace = False):
    '''
    Kac walk applied to the rows of Bi. The Kac walk is a random
    walk on the special orthogonal group SO that converges to
    the Haar measure. It is defined as follows: at each step,
    we choose two rows of Bi uniformly at random and apply a
    random rotation to them. We repeat this process nSteps times.
    '''
    r = Bi.shape[0]
    if not inplace:
        B_i = np.copy(Bi)
    else:
        B_i = Bi
    for _ in range(nSteps):
        bit = 2*getrandbits(1) - 1  # 0 or 1 with equal probability
        i, j = rng.choice(r, 2, replace=False)
        c, s = np.cos(t := rng.uniform(0, 2*np.pi)), np.sin(t)
        Mi, Mj = B_i[i].copy(), B_i[j].copy()
        B_i[i] = c*Mi - bit*s*Mj
        B_i[j] = s*Mi + bit*c*Mj
    return B_i