import numpy as np
from math import sqrt
from numpy.fft import fft
import time
from fht_cpu import fht
try:
    from .utils import fwht_mat
except ImportError:  # Support direct module execution during local debugging.
    from utils import fwht_mat


# Different subblocks of the LSH class of preconditioners
# Uses ray to be able to parallelize when possible


def randHadamard(Ai: np.array, r, seedLocal: int = 166297, rotLevel = 0):
    '''
    Randomized Hadamard transform performed on the (sub)matrix Ai.
    This matrix is defined as:
        C = H*D*Ai                        rotation level = 0
        C = H*G1*R1*D*Ai                  rotation level = 1
        C = H*G2*R2*G*R1*D*Ai             rotation level = 2
        C = H*G3*R3*G2*R2*G*R1*D*Ai       rotation level = 3
        C = H*G4*R4*G3*R3*G2*R2*G*R1*D*Ai rotation level = 4
    In this definition H is an rxr scaled Hadamard matrix, D is a 
    diagonal Rademacher matrix, and Ai is the (sub)matrix to which the
    transform is going to be applied to.
    :param Ai: rxc matrix to which the transform is going to be applied to
    :param seedLocal: local seed for the diagonal Rademacher matrix.
    '''
    rng = np.random.default_rng(seedLocal)
    D1 = np.where(rng.random(r) < 0.5, 1.0, -1.0)
    # D1 = np.array([1/sqrt(r) for _ in range(r)])
    Ai = (Ai.T*D1).T
    if rotLevel >= 0:
        for k in range(rotLevel//2):
            Ai = randGivens(Ai, seedLocal = seedLocal + 1000*k)
            Ai = mixRows(Ai, seedLocal = seedLocal + 100*k)
    fht( 1/sqrt(r)*Ai, axis = 0, num_threads = 0 ) # Johanne's implementation (black bock almost)
    # if method == 'fht':
    #     fht( 1/sqrt(r)*Ai, axis = 0, num_threads = 0 ) # Johanne's implementation (black bock almost)
    #     print("Norm inside randHadamard with fht column: ", np.linalg.norm(Ai[:, 0]))
    #     print("Norm inside randHadamard with fht row: ", np.linalg.norm(Ai[0, 1]))
    #     print("Norm of the whole matrix fht: ", np.linalg.norm(Ai, 2))
    # else:
    #     Ai = 1/sqrt(r)*fwht_mat( Ai, r ) # With my own implementation (very slow)
    #     print("Norm inside randHadamard with my code column: ", np.linalg.norm(Ai[:, 0]))
    #     print("Norm inside randHadamard with my code row: ", np.linalg.norm(Ai[0, 1]))
    #     print("Norm of the whole matrix my code: ", np.linalg.norm(Ai, 2))
    return Ai

def randHadamardDouble(Ai: np.array, seedLocal: int = 166297, rotLevel = 3):
    '''
    Double sided Randomized Hadamard transform performed on the (sub)matrix Ai.
    This matrix is defined as:
        C = D1*H*D0*Ai               rotation level = 0
        C = D1*H*R1*D0*Ai            rotation level = 1
        C = D1*H*G*R1*D0*Ai          rotation level = 2
        C = D1*H*R2*G*R1*D0*Ai       rotation level = 3
    IN this definition H is an rxr scaled Hadamard matrix, D0 and D1 are
    two independent diagonal Rademacher matrices, and Ai is the (sub)matrix
    to which the transform is going to be applied to.
    :param Ai: rxc matrix to which the transform is going to be applied to
    :param seedLocal: local seed for the diagonal Rademacher matrix
    '''
    r = Ai.shape[0]
    rng0 = np.random.default_rng(seedLocal)
    D0 = np.where(rng0.random(r) < 0.5, 1.0, -1.0)
    Ai = (Ai.T*D0).T
    rng1 = np.random.default_rng(seedLocal + 243820)
    D1 = np.where(rng1.random(r) < 0.5, 1.0, -1.0)
    if rotLevel >= 1:
        Ai = mixRows(Ai, seedLocal = seedLocal + 1)
    if rotLevel >= 2:
        Ai = randGivens(Ai, seedLocal = seedLocal + 390)
    if rotLevel >= 3:
        Ai = mixRows(Ai, seedLocal = seedLocal + 2301) 
    C = (D1*(fwht_mat( Ai ) ).T).T
    return C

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

def randFourierDouble(Ai: np.array, seedLocal: int = 166297):
    '''
    Double sided randomized Fourier transform performed on the (sub)matrix Ai.
    This matrix is defined as:
        C = D1*F*D0*Ai
    In this definition F is an rxr scaled Fourier matrix, D0 and D1 are
    two independent diagonal Rademacher matrices, and Ai is the (sub)matrix
    to which the transform is going to be applied to.
    :param Ai: rxc matrix to which the transform is going to be applied to
    :param seedLocal: local seed for the diagonal Rademacher matrix
    '''
    r = Ai.shape[0]
    rng0 = np.random.default_rng(seedLocal)
    D0 = np.where(rng0.random(r) < 0.5, 1.0, -1.0)
    rng1 = np.random.default_rng(seedLocal + 243820)
    D1 = np.where(rng1.random(r) < 0.5, 1.0, -1.0)
    C = D1*fft(D0*Ai, norm = "ortho")
    return C

def randGivens(Bi: np.array, seedLocal: int = 166297, inplace = False):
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




