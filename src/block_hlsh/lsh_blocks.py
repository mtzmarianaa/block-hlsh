import numpy as np
import scipy
from numpy.random import seed, random
from math import sqrt
from numpy.fft import fft


# Different subblocks of the LSH class of preconditioners
# Uses ray to be able to parallelize when possible


def randHadamard(Ai: np.array, seedLocal: int = 166297):
    '''
    Randomized Hadamard transform performed on the (sub)matrix Ai.
    This matrix is defined as:
        C = H*D*Ai
    In this definition H is an rxr scaled Hadamard matrix, D is a 
    diagonal Rademacher matrix, and Ai is the (sub)matrix to which the
    transform is going to be applied to.
    :param Ai: rxc matrix to which the transform is going to be applied to
    :param seedLocal: local seed for the diagonal Rademacher matrix
    '''
    r = Ai.shape[0]
    seed(seedLocal)
    D = np.array([1/sqrt(r) if random() < 0.5 else -1/sqrt(r) for _ in range(r)])
    H = scipy.linalg.hadamard(r)
    C = H@np.diag(D)@Ai
    return C



def randHadamardDouble(Ai: np.array, seedLocal: int = 166297):
    '''
    Double sided Randomized Hadamard transform performed on the (sub)matrix Ai.
    This matrix is defined as:
        C = D1*D*D0*Ai
    IN this definition H is an rxr scaled Hadamard matrix, D0 and D1 are
    two independent diagonal Rademacher matrices, and Ai is the (sub)matrix
    to which the transform is going to be applied to.
    :param Ai: rxc matrix to which the transform is going to be applied to
    :param seedLocal: local seed for the diagonal Rademacher matrix
    '''
    r = Ai.shape[0]
    seed(seedLocal)
    D0 = np.array([1 if random() < 0.5 else -1 for _ in range(r)])
    seed(seedLocal + 243820)
    D1 = np.array([1 if random() < 0.5 else -1 for _ in range(r)])
    C = D1*np.array(fwht(np.diag(D0)@Ai), dtype=np.float64)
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
    seed(seedLocal)
    D = np.array([1 if random() < 0.5 else -1 for _ in range(r)])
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
    seed(seedLocal)
    D0 = np.array([1 if random() < 0.5 else -1 for _ in range(r)])
    seed(seedLocal + 243820)
    D1 = np.array([1 if random() < 0.5 else -1 for _ in range(r)])
    C = D1*fft(D0*Ai, norm = "ortho")
    return C

