# We allow parallelism in numpy operations
from os import environ, cpu_count
threads_to_use = cpu_count()
environ['OMP_NUM_THREADS'] = str(threads_to_use)


import numpy as np
from sampling import *
from lsh import *
from mpi4py import MPI


'''
All the block hashed leverage scores homogenizers have the following structure:
            Omega = S*F
Where S is a sparse sampling matrix, F is a matrix which allows fast nlog(n) matrix
matrix multiplication and A is the matrix to sketch. We need to pass the matrix
to sketch in this situation (as oppose to sketching with a Gaussian matrix for example)
because of the fast nlog(n) matrix matrix multiplication, which in practice is a 
transform.
'''


def c_hrht(A: np.array, m: int, n: int, l: int, comm: MPI.Comm, s: int = 4,
            seedLocal: int = 166297, seedGlobal: int = 257, side: str = "left"):
    '''
    Column block hashed randomized Hadamard transform (c-block HRHT) distributed among p processors
        Omega = S*[HD HD ... HD]
    Can be right or left sketching (i.e. Omega*A or A*Omega.T) 

    IN PLACE

    :param A: matrix to sketch (mxn)
    :param m: number of rows in the matrix
    :param n: number of nonzero elements per column in the S matrix
    :param l: sketching size
    :param comm: MPI communicator
    :param s: number of nonzero elements per column in S
    :param seedLocal: seed to use for the randomized Hadamard transforms
    :param seedGlobal: seed to use for the s-hashing/OSNAP matrix
    :param side: string, right or left sketching
    '''
    rank = comm.Get_rank()
    side = side.lower()
    # Apply the randomized Hadamard transform
    #print("For A_had")
    A_had = c_randHadamard(A = A, m = m, n = n, comm = comm, 
                           seedLocal = seedLocal, side = side)
    #print("For H_hat")
    if rank == 0 and (side == "left" or side == "l"):
        # Generate the s-hashing/OSNAP matrix
        S = s_hashing(l = l, r = A_had.shape[0], s = s, seedGlobal = seedGlobal)
        Asketch = S@A_had
        # print("Sketch done")
    elif rank == 0 and (side == "right" or side == "r"):
        S = s_hashing(l = l, r = A_had.shape[1], s = s, seedGlobal = seedGlobal)
        Asketch = A_had@S.T
        # print("Sketch done")
    else:
        Asketch = np.zeros((1,1))
    return Asketch






