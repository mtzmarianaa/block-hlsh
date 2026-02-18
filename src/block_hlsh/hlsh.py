# We allow parallelism in numpy operations
from os import environ, cpu_count
threads_to_use = cpu_count()
environ['OMP_NUM_THREADS'] = str(threads_to_use)


import numpy as np
from mpi4py import MPI
try:
    from .lsh import bd_randHadamard, c_randHadamard
    from .sampling import s_hashing
    from .utils import deep_transpose
except ImportError:  # Support direct module execution during local debugging.
    from lsh import bd_randHadamard, c_randHadamard
    from sampling import s_hashing
    from utils import deep_transpose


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
            seedLocal: int = 166297, seedGlobal: int = 257, side: str = "left", 
            rotLevel: int = 5, 
            reduce = True, allReduce = False,
            scattered = False):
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
    :param reduce: whether to reduce to root or if every processor has a piece of the rand transform
    :param scattered: wheather A is already scattered among processors or not
    '''
    rank = comm.Get_rank()
    side = side.lower()
    # Apply the randomized Hadamard transform
    #print("For A_had")
    A_had = c_randHadamard(A = A, m = m, n = n, comm = comm, 
                           seedLocal = seedLocal, side = side, 
                           rotLevel = rotLevel, 
                           reduce = reduce, allReduce = allReduce,
                           scattered = scattered)
    #print("For H_hat")
    Asketch = np.zeros((1,1))
    # S = np.eye(l, A_had.shape[0], dtype = np.float64)
    print("Starting to generate the s-hashing/OSNAP matrix")
    entries, rows, cols = s_hashing(l = l, r = A_had.shape[0], s = s, seedGlobal = seedGlobal)
    print("Entries, rows, cols done")
    if side == "left" or side == "l":
        if reduce and rank == 0:
            # Generate the s-hashing/OSNAP matrix
            Asketch = np.zeros((l, A_had.shape[1]), dtype = np.float64)
            np.add.at(Asketch, rows, np.outer(entries, np.ones(A_had.shape[1])) * A_had[cols])
        elif not reduce:
            # Each processor has a piece of the sketch
            Asketch = np.zeros((l, A_had.shape[1]), dtype = np.float64)
            np.add.at(Asketch, rows, np.outer(entries, np.ones(A_had.shape[1])) * A_had[cols])
    elif side == "right" or side == "r":
        if reduce and rank == 0:
            Asketch = np.zeros((l, A_had.shape[1]), dtype = np.float64)
            np.add.at(Asketch, rows, np.outer(entries, np.ones(A_had.shape[1])) * A_had[cols])
            Asketch = np.reshape( deep_transpose(Asketch, n), (n, l) )
            # print("Sketch done")
        elif not reduce:
            # Each processor has a piece of the sketch
            Asketch = np.zeros((l, A_had.shape[1]), dtype = np.float64)
            np.add.at(Asketch, rows, np.outer(entries, np.ones(A_had.shape[1])) * A_had[cols])
            Asketch = np.reshape( deep_transpose(Asketch, n), (n, l) )
    return Asketch



def bd_hrht(A: np.array, m: int, n: int, l: int, comm: MPI.Comm, s: int = 4,
            seedLocal: int = 166297, seedGlobal: int = 257, side: str = "left", 
            rotLevel: int = 5, 
            scattered = False):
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
    :param scattered: wheather A is already scattered among processors or not
    '''
    rank = comm.Get_rank()
    side = side.lower()
    # Apply the randomized Hadamard transform
    #print("For A_had")

    A_had = bd_randHadamard(A = A, m = m, n = n, comm = comm, 
                           seedLocal = seedLocal, side = side, 
                           rotLevel = rotLevel, 
                           gather = True, allGather = False,
                           scattered = scattered)
    Asketch = np.zeros((1,1))
    if rank == 0 and (side == 'left' or side == 'l'):
        # Generate the s-hashing/OSNAP matrix
        S = s_hashing(l = l, r = A_had.shape[0], s = s, seedGlobal = seedGlobal)
        Asketch = S@A_had
    elif rank == 0:
        # Generate the s-hashing/OSNAP matrix
        S = s_hashing(l = l, r = A_had.shape[1], s = s, seedGlobal = seedGlobal)
        Asketch = A_had@S.T
    return Asketch


def cart_hrht(A: np.array, m: int, n:int, l:int, comm: MPI.Comm, s:int = 4,
              seedLocal: int = 166297, seedGlobal: int = 257, side: str = 'left',
              rotLevel: int = 5,
              scattered = False):
    '''
    2d block structured hashed randomized Hadamard transform (cart-block HRHT) distributed 
    among sqrt(p) x sqrt(p) processors

    Omega = S * [ HD  HD  ... HD 
                  ... ... ... ...
                  HD  HD  ... HD  ]

    :param A: matrix to sketch (mxn)
    :param m: number of rows in the matrix
    :param n: number of nonzero elements per column in the S matrix
    :param l: sketching size
    :param comm: MPI communicator
    :param s: number of nonzero elements per column in S
    :param seedLocal: seed to use for the randomized Hadamard transforms
    :param seedGlobal: seed to use for the s-hashing/OSNAP matrix
    :param side: string, right or left sketching
    :param scattered: wheather A is already scattered among processors or not
    '''

