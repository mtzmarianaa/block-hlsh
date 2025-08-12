import numpy as np
from math import sqrt
from numpy.random import seed
from lsh_blocks import *
import os
from utils import *
import pdb
from sampling import *
from mpi4py import MPI

# Application of a chosen LSH to a full matrix. Parallelization
# enabled with mpi4py


def c_randHadamard(A: np.array, m: int, n: int, comm: MPI.Comm, 
                   seedLocal: int = 166297, side: str = "left", 
                   rotLevel: int = 5, 
                   reduce = True, allReduce = False,
                   scattered = False):
    '''
    1D Block column randomized Hadamard transform with desired rotation level. We scatter A along p
    processors row wise. 
    :param A: matrix to which the block LSH is going to be applied to
    :param m: number of rows in the matrix
    :param n: number of columns in the matrix
    :param comm: MPI communicator
    :param seedLocal: local seed for each of the randomized Hadamard transform blocks
    :param side: left or right sketching
    :param rotLevel: level of rotation, check lsh_blocks.py for more details
    :param reduce: whether to reduce to root or if every processor has a piece of the rand transform
    :param allReduce: whether to do an all reduce operation or not, if True then every processor has the same result
    :param scattered: wheather A is already scattered among processors or not
    '''
    p = comm.Get_size()
    rank = comm.Get_rank()
    proc_available = os.cpu_count()
    if(p > proc_available):
        raise ValueError("Attempting to run on more processors than available. Will" + 
              " proceed to run but will use artificially {p} processors.")
    r = 0
    side = side.lower()
    ## Scattering the matrix if necessary
    if not scattered:
        if rank == 0:
            print("At lsh size of A: ", A.shape, " r = ", m//p)
            r = m//p
            # print("Number of CPUs available: " + str(proc_available))
            # print("Using: ", p, " processors.")
            assert m%p == 0, "Matrix size not compatible with number of processors used"
            if side == "right" or side == "r":
                A = deep_transpose(A, n)
                m, n = n, m
        comm.Barrier()
        r = comm.bcast(r, root = 0)
        n = comm.bcast(n, root = 0)
        Ai = np.zeros((r, n), dtype = 'float')
        if rank == 0 and rotLevel >= 1:
            A = A.reshape((m, n)) # Reshape to the original shape
            for k in range(rotLevel//2):
                # Then we do a pre mixing and givens
                A = mixRows(A, seedLocal = seedLocal + 10 + k)
                A = randGivens(A, seedLocal = seedLocal + 3900 + k)
        comm.Barrier()
        comm.Scatterv(A, Ai, root = 0) # Distribute the rows of A accordingly
    else:
        # Matrix was given in a scattered format, each processor has the piece it needs
        if side == 'right' or side == 'r':
            Ai = deep_transpose(A, n)
            m,n = n, m
            r = Ai.shape[0] # Number of rows in the local matrix
        else:
            Ai = A
            r = Ai.shape[0] # Number of rows in the local matrix
            Ai = mixRows(Ai, seedLocal = 9052)
            Ai = randGivens(Ai, seedLocal = 3900)
    locH = randHadamard(Ai, seedLocal = seedLocal + rank , rotLevel = rotLevel )
    if reduce:
        A_had = np.zeros((r, n), dtype = 'float')
        comm.Reduce(locH, A_had, op = MPI.SUM) # Reduce the result via addition
    elif allReduce:
        A_had = np.zeros((r, n), dtype = 'float')
        comm.Allreduce(locH, A_had, op = MPI.SUM)
    else:
        A_had = locH # Don't reduce, every processor has a piece of the rand transform
    if side == "right" or side == "r":
        A_had = A_had.T
    comm.Barrier()
    return A_had


def bd_randHadamard(A: np.array, m: int, n:int, comm: MPI.Comm, 
                    seedLocal: int = 166297, side: str = "left", 
                    rotLevel: int = 3,
                    gather = True, allGather = False,
                    scattered = False):
    '''
    Block diagonal randomized Hadamard transform with desired rotation level. We scatter A along p
    processors row wise. 
    :param A: matrix to which the block LSH is going to be applied to
    :param m: number of rows in the matrix
    :param n: number of columns in the matrix
    :param comm: MPI communicator
    :param seedLocal: local seed for each of the randomized Hadamard transform blocks
    :param side: left or right sketching
    :param rotLevel: level of rotation, check lsh_blocks.py for more details
    :param gather: whether to gather the results to root or if every processor has a piece of the rand transform
    :param allGather: whether to do an all gather operation or not, if True then every processor has the same result
    :param scattered: wheather A is already scattered among processors or not
    IF THE MATRIX WAS GIVEN SCATTERED, WE ASSUME THAT IT WAS SCATTERED CORRECTLY FOR LEFT OR RIGHT 
    '''
    p = comm.Get_size()
    rank = comm.Get_rank()
    proc_available = os.cpu_count()
    r = 0
    side = side.lower()
    if rank == 0:
        # print("Number of CPUs available: " + str(proc_available))
        # print("Using: ", p, " processors.")
        assert m%p == 0, "Matrix size not compatible with number of processors used"
        r = m//p
    if(p > proc_available):
        print("Attempting to run on more processors than available. Will" + 
              " proceed to run but will use artificially " + str(p) + "processors.")
    r = comm.bcast(r, root = 0)
    n = comm.bcast(n, root = 0)
    if not scattered and (side == 'right' or side == 'r'):
        # See if we need the first reflection and rotation
        if rank == 0 and rotLevel >= 1:
            # Then we do a pre mixing and givens
            A = mixRows(A, seedLocal = seedLocal + 10)
            A = randGivens(A, seedLocal = seedLocal + 3900)
        # Then we need to scatter the matrix to sketch here
        Ai = np.zeros((r, n), dtype = 'float')
        comm.Scatterv(A, Ai, root = 0) # Distribute the rows of A accordingly
    elif not scattered and (side == 'left' or side == 'l'):
        A = deep_transpose(A, n) # Matrix of size n x m
        n, m = m, n
        r = n // p
        # See if we need the first reflection and rotation
        if rank == 0 and rotLevel >= 1:
            # Then we do a pre mixing and givens
            A = mixRows(A, seedLocal = seedLocal + 10)
            A = randGivens(A, seedLocal = seedLocal + 3900)
        Ai = np.zeros((r, n), dtype = 'float')
        comm.Scatterv(A, Ai, root = 0) # Distribute the rows of A accordingly
    else:
        # If the matrix was given scattered, we assume it was given correctly
        if rotLevel >= 1:
            # Then we do a pre mixing and givens
            A = mixRows(A, seedLocal = seedLocal + 10)
            A = randGivens(A, seedLocal = seedLocal + 3900)
        Ai = A # Meaning that the matrix was given scattered in each processor
    # Depending on the return options we gather, allGather or do nothing
    locH = randHadamard(Ai, seedLocal = seedLocal + rank, rotLevel = rotLevel) # size (r,n) if left, (n,r) if right
    if gather and (side == 'right' or side == 'r'):
        A_had = np.zeros((m,n), dtype = 'float')
        comm.Gatherv(locH, A_had, root = 0)
        if rank == 0:
            A_had = deep_transpose(A_had, n) # Return the correct shapes
            A_had = np.reshape(A_had, (m, n)) # Reshape to the original shape
    elif allGather and (side == 'right' or side == 'r'):
        A_had = np.zeros((m,n), dtype = 'float')
        comm.Allgatherv(locH, A_had)
        A_had = deep_transpose(A_had, n)
        A_had = np.reshape(A_had, (m, n)) # Reshape to the original shape
    elif gather and (side == 'left' or side == 'l'):
        A_had = np.zeros((m,n), dtype = 'float')
        comm.Gatherv(locH, A_had, root = 0)
    elif allGather and (side == 'left' or side == 'l'):
        A_had = np.zeros((m,n), dtype = 'float')
        comm.Allgatherv(locH, A_had)
    else:
        A_had = locH # We don't gather or do anything really
    comm.Barrier()
    return A_had



