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


def c_randHadamard(A: np.array, m: int, n: int, comm: MPI.Comm, seedLocal: int = 166297, side: str = "left"):
    '''
    Block column randomized Hadamard transform. We scatter A along p
    processors row wise. 
    :param A: matrix to which the block LSH is going to be applied to
    :param m: number of rows in the matrix
    :param n: number of columns in the matrix
    :param comm: MPI communicator
    :param seedLocal: local seed for each of the randomized Hadamard transform blocks
    :param side: left or right sketching
    '''
    p = comm.Get_size()
    rank = comm.Get_rank()
    proc_available = os.cpu_count()
    r = 0
    side = side.lower()
    if rank == 0:
        r = m//p
        # print("Number of CPUs available: " + str(proc_available))
        # print("Using: ", p, " processors.")
        assert m%p == 0, "Matrix size not compatible with number of processors used"
        if side == "right" or side == "r":
            A = deep_transpose(A, n)
            m, n = n, m
    if(p > proc_available):
        print("Attempting to run on more processors than available. Will" + 
              " proceed to run but will use artificially " + str(p) + "processors.")
    comm.Barrier()
    r = comm.bcast(r, root = 0)
    n = comm.bcast(n, root = 0)
    Ai = np.zeros((r, n), dtype = 'float')
    comm.Scatterv(A, Ai, root = 0) # Distribute the rows of A accordingly
    locH = randHadamard(Ai, seedLocal = seedLocal + rank)
    A_had = np.zeros((r, n), dtype = 'float')
    comm.Reduce(locH, A_had, op = MPI.SUM) # Reduce the result via addition
    if side == "right" or side == "r":
        A_had = A_had.T
    comm.Barrier()
    return A_had


