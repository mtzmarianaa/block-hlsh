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
            A = deep_transpose(A, p)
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


def c_LSH(A: np.array, p: int = 0, seedLocal: int = 166297, transformer: str = "hadamard"):
    '''
    Block column LSH. We divide Ai
    column wise along p processors. If no desrired number of processors
    is given, automatically uses the maximum number of processors available.
    Note that this might not be optimal since some cpus might be faster than
    others in certain computers.
    :param A: matrix to which the block LSH is going to be applied to
    :param p: number of processors to be used, automated to 4
    :param transformer: which fast matrix matrix transformation to use 
                         accepts "Hadamard", "Hadamard Double", "Fourier", "Fourier Double"
    '''
    transformer = transformer.lower()
    if transformer == "hadamard":
        lsh_blk = randHadamard
    elif transformer == 'hadamard double':
        lsh_blk = randHadamardDouble
    elif transformer == "fourier":
        lsh_blk = randFourier
    else:
        lsh_blk = randFourierDouble
    # Starts sketching
    proc_available = os.cpu_count()
    print("Number of CPUs available: " + str(proc_available))
    if( p == 0):
        p = proc_available # Automatically sets to maximum available
    if(p > proc_available):
        print("Attempting to run on more processors than available. Will" + 
              " proceed to run but will use artificially " + str(p) + "processors.")
    m, n = A.shape
    assert m%p == 0, "Matrix size not compatible with number of processors used"
    r = m//p
    A_tr = np.zeros((r, n))
    # Binary reduction tree (might be a more efficient way of doing this)
    listA = [ A[i*r:(i+1)*r, :] for i in range(p) ]
    for i in range(p):
        listA[i] = lsh_blk.remote( listA[i], seedLocal = seedLocal + r*i )
    # listA_control = [ ray.get(listA[i]) for i in range(p) ]
    # for i in range(p):
    #     A_tr += listA_control[i]
    print(len(listA))
    while len(listA) > 1:
        listA = listA[2:] + [ addRemote.remote( listA[0], listA[1] ) ]
    A_tr = ray.get(listA[0])
    return A_tr