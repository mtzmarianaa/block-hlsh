# /* 
# Comparing the run times of computing \Psi*U, where
# U is an mxn tall skinny orthonormal matrix and
#          \Psi = [ D~1 H D1  D~2 H D2  ...  D~p H Dp ] (c_randHadamard, each block orthogonal)
# */


import os
import sys
PROJECT_PATH = os.getcwd()
SOURCE_PATH = os.path.join(
    PROJECT_PATH,"src/block_hlsh"
)
SCRIPTS_PATH = os.path.join(
    PROJECT_PATH,"scripts/"
)

sys.path.append(PROJECT_PATH)
sys.path.append(SOURCE_PATH)
sys.path.append(SCRIPTS_PATH)

import numpy as np
from src.block_hlsh.lsh import *
from src.block_hlsh.utils import runFile
from tests.createTestMatrices import createTestMatrices
from mpi4py import MPI
import json
import time
from src.block_hlsh.cpp_interface import c_rand_kac_cpp
from src.block_hlsh.hlsh import RKW_FACTORS, rkw_nRounds, rkw_tag
from random import sample


comm = MPI.COMM_WORLD
rank = comm.Get_rank()
# m, n = 2**16, 2**10 # Big
m, n = 2**16, 2**7 # Small
l = 2**11
nExp = 10

# tests = [1,  2,  3,  4,  5,  6,  7,  8,  9, 10,
#                     11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
#                     31, 32, 33, 34, 35, 36, 37, 38, 39, 40]
tests = [1,  2,  3,  4,  6,  7,  8, 10,
                    11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
                    36, 37, 39]
# tests = [39]
fName = runFile('./data/rotLevel/lshTimes_16_7.json') # Where to save the results in json format

listMat = []
listDes = []
listNumMats = []


def testTimes(tests, nExp = nExp):
    '''
    1D block column randomized Hadamard transform (c_randHadamard) test
    Saving the run times to apply the lsh
    '''
    nMats = len(tests)
    rank = comm.Get_rank()
    size = comm.Get_size()
    nRoundsList = rkw_nRounds(m // size) # 1D-rkw: nRounds = factor * r * log(r), r = m / size
    if os.path.exists(fName):
        # Means that we already have 'some' results
        with open(fName, 'r') as f:
            data = json.load(f)
        f.close()
        data['tests'] = list( set(data['tests']).union( set(tests) ) )
        if data.setdefault('rkw_factors', RKW_FACTORS) != RKW_FACTORS:
            raise ValueError("Saved 1D-rkw results use factors " + str(data['rkw_factors']) + ", not " + str(RKW_FACTORS))
    else:
        data = {}
        data['m'] = m
        data['n'] = n
        data['tests'] = tests
        data['rkw_factors'] = RKW_FACTORS # 1D-rkw nRounds = factor * r * log(r)
    comm.Barrier()
    for i in range(nMats):
        nMat = str(tests[i])
        if rank == 0:
            A, dec, _ = createTestMatrices(m, n, [tests[i]]) # Create as we go to save memory
        else:
            A = np.zeros((m,n))
            dec = ""
        if nMat in data:
            if 'p' + str(size) not in data[nMat]:
                data[nMat]['p' + str(size)] = {} # We did this matrix but not this processor
        else:
            data[nMat] = {}
            data[nMat]['description'] = dec
            data[nMat]['p' + str(size)] = {}
        # Only compute what is missing for this number of processors: DHD and/or some 1D-rkw nRounds
        dataP = data[nMat]['p' + str(size)]
        doDHD = 'DHD' not in dataP
        todoRkw = [i_f for i_f in range(len(RKW_FACTORS)) if rkw_tag(RKW_FACTORS[i_f]) not in dataP]
        if not doDHD and len(todoRkw) == 0:
            continue # We already did this test
        dataP['nRounds'] = nRoundsList # Same order as RKW_FACTORS
        if doDHD:
            timesHere = np.zeros((nExp, 1))
            comm.Barrier()
            for k in range(nExp):
                t0 = time.time()
                A_had = c_randHadamard(A, m, n, comm, seedLocal = 166297 + (k+1) + i + 4 + size + sample(range(1,n), 1)[0])
                comm.Barrier()
                if rank == 0:
                    t1 = time.time()
                    timesHere[k, 0] = t1 - t0
            comm.Barrier()
            data[nMat]['p' + str(size)]['DHD'] = timesHere.tolist()
        for i_f in todoRkw:
            nRounds = nRoundsList[i_f]
            timesHere = np.zeros((nExp, 1))
            comm.Barrier()
            for k in range(nExp):
                t0 = time.time()
                A_had, _ = c_rand_kac_cpp(A, m, n, comm, nRounds, seedLocal = 166297 + (k+1) + i + 4 + size + sample(range(1,n), 1)[0])
                comm.Barrier()
                if rank == 0:
                    t1 = time.time()
                    timesHere[k, 0] = t1 - t0
            comm.Barrier()
            data[nMat]['p' + str(size)][rkw_tag(RKW_FACTORS[i_f])] = timesHere.tolist()
        if rank == 0:
            print("Done with matrix " + nMat)
    comm.Barrier()
    if rank == 0:
        # Save the json file
        with open(fName, 'w') as f:
            json.dump(data, f)
        f.close()
    

testTimes(tests, nExp)