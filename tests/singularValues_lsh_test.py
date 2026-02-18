# /* 
# Comparing the singular values of U and \Psi_{k}*U, where 
# U is an mxn tall skinny orthonormal matrix and \Psi_{k} is:
#          \Psi_{0} = H[ D1  D2      Dp ]
#          \Psi_{1} = H[ R11*D1  R12*D2      R1p*Dp ]
#          \Psi_{2} = H[ G1*R11*D1  G2*R12*D2      Gp*R1p*Dp ]
#          \Psi_{3} = H[ R21*G1*R11*D1  R22*G2*R12*D2      R2p*Gp*R1p*Dp ]
# 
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
from numpy.linalg import svd, eig
from src.block_hlsh.lsh import *
from tests.createTestMatrices import *
from mpi4py import MPI
import json
from random import sample


comm = MPI.COMM_WORLD
rank = comm.Get_rank()
# m, n = 2**16, 2**10 # Big
m, n = 2**16, 2**7 # Small
l = 2**11
nExp = 10
saveOrt = False
saveSing = True
rotLevs = [0, 2, 4, 8, 16] # Rotation levels to test
# tests = [1,  2,  3,  4,  5,  6,  7,  8,  9, 10,
#                     11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
#                     31, 32, 33, 34, 35, 36, 37, 38, 39, 40]
tests = [1,  2,  3,  4,  6,  7,  8, 10,
                    11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
                    36, 37, 39]
# tests = [39]
fName = './data/rotLevel/singVals_16_7.json' # Where to save the results in json format

listMat = []
listDes = []
listNumMats = []


def testSingVals(tests, nExp = nExp, rotLevs = rotLevs):
    '''
    1D block column randomized Hadamard transform with desired rotation level test
    Saving the singular values
    '''
    nMats = len(tests)
    rank = comm.Get_rank()
    size = comm.Get_size()
    if os.path.exists(fName):
        # Means that we already have 'some' results
        with open(fName, 'r') as f:
            data = json.load(f)
        f.close()
        data['tests'] = list( set(data['tests']).union( set(tests) ) )
        data['rotLevs'] = list( set(data['rotLevs']).union( set(rotLevs) ) )
    else:
        data = {}
        data['m'] = m
        data['n'] = n
        data['tests'] = tests
        data['rotLevs'] = rotLevs
    comm.Barrier()
    for i in range(nMats):
        nMat = str(tests[i])
        if rank == 0:
            A, dec, _ = createTestMatrices(m, n, [tests[i]]) # Create as we go to save memory
            # A, dec = create_A14(m, n, procs = 4)
        else:
            A = np.zeros((m,n))
            dec = ""
        if nMat in data:
            if 'p' + str(size) in data[nMat]:
                continue # We already did this test
            else:
                data[nMat]['p' + str(size)] = {} # We did this matrix but not this processor
        else:
            data[nMat] = {}
            data[nMat]['description'] = dec
            data[nMat]['p' + str(size)] = {}
        for rL in rotLevs:
            sValsHere = np.zeros((nExp, min(m//size, n) ))
            comm.Barrier()
            for k in range(nExp):
                A_had = c_randHadamard(A, m, n, comm, 
                                       seedLocal = 166297 + (k+1)*rL + i + 4 + size + sample(range(1,n), 1)[0], 
                                       rotLevel = rL)
                comm.Barrier()
                if rank == 0:
                    try:
                        _, S_Psi_A, _ = svd(A_had, full_matrices = False)
                    except:
                        S2_Psi_A, _ = eig(A_had.T@A_had)
                        S_Psi_A = np.real(np.sqrt(S2_Psi_A))
                    sValsHere[k, :] = S_Psi_A
                    print("RotLev: ", rL, "sValesHere: ", np.max(S_Psi_A) )
            comm.Barrier()
            data[nMat]['p' + str(size)]['rL' + str(rL)] = sValsHere.tolist()
            comm.Barrier()
            if rank == 0:
                print("Done with matrix " + nMat + " with rotation level " + str(rL))
    comm.Barrier()
    if rank == 0:
        # Save the json file
        with open(fName, 'w') as f:
            json.dump(data, f)
        f.close()
    

# testSingVals([0, 2, 4], 10, rotLevs)
testSingVals([1, 3, 36], 10, rotLevs)

MPI.Finalize()





