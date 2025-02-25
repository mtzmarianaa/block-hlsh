# Testing matrices for the embedding property. We sketch nExp times
# with varying sketching dimensions and s parameters then we calculate
# the singular values of the sketch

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
import time
from numpy.linalg import norm, svd
from tests.createTestMatrices import create_A3
import os
import json
from src.block_hlsh.hlsh import *
from mpi4py import MPI
from src.block_hlsh.hlsh import c_hrht
from src.block_hlsh.utils import blockPrint


outName = "Embedding_YPMSD_7**10_8192"
verbose = True
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
m, n = 2**15, 90
r = m//size
ls = [2**8, 2**9, 2**10]
ss = [1, 25, 50, 100]
nExp = 10 # Number experiments to do per random matrix, each time we generate a new random matrix (different seed)
tests = [3]
nTests = len(tests)

if not verbose:
    blockPrint()

comm.Barrier()

#################
### Initialize what we're going to save to plot later
if rank == 0:
    dataEmbeddingHere = {}
    times = np.zeros((len(ls), len(ss)))


#####################################
####### TEST 1: Using the YearPredictionMSD data set raw (without the kernel transformation)
#######         we try to approximate its singular values using the block hlsh


if rank == 0:
    A, labelA = create_A3(m, n)

for li in range(len(ls)):
    l = ls[li]
    if rank == 0:
        SSketchSave = np.zeros((nExp, len(ss), l))
    for si in range(len(ss)):
        s = ss[si]
        for k in range(nExp):
            start = time.time()
            Asketch = c_hrht(A = A, m = m, n = n, l = l, comm = comm, s = s,
                            seedLocal = 166297 + si, seedGlobal = 45 + si*li, side = "left")
            end = time.time()
            if rank == 0:
                times[li, si] += end - start
                _, SSketch, _ = svd(Asketch, full_matrices = False)
                SSketchSave[k, si, :] = SSketch
    if rank == 0:
        dataEmbeddingHere["Sigma " + str(l)] = SSketchSave

#####################################
#####################################
#####################################
##### SAVE TO DISC

if rank == 0:
    times = times/nExp # To get the average run times
    filePathOut = "./data/Embedding/" + outName + ".json"
    if os.path.isfile(filePathOut):
        dataEmbedding = json.load(filePathOut)
        if str(size) in dataEmbedding:
            del dataEmbedding[str(size)] # Delete the past experiment ran with this amount of procs
    else:
        # We have not run this experiment with this many processors
        dataEmbedding = {}
        dataEmbedding["Matrix name"] = "YPMSD"
        dataEmbedding["ls"] = ls
        dataEmbedding["ss"] = ss
        dataEmbedding["nExp"] = nExp
        _, SA, _ = svd(A, full_matrices = False)
        dataEmbeddingHere["SA"] = SA  # The true singular values of A
    dataEmbeddingHere["times"] = times/nExp # Average run times
    dataEmbedding[str(size)] = dataEmbeddingHere #Put
    with open(filePathOut) as f:
        json.dump(dataEmbedding, f, indent = 4)
    f.close()