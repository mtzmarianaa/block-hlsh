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
from src.block_hlsh.hlsh import RKW_FACTORS, rkw_nRounds, rkw_tag
from src.block_hlsh.cpp_interface import rkw_1d_cpp, c_hrht_cpp
from src.block_hlsh.utils import blockPrint, runFile

mainName = "SumSqrt_"
m, n = 2**16, 90
matName = mainName + str(m)
outName = "Embedding_" + matName
verbose = True
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
r = m//size
nRoundsList = rkw_nRounds(r) # 1D-rkw: nRounds = factor * r * log(r), same order as RKW_FACTORS
ls = [450, 500, 550, 600, 650, 700]
ss = [1, 2, 4, 6, 8, 10]
nExp = 5 # Number experiments to do per random matrix, each time we generate a new random matrix (different seed)
tests = [7]
nTests = len(tests)

if not verbose:
    blockPrint()

comm.Barrier()

#################
### Initialize what we're going to save to plot later
if rank == 0:
    dataEmbeddingHere = {}
    times = np.zeros((len(ls), len(ss)))
    timesRkw = np.zeros((len(ls), len(RKW_FACTORS), len(ss)))


#####################################
####### TEST 1: Using the YearPredictionMSD data set raw (without the kernel transformation)
#######         we try to approximate its singular values using the block hlsh

A = np.zeros((m,n), dtype = float)
if rank == 0:
    A, labelA = create_A3(m, n)
comm.Barrier()

for li in range(len(ls)):
    l = ls[li]
    if rank == 0:
        SSketchSave = np.zeros((nExp, len(ss), n))
    for si in range(len(ss)):
        s = ss[si]
        for k in range(nExp):
            start = time.time()
            Asketch, _ = c_hrht_cpp(A, m, n, l, comm, zeta = s,
                            seedLocal = 166297 + si*(k+2) + 10*k + li, seedGlobal = 45 + si*li*k + 10*k + li)
            end = time.time()
            if rank == 0:
                times[li, si] += end - start
                _, SSketch, _ = svd(Asketch, full_matrices = False)
                SSketchSave[k, si, :] = SSketch
    if rank == 0:
        dataEmbeddingHere["Sigma " + str(l)] = SSketchSave.tolist()
    # Same with the 1D-rkw sketch, one entry per nRounds
    for i_f in range(len(RKW_FACTORS)):
        nRounds = nRoundsList[i_f]
        if rank == 0:
            SSketchSave = np.zeros((nExp, len(ss), n))
        for si in range(len(ss)):
            s = ss[si]
            for k in range(nExp):
                Asketch, t_rkw = rkw_1d_cpp(A, m, n, l, comm, nRounds, zeta = s,
                                            seedLocal = 166297 + si*(k+2) + 10*k + li, seedGlobal = 45 + si*li*k + 10*k + li)
                if rank == 0:
                    timesRkw[li, i_f, si] += t_rkw
                    _, SSketch, _ = svd(Asketch, full_matrices = False)
                    SSketchSave[k, si, :] = SSketch
        if rank == 0:
            dataEmbeddingHere["Sigma " + str(l) + " " + rkw_tag(RKW_FACTORS[i_f])] = SSketchSave.tolist()

#####################################
#####################################
#####################################
##### SAVE TO DISC

if rank == 0:
    times = times/nExp # To get the average run times
    filePathOut = runFile("./data/Embedding/" + outName + ".json")
    if os.path.isfile(filePathOut):
        with open(filePathOut, 'r') as f:
            dataEmbedding = json.load(f)
        f.close()
        if str(size) in dataEmbedding:
            del dataEmbedding[str(size)] # Delete the past experiment ran with this amount of procs
        if dataEmbedding.setdefault("rkw_factors", RKW_FACTORS) != RKW_FACTORS:
            raise ValueError("Saved 1D-rkw results use factors " + str(dataEmbedding["rkw_factors"]) + ", not " + str(RKW_FACTORS))
    else:
        # We have not run this experiment with this many processors
        dataEmbedding = {}
        dataEmbedding["Matrix name"] = matName
        dataEmbedding["ls"] = ls
        dataEmbedding["ss"] = ss
        dataEmbedding["nExp"] = nExp
        dataEmbedding["rkw_factors"] = RKW_FACTORS # 1D-rkw nRounds = factor * r * log(r)
        _, SA, _ = svd(A, full_matrices = False)
        dataEmbeddingHere["SA"] = SA.tolist()  # The true singular values of A
    dataEmbeddingHere["times"] = (times/nExp).tolist() # Average run times
    dataEmbeddingHere["rkw nRounds"] = nRoundsList # Same order as rkw_factors
    dataEmbeddingHere["rkw times"] = (timesRkw/nExp).tolist() # Average 1D-rkw run times (ls x rkw_factors x ss)
    dataEmbedding[str(size)] = dataEmbeddingHere #Put
    with open(filePathOut, 'w') as f:
        json.dump(dataEmbedding, f, indent = 4)
    f.close()