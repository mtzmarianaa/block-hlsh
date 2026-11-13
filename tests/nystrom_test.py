# We test the Nystrom approximation: relative errors ||A - A_nyst|| / ||A|| in 2 and Frobenius norm
# and run times of run_nystrom, with different test matrices, sketching matrices, ranks k and
# sparsities s. One mpirun -n p per number of processors p.

#### TEST GENERATION SCRIPT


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

import json
import math
import numpy as np
from mpi4py import MPI
from tests.createTestMatrices import create_A1, create_A13, create_A14
from src.block_hlsh.nystrom import run_nystrom, singular_values, best_rank_k_errors, nystrom_errors
from src.block_hlsh.hlsh import RKW_FACTORS, rkw_nRounds, rkw_tag
from src.block_hlsh.utils import blockPrint, runFile


fName = runFile("./data/Nystrom/nystrom_errs.json")

verbose = True
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
nBlocks = 'p' + str(size)

sketchings = ['bhlsh', 'rkw', 'bd-hrht', 'sparseStack', 'gaussian']
# 1D-rkw: nRounds = factor * r * log(r) for factor in rkw_factors, r = n / size (both sketches contract the n rows of A)
rkw_factors = RKW_FACTORS # Subset of RKW_FACTORS
nExp = 30 # Experiments added to the ones already saved in fName by every run (see nTarget)

# Target ranks k, sketch dimensions l = k + oversampling rounded up to a multiple of size
# (the C++ sparse stack inside c-hrht and 1D-rkw needs l % size == 0)
ranks = [10, 25, 50, 100, 200, 300, 500, 1000]
oversampling = 2

# Sparsity values for sparse sign sketching matrix (non-zeros per column)
s_values = [2]

# Test matrices (n x n): (name, generator, parameters). Their key in the json file has n and the parameters
#  - A14: scattered polynomial decay diagonal, first r entries constant
#  - A13: exponential decay diagonal 10^(-p i) after r ones (p = 0.01: 10x every 100 indices, ~1e-10 at k = 1000)
#  - A1: RBF kernel exp(-||xi - xj||^2 / c^2) of the first n MNIST images
n = 2**13
# matsA = [ ('A14', create_A14, {'r': 25, 'p': 2.7, 'procs': 32}),
#           ('A13', create_A13, {'r': 10, 'p': 0.01}),
#           ('A1', create_A1, {'c': 10}) ] # Too much
matsA = [ ('A1', create_A1, {'c': 10}) ]

# Saved errors have shape (nExp, 2, len(ls)): [:, 0, :] 2 norm, [:, 1, :] Frobenius norm relative error
# Saved times have shape (nExp, len(ls)), wall time of run_nystrom on rank 0 (it ends with a barrier)
# bhlsh and 1D-rkw sketch blocks of n / size rows, so their sketches have rank <= n / size: ranks k > n / size
# are not run with them and their errors and times are saved as -1
#
# Layout of fName:
#    data['n'], data['ranks'], data['oversampling'], data['rkw_factors']  (must match this script)
#    Every run appends nExp experiments to the saved 'errors' and 'times' of every entry
#    data['s_values'], data['matKeys']   sparsities / test matrices run so far
#    data['ls'][nBlocks]                 sketch dimensions with nBlocks processors
#    data['description'][mat_key], data['A_singular_values'][mat_key]
#    data['best_errors'][mat_key]        (2, len(ranks)) errors of the best rank k approximations
#    data['tests'][sketch][mat_key][nBlocks]:
#        bhlsh, bd-hrht, sparseStack:  ['s{s}'] = {'errors', 'times'}
#        rkw:                          ['nR{f}_s{s}'] = {'errors', 'times'}, ['nRounds'] (same order as rkw_factors)
#        gaussian:                     {'errors', 'times'} (doesn't depend on s)

# run_nystrom name of every sketching matrix
sketchArg = {'bhlsh': 'bhlsh', 'rkw': 'rkw', 'bd-hrht': 'bd-hrht', 'sparseStack': 'ss', 'gaussian': 'gaussian'}
ls = [size*math.ceil((k + oversampling)/size) for k in ranks]
nRoundsList = rkw_nRounds(n // size, factors = rkw_factors) # Same order as rkw_factors

if not verbose:
    blockPrint()

def saveFiles(data, fName):
    # Save the json file: to a temporary file first, so a job killed while saving keeps the previous file
    with open(fName + '.tmp', 'w') as f:
        json.dump(data, f)
    os.replace(fName + '.tmp', fName)

def runSketch(A, A_sv, kwargs, s, blockSketch, nPrev, nRun):
    '''
    nRun Nystrom approximations for every sketch dimension in ls. blockSketch: the sketch has rank <= n / size
    (bhlsh, 1D-rkw), ranks k > n / size are skipped and saved as -1. nPrev: experiments already saved, their
    numbers are continued so the new experiments use new seeds.
    Returns errors (nRun, 2, len(ls)) and times (nRun, len(ls)), valid on rank 0
    '''
    errors = np.zeros((nRun, 2, len(ls)))
    times = np.zeros((nRun, len(ls)))
    skip = [blockSketch and k > n // size for k in ranks]
    if not skip[0]:
        run_nystrom(A, ls[0], ranks[0], s = s, **kwargs) # Warm up, not timed
    for i3 in range(nRun):
        for i4 in range(len(ls)):
            if skip[i4]:
                errors[i3, :, i4] = -1
                times[i3, i4] = -1
                continue
            # Same seeds for every test matrix, sketching matrix and p, different for every (experiment, l, s)
            seedLocal, seedGlobal = (int(x) % 1000000 + 1 for x in np.random.SeedSequence([nPrev + i3, i4, s]).generate_state(2))
            comm.Barrier()
            t0 = MPI.Wtime()
            U, lambdas = run_nystrom(A, ls[i4], ranks[i4], s = s, seedLocal = seedLocal, seedGlobal = seedGlobal, **kwargs)
            times[i3, i4] = MPI.Wtime() - t0
            if rank == 0:
                errors[i3, :, i4] = nystrom_errors(A, U, lambdas, [ranks[i4]], A_sv)[:, 0]
                print(kwargs['sketching'], " s: ", s, " l: ", ls[i4], " k: ", ranks[i4],
                      "\n  Error 2 norm: ", errors[i3, 0, i4], "\n  Error Frobenius norm: ", errors[i3, 1, i4],
                      "\n  Time: ", times[i3, i4], " seconds\n")
    return errors, times


####### SET UP DICTIONARY
data = {}
error = None
if rank == 0:
    print("Testing Nystrom set up")
    meta = json.loads(json.dumps({'n': n, 'ranks': ranks, 'oversampling': oversampling,
                                  'rkw_factors': rkw_factors})) # JSON round trip to compare with the file
    if os.path.exists(fName):
        with open(fName, 'r') as f:
            data = json.load(f)
        for key, value in meta.items():
            if data[key] != value:
                error = f"{fName} has {key} = {data[key]}, not {value}. Change fName or the parameters"
    else:
        # The meta data in all of the data frames is going to be the same
        data = dict(meta)
        data['tests'] = {}
    for key in ('s_values', 'matKeys'):
        data.setdefault(key, [])
    for key in ('ls', 'description', 'A_singular_values', 'best_errors'):
        data.setdefault(key, {})
    data['s_values'] = sorted(set(data['s_values'] + s_values))
    data['ls'][nBlocks] = ls
error = comm.bcast(error, root = 0)
if error is not None:
    raise ValueError(error)


def matKeyOf(name, matParams):
    # Key of a test matrix in fName
    return name + 'n' + str(n) + ''.join(key + str(value) for key, value in matParams.items())

def sketchTags(sketch):
    # Entries of a sketching matrix: tag -> (run_nystrom arguments, s). Gaussian has no tag
    if sketch == 'gaussian':
        return {None: ({'sketching': 'gaussian'}, s_values[0])}
    if sketch == 'rkw':
        return {rkw_tag(f) + '_s' + str(s): ({'sketching': 'rkw', 'nRounds': nRounds}, s)
                for f, nRounds in zip(rkw_factors, nRoundsList) for s in s_values}
    return {'s' + str(s): ({'sketching': sketchArg[sketch]}, s) for s in s_values}

def savedCount(sketch, mat_key, tag):
    # Experiments saved for one entry with this number of processors (rank 0)
    here = data['tests'].get(sketch, {}).get(mat_key, {}).get(nBlocks, {})
    here = here if tag is None else here.get(tag, {})
    return len(here.get('errors', []))

# Every run adds nExp experiments to the saved ones: every entry is run until it has nTarget = (fewest experiments
# saved for any entry of this run with this number of processors) + nExp. A run that was stopped is completed
# first: the entries it already finished have nTarget experiments and are skipped
nTarget = None
if rank == 0:
    nTarget = nExp + min(savedCount(sketch, matKeyOf(name, matParams), tag)
                         for name, _, matParams in matsA for sketch in sketchings for tag in sketchTags(sketch))
    print("Saved experiments are kept; every entry is run until it has", nTarget, "experiments with", nBlocks)
nTarget = comm.bcast(nTarget, root = 0)


####################################################
####################################################
### START THE TESTS

for name, createA, matParams in matsA:
    mat_key = matKeyOf(name, matParams)
    A = np.zeros((n, n), dtype = np.float64)
    A_sv = None
    flagExcept = False
    if rank == 0:
        print("\n\n\nTesting " + mat_key + "\n")
        try:
            A, desc = createA(n, n, **matParams)
            A = np.ascontiguousarray(A, dtype = np.float64)
            if A.shape != (n, n):
                raise ValueError("A has shape " + str(A.shape))
        except Exception as e:
            print("Error creating " + mat_key + ": " + str(e) + "\n")
            flagExcept = True
        if not flagExcept:
            if mat_key not in data['matKeys']:
                data['matKeys'].append(mat_key)
            data['description'][mat_key] = desc
            # Singular values of A and best rank k errors: computed once per test matrix
            if mat_key not in data['A_singular_values']:
                data['A_singular_values'][mat_key] = singular_values(A).tolist()
                data['best_errors'][mat_key] = best_rank_k_errors(np.array(data['A_singular_values'][mat_key]), ranks).tolist()
            A_sv = np.array(data['A_singular_values'][mat_key])
    flagExcept = comm.bcast(flagExcept, root = 0)
    if flagExcept:
        continue
    for sketch in sketchings:
        tags = sketchTags(sketch)
        nPrev = None
        if rank == 0:
            print(" \n\n       " + sketch.upper() + " \n\n ")
            dataHere = data['tests'].setdefault(sketch, {}).setdefault(mat_key, {}).setdefault(nBlocks, {})
            if sketch == 'rkw':
                dataHere['nRounds'] = nRoundsList
            # Experiments already saved for every entry: the new ones are appended to them
            nPrev = {tag: savedCount(sketch, mat_key, tag) for tag in tags}
        nPrev = comm.bcast(nPrev, root = 0)
        for tag, (kwargs, s) in tags.items():
            nRun = max(0, nTarget - nPrev[tag])
            if nRun == 0:
                if rank == 0:
                    print("Already " + str(nPrev[tag]) + " experiments of " + sketch + " " + str(tag) + " with " + nBlocks)
                continue
            errors, times = runSketch(A, A_sv, kwargs, s, sketch in ('bhlsh', 'rkw'), nPrev[tag], nRun)
            if rank == 0:
                here = dataHere if tag is None else dataHere.setdefault(tag, {})
                here['errors'] = here.get('errors', []) + errors.tolist()
                here['times'] = here.get('times', []) + times.tolist()
                saveFiles(data, fName)
                print("Saved intermediate results: " + str(len(here['errors'])) + " experiments of " + sketch + " " + str(tag) + "\n")



MPI.Finalize()
