# Testing the Nystrom method on A14 (scattered polynomial decay diagonal matrix). For every number of
# processors p (one mpirun -n p per p), sketching matrix, sketch size l (rank k = l - 10) and sparsity s
# we measure over nExp repetitions:
#    - relative errors ||A - A_nyst|| / ||A|| in 2 and Frobenius norm
#    - run time of run_nystrom (wall time on rank 0, run_nystrom ends with a barrier)
# Results are saved in fName after every sketching matrix; (p, sketching matrix) pairs already in the file
# are skipped, and the singular values of A are computed only once.
#
# Layout of fName:
#    data['params']            the parameters below (a run with different ones raises an error)
#    data['A_singular_values'] singular values of A in decreasing order
#    data['best_errors']       (2, len(ls)): [0] 2 norm, [1] Frobenius norm errors of the best rank k approximations
#    data['p{p}'][key]         key = 'gaussian', 'ss', 'bhlsh', 'bd-hrht' or rkw_tag(f) for f in RKW_FACTORS:
#        'errors' (nExp, 2, len(ss), len(ls)): [:, 0] 2 norm, [:, 1] Frobenius norm
#        'times'  (nExp, len(ss), len(ls)) in seconds
#        'nRounds' (only 1D-rkw) nRounds = f r log(r), r = n / p (both sketches contract the n rows of A)
#    Gaussian doesn't depend on s: it is computed for ss[0] and repeated along the s axis.

import os
import sys
PROJECT_PATH = os.getcwd()
sys.path.append(PROJECT_PATH)
sys.path.append(os.path.join(PROJECT_PATH, "src/block_hlsh"))
sys.path.append(os.path.join(PROJECT_PATH, "scripts/"))

import json
import numpy as np
from mpi4py import MPI
from tests.createTestMatrices import create_A14
from src.block_hlsh.nystrom import run_nystrom, singular_values, best_rank_k_errors, nystrom_errors
from src.block_hlsh.hlsh import RKW_FACTORS, rkw_nRounds, rkw_tag
from src.block_hlsh.utils import blockPrint


fName = "./data/Nystrom/nystrom_A14_11.json"
verbose = True
n = 2**11 # Small, big: 2**14
r = 25 # A14: first r diagonal entries constant
p_decay = 2.7 # A14: polynomial decay after them
ls = [ 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260 ]
ss = [2]
ranks = [l - 5 for l in ls]
nExp = 50 # Repetitions with different seeds
sketchings = ['gaussian', 'ss', 'bhlsh', 'bd-hrht', 'rkw'] # 'rkw' runs one entry per factor in RKW_FACTORS

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
p_string = 'p' + str(size)

if not verbose:
    blockPrint()

####### Sketching matrices to run: key -> run_nystrom arguments
runs = {key: {'sketching': key} for key in sketchings if key != 'rkw'}
if 'rkw' in sketchings:
    for f, nRounds in zip(RKW_FACTORS, rkw_nRounds(n // size)):
        runs[rkw_tag(f)] = {'sketching': 'rkw', 'nRounds': nRounds}

####### Matrix and saved results (rank 0)
params = json.loads(json.dumps({'n': n, 'r': r, 'p_decay': p_decay, 'ls': ls, 'ss': ss, 'ranks': ranks,
                                'nExp': nExp, 'rkw_factors': RKW_FACTORS})) # JSON round trip to compare with the file
A = np.zeros((n, n))
error = None
done = None
if rank == 0:
    A, desc = create_A14(n, n, procs = 32, r = r, p = p_decay)
    data = {'params': params, 'description': desc}
    if os.path.exists(fName):
        with open(fName, 'r') as f:
            data = json.load(f)
        if data['params'] != params:
            error = f"{fName} was computed with {data['params']}, not {params}. Change fName or the parameters"
    if error is None and 'A_singular_values' not in data:
        A_sv = singular_values(A)
        data['A_singular_values'] = A_sv.tolist()
        data['best_errors'] = best_rank_k_errors(A_sv, ranks).tolist()
    if error is None:
        A_sv = np.array(data['A_singular_values'])
        done = list(data.setdefault(p_string, {}).keys())
error = comm.bcast(error, root = 0)
if error is not None:
    raise ValueError(error)
done = comm.bcast(done, root = 0)

def save():
    with open(fName, 'w') as f:
        json.dump(data, f)

####### Nystrom
for key, kwargs in runs.items():
    if key in done:
        if rank == 0:
            print("Already done ", key, " with p = ", size)
        continue
    ss_here = ss[:1] if key == 'gaussian' else ss
    errors = np.zeros((nExp, 2, len(ss), len(ls)))
    times = np.zeros((nExp, len(ss), len(ls)))
    run_nystrom(A, ls[0], ranks[0], s = ss_here[0], **kwargs) # warm up, not timed
    for i_exp in range(nExp):
        for i_l in range(len(ls)):
            for i_s in range(len(ss_here)):
                # Same seeds for every sketching matrix and p, different for every (experiment, l, s)
                seedLocal, seedGlobal = (int(x) % 1000000 + 1 for x in np.random.SeedSequence([i_exp, i_l, i_s]).generate_state(2))
                comm.Barrier()
                t0 = MPI.Wtime()
                U, lambdas = run_nystrom(A, ls[i_l], ranks[i_l], s = ss_here[i_s], seedLocal = seedLocal, seedGlobal = seedGlobal, **kwargs)
                times[i_exp, i_s, i_l] = MPI.Wtime() - t0
                if rank == 0:
                    errors[i_exp, :, i_s, i_l] = nystrom_errors(A, U, lambdas, [ranks[i_l]], A_sv)[:, 0]
                    print(p_string, key, " exp ", i_exp, " l = ", ls[i_l], " s = ", ss_here[i_s],
                          " | error 2 norm = ", errors[i_exp, 0, i_s, i_l], " Frobenius = ", errors[i_exp, 1, i_s, i_l],
                          " | time = ", times[i_exp, i_s, i_l])
    if rank == 0:
        errors[:, :, len(ss_here):] = errors[:, :, :1] # Gaussian: same results for every s
        times[:, len(ss_here):] = times[:, :1]
        data[p_string][key] = {'errors': errors.tolist(), 'times': times.tolist()}
        if 'nRounds' in kwargs:
            data[p_string][key]['nRounds'] = kwargs['nRounds']
        save()

MPI.Finalize()
