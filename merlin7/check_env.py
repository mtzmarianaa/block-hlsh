# Merlin7 check of the Python -> C++ MPI path, run by merlin7/check_job.sh as
#     srun $SRUN_MPI python3 merlin7/check_env.py        (from the repo root)
# It checks that:
#   1. the ranks are connected (every rank sees the full communicator),
#   2. mpi4py and libblock_hlsh_shared load the same MPI installation,
#   3. a C++ transform that scatters, transforms and reduces across all ranks gives the right result.
# Exits with 1 on every rank if a check fails.

import os
import sys
import platform
PROJECT_PATH = os.getcwd()
sys.path.append(PROJECT_PATH)

import numpy as np
import mpi4py
from mpi4py import MPI
from src.block_hlsh.cpp_interface import c_rand_hadamard_cpp   # loads libblock_hlsh_shared

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()


def cpu_model():
    try:
        with open('/proc/cpuinfo') as f:
            for line in f:
                if line.startswith('model name'):
                    return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or 'unknown'


def mpi_lib_dirs():
    '''Directories of the MPI libraries mapped into this process (None if not on Linux).'''
    try:
        with open('/proc/self/maps') as f:
            paths = {line.split()[-1] for line in f if '/' in line}
    except OSError:
        return None
    libs = {os.path.realpath(p) for p in paths if os.path.basename(p).startswith('libmpi')}
    return sorted({os.path.dirname(p) for p in libs})


failures = []

# 1. Ranks connected
expected = int(os.environ.get('SLURM_NTASKS', size))
if size != expected:
    failures.append('rank ' + str(rank) + ' sees ' + str(size) + ' ranks, Slurm started ' + str(expected) +
                    ': ranks are not connected (wrong SRUN_MPI, or mpi4py built against another MPI)')

# 2. One MPI installation per process
info = (rank, platform.node(), cpu_model(), mpi_lib_dirs())
allInfo = comm.gather(info, root=0)

# 3. C++ transform across ranks: only the last rank's row block is nonzero, so rank 0 gets
#    D~ H D A_last, whose norm equals norm(A) because D~ H D is orthogonal
r = 2**10
n = 8
m = r * size
A = np.zeros((m, n), dtype=np.float64)
if rank == 0:
    rng = np.random.default_rng(166297)
    A[(size - 1)*r:, :] = rng.standard_normal((r, n))
A_had, _ = c_rand_hadamard_cpp(A, m, n, comm)

if rank == 0:
    print('mpi4py ' + mpi4py.__version__ + ', ' + MPI.Get_library_version().splitlines()[0])
    print('ranks: ' + str(size) + ' (Slurm started ' + str(expected) + ')')
    for (rk, host, cpu, libDirs) in allInfo:
        libText = 'n/a (not Linux)' if libDirs is None else ', '.join(libDirs) or 'none found'
        print('  rank ' + str(rk) + ' on ' + host + ': ' + cpu + ' | MPI libraries in ' + libText)
        if libDirs is not None and len(libDirs) > 1:
            failures.append('rank ' + str(rk) + ' loaded MPI libraries from ' + str(len(libDirs)) +
                            ' installations: mpi4py and libblock_hlsh_shared use different MPIs')
    if len({cpu for (_, _, cpu, _) in allInfo}) > 1:
        print('  note: ranks run on different CPU models')

    relErr = abs(np.linalg.norm(A_had) - np.linalg.norm(A)) / np.linalg.norm(A)
    print('C++ transform across ' + str(size) + ' ranks: relative norm error ' + f'{relErr:.2e}')
    if not np.all(np.isfinite(A_had)) or relErr > 1e-12:
        failures.append('C++ transform result is wrong (relative norm error ' + f'{relErr:.2e}' + ')')

failures = comm.allgather(failures)
failures = [f for fRank in failures for f in fRank]
if rank == 0:
    for f in failures:
        print('FAIL: ' + f)
    if not failures:
        print('PASS: Python -> C++ MPI path')
sys.exit(1 if failures else 0)
