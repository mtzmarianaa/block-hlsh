"""
Python ctypes bindings for block_hlsh_shared.dylib.
Wraps c_rand_hadamard_c, c_hrht_c, bd_hrht_c.
"""
import ctypes
import numpy as np
import os

_here = os.path.dirname(os.path.abspath(__file__))
_lib_path = os.path.join(_here, '..', '..', 'cpp', 'build', 'libblock_hlsh_shared.dylib')
_lib = ctypes.CDLL(_lib_path)

_dp = ctypes.POINTER(ctypes.c_double)

def _dptr(arr):
    if arr is None:
        return ctypes.cast(None, _dp)
    return arr.ctypes.data_as(_dp)

# ── Declare function signatures ───────────────────────────────────────────────

_lib.c_rand_hadamard_c.restype = None
_lib.c_rand_hadamard_c.argtypes = [
    _dp, ctypes.c_int, ctypes.c_int,
    ctypes.c_int,           # MPI_Fint fcomm
    ctypes.c_uint64,        # seedLocal
    ctypes.c_int,           # rotLevel
    _dp, _dp,               # out, timing
]

_lib.c_hrht_c.restype = None
_lib.c_hrht_c.argtypes = [
    _dp, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int,
    ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ctypes.c_int,  # seedLocal, seedGlobal, rotLevel, zeta
    _dp, _dp,
]

_lib.bd_hrht_c.restype = None
_lib.bd_hrht_c.argtypes = [
    _dp, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int,
    ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int,  # seedLocal, seedGlobal, zeta
    _dp, _dp,
]

# ── Python wrappers ──────────────────────────────────────────────────────────

def c_rand_hadamard_cpp(A, m, n, comm, seedLocal=166297, rotLevel=5):
    """Apply block Hadamard to A (m x n) on rank 0.
    Returns (A_had shaped m_local x n, timing) on rank 0; (None, timing) elsewhere."""
    fcomm = comm.py2f()
    rank = comm.Get_rank()
    size = comm.Get_size()
    m_local = m // size
    out = np.zeros(m_local * n, dtype=np.float64) if rank == 0 else None
    timing = np.zeros(1, dtype=np.float64)
    _lib.c_rand_hadamard_c(
        _dptr(np.ascontiguousarray(A.ravel(), dtype=np.float64) if rank == 0 else None),
        ctypes.c_int(m), ctypes.c_int(n),
        ctypes.c_int(fcomm),
        ctypes.c_uint64(seedLocal), ctypes.c_int(rotLevel),
        _dptr(out),
        _dptr(timing),
    )
    t = float(timing[0])
    if rank == 0:
        return out.reshape(m_local, n), t
    return None, t


def c_hrht_cpp(A, m, n, l, comm, seedLocal=166297, seedGlobal=257, rotLevel=5, zeta=1):
    """Block HRHT sketch of A (m x n) on rank 0.
    Returns (sketch l x n, timing) on rank 0; (None, timing) elsewhere."""
    fcomm = comm.py2f()
    rank = comm.Get_rank()
    out = np.zeros(l * n, dtype=np.float64) if rank == 0 else None
    timing = np.zeros(1, dtype=np.float64)
    _lib.c_hrht_c(
        _dptr(np.ascontiguousarray(A.ravel(), dtype=np.float64) if rank == 0 else None),
        ctypes.c_int(m), ctypes.c_int(n), ctypes.c_int(l),
        ctypes.c_int(fcomm),
        ctypes.c_uint64(seedLocal), ctypes.c_uint64(seedGlobal),
        ctypes.c_int(rotLevel), ctypes.c_int(zeta),
        _dptr(out),
        _dptr(timing),
    )
    t = float(timing[0])
    if rank == 0:
        return out.reshape(l, n), t
    return None, t


def bd_hrht_cpp(A, m, n, l, comm, seedLocal=166297, seedGlobal=257, zeta=1):
    """Block-diagonal HRHT sketch of A (m x n) on rank 0.
    Returns (sketch l x n, timing) on rank 0; (None, timing) elsewhere."""
    fcomm = comm.py2f()
    rank = comm.Get_rank()
    out = np.zeros(l * n, dtype=np.float64) if rank == 0 else None
    timing = np.zeros(1, dtype=np.float64)
    _lib.bd_hrht_c(
        _dptr(np.ascontiguousarray(A.ravel(), dtype=np.float64) if rank == 0 else None),
        ctypes.c_int(m), ctypes.c_int(n), ctypes.c_int(l),
        ctypes.c_int(fcomm),
        ctypes.c_uint64(seedLocal), ctypes.c_uint64(seedGlobal),
        ctypes.c_int(zeta),
        _dptr(out),
        _dptr(timing),
    )
    t = float(timing[0])
    if rank == 0:
        return out.reshape(l, n), t
    return None, t
