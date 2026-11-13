"""
Python ctypes bindings for block_hlsh_shared (.dylib on macOS, .so on Linux).
Wraps c_rand_hadamard_c, c_hrht_c, c_rand_kac_c, rkw_1d_c, bd_hrht_c.
"""
import ctypes
import numpy as np
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
_lib_ext = '.dylib' if sys.platform == 'darwin' else '.so'
_lib_path = os.path.join(_here, '..', '..', 'cpp', 'build', 'libblock_hlsh_shared' + _lib_ext)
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
    _dp, _dp,               # out, timing
]

_lib.c_hrht_c.restype = None
_lib.c_hrht_c.argtypes = [
    _dp, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int,
    ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int,  # seedLocal, seedGlobal, zeta
    _dp, _dp,
]

_lib.c_rand_kac_c.restype = None
_lib.c_rand_kac_c.argtypes = [
    _dp, ctypes.c_int, ctypes.c_int,
    ctypes.c_int,           # MPI_Fint fcomm
    ctypes.c_int,           # nRounds
    ctypes.c_uint64,        # seedLocal
    _dp, _dp,               # out, timing
]

_lib.rkw_1d_c.restype = None
_lib.rkw_1d_c.argtypes = [
    _dp, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,                                    # nRounds
    ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int,  # seedLocal, seedGlobal, zeta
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

def c_rand_hadamard_cpp(A, m, n, comm, seedLocal=166297):
    """Apply the column-block transform [D~_1 H D_1 | ... | D~_p H D_p] to
    A (m x n) on rank 0, where D_i, D~_i are independent diagonals of +-1
    and H is the orthogonal (1/sqrt(r)) Walsh-Hadamard matrix, r = m/p.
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
        ctypes.c_uint64(seedLocal),
        _dptr(out),
        _dptr(timing),
    )
    t = float(timing[0])
    if rank == 0:
        return out.reshape(m_local, n), t
    return None, t


def c_hrht_cpp(A, m, n, l, comm, seedLocal=166297, seedGlobal=257, zeta=1):
    """Block HRHT sketch S [D~_1 H D_1 | ... | D~_p H D_p] A of A (m x n) on rank 0.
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
        ctypes.c_int(zeta),
        _dptr(out),
        _dptr(timing),
    )
    t = float(timing[0])
    if rank == 0:
        return out.reshape(l, n), t
    return None, t


def c_rand_kac_cpp(A, m, n, comm, nRounds, seedLocal=166297):
    """Apply the column-block transform [K_1 | ... | K_p] to A (m x n) on rank 0,
    where every K_i (r x r, r = m/p) is an independent randomized Kac walk of
    nRounds single pair rotations (orthogonal).
    Returns (A_kac shaped m_local x n, timing) on rank 0; (None, timing) elsewhere."""
    fcomm = comm.py2f()
    rank = comm.Get_rank()
    size = comm.Get_size()
    m_local = m // size
    out = np.zeros(m_local * n, dtype=np.float64) if rank == 0 else None
    timing = np.zeros(1, dtype=np.float64)
    _lib.c_rand_kac_c(
        _dptr(np.ascontiguousarray(A.ravel(), dtype=np.float64) if rank == 0 else None),
        ctypes.c_int(m), ctypes.c_int(n),
        ctypes.c_int(fcomm),
        ctypes.c_int(nRounds),
        ctypes.c_uint64(seedLocal),
        _dptr(out),
        _dptr(timing),
    )
    t = float(timing[0])
    if rank == 0:
        return out.reshape(m_local, n), t
    return None, t


def rkw_1d_cpp(A, m, n, l, comm, nRounds, seedLocal=166297, seedGlobal=257, zeta=1):
    """1D randomized Kac walk sketch S [K_1 | ... | K_p] A of A (m x n) on rank 0.
    Returns (sketch l x n, timing) on rank 0; (None, timing) elsewhere."""
    fcomm = comm.py2f()
    rank = comm.Get_rank()
    out = np.zeros(l * n, dtype=np.float64) if rank == 0 else None
    timing = np.zeros(1, dtype=np.float64)
    _lib.rkw_1d_c(
        _dptr(np.ascontiguousarray(A.ravel(), dtype=np.float64) if rank == 0 else None),
        ctypes.c_int(m), ctypes.c_int(n), ctypes.c_int(l),
        ctypes.c_int(fcomm),
        ctypes.c_int(nRounds),
        ctypes.c_uint64(seedLocal), ctypes.c_uint64(seedGlobal),
        ctypes.c_int(zeta),
        _dptr(out),
        _dptr(timing),
    )
    t = float(timing[0])
    if rank == 0:
        return out.reshape(l, n), t
    return None, t


def bd_hrht_cpp(A, m, n, l, comm, seedLocal=166297, seedGlobal=257, zeta=1):
    """Block-diagonal HRHT sketch of A (m x n) on rank 0.
    Blocks are H D1_i with independent Rademacher diagonals D1_i (no rotations).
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
