#pragma once
#include <mpi.h>
#include <cstdint>
#include <vector>


// ═══════════════════════════════════════════════════════════════════════════════
// MPI-distributed Block HLSH sketching methods
// ═══════════════════════════════════════════════════════════════════════════════
//
// Convention
// ----------
//  A          : (m x n) input matrix, row-major, valid only on rank 0 on entry.
//  A_sketch   : (l x n) result matrix, row-major, valid only on rank 0 on return.
//  m          : total rows of A.  Must satisfy m % size == 0.
//  n          : columns of A.
//  l          : sketch rows.  Must satisfy l % size == 0.
//  seedLocal  : base RNG seed for the local Hadamard blocks (each rank adds
//               its own rank offset).  c_rand_hadamard / c_hrht use rank 0's
//               value (broadcast).
//  seedGlobal : RNG seed for the sparse sign matrix S.  sparse_stack_bcast /
//               c_hrht use rank 0's value (broadcast), so S has exactly
//               min(zeta, l) nonzeros per column even if callers pass
//               different seeds on different ranks.
//  Blocks     : c_hrht uses D~_i H D_i, bd_hrht uses H D1_i, all with
//               Rademacher diagonals and the orthogonal (scaled) H.  No mixing.
//               Block i is seeded from rank 0's seed + i, so every block has
//               its own independent diagonal(s).
//  zeta       : nonzeros per column in the sparse sign matrix S. S has l rows
//               split into min(zeta, l) blocks of size ~ l/zeta; each column
//               gets one +-1/sqrt(zeta) entry per block at a uniformly random
//               row.  The count is fixed by zeta regardless of the number of
//               MPI ranks.
//  side       : "left"  -> result = S * A       (l x n)
//               "right" -> result = A * S'      (n x l); A is (n x m) on entry
//               and the transposes are handled internally on rank 0.
//
// Timing
// ------
//  If timing != nullptr it receives the wall-clock seconds consumed on rank 0.
// ═══════════════════════════════════════════════════════════════════════════════

// ── Distributed transforms ────────────────────────────────────────────────────

// Column-block randomized Hadamard transform.
//   F_c = [F_0 | F_1 | ... | F_{p-1}],  F_i = D~_i H D_i
//   A_had = F_c * A   (result is m/p x n on rank 0)
// with H the orthogonal (1/sqrt(m/p)) Walsh-Hadamard matrix and D_i, D~_i
// independent Rademacher diagonals (see rand_hadamard_dhd).
//
// Three-step:
//   1. Scatter A by row blocks (m/p rows each).
//   2. Each rank applies rand_hadamard_dhd to its own block, seeded
//      seedLocal + rank.
//   3. The p blocks are summed (MPI_Reduce) into A_had on rank 0.
//
// Because every rank works only on its own m/p rows, the cost scales as 1/p.
// Mirrors Python's c_randHadamard() in src/block_hlsh/lsh.py.
std::vector<double> c_rand_hadamard(const double* A, int m, int n,
                                    MPI_Comm comm,
                                    uint64_t seedLocal = 166297,
                                    double* timing = nullptr);

// Column-block randomized Kac walk.
//   F_c = [K_0 | K_1 | ... | K_{p-1}],  K_i = nRounds Kac rotations (rand_kac)
//   A_kac = F_c * A   (result is m/p x n on rank 0)
// Same three steps as c_rand_hadamard with the block rand_kac.  Every K_i is
// orthogonal.  Block i is seeded seedLocal + 1000*nRounds*i (rank 0's
// seedLocal and nRounds, broadcast): rand_kac reseeds round k at seed + 1000k,
// so no two blocks share a round seed.
// Mirrors Python's c_randKac() in src/block_hlsh/lsh.py.
std::vector<double> c_rand_kac(const double* A, int m, int n,
                               MPI_Comm comm,
                               int nRounds,
                               uint64_t seedLocal = 166297,
                               double* timing = nullptr);

// Block-diagonal randomized Hadamard transform (gather optional).
//   F_bd = diag(H D1_0, ..., H D1_{p-1})
//   result_i = H D1_i A_i   (each rank keeps its own m/p x n block)
// D1_i is drawn from seedLocal + i with rank 0's seedLocal (broadcast), so
// the blocks use independent diagonals.
//
// Returns the LOCAL (m/p x n) transformed block on every rank.
// Mirrors Python's bd_randHadamard(gather=False).
std::vector<double> bd_rand_hadamard(const double* A, int m, int n,
                                     MPI_Comm comm,
                                     uint64_t seedLocal = 166297,
                                     double* timing = nullptr);

// ── Distributed sparse sketching ──────────────────────────────────────────────

// Apply the sparse-sign sketch to A_had (m_had x n) using a broadcast strategy.
//
//   Strategy: root broadcasts A_had; each rank builds its own l/p rows of the
//   GLOBAL S (same seed everywhere, filtered to the rank's row range, so S is
//   identical regardless of the number of ranks); results are gathered to
//   rank 0.
//   Net result on rank 0: S * A_had (l x n) for side="left";
//   for side="right" A_had is (n x m_had) on entry and the result is
//   A_had * S' (n x l).
//
// Mirrors Python's sparse_stack_bcast().
std::vector<double> sparse_stack_bcast(const double* A_had, int m_had, int n,
                                       int l, MPI_Comm comm,
                                       uint64_t seedGlobal = 257,
                                       int zeta = 1,
                                       const char* side = "left",
                                       double* timing = nullptr);

// Apply the sparse-sign sketch to a locally-held (m_local x n) block.
//
//   Strategy: every rank already holds its own row-block (no scatter needed);
//   rank i builds its own column block S_i (l x m_local) from seedGlobal + i
//   (rank 0's seedGlobal, broadcast),
//   applies it to the local block, and the p partial sketches (l x n each)
//   are summed by MPI_Reduce on rank 0.
//   Net result on rank 0: sum_i S_i * A_local_i = S * A  (l x n) with
//   S = [S_0 | ... | S_{p-1}]; every column of S has exactly min(zeta, l)
//   nonzeros regardless of the number of ranks.
//   For side="right" the caller distributes blocks of A' ((n x m) input) and
//   the rank-0 result is returned transposed, A * S' (n x l).
//
// Used inside bd_hrht.  Mirrors Python's sparse_stack_local().
std::vector<double> sparse_stack_local(const double* A_local, int m_local, int n,
                                       int l, MPI_Comm comm,
                                       uint64_t seedGlobal = 257,
                                       int zeta = 1,
                                       const char* side = "left",
                                       double* timing = nullptr);

// ═══════════════════════════════════════════════════════════════════════════════
// Top-level sketching operators
// ═══════════════════════════════════════════════════════════════════════════════

// Column-block HRHT  (c-HRHT):
//   Omega = S * [D~_0 H D_0 | ... | D~_{p-1} H D_{p-1}]
//   A_sketch = Omega * A   (l x n on rank 0)
//
// Mirrors Python's c_hrht() in src/block_hlsh/hlsh.py.
std::vector<double> c_hrht(const double* A, int m, int n, int l,
                            MPI_Comm comm,
                            uint64_t seedLocal  = 166297,
                            uint64_t seedGlobal = 257,
                            int zeta = 1,
                            double* timing = nullptr);

// 1D randomized Kac walk sketch  (1D-rkw):
//   Omega = S * [K_0 | ... | K_{p-1}],  K_i = nRounds Kac rotations
//   A_sketch = Omega * A   (l x n on rank 0)
// Same structure as c_hrht with the blocks D~_i H D_i replaced by K_i.
//
// Mirrors Python's rkw_1d() in src/block_hlsh/hlsh.py.
std::vector<double> rkw_1d(const double* A, int m, int n, int l,
                           MPI_Comm comm,
                           int nRounds,
                           uint64_t seedLocal  = 166297,
                           uint64_t seedGlobal = 257,
                           int zeta = 1,
                           double* timing = nullptr);

// Block-diagonal HRHT  (bd-HRHT):
//   Omega = S * diag(H_0 D_0, ..., H_{p-1} D_{p-1})
//   A_sketch = Omega * A   (l x n on rank 0)
//
// Mirrors Python's bd_hrht() in src/block_hlsh/hlsh.py.
std::vector<double> bd_hrht(const double* A, int m, int n, int l,
                             MPI_Comm comm,
                             uint64_t seedLocal  = 166297,
                             uint64_t seedGlobal = 257,
                             int s = 1,
                             double* timing = nullptr);
