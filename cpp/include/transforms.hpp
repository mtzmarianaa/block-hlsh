#pragma once
#include <cstdint>

// ── Local (single-process) randomized transforms ──────────────────────────────
//
// All matrices are stored ROW-MAJOR.  The parameter `m` is always the number
// of rows and `n` the number of columns.  m must be a power of two for the
// WHT functions.
//
// Structure mirrors src/block_hlsh/lsh_blocks.py.  The RNG differs: Python uses
// numpy's PCG64 (np.random.default_rng), here std::mt19937_64, so the two
// backends draw the same DISTRIBUTIONS from the same seed offsets but not the
// same streams.  Results are statistically equivalent, not bit-identical.

// Mixing family applied to the rows of A by the rotation utilities
// apply_mixing / rotation_rounds (not used by the sketching pipeline):
//   Givens   -> randGivens   : D1, then n_rounds rounds of (Givens + row-mix)
//   Kac      -> randKac      : n_rounds single-pair rotations/reflections, no D1
//   SignFlip -> randSignFlip : D1 only
enum class Mixing { Givens, Kac, SignFlip };

// Apply block Givens rotations to adjacent row pairs of A (m x n).
// Each pair (2i, 2i+1) is rotated by a uniform angle in [0, 2π).
// Mirrors Python's applyGivens().
void rand_givens(double* A, int m, int n, uint64_t seed) noexcept;

// Randomly permute the rows of A (m x n) using Fisher-Yates with the given seed.
// A scratch buffer of n doubles is allocated internally.
// Mirrors Python's mixRows().
void mix_rows(double* A, int m, int n, uint64_t seed);

// Rademacher row scaling in place: A <- diag(±1) * A, one sign per row.
// This is the D1 step of Python's randGivens(), randSignFlip() and
// randHadamard(), and the D / D~ steps of randHadamardDHD().
void rand_sign_flip(double* A, int m, int n, uint64_t seed) noexcept;

// One step of the Givens rotation/reflection walk: draw two distinct rows
// uniformly at random and apply to that pair, with equal probability, either
// a rotation or a reflection by a uniform angle in [0, 2π).
// Mirrors one iteration of Python's givens_refrot_apply().
void givens_refrot_step(double* A, int m, int n, uint64_t seed) noexcept;

// The rotation rounds of `mixing`, WITHOUT the leading Rademacher D1:
//   Givens   -> n_rounds rounds of (rand_givens + mix_rows)
//   Kac      -> n_rounds givens_refrot_step calls
//   SignFlip -> nothing (randSignFlip carries no rotations)
// Exposed separately from apply_mixing so a caller can apply rotations to a
// matrix whose D1 has already been applied (or is applied elsewhere).
void rotation_rounds(double* A, int m, int n, uint64_t seed,
                     int n_rounds, Mixing mixing);

// The complete mixing step: D1 (except for Kac) followed by rotation_rounds.
// Equivalent to Python's randGivens / randKac / randSignFlip.
void apply_mixing(double* A, int m, int n, uint64_t seed,
                  int n_rounds, Mixing mixing);

// Apply the randomized Hadamard transform in-place to A (m x n).
//
//   A <- (1/sqrt(m)) H * D1 * A
//
// where D1 is a Rademacher row scaling drawn from `seed`.  Nothing else (no
// second diagonal, no rotations).  The 1/sqrt(m) scaling makes H orthogonal,
// so the transform preserves ||A||_F.
// This is the block used by bd_rand_hadamard / bd_hrht.
// Mirrors Python's randHadamard().
void rand_hadamard(double* A, int m, int n, uint64_t seed);

// Apply the two-sided randomized Hadamard block in-place to A (m x n).
//
//   A <- D~ * (1/sqrt(m)) H * D * A
//
// where H is the unscaled m x m Walsh-Hadamard matrix and D, D~ are independent
// Rademacher diagonals (i.i.d. +-1).  The 1/sqrt(m) makes the block orthogonal.
// D is drawn from `seed`, D~ from seed + 2904192.  No rotations or row mixing.
// This is the block used by c_rand_hadamard / c_hrht.
// Mirrors Python's randHadamardDHD().
void rand_hadamard_dhd(double* A, int m, int n, uint64_t seed);

// Apply the randomized Kac walk block in-place to A (m x n):
//
//   A <- K * A,   K = product of n_rounds single-pair rotations/reflections
//
// Round k is a givens_refrot_step reseeded at seed + 1000k (no D1).
// K is orthogonal.
// This is the block used by c_rand_kac / rkw_1d.
// Mirrors Python's randKac().
void rand_kac(double* A, int m, int n, uint64_t seed, int n_rounds);
