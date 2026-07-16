#pragma once
#include <cstdint>

// ── Local (single-process) randomized transforms ──────────────────────────────
//
// All matrices are stored ROW-MAJOR.  The parameter `m` is always the number
// of rows and `n` the number of columns.  m must be a power of two for the
// WHT functions.

// Apply block Givens rotations to adjacent row pairs of A (m x n).
// Each pair (2i, 2i+1) is rotated by a uniform angle in [0, 2π).
// Mirrors Python's randGivens().
void rand_givens(double* A, int m, int n, uint64_t seed) noexcept;

// Randomly permute the rows of A (m x n) using Fisher-Yates with the given seed.
// A scratch buffer of n doubles is allocated internally.
// Mirrors Python's mixRows().
void mix_rows(double* A, int m, int n, uint64_t seed);

// Apply the randomized Hadamard transform in-place to A (m x n).
//
//   rot_level == 0 : H * D * A   (diagonal sign flip then scaled WHT)
//   rot_level >= 2 : H * G_{k} * R_{k} * ... * G_1 * R_1 * D * A
//                    (rot_level/2 rounds of Givens + row-mix before the WHT)
//
// The scaling factor 1/sqrt(m) is included so that (for random +/-1 D) the
// columns of the result have approximately unit norm.
// Mirrors Python's randHadamard().
void rand_hadamard(double* A, int m, int n, uint64_t seed, int rot_level = 0) noexcept;
