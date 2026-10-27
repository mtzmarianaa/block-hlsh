#pragma once
#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>
#include <mpi.h>

/* c_rand_hadamard: first step of c_hrht, blocks D~ H D (no mixing).
 * A (m x n) on rank 0; others pass NULL.
 * out: m/size x n at rank 0 (caller allocates). */
void c_rand_hadamard_c(
    const double* A, int m, int n,
    MPI_Fint fcomm,
    uint64_t seedLocal,
    double* out, double* timing);

/* c_hrht: block HRHT sketch. A (m x n) on rank 0. out: l x n on rank 0. */
void c_hrht_c(
    const double* A, int m, int n, int l,
    MPI_Fint fcomm,
    uint64_t seedLocal, uint64_t seedGlobal, int s,
    double* out, double* timing);

/* c_rand_kac: first step of rkw_1d, blocks K_i (nRounds Kac rotations).
 * A (m x n) on rank 0; others pass NULL.
 * out: m/size x n at rank 0 (caller allocates). */
void c_rand_kac_c(
    const double* A, int m, int n,
    MPI_Fint fcomm,
    int nRounds, uint64_t seedLocal,
    double* out, double* timing);

/* rkw_1d: 1D randomized Kac walk sketch. A (m x n) on rank 0. out: l x n on rank 0. */
void rkw_1d_c(
    const double* A, int m, int n, int l,
    MPI_Fint fcomm,
    int nRounds, uint64_t seedLocal, uint64_t seedGlobal, int s,
    double* out, double* timing);

/* bd_hrht: block-diagonal HRHT sketch, blocks H D1. A (m x n) on rank 0.
 * out: l x n on rank 0. */
void bd_hrht_c(
    const double* A, int m, int n, int l,
    MPI_Fint fcomm,
    uint64_t seedLocal, uint64_t seedGlobal, int s,
    double* out, double* timing);

#ifdef __cplusplus
}
#endif
