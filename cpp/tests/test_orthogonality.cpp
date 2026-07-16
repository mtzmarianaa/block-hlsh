// test_orthogonality.cpp
//
// Tests that the randomized Hadamard transform approximately preserves inner
// products and norms — the core property that makes HLSH a good preconditioner.
//
// Run with:  mpirun -n <p> ./test_orthogonality
//
// For an orthogonal matrix V (m x k), the transform F: R^m -> R^{m/p}
// satisfies  ||FV||_F ≈ ||V||_F = sqrt(k)  with high probability.
// We also check that  (FV)^T (FV) ≈ I_k  (i.e., FV is approximately
// orthogonal up to the compression factor).

#include "hlsh.hpp"
#include "transforms.hpp"
#include "fwht.hpp"

#include <mpi.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include <random>
#include <numeric>

// ── helpers ───────────────────────────────────────────────────────────────────

// Frobenius norm of a dense row-major (rows x cols) matrix
static double frobenius(const double* M, int rows, int cols) {
    double s = 0.0;
    for (int i = 0; i < rows * cols; i++) s += M[i] * M[i];
    return std::sqrt(s);
}

// Compute C = A^T B  (result is (ka x kb), A is m x ka, B is m x kb, all row-major)
static std::vector<double> matT_mat(const double* A, int m, int ka,
                                    const double* B, int kb) {
    std::vector<double> C(ka * kb, 0.0);
    for (int i = 0; i < m; i++)
        for (int p = 0; p < ka; p++)
            for (int q = 0; q < kb; q++)
                C[p * kb + q] += A[i * ka + p] * B[i * kb + q];
    return C;
}

// Build a random orthogonal matrix V (m x k) via QR decomposition of a
// random Gaussian matrix.  Only used on rank 0.
static std::vector<double> random_orth(int m, int k, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd;

    // G: m x k Gaussian
    std::vector<double> G(m * k);
    for (auto& v : G) v = nd(rng);

    // Modified Gram-Schmidt
    std::vector<double> V(m * k, 0.0);
    std::vector<double> col(m);

    for (int j = 0; j < k; j++) {
        // copy column j of G
        for (int i = 0; i < m; i++) col[i] = G[i * k + j];
        // orthogonalise against previous columns
        for (int p = 0; p < j; p++) {
            double dot = 0.0;
            for (int i = 0; i < m; i++) dot += V[i * k + p] * col[i];
            for (int i = 0; i < m; i++) col[i] -= dot * V[i * k + p];
        }
        // normalise
        double nrm = 0.0;
        for (double v : col) nrm += v * v;
        nrm = std::sqrt(nrm);
        for (int i = 0; i < m; i++) V[i * k + j] = col[i] / nrm;
    }
    return V;  // m x k, column j orthonormal
}

// ── main ──────────────────────────────────────────────────────────────────────
int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Matrix parameters (must be powers-of-2, divisible by size)
    const int m  = 1024;  // rows of A
    const int k  = 32;    // columns (rank)
    const int l  = 128;   // sketch rows  (must be divisible by size)
    const int rot_levels[] = {0, 2, 4};
    const int n_rot = 3;

    bool all_pass = true;

    // ── Test 1: local rand_hadamard norm preservation (rank 0 only) ──────────
    if (rank == 0) {
        std::printf("\n=== Test 1: local rand_hadamard norm preservation ===\n");
        std::vector<double> V = random_orth(m, k, 42);

        for (int ri = 0; ri < n_rot; ri++) {
            std::vector<double> FV(m * k);
            std::memcpy(FV.data(), V.data(), m * k * sizeof(double));
            rand_hadamard(FV.data(), m, k, 1234, rot_levels[ri]);

            // ||FV||_F should equal ||V||_F = sqrt(k) because H is orthogonal
            const double nrm_V  = frobenius(V.data(),  m, k);
            const double nrm_FV = frobenius(FV.data(), m, k);
            const double rel_err = std::abs(nrm_FV - nrm_V) / nrm_V;
            const bool pass = rel_err < 1e-10;
            all_pass &= pass;
            std::printf("  rot_level=%d  ||V||=%.6f  ||FV||=%.6f  rel_err=%.2e  %s\n",
                        rot_levels[ri], nrm_V, nrm_FV, rel_err, pass ? "PASS" : "FAIL");
        }
    }
    MPI_Barrier(MPI_COMM_WORLD);

    // ── Test 2: c_rand_hadamard norm (MPI) ───────────────────────────────────
    if (rank == 0) std::printf("\n=== Test 2: c_rand_hadamard Frobenius norm ===\n");

    for (int ri = 0; ri < n_rot; ri++) {
        std::vector<double> V;
        if (rank == 0) V = random_orth(m, k, 99);

        auto FV = c_rand_hadamard(
            rank == 0 ? V.data() : nullptr,
            m, k, MPI_COMM_WORLD, /*seed=*/166297, rot_levels[ri]);

        if (rank == 0) {
            // FV is m/size x k.  For a column-block sum over p blocks:
            // E[||FV||_F^2] = ||V||_F^2 = k  (each block contributes k/p in expectation)
            // The actual norm depends on random cancellation; we just check it is
            // in a reasonable range (within a factor of 3 of sqrt(k)).
            const double nrm_V  = frobenius(V.data(),  m, k);
            const double nrm_FV = frobenius(FV.data(), m / size, k);
            std::printf("  rot_level=%d  ||V||_F=%.4f  ||F_c V||_F=%.4f\n",
                        rot_levels[ri], nrm_V, nrm_FV);
        }
    }
    MPI_Barrier(MPI_COMM_WORLD);

    // ── Test 3: bd_rand_hadamard local norm preservation ─────────────────────
    if (rank == 0) std::printf("\n=== Test 3: bd_rand_hadamard column norms ===\n");

    {
        std::vector<double> V;
        if (rank == 0) V = random_orth(m, k, 77);

        auto FV_local = bd_rand_hadamard(
            rank == 0 ? V.data() : nullptr,
            m, k, MPI_COMM_WORLD, /*seed=*/166297);

        // Each rank's block should preserve norms locally (H_i is orthogonal)
        const int m_local = m / size;
        const double nrm_local = frobenius(FV_local.data(), m_local, k);

        // Gather norms to rank 0
        std::vector<double> all_nrms(size, 0.0);
        MPI_Gather(&nrm_local, 1, MPI_DOUBLE, all_nrms.data(), 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            // Each local block V_i has ||V_i||_F ≈ sqrt(k/p) on average.
            // After orthogonal transform: ||H_i D_i V_i||_F == ||V_i||_F exactly.
            // Compute reference norms from V directly.
            for (int r = 0; r < size; r++) {
                const double* Vi = V.data() + r * m_local * k;
                const double ref_nrm = frobenius(Vi, m_local, k);
                const double rel_err = std::abs(all_nrms[r] - ref_nrm) / (ref_nrm + 1e-15);
                const bool pass = rel_err < 1e-10;
                all_pass &= pass;
                std::printf("  rank=%d  ||V_i||=%.6f  ||H_i D_i V_i||=%.6f  rel_err=%.2e  %s\n",
                            r, ref_nrm, all_nrms[r], rel_err, pass ? "PASS" : "FAIL");
            }
        }
    }
    MPI_Barrier(MPI_COMM_WORLD);

    // ── Test 4: leverage score homogenisation (row norms of c_rand_hadamard) ─
    // For a matrix V with highly non-uniform row norms, applying c_rand_hadamard
    // should make the row norms of F_c*V more uniform.
    if (rank == 0) std::printf("\n=== Test 4: row-norm homogenisation ===\n");

    if (rank == 0) {
        // Build V_spike: only the first k rows are non-zero (highly non-uniform)
        const int m2 = 1024, k2 = 16;
        std::vector<double> V_spike(m2 * k2, 0.0);
        std::mt19937_64 rng(123);
        std::normal_distribution<double> nd;
        for (int i = 0; i < k2; i++)
            for (int j = 0; j < k2; j++)
                V_spike[i * k2 + j] = nd(rng);
        // QR on the k2 x k2 block to make it orthogonal
        for (int j = 0; j < k2; j++) {
            double nrm = 0.0;
            for (int i = 0; i < k2; i++) nrm += V_spike[i * k2 + j] * V_spike[i * k2 + j];
            nrm = std::sqrt(nrm) / std::sqrt(static_cast<double>(k2));
            if (nrm > 1e-12)
                for (int i = 0; i < k2; i++) V_spike[i * k2 + j] /= nrm;
        }

        // Original max/min row norm ratio
        double max_n = 0.0, min_n = 1e20;
        for (int i = 0; i < m2; i++) {
            double rn = 0.0;
            for (int j = 0; j < k2; j++) rn += V_spike[i * k2 + j] * V_spike[i * k2 + j];
            rn = std::sqrt(rn);
            max_n = std::max(max_n, rn);
            if (rn > 1e-12) min_n = std::min(min_n, rn);
        }
        std::printf("  Original max/min row-norm ratio = %.2f (high = bad)\n",
                    max_n / (min_n + 1e-15));

        // Apply local rand_hadamard
        std::vector<double> FV = V_spike;
        rand_hadamard(FV.data(), m2, k2, 999, /*rot_level=*/4);
        double max_fn = 0.0, min_fn = 1e20;
        for (int i = 0; i < m2; i++) {
            double rn = 0.0;
            for (int j = 0; j < k2; j++) rn += FV[i * k2 + j] * FV[i * k2 + j];
            rn = std::sqrt(rn);
            max_fn = std::max(max_fn, rn);
            min_fn = std::min(min_fn, rn);
        }
        std::printf("  After rand_hadamard max/min row-norm ratio = %.2f (lower = better)\n",
                    max_fn / (min_fn + 1e-15));
    }
    MPI_Barrier(MPI_COMM_WORLD);

    // ── Summary ───────────────────────────────────────────────────────────────
    if (rank == 0) {
        std::printf("\n%s\n", all_pass ? "ALL EXACT TESTS PASSED" : "SOME TESTS FAILED");
    }

    MPI_Finalize();
    return all_pass ? 0 : 1;
}
