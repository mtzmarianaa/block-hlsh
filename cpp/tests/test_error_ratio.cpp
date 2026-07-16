// test_error_ratio.cpp
//
// Translates Python's error_ratio_test.py.
//
// For each sketching method and each sketch size l we:
//   1. Build a synthetic matrix A = U * Sigma * Vt  with known singular values.
//   2. Apply the sketching method: A_sketch = Omega * A  (l x n).
//   3. Extract the top-k right singular vectors Q_k of A_sketch via SVD.
//   4. Compute the rank-k approximation  A_k = A * Q_k * Q_k^T.
//   5. Error ratio = ||A - A_k||_F / ||A - A_k_opt||_F
//      where A_k_opt is the truncated SVD of rank k (best possible).
//
// For a good sketching method the error ratio should be close to 1 for all k.
//
// Run with:  mpirun -n <p> ./test_error_ratio
//
// Requires OpenBLAS (LAPACK) for SVD.

#include "hlsh.hpp"
#include "sketching.hpp"

#include <mpi.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include <random>
#include <numeric>
#include <algorithm>
#include <stdexcept>
#include <string>

// LAPACK/CBLAS via OpenBLAS
#include <lapacke.h>
#include <cblas.h>

// ═══════════════════════════════════════════════════════════════════════════════
// Utility
// ═══════════════════════════════════════════════════════════════════════════════

static double frob(const double* M, int sz) {
    double s = 0.0;
    for (int i = 0; i < sz; i++) s += M[i] * M[i];
    return std::sqrt(s);
}

// C = A * B  (A: m x k row-major, B: k x n row-major → C: m x n row-major)
static void mat_mul(const double* A, const double* B, double* C,
                    int m, int k, int n) {
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                m, n, k, 1.0, A, k, B, n, 0.0, C, n);
}

// C = A * B^T  (A: m x k, B: n x k → C: m x n)
static void mat_mul_BT(const double* A, const double* B, double* C,
                       int m, int k, int n) {
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                m, n, k, 1.0, A, k, B, k, 0.0, C, n);
}

// ── SVD of a row-major (rows x cols) matrix.  Returns singular values in
// descending order.  U (rows x min), Vt (min x cols) on request.
struct SVDResult {
    std::vector<double> s;
    std::vector<double> U;
    std::vector<double> Vt;
};

static SVDResult compute_svd(std::vector<double> A_copy, int rows, int cols,
                              bool want_UV = false) {
    const int min_mn = std::min(rows, cols);
    SVDResult res;
    res.s.resize(min_mn);
    const char job = want_UV ? 'S' : 'N';
    if (want_UV) {
        res.U.resize(rows * min_mn);
        res.Vt.resize(min_mn * cols);
    }

    // LAPACKE_dgesdd expects column-major, so we use LAPACK_COL_MAJOR and
    // transpose A_copy before and after.
    // Simpler: just call with ROW_MAJOR and let LAPACKE handle the transposition.
    lapack_int info = LAPACKE_dgesdd(
        LAPACK_ROW_MAJOR, job,
        rows, cols,
        A_copy.data(), cols,
        res.s.data(),
        want_UV ? res.U.data()  : nullptr, want_UV ? min_mn : 1,
        want_UV ? res.Vt.data() : nullptr, want_UV ? cols   : 1);

    if (info != 0)
        throw std::runtime_error("dgesdd failed with info=" + std::to_string(info));
    return res;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Synthetic matrix generation
// ═══════════════════════════════════════════════════════════════════════════════

// Build A = U * diag(sigma) * Vt where U (m x n) and Vt (n x n) are random
// orthogonal matrices and sigma follows the given decay law.
// Only used on rank 0.
static std::vector<double> make_synthetic(int m, int n,
                                          const std::vector<double>& sigma) {
    std::mt19937_64 rng(42);
    std::normal_distribution<double> nd;

    auto rand_orth = [&](int rows, int cols) {
        std::vector<double> G(rows * cols);
        for (auto& v : G) v = nd(rng);
        // Thin QR via LAPACK
        std::vector<double> tau(std::min(rows, cols));
        LAPACKE_dgeqrf(LAPACK_ROW_MAJOR, rows, cols, G.data(), cols, tau.data());
        LAPACKE_dorgqr(LAPACK_ROW_MAJOR, rows, cols, std::min(rows, cols),
                       G.data(), cols, tau.data());
        return G;
    };

    auto U  = rand_orth(m, n);   // m x n
    auto Vt = rand_orth(n, n);   // n x n (square)

    // A = U * diag(sigma) * Vt
    // First scale columns of U by sigma
    std::vector<double> US(m * n);
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++)
            US[i * n + j] = U[i * n + j] * sigma[j];

    std::vector<double> A(m * n);
    mat_mul(US.data(), Vt.data(), A.data(), m, n, n);
    return A;
}

// Exponential decay: sigma_j = exp(-j * rate)  for j = 0..n-1
static std::vector<double> sigma_exp(int n, double rate = 0.1) {
    std::vector<double> s(n);
    for (int j = 0; j < n; j++) s[j] = std::exp(-rate * j);
    return s;
}

// Polynomial decay: sigma_j = (j+1)^{-p}
static std::vector<double> sigma_poly(int n, double p = 2.0) {
    std::vector<double> s(n);
    for (int j = 0; j < n; j++) s[j] = std::pow(static_cast<double>(j + 1), -p);
    return s;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Error-ratio computation
// ═══════════════════════════════════════════════════════════════════════════════

// Compute error ratio for rank-k approximation obtained from sketch A_sketch (l x n).
//   error_ratio = ||A - A_k_sketch||_F / ||A - A_k_svd||_F
// where A_k_svd = best rank-k approximation (uses last n-k singular values of A).
//
// A (m x n), A_sketch (l x n), sigma_A (n, sorted descending, exact sing vals of A)
static double error_ratio(const double* A, int m, int n,
                           const double* A_sketch, int l,
                           const std::vector<double>& sigma_A, int k) {
    // SVD of A_sketch to get top-k right singular vectors Q_k (n x k)
    std::vector<double> sketch_copy(A_sketch, A_sketch + l * n);
    auto svd_s = compute_svd(sketch_copy, l, n, /*want_UV=*/true);

    // Vt from SVD has shape min(l,n) x n.  Top k rows = Q_k^T (k x n)
    const int rank_s = std::min(l, n);
    const double* Vt = svd_s.Vt.data();  // rank_s x n

    // A_k = A * Q_k * Q_k^T = A * Vt[:k]^T * Vt[:k]
    // First compute AQt = A * Vt[:k]^T  (m x k)
    std::vector<double> AQt(m * k);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                m, k, n, 1.0, A, n, Vt, n, 0.0, AQt.data(), k);

    // Then A_k = AQt * Vt[:k]  (m x n)
    std::vector<double> A_k(m * n);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                m, n, k, 1.0, AQt.data(), k, Vt, n, 0.0, A_k.data(), n);

    // Compute ||A - A_k||_F
    double err_sketch = 0.0;
    for (int i = 0; i < m * n; i++) {
        const double d = A[i] - A_k[i];
        err_sketch += d * d;
    }
    err_sketch = std::sqrt(err_sketch);

    // Optimal error: sqrt(sum_{j=k}^{n-1} sigma_j^2)
    double err_opt = 0.0;
    for (int j = k; j < n; j++) err_opt += sigma_A[j] * sigma_A[j];
    err_opt = std::sqrt(err_opt);

    return err_sketch / (err_opt + 1e-15);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Main
// ═══════════════════════════════════════════════════════════════════════════════

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // ── Parameters ────────────────────────────────────────────────────────────
    // m must be a power of 2 and divisible by size.
    // n can be any positive integer.
    // l must be divisible by size.
    const int m = 512 * size;   // rows (scales with #ranks so each rank gets 512)
    const int n = 256;          // cols
    // Sketch sizes to test
    const std::vector<int> ls_test = {64, 128, 256};
    // Target ranks for approximation quality
    const std::vector<int> ks_test = {8, 16, 32};
    // Rotation levels for c_hrht
    const std::vector<int> rot_levels = {0, 4};
    // Matrix types
    struct MatrixDef { std::string name; std::vector<double> sigma; };
    std::vector<MatrixDef> mats;
    if (rank == 0) {
        mats.push_back({"Exp decay (rate=0.1)", sigma_exp(n, 0.1)});
        mats.push_back({"Poly decay (p=2)",     sigma_poly(n, 2.0)});
        mats.push_back({"Poly decay (p=0.5)",   sigma_poly(n, 0.5)});
    }
    int n_mats = static_cast<int>(mats.size());
    MPI_Bcast(&n_mats, 1, MPI_INT, 0, MPI_COMM_WORLD);

    for (int mi = 0; mi < n_mats; mi++) {
        // ── Build matrix on rank 0 ─────────────────────────────────────────
        std::vector<double> A, sigma;
        if (rank == 0) {
            sigma = mats[mi].sigma;
            A = make_synthetic(m, n, sigma);
            std::printf("\n══ Matrix: %s  (%d x %d) ══\n",
                        mats[mi].name.c_str(), m, n);
            std::printf("  sigma[0]=%.4f  sigma[%d]=%.4f  sigma[%d]=%.6f\n",
                        sigma[0], n/4, sigma[n/4], n-1, sigma[n-1]);
        }

        // ── Compute optimal errors on rank 0 ──────────────────────────────
        // (We know sigma exactly from construction; no SVD of A needed.)

        // ── Loop over sketch sizes ─────────────────────────────────────────
        for (int l : ls_test) {
            if (l % size != 0) {
                if (rank == 0)
                    std::printf("  Skipping l=%d (not divisible by %d ranks)\n", l, size);
                continue;
            }
            if (rank == 0) std::printf("\n  l=%d\n", l);

            // ── c_hrht ──────────────────────────────────────────────────
            for (int rl : rot_levels) {
                double t_sketch = 0.0;
                auto A_s = c_hrht(
                    rank == 0 ? A.data() : nullptr,
                    m, n, l, MPI_COMM_WORLD,
                    /*seed_local=*/166297, /*seed_global=*/257, rl,
                    /*zeta=*/1, &t_sketch);

                if (rank == 0) {
                    std::printf("  c_hrht (rot=%d)  t=%.3fs", rl, t_sketch);
                    for (int k : ks_test) {
                        if (k >= std::min(l, n)) continue;
                        double er = error_ratio(A.data(), m, n,
                                                A_s.data(), l, sigma, k);
                        std::printf("  k=%d: er=%.3f", k, er);
                    }
                    std::printf("\n");
                }
                MPI_Barrier(MPI_COMM_WORLD);
            }

            // ── bd_hrht ─────────────────────────────────────────────────
            {
                double t_sketch = 0.0;
                auto A_s = bd_hrht(
                    rank == 0 ? A.data() : nullptr,
                    m, n, l, MPI_COMM_WORLD,
                    /*seed_local=*/166297, /*seed_global=*/257,
                    /*zeta=*/1, &t_sketch);

                if (rank == 0) {
                    std::printf("  bd_hrht            t=%.3fs", t_sketch);
                    for (int k : ks_test) {
                        if (k >= std::min(l, n)) continue;
                        double er = error_ratio(A.data(), m, n,
                                                A_s.data(), l, sigma, k);
                        std::printf("  k=%d: er=%.3f", k, er);
                    }
                    std::printf("\n");
                }
                MPI_Barrier(MPI_COMM_WORLD);
            }

            // ── Sparse-sign only (baseline, no Hadamard) ─────────────────
            if (rank == 0) {
                std::vector<double> A_s_sparse(l * n, 0.0);
                std::vector<double> sdata; std::vector<int> srows, scols;
                sparsesign(l, m, /*zeta=*/1, /*seed=*/257, sdata, srows, scols);
                apply_sparsesign(sdata, srows, scols, A.data(), m, n,
                                 A_s_sparse.data(), l);
                std::printf("  sparsesign (single) ");
                for (int k : ks_test) {
                    if (k >= std::min(l, n)) continue;
                    double er = error_ratio(A.data(), m, n,
                                            A_s_sparse.data(), l, sigma, k);
                    std::printf("  k=%d: er=%.3f", k, er);
                }
                std::printf("\n");
            }
            MPI_Barrier(MPI_COMM_WORLD);
        }
    }

    // ── Timing comparison ─────────────────────────────────────────────────────
    const int l_time = std::max(size, 128 / size * size);  // largest multiple of size ≤ 128
    if (rank == 0) {
        std::printf("\n══ Timing comparison  m=%d  n=%d  l=%d  p=%d ══\n",
                    m, n, l_time, size);
    }
    {
        std::vector<double> A_time;
        if (rank == 0) {
            auto sigma_t = sigma_exp(n, 0.1);
            A_time = make_synthetic(m, n, sigma_t);
        }
        const int n_trials = 5;
        double tc = 0.0, tbd = 0.0;
        for (int t = 0; t < n_trials; t++) {
            double dt;
            c_hrht(rank == 0 ? A_time.data() : nullptr,
                   m, n, l_time, MPI_COMM_WORLD, 166297, 257, 4, /*zeta=*/1, &dt);
            tc += dt;
            bd_hrht(rank == 0 ? A_time.data() : nullptr,
                    m, n, l_time, MPI_COMM_WORLD, 166297, 257, /*zeta=*/1, &dt);
            tbd += dt;
        }
        if (rank == 0) {
            std::printf("  c_hrht  avg=%.4fs  bd_hrht avg=%.4fs  (over %d trials)\n",
                        tc / n_trials, tbd / n_trials, n_trials);
        }
    }

    MPI_Finalize();
    return 0;
}
