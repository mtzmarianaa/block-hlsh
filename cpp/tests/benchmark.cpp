// benchmark.cpp
//
// Comprehensive C++ benchmark for block-HLSH sketching methods.
// Runs experiments for various matrix sizes, MPI processor counts, sketching
// methods, and sketch sizes, measuring error ratios against the optimal rank-k
// approximation.
//
// Key design choices:
//   - A is generated distributedly (never assembled on one rank)
//   - Optimal rank-k errors use ACTUAL singular values via A^T*A eigendecomposition
//   - Sketch error uses the projection formula: sqrt(||A||_F^2 - ||A*Vk^T||_F^2)
//   - Results written to JSON
//
// Run:  mpirun -n <p> ./benchmark [outfile.json] [--quick]

#include "fwht.hpp"
#include "transforms.hpp"
#include "sketching.hpp"

#include <mpi.h>
#include <cblas.h>
#include <lapacke.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// ─── Wall clock ───────────────────────────────────────────────────────────────

static double wtime() {
    using C = std::chrono::steady_clock;
    return std::chrono::duration<double>(C::now().time_since_epoch()).count();
}

// ─── SVD utilities ────────────────────────────────────────────────────────────

// Compute thin SVD of (rows x cols) matrix M (row-major, modified in place).
// Returns singular values (descending). If want_Vt: also fills Vt (min_mn x cols).
struct SVDResult {
    std::vector<double> s;
    std::vector<double> U;   // rows x mn (only filled when want_Vt=true)
    std::vector<double> Vt;  // mn x cols (only filled when want_Vt=true)
};
static SVDResult compute_svd(std::vector<double> M, int rows, int cols,
                              bool want_Vt = false) {
    const int mn = std::min(rows, cols);
    SVDResult res;
    res.s.resize(mn);
    lapack_int info;
    if (want_Vt) {
        // jobz='S': compute U (rows x mn) and Vt (mn x cols)
        res.U.resize(rows * mn);
        res.Vt.resize(mn * cols);
        info = LAPACKE_dgesdd(
            LAPACK_ROW_MAJOR, 'S',
            rows, cols, M.data(), cols,
            res.s.data(),
            res.U.data(), mn,    // U: rows x mn, ldu=mn (row-major)
            res.Vt.data(), cols); // Vt: mn x cols, ldvt=cols
    } else {
        // jobz='N': singular values only
        info = LAPACKE_dgesdd(
            LAPACK_ROW_MAJOR, 'N',
            rows, cols, M.data(), cols,
            res.s.data(),
            nullptr, 1, nullptr, 1);
    }
    if (info != 0)
        throw std::runtime_error("dgesdd failed info=" + std::to_string(info));
    return res;
}

// ─── Distributed norm ─────────────────────────────────────────────────────────

static double dist_norm_F_sq(const double* A_local, int m_local, int n,
                               MPI_Comm comm) {
    double local = 0.0;
    for (int i = 0; i < m_local * n; i++) local += A_local[i] * A_local[i];
    double total;
    MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, comm);
    return total;
}

// ─── Distributed Gram matrix → actual singular values ─────────────────────────
//
// Computes A^T*A = sum_i A_local_i^T * A_local_i via MPI_Reduce,
// then eigendecomposes on rank 0 and broadcasts eigenvalues.
// Returns squared singular values (sigma_j^2) in descending order.
// Returns empty vector if n is too large (Gram matrix > 1 GB).
static std::vector<double> dist_actual_eigenvalues(
    const double* A_local, int m_local, int n, MPI_Comm comm) {

    int rank;
    MPI_Comm_rank(comm, &rank);

    // Skip if Gram matrix would exceed 1 GB per rank
    if ((long long)n * n * 8 > 1024LL * 1024 * 1024) return {};

    // Local Gram contribution  (n x n)
    std::vector<double> ATA_local((size_t)n * n, 0.0);
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                n, n, m_local, 1.0, A_local, n, A_local, n, 0.0,
                ATA_local.data(), n);

    // Reduce to rank 0
    std::vector<double> ATA;
    if (rank == 0) ATA.resize((size_t)n * n, 0.0);
    MPI_Reduce(ATA_local.data(), rank == 0 ? ATA.data() : nullptr,
               (int)((size_t)n * n), MPI_DOUBLE, MPI_SUM, 0, comm);
    ATA_local.clear(); ATA_local.shrink_to_fit();

    // Eigendecompose on rank 0 (symmetric, eigenvalues only, ascending)
    std::vector<double> ev;
    int ok = 0;
    if (rank == 0) {
        ev.resize(n);
        lapack_int info = LAPACKE_dsyevd(LAPACK_ROW_MAJOR, 'N', 'L',
                                          n, ATA.data(), n, ev.data());
        ATA.clear(); ATA.shrink_to_fit();
        if (info == 0) {
            std::reverse(ev.begin(), ev.end());        // descending
            for (auto& v : ev) v = std::max(0.0, v);  // clip
            ok = 1;
        }
    }
    MPI_Bcast(&ok, 1, MPI_INT, 0, comm);
    if (!ok) return {};

    if (rank != 0) ev.resize(n);
    MPI_Bcast(ev.data(), n, MPI_DOUBLE, 0, comm);
    return ev;  // ev[j] = sigma_{j+1}^2
}

// Fallback when n is too large for Gram matrix.
// Approximates squared singular values from sigma_c scaled to match norm_F_sq.
static std::vector<double> approx_eigenvalues(
    const std::vector<double>& sigma_c, double norm_F_sq) {
    const int n = (int)sigma_c.size();
    double sum_sq = 0.0;
    for (auto v : sigma_c) sum_sq += v * v;
    const double scale = (sum_sq > 0) ? norm_F_sq / sum_sq : 0.0;
    std::vector<double> ev(n);
    for (int j = 0; j < n; j++) ev[j] = sigma_c[j] * sigma_c[j] * scale;
    return ev;
}

// ─── Distributed sketch projection error ─────────────────────────────────────
//
// Given sketch SA (l x n) on rank 0, compute:
//   err_F = sqrt(||A||_F^2 - ||A * Vk^T||_F^2)
// where Vk = top-k right singular vectors of SA (k x n).
static double dist_sketch_err_F(const double* A_local, int m_local, int n,
                                 const std::vector<double>& SA, int l, int k,
                                 double norm_F_sq, MPI_Comm comm) {
    int rank;
    MPI_Comm_rank(comm, &rank);

    const int kk = std::min({k, l, n});
    std::vector<double> Vk(kk * n, 0.0);

    if (rank == 0 && !SA.empty()) {
        auto svd = compute_svd(std::vector<double>(SA), l, n, true);
        std::copy_n(svd.Vt.data(), kk * n, Vk.data());
    }
    MPI_Bcast(Vk.data(), kk * n, MPI_DOUBLE, 0, comm);

    // AQ = A_local * Vk^T  (m_local x kk)
    std::vector<double> AQ(m_local * kk);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                m_local, kk, n, 1.0, A_local, n, Vk.data(), n, 0.0, AQ.data(), kk);

    double local_proj = 0.0;
    for (int i = 0; i < m_local * kk; i++) local_proj += AQ[i] * AQ[i];

    double total_proj;
    MPI_Allreduce(&local_proj, &total_proj, 1, MPI_DOUBLE, MPI_SUM, comm);

    return std::sqrt(std::max(0.0, norm_F_sq - total_proj));
}

// ─── Matrix generation ────────────────────────────────────────────────────────

// sigma_c[j] = (j/r + 1)^{-p}
static std::vector<double> make_sigma_c(int n, double r, double p) {
    std::vector<double> s(n);
    for (int j = 0; j < n; j++) s[j] = std::pow(j / r + 1.0, -p);
    return s;
}

// Global random +-1 column scaling vector D_R (same on all ranks)
static std::vector<double> make_D_R(int n, uint64_t seed = 77777) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> coin(0, 1);
    std::vector<double> D(n);
    for (int j = 0; j < n; j++) D[j] = coin(rng) ? 1.0 : -1.0;
    return D;
}

// Generate local rows of A = G * diag(sigma_c) * H_n * D_R / sqrt(n).
// G is m_local x n random Gaussian, H_n is Walsh-Hadamard (row-wise), D_R is +-1.
static void generate_A_local(double* A_local, int m_local, int n,
                               const std::vector<double>& sigma_c,
                               const std::vector<double>& D_R,
                               uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);

    for (int i = 0; i < m_local * n; i++) A_local[i] = nd(rng);

    // Scale columns by sigma_c
    for (int i = 0; i < m_local; i++)
        for (int j = 0; j < n; j++) A_local[i * n + j] *= sigma_c[j];

    // WHT along rows (n must be power of 2)
    fwht_rows_inplace(A_local, m_local, n);

    // Scale by D_R / sqrt(n)
    const double inv_sqrt_n = 1.0 / std::sqrt((double)n);
    for (int i = 0; i < m_local; i++)
        for (int j = 0; j < n; j++) A_local[i * n + j] *= D_R[j] * inv_sqrt_n;
}

// ─── Distributed sketching methods ───────────────────────────────────────────
//
// All return the sketch (l x n) on rank 0 only; other ranks return empty vector.

// Gaussian: Omega * A where Omega (l x m) has iid N(0, 1/m) entries
static std::vector<double> gaussian_dist(
    const double* A_local, int m_local, int m, int n,
    int l, MPI_Comm comm, uint64_t seed, double* timing) {

    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    const double t0 = wtime();
    const double scale = 1.0 / std::sqrt((double)m);
    const int col_start = rank * m_local;

    // Build l x m_local block of Omega (column-consistent seeding: col c uses seed+c)
    std::vector<double> Omega(l * m_local);
    for (int c = 0; c < m_local; c++) {
        std::mt19937_64 rng(seed + (uint64_t)(col_start + c));
        std::normal_distribution<double> nd(0.0, 1.0);
        for (int row = 0; row < l; row++)
            Omega[row * m_local + c] = nd(rng) * scale;
    }

    // SA_local = Omega * A_local  (l x n)
    std::vector<double> SA_local(l * n, 0.0);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                l, n, m_local, 1.0, Omega.data(), m_local, A_local, n,
                0.0, SA_local.data(), n);

    std::vector<double> SA;
    if (rank == 0) SA.resize(l * n, 0.0);
    MPI_Reduce(SA_local.data(), rank == 0 ? SA.data() : nullptr,
               l * n, MPI_DOUBLE, MPI_SUM, 0, comm);

    if (timing) *timing = wtime() - t0;
    return SA;
}

// c-HRHT with distributed A.
// Each rank applies rand_hadamard to a copy of A_local, sums to rank 0,
// then rank 0 applies sparse sketch S (l x m_local) to get final sketch.
static std::vector<double> c_hrht_dist(
    const double* A_local, int m_local, int n,
    int l, int zeta, int rot_level, MPI_Comm comm,
    uint64_t seed_local, uint64_t seed_global, double* timing) {

    int rank;
    MPI_Comm_rank(comm, &rank);

    const double t0 = wtime();

    // Copy + apply rand_hadamard (fwht_cols on m_local dimension)
    std::vector<double> A_copy(A_local, A_local + m_local * n);
    rand_hadamard(A_copy.data(), m_local, n,
                  seed_local + (uint64_t)rank, rot_level);

    // Reduce to rank 0
    std::vector<double> A_had;
    if (rank == 0) A_had.resize(m_local * n, 0.0);
    MPI_Reduce(A_copy.data(), rank == 0 ? A_had.data() : nullptr,
               m_local * n, MPI_DOUBLE, MPI_SUM, 0, comm);
    A_copy.clear(); A_copy.shrink_to_fit();

    // Sparse sketch on rank 0 only (S is l x m_local)
    std::vector<double> SA;
    if (rank == 0) {
        SA.resize(l * n, 0.0);
        std::vector<double> sdata; std::vector<int> srows, scols;
        sparsesign(l, m_local, zeta, seed_global, sdata, srows, scols);
        apply_sparsesign(sdata, srows, scols, A_had.data(), m_local, n, SA.data(), l);
    }

    if (timing) *timing = wtime() - t0;
    return SA;
}

// bd-HRHT with distributed A.
// Each rank applies plain HD (rot_level=0) to a copy of A_local and applies
// its own l-row block of the sparse sketch, then sums to rank 0.
static std::vector<double> bd_hrht_dist(
    const double* A_local, int m_local, int n,
    int l, int zeta, MPI_Comm comm,
    uint64_t seed_local, uint64_t seed_global, double* timing) {

    int rank;
    MPI_Comm_rank(comm, &rank);

    const double t0 = wtime();

    // Copy + apply plain HD
    std::vector<double> A_copy(A_local, A_local + m_local * n);
    rand_hadamard(A_copy.data(), m_local, n,
                  seed_local + (uint64_t)rank, /*rot_level=*/0);

    // Each rank applies its own full (l x m_local) sparse sketch to its block
    std::vector<double> SA_local(l * n, 0.0);
    {
        std::vector<double> sdata; std::vector<int> srows, scols;
        sparsesign(l, m_local, zeta, seed_global + (uint64_t)rank, sdata, srows, scols);
        apply_sparsesign(sdata, srows, scols, A_copy.data(), m_local, n,
                         SA_local.data(), l);
    }
    A_copy.clear(); A_copy.shrink_to_fit();

    std::vector<double> SA;
    if (rank == 0) SA.resize(l * n, 0.0);
    MPI_Reduce(SA_local.data(), rank == 0 ? SA.data() : nullptr,
               l * n, MPI_DOUBLE, MPI_SUM, 0, comm);

    if (timing) *timing = wtime() - t0;
    return SA;
}

// Sparse sketch S * A with distributed A.
// Rank r handles columns [r*m_local, (r+1)*m_local) of S.
// Column consistency: sparsesign uses seed+j per column j, so rank r uses
// seed_global + r*m_local as base (global col r*m_local+j_local = seed+j_local).
static std::vector<double> sparse_dist(
    const double* A_local, int m_local, int n,
    int l, int zeta, MPI_Comm comm, uint64_t seed_global, double* timing) {

    int rank;
    MPI_Comm_rank(comm, &rank);

    const double t0 = wtime();

    std::vector<double> SA_local(l * n, 0.0);
    {
        std::vector<double> sdata; std::vector<int> srows, scols;
        sparsesign(l, m_local, zeta,
                   seed_global + (uint64_t)rank * m_local, sdata, srows, scols);
        apply_sparsesign(sdata, srows, scols, A_local, m_local, n, SA_local.data(), l);
    }

    std::vector<double> SA;
    if (rank == 0) SA.resize(l * n, 0.0);
    MPI_Reduce(SA_local.data(), rank == 0 ? SA.data() : nullptr,
               l * n, MPI_DOUBLE, MPI_SUM, 0, comm);

    if (timing) *timing = wtime() - t0;
    return SA;
}

// ─── Main ─────────────────────────────────────────────────────────────────────

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // ── Argument parsing ──────────────────────────────────────────────────────
    bool quick = false;
    std::string outfile;
    for (int i = 1; i < argc; i++) {
        if (std::string(argv[i]) == "--quick") quick = true;
        else outfile = argv[i];
    }
    if (outfile.empty())
        outfile = std::string("../data/ErrorRatio/cpp_benchmark_p")
                  + std::to_string(size) + ".json";

    // ── Parameters ────────────────────────────────────────────────────────────

    // Matrix sizes [m, n]: m = rows (power of 2), n = cols (power of 2)
    using Size = std::pair<int,int>;
    std::vector<Size> sizes;
    if (quick) {
        sizes = {{1<<14, 1<<11}};
    } else {
        sizes = {
            {1<<14, 1<<11},
            {1<<15, 1<<11},
            {1<<15, 1<<12},
            {1<<15, 1<<13},
            {1<<16, 1<<14}
        };
    }

    const std::vector<double> rs_vals = {25.0, 150.0};
    const std::vector<double> ps_vals = {0.5, 2.5};

    // Sketch sizes (l)
    const std::vector<int> ls = quick
        ? std::vector<int>{256, 512, 1024}
        : std::vector<int>{100, 250, 500, 1000, 2000};

    // Methods: {name, rot_level (c_hrht only), s (zeta, -1 = gaussian)}
    struct Method { std::string name; int rot; int s; };
    const std::vector<Method> methods = {
        {"gaussian",  -1, -1},
        {"c_hrht",     0,  4}, {"c_hrht",  0,  8}, {"c_hrht",  0, 16},
        {"c_hrht",     4,  4}, {"c_hrht",  4,  8}, {"c_hrht",  4, 16},
        {"bd_hrht",   -1,  4}, {"bd_hrht", -1,  8}, {"bd_hrht", -1, 16},
        {"sparse",    -1,  4}, {"sparse",  -1,  8}, {"sparse",  -1, 16},
    };

    // ── JSON accumulation (rank 0 only) ──────────────────────────────────────
    std::ostringstream json;
    if (rank == 0) {
        json << "{\"p\":" << size
             << ",\"quick\":" << (quick ? "true" : "false")
             << ",\"results\":[\n";
    }
    bool first_result = true;

    // ── Experiment loop ───────────────────────────────────────────────────────

    for (auto [m, n] : sizes) {
        if (m % size != 0) {
            if (rank == 0) std::printf("SKIP m=%d not divisible by p=%d\n", m, size);
            continue;
        }
        const int m_local = m / size;

        // Memory guard: skip if A_local exceeds 1.5 GB per rank
        const long long mem_bytes = (long long)m_local * n * 8;
        if (mem_bytes > 1536LL * 1024 * 1024) {
            if (rank == 0)
                std::printf("SKIP m=%d n=%d: %.1f GB/rank >1.5GB limit\n",
                            m, n, mem_bytes / 1e9);
            continue;
        }

        // Global D_R (shared across all ranks, depends only on n)
        const auto D_R = make_D_R(n);

        for (double r_param : rs_vals) {
            for (double p_param : ps_vals) {
                const auto sigma_c = make_sigma_c(n, r_param, p_param);
                const int k = (int)r_param;  // target rank = r

                if (rank == 0)
                    std::printf("\n=== m=%d n=%d r=%.0f p=%.1f k=%d p_mpi=%d ===\n",
                                m, n, r_param, p_param, k, size);

                // Generate A_local  (each rank uses its own seed for independence)
                std::vector<double> A_local(m_local * n);
                generate_A_local(A_local.data(), m_local, n, sigma_c, D_R,
                                 /*seed=*/424242ULL + (uint64_t)rank * m_local);

                // Norm
                const double norm_F_sq = dist_norm_F_sq(
                    A_local.data(), m_local, n, MPI_COMM_WORLD);
                const double norm_F = std::sqrt(norm_F_sq);

                // Actual singular values via distributed Gram matrix
                if (rank == 0) std::printf("  Computing A^T*A (n=%d)...\n", n);
                auto ev = dist_actual_eigenvalues(
                    A_local.data(), m_local, n, MPI_COMM_WORLD);
                const bool approx_sv = ev.empty();
                if (approx_sv) {
                    if (rank == 0)
                        std::printf("  n=%d: Gram>1GB, using sigma_c approximation\n", n);
                    ev = approx_eigenvalues(sigma_c, norm_F_sq);
                }

                // Optimal errors for target rank k
                double tail_sq = 0.0;
                for (int j = k; j < n; j++) tail_sq += ev[j];
                const double err_opt_F = std::sqrt(std::max(0.0, tail_sq));
                const double err_opt_2 = (k < n) ? std::sqrt(std::max(0.0, ev[k])) : 0.0;
                const double norm_2    = ev.empty() ? 0.0 : std::sqrt(std::max(0.0, ev[0]));

                if (rank == 0)
                    std::printf("  norm_F=%.4e norm_2=%.4e err_opt_F=%.4e err_opt_2=%.4e\n",
                                norm_F, norm_2, err_opt_F, err_opt_2);

                // ── Sketch loop ───────────────────────────────────────────────

                for (const auto& M : methods) {
                    // c_hrht makes an internal copy of A_local; skip if that
                    // would double the per-rank memory over 2 GB
                    if (M.name == "c_hrht" && mem_bytes > 1024LL * 1024 * 1024) {
                        if (rank == 0)
                            std::printf("  SKIP c_hrht: copy would exceed 2GB/rank\n");
                        continue;
                    }

                    for (int l : ls) {
                        if (l <= k) continue;  // sketch too small

                        double t_sketch = 0.0;
                        std::vector<double> SA;

                        try {
                            if (M.name == "gaussian") {
                                SA = gaussian_dist(A_local.data(), m_local, m, n,
                                                   l, MPI_COMM_WORLD, 99901ULL, &t_sketch);
                            } else if (M.name == "c_hrht") {
                                SA = c_hrht_dist(A_local.data(), m_local, n,
                                                  l, M.s, M.rot, MPI_COMM_WORLD,
                                                  166297ULL, 257ULL, &t_sketch);
                            } else if (M.name == "bd_hrht") {
                                SA = bd_hrht_dist(A_local.data(), m_local, n,
                                                   l, M.s, MPI_COMM_WORLD,
                                                   166297ULL, 257ULL, &t_sketch);
                            } else if (M.name == "sparse") {
                                SA = sparse_dist(A_local.data(), m_local, n,
                                                  l, M.s, MPI_COMM_WORLD,
                                                  257ULL, &t_sketch);
                            }
                        } catch (const std::exception& e) {
                            if (rank == 0)
                                std::printf("  ERROR: %s\n", e.what());
                            MPI_Barrier(MPI_COMM_WORLD);
                            continue;
                        }

                        const double err_sketch_F = dist_sketch_err_F(
                            A_local.data(), m_local, n, SA, l, k,
                            norm_F_sq, MPI_COMM_WORLD);

                        const double ratio_F =
                            (err_opt_F > 1e-15) ? err_sketch_F / err_opt_F : 0.0;

                        if (rank == 0) {
                            // Build method label
                            std::string label = M.name;
                            if (M.rot >= 0) label += "_rot" + std::to_string(M.rot);
                            if (M.s   > 0)  label += "_s"   + std::to_string(M.s);

                            std::printf("    %-22s l=%4d k=%3d  "
                                        "err_sketch_F=%.4e ratio_F=%6.3f  t=%.3fs\n",
                                        label.c_str(), l, k,
                                        err_sketch_F, ratio_F, t_sketch);

                            // Append JSON record
                            if (!first_result) json << ",\n";
                            first_result = false;

                            auto jd = [&](const char* key, double v) {
                                json << "\"" << key << "\":" << v;
                            };
                            auto ji = [&](const char* key, int v) {
                                json << "\"" << key << "\":" << v;
                            };
                            auto js = [&](const char* key, const std::string& v) {
                                json << "\"" << key << "\":\"" << v << "\"";
                            };

                            json << "  {";
                            ji("m", m);         json << ",";
                            ji("n", n);         json << ",";
                            ji("p_mpi", size);  json << ",";
                            jd("r", r_param);   json << ",";
                            jd("decay_p", p_param); json << ",";
                            ji("k", k);         json << ",";
                            ji("l", l);         json << ",";
                            js("method", label); json << ",";
                            ji("s", M.s);       json << ",";
                            ji("rot", M.rot);   json << ",";
                            jd("norm_F", norm_F); json << ",";
                            jd("norm_2", norm_2); json << ",";
                            jd("err_opt_F", err_opt_F); json << ",";
                            jd("err_opt_2", err_opt_2); json << ",";
                            jd("err_sketch_F", err_sketch_F); json << ",";
                            jd("ratio_F", ratio_F); json << ",";
                            json << "\"approx_sv\":"
                                 << (approx_sv ? "true" : "false") << ",";
                            jd("time_s", t_sketch);
                            json << "}";
                        }

                        MPI_Barrier(MPI_COMM_WORLD);
                    }  // l loop
                }  // method loop
            }  // p_param loop
        }  // r_param loop
    }  // size loop

    // ── Write JSON on rank 0 ──────────────────────────────────────────────────
    if (rank == 0) {
        json << "\n]}\n";
        std::ofstream f(outfile);
        if (f.is_open()) {
            f << json.str();
            std::printf("\nResults written to %s\n", outfile.c_str());
        } else {
            std::printf("WARNING: could not open %s\n", outfile.c_str());
            // Dump to stdout as fallback
            std::puts(json.str().c_str());
        }
    }

    MPI_Finalize();
    return 0;
}
