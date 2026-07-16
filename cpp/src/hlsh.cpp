#include "hlsh.hpp"
#include "transforms.hpp"
#include "sketching.hpp"

#include <cassert>
#include <cstring>
#include <cmath>
#include <chrono>
#include <stdexcept>

// ── Helpers ───────────────────────────────────────────────────────────────────

static double wall_time() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// ── c_rand_hadamard ───────────────────────────────────────────────────────────
std::vector<double> c_rand_hadamard(const double* A, int m, int n,
                                    MPI_Comm comm,
                                    uint64_t seedLocal,
                                    int rotLevel,
                                    double* timing) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    if (m % size != 0)
        throw std::invalid_argument("c_rand_hadamard: m must be divisible by size");

    const double t0 = wall_time();
    const int m_local = m / size;

    // Rank 0: apply rotLevel/2 Givens+mix rounds on the full m×n matrix
    // before scattering, so that row mixing crosses block boundaries.
    // Seeds are offset by 0xDEAD/0xBEEF constants to avoid colliding with
    // the per-rank local seeds used inside rand_hadamard below.
    std::vector<double> A_buf;
    if (rank == 0) {
        A_buf.assign(A, A + static_cast<size_t>(m) * n);
        for (int k = 0; k < rotLevel / 2; k++) {
            rand_givens(A_buf.data(), m, n, seedLocal + 0xDEAD0000ULL + 1000ULL * k);
            mix_rows(A_buf.data(), m, n, seedLocal + 0xBEEF0000ULL + 100ULL * k);
        }
    }

    // Scatter the globally-rotated matrix to every rank
    std::vector<double> A_local(m_local * n);
    MPI_Scatter(rank == 0 ? A_buf.data() : nullptr,
                m_local * n, MPI_DOUBLE,
                A_local.data(), m_local * n, MPI_DOUBLE,
                0, comm);

    // Each rank applies rotLevel/2 local Givens+mix rounds then D + H
    rand_hadamard(A_local.data(), m_local, n,
                  seedLocal + static_cast<uint64_t>(rank), rotLevel);

    // Sum all contributions at rank 0 into A_had (m_local x n)
    std::vector<double> A_had;
    if (rank == 0) A_had.resize(m_local * n, 0.0);

    MPI_Reduce(A_local.data(),
               rank == 0 ? A_had.data() : nullptr,
               m_local * n, MPI_DOUBLE, MPI_SUM, 0, comm);

    if (timing) *timing = wall_time() - t0;
    return A_had;   // non-empty only on rank 0
}

// ── bd_rand_hadamard ──────────────────────────────────────────────────────────
std::vector<double> bd_rand_hadamard(const double* A, int m, int n,
                                     MPI_Comm comm,
                                     uint64_t seedLocal,
                                     double* timing) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    if (m % size != 0)
        throw std::invalid_argument("bd_rand_hadamard: m must be divisible by size");

    const double t0 = wall_time();
    const int m_local = m / size;

    // Scatter row blocks
    std::vector<double> A_local(m_local * n);
    MPI_Scatter(A,              m_local * n, MPI_DOUBLE,
                A_local.data(), m_local * n, MPI_DOUBLE,
                0, comm);

    // Each rank applies plain HD (rotLevel = 0) with its own seed
    rand_hadamard(A_local.data(), m_local, n,
                  seedLocal + static_cast<uint64_t>(rank), /*rotLevel=*/0);

    if (timing) *timing = wall_time() - t0;
    return A_local;   // every rank holds its own m_local x n block
}

// Row-major (rows x cols) -> row-major (cols x rows) out-of-place transpose.
static void transpose_rm(const double* src, int rows, int cols, double* dst) {
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
            dst[static_cast<size_t>(j) * rows + i] = src[static_cast<size_t>(i) * cols + j];
}

static bool is_right_side(const char* side) {
    return side && (side[0] == 'r' || side[0] == 'R');
}

// ── sparse_stack_bcast ────────────────────────────────────────────────────────
std::vector<double> sparse_stack_bcast(const double* A_had, int m_had, int n,
                                       int l, MPI_Comm comm,
                                       uint64_t seedGlobal,
                                       int zeta,
                                       const char* side,
                                       double* timing) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    if (l % size != 0)
        throw std::invalid_argument("sparse_stack_bcast: l must be divisible by size");

    const bool right = is_right_side(side);
    const double t0 = wall_time();

    // Broadcast A_had (m_had x n) to all ranks.  For side="right" the input
    // is (n x m_had) on rank 0 and is transposed first, so both sides sketch
    // the same (m_had x n) buffer: S*A or (A*S')' = S*A'.
    std::vector<double> A_buf(static_cast<size_t>(m_had) * n);
    if (rank == 0) {
        if (right) transpose_rm(A_had, n, m_had, A_buf.data());
        else       std::memcpy(A_buf.data(), A_had, static_cast<size_t>(m_had) * n * sizeof(double));
    }
    MPI_Bcast(A_buf.data(), m_had * n, MPI_DOUBLE, 0, comm);

    // Build global S (l x m_had) with exactly min(zeta,l) NZs per column using
    // the Camano/Epperly block structure.  All ranks use the same seed so the
    // global structure is consistent (independent of the rank count); each
    // rank filters to its own row range.
    const int    l_local = l / size;
    const int    nnz     = std::min(zeta, l);
    const double scale   = 1.0 / std::sqrt(static_cast<double>(nnz));

    std::vector<double> SA_local(static_cast<size_t>(l_local) * n, 0.0);
    std::vector<double> sdata;
    std::vector<int>    srows, scols;
    sparsesign(l, m_had, zeta, seedGlobal,
               sdata, srows, scols, scale,
               rank * l_local, l_local);
    apply_sparsesign(sdata, srows, scols, A_buf.data(), m_had, n, SA_local.data(), l_local);

    // Gather all l_local-row blocks to rank 0
    std::vector<double> A_sketch;
    if (rank == 0) A_sketch.resize(static_cast<size_t>(l) * n, 0.0);

    MPI_Gather(SA_local.data(), l_local * n, MPI_DOUBLE,
               rank == 0 ? A_sketch.data() : nullptr,
               l_local * n, MPI_DOUBLE, 0, comm);

    if (rank == 0 && right) {
        // (l x n) -> (n x l) so the caller receives A * S'.
        std::vector<double> A_sketch_T(static_cast<size_t>(l) * n);
        transpose_rm(A_sketch.data(), l, n, A_sketch_T.data());
        A_sketch.swap(A_sketch_T);
    }

    if (timing) *timing = wall_time() - t0;
    return A_sketch;   // non-empty only on rank 0
}

// ── sparse_stack_local ────────────────────────────────────────────────────────
std::vector<double> sparse_stack_local(const double* A_local, int m_local, int n,
                                       int l, MPI_Comm comm,
                                       uint64_t seedGlobal,
                                       int zeta,
                                       const char* side,
                                       double* timing) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    const double t0 = wall_time();

    // Rank r builds its own column block S_r (l x m_local) with exactly
    // min(zeta,l) NZs per column from seedGlobal + r, so the effective
    // S = [S_0 | ... | S_{p-1}] keeps min(zeta,l) NZs in every column no
    // matter how many ranks are used.
    const int    nnz   = std::min(zeta, l);
    const double scale = 1.0 / std::sqrt(static_cast<double>(nnz));

    std::vector<double> SA_local(static_cast<size_t>(l) * n, 0.0);
    std::vector<double> sdata;
    std::vector<int>    srows, scols;
    sparsesign(l, m_local, zeta,
               seedGlobal + static_cast<uint64_t>(rank),
               sdata, srows, scols, scale);
    apply_sparsesign(sdata, srows, scols, A_local, m_local, n, SA_local.data(), l);

    // Sum partial sketches at rank 0
    std::vector<double> A_sketch;
    if (rank == 0) A_sketch.resize(static_cast<size_t>(l) * n, 0.0);

    MPI_Reduce(SA_local.data(),
               rank == 0 ? A_sketch.data() : nullptr,
               l * n, MPI_DOUBLE, MPI_SUM, 0, comm);

    if (rank == 0 && is_right_side(side)) {
        // Caller distributed blocks of A' ((n x m) input); return A * S'.
        std::vector<double> A_sketch_T(static_cast<size_t>(l) * n);
        transpose_rm(A_sketch.data(), l, n, A_sketch_T.data());
        A_sketch.swap(A_sketch_T);
    }

    if (timing) *timing = wall_time() - t0;
    return A_sketch;   // non-empty only on rank 0
}

// ── c_hrht ────────────────────────────────────────────────────────────────────
std::vector<double> c_hrht(const double* A, int m, int n, int l,
                            MPI_Comm comm,
                            uint64_t seedLocal,
                            uint64_t seedGlobal,
                            int rotLevel,
                            int zeta,
                            double* timing) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    const double t0 = wall_time();

    double t_had = 0.0, t_sketch = 0.0;
    auto A_had   = c_rand_hadamard(A, m, n, comm, seedLocal, rotLevel, &t_had);

    auto A_sketch = sparse_stack_bcast(
        rank == 0 ? A_had.data() : nullptr,
        m / size, n, l, comm, seedGlobal, zeta, "left", &t_sketch);

    if (timing) *timing = wall_time() - t0;
    return A_sketch;
}

// ── bd_hrht ───────────────────────────────────────────────────────────────────
std::vector<double> bd_hrht(const double* A, int m, int n, int l,
                             MPI_Comm comm,
                             uint64_t seedLocal,
                             uint64_t seedGlobal,
                             int zeta,
                             double* timing) {
    const double t0 = wall_time();

    double t_had = 0.0, t_sketch = 0.0;
    auto A_local = bd_rand_hadamard(A, m, n, comm, seedLocal, &t_had);

    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    const int m_local = m / size;

    auto A_sketch = sparse_stack_local(
        A_local.data(), m_local, n, l, comm, seedGlobal, zeta, "left", &t_sketch);

    if (timing) *timing = wall_time() - t0;
    return A_sketch;
}
