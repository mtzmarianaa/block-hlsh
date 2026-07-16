#include "sketching.hpp"

#include <cmath>
#include <random>
#include <algorithm>

// ── sparsesign ────────────────────────────────────────────────────────────────
// Camano/Epperly block structure: l rows divided into `zeta` blocks of roughly
// equal size; one NZ per block per column at a uniform random position.
// O(zeta * m) — no O(l) scratch buffer needed.
//
// row_count < 0  → emit all l rows (standard mode, row_start ignored)
// row_count >= 0 → emit only NZs in global rows [row_start, row_start+row_count);
//                  row indices in output are re-indexed to [0, row_count).
void sparsesign(int l, int m, int zeta,
                uint64_t seed,
                std::vector<double>& data,
                std::vector<int>&    row_idx,
                std::vector<int>&    col_idx,
                double scale,
                int    row_start,
                int    row_count) {
    if (l <= 0 || m <= 0 || zeta <= 0) return;
    const int nnz = std::min(zeta, l);
    if (scale == 0.0)
        scale = 1.0 / std::sqrt(static_cast<double>(nnz));

    const bool filtered = (row_count >= 0);
    const int  row_end  = filtered ? row_start + row_count : l;

    // Block j: rows [blk_start, blk_start + blk_size).
    // First r blocks have size q+1, rest have size q  (q = l/nnz, r = l%nnz).
    const int q = l / nnz;
    const int r = l % nnz;

    data.reserve(data.size()       + static_cast<size_t>(nnz) * m);
    row_idx.reserve(row_idx.size() + static_cast<size_t>(nnz) * m);
    col_idx.reserve(col_idx.size() + static_cast<size_t>(nnz) * m);

    for (int col = 0; col < m; col++) {
        // Per-column RNG: hash col index into seed to avoid low-seed patterns.
        const uint64_t s = seed ^ (static_cast<uint64_t>(col) * 6364136223846793005ULL
                                   + 1442695040888963407ULL);
        std::mt19937_64 rng(s);

        for (int j = 0; j < nnz; j++) {
            const int blk_size  = (j < r) ? q + 1 : q;
            const int blk_start = (j < r) ? j * (q + 1)
                                           : r * (q + 1) + (j - r) * q;

            std::uniform_int_distribution<int> pick(0, blk_size - 1);
            const int global_row = blk_start + pick(rng);
            const bool sign      = rng() & 1ULL;

            if (!filtered || (global_row >= row_start && global_row < row_end)) {
                row_idx.push_back(global_row - (filtered ? row_start : 0));
                col_idx.push_back(col);
                data.push_back(sign ? scale : -scale);
            }
        }
    }
}

// ── apply_sparsesign ──────────────────────────────────────────────────────────
void apply_sparsesign(const std::vector<double>& data,
                      const std::vector<int>&    row_idx,
                      const std::vector<int>&    col_idx,
                      const double* A,  int /*m*/, int n,
                      double*       SA, int /*l*/,
                      int col_offset) noexcept {
    const int nnz = static_cast<int>(data.size());
    for (int k = 0; k < nnz; k++) {
        const int r = row_idx[k];
        const int c = col_idx[k] + col_offset;
        const double v = data[k];
        const double* Arow = A  + c * n;
        double*       SArow = SA + r * n;
        for (int j = 0; j < n; j++) SArow[j] += v * Arow[j];
    }
}
