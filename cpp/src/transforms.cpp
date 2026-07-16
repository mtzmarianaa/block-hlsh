#include "transforms.hpp"
#include "fwht.hpp"

#include <cmath>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>

// ── rand_givens ───────────────────────────────────────────────────────────────
void rand_givens(double* A, int m, int n, uint64_t seed) noexcept {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> angle(0.0, 2.0 * M_PI);

    for (int i = 0; i + 1 < m; i += 2) {
        const double theta = angle(rng);
        const double c = std::cos(theta);
        const double s = std::sin(theta);
        double* ra = A + i * n;
        double* rb = A + (i + 1) * n;
        for (int j = 0; j < n; j++) {
            const double a = ra[j], b = rb[j];
            ra[j] =  c * a + s * b;
            rb[j] = -s * a + c * b;
        }
    }
}

// ── mix_rows ──────────────────────────────────────────────────────────────────
void mix_rows(double* A, int m, int n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<double> tmp(n);

    // Fisher-Yates: swap row i with a random row in [0, i]
    for (int i = m - 1; i > 0; i--) {
        std::uniform_int_distribution<int> pick(0, i);
        const int j = pick(rng);
        if (i != j) {
            std::memcpy(tmp.data(),    A + i * n, n * sizeof(double));
            std::memcpy(A + i * n,     A + j * n, n * sizeof(double));
            std::memcpy(A + j * n,     tmp.data(), n * sizeof(double));
        }
    }
}

// ── rand_hadamard ─────────────────────────────────────────────────────────────
void rand_hadamard(double* A, int m, int n, uint64_t seed, int rot_level) noexcept {
    // Step 1: apply diagonal Rademacher D (independent random ±1 per row)
    {
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> coin(0.0, 1.0);
        for (int i = 0; i < m; i++) {
            const double d = (coin(rng) < 0.5) ? 1.0 : -1.0;
            double* row = A + i * n;
            for (int j = 0; j < n; j++) row[j] *= d;
        }
    }

    // Step 2: rot_level/2 rounds of (Givens + row permutation)
    for (int k = 0; k < rot_level / 2; k++) {
        rand_givens(A, m, n, seed + static_cast<uint64_t>(1000) * k);
        mix_rows(A, m, n, seed + static_cast<uint64_t>(100) * k);
    }

    // Step 3: scaled Walsh-Hadamard transform  (1/sqrt(m)) * H * A
    fwht_cols_inplace(A, m, n);
    scale_matrix(A, m, n, 1.0 / std::sqrt(static_cast<double>(m)));
}
