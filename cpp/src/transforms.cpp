#include "transforms.hpp"
#include "fwht.hpp"

#include <cmath>
#include <cstring>
#include <random>
#include <vector>

// ── rand_givens ───────────────────────────────────────────────────────────────
void rand_givens(double* A, int m, int n, uint64_t seed) noexcept {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> angle(0.0, 2.0 * M_PI);

    for (int i = 0; i + 1 < m; i += 2) {
        const double theta = angle(rng);
        const double c = std::cos(theta);
        const double s = std::sin(theta);
        double* ra = A + static_cast<size_t>(i) * n;
        double* rb = A + static_cast<size_t>(i + 1) * n;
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
            double* ri = A + static_cast<size_t>(i) * n;
            double* rj = A + static_cast<size_t>(j) * n;
            std::memcpy(tmp.data(), ri,         n * sizeof(double));
            std::memcpy(ri,         rj,         n * sizeof(double));
            std::memcpy(rj,         tmp.data(), n * sizeof(double));
        }
    }
}

// ── rand_sign_flip ────────────────────────────────────────────────────────────
void rand_sign_flip(double* A, int m, int n, uint64_t seed) noexcept {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> coin(0.0, 1.0);

    for (int i = 0; i < m; i++) {
        const double d = (coin(rng) < 0.5) ? 1.0 : -1.0;
        double* row = A + static_cast<size_t>(i) * n;
        for (int j = 0; j < n; j++) row[j] *= d;
    }
}

// ── givens_refrot_step ────────────────────────────────────────────────────────
void givens_refrot_step(double* A, int m, int n, uint64_t seed) noexcept {
    if (m < 2) return;

    std::mt19937_64 rng(seed);

    // bit = +1 (rotation) or -1 (reflection) with equal probability.
    // Python draws it from the unseeded `random` module; here it comes from
    // the seeded stream so the step is reproducible.
    std::uniform_int_distribution<int> coin(0, 1);
    const double bit = 2.0 * coin(rng) - 1.0;

    std::uniform_int_distribution<int> pick(0, m - 1);

    // rng.choice(r, 2, replace=False): two DISTINCT rows.
    const int i = pick(rng);
    int j = pick(rng);
    while (j == i) j = pick(rng);

    std::uniform_real_distribution<double> angle(0.0, 2.0 * M_PI);
    const double theta = angle(rng);
    const double c = std::cos(theta);
    const double s = std::sin(theta);

    // Python's givens_refrot_apply (same sign convention as kac_apply):
    //   Bi[i] = c*Mi - bit*s*Mj ;  Bi[j] = s*Mi + bit*c*Mj
    double* ri = A + static_cast<size_t>(i) * n;
    double* rj = A + static_cast<size_t>(j) * n;
    const double bs = bit * s, bc = bit * c;
    for (int k = 0; k < n; k++) {
        const double a = ri[k], b = rj[k];
        ri[k] = c * a - bs * b;
        rj[k] = s * a + bc * b;
    }
}

// ── rotation_rounds ───────────────────────────────────────────────────────────
void rotation_rounds(double* A, int m, int n, uint64_t seed,
                     int n_rounds, Mixing mixing) {
    if (n_rounds <= 0) return;

    switch (mixing) {
        case Mixing::Givens:
            // randGivens: nRounds rounds of applyGivens + mixRows, with the
            // same +1000k / +100k seed offsets Python uses.
            for (int k = 0; k < n_rounds; k++) {
                rand_givens(A, m, n, seed + static_cast<uint64_t>(1000) * k);
                mix_rows   (A, m, n, seed + static_cast<uint64_t>(100)  * k);
            }
            break;

        case Mixing::Kac:
            // randKac: nRounds calls of givens_refrot_apply(..., nSteps=1, ...),
            // each reseeded at seedLocal + 1000k.  One row pair moves per step,
            // so mixing the full m rows needs n_rounds = O(m log m).
            for (int k = 0; k < n_rounds; k++)
                givens_refrot_step(A, m, n, seed + static_cast<uint64_t>(1000) * k);
            break;

        case Mixing::SignFlip:
            // randSignFlip carries no rotations.
            break;
    }
}

// ── apply_mixing ──────────────────────────────────────────────────────────────
void apply_mixing(double* A, int m, int n, uint64_t seed,
                  int n_rounds, Mixing mixing) {
    // randGivens and randSignFlip both open with the Rademacher D1;
    // randKac does not.
    if (mixing != Mixing::Kac) rand_sign_flip(A, m, n, seed);
    rotation_rounds(A, m, n, seed, n_rounds, mixing);
}

// ── rand_hadamard ─────────────────────────────────────────────────────────────
void rand_hadamard(double* A, int m, int n, uint64_t seed) {
    // Step 1: Rademacher D1
    rand_sign_flip(A, m, n, seed);

    // Step 2: scaled Walsh-Hadamard transform  (1/sqrt(m)) * H * A
    fwht_cols_inplace(A, m, n);
    scale_matrix(A, m, n, 1.0 / std::sqrt(static_cast<double>(m)));
}

// ── rand_kac ──────────────────────────────────────────────────────────────────
void rand_kac(double* A, int m, int n, uint64_t seed, int n_rounds) {
    rotation_rounds(A, m, n, seed, n_rounds, Mixing::Kac);
}

// ── rand_hadamard_dhd ─────────────────────────────────────────────────────────
void rand_hadamard_dhd(double* A, int m, int n, uint64_t seed) {
    // Signs of D, unscaled H, signs of D~ (Python's randHadamardDHD offsets)
    rand_sign_flip(A, m, n, seed);
    fwht_cols_inplace(A, m, n);
    rand_sign_flip(A, m, n, seed + static_cast<uint64_t>(2904192));

    // Orthogonal scaling of H
    scale_matrix(A, m, n, 1.0 / std::sqrt(static_cast<double>(m)));
}
