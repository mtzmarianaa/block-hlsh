#pragma once
#include <cmath>

// In-place Walsh-Hadamard butterfly on each COLUMN of a row-major (m x n) matrix.
// m must be a power of two.  The result is the UNSCALED WHT; multiply by
// 1/sqrt(m) afterwards to get the orthogonal transform.
inline void fwht_cols_inplace(double* A, int m, int n) noexcept {
    for (int h = 1; h < m; h <<= 1) {
        for (int i = 0; i < m; i += 2 * h) {
            for (int k = 0; k < h; k++) {
                double* ra = A + (i + k) * n;
                double* rb = A + (i + h + k) * n;
                for (int j = 0; j < n; j++) {
                    double a = ra[j], b = rb[j];
                    ra[j] = a + b;
                    rb[j] = a - b;
                }
            }
        }
    }
}

// In-place Walsh-Hadamard butterfly on each ROW of a row-major (m x n) matrix.
// n must be a power of two.
inline void fwht_rows_inplace(double* A, int m, int n) noexcept {
    for (int h = 1; h < n; h <<= 1) {
        for (int i = 0; i < m; i++) {
            double* row = A + i * n;
            for (int j = 0; j < n; j += 2 * h) {
                for (int k = 0; k < h; k++) {
                    double a = row[j+k], b = row[j+h+k];
                    row[j+k] = a + b;
                    row[j+h+k] = a - b;
                }
            }
        }
    }
}

// Scale every element of a row-major (m x n) matrix by `factor`.
inline void scale_matrix(double* A, int m, int n, double factor) noexcept {
    const int total = m * n;
    for (int i = 0; i < total; i++) A[i] *= factor;
}
