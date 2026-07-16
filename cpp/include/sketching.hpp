#pragma once
#include <cstdint>
#include <vector>

// ── Sparse-sign embedding (OSNAP / sparsesign) ────────────────────────────────
//
// Builds an (l x m) sparse sign matrix S in COO format.
// Block structure (Camano/Epperly): the l rows are divided into `zeta` blocks
// of roughly equal size.  Each column gets exactly one NZ per block at a
// uniformly random row within that block, with value ±scale.
//   scale == 0     →  use 1/sqrt(min(zeta,l))
//   row_count < 0  →  emit all l rows (standard mode)
//   row_count >= 0 →  emit only NZs whose global row falls in
//                     [row_start, row_start+row_count); rows re-indexed to [0,row_count)
//                     Used so every rank can filter a global S to its own row range.
//
// Output vectors are APPENDED (not cleared) so blocks can be concatenated.
void sparsesign(int l, int m, int zeta,
                uint64_t seed,
                std::vector<double>& data,
                std::vector<int>&    row_idx,
                std::vector<int>&    col_idx,
                double scale     = 0.0,
                int    row_start = 0,
                int    row_count = -1);

// Apply sparse matrix S (l x m, COO) to dense A (m x n, row-major) and
// ADD the result into SA (l x n, row-major).
//   SA += S * A
// `col_offset` shifts S's column indices: effectively S[:, col_offset:col_offset+m].
// Use col_offset=0 when S covers all m columns.
void apply_sparsesign(const std::vector<double>& data,
                      const std::vector<int>&    row_idx,
                      const std::vector<int>&    col_idx,
                      const double* A,  int m, int n,
                      double*       SA, int l,
                      int col_offset = 0) noexcept;
