/*
 * SPDX-FileCopyrightText: <text>Copyright 2026 Arm Limited and/or its
 * affiliates <open-source-office@arm.com></text>
 *
 * SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception
 */

#include "perflibs_sparse.h"
#include "types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static int fail(const char *message) {
  std::fprintf(stderr, "%s\n", message);
  return EXIT_FAILURE;
}

static int test_single_rhs_spsm_operation_change(
    bool packing, enum perflibs_sparse_hint_value operation) {
  const perflibs_int_t row_ptr[] = {0, 1, 3, 4, 6};
  const perflibs_int_t cols[] = {0, 0, 1, 2, 2, 3};
  const double vals[] = {2.0, 1.0, 2.0, 2.0, 1.0, 2.0};
  const double trans_rhs[] = {3.0, 2.0, 3.0, 2.0};
  const double notrans_rhs[] = {2.0, 3.0, 2.0, 3.0};
  // A row-major dense matrix with one RHS and lda > 1 exercises the strided
  // SpSM fallback as well as the operation transition.
  double x_storage[] = {0.0, -7.0, 0.0, -7.0, 0.0, -7.0, 0.0, -7.0};
  double y_storage[] = {3.0, -7.0, 2.0, -7.0, 3.0, -7.0, 2.0, -7.0};
  perflibs_spmat_t A = nullptr, X = nullptr, Y = nullptr;

  if (perflibs_spmat_create_csr_d(&A, 4, 4, row_ptr, cols, vals, 0) !=
          PERFLIBS_STATUS_SUCCESS ||
      perflibs_spmat_hint(A, PERFLIBS_SPARSE_HINT_SPSV_INVOCATIONS,
                          PERFLIBS_SPARSE_INVOCATIONS_MANY) !=
          PERFLIBS_STATUS_SUCCESS ||
      (packing &&
       perflibs_spmat_hint(A, PERFLIBS_SPARSE_HINT_SPSV_PACKING,
                           PERFLIBS_SPARSE_SPSV_PACKING_SOLVE_ORDER) !=
           PERFLIBS_STATUS_SUCCESS) ||
      perflibs_spsv_optimize(A) != PERFLIBS_STATUS_SUCCESS)
    return fail("failed to optimize CSR for one-RHS SpSM test");

  auto *impl = static_cast<perflibs_spmat_impl_t<double> *>(A->impl);
  if (impl->spmat_format !=
          (packing ? perflibs_format_packed_spsv : perflibs_format_csr) ||
      impl->csr.par_sv.level_ptr.empty())
    return fail("one-RHS SpSM test did not prepare the expected CSR format");
  // Reproduce both the packed, one-thread case and the ordinary CSR case with
  // a parallel NOTRANS decomposition still present.
  impl->csr.par_sv.nthreads = packing ? 1 : 4;

  if (perflibs_spmat_create_dense_d(&X, PERFLIBS_ROW_MAJOR, 4, 1, 2, x_storage,
                                    PERFLIBS_SPARSE_CREATE_NOCOPY) !=
          PERFLIBS_STATUS_SUCCESS ||
      perflibs_spmat_create_dense_d(&Y, PERFLIBS_ROW_MAJOR, 4, 1, 2, y_storage,
                                    PERFLIBS_SPARSE_CREATE_NOCOPY) !=
          PERFLIBS_STATUS_SUCCESS ||
      perflibs_spmat_hint(A, PERFLIBS_SPARSE_HINT_SPSM_OPERATION, operation) !=
          PERFLIBS_STATUS_SUCCESS ||
      perflibs_spsm_exec_d(operation, A, X, 1.0, Y) != PERFLIBS_STATUS_SUCCESS)
    return fail("one-RHS SpSM transpose execution failed");

  perflibs_int_t out_m = 0, out_n = 0;
  double *out_x = nullptr;
  if (perflibs_spmat_export_dense_d(X, PERFLIBS_COL_MAJOR, &out_m, &out_n,
                                    &out_x) != PERFLIBS_STATUS_SUCCESS ||
      out_m != 4 || out_n != 1)
    return fail("failed to export one-RHS SpSM result");
  for (int row = 0; row < 4; ++row) {
    if (!(std::abs(out_x[row] - 1.0) <= 1e-12) ||
        y_storage[2 * row] != trans_rhs[row])
      return fail("one-RHS SpSM transpose returned an incorrect result");
  }
  std::free(out_x);
  if (impl->spmat_format != perflibs_format_csr ||
      !impl->csr.par_sv.level_ptr.empty() ||
      !impl->csr.sv_packed_row_start.empty() ||
      impl->userhint_spsv_op != operation)
    return fail("one-RHS SpSM retained the old NOTRANS decomposition");

  double x[4] = {};
  if (perflibs_spsv_exec_d(PERFLIBS_SPARSE_OPERATION_NOTRANS, A, x, 1.0,
                           notrans_rhs) != PERFLIBS_STATUS_SUCCESS)
    return fail("SpSV after one-RHS SpSM failed");
  for (double value : x)
    if (!(std::abs(value - 1.0) <= 1e-12))
      return fail("SpSV after one-RHS SpSM returned an incorrect result");

  if (operation == PERFLIBS_SPARSE_OPERATION_TRANS) {
    // A changed SpSV hint must not make a NOTRANS decomposition appear ready
    // for a transpose solve either, whether its rows are packed or ordinary.
    if (perflibs_spsv_optimize(A) != PERFLIBS_STATUS_SUCCESS ||
        impl->spmat_format !=
            (packing ? perflibs_format_packed_spsv : perflibs_format_csr) ||
        impl->csr.par_sv.level_ptr.empty())
      return fail("failed to reoptimize for the SpSV hint-change test");
    impl->csr.par_sv.nthreads = packing ? 1 : 4;
    if (perflibs_spmat_hint(A, PERFLIBS_SPARSE_HINT_SPSV_OPERATION,
                            PERFLIBS_SPARSE_OPERATION_TRANS) !=
            PERFLIBS_STATUS_SUCCESS ||
        perflibs_spsv_exec_d(PERFLIBS_SPARSE_OPERATION_TRANS, A, x, 1.0,
                             trans_rhs) != PERFLIBS_STATUS_SUCCESS)
      return fail("SpSV with a changed operation hint failed");
    for (double value : x)
      if (!(std::abs(value - 1.0) <= 1e-12))
        return fail("SpSV with a changed hint returned a wrong result");
    if (impl->spmat_format != perflibs_format_csr ||
        !impl->csr.par_sv.level_ptr.empty())
      return fail("SpSV retained a NOTRANS decomposition after a hint change");

    if (!packing) {
      // A CSC decomposition prepared for TRANS must likewise be discarded
      // when a later execution requests NOTRANS.
      if (perflibs_spsv_optimize(A) != PERFLIBS_STATUS_SUCCESS ||
          impl->spmat_format != perflibs_format_csc ||
          impl->csc.par_sv.level_ptr.empty())
        return fail("failed to prepare the CSC hint-change test");
      impl->csc.par_sv.nthreads = 4;
      if (perflibs_spmat_hint(A, PERFLIBS_SPARSE_HINT_SPSV_OPERATION,
                              PERFLIBS_SPARSE_OPERATION_NOTRANS) !=
              PERFLIBS_STATUS_SUCCESS ||
          perflibs_spsv_exec_d(PERFLIBS_SPARSE_OPERATION_NOTRANS, A, x, 1.0,
                               notrans_rhs) != PERFLIBS_STATUS_SUCCESS)
        return fail("SpSV after a CSC operation hint change failed");
      for (double value : x)
        if (!(std::abs(value - 1.0) <= 1e-12))
          return fail("SpSV after a CSC hint change returned a wrong result");
      if (impl->spmat_format != perflibs_format_csr ||
          !impl->csr.par_sv.level_ptr.empty())
        return fail("SpSV retained a TRANS decomposition after a hint change");
    }
  }

  perflibs_spmat_destroy(Y);
  perflibs_spmat_destroy(X);
  perflibs_spmat_destroy(A);
  return EXIT_SUCCESS;
}

int main() {
  if (test_single_rhs_spsm_operation_change(
          true, PERFLIBS_SPARSE_OPERATION_TRANS) != EXIT_SUCCESS ||
      test_single_rhs_spsm_operation_change(
          true, PERFLIBS_SPARSE_OPERATION_CONJTRANS) != EXIT_SUCCESS ||
      test_single_rhs_spsm_operation_change(
          false, PERFLIBS_SPARSE_OPERATION_TRANS) != EXIT_SUCCESS)
    return EXIT_FAILURE;

  constexpr perflibs_int_t n = 256;
  std::vector<perflibs_int_t> row_ptr(n + 1);
  std::vector<perflibs_int_t> cols;
  std::vector<double> vals;
  std::vector<double> rhs(n);
  for (perflibs_int_t row = 0; row < n; ++row) {
    // Even rows are independent; odd rows form a separate chain. Packing
    // groups the independent rows before later chain rows, changing offsets.
    if (row >= 3 && row % 2 != 0) {
      cols.push_back(row - 2);
      vals.push_back(0.25);
    }
    cols.push_back(row);
    vals.push_back(2.0);
    rhs[row] = row >= 3 && row % 2 != 0 ? 2.25 : 2.0;
    row_ptr[row + 1] = cols.size();
  }

  perflibs_spmat_t A = nullptr;
  if (perflibs_spmat_create_csr_d(&A, n, n, row_ptr.data(), cols.data(),
                                  vals.data(), 0) != PERFLIBS_STATUS_SUCCESS ||
      perflibs_spmat_hint(A, PERFLIBS_SPARSE_HINT_SPSV_INVOCATIONS,
                          PERFLIBS_SPARSE_INVOCATIONS_MANY) !=
          PERFLIBS_STATUS_SUCCESS ||
      perflibs_spsv_optimize(A) != PERFLIBS_STATUS_SUCCESS)
    return fail("failed to optimize owned CSR for SpSV");

  auto *impl = static_cast<perflibs_spmat_impl_t<double> *>(A->impl);
  if (impl->spmat_format != perflibs_format_csr ||
      !impl->csr.sv_packed_row_start.empty())
    return fail("default SpSV optimization unexpectedly packed CSR");
  perflibs_spmat_destroy(A);

  A = nullptr;
  if (perflibs_spmat_create_csr_d(&A, n, n, row_ptr.data(), cols.data(),
                                  vals.data(), 0) != PERFLIBS_STATUS_SUCCESS ||
      perflibs_spmat_hint(A, PERFLIBS_SPARSE_HINT_SPSV_PACKING,
                          PERFLIBS_SPARSE_SPSV_SEPARATOR_DENSE) !=
          PERFLIBS_STATUS_INPUT_PARAMETER_ERROR ||
      perflibs_spmat_hint(A, PERFLIBS_SPARSE_HINT_SPSV_PACKING,
                          PERFLIBS_SPARSE_SPSV_PACKING_SOLVE_ORDER) !=
          PERFLIBS_STATUS_SUCCESS ||
      perflibs_spsv_optimize(A) != PERFLIBS_STATUS_SUCCESS)
    return fail("failed to request packed SpSV storage");

  impl = static_cast<perflibs_spmat_impl_t<double> *>(A->impl);
  if (impl->spmat_format != perflibs_format_packed_spsv ||
      !impl->csr.vals.empty() || !impl->csr.col_indx.empty() ||
      !impl->csr.row_ptr.empty() || impl->csr.vals_ptr != nullptr ||
      impl->csr.col_indx_ptr != nullptr || impl->csr.row_ptr_ptr != nullptr ||
      impl->csr.sv_packed_vals.size() != vals.size() ||
      impl->csr.sv_packed_col_indx.size() != cols.size() ||
      impl->csr.sv_packed_row_start.size() != n ||
      impl->csr.sv_packed_row_length.size() != n)
    return fail("packed format retained original CSR storage");

  perflibs_int_t update_row = -1;
  for (perflibs_int_t row = 0; row < n; ++row) {
    if (impl->csr.sv_packed_row_start[row] != row_ptr[row]) {
      update_row = row;
      break;
    }
  }
  if (update_row < 0)
    return fail("test matrix did not reorder any rows");

  std::vector<double> x(n);
  if (perflibs_spsv_exec_d(PERFLIBS_SPARSE_OPERATION_NOTRANS, A, x.data(), 1.0,
                           rhs.data()) != PERFLIBS_STATUS_SUCCESS)
    return fail("packed SpSV failed");
  for (double value : x)
    if (!std::isfinite(value) || std::abs(value - 1.0) > 1e-12)
      return fail("packed SpSV returned incorrect result");

  const perflibs_int_t update_col = update_row;
  const double update_val = 3.0;
  if (perflibs_spmat_update_d(A, 1, &update_row, &update_col, &update_val) !=
      PERFLIBS_STATUS_SUCCESS)
    return fail("packed update failed");
  rhs[update_row] += 1.0;
  std::fill(x.begin(), x.end(), 0.0);
  if (perflibs_spsv_exec_d(PERFLIBS_SPARSE_OPERATION_NOTRANS, A, x.data(), 1.0,
                           rhs.data()) != PERFLIBS_STATUS_SUCCESS)
    return fail("packed SpSV after update failed");
  for (double value : x)
    if (!std::isfinite(value) || std::abs(value - 1.0) > 1e-12)
      return fail("packed SpSV missed matrix update");
  if (impl->spmat_format != perflibs_format_packed_spsv)
    return fail("matrix update discarded packed format");

  perflibs_int_t out_m = 0, out_n = 0;
  perflibs_int_t *out_ptr = nullptr, *out_cols = nullptr;
  double *out_vals = nullptr;
  if (perflibs_spmat_export_csr_d(A, 0, &out_m, &out_n, &out_ptr, &out_cols,
                                  &out_vals) != PERFLIBS_STATUS_SUCCESS)
    return fail("CSR export from packed matrix failed");
  if (out_m != n || out_n != n ||
      !std::equal(out_ptr, out_ptr + n + 1, row_ptr.begin()) ||
      !std::equal(out_cols, out_cols + cols.size(), cols.begin()) ||
      out_vals[row_ptr[update_row + 1] - 1] != 3.0 ||
      impl->spmat_format != perflibs_format_packed_spsv)
    return fail("CSR export changed packed matrix or missed update");
  std::free(out_ptr);
  std::free(out_cols);
  std::free(out_vals);

  std::vector<double> product(n);
  if (perflibs_spmv_exec_d(PERFLIBS_SPARSE_OPERATION_NOTRANS, 1.0, A, x.data(),
                           0.0, product.data()) != PERFLIBS_STATUS_SUCCESS)
    return fail("SpMV after packed SpSV failed");
  if (impl->spmat_format != perflibs_format_csr ||
      impl->csr.vals.size() != vals.size() ||
      impl->csr.col_indx.size() != cols.size() ||
      !std::equal(impl->csr.row_ptr.begin(), impl->csr.row_ptr.end(),
                  row_ptr.begin()) ||
      !impl->csr.sv_packed_vals.empty())
    return fail("SpMV did not restore ordinary CSR");
  for (perflibs_int_t row = 0; row < n; ++row)
    if (!std::isfinite(product[row]) ||
        std::abs(product[row] - rhs[row]) > 1e-12)
      return fail("SpMV after conversion returned incorrect result");
  perflibs_spmat_destroy(A);

  // A one-based packed matrix must preserve its index base without retaining
  // ordinary CSR row pointers.
  auto one_row_ptr = row_ptr;
  auto one_cols = cols;
  for (auto &entry : one_row_ptr)
    ++entry;
  for (auto &entry : one_cols)
    ++entry;
  std::vector<double> one_rhs(n);
  for (perflibs_int_t row = 0; row < n; ++row)
    one_rhs[row] = row >= 3 && row % 2 != 0 ? 2.25 : 2.0;

  A = nullptr;
  if (perflibs_spmat_create_csr_d(&A, n, n, one_row_ptr.data(),
                                  one_cols.data(), vals.data(), 0) !=
          PERFLIBS_STATUS_SUCCESS ||
      perflibs_spmat_hint(A, PERFLIBS_SPARSE_HINT_SPSV_PACKING,
                          PERFLIBS_SPARSE_SPSV_PACKING_SOLVE_ORDER) !=
          PERFLIBS_STATUS_SUCCESS ||
      perflibs_spsv_optimize(A) != PERFLIBS_STATUS_SUCCESS)
    return fail("failed to pack one-based CSR");
  impl = static_cast<perflibs_spmat_impl_t<double> *>(A->impl);
  if (impl->spmat_format != perflibs_format_packed_spsv ||
      impl->csr.sv_packed_index_base != 1 ||
      impl->csr.row_ptr_ptr != nullptr)
    return fail("one-based CSR was not packed without row pointers");

  const perflibs_int_t one_update_row = update_row + 1;
  if (perflibs_spmat_update_d(A, 1, &one_update_row, &one_update_row,
                              &update_val) != PERFLIBS_STATUS_SUCCESS)
    return fail("one-based packed update failed");
  one_rhs[update_row] += 1.0;
  std::fill(x.begin(), x.end(), 0.0);
  if (perflibs_spsv_exec_d(PERFLIBS_SPARSE_OPERATION_NOTRANS, A, x.data(), 1.0,
                           one_rhs.data()) != PERFLIBS_STATUS_SUCCESS)
    return fail("one-based packed SpSV failed");
  for (double value : x)
    if (!std::isfinite(value) || std::abs(value - 1.0) > 1e-12)
      return fail("one-based packed SpSV missed matrix update");

  if (perflibs_spmat_export_csr_d(A, 0, &out_m, &out_n, &out_ptr, &out_cols,
                                  &out_vals) != PERFLIBS_STATUS_SUCCESS)
    return fail("CSR export from one-based packed matrix failed");
  if (!std::equal(out_ptr, out_ptr + n + 1, row_ptr.begin()) ||
      !std::equal(out_cols, out_cols + cols.size(), cols.begin()) ||
      out_vals[row_ptr[update_row + 1] - 1] != 3.0 ||
      impl->spmat_format != perflibs_format_packed_spsv)
    return fail("one-based packed export missed data or changed format");
  std::free(out_ptr);
  std::free(out_cols);
  std::free(out_vals);
  perflibs_spmat_destroy(A);

  // NO_COPY handles retain the caller's CSR arrays throughout optimization.
  A = nullptr;
  if (perflibs_spmat_create_csr_d(&A, n, n, row_ptr.data(), cols.data(),
                                  vals.data(), PERFLIBS_SPARSE_CREATE_NOCOPY) !=
          PERFLIBS_STATUS_SUCCESS ||
      perflibs_spmat_hint(A, PERFLIBS_SPARSE_HINT_SPSV_PACKING,
                          PERFLIBS_SPARSE_SPSV_PACKING_SOLVE_ORDER) !=
          PERFLIBS_STATUS_SUCCESS ||
      perflibs_spsv_optimize(A) != PERFLIBS_STATUS_SUCCESS)
    return fail("NO_COPY SpSV optimization failed");
  impl = static_cast<perflibs_spmat_impl_t<double> *>(A->impl);
  if (impl->spmat_format != perflibs_format_csr ||
      impl->csr.vals_ptr != vals.data())
    return fail("NO_COPY CSR unexpectedly changed format");
  perflibs_spmat_destroy(A);
  return EXIT_SUCCESS;
}
