/*
 * SPDX-FileCopyrightText: <text>Copyright 2026 Arm Limited and/or its
 * affiliates <open-source-office@arm.com></text>
 *
 * SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception
 */

#include "perflibs_sparse.h"
#include "test_utils.h"

#include <stdlib.h>

static void build_lower_triangular_blocks(perflibs_int_t blocks,
                                          perflibs_int_t block_size,
                                          perflibs_int_t *row_ptr,
                                          perflibs_int_t *col_indx,
                                          double *vals, double *rhs) {
  const perflibs_int_t n = blocks * block_size;
  perflibs_int_t nnz = 0;
  row_ptr[0] = 0;

  for (perflibs_int_t i = 0; i < n; ++i) {
    const perflibs_int_t local = i % block_size;
    const double diag = 2.0 + 0.05 * (double)(local % 7);
    double row_sum = diag;

    col_indx[nnz] = i;
    vals[nnz++] = diag;

    if (local >= 1) {
      col_indx[nnz] = i - 1;
      vals[nnz++] = 0.25;
      row_sum += 0.25;
    }
    if (local >= 2) {
      col_indx[nnz] = i - 2;
      vals[nnz++] = -0.125;
      row_sum += -0.125;
    }

    row_ptr[i + 1] = nnz;
    rhs[i] = row_sum;
  }
}

static void build_upper_triangular_blocks(perflibs_int_t blocks,
                                          perflibs_int_t block_size,
                                          perflibs_int_t *row_ptr,
                                          perflibs_int_t *col_indx,
                                          double *vals, double *rhs) {
  const perflibs_int_t n = blocks * block_size;
  perflibs_int_t nnz = 0;
  row_ptr[0] = 0;

  for (perflibs_int_t i = 0; i < n; ++i) {
    const perflibs_int_t local = i % block_size;
    const double diag = 1.5 + 0.05 * (double)(local % 5);
    double row_sum = diag;

    col_indx[nnz] = i;
    vals[nnz++] = diag;

    if (local + 1 < block_size) {
      col_indx[nnz] = i + 1;
      vals[nnz++] = -0.2;
      row_sum += -0.2;
    }
    if (local + 2 < block_size) {
      col_indx[nnz] = i + 2;
      vals[nnz++] = 0.1;
      row_sum += 0.1;
    }

    row_ptr[i + 1] = nnz;
    rhs[i] = row_sum;
  }
}

static void build_complex_lower_triangular_blocks(
    perflibs_int_t blocks, perflibs_int_t block_size, perflibs_int_t *row_ptr,
    perflibs_int_t *col_indx, perflibs_singlecomplex_t *vals,
    perflibs_singlecomplex_t *rhs) {
  const perflibs_int_t n = blocks * block_size;
  perflibs_int_t nnz = 0;
  row_ptr[0] = 0;

  for (perflibs_int_t i = 0; i < n; ++i) {
    rhs[i] = TEST_C(0.0f, 0.0f);
  }

  for (perflibs_int_t i = 0; i < n; ++i) {
    const perflibs_int_t local = i % block_size;
    const perflibs_singlecomplex_t diag =
        TEST_C(2.0f + 0.05f * (float)(local % 7), 0.1f * (float)(local % 3));

    col_indx[nnz] = i;
    vals[nnz++] = diag;
    rhs[i] = test_caddf(rhs[i], test_conjf(diag));

    if (local >= 1) {
      const perflibs_singlecomplex_t v1 = TEST_C(0.25f, -0.1f);
      col_indx[nnz] = i - 1;
      vals[nnz++] = v1;
      rhs[i - 1] = test_caddf(rhs[i - 1], test_conjf(v1));
    }
    if (local >= 2) {
      const perflibs_singlecomplex_t v2 = TEST_C(-0.125f, 0.05f);
      col_indx[nnz] = i - 2;
      vals[nnz++] = v2;
      rhs[i - 2] = test_caddf(rhs[i - 2], test_conjf(v2));
    }

    row_ptr[i + 1] = nnz;
  }
}

static void build_lower_triangular_chain(perflibs_int_t n,
                                         perflibs_int_t *row_ptr,
                                         perflibs_int_t *col_indx, double *vals,
                                         double *rhs) {
  perflibs_int_t nnz = 0;
  row_ptr[0] = 0;

  for (perflibs_int_t i = 0; i < n; ++i) {
    double row_sum = 0.0;

    if (i > 0) {
      const double offdiag = 0.2 + 0.01 * (double)(i % 5);
      col_indx[nnz] = i - 1;
      vals[nnz++] = offdiag;
      row_sum += offdiag;
    }

    col_indx[nnz] = i;
    vals[nnz++] = 1.75 + 0.02 * (double)(i % 7);
    row_sum += vals[nnz - 1];

    row_ptr[i + 1] = nnz;
    rhs[i] = row_sum;
  }
}

static void build_upper_triangular_chain(perflibs_int_t n,
                                         perflibs_int_t *row_ptr,
                                         perflibs_int_t *col_indx, double *vals,
                                         double *rhs) {
  perflibs_int_t nnz = 0;
  row_ptr[0] = 0;

  for (perflibs_int_t i = 0; i < n; ++i) {
    double row_sum = 0.0;

    col_indx[nnz] = i;
    vals[nnz++] = 1.5 + 0.03 * (double)(i % 5);
    row_sum += vals[nnz - 1];

    if (i + 1 < n) {
      const double offdiag = -0.15 + 0.01 * (double)(i % 3);
      col_indx[nnz] = i + 1;
      vals[nnz++] = offdiag;
      row_sum += offdiag;
    }

    row_ptr[i + 1] = nnz;
    rhs[i] = row_sum;
  }
}

static void build_complex_lower_triangular_chain(
    perflibs_int_t n, perflibs_int_t *row_ptr, perflibs_int_t *col_indx,
    perflibs_singlecomplex_t *vals, perflibs_singlecomplex_t *rhs) {
  perflibs_int_t nnz = 0;
  row_ptr[0] = 0;

  for (perflibs_int_t i = 0; i < n; ++i) {
    rhs[i] = TEST_C(0.0f, 0.0f);
  }

  for (perflibs_int_t i = 0; i < n; ++i) {
    if (i > 0) {
      const perflibs_singlecomplex_t offdiag =
          TEST_C(0.2f + 0.01f * (float)(i % 5), -0.04f);
      col_indx[nnz] = i - 1;
      vals[nnz++] = offdiag;
      rhs[i - 1] = test_caddf(rhs[i - 1], test_conjf(offdiag));
    }

    const perflibs_singlecomplex_t diag =
        TEST_C(1.8f + 0.02f * (float)(i % 7), 0.05f * (float)(i % 3));
    col_indx[nnz] = i;
    vals[nnz++] = diag;
    rhs[i] = test_caddf(rhs[i], test_conjf(diag));

    row_ptr[i + 1] = nnz;
  }
}

static int test_lower_triangular_parallel_path() {
  const perflibs_int_t blocks = 4;
  const perflibs_int_t block_size = 192;
  const perflibs_int_t n = blocks * block_size;
  const perflibs_int_t nnz = blocks * (3 * block_size - 3);

  perflibs_int_t *row_ptr =
      (perflibs_int_t *)malloc(sizeof(perflibs_int_t) * (n + 1));
  perflibs_int_t *col_indx =
      (perflibs_int_t *)malloc(sizeof(perflibs_int_t) * nnz);
  double *vals = (double *)malloc(sizeof(double) * nnz);
  double *rhs = (double *)malloc(sizeof(double) * n);
  double *x = (double *)malloc(sizeof(double) * n);
  perflibs_spmat_t A = NULL;

  CHECK_TRUE(row_ptr && col_indx && vals && rhs && x,
             "allocation failure in lower CSR SpSV OpenMP test");

  build_lower_triangular_blocks(blocks, block_size, row_ptr, col_indx, vals,
                                rhs);

  CHECK_STATUS(
      perflibs_spmat_create_csr_d(&A, n, n, row_ptr, col_indx, vals, 0));
  CHECK_STATUS(perflibs_spmat_hint(A, PERFLIBS_SPARSE_HINT_STRUCTURE,
                                   PERFLIBS_SPARSE_STRUCTURE_TRIANGULAR));
  CHECK_STATUS(perflibs_spmat_hint(A, PERFLIBS_SPARSE_HINT_SPSV_OPERATION,
                                   PERFLIBS_SPARSE_OPERATION_NOTRANS));
  CHECK_STATUS(perflibs_spmat_hint(A, PERFLIBS_SPARSE_HINT_SPSV_INVOCATIONS,
                                   PERFLIBS_SPARSE_INVOCATIONS_MANY));
  CHECK_STATUS(perflibs_spmat_hint(A, PERFLIBS_SPARSE_HINT_SPSV_PACKING,
                                   PERFLIBS_SPARSE_SPSV_PACKING_SOLVE_ORDER));
  CHECK_STATUS(perflibs_spsv_optimize(A));

  for (perflibs_int_t i = 0; i < n; ++i) {
    x[i] = 0.0;
  }
  CHECK_STATUS(
      perflibs_spsv_exec_d(PERFLIBS_SPARSE_OPERATION_NOTRANS, A, x, 1.0, rhs));

  for (perflibs_int_t i = 0; i < n; ++i) {
    CHECK_DOUBLE_NEAR(x[i], 1.0, 1e-12);
  }

  // Exports must retain the input CSR ordering after the solve has packed
  // its private rows.
  perflibs_int_t out_m, out_n;
  perflibs_int_t *out_ptr = NULL, *out_cols = NULL;
  double *out_vals = NULL;
  CHECK_STATUS(perflibs_spmat_export_csr_d(A, 0, &out_m, &out_n, &out_ptr,
                                           &out_cols, &out_vals));
  CHECK_INT_EQ(out_m, n);
  CHECK_INT_EQ(out_n, n);
  for (perflibs_int_t i = 0; i <= n; ++i)
    CHECK_INT_EQ(out_ptr[i], row_ptr[i]);
  for (perflibs_int_t i = 0; i < nnz; ++i) {
    CHECK_INT_EQ(out_cols[i], col_indx[i]);
    CHECK_DOUBLE_NEAR(out_vals[i], vals[i], 1e-12);
  }
  free(out_ptr);
  free(out_cols);
  free(out_vals);

  // Update an off-diagonal and a diagonal entry after optimization. Both
  // the packed solve and exported original CSR must see the new values.
  const perflibs_int_t update_rows[2] = {193, 194};
  const perflibs_int_t update_cols[2] = {192, 194};
  const double update_vals[2] = {0.5, vals[row_ptr[194]] + 1.0};
  CHECK_STATUS(
      perflibs_spmat_update_d(A, 2, update_rows, update_cols, update_vals));
  vals[row_ptr[193] + 1] = update_vals[0];
  vals[row_ptr[194]] = update_vals[1];
  rhs[193] += 0.25;
  rhs[194] += 1.0;

  CHECK_STATUS(perflibs_spmat_export_csr_d(A, 1, &out_m, &out_n, &out_ptr,
                                           &out_cols, &out_vals));
  for (perflibs_int_t i = 0; i <= n; ++i)
    CHECK_INT_EQ(out_ptr[i], row_ptr[i] + 1);
  for (perflibs_int_t i = 0; i < nnz; ++i) {
    CHECK_INT_EQ(out_cols[i], col_indx[i] + 1);
    CHECK_DOUBLE_NEAR(out_vals[i], vals[i], 1e-12);
  }
  free(out_ptr);
  free(out_cols);
  free(out_vals);

  for (perflibs_int_t i = 0; i < n; ++i)
    x[i] = 0.0;
  CHECK_STATUS(
      perflibs_spsv_exec_d(PERFLIBS_SPARSE_OPERATION_NOTRANS, A, x, 1.0, rhs));
  for (perflibs_int_t i = 0; i < n; ++i)
    CHECK_DOUBLE_NEAR(x[i], 1.0, 1e-12);

  CHECK_STATUS(perflibs_spscale_exec_d(0.5, A));
  for (perflibs_int_t i = 0; i < n; ++i) {
    x[i] = 0.0;
    rhs[i] *= 0.5;
  }
  CHECK_STATUS(
      perflibs_spsv_exec_d(PERFLIBS_SPARSE_OPERATION_NOTRANS, A, x, 1.0, rhs));
  for (perflibs_int_t i = 0; i < n; ++i)
    CHECK_DOUBLE_NEAR(x[i], 1.0, 1e-12);

  CHECK_STATUS(perflibs_spmat_export_csr_d(A, 0, &out_m, &out_n, &out_ptr,
                                           &out_cols, &out_vals));
  for (perflibs_int_t i = 0; i <= n; ++i)
    CHECK_INT_EQ(out_ptr[i], row_ptr[i]);
  for (perflibs_int_t i = 0; i < nnz; ++i) {
    CHECK_INT_EQ(out_cols[i], col_indx[i]);
    CHECK_DOUBLE_NEAR(out_vals[i], vals[i] * 0.5, 1e-12);
  }
  free(out_ptr);
  free(out_cols);
  free(out_vals);

  CHECK_STATUS(perflibs_spmat_destroy(A));
  free(row_ptr);
  free(col_indx);
  free(vals);
  free(rhs);
  free(x);
  return EXIT_SUCCESS;
}

static int test_upper_triangular_parallel_path() {
  const perflibs_int_t blocks = 4;
  const perflibs_int_t block_size = 192;
  const perflibs_int_t n = blocks * block_size;
  const perflibs_int_t nnz = blocks * (3 * block_size - 3);

  perflibs_int_t *row_ptr =
      (perflibs_int_t *)malloc(sizeof(perflibs_int_t) * (n + 1));
  perflibs_int_t *col_indx =
      (perflibs_int_t *)malloc(sizeof(perflibs_int_t) * nnz);
  double *vals = (double *)malloc(sizeof(double) * nnz);
  double *rhs = (double *)malloc(sizeof(double) * n);
  double *x = (double *)malloc(sizeof(double) * n);
  perflibs_spmat_t A = NULL;

  CHECK_TRUE(row_ptr && col_indx && vals && rhs && x,
             "allocation failure in upper CSR SpSV OpenMP test");

  build_upper_triangular_blocks(blocks, block_size, row_ptr, col_indx, vals,
                                rhs);
  // Exercise the known-unit diagonal optimization, then change a diagonal
  // value after optimization below.
  for (perflibs_int_t i = 0; i < n; ++i) {
    rhs[i] += 1.0 - vals[row_ptr[i]];
    vals[row_ptr[i]] = 1.0;
  }
  for (perflibs_int_t i = 0; i <= n; ++i)
    ++row_ptr[i];
  for (perflibs_int_t i = 0; i < nnz; ++i)
    ++col_indx[i];

  CHECK_STATUS(
      perflibs_spmat_create_csr_d(&A, n, n, row_ptr, col_indx, vals, 1));
  CHECK_STATUS(perflibs_spmat_hint(A, PERFLIBS_SPARSE_HINT_STRUCTURE,
                                   PERFLIBS_SPARSE_STRUCTURE_TRIANGULAR));
  CHECK_STATUS(perflibs_spmat_hint(A, PERFLIBS_SPARSE_HINT_SPSV_OPERATION,
                                   PERFLIBS_SPARSE_OPERATION_NOTRANS));
  CHECK_STATUS(perflibs_spmat_hint(A, PERFLIBS_SPARSE_HINT_SPSV_INVOCATIONS,
                                   PERFLIBS_SPARSE_INVOCATIONS_MANY));
  CHECK_STATUS(perflibs_spmat_hint(A, PERFLIBS_SPARSE_HINT_SPSV_PACKING,
                                   PERFLIBS_SPARSE_SPSV_PACKING_SOLVE_ORDER));
  CHECK_STATUS(perflibs_spsv_optimize(A));

  for (perflibs_int_t i = 0; i < n; ++i) {
    x[i] = 0.0;
  }
  CHECK_STATUS(
      perflibs_spsv_exec_d(PERFLIBS_SPARSE_OPERATION_NOTRANS, A, x, 1.0, rhs));

  for (perflibs_int_t i = 0; i < n; ++i) {
    CHECK_DOUBLE_NEAR(x[i], 1.0, 1e-12);
  }

  const perflibs_int_t update_row = 1, update_col = 1;
  const double update_val = 2.0;
  CHECK_STATUS(
      perflibs_spmat_update_d(A, 1, &update_row, &update_col, &update_val));
  rhs[0] += 1.0;
  vals[0] = 2.0;
  for (perflibs_int_t i = 0; i < n; ++i)
    x[i] = 0.0;
  CHECK_STATUS(
      perflibs_spsv_exec_d(PERFLIBS_SPARSE_OPERATION_NOTRANS, A, x, 1.0, rhs));
  for (perflibs_int_t i = 0; i < n; ++i)
    CHECK_DOUBLE_NEAR(x[i], 1.0, 1e-12);

  perflibs_int_t out_m, out_n;
  perflibs_int_t *out_ptr = NULL, *out_cols = NULL;
  double *out_vals = NULL;
  CHECK_STATUS(perflibs_spmat_export_csr_d(A, 1, &out_m, &out_n, &out_ptr,
                                           &out_cols, &out_vals));
  CHECK_INT_EQ(out_m, n);
  CHECK_INT_EQ(out_n, n);
  for (perflibs_int_t i = 0; i <= n; ++i)
    CHECK_INT_EQ(out_ptr[i], row_ptr[i]);
  for (perflibs_int_t i = 0; i < nnz; ++i) {
    CHECK_INT_EQ(out_cols[i], col_indx[i]);
    CHECK_DOUBLE_NEAR(out_vals[i], vals[i], 1e-12);
  }
  free(out_ptr);
  free(out_cols);
  free(out_vals);

  // CSC export converts a copy of the packed matrix, leaving A optimized.
  perflibs_int_t *out_rows = NULL, *out_colptr = NULL;
  out_vals = NULL;
  CHECK_STATUS(perflibs_spmat_export_csc_d(A, 0, &out_m, &out_n, &out_rows,
                                           &out_colptr, &out_vals));
  CHECK_INT_EQ(out_colptr[n], nnz);
  CHECK_INT_EQ(out_rows[out_colptr[0]], 0);
  CHECK_DOUBLE_NEAR(out_vals[out_colptr[0]], 2.0, 1e-12);
  free(out_rows);
  free(out_colptr);
  free(out_vals);

  // A different operation converts A itself back to ordinary CSR.
  double *product = (double *)calloc(n, sizeof(double));
  CHECK_TRUE(product != NULL, "allocation failure in packed-format test");
  CHECK_STATUS(perflibs_spmv_exec_d(PERFLIBS_SPARSE_OPERATION_NOTRANS, 1.0, A,
                                    x, 0.0, product));
  for (perflibs_int_t i = 0; i < n; ++i)
    CHECK_DOUBLE_NEAR(product[i], rhs[i], 1e-12);
  free(product);
  for (perflibs_int_t i = 0; i < n; ++i)
    x[i] = 0.0;
  CHECK_STATUS(
      perflibs_spsv_exec_d(PERFLIBS_SPARSE_OPERATION_NOTRANS, A, x, 1.0, rhs));
  for (perflibs_int_t i = 0; i < n; ++i)
    CHECK_DOUBLE_NEAR(x[i], 1.0, 1e-12);

  CHECK_STATUS(perflibs_spmat_destroy(A));
  free(row_ptr);
  free(col_indx);
  free(vals);
  free(rhs);
  free(x);
  return EXIT_SUCCESS;
}

static int test_complex_conjtrans_parallel_path() {
  const perflibs_int_t blocks = 4;
  const perflibs_int_t block_size = 128;
  const perflibs_int_t n = blocks * block_size;
  const perflibs_int_t nnz = blocks * (3 * block_size - 3);
  const perflibs_singlecomplex_t alpha = TEST_C(1.0f, 0.0f);
  const perflibs_singlecomplex_t expected_one = TEST_C(1.0f, 0.0f);

  perflibs_int_t *row_ptr =
      (perflibs_int_t *)malloc(sizeof(perflibs_int_t) * (n + 1));
  perflibs_int_t *col_indx =
      (perflibs_int_t *)malloc(sizeof(perflibs_int_t) * nnz);
  perflibs_singlecomplex_t *vals = (perflibs_singlecomplex_t *)malloc(
      sizeof(perflibs_singlecomplex_t) * nnz);
  perflibs_singlecomplex_t *rhs =
      (perflibs_singlecomplex_t *)malloc(sizeof(perflibs_singlecomplex_t) * n);
  perflibs_singlecomplex_t *x =
      (perflibs_singlecomplex_t *)malloc(sizeof(perflibs_singlecomplex_t) * n);
  perflibs_spmat_t A = NULL;

  CHECK_TRUE(row_ptr && col_indx && vals && rhs && x,
             "allocation failure in complex CSR SpSV OpenMP test");

  build_complex_lower_triangular_blocks(blocks, block_size, row_ptr, col_indx,
                                        vals, rhs);

  CHECK_STATUS(
      perflibs_spmat_create_csr_c(&A, n, n, row_ptr, col_indx, vals, 0));
  CHECK_STATUS(perflibs_spmat_hint(A, PERFLIBS_SPARSE_HINT_STRUCTURE,
                                   PERFLIBS_SPARSE_STRUCTURE_TRIANGULAR));
  CHECK_STATUS(perflibs_spmat_hint(A, PERFLIBS_SPARSE_HINT_SPSV_OPERATION,
                                   PERFLIBS_SPARSE_OPERATION_CONJTRANS));
  CHECK_STATUS(perflibs_spmat_hint(A, PERFLIBS_SPARSE_HINT_SPSV_INVOCATIONS,
                                   PERFLIBS_SPARSE_INVOCATIONS_MANY));
  CHECK_STATUS(perflibs_spsv_optimize(A));

  for (perflibs_int_t i = 0; i < n; ++i) {
    x[i] = TEST_C(0.0f, 0.0f);
  }
  CHECK_STATUS(perflibs_spsv_exec_c(PERFLIBS_SPARSE_OPERATION_CONJTRANS, A, x,
                                    alpha, rhs));

  for (perflibs_int_t i = 0; i < n; ++i) {
    CHECK_SINGLECOMPLEX_NEAR(x[i], expected_one, 2e-5f);
  }

  CHECK_STATUS(perflibs_spmat_destroy(A));
  free(row_ptr);
  free(col_indx);
  free(vals);
  free(rhs);
  free(x);
  return EXIT_SUCCESS;
}

static int test_lower_triangular_chain_parallel_path() {
  const perflibs_int_t n = 1024;
  const perflibs_int_t nnz = 2 * n - 1;

  perflibs_int_t *row_ptr =
      (perflibs_int_t *)malloc(sizeof(perflibs_int_t) * (n + 1));
  perflibs_int_t *col_indx =
      (perflibs_int_t *)malloc(sizeof(perflibs_int_t) * nnz);
  double *vals = (double *)malloc(sizeof(double) * nnz);
  double *rhs = (double *)malloc(sizeof(double) * n);
  double *x = (double *)malloc(sizeof(double) * n);
  perflibs_spmat_t A = NULL;

  CHECK_TRUE(row_ptr && col_indx && vals && rhs && x,
             "allocation failure in lower-chain CSR SpSV OpenMP test");

  build_lower_triangular_chain(n, row_ptr, col_indx, vals, rhs);

  CHECK_STATUS(
      perflibs_spmat_create_csr_d(&A, n, n, row_ptr, col_indx, vals, 0));
  CHECK_STATUS(perflibs_spmat_hint(A, PERFLIBS_SPARSE_HINT_STRUCTURE,
                                   PERFLIBS_SPARSE_STRUCTURE_TRIANGULAR));
  CHECK_STATUS(perflibs_spmat_hint(A, PERFLIBS_SPARSE_HINT_SPSV_OPERATION,
                                   PERFLIBS_SPARSE_OPERATION_NOTRANS));
  CHECK_STATUS(perflibs_spmat_hint(A, PERFLIBS_SPARSE_HINT_SPSV_INVOCATIONS,
                                   PERFLIBS_SPARSE_INVOCATIONS_MANY));
  CHECK_STATUS(perflibs_spsv_optimize(A));

  for (perflibs_int_t i = 0; i < n; ++i) {
    x[i] = 0.0;
  }
  CHECK_STATUS(
      perflibs_spsv_exec_d(PERFLIBS_SPARSE_OPERATION_NOTRANS, A, x, 1.0, rhs));

  for (perflibs_int_t i = 0; i < n; ++i) {
    CHECK_DOUBLE_NEAR(x[i], 1.0, 1e-12);
  }

  CHECK_STATUS(perflibs_spmat_destroy(A));
  free(row_ptr);
  free(col_indx);
  free(vals);
  free(rhs);
  free(x);
  return EXIT_SUCCESS;
}

static int test_upper_triangular_chain_parallel_path() {
  const perflibs_int_t n = 1024;
  const perflibs_int_t nnz = 2 * n - 1;

  perflibs_int_t *row_ptr =
      (perflibs_int_t *)malloc(sizeof(perflibs_int_t) * (n + 1));
  perflibs_int_t *col_indx =
      (perflibs_int_t *)malloc(sizeof(perflibs_int_t) * nnz);
  double *vals = (double *)malloc(sizeof(double) * nnz);
  double *rhs = (double *)malloc(sizeof(double) * n);
  double *x = (double *)malloc(sizeof(double) * n);
  perflibs_spmat_t A = NULL;

  CHECK_TRUE(row_ptr && col_indx && vals && rhs && x,
             "allocation failure in upper-chain CSR SpSV OpenMP test");

  build_upper_triangular_chain(n, row_ptr, col_indx, vals, rhs);

  CHECK_STATUS(
      perflibs_spmat_create_csr_d(&A, n, n, row_ptr, col_indx, vals, 0));
  CHECK_STATUS(perflibs_spmat_hint(A, PERFLIBS_SPARSE_HINT_STRUCTURE,
                                   PERFLIBS_SPARSE_STRUCTURE_TRIANGULAR));
  CHECK_STATUS(perflibs_spmat_hint(A, PERFLIBS_SPARSE_HINT_SPSV_OPERATION,
                                   PERFLIBS_SPARSE_OPERATION_NOTRANS));
  CHECK_STATUS(perflibs_spmat_hint(A, PERFLIBS_SPARSE_HINT_SPSV_INVOCATIONS,
                                   PERFLIBS_SPARSE_INVOCATIONS_MANY));
  CHECK_STATUS(perflibs_spsv_optimize(A));

  for (perflibs_int_t i = 0; i < n; ++i) {
    x[i] = 0.0;
  }
  CHECK_STATUS(
      perflibs_spsv_exec_d(PERFLIBS_SPARSE_OPERATION_NOTRANS, A, x, 1.0, rhs));

  for (perflibs_int_t i = 0; i < n; ++i) {
    CHECK_DOUBLE_NEAR(x[i], 1.0, 1e-12);
  }

  CHECK_STATUS(perflibs_spmat_destroy(A));
  free(row_ptr);
  free(col_indx);
  free(vals);
  free(rhs);
  free(x);
  return EXIT_SUCCESS;
}

static int test_complex_conjtrans_chain_parallel_path() {
  const perflibs_int_t n = 768;
  const perflibs_int_t nnz = 2 * n - 1;
  const perflibs_singlecomplex_t alpha = TEST_C(1.0f, 0.0f);
  const perflibs_singlecomplex_t expected_one = TEST_C(1.0f, 0.0f);

  perflibs_int_t *row_ptr =
      (perflibs_int_t *)malloc(sizeof(perflibs_int_t) * (n + 1));
  perflibs_int_t *col_indx =
      (perflibs_int_t *)malloc(sizeof(perflibs_int_t) * nnz);
  perflibs_singlecomplex_t *vals = (perflibs_singlecomplex_t *)malloc(
      sizeof(perflibs_singlecomplex_t) * nnz);
  perflibs_singlecomplex_t *rhs =
      (perflibs_singlecomplex_t *)malloc(sizeof(perflibs_singlecomplex_t) * n);
  perflibs_singlecomplex_t *x =
      (perflibs_singlecomplex_t *)malloc(sizeof(perflibs_singlecomplex_t) * n);
  perflibs_spmat_t A = NULL;

  CHECK_TRUE(row_ptr && col_indx && vals && rhs && x,
             "allocation failure in complex lower-chain CSR SpSV OpenMP test");

  build_complex_lower_triangular_chain(n, row_ptr, col_indx, vals, rhs);

  CHECK_STATUS(
      perflibs_spmat_create_csr_c(&A, n, n, row_ptr, col_indx, vals, 0));
  CHECK_STATUS(perflibs_spmat_hint(A, PERFLIBS_SPARSE_HINT_STRUCTURE,
                                   PERFLIBS_SPARSE_STRUCTURE_TRIANGULAR));
  CHECK_STATUS(perflibs_spmat_hint(A, PERFLIBS_SPARSE_HINT_SPSV_OPERATION,
                                   PERFLIBS_SPARSE_OPERATION_CONJTRANS));
  CHECK_STATUS(perflibs_spmat_hint(A, PERFLIBS_SPARSE_HINT_SPSV_INVOCATIONS,
                                   PERFLIBS_SPARSE_INVOCATIONS_MANY));
  CHECK_STATUS(perflibs_spsv_optimize(A));

  for (perflibs_int_t i = 0; i < n; ++i) {
    x[i] = TEST_C(0.0f, 0.0f);
  }
  CHECK_STATUS(perflibs_spsv_exec_c(PERFLIBS_SPARSE_OPERATION_CONJTRANS, A, x,
                                    alpha, rhs));

  for (perflibs_int_t i = 0; i < n; ++i) {
    CHECK_SINGLECOMPLEX_NEAR(x[i], expected_one, 2e-5f);
  }

  CHECK_STATUS(perflibs_spmat_destroy(A));
  free(row_ptr);
  free(col_indx);
  free(vals);
  free(rhs);
  free(x);
  return EXIT_SUCCESS;
}

int main() {
  if (test_lower_triangular_parallel_path() != EXIT_SUCCESS) {
    return EXIT_FAILURE;
  }
  if (test_upper_triangular_parallel_path() != EXIT_SUCCESS) {
    return EXIT_FAILURE;
  }
  if (test_complex_conjtrans_parallel_path() != EXIT_SUCCESS) {
    return EXIT_FAILURE;
  }
  if (test_lower_triangular_chain_parallel_path() != EXIT_SUCCESS) {
    return EXIT_FAILURE;
  }
  if (test_upper_triangular_chain_parallel_path() != EXIT_SUCCESS) {
    return EXIT_FAILURE;
  }
  if (test_complex_conjtrans_chain_parallel_path() != EXIT_SUCCESS) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
