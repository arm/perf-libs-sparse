/*
 * SPDX-FileCopyrightText: <text>Copyright 2026 Arm Limited and/or its
 * affiliates <open-source-office@arm.com></text>
 *
 * SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception
 */

/*
 * Build with an installed perf-libs-sparse (adjust paths and libraries):
 *   gcc -O3 -std=c99 -fopenmp -I<install_dir>/include/plsparse_lp64 \
 *       pl_bench_sptrsv.c <install_dir>/lib/libplsparse_lp64_mp.a \
 *       $ARMPL_DIR/lib/libarmpl_mp.a -lstdc++ -lm -o pl_bench_spsv
 * ArmPL supplies the CBLAS dependency of perf-libs-sparse.
 *
 * Run as: ./pl_bench_spsv matrix.mtx lower|upper
 *             [notrans|trans|conjtrans] [iters]
 * The default operation is notrans; the operation may be omitted when
 * specifying only an iteration count.
 * The selected triangle is taken from a general Matrix Market matrix. For
 * symmetric or hermitian storage, entries in the stored half are reflected
 * into the requested triangle. The selected triangle needs an explicit,
 * nonzero diagonal. The first solve and its residual check are untimed.
 */

#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <time.h>
#endif

#include "perflibs_sparse.h"

struct entry {
  perflibs_int_t r, c;
  double v;
};

struct csr_matrix {
  perflibs_int_t n;
  size_t nnz;
  perflibs_int_t *row_ptr, *col_indx;
  double *vals;
};

static void require(int ok, const char *msg) {
  if (!ok) {
    fprintf(stderr, "error: %s\n", msg);
    exit(EXIT_FAILURE);
  }
}

static void check(perflibs_status_t status, const char *msg) {
  if (status != PERFLIBS_STATUS_SUCCESS) {
    fprintf(stderr, "error: %s (status %d)\n", msg, (int)status);
    exit(EXIT_FAILURE);
  }
}

static double now_seconds(void) {
#ifdef _WIN32
  static LARGE_INTEGER freq;
  LARGE_INTEGER counter;
  if (freq.QuadPart == 0)
    require(QueryPerformanceFrequency(&freq) != 0 && freq.QuadPart > 0,
            "QueryPerformanceFrequency failed");
  require(QueryPerformanceCounter(&counter) != 0,
          "QueryPerformanceCounter failed");
  return (double)counter.QuadPart / (double)freq.QuadPart;
#else
  struct timespec t;
  require(clock_gettime(CLOCK_MONOTONIC, &t) == 0, "clock_gettime failed");
  return (double)t.tv_sec + 1.0e-9 * (double)t.tv_nsec;
#endif
}

static int cmp_entry(const void *pa, const void *pb) {
  const struct entry *a = pa, *b = pb;
  if (a->r != b->r)
    return a->r < b->r ? -1 : 1;
  return a->c == b->c ? 0 : (a->c < b->c ? -1 : 1);
}

static perflibs_int_t max_index(void) {
  return sizeof(perflibs_int_t) == sizeof(int64_t) ? INT64_MAX : INT32_MAX;
}

static void read_matrix_market_csr(const char *path, int upper,
                                   struct csr_matrix *csr) {
  FILE *f = fopen(path, "r");
  char line[512], field[64], symmetry[64];
  long long m, n, file_nnz;
  struct entry *entries;
  size_t used = 0, unique = 0, cap;
  int symmetric;

  require(f != NULL, "failed to open .mtx file");
  require(fgets(line, sizeof(line), f) != NULL,
          "failed to read Matrix Market header");
  require(sscanf(line, "%%%%MatrixMarket matrix coordinate %63s %63s", field,
                 symmetry) == 2,
          "expected Matrix Market coordinate file");
  require(!strcmp(field, "real") || !strcmp(field, "integer") ||
              !strcmp(field, "pattern"),
          "expected a real, integer, or pattern Matrix Market file");
  require(!strcmp(symmetry, "general") || !strcmp(symmetry, "symmetric") ||
              !strcmp(symmetry, "hermitian"),
          "expected general, symmetric, or hermitian storage");
  symmetric = strcmp(symmetry, "general") != 0;

  do {
    require(fgets(line, sizeof(line), f) != NULL, "missing size line");
  } while (line[0] == '%');
  require(sscanf(line, "%lld %lld %lld", &m, &n, &file_nnz) == 3,
          "bad size line");
  require(m > 0 && n == m && m < (long long)max_index(),
          "matrix must be square and fit the index type");
  require(file_nnz > 0 &&
              (unsigned long long)file_nnz <= SIZE_MAX / sizeof(*entries),
          "invalid or oversized entry count");

  csr->n = (perflibs_int_t)n;
  cap = (size_t)file_nnz;
  entries = malloc(cap * sizeof(*entries));
  require(entries != NULL, "entry allocation failed");

  for (long long k = 0; k < file_nnz; ++k) {
    long long r, c;
    double v = 1.0;
    if (!strcmp(field, "pattern"))
      require(fscanf(f, "%lld %lld", &r, &c) == 2, "bad pattern entry");
    else
      require(fscanf(f, "%lld %lld %lf", &r, &c, &v) == 3, "bad numeric entry");
    require(r >= 1 && r <= n && c >= 1 && c <= n && isfinite(v),
            "invalid entry index or value");
    --r;
    --c;
    if (symmetric && r != c && (upper ? r > c : r < c)) {
      long long tmp = r;
      r = c;
      c = tmp;
    } else if (!symmetric && (upper ? r > c : r < c)) {
      continue;
    }
    entries[used].r = (perflibs_int_t)r;
    entries[used].c = (perflibs_int_t)c;
    entries[used].v = v;
    ++used;
  }
  fclose(f);

  qsort(entries, used, sizeof(*entries), cmp_entry);
  /* Coordinate files may repeat an entry; combine it before building CSR. */
  for (size_t k = 0; k < used; ++k) {
    if (unique && entries[unique - 1].r == entries[k].r &&
        entries[unique - 1].c == entries[k].c) {
      entries[unique - 1].v += entries[k].v;
      require(isfinite(entries[unique - 1].v), "entry sum is not finite");
    } else {
      entries[unique++] = entries[k];
    }
  }
  require(unique > 0 && unique <= (size_t)max_index(),
          "selected triangle has no entries or exceeds index range");

  csr->row_ptr = calloc((size_t)n + 1, sizeof(*csr->row_ptr));
  csr->col_indx = malloc(unique * sizeof(*csr->col_indx));
  csr->vals = malloc(unique * sizeof(*csr->vals));
  require(csr->row_ptr && csr->col_indx && csr->vals, "CSR allocation failed");
  for (size_t k = 0; k < unique; ++k)
    ++csr->row_ptr[entries[k].r + 1];
  for (size_t i = 1; i <= (size_t)n; ++i)
    csr->row_ptr[i] += csr->row_ptr[i - 1];
  for (size_t k = 0; k < unique; ++k) {
    csr->col_indx[k] = entries[k].c;
    csr->vals[k] = entries[k].v;
  }
  csr->nnz = unique;
  free(entries);

  for (perflibs_int_t i = 0; i < csr->n; ++i) {
    int has_diag = 0;
    for (perflibs_int_t p = csr->row_ptr[i]; p < csr->row_ptr[i + 1]; ++p)
      if (csr->col_indx[p] == i && csr->vals[p] != 0.0)
        has_diag = 1;
    require(has_diag, "selected triangle needs an explicit nonzero diagonal");
  }
}

static void report_residual(const struct csr_matrix *csr, const double *x,
                            const double *y,
                            enum perflibs_sparse_hint_value operation) {
  double a_inf = 0.0, x_inf = 0.0, y_inf = 0.0, r_inf = 0.0;
  double *ax = calloc((size_t)csr->n, sizeof(*ax));
  double *row_sums = calloc((size_t)csr->n, sizeof(*row_sums));
  const int transpose = operation != PERFLIBS_SPARSE_OPERATION_NOTRANS;
  require(ax && row_sums, "residual allocation failed");

  /* For real values, conjugate transpose is the same as transpose. */
  for (perflibs_int_t i = 0; i < csr->n; ++i)
    require(isfinite(x[i]), "solve produced a nonfinite result");
  for (perflibs_int_t i = 0; i < csr->n; ++i) {
    for (perflibs_int_t p = csr->row_ptr[i]; p < csr->row_ptr[i + 1]; ++p) {
      const perflibs_int_t j = csr->col_indx[p];
      const perflibs_int_t dest = transpose ? j : i;
      row_sums[dest] += fabs(csr->vals[p]);
      ax[dest] += csr->vals[p] * x[transpose ? i : j];
    }
  }
  for (perflibs_int_t i = 0; i < csr->n; ++i) {
    require(isfinite(row_sums[i]) && isfinite(ax[i]),
            "residual calculation produced a nonfinite result");
    if (row_sums[i] > a_inf)
      a_inf = row_sums[i];
    if (fabs(x[i]) > x_inf)
      x_inf = fabs(x[i]);
    if (fabs(y[i]) > y_inf)
      y_inf = fabs(y[i]);
    if (fabs(ax[i] - y[i]) > r_inf)
      r_inf = fabs(ax[i] - y[i]);
  }
  {
    const double denominator = a_inf * x_inf + y_inf;
    require(isfinite(denominator),
            "residual normalization denominator is not finite");
    const double relative = r_inf / denominator;
    const double tolerance = fmax(1e-10, 100.0 * DBL_EPSILON * (double)csr->n);
    require(isfinite(relative), "relative residual is not finite");
    printf("residual_abs_inf=%.3e residual_rel_inf=%.3e\n", r_inf, relative);
    fflush(stdout);
    require(relative <= tolerance, "relative residual exceeds tolerance");
  }
  free(row_sums);
  free(ax);
}

int main(int argc, char **argv) {
  struct csr_matrix csr = {0, 0, NULL, NULL, NULL};
  perflibs_spmat_t A = NULL;
  enum perflibs_sparse_hint_value operation = PERFLIBS_SPARSE_OPERATION_NOTRANS;
  const char *operation_name = "notrans";
  double *x, *y, t0, elapsed;
  int upper, iters = 10;
  int iters_arg = 3;

  require(argc >= 3 && argc <= 5, "usage: pl_bench_spsv matrix.mtx lower|upper "
                                  "[notrans|trans|conjtrans] [iters]");
  require(!strcmp(argv[2], "lower") || !strcmp(argv[2], "upper"),
          "triangle must be 'lower' or 'upper'");
  upper = !strcmp(argv[2], "upper");
  if (argc >= 4 && !strcmp(argv[3], "notrans")) {
    iters_arg = 4;
  } else if (argc >= 4 && !strcmp(argv[3], "trans")) {
    operation = PERFLIBS_SPARSE_OPERATION_TRANS;
    operation_name = "trans";
    iters_arg = 4;
  } else if (argc >= 4 && !strcmp(argv[3], "conjtrans")) {
    operation = PERFLIBS_SPARSE_OPERATION_CONJTRANS;
    operation_name = "conjtrans";
    iters_arg = 4;
  }
  require(argc <= iters_arg + 1,
          "operation must be notrans, trans, or conjtrans");
  if (argc == iters_arg + 1) {
    char *end;
    long value;
    errno = 0;
    value = strtol(argv[iters_arg], &end, 10);
    require(errno == 0 && end != argv[iters_arg] && *end == '\0' && value > 0 &&
                value <= INT_MAX,
            "iters must be a positive integer");
    iters = (int)value;
  }

  read_matrix_market_csr(argv[1], upper, &csr);
  require((size_t)csr.n <= SIZE_MAX / sizeof(double), "vector is too large");
  x = malloc((size_t)csr.n * sizeof(*x));
  y = malloc((size_t)csr.n * sizeof(*y));
  require(x && y, "vector allocation failed");
  srand(1);
  for (perflibs_int_t i = 0; i < csr.n; ++i)
    y[i] = 2.0 * rand() / (double)RAND_MAX - 1.0;

  check(perflibs_spmat_create_csr_d(&A, csr.n, csr.n, csr.row_ptr, csr.col_indx,
                                    csr.vals, 0),
        "create A failed");
  check(perflibs_spmat_hint(A, PERFLIBS_SPARSE_HINT_SPSV_OPERATION, operation),
        "set SpSV operation hint failed");
  check(perflibs_spmat_hint(A, PERFLIBS_SPARSE_HINT_SPSV_PACKING,
                           PERFLIBS_SPARSE_SPSV_PACKING_SOLVE_ORDER),
        "set SpSV packing hint failed");
  check(perflibs_spsv_optimize(A), "optimize failed");

  check(perflibs_spsv_exec_d(operation, A, x, 1.0, y), "first solve failed");
  report_residual(&csr, x, y, operation);

  t0 = now_seconds();
  for (int i = 0; i < iters; ++i)
    check(perflibs_spsv_exec_d(operation, A, x, 1.0, y), "timed solve failed");
  elapsed = now_seconds() - t0;

  printf("A: %lld x %lld nnz=%zu triangular=%s operation=%s\n",
         (long long)csr.n, (long long)csr.n, csr.nnz, upper ? "upper" : "lower",
         operation_name);
  printf("iters=%d total_s=%.9f avg_s=%.9f\n", iters, elapsed, elapsed / iters);

  check(perflibs_spmat_destroy(A), "destroy A failed");
  free(y);
  free(x);
  free(csr.vals);
  free(csr.col_indx);
  free(csr.row_ptr);
  return 0;
}
