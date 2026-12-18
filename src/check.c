/* check.c -- the reference: the definition of the problem, written as loops.
 * It shares no code with the kernel, so a bug there cannot hide here. */
#include "knn.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static double dist2(int64_t d, const double *a, const double *b) {
  double s = 0;
  for (int64_t t = 0; t < d; t++) s += (a[t] - b[t]) * (a[t] - b[t]);
  return s;
}

static int cmp(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

int64_t check_knn(MPI_Comm comm, int64_t n, int64_t d, int k,
                  const double *X, const double *D, const int64_t *J) {
  int rank, p;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &p);
  int64_t m = block_size(n, rank, p), first = block_first(n, rank, p);

  int *cnt = malloc(sizeof(int) * p), *off = malloc(sizeof(int) * p);
  double *all = malloc(sizeof(double) * n * d), *e = malloc(sizeof(double) * n);
  if (!cnt || !off || !all || !e) { fprintf(stderr, "check: out of memory\n"); MPI_Abort(comm, 3); }
  for (int r = 0; r < p; r++) {
    cnt[r] = (int)block_size(n, r, p);
    off[r] = (int)block_first(n, r, p);
  }
  MPI_Datatype point;
  MPI_Type_contiguous((int)d, MPI_DOUBLE, &point);
  MPI_Type_commit(&point);
  MPI_Allgatherv(X, (int)m, point, all, cnt, off, point, comm);
  MPI_Type_free(&point);

  int64_t bad = 0;
  for (int64_t i = 0; i < m; i++) {
    const double *x = X + i * d, *Di = D + i * k;
    const int64_t *Ji = J + i * k;
    for (int64_t j = 0; j < n; j++) e[j] = j == first + i ? INFINITY : dist2(d, x, all + j * d);

    /* each neighbor: a valid point, not itself, not twice, at that distance */
    int ok = 1;
    for (int j = 0; j < k && ok; j++) {
      if (Ji[j] < 0 || Ji[j] >= n || Ji[j] == first + i) { ok = 0; break; }
      for (int l = 0; l < j; l++) if (Ji[l] == Ji[j]) ok = 0;
      if (j && Di[j] < Di[j - 1]) ok = 0;
    }
    /* the right distances: any choice among equal ones is correct. The error
     * of the BLAS formula is relative to the norms, not to the distance. */
    double xx = dist2(d, x, all + (first + i) * d);  /* 0, unless points are misplaced */
    if (xx != 0) ok = 0;
    if (ok) {
      double norm = 0;
      for (int64_t t = 0; t < d; t++) norm += x[t] * x[t];
      double actual[k];
      for (int j = 0; j < k; j++) actual[j] = e[Ji[j]];
      qsort(e, n, sizeof(double), cmp);
      for (int j = 0; j < k; j++) {
        double tol = 1e-12 * (norm + e[j] + 1);
        if (fabs(Di[j] - e[j]) > tol || fabs(actual[j] - e[j]) > tol) ok = 0;
      }
    }
    if (!ok && bad++ == 0)
      fprintf(stderr, "check: rank %d: point %lld is wrong\n", rank, (long long)(first + i));
  }
  free(cnt); free(off); free(all); free(e);
  MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT64_T, MPI_SUM, comm);
  return bad;
}
