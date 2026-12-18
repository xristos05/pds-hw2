/* kernel.c -- one block of points against another, with BLAS. No MPI here. */
#include "knn.h"
#include <cblas.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* Tile sizes: a tile of BX x BY distances (1 MB) should stay in cache
 * between the matrix product that writes it and the scan that reads it. */
enum { BX = 256, BY = 512 };

void lists_init(int64_t m, int k, double *D, int64_t *J) {
  for (int64_t t = 0; t < m * k; t++) { D[t] = INFINITY; J[t] = -1; }
}

void norms2(int64_t m, int64_t d, const double *X, double *out) {
  for (int64_t i = 0; i < m; i++) out[i] = cblas_ddot(d, X + i * d, 1, X + i * d, 1);
}

/* Insert (dist, idx) in a sorted list; the caller checked dist < D[k-1]. */
static inline void insert(int k, double *D, int64_t *J, double dist, int64_t idx) {
  int j = k - 1;
  while (j > 0 && D[j - 1] > dist) { D[j] = D[j - 1]; J[j] = J[j - 1]; j--; }
  D[j] = dist; J[j] = idx;
}

void knn_update(int64_t d, int k,
                int64_t mx, const double *X, const double *x2, int64_t xfirst,
                int64_t my, const double *Y, const double *y2, int64_t yfirst,
                double *D, int64_t *J) {
  double *G = malloc(sizeof(double) * BX * BY);
  if (!G) { fprintf(stderr, "knn_update: out of memory\n"); MPI_Abort(MPI_COMM_WORLD, 3); }

  for (int64_t ys = 0; ys < my; ys += BY) {
    int64_t by = my - ys < BY ? my - ys : BY;
    for (int64_t xs = 0; xs < mx; xs += BX) {
      int64_t bx = mx - xs < BX ? mx - xs : BX;

      /* G = -2 Y' X, by x bx, column-major: column i belongs to point x_i */
      cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, by, bx, d,
                  -2.0, Y + ys * d, d, X + xs * d, d, 0.0, G, by);

      for (int64_t i = 0; i < bx; i++) {
        double *g = G + i * by;
        double xx = x2[xs + i];
        double *Di = D + (xs + i) * k;
        int64_t *Ji = J + (xs + i) * k;
        int64_t self = xfirst + xs + i;       /* global index of this point */

        for (int64_t j = 0; j < by; j++) g[j] += xx + y2[ys + j];

        for (int64_t j = 0; j < by; j++) {
          if (g[j] >= Di[k - 1]) continue;    /* the common case, by far */
          int64_t idx = yfirst + ys + j;
          if (idx == self) continue;          /* by index: duplicates are neighbors */
          insert(k, Di, Ji, g[j] > 0 ? g[j] : 0, idx);  /* rounding can give < 0 */
        }
      }
    }
  }
  free(G);
}
