/* kernel.c -- blocks of points against blocks, with BLAS; the k-best lists. */
#include "knn.h"
#include <cblas.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* A tile of T x T distances (512 KB) stays in cache between the matrix
 * product that writes it and the scan that reads it. */
enum { T = 256 };

int64_t knn_evals = 0;   /* distances computed by this process */

void lists_init(int64_t m, kbest *L) {
  for (int64_t i = 0; i < m; i++)
    for (int t = 0; t < KN; t++) { L[i].d[t] = INFINITY; L[i].j[t] = -1; }
}

void norms2(int64_t m, int64_t d, const double *X, double *out) {
  for (int64_t i = 0; i < m; i++) out[i] = cblas_ddot(d, X + i * d, 1, X + i * d, 1);
}

/* (d1, j1) before (d2, j2)? Empty slots (INFINITY, -1) come last. */
static inline int better(double d1, int64_t j1, double d2, int64_t j2) {
  return d1 < d2 || (d1 == d2 && j1 < j2);
}

/* Put (v, idx) in its place; the caller checked it beats the last one. */
static inline void insert(kbest *L, double v, int64_t idx) {
  int t = KN - 1;
  while (t > 0 && better(v, idx, L->d[t - 1], L->j[t - 1])) {
    L->d[t] = L->d[t - 1]; L->j[t] = L->j[t - 1]; t--;
  }
  L->d[t] = v; L->j[t] = idx;
}

/* One tile: bx points of X against by points of Y. G: T*T, thr: T. */
static void tile(int64_t d,
                 int64_t bx, const double *X, const double *x2, int64_t xfirst, kbest *LX,
                 int64_t by, const double *Y, const double *y2, int64_t yfirst, kbest *LY,
                 double *G, double *thr) {
  /* G = -2 Y'X, by x bx, column-major: column i belongs to point x_i */
  cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, by, bx, d,
              -2.0, Y, d, X, d, 0.0, G, by);
  knn_evals += bx * by;
  if (LY) for (int64_t j = 0; j < by; j++) thr[j] = LY[j].d[KN - 1];

  for (int64_t i = 0; i < bx; i++) {
    const double *g = G + i * by;
    const double xx = x2[i];
    kbest *L = LX + i;
    const int64_t self = xfirst + i;   /* global index of x_i */
    double tx = L->d[KN - 1];           /* the distance to beat, for x_i */

    for (int64_t j = 0; j < by; j++) {
      double v = g[j] + xx + y2[j];
      if (v < 0) v = 0;                /* rounding, for nearly equal points */
      const int64_t idx = yfirst + j;
      /* <= then better(): ties broken by index, the same everywhere */
      if (v <= tx && idx != self && better(v, idx, L->d[KN - 1], L->j[KN - 1])) {
        insert(L, v, idx); tx = L->d[KN - 1];
      }
      /* the same distance, for y_j: the symmetry of Parts 2 and 3 */
      if (LY && v <= thr[j] && better(v, self, LY[j].d[KN - 1], LY[j].j[KN - 1])) {
        insert(LY + j, v, self); thr[j] = LY[j].d[KN - 1];
      }
    }
  }
}

static double *scratch(double **thr) {
  double *G = malloc(sizeof(double) * (T * T + T));
  if (!G) { fprintf(stderr, "kernel: out of memory\n"); MPI_Abort(MPI_COMM_WORLD, 3); }
  *thr = G + T * T;
  return G;
}

void knn_pairs(int64_t d,
               int64_t mx, const double *X, const double *x2, int64_t xfirst, kbest *LX,
               int64_t my, const double *Y, const double *y2, int64_t yfirst, kbest *LY) {
  double *thr, *G = scratch(&thr);
  for (int64_t ys = 0; ys < my; ys += T) {
    int64_t by = my - ys < T ? my - ys : T;
    for (int64_t xs = 0; xs < mx; xs += T) {
      int64_t bx = mx - xs < T ? mx - xs : T;
      tile(d, bx, X + xs * d, x2 + xs, xfirst + xs, LX + xs,
           by, Y + ys * d, y2 + ys, yfirst + ys, LY ? LY + ys : NULL, G, thr);
    }
  }
  free(G);
}

/* Tiles on and above the diagonal only. A diagonal tile is computed whole,
 * one-sided: (i, j) and (j, i) are both in it, each for one list. */
void knn_block(int64_t d, int64_t m, const double *X, const double *x2, int64_t first,
               kbest *L) {
  double *thr, *G = scratch(&thr);
  for (int64_t ys = 0; ys < m; ys += T) {
    int64_t by = m - ys < T ? m - ys : T;
    for (int64_t xs = 0; xs <= ys; xs += T) {
      int64_t bx = m - xs < T ? m - xs : T;
      tile(d, bx, X + xs * d, x2 + xs, first + xs, L + xs,
           by, X + ys * d, x2 + ys, first + ys, xs == ys ? NULL : L + ys, G, thr);
    }
  }
  free(G);
}

void kbest_merge(kbest *a, const kbest *b) {
  kbest r;
  int i = 0, j = 0, t = 0;
  while (t < KN) {
    double dv; int64_t jv;
    if (i >= KN && j >= KN) { dv = INFINITY; jv = -1; }
    else if (j >= KN || (i < KN && !better(b->d[j], b->j[j], a->d[i], a->j[i]))) {
      dv = a->d[i]; jv = a->j[i]; i++;
    } else { dv = b->d[j]; jv = b->j[j]; j++; }
    /* the same neighbor in both: adjacent, since its distance is equal */
    if (jv >= 0 && t > 0 && r.j[t - 1] == jv) continue;
    r.d[t] = dv; r.j[t] = jv; t++;
  }
  *a = r;
}

static void merge_op(void *in, void *inout, int *len, MPI_Datatype *type) {
  (void)type;
  kbest *a = inout; const kbest *b = in;
  for (int t = 0; t < *len; t++) kbest_merge(a + t, b + t);
}

MPI_Datatype kbest_type(void) {
  static MPI_Datatype type = MPI_DATATYPE_NULL;
  if (type == MPI_DATATYPE_NULL) {   /* all nodes alike: bytes will do */
    MPI_Type_contiguous((int)sizeof(kbest), MPI_BYTE, &type);
    MPI_Type_commit(&type);
  }
  return type;
}

MPI_Op kbest_op(void) {
  static MPI_Op op = MPI_OP_NULL;
  if (op == MPI_OP_NULL) MPI_Op_create(merge_op, 1 /* commutative */, &op);
  return op;
}

MPI_Datatype point_type(int64_t d) {
  static MPI_Datatype type = MPI_DATATYPE_NULL;
  if (type == MPI_DATATYPE_NULL) {
    MPI_Type_contiguous((int)d, MPI_DOUBLE, &type);
    MPI_Type_commit(&type);
  }
  return type;
}
