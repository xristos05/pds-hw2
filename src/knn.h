/* knn.h -- shared declarations for Homework 2.
 *
 * Points are contiguous: point i of a block is X[i*d .. i*d+d-1].
 * The k best of point i are D[i*k .. i*k+k-1] (SQUARED distances, increasing)
 * and J[i*k .. i*k+k-1] (global 0-based indices). An empty slot is (INFINITY, -1).
 */
#ifndef HW2_KNN_H
#define HW2_KNN_H
#include <stdint.h>
#include <mpi.h>

/* Block of rank r out of p: the same split as read_share in the starter. */
static inline int64_t block_first(int64_t n, int r, int p) { return n * r / p; }
static inline int64_t block_size(int64_t n, int r, int p) {
  return block_first(n, r + 1, p) - block_first(n, r, p);
}

/* ---- kernel.c ---- */
void lists_init(int64_t m, int k, double *D, int64_t *J);
void norms2(int64_t m, int64_t d, const double *X, double *out);

/* Update the k best of the mx points X with the my candidates Y.
 * xfirst, yfirst: global index of the first point of each block. */
void knn_update(int64_t d, int k,
                int64_t mx, const double *X, const double *x2, int64_t xfirst,
                int64_t my, const double *Y, const double *y2, int64_t yfirst,
                double *D, int64_t *J);

/* ---- part1.c ---- */
typedef enum {
  MODE_OVERLAP,   /* post, compute, wait: communication hidden (the real one) */
  MODE_BLOCKING,  /* compute, then communicate: nothing hidden (the baseline) */
  MODE_COMM       /* communicate only: no computation, no valid answer */
} run_mode;

typedef struct {
  double compute;  /* inside the kernel */
  double comm;     /* inside MPI: posting + waiting, i.e. what is NOT hidden */
} timing;

void part1(MPI_Comm comm, run_mode mode, int64_t n, int64_t d, int k,
           const double *X, double *D, int64_t *J, timing *t);

/* ---- check.c ---- */
/* Compare with a plain double loop. Gathers ALL points: small n only.
 * Returns the number of wrong points, over all processes. */
int64_t check_knn(MPI_Comm comm, int64_t n, int64_t d, int k,
                  const double *X, const double *D, const int64_t *J);
#endif
