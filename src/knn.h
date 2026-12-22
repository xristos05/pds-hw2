/* knn.h -- shared declarations for Homework 2.
 *
 * Points are contiguous: point i of a block is X[i*d .. i*d+d-1].
 * The k best of a point are one kbest: SQUARED distances d[], increasing,
 * and global 0-based indices j[]. An empty slot is (INFINITY, -1).
 * Order: by distance, then by index, so that merging is deterministic.
 */
#ifndef HW2_KNN_H
#define HW2_KNN_H
#include <stdint.h>
#include <mpi.h>

#define KN 10
typedef struct { double d[KN]; int64_t j[KN]; } kbest;

/* Block of rank r out of p: the same split as read_share in the starter. */
static inline int64_t block_first(int64_t n, int r, int p) { return n * r / p; }
static inline int64_t block_size(int64_t n, int r, int p) {
  return block_first(n, r + 1, p) - block_first(n, r, p);
}

/* ---- kernel.c ---- */
extern int64_t knn_evals;   /* distances computed by this process */
void lists_init(int64_t m, kbest *L);
void norms2(int64_t m, int64_t d, const double *X, double *out);

/* All pairs (x in X, y in Y), each distance computed once: updates LX[x]
 * with y, and, unless LY is NULL, LY[y] with x. X and Y must not overlap. */
void knn_pairs(int64_t d,
               int64_t mx, const double *X, const double *x2, int64_t xfirst, kbest *LX,
               int64_t my, const double *Y, const double *y2, int64_t yfirst, kbest *LY);

/* All pairs inside one block, each distance computed once. */
void knn_block(int64_t d, int64_t m, const double *X, const double *x2, int64_t first,
               kbest *L);

/* a = the KN best of a and b. */
void kbest_merge(kbest *a, const kbest *b);

/* one kbest as an MPI type, the merge as an MPI operation, one point as an
 * MPI type (each created once) */
MPI_Datatype kbest_type(void);
MPI_Op kbest_op(void);
MPI_Datatype point_type(int64_t d);

/* ---- part1.c, part2.c, part3.c ---- */
typedef enum {
  MODE_OVERLAP,   /* post, compute, wait: communication hidden (the real one) */
  MODE_BLOCKING,  /* compute, then communicate: nothing hidden (part 1 only) */
  MODE_COMM       /* communicate only: no computation, no answer (part 1 only) */
} run_mode;

typedef struct {
  double compute;  /* inside the kernel (and merges) */
  double comm;     /* inside MPI: posting + waiting = what is NOT hidden */
  double final;    /* of comm: the end, which cannot be hidden
                      (part 2: the reduction; part 3: the lists coming home) */
} timing;

/* Each leaves in L (m entries) the answers of this process's own points. */
void part1(MPI_Comm comm, run_mode mode, int64_t n, int64_t d, const double *X,
           kbest *L, timing *t);
void part2(MPI_Comm comm, int64_t n, int64_t d, const double *X, kbest *L, timing *t);
void part3(MPI_Comm comm, int64_t n, int64_t d, const double *X, kbest *L, timing *t);

/* ---- check.c ---- */
/* Compare with a plain double loop. Gathers ALL points: small n only.
 * Returns the number of wrong points, over all processes. */
int64_t check_knn(MPI_Comm comm, int64_t n, int64_t d, const double *X, const kbest *L);
#endif
