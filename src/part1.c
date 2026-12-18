/* part1.c -- all-kNN on a ring, with the communication behind the computation.
 *
 * Every process keeps its own block X and the k best of its own points.
 * The blocks travel: at step s a process holds the block of rank+s, computes
 * against it, and meanwhile sends it to rank-1 and receives the block of
 * rank+s+1 from rank+1. After p steps it has seen everyone.
 *
 * Memory: X, two travelling blocks (one in use, one arriving), and the lists.
 */
#include "knn.h"
#include <stdio.h>
#include <stdlib.h>

void part1(MPI_Comm comm, run_mode mode, int64_t n, int64_t d, int k,
           const double *X, double *D, int64_t *J, timing *t) {
  int rank, p;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &p);
  int to = (rank - 1 + p) % p, from = (rank + 1) % p;

  int64_t m = block_size(n, rank, p), first = block_first(n, rank, p);
  int64_t mmax = (n + p - 1) / p;             /* blocks differ by one point */
  double *buf[2] = {malloc(sizeof(double) * mmax * d), malloc(sizeof(double) * mmax * d)};
  double *x2 = malloc(sizeof(double) * mmax), *y2 = malloc(sizeof(double) * mmax);
  if (!buf[0] || !buf[1] || !x2 || !y2) {
    fprintf(stderr, "part1: out of memory\n"); MPI_Abort(comm, 3);
  }

  /* One point = one MPI element, so counts stay far below the int limit. */
  MPI_Datatype point;
  MPI_Type_contiguous((int)d, MPI_DOUBLE, &point);
  MPI_Type_commit(&point);

  t->compute = t->comm = 0;
  lists_init(m, k, D, J);
  norms2(m, d, X, x2);

  const double *cur = X;                      /* step 0: our own block, no copy */
  for (int s = 0; s < p; s++) {
    int owner = (rank + s) % p;               /* whose points are in cur */
    int64_t mc = block_size(n, owner, p);
    int more = s < p - 1;                     /* the last block goes nowhere */
    double *next = buf[s % 2];                /* never the buffer cur is in */
    MPI_Request req[2] = {MPI_REQUEST_NULL, MPI_REQUEST_NULL};

    /* 1. Post. cur is both sent and read by the kernel: allowed, as nobody
     *    writes to it until the send completes. */
    double t0 = MPI_Wtime();
    if (more && mode != MODE_BLOCKING) {
      MPI_Irecv(next, (int)block_size(n, (owner + 1) % p, p), point, from, s, comm, &req[0]);
      MPI_Isend(cur, (int)mc, point, to, s, comm, &req[1]);
    }

    /* 2. Compute, while the messages travel. */
    double t1 = MPI_Wtime();
    if (mode != MODE_COMM) {
      norms2(mc, d, cur, y2);
      knn_update(d, k, m, X, x2, first, mc, cur, y2, block_first(n, owner, p), D, J);
    }

    /* 3. Wait: the part of the communication that we did not hide. */
    double t2 = MPI_Wtime();
    if (more && mode == MODE_BLOCKING) {
      MPI_Irecv(next, (int)block_size(n, (owner + 1) % p, p), point, from, s, comm, &req[0]);
      MPI_Isend(cur, (int)mc, point, to, s, comm, &req[1]);
    }
    MPI_Waitall(2, req, MPI_STATUSES_IGNORE);
    double t3 = MPI_Wtime();

    t->compute += t2 - t1;
    t->comm += (t1 - t0) + (t3 - t2);
    cur = next;
  }

  MPI_Type_free(&point);
  free(buf[0]); free(buf[1]); free(x2); free(y2);
}
