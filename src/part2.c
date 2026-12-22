/* part2.c -- each distance once; every process keeps lists for all n points.
 *
 * The blocks travel as in Part 1, but only half way round: at step s
 * (s = 0 .. S, S = floor(p/2)) process r computes the pairs of its block with
 * the block of r+s, ONCE, and updates the lists of both blocks, in its own
 * copy of all n lists. Pair {r, r+s} is then never computed again: process
 * r+s meets block r only at step p-s > S.
 *
 * Even p: at s = p/2, processes r and r+p/2 hold each other's blocks. Each
 * computes half of the pairs: the lower one, its block against the FIRST half
 * of the other; the upper one, the SECOND half of its own block against all
 * of the other. Together: every pair once.
 *
 * At the end, MPI_Reduce_scatter with our merge leaves each process with the
 * final answers of its own points. It cannot be hidden: there is nothing left
 * to compute.
 *
 * Memory: Part 1's, plus n lists (160 bytes each) and the reduction's buffers.
 */
#include "knn.h"
#include <stdio.h>
#include <stdlib.h>

void part2(MPI_Comm comm, int64_t n, int64_t d, const double *X, kbest *L, timing *t) {
  int rank, p;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &p);
  int to = (rank - 1 + p) % p, from = (rank + 1) % p;
  int S = p / 2, even = p % 2 == 0;

  int64_t m = block_size(n, rank, p), first = block_first(n, rank, p);
  int64_t mmax = (n + p - 1) / p;
  double *buf[2] = {malloc(sizeof(double) * mmax * d), malloc(sizeof(double) * mmax * d)};
  double *x2 = malloc(sizeof(double) * mmax), *y2 = malloc(sizeof(double) * mmax);
  kbest *all = malloc(sizeof(kbest) * n);
  int *counts = malloc(sizeof(int) * p);
  if (!buf[0] || !buf[1] || !x2 || !y2 || !all || !counts) {
    fprintf(stderr, "part2: out of memory\n"); MPI_Abort(comm, 3);
  }
  MPI_Datatype point = point_type(d);

  t->compute = t->comm = t->final = 0;
  lists_init(n, all);
  norms2(m, d, X, x2);

  const double *cur = X;
  for (int s = 0; s <= S; s++) {
    int owner = (rank + s) % p;
    int64_t mc = block_size(n, owner, p), of = block_first(n, owner, p);
    int more = s < S;
    double *next = buf[s % 2];
    MPI_Request req[2] = {MPI_REQUEST_NULL, MPI_REQUEST_NULL};

    double t0 = MPI_Wtime();
    if (more) {
      MPI_Irecv(next, (int)block_size(n, (owner + 1) % p, p), point, from, s, comm, &req[0]);
      MPI_Isend(cur, (int)mc, point, to, s, comm, &req[1]);
    }

    double t1 = MPI_Wtime();
    if (s == 0)
      knn_block(d, m, X, x2, first, all + first);
    else {
      norms2(mc, d, cur, y2);
      if (even && s == S && rank < S)          /* all of mine x first half of theirs */
        knn_pairs(d, m, X, x2, first, all + first, mc / 2, cur, y2, of, all + of);
      else if (even && s == S) {               /* second half of mine x all of theirs */
        int64_t h = m / 2;
        knn_pairs(d, m - h, X + h * d, x2 + h, first + h, all + first + h,
                  mc, cur, y2, of, all + of);
      } else
        knn_pairs(d, m, X, x2, first, all + first, mc, cur, y2, of, all + of);
    }

    double t2 = MPI_Wtime();
    MPI_Waitall(2, req, MPI_STATUSES_IGNORE);
    double t3 = MPI_Wtime();
    t->compute += t2 - t1;
    t->comm += (t1 - t0) + (t3 - t2);
    cur = next;
  }

  /* everyone's partial lists -> the final lists of my own points */
  double t0 = MPI_Wtime();
  for (int r = 0; r < p; r++) counts[r] = (int)block_size(n, r, p);
  MPI_Reduce_scatter(all, L, counts, kbest_type(), kbest_op(), comm);
  t->final = MPI_Wtime() - t0;
  t->comm += t->final;

  free(buf[0]); free(buf[1]); free(x2); free(y2); free(all); free(counts);
}
