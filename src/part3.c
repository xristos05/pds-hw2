/* part3.c -- each distance once; the answers travel with the data.
 *
 * The same pairs as Part 2 (steps s = 0 .. S, S = floor(p/2), the same split
 * at s = p/2), but a block now travels as a PACKET: its points AND the lists
 * of its points, updated by every process it visits. A process keeps only its
 * own block and lists, and the packets passing through.
 *
 * The lists of a packet change while it is computed on, so they cannot leave
 * before the computation ends. To still hide them, a process computes against
 * the packet's points into a FRESH list (delta), while the packet's lists are
 * still on their way from the previous process; after computing, it waits for
 * them, merges delta in, and sends them on. They have a whole step to arrive.
 *
 *   step s at process r, holding the points of owner o = r+s:
 *     post: receive points of o+1 from r+1, send points of o to r-1
 *     compute: my block x points of o -> my lists, and delta
 *     lists of o: wait for them (from r+1, sent at its step s-1), merge delta,
 *       send them to r-1, or home to o after the last step
 *     post: receive the lists of o+1 from r+1, for the next step
 *
 * A packet leaves home with empty lists (its owner's updates stay at home),
 * so the lists that come home hold only what others found: merging them with
 * the ones at home counts every pair once.
 *
 * Memory: X, 2 travelling blocks, 2 travelling lists + delta, own lists, and
 * the lists coming home: all of size n/p.
 */
#include "knn.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { TAG_LISTS = 1 << 16, TAG_HOME = 1 << 17 };

void part3(MPI_Comm comm, int64_t n, int64_t d, const double *X, kbest *L, timing *t) {
  int rank, p;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &p);
  int to = (rank - 1 + p) % p, from = (rank + 1) % p;
  int S = p / 2, even = p % 2 == 0;

  int64_t m = block_size(n, rank, p), first = block_first(n, rank, p);
  int64_t mmax = (n + p - 1) / p;
  double *buf[2] = {malloc(sizeof(double) * mmax * d), malloc(sizeof(double) * mmax * d)};
  double *x2 = malloc(sizeof(double) * mmax), *y2 = malloc(sizeof(double) * mmax);
  kbest *lbuf[2] = {malloc(sizeof(kbest) * mmax), malloc(sizeof(kbest) * mmax)};
  kbest *delta = malloc(sizeof(kbest) * mmax), *home = malloc(sizeof(kbest) * mmax);
  if (!buf[0] || !buf[1] || !x2 || !y2 || !lbuf[0] || !lbuf[1] || !delta || !home) {
    fprintf(stderr, "part3: out of memory\n"); MPI_Abort(comm, 3);
  }
  MPI_Datatype point = point_type(d), KT = kbest_type();
  MPI_Request rl = MPI_REQUEST_NULL, sl = MPI_REQUEST_NULL, rhome = MPI_REQUEST_NULL;

  t->compute = t->comm = t->final = 0;
  lists_init(m, L);
  norms2(m, d, X, x2);

  /* my lists come home from the process that holds my block last */
  double t0 = MPI_Wtime();
  if (S > 0) MPI_Irecv(home, (int)m, KT, (rank - S + p) % p, TAG_HOME, comm, &rhome);
  t->comm += MPI_Wtime() - t0;

  const double *cur = X;
  for (int s = 0; s <= S; s++) {
    int owner = (rank + s) % p;
    int64_t mc = block_size(n, owner, p), of = block_first(n, owner, p);
    int64_t mnext = block_size(n, (owner + 1) % p, p);
    int more = s < S;
    MPI_Request rx[2] = {MPI_REQUEST_NULL, MPI_REQUEST_NULL};

    /* 1. post the points */
    double t0 = MPI_Wtime();
    if (more) {
      MPI_Irecv(buf[s % 2], (int)mnext, point, from, s, comm, &rx[0]);
      MPI_Isend(cur, (int)mc, point, to, s, comm, &rx[1]);
    }

    /* 2. compute: my lists directly, the packet's into delta */
    double t1 = MPI_Wtime();
    if (s == 0)
      knn_block(d, m, X, x2, first, L);
    else {
      norms2(mc, d, cur, y2);
      lists_init(mc, delta);
      if (even && s == S && rank < S)
        knn_pairs(d, m, X, x2, first, L, mc / 2, cur, y2, of, delta);
      else if (even && s == S) {
        int64_t h = m / 2;
        knn_pairs(d, m - h, X + h * d, x2 + h, first + h, L + h, mc, cur, y2, of, delta);
      } else
        knn_pairs(d, m, X, x2, first, L, mc, cur, y2, of, delta);
    }
    double t2 = MPI_Wtime();
    t->compute += t2 - t1;
    t->comm += t1 - t0;

    /* 3. the packet's lists: complete them, send them on */
    if (s >= 1) {
      kbest *pl = lbuf[s % 2];
      double a = MPI_Wtime();
      if (s >= 2) MPI_Wait(&rl, MPI_STATUS_IGNORE);   /* sent by r+1 one step ago */
      double b = MPI_Wtime();
      if (s >= 2) for (int64_t i = 0; i < mc; i++) kbest_merge(pl + i, delta + i);
      else memcpy(pl, delta, sizeof(kbest) * mc);    /* first stop: nothing before */
      double c = MPI_Wtime();
      MPI_Wait(&sl, MPI_STATUS_IGNORE);               /* lbuf[(s+1)%2] is free now */
      MPI_Isend(pl, (int)mc, KT, more ? to : owner, more ? TAG_LISTS + s : TAG_HOME,
                comm, &sl);
      if (more && s + 1 >= 2)
        MPI_Irecv(lbuf[(s + 1) % 2], (int)mnext, KT, from, TAG_LISTS + s, comm, &rl);
      double e = MPI_Wtime();
      t->comm += (b - a) + (e - c);
      t->compute += c - b;
    }

    /* 4. the points */
    double t3 = MPI_Wtime();
    MPI_Waitall(2, rx, MPI_STATUSES_IGNORE);
    t->comm += MPI_Wtime() - t3;
    cur = buf[s % 2];
  }

  /* my lists come home: nothing left to hide them behind */
  t0 = MPI_Wtime();
  MPI_Wait(&sl, MPI_STATUS_IGNORE);
  MPI_Wait(&rhome, MPI_STATUS_IGNORE);
  double t1 = MPI_Wtime();
  if (S > 0) for (int64_t i = 0; i < m; i++) kbest_merge(L + i, home + i);
  t->final = t1 - t0;
  t->comm += t1 - t0;
  t->compute += MPI_Wtime() - t1;

  free(buf[0]); free(buf[1]); free(x2); free(y2);
  free(lbuf[0]); free(lbuf[1]); free(delta); free(home);
}
