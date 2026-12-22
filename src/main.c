/* main.c -- read the data, run one part once, report, write the output.
 *
 *   mpiexec -n 4 ./knn personal 1 -n 4000 --check       on your machine
 *   srun ./knn sift1m 1 -o $SCRATCH/knn-sift1m.mat      on Aristotle
 */
#include "../starter/knnio.h"
#include "knn.h"
#include <cblas.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define AEM 11373
#define DATA_DIR "/mnt/apps/share/pds-data/"

static void die(int rank, const char *msg) {
  if (!rank) fprintf(stderr,
      "%s\nusage: knn personal|mnist|sift1m|gist1m|file.mat PART [options]\n"
      "  -n N                            personal only: use the first N points\n"
      "  --mode overlap|blocking|comm    part 1 only; default: overlap\n"
      "  --check                         compare with a double loop (n <= 20000)\n"
      "  -o file.mat                     write idx and dist\n", msg);
  MPI_Barrier(MPI_COMM_WORLD);
  MPI_Abort(MPI_COMM_WORLD, 1);
}

/* Peak memory of this process so far, in MB (Linux). */
static double peak_mb(void) {
  char line[256]; double kb = 0;
  FILE *f = fopen("/proc/self/status", "r");
  if (!f) return 0;
  while (fgets(line, sizeof line, f)) if (sscanf(line, "VmHWM: %lf", &kb) == 1) break;
  fclose(f);
  return kb / 1024;
}

/* Process 0 gathers the answers of all n points and writes the file. */
static int gather_and_write(const char *file, int64_t n, int rank, int p, const kbest *L) {
  int64_t m = block_size(n, rank, p);
  double *D = malloc(sizeof(double) * m * KN);
  int64_t *J = malloc(sizeof(int64_t) * m * KN);
  if (!D || !J) { fprintf(stderr, "output: out of memory\n"); MPI_Abort(MPI_COMM_WORLD, 3); }
  for (int64_t i = 0; i < m; i++)
    for (int t = 0; t < KN; t++) {
      D[i * KN + t] = sqrt(L[i].d[t]);         /* only the output needs the root */
      J[i * KN + t] = L[i].j[t];
    }
  int *cnt = malloc(sizeof(int) * p), *off = malloc(sizeof(int) * p);
  for (int r = 0; r < p; r++) {
    cnt[r] = (int)(block_size(n, r, p) * KN);
    off[r] = (int)(block_first(n, r, p) * KN);
  }
  double *Da = NULL; int64_t *Ja = NULL;
  if (!rank) {
    Da = malloc(sizeof(double) * n * KN); Ja = malloc(sizeof(int64_t) * n * KN);
    if (!Da || !Ja) { fprintf(stderr, "output: out of memory\n"); MPI_Abort(MPI_COMM_WORLD, 3); }
  }
  MPI_Gatherv(D, (int)(m * KN), MPI_DOUBLE, Da, cnt, off, MPI_DOUBLE, 0, MPI_COMM_WORLD);
  MPI_Gatherv(J, (int)(m * KN), MPI_INT64_T, Ja, cnt, off, MPI_INT64_T, 0, MPI_COMM_WORLD);
  int err = 0;
  if (!rank) err = write_knn(file, n, KN, Ja, Da);
  free(Da); free(Ja); free(cnt); free(off); free(D); free(J);
  return err;
}

int main(int argc, char **argv) {
  int provided, rank, p;       /* MPI's progress thread needs THREAD_MULTIPLE */
  MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &p);
  openblas_set_num_threads(1); /* one process per core: BLAS must not add more */

  /* A launcher that does not match the MPI library starts p copies of a
   * 1-process program: right answers, but nothing parallel. Refuse to run. */
  const char *launched = getenv("SLURM_STEP_NUM_TASKS");
  if (!launched) launched = getenv("OMPI_COMM_WORLD_SIZE");
  if (!launched) launched = getenv("PMI_SIZE");
  if (launched && atoi(launched) != p) {
    fprintf(stderr, "launched %s processes, but MPI sees %d: mpiexec and the MPI library "
                    "do not match\n", launched, p);
    MPI_Abort(MPI_COMM_WORLD, 5);
  }

  /* ---- arguments ---- */
  if (argc < 3) die(rank, "missing arguments");
  const char *data = argv[1], *out = NULL, *mode_name = "overlap";
  int part = atoi(argv[2]), check = 0;
  int64_t want = 0;
  for (int a = 3; a < argc; a++) {
    if (!strcmp(argv[a], "--check")) check = 1;
    else if (!strcmp(argv[a], "-n") && a + 1 < argc) want = atoll(argv[++a]);
    else if (!strcmp(argv[a], "-o") && a + 1 < argc) out = argv[++a];
    else if (!strcmp(argv[a], "--mode") && a + 1 < argc) mode_name = argv[++a];
    else die(rank, "unknown option");
  }
  run_mode mode = MODE_OVERLAP;
  if (!strcmp(mode_name, "blocking")) mode = MODE_BLOCKING;
  else if (!strcmp(mode_name, "comm")) mode = MODE_COMM;
  else if (strcmp(mode_name, "overlap")) die(rank, "unknown mode");
  if (part < 1 || part > 3) die(rank, "PART is 1, 2 or 3");
  if (part != 1 && mode != MODE_OVERLAP) die(rank, "--mode is for part 1 only");
  if (mode == MODE_COMM && (check || out)) die(rank, "mode comm computes no answer");

  /* ---- data: each process only its own points ---- */
  int64_t n = 0, d = 0, first = 0, m = 0;
  double *X = NULL;
  if (!strcmp(data, "personal")) {   /* AEM: the seed of the personal data set */
    n = want ? want : 1 << 19; d = 64;
    first = block_first(n, rank, p); m = block_size(n, rank, p);
    X = personal_share(AEM, n, d, first, m);
  } else {
    if (want) die(rank, "-n is for the personal data set only");
    char path[4096];
    if (strchr(data, '/') || strstr(data, ".mat")) snprintf(path, sizeof path, "%s", data);
    else snprintf(path, sizeof path, DATA_DIR "%s.mat", data);
    if (read_share(path, rank, p, &n, &d, &first, &m, &X)) MPI_Abort(MPI_COMM_WORLD, 2);
  }
  if (n <= KN || n < p) die(rank, "too few points");
  if (check && n > 20000) die(rank, "--check is for n <= 20000");

  kbest *L = malloc(sizeof(kbest) * m);
  if (!X || !L) { fprintf(stderr, "out of memory\n"); MPI_Abort(MPI_COMM_WORLD, 3); }

  /* ---- the computation, timed until the last process finishes ---- */
  timing t;
  MPI_Barrier(MPI_COMM_WORLD);
  double t0 = MPI_Wtime();
  if (part == 1) part1(MPI_COMM_WORLD, mode, n, d, X, L, &t);
  else if (part == 2) part2(MPI_COMM_WORLD, n, d, X, L, &t);
  else part3(MPI_COMM_WORLD, n, d, X, L, &t);
  /* peak memory now: before the output, which gathers everything on rank 0 */
  double mine[5] = {MPI_Wtime() - t0, t.compute, t.comm, peak_mb(), t.final}, max[5], sum[5];
  MPI_Reduce(mine, max, 5, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  MPI_Reduce(mine, sum, 5, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

  if (!rank) {
    const char *job = getenv("SLURM_JOB_ID"), *step = getenv("SLURM_STEP_ID");
    const char *async = getenv("MPIR_CVAR_ASYNC_PROGRESS");
    int thread = async && atoi(async) && provided == MPI_THREAD_MULTIPLE;
    printf("n=%lld d=%lld p=%d part=%d mode=%s thread=%d\n"
           "  total %.4f s | per process: compute avg %.4f max %.4f, in MPI avg %.4f max %.4f"
           " (at the end avg %.4f) | peak memory max %.0f MB\n",
           (long long)n, (long long)d, p, part, mode_name, thread, max[0],
           sum[1] / p, max[1], sum[2] / p, max[2], sum[4] / p, max[3]);
    /* job,step,data,part,p,thread,total, then ours:
     * mode,compute_avg,comm_avg,final_avg,peak_mb,n,d */
    printf("CSV,%s,%s,%s,%d,%d,%d,%.4f,%s,%.4f,%.4f,%.4f,%.0f,%lld,%lld\n",
           job ? job : "local", step ? step : "0", data, part, p, thread, max[0], mode_name,
           sum[1] / p, sum[2] / p, sum[4] / p, max[3], (long long)n, (long long)d);
    fflush(stdout);
  }

  /* ---- check and output ---- */
  int status = 0;
  if (check) {
    int64_t bad = check_knn(MPI_COMM_WORLD, n, d, X, L);
    int64_t evals = knn_evals;
    MPI_Allreduce(MPI_IN_PLACE, &evals, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
    /* part 1: n^2; parts 2, 3: n^2/2, plus the diagonal tiles computed whole */
    if (!rank) printf("  distances computed: %.4f n^2\n", (double)evals / ((double)n * n));
    if (!rank) printf("  check: %s p=%d (%lld of %lld points wrong)\n", bad ? "FAILED" : "OK", p,
                      (long long)bad, (long long)n);
    status = bad != 0;
  }
  if (out) {
    if (gather_and_write(out, n, rank, p, L)) MPI_Abort(MPI_COMM_WORLD, 4);
    if (!rank) printf("  wrote %s\n", out);
  }
  free(X); free(L);
  MPI_Finalize();
  return status;
}
