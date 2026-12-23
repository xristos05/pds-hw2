# Tables (made by scripts/plots.py from times.csv)

## Total time, 32 processes x 2 cores, progress thread on (median)

| data     |   part 1 (s) |   part 2 (s) |   part 3 (s) |   part1/part2 |   part1/part3 |   FAISS, 128 cores (s) |
|:---------|-------------:|-------------:|-------------:|--------------:|--------------:|-----------------------:|
| mnist    |         8.02 |         4.20 |         4.18 |          1.91 |          1.92 |                   1.90 |
| sift1m   |       284.14 |       163.58 |       162.97 |          1.74 |          1.74 |                 171.00 |
| personal |        49.30 |        28.31 |        28.00 |          1.74 |          1.76 |                 nan    |
| gist1m   |       nan    |       nan    |       882.63 |        nan    |        nan    |                 381.00 |

Total: from the start of the computation to the last process finishing, without reading the data.

## Peak memory of the largest process, before the output (VmHWM)

| data     |   part 1 (MB) |   part 2 (MB) |   part 3 (MB) |
|:---------|--------------:|--------------:|--------------:|
| mnist    |            76 |            98 |            76 |
| sift1m   |           132 |           290 |           154 |
| personal |            57 |           141 |            70 |
| gist1m   |               |               |           753 |

## Personal data set as p grows (median; efficiency relative to the smallest p)

|   p |   part 1 (s) |   part 2 (s) |   part 3 (s) |   part 1 efficiency |   part 2 efficiency |   part 3 efficiency |
|----:|-------------:|-------------:|-------------:|--------------------:|--------------------:|--------------------:|
|   8 |       193.31 |        97.21 |        95.92 |                1.00 |                1.00 |                1.00 |
|  16 |        90.41 |        51.90 |        51.81 |                1.07 |                0.94 |                0.93 |
|  32 |        49.30 |        28.31 |        28.00 |                0.98 |                0.86 |                0.86 |

## Part 1, personal data set, same 64 cores: communication hidden

| configuration            |   overlap (s) |   blocking (s) |   compute (s) |   comm alone (s) |   in MPI, overlap (s) |   hidden |
|:-------------------------|--------------:|---------------:|--------------:|-----------------:|----------------------:|---------:|
| 32 x 2 cores, thread on  |         49.30 |          46.38 |         45.39 |             0.41 |                  0.00 |     1.00 |
| 32 x 2 cores, thread off |         45.08 |          45.20 |         44.60 |             0.41 |                  0.51 |     0.00 |
| 64 x 1 core, thread off  |         26.20 |          25.92 |         25.27 |             0.89 |                  0.54 |     0.39 |

compute: time in the kernel (blocking run); comm alone: the ring with no computation; in MPI, overlap: posting + waiting in the real run; hidden = 1 - (in MPI, overlap) / (comm alone).

## Part 3, personal, 32 x 2 cores: the same run, repeated

|   runs |   min (s) |   median (s) |   max (s) |   std (s) |   std / mean |
|-------:|----------:|-------------:|----------:|----------:|-------------:|
|      6 |     27.95 |        28.00 |     28.43 |      0.18 |         0.01 |
