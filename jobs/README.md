# Measurements on Aristotle

From the root of the repository, on the login node:

```
source /mnt/apps/share/pds-data/sw/env.sh
cd src && make && cd ..
mkdir -p logs                       # Slurm writes the logs here; it must exist
```

1. A first check, small and quick, on `batch`:
   ```
   srun --partition=batch --ntasks=4 --time=00:05:00 ./src/knn personal 3 -n 5000 --check
   ```
   (`--check` must say OK. This is the one run outside a batch job; it is not in `times.csv`.)
2. The jobs. They can wait in the queue together:
   ```
   sbatch jobs/main.sh                 # parts 1-3 on mnist, sift1m, personal; p=64, thread on
   sbatch jobs/p64.sh                  # part 1 thread on/off x overlap/blocking/comm; part 3 x5
   sbatch jobs/p128.sh                 # part 1 as 128 processes of 1 core
   for p in 8 16 32; do sbatch --ntasks=$p jobs/scale.sh; done
   ```
   Watch with `squeue -u $USER`; read `logs/*.log`.
3. Only when `main` finished well: `sbatch jobs/gist.sh` (part 3 on gist1m, once).
4. Collect: `scripts/collect.sh` writes `times.csv` (from the logs) and `sacct.csv`
   (Slurm's record: MaxRSS per step).
5. Figures and tables, on your own machine if Aristotle has no matplotlib:
   `python3 scripts/plots.py` writes `figures/`.

The outputs: `knn-personal.mat` in the repository (commit it with `git add -f`:
`.gitignore` ignores `*.mat`), the others in `$SCRATCH`.

| job | what | cores x time (estimated) |
|---|---|---|
| main | 9 runs, 3 outputs | 128 x ~10 min |
| p64 | 6 runs of part 1, 5 of part 3 | 128 x ~5 min |
| p128 | 3 runs of part 1 | 128 x ~2 min |
| scale | 3 runs each, p = 8, 16, 32 | 16-64 x ~2-8 min |
| gist | 1 run | 128 x ~10-15 min |
