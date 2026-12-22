#!/bin/bash -l
#SBATCH --job-name=gist
#SBATCH --partition=rome
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.log
# Part 3 on gist1m, once: only after main.sh is correct and fast.
source jobs/common.sh
run 1 gist1m 3 -o $SCRATCH/knn-gist1m.mat
report
