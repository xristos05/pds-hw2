#!/bin/bash -l
#SBATCH --job-name=p128
#SBATCH --partition=rome
#SBATCH --ntasks=128
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.log
# Part 1 on the same 128 cores as p64.sh, as 128 processes of 1 core:
# no spare core, so no progress thread.
source jobs/common.sh
for mode in overlap blocking comm; do run 0 personal 1 --mode $mode; done
report
