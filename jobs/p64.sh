#!/bin/bash -l
#SBATCH --job-name=p64
#SBATCH --partition=rome
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.log
# Personal data set, 64 processes of 2 cores.
source jobs/common.sh
# Part 1: how much communication is hidden, with the progress thread and without.
#   overlap = the real run; blocking = compute, then communicate (nothing hidden);
#   comm = communicate only (no computation)
for th in 1 0; do
  for mode in overlap blocking comm; do run $th personal 1 --mode $mode; done
done
# Part 3, five times: how much do the times vary on a shared cluster?
for i in 1 2 3 4 5; do run 1 personal 3; done
report
