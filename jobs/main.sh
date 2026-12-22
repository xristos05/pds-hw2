#!/bin/bash -l
#SBATCH --job-name=main
#SBATCH --partition=rome
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.log
# All three parts on mnist, sift1m and the personal data set:
# 64 processes of 2 cores, progress thread on. Part 3 writes the outputs.
source jobs/common.sh
for data in mnist sift1m personal; do
  run 1 $data 1
  run 1 $data 2
  if [ $data = personal ]; then out=knn-personal.mat; else out=$SCRATCH/knn-$data.mat; fi
  run 1 $data 3 -o $out
done
report
