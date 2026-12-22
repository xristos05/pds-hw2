#!/bin/bash -l
#SBATCH --job-name=scale
#SBATCH --partition=rome
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.log
# The personal data set as p grows. Give p when you submit:
#   for p in 8 16 32; do sbatch --ntasks=$p jobs/scale.sh; done
# (p = 64 is in main.sh)
source jobs/common.sh
for part in 1 2 3; do run 1 personal $part; done
report
