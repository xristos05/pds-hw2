#!/bin/bash
# collect.sh -- times.csv from the logs of the batch jobs, and what Slurm
# recorded about the same jobs (sacct.csv), to check memory and steps.
#   run on Aristotle, in the repository:   scripts/collect.sh
set -e
cd "$(dirname "$0")/.."
{
  echo "job,step,data,part,p,thread,total,mode,compute_avg,comm_avg,final_avg,peak_mb,n,d"
  grep -h '^CSV,' logs/*.log | cut -d, -f2- | sort -t, -k1,1n -k2,2n
} > times.csv
echo "times.csv: $(($(wc -l < times.csv) - 1)) runs"

jobs=$(tail -n +2 times.csv | cut -d, -f1 | sort -u | paste -sd, -)
if command -v sacct >/dev/null && [ -n "$jobs" ]; then
  sacct -j "$jobs" -P -o JobID,JobName,NTasks,AllocCPUS,Elapsed,MaxRSS,State \
    | tr '|' ',' > sacct.csv
  echo "sacct.csv: $(($(wc -l < sacct.csv) - 1)) lines"
fi
