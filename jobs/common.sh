# common.sh -- sourced by every job: tools, the program, and the record.
source /mnt/apps/share/pds-data/sw/env.sh
cd "$SLURM_SUBMIT_DIR"
KNN=./src/knn
mkdir -p "$SCRATCH"
echo "job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $SLURM_JOB_NODELIST:" \
     "$SLURM_NTASKS tasks x $SLURM_CPUS_PER_TASK cpus, $(date)"
# One srun per run; the progress thread is set per step, here.
run() {  # run THREAD args...
  local th=$1; shift
  echo "--- step: thread=$th $*"
  MPIR_CVAR_ASYNC_PROGRESS=$th srun "$KNN" "$@"
}
report() {  # what Slurm saw: memory and time per step
  sacct -j "$SLURM_JOB_ID" -o JobID%16,NTasks,AllocCPUS,Elapsed,MaxRSS,State
}
