#!/bin/bash
# Use a CPU partition and a benchmark environment with NumPyro and bayes-vpop.
#SBATCH --job-name=bayes_vpop_mixed_n
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --array=0-89%12
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

PYTHON=${BAYES_VPOP_PYTHON:-.venv/bin/python}
time "$PYTHON" -u -m tools.run_mixed_cohort_sizes \
  --task "$SLURM_ARRAY_TASK_ID" --work "${1:?Pass the prepared benchmark directory}" \
  --emulator "${2:?Pass the released small-model emulator archive}"
