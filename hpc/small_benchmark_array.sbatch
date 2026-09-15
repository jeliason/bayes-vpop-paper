#!/bin/bash
# Source your local .env before sbatch; account/partition come from SBATCH_* settings.
#SBATCH --job-name=bayes_vpop_small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --array=0-219
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export JAX_COMPILATION_CACHE_DIR="${TMPDIR:-/tmp}/jaxcache-${SLURM_JOB_ID}"
mkdir -p "$JAX_COMPILATION_CACHE_DIR"

PYTHON=${BAYES_VPOP_PYTHON:-.venv/bin/python}
cd "$SLURM_SUBMIT_DIR"
time "$PYTHON" -u -m tools.run_small_benchmark \
  --task "$SLURM_ARRAY_TASK_ID" --functionals --initialization prior_center
