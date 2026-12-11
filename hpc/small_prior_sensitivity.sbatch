#!/bin/bash
# Use the CPU benchmark environment with NumPyro and bayes-vpop.
#SBATCH --job-name=bayes_vpop_small_prior
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --array=0-149
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

PYTHON=${BAYES_VPOP_PYTHON:-.venv/bin/python}
time "$PYTHON" -u -m tools.run_small_prior_sensitivity \
  --task "$SLURM_ARRAY_TASK_ID" --work "${1:?Pass an output directory}" \
  --benchmark "${2:?Pass the archived benchmark}" --emulator "${3:?Pass the released emulator}"
