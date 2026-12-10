#!/bin/bash
# Source your Slurm profile and create logs/ before submission.
# Pass the released small-model archive and a separate results directory.
#SBATCH --job-name=bayes_vpop_s2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --array=0-14%4
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export JAX_PLATFORMS=cuda
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"

PYTHON=${BAYES_VPOP_PYTHON:-.venv/bin/python}
time "$PYTHON" -u -m tools.run_small_emulator_sensitivity \
  --task "$SLURM_ARRAY_TASK_ID" --data "${1:?Pass the released small-model emulator archive}" \
  --results "${2:?Pass a separate results directory}"
