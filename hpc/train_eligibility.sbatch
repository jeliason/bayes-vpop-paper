#!/bin/bash
#SBATCH --job-name=bayes_vpop_eligibility
#SBATCH --partition=shared
#SBATCH --account=apopel1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

PYTHON=${BAYES_VPOP_PYTHON:-.venv/bin/python}
cd "$SLURM_SUBMIT_DIR"
"$PYTHON" -u -m tools.train_eligibility
