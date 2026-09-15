#!/bin/bash
#SBATCH --job-name=bayes_vpop_pool
#SBATCH --partition=shared
#SBATCH --account=apopel1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

PYTHON=${BAYES_VPOP_PYTHON:-.venv/bin/python}
cd "$SLURM_SUBMIT_DIR"
"$PYTHON" -u -m tools.make_pool
