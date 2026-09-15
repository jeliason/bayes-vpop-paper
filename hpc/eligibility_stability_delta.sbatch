#!/bin/bash
# Source your local .env before sbatch; account/partition come from SBATCH_* settings.
# Post-processing only: read saved fits; do not modify the study snapshot.
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-3%4
#SBATCH --job-name=eligibility_stability
#SBATCH --output=logs/eligibility_stability-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
sha256sum -c stability_checksums.sha256
export JAX_PLATFORMS=cuda
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
PYTHON=${BAYES_VPOP_PYTHON:-.venv/bin/python}
"$PYTHON" -u -m tools.check_eligibility_stability \
  --study "${1:?Pass the absolute study output directory}" \
  --output results --task "$SLURM_ARRAY_TASK_ID"
