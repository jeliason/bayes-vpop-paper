#!/bin/bash
# Source your local .env before sbatch; account/partition come from SBATCH_* settings.
#SBATCH --job-name=bayes_vpop_small_check
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export JAX_COMPILATION_CACHE_DIR="${TMPDIR:-/tmp}/jaxcache-${SLURM_JOB_ID}"
mkdir -p "$JAX_COMPILATION_CACHE_DIR"

PYTHON=${BAYES_VPOP_PYTHON:-.venv/bin/python}
cd "$SLURM_SUBMIT_DIR"

if [[ "$SLURM_ARRAY_TASK_ID" == 0 ]]; then
  OPTIONS=(--reduced-fraction 0.99 --tag reduced99)
  FIT=artifacts/small_model/fits/computational/finite_030_reduced99.npz
else
  OPTIONS=(--patients 2000 --bootstraps 1000 --seed-offset 1000 --tag mc2x)
  FIT=artifacts/small_model/fits/computational/finite_030_mc2x.npz
fi

time "$PYTHON" -u -m tools.fit_small_benchmark 30 \
  --center finite --initialization prior_center "${OPTIONS[@]}"
"$PYTHON" -u -m tools.summarize_small_fit "$FIT" --functionals
