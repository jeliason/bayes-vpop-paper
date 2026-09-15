#!/bin/bash
# Source your local .env before sbatch; account/partition come from SBATCH_* settings.
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-19%4
#SBATCH --job-name=eligibility_study
#SBATCH --output=logs/eligibility_study-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
sha256sum -c initial_fits.sha256 > "logs/initial-checksums-${SLURM_ARRAY_TASK_ID}.txt"
export JAX_PLATFORMS=cuda
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export JAX_COMPILATION_CACHE_DIR="${TMPDIR:-/tmp}/eligibility-study-${SLURM_JOB_ID}"
mkdir -p "$JAX_COMPILATION_CACHE_DIR"
PYTHON=${BAYES_VPOP_PYTHON:-.venv/bin/python}
nvidia-smi -L
"$PYTHON" -c 'import jax; print(jax.devices(), flush=True); assert all(d.platform == "gpu" for d in jax.devices())'
time "$PYTHON" -u -m tools.run_eligibility_study --task "$SLURM_ARRAY_TASK_ID" --config "${1:-config/eligibility_study.json}"
