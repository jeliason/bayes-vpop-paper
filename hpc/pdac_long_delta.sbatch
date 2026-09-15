#!/bin/bash
#SBATCH --account=bgre-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-3%4
#SBATCH --job-name=pdac_saved_100k
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
sha256sum -c inputs.sha256 > "logs/checksums-${SLURM_JOB_ID}.txt"
export JAX_PLATFORMS=cuda
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export JAX_COMPILATION_CACHE_DIR="${TMPDIR:-/tmp}/pdac-${SLURM_JOB_ID}"
mkdir -p "$JAX_COMPILATION_CACHE_DIR"
PYTHON=${BAYES_VPOP_PYTHON:-.venv/bin/python}
nvidia-smi -L
"$PYTHON" -c 'import jax; print(jax.devices()); assert all(d.platform == "gpu" for d in jax.devices())'
"$PYTHON" -m unittest discover -s tests -p test_numpyro_aies.py
"$PYTHON" -m unittest discover -s tests -p test_fit_initialization.py
"$PYTHON" -m pip freeze > "logs/packages-${SLURM_JOB_ID}.txt"
export VPOP_INIT_FIT='artifacts/posterior_eligibility_weighted_delta_corrected_de_4k20k_slim_chain{chain}.npz'
export VPOP_SEED=20260914
export VPOP_FIT_TAG=eligibility_weighted_de_4k100k_from_saved
export VPOP_SAMPLER=aies
export VPOP_AIES_MOVE=de
export VPOP_NUM_WALKERS=64
export VPOP_NUM_WARMUP=4000
export VPOP_NUM_SAMPLES=100000
export VPOP_SAVE_FULL=0
if [[ "${1:-production}" == smoke ]]; then
    export VPOP_FIT_TAG=pdac_saved_gpu_smoke
    export VPOP_SEED=202609140
    export VPOP_NUM_WARMUP=2
    export VPOP_NUM_SAMPLES=20
fi
time "$PYTHON" -u model_reduced.py
