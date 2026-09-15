#!/bin/bash
# Source your local .env before sbatch; account/partition come from SBATCH_* settings.
#SBATCH --job-name=bayes_rebuild_gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=24:00:00
set -euo pipefail
WORK=${1:?Usage: sbatch rebuild_gpu.sbatch WORK UNTIL_STAGE}
UNTIL=${2:?Specify the last stage for this job}
PYTHON=${BAYES_VPOP_PYTHON:-${SLURM_SUBMIT_DIR:-$PWD}/.venv/bin/python}
export JAX_PLATFORMS=cuda OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$WORK"
"$PYTHON" -c 'import jax; print(jax.devices()); assert all(d.platform == "gpu" for d in jax.devices())'
"$PYTHON" -u -m tools.rebuild_pdac run --work "$PWD" --until "$UNTIL"
