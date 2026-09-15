#!/bin/bash
# Source your local .env before sbatch; account/partition come from SBATCH_* settings.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-3%4
#SBATCH --job-name=pdac_comparison
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export JAX_PLATFORMS=cpu
export MPLCONFIGDIR="${TMPDIR:-/tmp}/pdac-mpl-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/pdac-cache-${SLURM_JOB_ID}"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
sha256sum -c analysis_inputs.sha256 > "logs/checksums-${SLURM_JOB_ID}.txt"
PYTHON=${BAYES_VPOP_PYTHON:-.venv/bin/python}
if [[ "${1:-task}" == aggregate ]]; then
    "$PYTHON" -u -m tools.analyze_pdac_long --aggregate
else
    "$PYTHON" -u -m tools.analyze_pdac_long --task "$SLURM_ARRAY_TASK_ID"
fi
