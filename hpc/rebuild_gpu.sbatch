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
WORK=${1:?Usage: sbatch rebuild_gpu.sbatch WORK UNTIL_STAGE [ENSEMBLE_INDEX]}
UNTIL=${2:?Specify the last stage for this job}
PYTHON=${BAYES_VPOP_PYTHON:-${SLURM_SUBMIT_DIR:-$PWD}/.venv/bin/python}
export JAX_PLATFORMS=cuda OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$WORK"
if [[ ! -f build/eligibility-data.json ]]; then
    echo "Run rebuild_cpu.sbatch WORK eligibility-data before GPU training." >&2
    exit 1
fi
"$PYTHON" -c 'import jax; print(jax.devices()); assert all(d.platform == "gpu" for d in jax.devices())'
case "$UNTIL" in
    short|long)
        CHAIN=${3:-${SLURM_ARRAY_TASK_ID:?Specify an ensemble index or submit --array=0-3}}
        "$PYTHON" -u -m tools.rebuild_pdac run --work "$PWD" --ensemble "$UNTIL-$CHAIN"
        ;;
    *) "$PYTHON" -u -m tools.rebuild_pdac run --work "$PWD" --until "$UNTIL" ;;
esac
