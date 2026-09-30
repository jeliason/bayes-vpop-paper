#!/bin/bash
# Source your local .env before sbatch; account/partition come from SBATCH_* settings.
#SBATCH --job-name=bayes_rebuild_cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
set -euo pipefail
if [[ -n "${QSP_MODULES:-}" ]]; then
    read -r -a modules <<< "$QSP_MODULES"
    module load "${modules[@]}"
fi
WORK=${1:?Usage: sbatch rebuild_cpu.sbatch WORK UNTIL_STAGE}
UNTIL=${2:?Specify simulator-build, eligibility-data, or a CPU postprocessing stage}
PYTHON=${BAYES_VPOP_PYTHON:-${SLURM_SUBMIT_DIR:-$PWD}/.venv/bin/python}
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$WORK"
"$PYTHON" -u -m tools.rebuild_pdac run --work "$PWD" --until "$UNTIL"
