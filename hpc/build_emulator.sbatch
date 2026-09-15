#!/bin/bash
#SBATCH --job-name=bayes_vpop_emulator_data
#SBATCH --partition=shared
#SBATCH --account=apopel1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=${SLURM_CPUS_PER_TASK:-8}"
export JAX_COMPILATION_CACHE_DIR="${TMPDIR:-/tmp}/jaxcache-${SLURM_JOB_ID}"
mkdir -p "$JAX_COMPILATION_CACHE_DIR"

PYTHON=${BAYES_VPOP_PYTHON:-.venv/bin/python}
cd "$SLURM_SUBMIT_DIR"
"$PYTHON" -u -m tools.make_emulator_data
