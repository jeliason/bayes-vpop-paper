# Rebuilding the PDAC release

The source workflow lives in the paper repositories. `bayes-vpop` remains an
array-based inference package. The existing release is immutable; a rebuild
writes a candidate release in a separate workspace and must be compared with
the manuscript before selecting its manifest.

## Inputs and scope

Source data are the extracted clinical observations, elicited marginal grids
(including `parameters/submodel_priors.npz`), width/correlation declarations,
external Sivakumar table, and mechanistic model sources. Rebuilding starts from
these records; it does not repeat literature extraction, expert elicitation,
or MATLAB model authoring. All consumed repository sources are fingerprinted,
including local changes. `snapshot` makes those exact files portable instead of
assuming a Git commit contains uncommitted work.

The workflow builds the prior and calibration table, emits observables from SBML,
generates both patient pools, compiles the C++ simulator, runs four treatment
arms and diagnosis bounds, reduces trajectories, trains both emulators, builds
the reduction and initialization metric, generates fixed random numbers, runs
short and long ensembles, reconstructs results, and exports a candidate bundle.

The main pool has 131,072 design and 8,192 scoring rows, seed 2025. The separate
reference pool has 60,000 rows, one component, seed 2027. That reference pool is
needed for the smooth eligible-patient approximation used to construct the
basis; it is not an optional flow analysis. The short fits start at the computed
MAP with base seed 0, run 4,000 warmup and 20,000 sampling iterations, and retain
every tenth draw as in the archived slimming script. Long fits start from those
new short archives, with seeds 20260914–20260917, 4,000 warmup and 100,000 draws.
Each ensemble has 64 walkers. Historical short archives have incomplete execution
metadata; the new explicit recipe is not a claim that their exact bytes can be
recovered.

## Local machine settings

CPU preparation, compilation, simulations and reduction run on a CPU cluster;
emulator training and MCMC run on a GPU cluster. Our current run uses Rockfish
and Delta, respectively, but the scripts do not require those sites.

Copy `.env.example` to `.env` on each machine, fill in its allocation, partition,
Python environments, source/storage paths and optional `QSP_MODULES`, then run
`source .env` before submission. The file uses shell `export` statements and is
ignored by Git. You can keep separate `.env.<site>` profiles; use a fresh shell
when switching profiles. No Python dotenv dependency is needed.

`SBATCH_ACCOUNT` and `SBATCH_PARTITION` are read by Slurm at submission time;
sourcing a file inside an already submitted job would be too late. Command-line
`sbatch --account=... --partition=...` options override local defaults. GPU job
scripts still request a GPU; select an appropriate GPU partition locally.

Local profiles are excluded from source snapshots. Copy the chosen profile
separately or create one at the destination. Generated simulation batch files
record the selected account, partition and module command in the run workspace.
Scientific settings, seeds and pool sizes remain in the committed workflow.

Use new directories and tags. The simulation launcher does not update shared
checkouts, install packages, prune pools, or overwrite existing chunks.

## Source snapshot and Rockfish stages

From `bayes-vpop-paper`, create a portable source snapshot:

```sh
python -m tools.rebuild_pdac snapshot --work /tmp/bayes-pdac-sources
```

Copy the snapshot to a new directory on Rockfish. From its `bayes-vpop-paper`
directory, after configuring and sourcing its local `.env`:

```sh
source .env
export PYTHONPATH="$BAYES_SOURCE_ROOT/bayes-vpop/src"
PY="$BAYES_PREP_PYTHON"
$PY -m tools.rebuild_pdac init --work /ABS/NEW_RUN \
  --source-root "$BAYES_SOURCE_ROOT" --prep-python "$PY" \
  --pool-root "$BAYES_POOL_ROOT"
$PY -m tools.rebuild_pdac plan --work /ABS/NEW_RUN
```

Run preparation in a CPU allocation (4 CPUs, 16 GB; increase for reduction):

```sh
if [[ -n "${QSP_MODULES:-}" ]]; then
  read -r -a modules <<< "$QSP_MODULES"
  module load "${modules[@]}"
fi
$PY -m tools.rebuild_pdac run --work /ABS/NEW_RUN --until simulator-build
$PY ../pdac-paper/scripts/bayes_simulations.py --work /ABS/NEW_RUN --smoke --submit
```

Inspect all three smoke job logs and status counts before launching full arrays:

```sh
$PY ../pdac-paper/scripts/bayes_simulations.py --work /ABS/NEW_RUN --submit
$PY -m tools.rebuild_pdac run --work /ABS/NEW_RUN --until eligibility-data
$PY -m tools.rebuild_pdac handoff --work /ABS/NEW_RUN
```

Run reduction and data assembly in a CPU allocation; `eligibility-data` completes
both training archives before sealing the handoff.

The run stops until all simulation tasks have receipts and unchanged outputs.
Reducers require complete pools. Solver failures remain distinct from eligibility
rejections; a completed chunk is not itself evidence that its simulations worked.
Stage logs, commands, output hashes, Python environments, CMake/compiler versions
and resolved fetched dependency revisions are retained under `build/` and
`simulator-build/build.json`. Incomplete stage outputs are refused on restart;
inspect a failed stage before moving its partial outputs aside and retrying.

## Transfer to Delta

Copy the sealed workspace and the exact source snapshot to Delta. `handoff.json`
hashes the transfer; adoption verifies every file, source and CPU-stage receipt.
Raw simulator trajectories can stay on Rockfish: their checksums remain in the
CPU receipts. The workspace includes the reduced tables, both parameter pools, and the prepared
emulator and eligibility training archives.

From the source snapshot's `bayes-vpop-paper` directory on Delta:

```sh
source .env
PY="$BAYES_VPOP_PYTHON"
$PY -m tools.rebuild_pdac adopt --work /ABS/DELTA_RUN \
  --source-root "$BAYES_SOURCE_ROOT" --prep-python "$BAYES_PREP_PYTHON"
```

The GPU launcher requires the completed `eligibility-data` receipt; the runner
verifies its outputs before training. Older handoffs that stop at `reduce-bounds`
need a CPU job through `eligibility-data` on Delta first.

Use a GPU allocation to run through successive stages, with `--until emulator`,
`--until eligibility`, `--until reduction`, then `--until random-numbers`. Submit short and long ensembles independently
using `run --ensemble short-0` (indices 0–3), then `run --ensemble long-0`
after reviewing the short fits. The [GPU launcher](hpc/README.md#independent-ensembles)
supports Slurm arrays. Shared prerequisites are verified without being rerun;
only the selected ensemble writes outputs. Do not overlap these jobs with a
sequential `--until` run in the same workspace.
`JAX_PLATFORMS=cuda` requires GPU execution. The runner clears inherited `VPOP_*`
settings and explicitly fixes each ensemble's settings. Postprocessing can use a
CPU allocation. Finally:

```sh
$PY -m tools.rebuild_pdac run --work /ABS/DELTA_RUN --until bundle
```

The result is `/ABS/DELTA_RUN/release/`. Its manifest uses the existing bundle
format and includes build-record hashes. It does not replace
`config/pdac_bundle.json` in the maintained repository.

## What constitutes validation

Tests check stage dependencies, source drift, missing receipts and bundle
integrity. Local canonical preparation was also compared with the released
prior, calibration rows and generated observables. These checks are not a full
scientific reproduction. The complete cluster run must finish, emulator and
solver diagnostics must be reviewed, and posterior/reconstructed quantities
must be compared with the manuscript using Monte Carlo uncertainty. A rebuilt
basis with different ranks will fail the current paper-analysis shape checks
and requires investigation. Hardware, library versions and stochastic training
can change results and file hashes; do not certify reproduction merely because
the final bundle was exported.
