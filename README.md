# Bayes-VPop paper

Manuscript and reproduction workflows for **Bayesian virtual-population inference from cohort
summaries in quantitative systems pharmacology**.

## Setup

Place `bayes-vpop` and `bayes-vpop-paper` beside each other, then:

```sh
cd bayes-vpop-paper
uv sync --frozen
make test
make check-paper-ready
make paper-pdf
```

The package is installed from `../bayes-vpop`. The lockfile pins the corrected
NumPyro complementary-ensemble update used by the paper. The paper environment
includes plotting and emulator-training dependencies; the package does not.

`make check-paper-ready` and `make paper-pdf` require the archived artifacts and
figures, which are not included in Git. `make paper-results` rebuilds the figures
and all 576 numerical macros from that artifact snapshot. See
[the manuscript build guide](manuscript/README.md).

## Reproduction scope

Only the current main manuscript and supporting material define the analysis
scope. The retained entry points are grouped below; run them from this directory
as `python -m tools.<name>` in the locked environment.

| Paper component | Entry points |
| --- | --- |
| Benchmark definition and emulator checks | `generate_small_benchmark`, `check_small_model_prior`, `train_small_emulator`, `evaluate_small_emulator` |
| Finite-cohort recovery and population-centered comparison | `fit_small_benchmark`, `run_small_benchmark`, `summarize_small_fit`, `analyze_small_benchmark` |
| Equal-weight and prevalence-weighted VPop comparison | `fit_small_vpop`, `analyze_small_vpop` |
| Reduction, reconstruction, doubled-bank and sampler checks | `reconstruct_small_fit`, `compare_small_computational`, `check_small_aies`, `compare_small_samplers`, `check_weighted_resampling` |
| Eligibility recovery, transfer and stability | `run_eligibility_study`, `check_small_eligibility`, `summarize_small_eligibility`, `analyze_eligibility_transfer`, `check_eligibility_stability` |
| PDAC prior, simulation reduction and emulator training | `make_pool`, `make_emulator_data`, `train_emulator`, `train_shared_emulator`, `evaluate_emulator`, `make_eligibility_data`, `train_eligibility` |
| PDAC basis and fitting | `make_metric`, `make_reduction`, `model_reduced.py`, `export_fit_random_numbers` |
| PDAC diagnostics, predictions and external comparison | `analyze_pdac_long`, `export_pdac_long_diagnostics`, `summarize_reduced_fit`, `summarize_pdac_outputs`, `plot_pdac_posterior`, `plot_ppc`, `validate_sivakumar` |
| Data, provenance and manuscript checks | `export_pdac_calibration`, `validate_calibration`, `make_analysis_manifest`, `check_references`, `build_manuscript_results` |

Support modules (`small_*`, PDAC loaders, `observable_definitions`,
`pdac_observables`, `pdac_numpy`, `pdac_numerical_outputs`, and `provenance`) supply
these workflows. `model.py` supplies the unreduced PDAC reference used to construct
the reduction basis; `model_reduced.py` runs the reported eligibility-weighted fit.

## Reproducing the selected results

[manuscript/release.json](manuscript/release.json) selects the benchmark and
eligibility studies. [manuscript/pdac_fitting.json](manuscript/pdac_fitting.json)
selects the PDAC analysis, while [config/pdac_bundle.json](config/pdac_bundle.json)
pins its inputs. Keep all historical archives intact.

For PDAC, obtain the exported bundle directory and run:

```sh
python -m tools.pdac_bundle install /path/to/bundle --profile all
make check-pdac-release
# New fits need a fresh tag and output snapshot; this verifies their inputs:
VPOP_FIT_TAG=my_new_fit make pdac-fit
```

The `inputs` profile is sufficient to start a fresh fit using the reference-MAP
initialization. The released long-run protocol additionally uses the short fits
from `posteriors` as initialization. That protocol is in
[notes/pdac_long_run_2026-09-14.md](notes/pdac_long_run_2026-09-14.md).

For a fresh PDAC postprocessing run, `tools.analyze_pdac_long --task 0` through
`--task 3` read the short/long archives and write per-ensemble results in a fresh
`--output-dir`. Then use `--aggregate` with that directory. To recompute only the
aggregate, copy the bundled `artifacts/pdac_long_analysis/ensemble_*.npz` into a
new directory and aggregate there. Never use the released report directory as
an output for an experimental analysis.

PDAC reproduction does not import `vpop`, `campaign`, or `elicitation`, or require
a `pdac-paper` checkout. Raw-evidence preparation and new QSP simulations remain
upstream. See [PDAC_BOUNDARY.md](PDAC_BOUNDARY.md) for bundle production and scope.

The synthetic benchmark and eligibility studies use the small supplementary
bundle pinned by `config/methods_artifacts.json`; see [artifact restoration](ARTIFACTS.md).
Restore that release before `make check-paper-ready` or `make paper-results`.
For new inference use fresh snapshots: primary benchmark entry points default to
`artifacts/small_model/emulator.npz`, so stage the selected original emulator
there; eligibility uses the expanded emulator in its own snapshot. Reconstruct
reduced draws before summarizing exact functionals. Follow the
[manuscript guide](manuscript/README.md) and [eligibility protocol](hpc/eligibility_study.md).
Review diagnostics before selecting any new stochastic run for the manuscript.

## Cluster jobs

`hpc/` retains seven batch jobs needed by the paper; [the entry-point guide](hpc/README.md)
explains their distinct roles. Stage both projects, install the
locked paper environment, and submit from the paper root with `sbatch hpc/<job>.sbatch`.
Copy `.env.example` to an ignored `.env`, edit the machine settings, and run
`source .env` before `sbatch`. `SBATCH_ACCOUNT` and `SBATCH_PARTITION` select the
allocation; `BAYES_VPOP_PYTHON` selects the environment containing `bayes-vpop`
and the pinned NumPyro revision. Create `logs/` before submitting jobs that write
there. Resource requests and paper settings stay in the batch files. See
[local configuration](PDAC_REBUILD.md#local-machine-settings).

The PDAC and eligibility jobs expect checksum manifests and initialization
archives from their protocols. Host-specific SSH/rsync launchers have been retired.
No cluster jobs are submitted by installation or manuscript builds.

## Provenance and remaining work

Historical fit manifests are immutable. Three content-addressed text files under
`manuscript/provenance/` preserve the exact reconstruction source code; explicit
path mappings in `release.json` let the build verify those original hashes after
the split. New fits also record the installed `bayes_vpop` source hashes.

The scientific and author-input limitations remain documented in
[notes/manuscript_completion.md](notes/manuscript_completion.md). This cleanup
changes organization and naming, not the paper's evidence or selected analyses.

See [the PDAC ownership boundary](PDAC_BOUNDARY.md) for the pinned input bundle and existing cross-cohort patient-sharing
limitation that is not resolved by matching the calibration table.

## Origin

Extracted from `jeliason/vpop2` at commit
`fcae7daec982cd38efe710cd91856d69d892e3fa`. The original repository retains
the development history; this repository starts with the cleaned project.

For source builds, see [the PDAC rebuild workflow](PDAC_REBUILD.md): Rockfish CPU preparation/simulation and a verified handoff to Delta GPU training/inference.

See [ARTIFACTS.md](ARTIFACTS.md) for the three selected bundles, checksum verification,
and restoration of both papers without putting large artifacts in Git.
