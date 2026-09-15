# Bayes-VPop paper

Manuscript and reproduction workflows for **Bayes-VPop: Bayesian inference over
virtual-patient populations from finite-cohort summary data**.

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

[manuscript/release.json](manuscript/release.json) selects the original emulator
for the primary benchmark and the expanded emulator for the eligibility study.
[manuscript/pdac_fitting.json](manuscript/pdac_fitting.json) selects the PDAC run.
Keep these selections and all historical archives intact.

1. Restore the analysis archive's `artifacts/` and `output/` at their original
   paths relative to this directory. Run `make check-paper-ready` to verify it.
2. For new inference, use a separate copy of the paper project and fresh output
   directories. The primary benchmark's old entry points still use
   `artifacts/small_model/emulator.npz` by default: stage the selected **original**
   emulator there in that new copy. The explicit `--emulator` option on
   `fit_small_benchmark` and `reconstruct_small_fit` also selects it directly.
3. Generate the benchmark, run recovery fits, and summarize exact population
   quantities with `--functionals`. The computational array defines the reduced
   and doubled-bank variants; reconstruct reduced draws before summarizing them.
4. Run the VPop comparison for the paper's configured datasets and optimizer
   seeds, with both `--fit-outputs exact/emulator` and
   `--weighting equal/prevalence`; the settings are in `config/evaluation.json`.
5. Run eligibility in its own snapshot with the expanded emulator and saved
   initialization fits. Follow [the eligibility protocol](hpc/eligibility_study.md).
6. Reproduce PDAC using the staged simulation/prior/emulator inputs and saved
   initialization ensembles described in [the PDAC run protocol](notes/pdac_long_run_2026-09-14.md).
7. Review the new diagnostics before selecting a new release and regenerating
   manuscript figures and macros. A fresh stochastic run is not expected to
   produce bitwise-identical posterior draws across hardware.

PDAC pool generation also needs the existing `pdac-paper` and legacy `vpop`
checkouts. Set `PDAC_PAPER_ROOT` and `VPOP_ROOT` if they are not siblings of this
project. The legacy package supplies the canonical simulation pool and is a
separate dependency from the new inference package.

## Cluster jobs

`hpc/` retains batch jobs needed by the paper. Stage both projects, install the
locked paper environment, and submit from the paper root with `sbatch hpc/<job>.sbatch`.
Set `BAYES_VPOP_PYTHON` to the absolute Python path for an existing cluster
environment containing `bayes-vpop` and the pinned NumPyro revision. Site-specific
Slurm account and partition directives remain in the batch files.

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

See [the PDAC ownership boundary](PDAC_BOUNDARY.md) for the canonical corpus
export, shared generated observables, and the existing cross-cohort patient-sharing
limitation that is not resolved by matching the calibration table.

## Origin

Extracted from `jeliason/vpop2` at commit
`fcae7daec982cd38efe710cd91856d69d892e3fa`. The original repository retains
the development history; this repository starts with the cleaned project.
