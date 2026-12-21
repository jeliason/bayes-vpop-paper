# Data-sourced manuscript build

## Extended VPop comparison

The September 29 extension evaluates both selection methods on the existing
20 perturbed-population datasets at n=30 and 30 reference datasets at n=30,
alongside the original 30 reference datasets at n=10. It compares
emulator-based calibration fit for all three groups. It keeps the
original emulator and candidate pool. New selection reports record input
hashes and the optimizer settings, and refuse to overwrite existing fits.

To reproduce selection in a fresh output directory:

```sh
for index in $(seq 90 109); do
  for seed in 0 1 2; do
    for weighting in equal prevalence; do
      .venv/bin/python -m tools.fit_small_vpop "$index" \
        --seed-index "$seed" --weighting "$weighting" \
        --emulator artifacts/small_model/emulator_original.npz \
        --output-dir artifacts/small_model/vpop_perturbed
    done
  done
done
.venv/bin/python -m tools.compare_vpop_calibration
.venv/bin/python -m tools.run_reference_middle_comparison
.venv/bin/python -m tools.analyze_extended_vpop
make paper-results
```

The calibration evaluator uses 200 posterior draws and two independent banks
of 2,000 patients. It averages population summaries across draws, then compares
their posterior means with the observed targets. This is a descriptive
calibration diagnostic, not the finite-cohort likelihood. The held-out recovery
comparison continues to use the existing exact-ODE Bayesian predictions and
exact outputs for selected patients. Historical Bayesian summaries do not all
contain embedded fit hashes, so current input checksums are not retrospective
execution provenance.

For the benchmark posterior predictive check, run
`.venv/bin/python -m tools.check_small_posterior_predictive` from the root.
It uses the matched comparison datasets, released emulator, saved Bayesian
fits, and lowest-loss saved selections. It simulates cohorts at the original
sizes without refitting and writes the below/inside/above counts by summary,
paired interval-width ratios, simulation settings, and input hashes
to `generated/small_posterior_predictive.json`. Then run `make paper-results`
to update the manuscript macros and provenance.

The current extension artifact selection is `config/vpop_matched_artifacts.json`.
It includes the earlier perturbed extension plus the matched reference n=30
analysis. The earlier export and manifest remain unchanged.
Install it alongside the unchanged September 15 methods bundle. See
`ARTIFACTS.md` for export and restoration commands.

## Building the manuscript

The generated emulator-configuration table is evaluated directly from archived
checkpoints by `tools/compare_emulator_candidates.py`. The build checks that
all candidates use the same held-out inputs and ODE outputs and normalizes
errors with the primary emulator's training-set output standard deviations.
`generated/emulator_candidates.json` records the results and checkpoint
hashes; `generated/emulator_candidates_table.tex` is regenerated alongside
the manuscript macros and verified by `make check-paper-sync`.

The PDAC prior-predictive baseline uses `config/pdac_prior_predictive.json`.
Generate its immutable moments once with
`python -m tools.pdac_prior_predictive --generate`; existing outputs are refused.
Normal builds read and verify these saved moments and their source hashes,
reproduce the archived posterior intervals, and regenerate the combined PDAC
figure. `generated/pdac_prior_predictive.json` records the displayed intervals
and the split-half Monte Carlo check.

From the repository root:

```sh
make paper-results       # rebuild figures, numerical record, macros
make check-paper-sync    # read-only: fail on stale sources/figures/macros
make paper-pdf           # check both documents, then compile supporting + main PDFs
make supporting-pdf      # check both documents, then compile supporting PDF only
make check-paper-ready   # also require completed, reviewed eligibility validation
make test
```

To render the supplementary mixed-cohort-size figure before compiling, run
`.venv/bin/python -m tools.plot_mixed_cohort_sizes` from the repository root.
It reads the archived summary in `generated/mixed_cohort_sizes.json` and
does not refit the model.

Render the prior-sensitivity figure with
`.venv/bin/python -m tools.plot_small_prior_sensitivity` from the repository
root. It uses the verified Skipjack aggregates in
`generated/prior_sensitivity_aggregates.json`.

`main.tex` contains the method, experimental design, prediction targets, and
results. `supporting.tex` is a separate supporting-material document containing
the benchmark equations and parameter settings, benchmark emulator training,
the dimension-reduction and posterior-reconstruction derivation, and diagnosis
eligibility emulator training. It also contains the detailed recovery metrics,
equal-weight and weighted selection procedures, computational sensitivity
checks, eligibility-study settings, and PDAC fitting and diagnostic protocols.
Both documents use `generated/results_macros.tex` and `references.bib`, and both
are checked for undefined macros, untracked numerical literals, and (with
`--ready`) provisional study text. The shared `literal_allowlist.json` covers
mathematical notation and layout in either source.

`make paper-pdf` builds `supporting.pdf` first, then `main.pdf`, so the main
paper's references to supporting sections and equations resolve using
`xr-hyper`. Keep both PDFs in the same directory for cross-document links.
Supporting sections and equations have an S prefix; bibliography numbering is
independent in each document. Edit the moved material in `supporting.tex`.

`release.json` selects the manuscript's result versions explicitly. The primary
study currently uses the original emulator; the eligibility study uses the
expanded-data emulator. Replacing the active `emulator.npz` cannot silently
upgrade the primary manuscript results. The deferred full migration is listed in
`notes/manuscript_completion.md`.

`generated/numbers.json` records every generated value, its formatting, its
source paths and calculation, and SHA256 hashes of the inputs. The accompanying
`results_macros.tex` is the only place formatted numerical results are defined.
`main.tex` references semantic macros such as `\ResultPerturbedIQRRMSE`.
`generated/figure_manifest.json` ties all manuscript figures to the same input
snapshot. Commit these generated records with manuscript changes; do not edit
them manually. Raw artifacts remain outside Git and must be included in the
archived analysis release to reproduce the build.

The check rejects unrecognized hard-coded digit literals. Exact-line exceptions
in `literal_allowlist.json` cover only mathematical notation, transforms,
parameter indices, front matter and layout—not numerical findings. When adding
a result, add its data-source calculation to `tools/build_manuscript_results.py`
and use the generated macro in the text; do not whitelist the result. Quantities
spelled out as words and qualitative statements still require scientific review.
The check detects stale numerical values, not the truth of every prose claim.

## Reconstruction

The reconstructed reduced fit is a separate archive. Its provenance records the
original fit/emulator/configuration/code hashes and reconstruction seed. For
historical fits, the basis is recovered from saved coordinates and checked
against the regenerated subspace (SVD sign changes are allowed). Future reduced
fits save the basis and Jacobian directly. Predictions use a conditional Gaussian
draw in each omitted subspace, then the exact ODE model. MCMC diagnostics are
computed on the sampled retained coordinates, not on added independent noise.

```sh
.venv/bin/python -m tools.reconstruct_small_fit \
  artifacts/small_model/fits/computational/finite_030_reduced99.npz \
  --emulator artifacts/small_model/emulator_original.npz \
  --legacy-emulator-sha256 dea2b8c5de98d0b02dd2fe59158741c1ec601f8e85ecca176141b19d3778ae2d \
  --output artifacts/small_model/fits/computational/finite_030_reduced99_reconstructed.npz
.venv/bin/python -m tools.summarize_small_fit \
  artifacts/small_model/fits/computational/finite_030_reduced99_reconstructed.npz \
  --functionals
make paper-results
```

The reconstruction command refuses to overwrite an existing archive. Preserve
each release when changing the reconstruction settings or source code.

## Eligibility release

The completed 100k study and immutable remote snapshot are recorded in
`release.json`, alongside the diagnostic review and stability report selection.
All datasets, including flagged fits, are retained. For a future release,
aggregate inside its original snapshot, copy the JSON results and completion
records locally, and review diagnostics before changing the release selection.
The build verifies the configuration, completion manifests, emulator hash and
stability-report inputs. Run `make check-paper-ready` before sending the draft.

Historical fits do not contain full execution manifests. Hashing their current
artifacts establishes a reproducible manuscript snapshot, not retrospective
proof of how those fits were executed. That limitation is explicit in the release.

## Figure typography and export

Data figures use Palatino with embedded fonts in vector PDFs, with PNG previews
generated alongside them. Install Palatino (included with macOS) or its freely
available relative TeX Gyre Pagella before running `make paper-results`.
Palatino Linotype and P052 are also accepted; missing fonts cause an explicit
error. The shared palette and typography are defined in `tools/plot_style.py`.
TikZ diagrams use LaTeX's Palatino family (`ppl`) and remain vector graphics.

## Source relocation

The package is now installed from the sibling `bayes-vpop` project. Generated
records include its source hashes. `release.json` maps historical reconstruction
source paths to their original content-addressed text snapshots in `provenance/`
and to relocated input files. Every original hash is still checked. Historical
fit archives and their embedded manifests have not been rewritten.

## PDAC release inputs

The PDAC portion is supplied by `config/pdac_bundle.json`. Install its matching
bundle with `python -m tools.pdac_bundle install BUNDLE --profile all`. The
manuscript provenance records that manifest alongside the model source hashes.
The synthetic benchmark/eligibility artifacts remain a separate release input;
the PDAC bundle alone does not reproduce the entire methods manuscript.

The benchmark/eligibility supplement is pinned by `config/methods_artifacts.json`.
See [the artifact guide](../ARTIFACTS.md) for export, installation and both-paper restoration.
