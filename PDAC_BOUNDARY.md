# Shared PDAC inputs

| Owner | Responsibility |
| --- | --- |
| `qspio-pdac` | Mechanistic QSP model |
| `pdac-paper` | Evidence corpus, cohort registry, prior elicitation, generated species, simulation staging and application-paper analyses |
| `bayes-vpop` | Generic Bayesian population inference |
| `bayes-vpop-paper` | Methods-paper experiments, likelihood choices, emulator training and selected PDAC inference/diagnostics |

## Resolved duplication

- The 93-row fit table has been checked against `pdac-paper`'s canonical loader:
  all values, cohort IDs, sample sizes, scenarios, statistics and row order match.
  `tools.export_pdac_calibration --output NEW.csv` now generates it. `--check`
  detects drift. The committed table remains the frozen input of the saved fits.
- The 250-line copied model-generated species module has been replaced with an
  adapter to `pdac-paper/campaign/generated/observables.py`, checked against
  `config/pdac_sources.json`. The methods paper adds the MDSC output needed by
  its training column layout and preserves the historical unit-conversion
  arithmetic. The canonical generated source is not edited here.
- Pool construction already uses the canonical prior builder. The shared
  checkout locator now supports both the transitional and sibling layouts.
- The application paper already imports this project's posterior reconstruction
  code. Its two entry points now find `bayes-vpop-paper` and accept
  `--bayes-vpop-paper-root`, retaining the old flag for existing commands.

## Scientific differences retained explicitly

The methods paper chooses its own emulator column order and summary transforms.
For example, the signed growth mean uses the identity transform. Those choices
belong here; the evidence values and sample sizes belong in the canonical corpus.
`observable_definitions.py` retains the fixed natural-scale readouts used to train
the existing emulators. Replacing those with the application campaign's JAX,
auxiliary-parameter and link-scale machinery would require a separate numerical
and scientific comparison, not just deduplication.

The canonical cohort registry records shared patients across Freed-Pastor CD8
cohorts and Li baseline/treatment cohorts. The existing CSV and likelihood do
not encode cross-cohort patient sharing. Matching all 93 rows does **not** establish
parity for that dependence structure. Modeling those blocks would change the
likelihood and require new fits and scientific review; this cleanup preserves
the reported analyses. Review `pdac-paper/corpus/cohorts.yaml` before a new release.

Historical result archives may exist in both paper projects. These are frozen
release inputs whose hashes are checked, not independently maintained source
code. They have not been deleted or replaced by mutable cross-repository links.
