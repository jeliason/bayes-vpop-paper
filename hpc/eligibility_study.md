# Eligibility study in the selected paper release

The manuscript uses version 4: 20 datasets, 4 ensembles per variant, 40 walkers,
4,000 warmup iterations and 100,000 retained iterations per walker. The release
selection and original immutable Delta snapshot are recorded in
`manuscript/release.json`; `config/eligibility_study_v4.json` contains the settings.

## Restore the published snapshot

Restore its results, expanded emulator, exact reference predictions, and
`initial_fits` archives from the analysis release. The source initialization fits
are version 1, used only for initialization. Historical manifests and completion
records must remain unchanged; aggregate historical results inside their original
code snapshot. The manuscript build can verify the restored aggregate directly.

## Run a new snapshot

In a separate staged copy of both projects, install the paper environment with
`uv sync --frozen`. Stage the hash-selected expanded emulator as
`artifacts/small_model/emulator.npz`, the cached exact reference as
`artifacts/small_model/eligibility_transfer.json`, and the version-1 initialization
archives as `initial_fits/replicate_NNN/`. Use a fresh output directory in a copied
configuration such as `config/eligibility_reproduction.json`.

From the paper root:

```sh
.venv/bin/python -m tools.run_eligibility_study --prepare --config config/eligibility_reproduction.json
find initial_fits -type f -exec sha256sum {} + > initial_fits.sha256
mkdir -p logs
sbatch hpc/eligibility_study_delta.sbatch config/eligibility_reproduction.json
# After every task has completed:
.venv/bin/python -m tools.run_eligibility_study --aggregate --config config/eligibility_reproduction.json
```

Preparation records the current code, installed model source, configuration and
emulator hashes. Tasks verify that manifest and reject partial output folders.
Aggregation refuses missing or mixed completion records and retains flagged fits.
For local execution, replace the batch submission with `--task 0` through
`--task 19` on the same `tools.run_eligibility_study` command.

Use `tools.check_eligibility_stability --study <output> --output <fresh-report-dir>`
to inspect temporal halves and leave-one-ensemble-out predictions. Review the
aggregate and stability diagnostics before changing the manuscript release.
The historical review is in `notes/eligibility_stability_review.md`.
