# PDAC preparation and reproduction

| Owner | Responsibility |
| --- | --- |
| `bayes-vpop` | Generic inference, population-margin transforms and training-pool sampling |
| `bayes-vpop-paper` | Methods-paper experiments, likelihood choices, emulator training, fitting, reconstruction and diagnostics |
| `pdac-paper` | Canonical evidence/prior preparation, bundle export, simulation staging and application-paper analyses |
| `qspio-pdac` and simulation tooling | Mechanistic QSP simulation |

## The reproduction boundary

`config/pdac_bundle.json` pins the PDAC release. It contains paths, byte counts,
SHA-256 hashes and provenance for three profiles:

- `inputs`: calibration and external-comparison tables, prior, trained emulators,
  reduction basis/initialization metric, frozen random numbers and generated species.
- `posteriors`: the four short initialization archives and four released long fits.
- `reports`: the selected per-ensemble reconstruction/diagnostic arrays and reports.

Install with `python -m tools.pdac_bundle install BUNDLE --profile all`; verify
with `make check-pdac-release`. Installation verifies the checked-in manifest and
payload before copying, preserves existing matching files, and refuses conflicting
files. It never fetches code, locates a canonical checkout, or overwrites results.
The generated species are an immutable, hash-checked input snapshot, not a second
maintained implementation. `tools.pdac_observables` adds the historical MDSC output.

With that bundle, only the two Bayes checkouts and their declared dependencies
are needed for PDAC inference and postprocessing. A bare Git clone does not contain
the multi-gigabyte inputs. The full methods manuscript also needs its separate
synthetic benchmark/eligibility artifact release.

## The preparation boundary

In `pdac-paper`, run:

```sh
python -m scripts.export_bayes_bundle \
  --analysis-root ../bayes-vpop-paper \
  --output artifacts/bayes_bundles/NEW_RELEASE
```

The exporter validates all 93 calibration rows against the canonical corpus,
including values, sample sizes, cohorts, statistics, emulator columns and row
order. It copies the selected historical artifacts without regenerating them,
records the canonical input hashes and writes its manifest last. Review a new
manifest before replacing `config/pdac_bundle.json`; keep prior bundles intact.

Preparation uses the canonical campaign and local evidence/prior loaders in
`pdac-paper`, plus `bayes-vpop` population transforms and sampling. Fresh QSP
simulations also need the mechanistic model and simulator tooling. No legacy
`vpop` checkout is needed for preparation or reproduction.

`tools.make_pool --output NEW_DIRECTORY` uses the bundled prior and the small
`bayes_vpop.pool` sampler. `--prior NEW_PRIOR.npz` supports a newly prepared prior;
its hash is recorded in the new pool. Simulation remains a preparation step.

## Scientific choices retained

The methods paper retains its existing emulator column order and natural-scale
readouts, including the identity transform for the signed-growth mean. These are
methods-paper choices; clinical evidence and sample sizes originate upstream.

The canonical registry records shared patients across Freed-Pastor and Li cohorts.
The released likelihood does not model cross-cohort patient sharing. Calibration
row parity does not establish dependence-structure parity. Adding that structure
requires new fits and scientific review; the bundle preserves the reported model.

## Validation of this boundary

The selected bundle has 29 files (about 3.3 GiB). All hashes verify. In an isolated
copy containing only the Bayes code and the nine `inputs` files, the PDAC model
produced a finite log density, and conditional reconstruction and population
predictions were finite, with imports and file reads from legacy checkouts blocked.
The extracted sampler and margin transforms matched the legacy PDAC implementation
bit for bit on a 74-patient test design. The package and paper suites pass 60 tests,
including bundle corruption, manifest substitution, path escape, conflict and
idempotent-installation checks. No full MCMC campaign was rerun.

The source-to-bundle workflow is documented in [PDAC_REBUILD.md](PDAC_REBUILD.md). It writes a candidate release; it does not certify the historical snapshot as rebuilt.
