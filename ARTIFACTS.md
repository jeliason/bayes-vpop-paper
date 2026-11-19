# Paper artifact releases

Git holds code, source evidence, configurations and checksum manifests. Large
simulation trajectories, trained models and posterior draws stay outside Git.
Three bundles are selected for the current manuscripts:

| Bundle | Manifest | Contents |
| --- | --- | --- |
| Shared PDAC | `config/pdac_bundle.json` | Prepared inputs, emulators, short/long posteriors and reconstructed PDAC reports (~3.3 GiB) |
| Methods supplement | `config/methods_artifacts.json` | Selected benchmark and eligibility analyses needed by the methods manuscript (~29 MiB) |
| Application supplement | `../pdac-paper/paper/artifacts.json` | Exact-treatment reduced tables, patient pairing and application-specific reports (~24 MiB) |

The supplements were selected from the current manuscripts' recorded inputs,
not by archiving every experiment directory. They reproduce the manuscript from
archived analyses. They do not contain every raw eligibility chain, simulator
trajectory or extraction cache. Fresh simulation/fitting follows the separate
[rebuild workflow](PDAC_REBUILD.md); its validation remains in progress.

## Restore

The November 19 review additions require the emulator candidates and PDAC
prior-predictive moments selected by `config/review_artifacts.json`. Install
this extension alongside the historical bundles before rebuilding the paper:

```sh
python -m tools.pdac_bundle install /path/to/review-additions \
  --manifest config/review_artifacts.json --profile all
```

The prior-predictive moments can also be generated locally with
`python -m tools.pdac_prior_predictive --generate`, which refuses to overwrite
existing artifacts. Their metadata record the prior, emulators, random numbers,
source hashes, and seeds. The emulator-candidate comparison uses archived
training runs; it does not retrain models during a manuscript build.

The October 3 likelihood-centering comparison also requires the reports selected
by `config/likelihood_centering_artifacts.json`. Install this extension before
regenerating manuscript numbers and figures:

```sh
python -m tools.pdac_bundle install /path/to/likelihood-centering \
  --manifest config/likelihood_centering_artifacts.json --profile all
```

The verified local export is
`artifacts/releases/2026-10-03/likelihood-centering` (80 reports, approximately
1.7 MB). Like the other bundles, this directory is outside Git and still needs
public archival deposit. The source environment also requires the sibling
`bayes-vpop` checkout configured in `pyproject.toml`; its module hashes are
recorded in `manuscript/generated/numbers.json`. A Git clone alone does not
contain all inputs. The manuscript build regenerates figures and numerical
results from saved analyses, rather than rerunning simulation and inference.

The September 29 VPop comparison additionally requires the extension selected
by `config/vpop_matched_artifacts.json`. The historical September 15 bundles
remain unchanged. Install the extension after those bundles and before
rebuilding the methods manuscript:

```sh
python -m tools.pdac_bundle install /path/to/vpop-matched \
  --manifest config/vpop_matched_artifacts.json --profile all
```

The extension contains perturbed and reference n=30 selection fits, calibration evaluations,
the combined comparison report, and previously unarchived selection arrays
needed to verify the reference fits against the original emulator. Its local
export is `artifacts/releases/2026-09-29/vpop-matched`. Export or verify it
with the same bundle tool and its manifest. This selection supersedes the
earlier `vpop_extension_artifacts.json` selection for the current manuscript.
That earlier manifest and local export are retained unchanged.

Obtain the three matching bundle directories from the release archive. Their
`manifest.json` must equal the corresponding committed selection. From
`bayes-vpop-paper`:

```sh
python -m tools.pdac_bundle install /path/to/shared-pdac --profile all
python -m tools.pdac_bundle install /path/to/methods-supplement \
  --manifest config/methods_artifacts.json --profile all
python -m tools.pdac_bundle install /path/to/application-supplement \
  --manifest ../pdac-paper/paper/artifacts.json --root ../pdac-paper --profile all
python ../pdac-paper/scripts/stage_bayes_inputs.py
make check-pdac-release
make paper-results
make paper-pdf
```

`stage_bayes_inputs.py` verifies the application and methods selections agree,
then places shared inputs under `pdac-paper/artifacts/`. It uses hard links on
one filesystem and copies across filesystems; matching existing files are kept,
and conflicts are refused. Treat these release inputs as immutable. This avoids
publishing a second copy of the large PDAC posterior bundle.

From `pdac-paper`, run `make paper-reproduce` with its preparation environment
and the `qspio-pdac` checkout. This regenerates application analyses and PDFs.
TeX and model-schematic tools are also required. No private checkout paths or
cluster accounts are encoded in the supplementary bundle manifests.

## Export and archive

The same tool exports any of the three selected manifests:

```sh
python -m tools.pdac_bundle export /NEW/methods-supplement \
  --manifest config/methods_artifacts.json
python -m tools.pdac_bundle export /NEW/application-supplement \
  --manifest ../pdac-paper/paper/artifacts.json --root ../pdac-paper
```

Export checks source hashes, copies only selected files, verifies the copy, and
writes its manifest last. Symlinks in source checkouts become ordinary files.
An existing output directory is refused. Installation preflights conflicts and
is safe to repeat. Use `check --manifest PATH --root ROOT --profile all` for
read-only verification.

Bundle directories can be compressed with ordinary `tar` and deposited in an
external institutional or publication archive. Record the final archive URL and
archive checksum here when deposited; no public download has been published yet.
Local staging is under ignored `artifacts/releases/`. Keep the historical shared
PDAC release unchanged while the cluster rebuild produces a candidate successor.

## Restoration check (2026-09-15)

Fresh temporary checkouts restored from these selections regenerated the methods
figures and all 576 numerical macros, with unchanged numeric values. The
application's posterior figures/tables also regenerated; exact-treatment
numerical results matched the selected record. Posterior reconstruction showed
small numerical differences, including a maximum absolute change of 0.000475
in the archived emulator-screening response fractions. This is a restoration
check, not certification of a fresh simulation/MCMC campaign or byte-identical
results across numerical environments.

The two supplements are staged locally as `methods.tar.gz` (~25 MiB) and
`application.tar.gz` (~21 MiB), with `SHA256SUMS`, under
`artifacts/releases/2026-09-15/`. They are ignored by Git and ready for deposit;
a public archive location remains to be selected.
