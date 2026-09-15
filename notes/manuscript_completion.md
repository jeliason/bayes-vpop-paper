# Manuscript completion and emulator migration

## Completed September 9

- Reconstructed all retained draws in `finite_030_reduced99_reconstructed.npz`
  and recalculated exact-ODE population functionals. Original fit and summary
  archives were preserved. The refreshed computational comparison and manuscript
  macros use the reconstructed result.
- Added the data-sourced manuscript build, source/figure hashes, literal-number
  audit and a release-readiness check. Full unit suite and synchronization check
  pass. The draft PDF's affected pages were visually checked.

## Completed September 10

- Aggregated all 20 eligibility v3 datasets, retaining flagged fits. Reviewed
  temporal-half and leave-one-ensemble-out stability; central contrasts held,
  with residual mixing and interval-endpoint variability disclosed. Details
  remain in `eligibility_stability_review.md`.
- Added eligibility as a central manuscript result with one compact table and
  data-sourced macros. Removed pending-study language; retained the original-
  emulator reconstruction and distinguished emulator predictions from exact
  reference values.
- Readiness/synchronization checks and all 37 unit tests passed. Compiled the
  PDF and visually checked the updated abstract, methods, results and table.

## Remaining housekeeping

September 14: the manuscript now uses the completed 100k eligibility v4 study
and its 20 stability reports. The central contrast remained stable; the concise
diagnostic qualification records six R-hat flags, no unreliable autocorrelation
estimates, and residual prediction Monte Carlo variability. Data/figure checks
and all 41 tests passed; the revised PDF was compiled and visually checked.

Author contributions, acknowledgments, funding and competing-interest text still
need author input before submission. A separate repo cleanup should consolidate
superseded scripts and notes without deleting historical results or provenance.

## Deferred: one coherent expanded-emulator release

This is planned work, not authorization to overwrite the historical results.
Use the selected 128-by-128 network trained on 36,000 patients, pinned by hash,
with a fresh output root and immutable run manifest. Retain old results as a
separate release until the replacement analyses and diagnostics are complete.

Rerun every emulator-dependent unselected analysis: reference and perturbed
recovery (110 primary datasets), population-centered sensitivity fits, full /
reduced / independent doubled-bank comparisons, smooth AIES comparison, and
emulator-based equal/prevalence-weighted selection with all optimizer starts.
Reconstruct reduced posterior draws before exact functional evaluation.
Refresh emulator validation, exact posterior evaluations, recovery/parameter
metrics, figures and manuscript numbers. Exact-only synthetic data and selection
can be reused only after verifying their input/configuration hashes. The current
eligibility study already uses the selected emulator; it need not be repeated
solely for that upgrade, provided the final settings and hashes still match.

Do not rerun old entry points with their implicit active-emulator default into
the old output directories. Add explicit emulator/output arguments and a shared
release manifest across those entry points before this migration is launched.

## Provenance boundary

Historical unselected fits were not originally saved with emulator hashes.
The release records their declared original-emulator association; it cannot
retroactively prove execution provenance. New fits save emulator hashes and
reduction matrices. The manuscript build hashes the actual artifacts it reads
and checks reconstructed summaries against their source archives. Mathematical
constants, parameter subscripts, dates, citation keys and layout dimensions are
not empirical results and are audited separately from generated result macros.

## Submission review: September 14 editorial revision

The main methods now include a short inferential roadmap, with the inverse-CDF
resampling equation and detailed MCMC diagnostics moved into a new supporting
section. The eligibility experiment precedes the unselected recovery study.
The text clarifies both prediction targets, the limits of recovering populations
with low eligibility, and the covariance correction across concatenated cohorts.
The comparison now distinguishes population representations and estimators,
rather than calling the shared prediction targets different estimands. PDAC is
framed as a numerical assessment. Main-text terminology and figure labels use
incremental benefit consistently; the supporting methods define functionals as
population quantities. Repeated qualifications in the discussion were shortened.

Items not resolved by this editorial revision:

- Supply the actual companion-manuscript citation, author declarations, and
  reviewer access to the code/data release.
- Consider a candidate-bank-size and random-seed sensitivity check for the
  headline eligibility study. The current results do not include this check.
- Supply validation evidence for the trained PDAC diagnosis-eligibility predictor,
  including its accuracy in parameter regions relevant to the fitted population.
- Address or retain clear qualifications for residual mixing, single-chain
  recovery fits, and the lack of a reduction check under eligibility weighting.
- The method comparison remains limited to the tested implementations and the
  reference population at the Bayesian prior center.

No new inference runs or validation evidence were added in this revision.

The follow-up Introduction/Results/Discussion revision leads the introductory
roadmap with eligibility and includes PDAC, replaces the main recovery-number
inventory with one example, and moves the complete recovery and computational
reports to Supporting Sections S6.1 and S8.1. Diagnostic warnings remain visible
in the main Results. The Discussion now opens with the eligibility finding,
separates population assumptions from numerical limitations, and closes with
implications for defining prediction targets. All result-macro definitions and
the set of reported numerical macros were preserved. Both PDFs compiled without
undefined references or overfull boxes; rendered pages were reviewed, all 14
manuscript tests passed, and synchronization/readiness checks passed. These
checks do not resolve the scientific and author-input items listed above.

Author framing correction: this is a methods paper, and the method is the
central contribution. The Discussion opening and conclusion now lead with
Bayesian population inference from finite-cohort summaries. Eligibility is
presented as one capability evaluated by the experiments, not the paper's
central finding. This supersedes the earlier eligibility-led Discussion framing.
The revised PDF compiled, synchronization/readiness checks passed, and the
Discussion pages were visually checked.

Author emphasis correction: comparison with established virtual-population
approaches is a central part of the methods evaluation. The abstract, author
summary, and introductory roadmap now give the adapted selection/weighting
comparison greater prominence. Results present it immediately after benchmark
checks, and the Discussion interprets it directly after introducing the method.
The mixed point-estimation findings, posterior uncertainty output, and limitations
of the prior-centered comparison remain explicit. Eligibility follows as another
capability. No numerical findings changed. All 14 manuscript tests and the
synchronization/readiness checks passed. A truncated main.aux prevented the first
PDF build; a clean isolated build succeeded, the pages were visually reviewed,
and the resulting PDF was copied to manuscript/main.pdf.

Added scalability to the Introduction and comparative Discussion. The text
explains sparse candidate coverage as effective parameter/output dimension
grows and the difficulty of satisfying more calibration targets with a fixed
pool. Allen (2016) and Rieger (2018) support the pool-coverage and generation
context. The dimensionality argument is presented as a potential bottleneck,
not a measured scaling result. The text also identifies covariance estimation
and posterior sampling costs in the proposed method and explicitly notes that
no comparison across parameter/target dimensions was performed. Numerical
checks and the PDF build passed, and affected pages were visually reviewed.
