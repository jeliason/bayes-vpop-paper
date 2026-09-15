# Eligibility v3 scientific-estimate stability review

## 100k follow-up (September 14, 2026)

All 20 v4 study tasks (21947096) completed in snapshot
`/projects/bgre/jeliason/eligibility-study.11zrCw`. Post-processing array 22064781
was submitted in `/projects/bgre/jeliason/eligibility-stability.G2uyzV`, using
the saved 800 prediction draws per ensemble. No new MCMC or ODE solves.
The manuscript was updated to v4 after the completed comparison below.

Tasks 0 and 2 stalled before logging evaluations, with almost no CPU use and
kernel wait channel `cl_sync_io_wait` on gpua059/gpua099. Exact cause remains
unconfirmed (kernel stacks were inaccessible). With user approval, only those
tasks were cancelled and resubmitted as array 22065195, tasks 0 and 2, excluding
both nodes, in the same snapshot with unchanged code. The 10 completed reports
from tasks 1 and 3 and original logs are preserved.

Both replacement tasks completed in 5:08; all 20 reports are now local in
`artifacts/small_model/eligibility_stability_v4`, with `summary.json` aggregated
using the existing checker. Full-population RMSE changes versus v3 are below
0.0006 for every functional. Weighted transfer coverage is 100/90/95/100%;
unweighted coverage remains 0/65/0/25%. The contrast persists across halves
and every leave-one-ensemble-out subset. Maximum transfer half-mean shift is
0.100 posterior SD and maximum half-endpoint shift is 0.250 SD, versus 0.191
and 0.541 in v3. Both chain length and prediction draw count increased, so
this improvement cannot be attributed to longer MCMC alone. Six weighted fits
exceed R-hat 1.01 (maximum 1.019); no fits have unreliable autocorrelation
estimates. No further blanket rerun is indicated for the central contrast;
retain a concise qualification about residual diagnostics, missed modes and
prediction Monte Carlo noise.

Reproduce the post-processing submission with:

```sh
bash hpc/submit_eligibility_stability_delta.sh /projects/bgre/jeliason/eligibility-study.11zrCw/artifacts/small_model/eligibility_study_v4
```

## Original 40k review

Study: array 21921091, immutable Delta snapshot
`/projects/bgre/jeliason/eligibility-study.9eGiOK`.
All 20 dataset tasks completed. Original posterior archives are not modified.

Post-processing: array 21946440, snapshot
`/projects/bgre/jeliason/eligibility-stability.dUBK3O`.
Run `hpc/submit_eligibility_stability_delta.sh` to create another independently
hashed analysis snapshot. It runs no MCMC and no ODE solves.

## Checks

- Reproduce the original full-population emulator prediction evaluations using
  the same 200 retained draws per ensemble, walker selection, 4,000-patient banks
  and seeds. Check reproduction against each saved ensemble mean before reporting.
- Reuse the original eligible-target prediction arrays.
- Compare means, 90% interval endpoints and truth inclusion across independent
  ensembles, first/second temporal halves, and leave-one-ensemble-out subsets.
- Inspect both the log growth-rate population center and the between-patient SD
  of log growth rate, using all saved parameter draws in temporal order.
- Recompute bias, RMSE and coverage across the same 20 datasets for each subset.
  Ensembles and halves are not counted as extra datasets.

## Interpretation

The prediction comparisons include finite posterior-evaluation and patient-bank
noise; they are not formal MCMC standard errors. Interval-endpoint variation with
only 100 prediction draws per half/ensemble can be appreciable. Stability under
these splits does not establish that all posterior modes have been explored.
Do not discard flagged fits or relax diagnostic thresholds to obtain a preferred
result. Assess whether the weighted/unweighted scientific contrasts persist and
whether individual quantities need more precise post-processing or sampling.

After all four analysis tasks finish, aggregate inside the post-processing snapshot:

```sh
/projects/bgre/jeliason/venvs/vpop2-gpu/bin/python -m tools.check_eligibility_stability \
  --study /projects/bgre/jeliason/eligibility-study.9eGiOK/artifacts/small_model/eligibility_study_v3 \
  --output results --aggregate
```

Then copy its JSON reports into `artifacts/small_model/eligibility_stability_v3`.
## Completed review (September 10, 2026)

All four post-processing tasks completed in 2:27–4:27. All regenerated full-
population ensemble prediction means matched their saved values. Reports and
their aggregate are in `artifacts/small_model/eligibility_stability_v3/`.
The primary study was also formally aggregated locally, retaining all datasets.

The central weighted/unweighted contrast is stable across temporal halves and
leave-one-ensemble-out subsets:

- Full-population median RMSE in first/second halves: weighted 0.1342/0.1326,
  unweighted 0.4775/0.4785. Benefit RMSE: weighted 0.0805/0.0812, unweighted
  0.2943/0.2951.
- Weighted transfer coverage across halves is 100%, 90%, 100%, 100% for median,
  IQR, upper quantile and benefit. Unweighted coverage is 0%, 65%, 0%, and
  20–25%. Leaving out one ensemble gives weighted ranges 100%, 90–95%,
  95–100%, 100%; unweighted 0%, 60–65%, 0%, 20–25%.
- Growth-rate log-center coverage remains 100% weighted and 0% unweighted in
  both halves and every leave-one-out subset. Unweighted bias stays about +0.201.
- Maximum pooled first/second-half mean shifts for full-population functionals
  are below 0.20 posterior SD; for growth center/width, below 0.053 SD.

Prediction interval tails are less stable than means. Across individual datasets,
the largest first/second-half endpoint shift is about 0.56 posterior SD for the
eligible target and 0.54 SD for full-population transfer. These comparisons use
100 evaluated posterior draws per half per ensemble, so observed variation
includes limited posterior-prediction sampling and patient-bank noise. It cannot
all be attributed to MCMC, nor can it all be dismissed as prediction noise.
Growth-parameter endpoint shifts, based on all saved parameter draws, are below
0.075 posterior SD.

Assessment: no evidence here that another blanket MCMC rerun is needed to
establish the central contrast. Report the residual ensemble diagnostics and
the stability sensitivity alongside the result. If more precise predictive
interval endpoints are needed, increase post-processing draws from these fits
before deciding whether more sampling is necessary. These checks do not prove
global convergence or exclusion of missed posterior modes. The manuscript
release has not been automatically marked ready or its text changed by this review.
