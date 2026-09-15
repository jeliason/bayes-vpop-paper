# PDAC longer run launched September 14, 2026

- Delta snapshot: `/projects/bgre/jeliason/pdac-long.h2P4GX`
- GPU smoke-test array: `22064852` (ensemble 0, 2 warm-up / 20 retained iterations).
- Production array: `22064853` (ensembles 0–3), dependent on smoke-test success.
- Production settings: 64 walkers per ensemble, 4,000 warm-up iterations,
  100,000 retained iterations per walker; differential-evolution AIES.
- Fresh sampling seeds: 20260914–20260917. Fixed likelihood seeds unchanged.
- Initialization: final saved walker positions from the corresponding
  `posterior_eligibility_weighted_delta_corrected_de_4k20k_slim_chain*.npz`.
  This is a new run, not a full sampler-state continuation. Old draws are not appended.
- Output tag: `eligibility_weighted_de_4k100k_from_saved`; existing fits preserved.
- Resources: one A100 and 32 GB host memory per ensemble, 24-hour limit.
- NumPyro verified before submission: commit
  `2fc2fa2924d319eeb5b9f2ffff35686441547a12`.
- The snapshot contains `run_manifest.json`, `inputs.sha256`,
  `staging_checksums.txt`, `submission.txt`, and per-task logs/package lists.
- Full reduced-coordinate walker draws are retained. Full-dimensional derived
  patient parameters are not expanded during fitting (`VPOP_SAVE_FULL=0`).
- The runner saves its posterior at completion; these jobs do not checkpoint
  intermediate sampler states.

Before replacing manuscript results, assess ensemble-summary diagnostics,
parameter/output means and interval endpoints, and compare against the earlier
fit. Increase output post-processing to 800 draws per ensemble as planned.

## Launch verification

GPU smoke test completed successfully, including both regression-test suites
and a saved posterior (20 retained iterations). All four production tasks
`22064853_0` through `22064853_3` were confirmed RUNNING on Delta A100 nodes.

## Completed sampling and comparison

All four production tasks completed successfully (exit 0), in 3:05–3:17.
Each saved 100,000 retained iterations for each of 64 walkers.
Comparison snapshot: `/projects/bgre/jeliason/pdac-analysis.v8LLy3`.
The comparison uses all saved parameter draws and 800 reconstructed output draws
per ensemble for each fit, plus matched synthetic posterior predictive checks.
Original fit and manuscript results remain unchanged pending review.

Post-processing jobs: `22072361` (four CPU tasks) and dependent aggregation
`22072362`. The first analysis attempt (`22072336`) stopped at import because
Matplotlib is absent from the remote environment; its blocked aggregation was
cancelled. The numerical-only helper was verified locally against the original
output calculations before resubmission. No production fit was rerun or modified.

All four ensemble evaluations completed. Remote aggregation `22072362` stopped
on a missing `combinations` import in the numerical helper. After correcting
that import, aggregation completed locally from the downloaded ensemble results;
their SHA-256 hashes were verified. Results are in `artifacts/pdac_long_analysis/`.
See `notes/pdac_long_comparison_2026-09-14.md` for the comparison and limitations.
Maximum parameter-summary R̂ improved from 1.3288 to 1.0268 (94 versus 16 of 96
summaries above 1.01). The largest output mean shift was 0.0332 old posterior SD;
the matched predictive check remained 84/93. Parameter convergence is not yet
complete. Manuscript results have not been replaced.
