"""Focused eligibility recovery experiment (run from the repository root).

    python -m tools.check_small_eligibility --output /tmp/eligibility-pilot
    python -m tools.check_small_eligibility --replicates 20 --double-bank \
        --output /tmp/eligibility-recovery

Known eligibility probability: sigmoid(2 * (log(r2 / 0.18) / 0.30 - 0.5)).
This deliberately selects faster-growing tumors; it is a synthetic enrollment
rule, not a learned diagnosis emulator. Data and reference predictions use the
ODE; likelihoods and posterior predictions use the existing neural emulator.
Use --exact-predictions for ODE posterior predictions (considerably slower).
Independent ensembles share a frozen likelihood. Walkers are never treated as
independent chains. Inspect ensemble agreement before interpreting recovery.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import AIES, MCMC
from numpyro.infer.util import log_density
from scipy.special import expit

from small_benchmark import (
    OUTPUT_LABELS, STATE_INDEX, draw_patients, functionals_from_patients,
    load_design, standardized_population_parameters, summarize, transformed_states,
)
from small_emulator import DEFAULT_PATH, load, predict
from small_inference import log_likelihood, prepare_corpus


def eligibility(log_theta):
    return jax.nn.sigmoid(2 * ((log_theta[..., 2] - np.log(.18)) / .30 - .5))


def eligible_patients(design, truth, count, rng):
    """Independent rejection draws, without using the fitting candidate bank."""
    chunks, accepted = [], 0
    while accepted < count:
        theta = draw_patients(design, truth, max(256, 2 * (count - accepted)), rng)
        probability = expit(2 * ((np.log(theta[:, 2] / .18)) / .30 - .5))
        selected = theta[rng.random(len(theta)) < probability]
        chunks.append(selected)
        accepted += len(selected)
    return np.concatenate(chunks)[:count]


def generate_data(design, truth, n, rng):
    cohorts = []
    for spec in design['calibration_corpus']['cohorts']:
        theta = eligible_patients(design, truth, n, rng)
        y = transformed_states(design, theta, spec['scenario'], spec['day'])
        statistics = [s | {'value': summarize(y[:, STATE_INDEX[s['state']]], s)}
                      for s in spec['summaries']]
        cohorts.append({k: spec[k] for k in ('id', 'scenario', 'day')} |
                       {'n': n, 'statistics': statistics})
    return {'cohorts': cohorts}


def make_model(emulator, cohorts, patients, bootstraps, seed, weighted):
    rng = np.random.default_rng(seed)
    noise = jnp.asarray(rng.normal(size=(patients, 8)))
    uniforms = [jnp.asarray(rng.random((bootstraps, c['n']))) for c in cohorts]
    reference, _ = standardized_population_parameters(np.zeros(8), np.zeros(8))

    def model():
        z_mu = numpyro.sample('z_mu', dist.Normal(0, 1).expand([8]).to_event(1))
        z_w = numpyro.sample('z_w', dist.Normal(0, 1).expand([8]).to_event(1))
        theta = jnp.asarray(reference) + .4 * z_mu + .30 * jnp.exp(.35 * z_w) * noise
        weights = eligibility(theta) if weighted else jnp.ones(patients)
        cdf = jnp.cumsum(weights) / jnp.sum(weights)
        indices = [jnp.minimum(jnp.searchsorted(cdf, u), patients - 1)
                   for u in uniforms]
        numpyro.factor('likelihood', log_likelihood(
            predict(emulator, theta), cohorts, indices, 'finite'))
    return model


def predictions(design, emulator, theta, exact):
    if exact:
        return list(functionals_from_patients(design, theta).values())
    y = np.asarray(predict(emulator, jnp.asarray(np.log(theta))))
    columns = {label: i for i, label in enumerate(OUTPUT_LABELS)}
    values = []
    for spec in design['primary_population_functionals']:
        def column(scenario):
            return y[:, columns[(scenario, spec['day'], spec['state'])]]
        if spec['functional'] == 'paired_probability':
            value = np.mean(column(spec['scenario_a']) - column(spec['scenario_b'])
                            >= spec['threshold'])
        else:
            value = summarize(column(spec['scenario']),
                              spec | {'statistic': spec['functional']})
        values.append(float(value))
    return values


def initialization_pool(folder, replicate, variant, model, emulator_hash):
    """Use high-density saved states only as initialization, never as retained draws."""
    settings = json.loads((folder / 'settings.json').read_text())
    if settings['emulator_sha256'] != emulator_hash:
        raise ValueError('Initialization fits used a different emulator')
    candidates, sources = [], {}
    for path in sorted(folder.glob(f'{replicate:03d}_{variant}_*.npz')):
        with np.load(path) as data:
            q = np.concatenate((data['z_mu'], data['z_w']), axis=-1).reshape(-1, 16)
            candidates.append(q[np.linspace(0, len(q)-1, 256, dtype=int)])
        sources[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if not candidates:
        raise ValueError('No saved initialization fits found')
    q = np.concatenate(candidates)
    evaluate = jax.jit(jax.vmap(lambda z: log_density(
        model, (), {}, {'z_mu': z[:8], 'z_w': z[8:]})[0]))
    scores = np.concatenate([np.asarray(evaluate(jnp.asarray(q[i:i+32])))
                             for i in range(0, len(q), 32)])
    if not np.isfinite(scores).any():
        raise ValueError('No finite-density initialization candidates')
    threshold = float(np.max(scores[np.isfinite(scores)]) - 20.)
    keep = np.isfinite(scores) & (scores >= threshold)
    return q[keep], dict(sources=sources, candidate_count=len(q),
                         accepted_count=int(keep.sum()), log_density_threshold=threshold)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, default in [('replicates', 1), ('n', 30), ('patients', 2000),
                          ('bootstraps', 500), ('ensembles', 2), ('walkers', 40),
                          ('warmup', 4000), ('samples', 2000), ('prediction-draws', 100),
                          ('prediction-patients', 2000), ('truth-patients', 10000)]:
        parser.add_argument('--' + name, type=int, default=default)
    parser.add_argument('--seed', type=int, default=20260908)
    parser.add_argument('--replicate-start', type=int, default=0)
    parser.add_argument('--variant', choices=['both', 'weighted', 'unweighted'], default='both')
    parser.add_argument('--moves', choices=['stretch', 'stretch-de'], default='stretch')
    parser.add_argument('--initial-fits', type=Path)
    parser.add_argument('--truth', choices=['reference', 'perturbed'], default='reference')
    parser.add_argument('--double-bank', action='store_true')
    parser.add_argument('--exact-predictions', action='store_true')
    parser.add_argument('--no-progress', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    for name, value in vars(args).items():
        if name == 'replicate_start':
            if value < 0:
                parser.error('replicate-start must be nonnegative')
            continue
        if isinstance(value, int) and not isinstance(value, bool) and value < 1:
            parser.error(f'{name} must be positive')
    if args.walkers < 32 or args.walkers % 2 or args.ensembles < 2 or args.n < 2:
        parser.error('Use an even number of walkers >= 32, >= 2 ensembles, and n >= 2')
    if args.prediction_draws > args.samples or args.prediction_draws < 2:
        parser.error('prediction-draws must be between 2 and samples')
    args.output.mkdir(parents=True, exist_ok=False)
    design, emulator = load_design(), load()
    reference_rng = np.random.default_rng(args.seed)
    theta = eligible_patients(design, args.truth, args.truth_patients, reference_rng)
    truth = np.asarray(predictions(design, emulator, theta, True))
    metadata = dict(vars(args), output=str(args.output),
                    initial_fits=str(args.initial_fits) if args.initial_fits else None,
                    truth_values=truth.tolist(),
                    emulator_sha256=hashlib.sha256(DEFAULT_PATH.read_bytes()).hexdigest(),
                    functional_names=[s['id'] for s in design['primary_population_functionals']],
                    emulator_reference_values=predictions(design, emulator, theta, False),
                    eligibility_rule='sigmoid(2 * (log(r2 / 0.18) / 0.30 - 0.5))')
    (args.output / 'settings.json').write_text(json.dumps(metadata, indent=2))
    rows = []
    variants = [('weighted', args.patients, True), ('unweighted', args.patients, False)]
    if args.variant != 'both':
        variants = [v for v in variants if v[0] == args.variant]
    if args.double_bank:
        variants.append(('weighted_double_bank', 2 * args.patients, True))
    for replicate in range(args.replicate_start, args.replicate_start + args.replicates):
        if args.initial_fits:
            previous = json.loads((args.initial_fits / 'settings.json').read_text())
            if any(previous[k] != getattr(args, k) for k in ('seed', 'truth', 'n', 'patients', 'bootstraps')):
                raise ValueError('Initialization fit data or likelihood settings differ')
            corpus = json.loads((args.initial_fits / f'corpus_{replicate:03d}.json').read_text())
        else:
            corpus = generate_data(design, args.truth, args.n,
                                   np.random.default_rng(args.seed + 1000 + replicate))
        (args.output / f'corpus_{replicate:03d}.json').write_text(json.dumps(corpus, indent=2))
        cohorts = prepare_corpus(corpus)
        for variant, patients, weighted in variants:
            model = make_model(emulator, cohorts, patients, args.bootstraps,
                               args.seed + 2000 + replicate, weighted)
            pool = None
            if args.initial_fits:
                old_corpus = json.loads((args.initial_fits / f'corpus_{replicate:03d}.json').read_text())
                if old_corpus != corpus:
                    raise ValueError('Initialization corpus differs from the current corpus')
                pool, provenance = initialization_pool(args.initial_fits, replicate, variant,
                                                       model, metadata['emulator_sha256'])
                if len(pool) < args.walkers:
                    raise ValueError('Insufficient high-density initialization candidates')
                (args.output / f'{replicate:03d}_{variant}_initialization.json').write_text(
                    json.dumps(provenance, indent=2))
            moves = ({AIES.StretchMove(): .5, AIES.DEMove(): .5}
                     if args.moves == 'stretch-de' else {AIES.StretchMove(): 1.0})
            ensemble_values = []
            for ensemble in range(args.ensembles):
                seed = args.seed + 3000 + replicate * args.ensembles + ensemble
                rng = np.random.default_rng(seed)
                # Dispersed centers and walker clouds; initialization does not use the truth.
                initial = rng.normal(scale=.5, size=16) + rng.normal(
                    scale=.3, size=(args.walkers, 16))
                if pool is not None:
                    initial = pool[rng.choice(len(pool), args.walkers, replace=False)]
                sampler = MCMC(AIES(model, randomize_split=True,
                                    moves=moves),
                               num_warmup=args.warmup, num_samples=args.samples,
                               num_chains=args.walkers, chain_method='vectorized',
                               progress_bar=not args.no_progress)
                started = time.perf_counter()
                sampler.run(jax.random.PRNGKey(seed), init_params={
                    'z_mu': jnp.asarray(initial[:, :8]), 'z_w': jnp.asarray(initial[:, 8:])})
                samples = {k: np.asarray(v) for k, v in
                           sampler.get_samples(group_by_chain=True).items()}
                values = []
                for i, step in enumerate(np.linspace(0, args.samples - 1,
                                                     args.prediction_draws, dtype=int)):
                    walker = i % args.walkers
                    mu, width = standardized_population_parameters(
                        samples['z_mu'][walker, step], samples['z_w'][walker, step])
                    # Rejection sampling evaluates the same fitted estimand, independently
                    # of the frozen likelihood bank; unweighted fits omit selection here too.
                    chunks, count, attempts = [], 0, 0
                    while count < args.prediction_patients:
                        attempts += 1
                        if attempts > 1000:
                            raise RuntimeError('Posterior eligibility mass too low for rejection sampling')
                        log_theta = mu + width * rng.normal(size=(args.prediction_patients, 8))
                        keep = (rng.random(len(log_theta)) < np.asarray(eligibility(log_theta))
                                if weighted else np.ones(len(log_theta), dtype=bool))
                        chunks.append(np.exp(log_theta[keep]))
                        count += int(keep.sum())
                    values.append(predictions(design, emulator,
                        np.concatenate(chunks)[:args.prediction_patients], args.exact_predictions))
                values = np.asarray(values)
                ensemble_values.append(values)
                np.savez_compressed(args.output / f'{replicate:03d}_{variant}_{ensemble}.npz',
                    **samples, predictions=values, wall_seconds=time.perf_counter() - started,
                    initial_coordinates=initial,
                    acceptance=np.asarray(sampler.last_state.inner_state.mean_accept_prob))
                print(f'Completed replicate {replicate}, {variant}, ensemble {ensemble}', flush=True)
            pooled = np.concatenate(ensemble_values)
            lo, hi = np.quantile(pooled, [.05, .95], axis=0)
            scale = np.maximum(pooled.std(axis=0), 1e-12)
            rows.append(dict(replicate=replicate, variant=variant,
                error=(pooled.mean(axis=0) - truth).tolist(), interval_width=(hi - lo).tolist(),
                covered=((lo <= truth) & (truth <= hi)).tolist(),
                ensemble_mean_range_sd=(np.ptp(np.mean(ensemble_values, axis=1), axis=0) / scale).tolist(),
                half_mean_shift_sd=[((v[len(v)//2:].mean(axis=0) -
                                      v[:len(v)//2].mean(axis=0)) / scale).tolist()
                                    for v in ensemble_values]))
            # These agreement summaries are diagnostics, not a convergence certificate.
            (args.output / 'results.json').write_text(json.dumps(rows, indent=2))
            summary = {}
            for name, _, _ in variants:
                selected = [r for r in rows if r['variant'] == name]
                if selected:
                    summary[name] = dict(
                        replicates=len(selected),
                        rmse=np.sqrt(np.mean(np.square([r['error'] for r in selected]), axis=0)).tolist(),
                        mean_interval_width=np.mean([r['interval_width'] for r in selected], axis=0).tolist(),
                        coverage=np.mean([r['covered'] for r in selected], axis=0).tolist())
            (args.output / 'summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
