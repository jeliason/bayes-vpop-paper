"""Fit one smooth benchmark corpus with AIES for a sampler cross-check."""

import argparse
import time

import jax.random as jrandom
import numpy as np
from numpyro.infer import AIES, MCMC

from small_benchmark import ARTIFACT_DIR, FIT_DIR, load_design
from small_emulator import load
from small_inference import frozen_randomness, load_corpus, make_model, prepare_corpus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=4_000)
    parser.add_argument("--samples", type=int, default=2_000)
    parser.add_argument("--walkers", type=int, default=32)
    parser.add_argument("--init-scale", type=float, default=0.1)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()

    index = 30
    settings = load_design()["fitting"]
    corpus = load_corpus(ARTIFACT_DIR / "benchmark.json", index)
    cohorts = prepare_corpus(corpus)
    noise, indices = frozen_randomness(
        cohorts, settings["population_patients"], settings["bootstrap_cohorts"],
        settings["patient_seed"], settings["bootstrap_seed"],
    )
    model = make_model(load(), cohorts, indices, noise, "finite")
    key, init_key = jrandom.split(jrandom.PRNGKey(settings["mcmc_seed"] + index))
    initial = args.init_scale * jrandom.normal(init_key, (args.walkers, 16))
    mcmc = MCMC(
        AIES(
            model,
            randomize_split=True,
            moves={AIES.StretchMove(): 1.0},
        ),
        num_warmup=args.warmup,
        num_samples=args.samples,
        num_chains=args.walkers,
        chain_method="vectorized",
        progress_bar=not args.no_progress,
    )
    started = time.perf_counter()
    mcmc.run(key, init_params={"z_mu": initial[:, :8], "z_w": initial[:, 8:]})
    grouped = mcmc.get_samples(group_by_chain=True)
    flat = mcmc.get_samples()
    output = FIT_DIR / "computational/finite_030_aies.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        z_mu=np.asarray(flat["z_mu"]), z_w=np.asarray(flat["z_w"]),
        walker_z_mu=np.asarray(grouped["z_mu"]),
        walker_z_w=np.asarray(grouped["z_w"]),
        diagnostic_mean_accept_prob=np.asarray(
            mcmc.last_state.inner_state.mean_accept_prob
        ),
        wall_seconds=time.perf_counter() - started,
        corpus_index=index, truth=corpus["truth"], n=corpus["n"],
        replicate=corpus["replicate"], center="finite",
        initialization="reference_neighborhood", sampler="aies",
        move="stretch",
        init_scale=args.init_scale,
        patients=settings["population_patients"],
        bootstraps=settings["bootstrap_cohorts"],
        num_walkers=args.walkers, samples_per_walker=args.samples,
    )
    print("saved", output)


if __name__ == "__main__":
    main()
