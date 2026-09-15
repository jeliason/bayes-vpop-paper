import unittest

import jax.numpy as jnp
import numpy as np
from jax import random
from numpyro.infer.ensemble import EnsembleSampler


class _SplitProbe(EnsembleSampler):
    def __init__(self):
        super().__init__(
            potential_fn=lambda z: jnp.array(0.0),
            randomize_split=False,
            init_strategy=None,
        )

    def init_inner_state(self, rng_key):
        return jnp.array(0)

    def update_active_chains(self, active, inactive, inner_state):
        return active + jnp.mean(inactive, axis=0), inner_state


class AiesRegressionTest(unittest.TestCase):
    def test_ensemble_halves_reference_each_other(self):
        sampler = _SplitProbe()
        initial = jnp.array([[1.0], [2.0], [10.0], [20.0]])
        keys = random.split(random.key(0), 4)
        state = sampler.init(keys, 0, init_params=initial)

        updated = sampler.sample(state, (), {}).z

        expected = jnp.array([[16.0], [17.0], [26.5], [36.5]])
        np.testing.assert_allclose(updated, expected)


if __name__ == "__main__":
    unittest.main()
