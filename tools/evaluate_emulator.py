"""Report held-out emulator R2 on the scale used for training."""

from pathlib import Path

import jax.numpy as jnp
import numpy as np

from emulator import ARMS, load, predict
from .observable_definitions import TARGETS
from .train_emulator import transform_outputs


ROOT = Path(__file__).resolve().parents[1]


def main():
    scores = []
    for arm in ARMS:
        network = load(arm)
        data = np.load(ROOT / f"artifacts/emulator_data_{arm}.npz")
        fit = np.load(ROOT / f"artifacts/emulator_{arm}.npz")
        test, observable = fit["test"], fit["observable"]
        scale = float(fit["asinh_scale"]) if "asinh_scale" in fit else 1.0
        observed = transform_outputs(data["Y"][test], observable, scale)
        predicted = transform_outputs(
            np.asarray(predict(network, jnp.asarray(data["X"][test]))),
            observable, scale,
        )
        r2 = 1 - ((observed - predicted) ** 2).sum(0) / (
            (observed - observed.mean(0)) ** 2
        ).sum(0)
        scores.extend(r2)
        for i, value in zip(observable, r2):
            print(f"{i:2d}  {value:7.3f}  {list(TARGETS)[i]}")
    print(f"median {np.median(scores):.3f}  min {np.min(scores):.3f}")


if __name__ == "__main__":
    main()
