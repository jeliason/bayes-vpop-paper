"""Build one emulator training archive per scenario."""

from pathlib import Path

import numpy as np
import pandas as pd

from . import pdac_observables as observables
from .observable_definitions import TARGETS
from prior_data import param_names, param_scales


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/rockfish"
ARMS = {
    "baseline_no_treatment": range(0, 24),
    "clinical_progression": range(24, 25),
    "gvax_neoadjuvant_zheng2022": range(25, 31),
    "gvax_nivo_neoadjuvant_zheng2022": range(31, 38),
}


def scenario_readouts(arm, members, theta):
    df = pd.read_parquet(DATA / f"reduced/train_{arm}.parquet").set_index("sample_index")
    df = df[df["status"] == 0]
    echoed = df[[f"param:{name}" for name in param_names]].to_numpy()
    if not np.allclose(echoed, theta.loc[df.index, param_names]):
        raise ValueError(f"{arm}: reduced rows do not match theta.csv")
    out, derived = {}, {}

    for observable, (time, function) in members:
        if function is None:
            out[observable] = df["sp:tumor_diameter_growth_cm_per_year@0"]
            continue

        if time not in derived:
            states = {name: df[f"sp:{name}@{time:g}"].to_numpy()
                      for name in observables.STATES}
            derived[time] = observables.observables(states)
        out[observable] = function(derived[time])

    return pd.DataFrame(out, index=df.index)


def main():
    targets = list(TARGETS.values())
    theta = pd.read_csv(DATA / "pool/theta.csv", index_col="sample_index")

    for arm, indices in ARMS.items():
        y = scenario_readouts(arm, [(i, targets[i]) for i in indices], theta)
        y = y[np.isfinite(y).all(axis=1)]
        x = theta.loc[y.index, param_names].to_numpy()
        X = np.log(x)
        logit = np.array(param_scales) == "logit"
        X[:, logit] = np.log(x[:, logit] / (1.0 - x[:, logit]))

        path = ROOT / f"artifacts/emulator_data_{arm}.npz"
        np.savez(path, X=X, Y=y.to_numpy(), sample_index=y.index.to_numpy(),
                 observable=np.asarray(list(indices)))
        print(f"saved {path}: X {X.shape}, Y {y.shape}")


if __name__ == "__main__":
    main()
