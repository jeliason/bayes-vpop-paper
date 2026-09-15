"""Build exact diagnosis-eligibility labels from diagnostic evolution runs."""

from pathlib import Path

import numpy as np
import pandas as pd

from prior_data import param_names, param_scales


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/rockfish"
GAMMA = "initial_tumour_diameter"


def main():
    theta = pd.read_csv(DATA / "pool/theta.csv", index_col="sample_index")
    bounds = pd.read_parquet(DATA / "diagnosis_bounds.parquet").set_index(
        "sample_index"
    )
    bounds = bounds[(bounds["status"] == 0) & (bounds["lower_cm"] > 0)]

    raw = theta.loc[bounds.index, param_names].to_numpy()
    X = np.log(raw)
    logit = np.asarray(param_scales) == "logit"
    X[:, logit] = np.log(raw[:, logit] / (1.0 - raw[:, logit]))

    log_gamma = np.log(theta.loc[bounds.index, GAMMA].to_numpy())
    margin = np.minimum(
        log_gamma - np.log(bounds["lower_cm"]),
        np.log(bounds["upper_cm"]) - log_gamma,
    )
    eligible = margin > 0
    path = ROOT / "artifacts/emulator_data_diagnosis_screen.npz"
    np.savez(path, X=X, Y=np.arcsinh(margin.to_numpy())[:, None],
             eligible=eligible.to_numpy(), sample_index=bounds.index.to_numpy(),
             observable=np.array([-1]))
    print(f"saved {path}: {eligible.sum()} of {len(eligible)} eligible")


if __name__ == "__main__":
    main()
