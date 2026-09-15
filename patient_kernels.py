"""Fixed standardized draws from the diagnosed reference population."""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pandas as pd

from prior_data import held_parameter_indices, param_names, param_scales


N_PATIENTS = 2000
DATA = Path(__file__).parent / "data/rockfish/selected_flow"


def load():
    theta = pd.read_csv(DATA / "pool/theta.csv", index_col="sample_index")
    status = pd.read_parquet(
        DATA / "reduced/train_baseline_no_treatment.parquet",
        columns=["sample_index", "status"],
    ).set_index("sample_index")["status"]
    theta = theta.loc[status.index[status == 0], param_names].to_numpy(float)

    x = np.log(theta)
    bounded = np.asarray(param_scales) == "logit"
    x[:, bounded] = np.log(theta[:, bounded] / (1 - theta[:, bounded]))

    center = np.median(x, axis=0)
    scale = np.std(x, axis=0, ddof=1)
    if not np.all(np.isfinite(x)) or np.any(scale <= 0):
        raise ValueError("eligible patient kernels are not finite and variable")

    rows = np.random.default_rng(10).choice(len(x), N_PATIENTS, replace=False)
    eps = (x[rows] - center) / scale
    return jnp.asarray(eps), jnp.asarray(x[rows][:, held_parameter_indices])


eps, held_vartheta = load()
