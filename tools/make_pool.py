"""Build the canonical prior and QSP input pool."""

from pathlib import Path
import json
import subprocess
import sys


from tools.pdac_source import ROOT, checkout
PDAC = checkout("pdac-paper", "PDAC_PAPER_ROOT")
VPOP = checkout("vpop", "VPOP_ROOT")
N_DESIGN = 131_072
N_SCORE = 8_192
SEED = 2025

sys.path[:0] = [str(PDAC), str(VPOP / "src")]

from campaign.config import load_config
from campaign.stages.prior import build
from vpop.pool import training_pool, write_pool
from vpop.prior import save_prior


def revision(path):
    return subprocess.check_output(
        ["git", "-C", path, "rev-parse", "HEAD"], text=True
    ).strip()


def main():
    prior, _ = build(load_config(PDAC / "campaign/campaign.yaml"))
    pool = training_pool(
        prior, n_design=N_DESIGN, n_score=N_SCORE, seed=SEED
    )

    artifacts = ROOT / "artifacts"
    data = ROOT / "data/rockfish/pool"
    artifacts.mkdir(exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    save_prior(artifacts / "prior.npz", prior)
    write_pool(data / "theta.csv", pool)
    (data / "pool_meta.json").write_text(json.dumps({
        "pdac_paper_commit": revision(PDAC),
        "vpop_commit": revision(VPOP),
        "n_params": prior.n_params,
        "n_design": N_DESIGN,
        "n_score": N_SCORE,
        "n_total": len(pool.theta),
        "seed": SEED,
    }, indent=2) + "\n")
    print(f"saved {prior.n_params} parameters and {len(pool.theta):,} QSP inputs")


if __name__ == "__main__":
    main()
