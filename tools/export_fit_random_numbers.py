"""Save the frozen patient and cohort draws used by reduced inference."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
import model_reduced as model


output = Path(__file__).parents[1] / "artifacts/reduced_random_numbers.npz"
arrays = {f"cohort_{i}": np.asarray(x)
          for i, x in enumerate(model.resample_uniforms)}
np.savez_compressed(output, eps=np.asarray(model.eps), **arrays)
print(f"saved {output} ({output.stat().st_size / 2**20:.1f} MiB)")
