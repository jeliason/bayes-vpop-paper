"""Plot released benchmark emulator accuracy on its held-out test patients."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from small_benchmark import OUTPUT_LABELS
from small_emulator import load, predict
from tools.plot_style import apply_style, save_figure, SLATE


def main(output_dir=None):
    root = Path(__file__).resolve().parents[1]
    release = json.loads((root / 'manuscript/release.json').read_text())['primary_emulator']
    path = root / release['path']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == release['sha256']
    with np.load(path) as data:
        test = data['test']
        assert not np.intersect1d(test, data['train']).size
        assert not np.intersect1d(test, data['validation']).size
        exact = data['Y'][test]
        emulated = np.asarray(predict(load(path), data['X'][test]))
        standardized_rmse = np.sqrt(np.mean(((emulated-exact)/data['y_sd'])**2, axis=0))
    archived = json.loads((root / release['metrics']).read_text())
    np.testing.assert_allclose(standardized_rmse,
                               [archived['standardized_rmse'][str(k)] for k in OUTPUT_LABELS],
                               rtol=1e-4, atol=1e-6)
    out = Path(output_dir) if output_dir is not None else root / 'output'
    out.mkdir(parents=True, exist_ok=True)
    apply_style()
    states = ('effector_cells', 'tumor_cells', 'il2')
    scenarios = ('untreated', 'adoptive', 'adoptive_il2')
    for day in (15, 20):
        fig, axes = plt.subplots(3, 3, figsize=(7.6, 7.1))
        fig.subplots_adjust(left=.13, right=.98, bottom=.09, top=.94, hspace=.32, wspace=.32)
        for row, (scenario, label) in enumerate(zip(scenarios, ('Untreated', 'Adoptive-cell', 'Combination'))):
            for col, state in enumerate(states):
                ax = axes[row, col]
                j = OUTPUT_LABELS.index((scenario, float(day), state))
                x, y = exact[:, j], emulated[:, j]
                lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
                padding = .04*(hi-lo)
                limits = (lo-padding, hi+padding)
                ax.plot(limits, limits, color='.5', lw=.8, zorder=0)
                ax.scatter(x, y, color=SLATE, s=4, alpha=.2, linewidths=0, rasterized=True)
                ax.set(xlim=limits, ylim=limits, aspect='equal')
                ax.tick_params(labelsize=9)
                if row == 0:
                    ax.set_title(('Effector cells', 'Tumor cells', 'IL-2')[col], fontsize=12)
                if col == 0:
                    ax.set_ylabel(label+'\nEmulated', fontsize=11)
                if row == 2:
                    ax.set_xlabel('Exact ODE', fontsize=11)
        save_figure(fig, out / f'emulator_accuracy_day{day}.pdf')
        plt.close(fig)
    (out / 'emulator_accuracy.json').write_text(json.dumps({
        'emulator': release['path'], 'emulator_sha256': release['sha256'],
        'test_patients': len(test), 'scale': 'log10(1 + state)',
        'standardized_rmse': dict(zip(map(str, OUTPUT_LABELS), map(float, standardized_rmse))),
        'disjoint_from_training_and_validation': True,
    }, indent=2)+'\n')
    print(f'Validated {len(test)} held-out patients; all output errors reproduce the archived metrics.')


if __name__ == '__main__':
    main()
