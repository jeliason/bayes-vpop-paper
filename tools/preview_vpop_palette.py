"""Compare palettes on the existing VPop figure without changing release outputs."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

from tools import plot_manuscript_comparisons as plots
from tools.plot_style import save_figure


def main():
    out = Path('output/previews')
    out.mkdir(parents=True, exist_ok=True)
    original_save = plots.save
    original_colors = plots.BLUE, plots.OCHRE, plots.PLUM
    try:
        for name, colors in (
            ('current', original_colors),
            ('okabe_ito', ('#0072B2', '#E69F00', '#009E73')),
        ):
            plots.BLUE, plots.OCHRE, plots.PLUM = colors

            def preview_save(fig, _name, version=name):
                save_figure(fig, out / f'vpop_palette_{version}.pdf')
                plt.close(fig)

            plots.save = preview_save
            plots.vpop_panels()
    finally:
        plots.save = original_save
        plots.BLUE, plots.OCHRE, plots.PLUM = original_colors

    fig, axes = plt.subplots(1, 2, figsize=(17, 6.8))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=.95, wspace=.02)
    for ax, name, title in zip(axes, ('current', 'okabe_ito'), ('Current', 'Proposed')):
        ax.imshow(mpimg.imread(out / f'vpop_palette_{name}.png'))
        ax.axis('off')
        ax.set_title(title, fontsize=16, pad=8)
    fig.savefig(out / 'vpop_palette_comparison.png', dpi=180, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
