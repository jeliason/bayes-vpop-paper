"""Shared manuscript typography, colors, and deterministic vector exports."""
from pathlib import Path

import matplotlib as mpl
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import font_manager

INK = '#30383B'
# Okabe--Ito categorical colors. Preserve legacy constant names so existing
# plots retain their method assignments: blue, orange, and green respectively.
SLATE = '#0072B2'
OCHRE = '#E69F00'
PLUM = '#009E73'
RUST = '#D55E00'
SAGE = '#CC79A7'
PALE = '#BBC4C5'
CONTRACTION = LinearSegmentedColormap.from_list(
    'manuscript_contraction', [RUST, '#F7F5F0', SLATE])


def apply_style():
    # Prefer Palatino; accept its freely available metric-compatible relatives.
    # Fail explicitly rather than silently changing typography on another system.
    for family in ('Palatino', 'Palatino Linotype', 'TeX Gyre Pagella', 'P052'):
        try:
            font_manager.findfont(family, fallback_to_default=False)
        except ValueError:
            continue
        break
    else:
        raise RuntimeError('Install Palatino or TeX Gyre Pagella to render manuscript figures.')
    mpl.rcParams.update({
        'font.family': family,
        'mathtext.fontset': 'custom',
        'mathtext.rm': family,
        'mathtext.it': f'{family}:italic',
        'mathtext.bf': f'{family}:bold',
        'mathtext.fallback': 'stix',
        'font.size': 11,
        'axes.titlesize': 12,
        'axes.titleweight': 'normal',
        'axes.labelsize': 11,
        'axes.labelcolor': INK,
        'axes.edgecolor': INK,
        'axes.linewidth': .7,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.prop_cycle': cycler(color=[SLATE, OCHRE, PLUM, SAGE, RUST]),
        'text.color': INK,
        'xtick.color': INK,
        'ytick.color': INK,
        'xtick.major.width': .7,
        'ytick.major.width': .7,
        'legend.frameon': False,
        'grid.color': '#A9AFAD',
        'grid.linewidth': .5,
        'lines.linewidth': 1.5,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'figure.facecolor': 'white',
        'savefig.facecolor': 'white',
    })


def save_figure(fig, path, dpi=220, **kwargs):
    """Keep PNG previews and embed fonts in the PDF used by LaTeX."""
    path = Path(path)
    kwargs.setdefault('bbox_inches', 'tight')
    fig.savefig(path.with_suffix('.png'), dpi=dpi, **kwargs)
    fig.savefig(path.with_suffix('.pdf'), metadata={
        'CreationDate': None, 'ModDate': None,
        'Creator': 'bayes-vpop-paper manuscript plotting pipeline',
    }, **kwargs)
