"""Figure style shared by all scripts."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

# Okabe-Ito first, then Paul Tol's muted set, both colour-blind safe.
OKABE_ITO = "#E69F00 #56B4E9 #009E73 #F0E442 #0072B2 #D55E00 #CC79A7 #000000".split()
TOL_MUTED = "#332288 #88CCEE #44AA99 #117733 #999933 #DDCC77 #CC6677 #882255 #AA4499".split()
CATEGORICAL = OKABE_ITO + TOL_MUTED
EXPRESSION_CMAP = "viridis"


def set_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 100,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "svg.fonttype": "none",
        }
    )


def palette_for(categories: list[str]) -> dict[str, str]:
    """Give each category a colour, in the order given."""
    if len(categories) > len(CATEGORICAL):
        raise ValueError(f"{len(categories)} categories but only {len(CATEGORICAL)} colours")
    return dict(zip(categories, CATEGORICAL, strict=False))


def save_figure(fig: plt.Figure, out_dir: str | Path, name: str) -> None:
    """Save a figure as PNG and SVG, then close it.

    Scatter plots with ~100k cells make huge SVGs, so large point clouds are
    rasterised while text and axes stay as vectors.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ax in fig.axes:
        for coll in ax.collections:
            if len(getattr(coll, "get_offsets", lambda: [])()) > 5000:
                coll.set_rasterized(True)
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"{name}.{ext}")
    plt.close(fig)
