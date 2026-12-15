"""Shared figure style: colour-blind-safe palettes and saving as PNG + SVG."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

# Okabe-Ito (8) followed by Paul Tol "muted" (9): both designed to be colour-blind safe.
# With more than ~8 categories no palette is fully distinguishable, so plots with many
# categories also label them directly or use a legend in the same order.
OKABE_ITO = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7",
             "#000000"]  # fmt: skip
TOL_MUTED = ["#332288", "#88CCEE", "#44AA99", "#117733", "#999933", "#DDCC77", "#CC6677",
             "#882255", "#AA4499"]  # fmt: skip
CATEGORICAL = OKABE_ITO + TOL_MUTED

# Sequential map for expression values (perceptually uniform, colour-blind safe).
EXPRESSION_CMAP = "viridis"


def set_style() -> None:
    """Apply the project-wide matplotlib style (font sizes, no top/right spines, 300 dpi)."""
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
    """Map each category to a colour from :data:`CATEGORICAL`, in the order given."""
    if len(categories) > len(CATEGORICAL):
        raise ValueError(f"{len(categories)} categories but only {len(CATEGORICAL)} colours")
    return dict(zip(categories, CATEGORICAL, strict=False))


def save_figure(fig: plt.Figure, out_dir: str | Path, name: str) -> None:
    """Save ``fig`` as ``<name>.png`` and ``<name>.svg`` in ``out_dir`` and close it.

    Point clouds with more than 5,000 points are rasterized inside the SVG.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Scatter plots of ~100k cells make multi-MB SVGs; rasterize point clouds only,
    # so axes, labels and legends stay vector and files stay small enough for git.
    for ax in fig.axes:
        for coll in ax.collections:
            if len(getattr(coll, "get_offsets", lambda: [])()) > 5000:
                coll.set_rasterized(True)
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"{name}.{ext}")
    plt.close(fig)
