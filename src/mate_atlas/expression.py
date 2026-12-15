"""Summaries of gene expression across groups of cells (cell types, zones, samples)."""

import anndata as ad
import numpy as np
import pandas as pd


def _dense(x) -> np.ndarray:
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x)


def group_summary(adata: ad.AnnData, genes: list[str], groupby: list[str]) -> pd.DataFrame:
    """Per group and gene: number of cells, % of cells with expression > 0, and mean expression.

    ``adata.X`` must hold log1p(counts per 10k). ``mean_cp10k`` is the mean on the linear
    scale (expm1), which is what the specificity index needs; ``mean_log`` is what dot
    plots show.

    Returns a long table with columns ``groupby + [gene_id, n_cells, pct_expressing,
    mean_log, mean_cp10k]``.
    """
    x = _dense(adata[:, genes].X)
    obs = adata.obs[groupby].reset_index(drop=True)
    rows = []
    for key, idx in obs.groupby(groupby, observed=True).indices.items():
        sub = x[idx]
        key = key if isinstance(key, tuple) else (key,)
        for j, g in enumerate(genes):
            rows.append(
                (*key, g, len(idx), 100 * (sub[:, j] > 0).mean(), sub[:, j].mean(),
                 np.expm1(sub[:, j]).mean())
            )  # fmt: skip
    cols = [*groupby, "gene_id", "n_cells", "pct_expressing", "mean_log", "mean_cp10k"]
    return pd.DataFrame(rows, columns=cols)


def tau_specificity(means: pd.DataFrame) -> pd.Series:
    """Tau tissue-specificity index (Yanai et al. 2005) for each row of a gene x group table.

    tau = sum(1 - x_i / max(x)) / (n - 1), on non-negative linear-scale means.
    0 = equal in all groups, 1 = expressed in exactly one group. Rows with max 0 give NaN.
    """
    x = means.to_numpy(dtype=float)
    mx = x.max(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        tau = (1 - x / mx).sum(axis=1) / (x.shape[1] - 1)
    tau[mx.ravel() == 0] = np.nan
    return pd.Series(tau, index=means.index, name="tau")
