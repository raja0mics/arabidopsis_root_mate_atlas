"""Expression summaries over groups of cells."""

import anndata as ad
import numpy as np
import pandas as pd


def _dense(x) -> np.ndarray:
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x)


def group_summary(adata: ad.AnnData, genes: list[str], groupby: list[str]) -> pd.DataFrame:
    """Cells, percent expressing and mean expression for each gene in each group.

    adata.X should be log1p of counts per 10k. mean_log is the mean on that scale and
    mean_cp10k is the mean after expm1, which is what tau needs.
    """
    x = _dense(adata[:, genes].X)
    obs = adata.obs[groupby].reset_index(drop=True)
    rows = []
    for key, idx in obs.groupby(groupby, observed=True).indices.items():
        sub = x[idx]
        key = key if isinstance(key, tuple) else (key,)
        for j, g in enumerate(genes):
            col = sub[:, j]
            rows.append(
                (*key, g, len(idx), 100 * (col > 0).mean(), col.mean(), np.expm1(col).mean())
            )
    cols = [*groupby, "gene_id", "n_cells", "pct_expressing", "mean_log", "mean_cp10k"]
    return pd.DataFrame(rows, columns=cols)


def tau_specificity(means: pd.DataFrame) -> pd.Series:
    """Tau index of Yanai et al. (2005) for each row of a gene x group table.

    0 means the same level everywhere, 1 means expressed in a single group.
    Rows that are zero everywhere get NaN.
    """
    x = means.to_numpy(dtype=float)
    mx = x.max(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        tau = (1 - x / mx).sum(axis=1) / (x.shape[1] - 1)
    tau[mx.ravel() == 0] = np.nan
    return pd.Series(tau, index=means.index, name="tau")
