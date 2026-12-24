"""Build the expression-pattern features used by the ML step.

Each gene gets its mean log expression in every cell type x zone group with at least
min_group_cells cells, z-scored across groups. Z-scoring keeps where a gene is on and
drops how high it is, so a weak pathway gene can still look like a strong one.
Genes not detected in any cell type are left out.

The group means come from a sparse indicator matrix times X, so the full matrix is
never made dense.

Shahan et al. 2022, Dev Cell 57:543-560, doi:10.1016/j.devcel.2022.01.008; GEO GSE152766
"""

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from mate_atlas.config import load_config, repo_path


def group_means(x: sp.csr_matrix, labels: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Column means of x within each label, plus the size of each group."""
    codes, uniques = pd.factorize(labels)
    ind = sp.csr_matrix(
        (np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(len(uniques), len(codes))
    )
    sizes = np.asarray(ind.sum(axis=1)).ravel()
    means = sp.diags(1 / sizes) @ ind @ x
    return pd.DataFrame(means.toarray(), index=uniques), pd.Series(sizes, index=uniques)


def main() -> None:
    cfg = load_config()
    mcfg, ecfg = cfg["ml"], cfg["expression"]
    adata = ad.read_h5ad(repo_path(cfg["processed"]["wt_atlas_embedded"]))
    x = adata.X.tocsr()
    genes = adata.var_names

    ct = adata.obs["celltype.anno"].astype(str)
    pct, _ = group_means((x > 0).astype(np.float32), ct)
    pct.columns = genes
    detection = pd.DataFrame(
        {"max_pct": 100 * pct.max(axis=0), "top_celltype": pct.idxmax(axis=0)}
    )
    keep = detection.index[detection["max_pct"] >= ecfg["min_pct"]]
    print(f"Genes detected in >= {ecfg['min_pct']}% of cells of some cell type: {len(keep):,}")

    group = ct + " | " + adata.obs["time.anno"].astype(str)
    means, sizes = group_means(x, group)
    means.columns = genes
    means = means.loc[sizes[sizes >= mcfg["min_group_cells"]].index, keep].sort_index()
    print(f"Cell type | zone groups with >= {mcfg['min_group_cells']} cells: {means.shape[0]}")
    feats = means.T
    feats = feats.sub(feats.mean(axis=1), axis=0).div(feats.std(axis=1), axis=0)

    out = repo_path(cfg["paths"]["processed"])
    feats.to_csv(out / "gene_features.tsv.gz", sep="\t", float_format="%.5g")
    detection.loc[keep].to_csv(out / "gene_detection.tsv.gz", sep="\t")
    print(f"Wrote {feats.shape[0]:,} genes x {feats.shape[1]} features")


if __name__ == "__main__":
    main()
