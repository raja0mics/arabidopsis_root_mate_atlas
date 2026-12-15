"""Step 06: build per-gene expression-pattern features for the ML step.

For every gene, the feature vector is its mean log-normalised expression in each
cell type x developmental zone group (groups with >= min_cells cells), z-scored across
groups. z-scoring keeps the *pattern* (where a gene is on) and removes overall level,
so a lowly expressed pathway gene can still resemble a highly expressed one.

Only genes detected (>= min_pct % of cells) in at least one cell type are kept; genes
that are never seen carry no pattern to learn from.

Pseudobulk means are computed with a sparse group-indicator matrix (groups x cells)
times X, so the full matrix is never densified.

Outputs (data/processed/): gene_features.tsv.gz (genes x groups, z-scored),
gene_detection.tsv.gz (max % expressing, top cell type).

Source: Shahan et al. 2022, Dev Cell 57:543-560, doi:10.1016/j.devcel.2022.01.008;
GEO GSE152766.

Usage: python scripts/06_pseudobulk_features.py   (from the repository root)
"""

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from mate_atlas.config import load_config, repo_path


def group_means(x: sp.csr_matrix, labels: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Mean of each column of ``x`` within each label; returns (groups x genes, group sizes)."""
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

    # Detection: % of cells with >0 expression per cell type.
    ct = adata.obs["celltype.anno"].astype(str)
    pct, _ = group_means((x > 0).astype(np.float32), ct)
    pct.columns = genes
    detection = pd.DataFrame(
        {"max_pct": 100 * pct.max(axis=0), "top_celltype": pct.idxmax(axis=0)}
    )
    keep = detection.index[detection["max_pct"] >= ecfg["min_pct"]]
    print(f"Genes detected in >= {ecfg['min_pct']}% of cells of some cell type: "
          f"{len(keep):,} / {len(genes):,}")  # fmt: skip

    # Pattern features: mean log expression per cell type x zone, z-scored per gene.
    group = ct + " | " + adata.obs["time.anno"].astype(str)
    means, sizes = group_means(x, group)
    means.columns = genes
    means = means.loc[sizes[sizes >= mcfg["min_group_cells"]].index, keep].sort_index()
    print(f"Feature groups (cell type | zone with >= {mcfg['min_group_cells']} cells): "
          f"{means.shape[0]}")  # fmt: skip
    feats = means.T
    feats = feats.sub(feats.mean(axis=1), axis=0).div(feats.std(axis=1), axis=0)

    out = repo_path(cfg["paths"]["processed"])
    feats.to_csv(out / "gene_features.tsv.gz", sep="\t", float_format="%.5g")
    detection.loc[keep].to_csv(out / "gene_detection.tsv.gz", sep="\t")
    print(f"Wrote {feats.shape[0]:,} genes x {feats.shape[1]} features")


if __name__ == "__main__":
    main()
