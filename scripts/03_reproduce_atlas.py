"""Step 03: reproduce known results of the root atlas before making any new claim.

Checks, in order
  1. Cell types: an unsupervised embedding of our rebuilt counts separates the
     authors' cell types (UMAP coloured by celltype.anno), and Leiden clusters agree
     with the authors' labels (adjusted Rand index, ARI).
  2. Marker genes with well-established expression land in the expected cell type
     (for example SCR in endodermis, WOX5 in the quiescent centre).
  3. FRD3 (AT3G08040) is expressed mainly in stele/pericycle cells
     (Green & Rogers 2004; Durrett et al. 2007).
  4. TT12 (AT3G59030), a seed-coat MATE, is largely absent from the root.

Preprocessing choices (and why)
  - normalize_total to 10,000 + log1p: the standard scanpy library-size correction.
  - 3,000 highly variable genes chosen per sample (batch_key) so one sample cannot
    dominate the gene selection.
  - 50 PCs, 30 neighbours: common defaults for ~100k cells.
  - No batch integration in this first pass: the question is whether the authors'
    labels are recoverable at all; per-sample mixing is shown in a UMAP by sample.
  - Fixed seed (config: seed) for PCA, neighbours, UMAP and Leiden.

Source: Shahan et al. 2022, Dev Cell 57:543-560, doi:10.1016/j.devcel.2022.01.008;
GEO GSE152766.

Usage: python scripts/03_reproduce_atlas.py   (from the repository root)
"""

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.metrics import adjusted_rand_score

from mate_atlas.config import load_config, repo_path
from mate_atlas.plotting import EXPRESSION_CMAP, palette_for, save_figure, set_style

CITATION = "Data: Shahan et al. 2022 Dev Cell (GEO GSE152766; Data S3 labels)."


def gene_summary(adata: ad.AnnData, gene_id: str, groupby: str) -> pd.DataFrame:
    """Per group: n cells, % of cells with >0 counts, and mean log-normalised expression."""
    x = adata[:, gene_id].X
    x = np.asarray(x.todense()).ravel() if hasattr(x, "todense") else np.asarray(x).ravel()
    df = pd.DataFrame({"group": adata.obs[groupby].to_numpy(), "x": x})
    out = df.groupby("group", observed=True)["x"].agg(
        n_cells="size", pct_expressing=lambda v: 100 * (v > 0).mean(), mean_log_expr="mean"
    )
    return out.sort_values("pct_expressing", ascending=False)


def main() -> None:
    cfg = load_config()
    seed = cfg["seed"]
    figs = repo_path(cfg["paths"]["figures"]) / "03_reproduce_atlas"
    tables = repo_path(cfg["paths"]["tables"])
    set_style()

    adata = ad.read_h5ad(repo_path(cfg["processed"]["wt_atlas_counts"]))
    print(adata)

    # --- preprocessing -------------------------------------------------------------
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=3000, batch_key="orig.ident")
    hvg = adata[:, adata.var["highly_variable"]].copy()
    sc.pp.scale(hvg, max_value=10)
    sc.pp.pca(hvg, n_comps=50, random_state=seed)
    sc.pp.neighbors(hvg, n_neighbors=30, random_state=seed)
    sc.tl.umap(hvg, random_state=seed)
    sc.tl.leiden(hvg, resolution=1.0, random_state=seed, flavor="igraph", n_iterations=2)
    adata.obsm["X_pca"] = hvg.obsm["X_pca"]
    adata.obsm["X_umap"] = hvg.obsm["X_umap"]
    adata.obs["leiden"] = hvg.obs["leiden"]
    del hvg

    # --- 1. cell types recovered? -----------------------------------------------------
    ari = adjusted_rand_score(adata.obs["celltype.anno"], adata.obs["leiden"])
    n_clusters = adata.obs["leiden"].nunique()
    # ARI penalises one cell type split over several clusters (e.g. by zone); purity does not.
    # Purity = for each cluster, the fraction of its cells carrying its most common label.
    xtab = pd.crosstab(adata.obs["leiden"], adata.obs["celltype.anno"])
    purity = xtab.max(axis=1) / xtab.sum(axis=1)
    print(f"Leiden clusters: {n_clusters}; ARI vs authors' celltype.anno: {ari:.3f}; "
          f"median cluster purity: {purity.median():.3f}")  # fmt: skip

    for key, title in [
        ("celltype.anno", "Authors' cell types"),
        ("time.anno", "Authors' developmental zones"),
        ("orig.ident", "Sample"),
    ]:
        cats = list(adata.obs[key].cat.categories)
        fig, ax = plt.subplots(figsize=(6.5, 5))
        sc.pl.umap(adata, color=key, palette=palette_for(cats), ax=ax, show=False,
                   title=f"{title} (n = {adata.n_obs:,} cells)", size=1)  # fmt: skip
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        fig.text(0, -0.02, CITATION, fontsize=7)
        save_figure(fig, figs, f"umap_{key.replace('.', '_')}")

    # --- 2. known markers -------------------------------------------------------------
    markers = cfg["known_markers"]
    marker_ids = [m["gene_id"] for m in markers]
    labels = {m["gene_id"]: f"{m['symbol']} ({m['expected'][0]})" for m in markers}
    dp = sc.pl.dotplot(adata, var_names=marker_ids, groupby="celltype.anno",
                       standard_scale="var", cmap=EXPRESSION_CMAP, show=False,
                       colorbar_title="mean expr.\n(scaled per gene)",
                       size_title="% cells\nexpressing", return_fig=True)  # fmt: skip
    dp.make_figure()
    ax = dp.get_axes()["mainplot_ax"]
    ax.set_xticklabels([labels[g] for g in marker_ids], rotation=90)
    ax.set_xlabel("Known marker gene (expected cell type)")
    ax.set_ylabel("Authors' cell type")
    # Caption placed well below the rotated gene labels so they do not overlap.
    dp.fig.text(0, -0.3, CITATION, fontsize=7)
    save_figure(dp.fig, figs, "dotplot_known_markers")

    marker_rows = []
    for m in markers:
        s = gene_summary(adata, m["gene_id"], "celltype.anno")
        top = s["mean_log_expr"].idxmax()
        marker_rows.append(dict(symbol=m["symbol"], gene_id=m["gene_id"],
                                expected="; ".join(m["expected"]), top_celltype_by_mean=top,
                                matches=top in m["expected"]))  # fmt: skip
    marker_table = pd.DataFrame(marker_rows)
    marker_table.to_csv(tables / "03_known_marker_check.tsv", sep="\t", index=False)
    print(marker_table.to_string(index=False))

    # --- 3-4. FRD3 and TT12 -------------------------------------------------------------
    for gene in cfg["reproduce_genes"]:
        for groupby in ["celltype.anno", "time.anno"]:
            s = gene_summary(adata, gene["gene_id"], groupby)
            s.to_csv(tables / f"03_{gene['symbol']}_by_{groupby.split('.')[0]}.tsv", sep="\t")
            print(f"\n{gene['symbol']} ({gene['gene_id']}) by {groupby}\n{s.round(3).to_string()}")

    ids = [g["gene_id"] for g in cfg["reproduce_genes"]]
    fig, axes = plt.subplots(1, len(ids), figsize=(5.5 * len(ids), 4.5))
    for ax, g in zip(axes, cfg["reproduce_genes"], strict=True):
        sc.pl.umap(adata, color=g["gene_id"], cmap=EXPRESSION_CMAP, ax=ax, show=False,
                   size=1, sort_order=True, vmin=0,
                   title=f"{g['symbol']} ({g['gene_id']})",
                   colorbar_loc="right")  # fmt: skip
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
    fig.text(0, -0.02, f"Colour: log(1 + counts per 10k). {CITATION}", fontsize=7)
    save_figure(fig, figs, "umap_FRD3_TT12")

    dp = sc.pl.dotplot(adata, var_names=ids, groupby="celltype.anno", cmap=EXPRESSION_CMAP,
                       show=False, colorbar_title="mean log(1 + CP10k)",
                       size_title="% cells\nexpressing", return_fig=True)  # fmt: skip
    dp.make_figure()
    ax = dp.get_axes()["mainplot_ax"]
    ax.set_xticklabels([g["symbol"] for g in cfg["reproduce_genes"]], rotation=0)
    ax.set_xlabel("MATE gene")
    ax.set_ylabel("Authors' cell type")
    gene_ids = ", ".join(f"{g['symbol']} = {g['gene_id']}" for g in cfg["reproduce_genes"])
    dp.fig.text(0, -0.05, f"{gene_ids}. {CITATION}", fontsize=7)
    save_figure(dp.fig, figs, "dotplot_FRD3_TT12")

    pd.DataFrame(
        [
            dict(
                n_cells=adata.n_obs,
                n_leiden_clusters=n_clusters,
                ari_vs_celltype_anno=ari,
                median_cluster_purity=purity.median(),
                min_cluster_purity=purity.min(),
            )
        ]
    ).to_csv(tables / "03_clustering_agreement.tsv", sep="\t", index=False)

    out = repo_path(cfg["processed"]["wt_atlas_embedded"])
    adata.write_h5ad(out, compression="gzip")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
