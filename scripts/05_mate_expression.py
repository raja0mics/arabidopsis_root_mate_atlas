"""Step 05: where are the 56 MATE genes expressed in the root?

What it does
  1. For each MATE gene and each cell type (and cell type x developmental zone):
     number of cells, % of cells expressing (>= 1 UMI) and mean log-normalised expression.
  2. Calls a gene "detected" if >= MIN_PCT % of cells express it in at least one cell type.
  3. Specificity across cell types with the tau index (0 = uniform, 1 = one cell type only).
  4. Robustness: for each detected gene, in how many samples is the top cell type the same
     as in the pooled data? Only cell types with >= MIN_CELLS cells in a sample are used.
     A pattern seen in most samples is less likely to be one sample's artefact.

Interpretation limits (also in the README)
  - 10x data miss many lowly expressed transcripts, so "not detected" does not mean
    "not expressed".
  - These are patterns in published labels; any new association is a candidate.

Source: Shahan et al. 2022, Dev Cell 57:543-560, doi:10.1016/j.devcel.2022.01.008;
GEO GSE152766. MATE list: step 04 (Pfam PF01554, 56 full-length genes).

Usage: python scripts/05_mate_expression.py   (from the repository root)
"""

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns

from mate_atlas.config import load_config, repo_path
from mate_atlas.expression import group_summary, tau_specificity
from mate_atlas.plotting import EXPRESSION_CMAP, save_figure, set_style

CITATION = "Data: Shahan et al. 2022 Dev Cell (GEO GSE152766; Data S3 labels)."
ZONE_ORDER = ["Meristem", "Elongation", "Maturation", "Proximal Lateral Root Cap",
              "Distal Lateral Root Cap", "Proximal Columella", "Distal Columella"]  # fmt: skip


def main() -> None:
    cfg = load_config()
    ecfg = cfg["expression"]
    tables = repo_path(cfg["paths"]["tables"])
    figs = repo_path(cfg["paths"]["figures"]) / "05_mate_expression"
    set_style()

    # 56 full-length MATEs from step 04, labelled with known names where available.
    mates = pd.read_csv(tables / "04_mate_genes.tsv", sep="\t")
    mates = mates[~mates["likely_fragment"]].copy()
    names = {m["gene_id"]: m["symbol"] for m in cfg["mate"]["known_mates"]}
    mates["label"] = [names.get(g, s if s != g else g) for g, s in
                      zip(mates.gene_id, mates.symbol, strict=True)]  # fmt: skip
    label = dict(zip(mates.gene_id, mates.label, strict=True))
    genes = mates["gene_id"].tolist()

    full = ad.read_h5ad(repo_path(cfg["processed"]["wt_atlas_embedded"]), backed="r")
    adata = full[:, genes].to_memory()
    print(adata)

    # --- 1. summaries ----------------------------------------------------------------
    by_ct = group_summary(adata, genes, ["celltype.anno"])
    by_ct_zone = group_summary(adata, genes, ["celltype.anno", "time.anno"])
    by_ct_zone = by_ct_zone[by_ct_zone["n_cells"] >= ecfg["min_cells"]]
    by_sample = group_summary(adata, genes, ["orig.ident", "celltype.anno"])
    by_sample = by_sample[by_sample["n_cells"] >= ecfg["min_cells"]]
    for df in (by_ct, by_ct_zone):
        df.insert(0, "label", df["gene_id"].map(label))
    by_ct.to_csv(tables / "05_mate_by_celltype.tsv", sep="\t", index=False)
    by_ct_zone.to_csv(tables / "05_mate_by_celltype_zone.tsv", sep="\t", index=False)

    # --- 2-4. detection, specificity, per-sample agreement ------------------------------
    pct = by_ct.pivot(index="gene_id", columns="celltype.anno", values="pct_expressing")
    cp10k = by_ct.pivot(index="gene_id", columns="celltype.anno", values="mean_cp10k")
    spec = pd.DataFrame(
        {
            "label": pct.index.map(label),
            "max_pct_expressing": pct.max(axis=1),
            "top_celltype": cp10k.idxmax(axis=1),
            "tau_celltype": tau_specificity(cp10k),
        }
    )
    spec["detected"] = spec["max_pct_expressing"] >= ecfg["min_pct"]
    zone_cp = by_ct_zone.copy()
    top_zone = zone_cp.loc[zone_cp.groupby("gene_id")["mean_cp10k"].idxmax()]
    spec["top_celltype_zone"] = top_zone.set_index("gene_id")[["celltype.anno", "time.anno"]].agg(
        " | ".join, axis=1
    )

    # A sample only votes for a gene if the gene is seen in that sample at all.
    expressed = by_sample[by_sample.groupby(["orig.ident", "gene_id"])["mean_cp10k"]
                          .transform("max") > 0]  # fmt: skip
    per_sample_top = expressed.loc[
        expressed.groupby(["orig.ident", "gene_id"])["mean_cp10k"].idxmax()
    ].set_index(["gene_id", "orig.ident"])["celltype.anno"]
    agree, voters = {}, {}
    for g in genes:
        tops = per_sample_top.xs(g, level="gene_id") if g in per_sample_top.index else []
        voters[g] = len(tops)
        agree[g] = (tops == spec.loc[g, "top_celltype"]).mean() if len(tops) else np.nan
    spec["sample_agreement_top_celltype"] = pd.Series(agree)
    spec["n_samples_expressing"] = pd.Series(voters)
    spec.loc[~spec["detected"], "sample_agreement_top_celltype"] = np.nan
    spec = spec.sort_values(["detected", "tau_celltype"], ascending=[False, False])
    spec.to_csv(tables / "05_mate_specificity.tsv", sep="\t")
    det = spec[spec["detected"]]
    print(f"Detected in >= {ecfg['min_pct']}% of cells of some cell type: {len(det)}/{len(spec)}")
    print(det.round(3).to_string())

    # --- figures ------------------------------------------------------------------------
    order = det.sort_values(["top_celltype", "tau_celltype"], ascending=[True, False]).index
    adata.var["label"] = adata.var_names.map(label)
    dp = sc.pl.dotplot(adata, var_names=list(order), groupby="celltype.anno",
                       cmap=EXPRESSION_CMAP, standard_scale="var", show=False,
                       colorbar_title="mean expr.\n(scaled per gene)",
                       size_title="% cells\nexpressing", return_fig=True)  # fmt: skip
    dp.make_figure()
    ax = dp.get_axes()["mainplot_ax"]
    ax.set_xticklabels([label[g] for g in order], rotation=90)
    ax.set_xlabel(f"MATE gene (detected in >= {ecfg['min_pct']}% of cells of a cell type)")
    ax.set_ylabel("Authors' cell type")
    dp.fig.text(0, -0.25, CITATION, fontsize=7)
    save_figure(dp.fig, figs, "dotplot_mates_by_celltype")

    # Heatmap: gene x (cell type | zone), z-scored per gene on mean log expression.
    hz = by_ct_zone[by_ct_zone["gene_id"].isin(order)].copy()
    hz["zone_rank"] = hz["time.anno"].map({z: i for i, z in enumerate(ZONE_ORDER)})
    hz = hz.sort_values(["celltype.anno", "zone_rank"])
    hz["group"] = hz["celltype.anno"].astype(str) + " | " + hz["time.anno"].astype(str)
    mat = hz.pivot(index="gene_id", columns="group", values="mean_log")
    mat = mat[hz["group"].drop_duplicates()].loc[order]
    z = mat.sub(mat.mean(axis=1), axis=0).div(mat.std(axis=1).replace(0, np.nan), axis=0)
    fig, ax = plt.subplots(figsize=(14, 0.22 * len(order) + 3))
    sns.heatmap(z, cmap="RdBu_r", center=0, vmin=-3, vmax=3, ax=ax,
                yticklabels=[label[g] for g in z.index],
                cbar_kws={"label": "z-score of mean log(1 + CP10k)\n(per gene)"})  # fmt: skip
    ax.set_xlabel(f"Cell type | developmental zone (groups with >= {ecfg['min_cells']} cells)")
    ax.set_ylabel("MATE gene")
    fig.text(0, -0.22, CITATION, fontsize=7)  # below the long rotated group labels
    save_figure(fig, figs, "heatmap_mates_celltype_zone")

    # Specificity vs detection, to show which patterns are both specific and well supported.
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sc_ = ax.scatter(det["max_pct_expressing"], det["tau_celltype"],
                     c=det["sample_agreement_top_celltype"], cmap=EXPRESSION_CMAP,
                     vmin=0, vmax=1, s=25, edgecolor="k", linewidth=0.3)  # fmt: skip
    for g, r in det.iterrows():
        if g in names or r["tau_celltype"] > 0.8 or r["max_pct_expressing"] > 20:
            ax.annotate(r["label"], (r["max_pct_expressing"], r["tau_celltype"]), fontsize=6,
                        xytext=(3, 2), textcoords="offset points")  # fmt: skip
    ax.set_xscale("log")
    ax.set_xlabel("Max % of cells expressing (best cell type, log scale)")
    ax.set_ylabel("Cell-type specificity (tau)")
    fig.colorbar(sc_, ax=ax, label="Fraction of samples with the\nsame top cell type")
    fig.text(0, -0.04, CITATION, fontsize=7)
    save_figure(fig, figs, "scatter_mate_specificity")


if __name__ == "__main__":
    main()
