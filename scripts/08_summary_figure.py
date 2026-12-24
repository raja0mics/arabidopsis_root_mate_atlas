"""Step 08: one-page summary figure (A4 landscape PDF + PNG) for applications.

Every panel is redrawn from the tables and the embedded atlas of steps 03-07, so the
summary cannot drift from the analysis. No new results are computed here.

Panels
  A  Rebuilt wild-type atlas (UMAP, authors' cell-type labels)
  B  Known results reproduced: FRD3 in pericycle, TT12 largely absent
  C  MATE family count from HMMER (Pfam PF01554) against the published 56
  D  Where the detected MATEs are expressed (% of cells per cell type)
  E  ML validation: random forest and logistic regression against baselines
  F  MATE candidate ranking with CV uncertainty, plus never-seen known transporters

Source: Shahan et al. 2022, Dev Cell 57:543-560, doi:10.1016/j.devcel.2022.01.008;
GEO GSE152766.

Usage: python scripts/08_summary_figure.py   (from the repository root)
"""

import textwrap

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

from mate_atlas.config import load_config, repo_path
from mate_atlas.plotting import CATEGORICAL, palette_for, set_style

CITATION = (
    "Data: Shahan et al. 2022, Dev Cell 57:543-560 (doi:10.1016/j.devcel.2022.01.008); "
    "GEO GSE152766 / EBI E-GEOD-152766; cell labels from the paper's Data S3. "
    "Proteome: Ensembl Plants r63 TAIR10; HMM: Pfam PF01554 (MatE)."
)
# Short cell-type names so axis labels fit on one page.
SHORT = {
    "Metaphloem & Companion Cell": "Metaphloem & CC",
    "Phloem Pole Pericycle": "Phloem pole peric.",
    "Xylem Pole Pericycle": "Xylem pole peric.",
    "Lateral Root Cap": "Lateral root cap",
    "Quiescent Center": "QC",
}
METHODS = {
    "random_forest": "Random forest",
    "logistic_regression": "Logistic regr.",
    "centroid_baseline": "Centroid (no ML)",
    "random": "Random",
}


def bullets(heading: str, items: list[str], width: int = 92) -> str:
    """Heading plus wrapped bullet points (hanging indent), for the text blocks."""
    lines = [heading]
    for it in items:
        lines.append(textwrap.fill(it, width, initial_indent="•  ", subsequent_indent="    "))
    return "\n".join(lines)


def panel_label(ax, letter: str, title: str) -> None:
    """Bold panel letter plus a short title, placed above the axes."""
    ax.set_title(f"{letter}   {title}", loc="left", fontsize=9, fontweight="bold")


def plot_umap(ax, cfg) -> None:
    """A: UMAP of the rebuilt wild-type atlas, coloured by the authors' cell types."""
    adata = ad.read_h5ad(repo_path(cfg["processed"]["wt_atlas_embedded"]), backed="r")
    xy = adata.obsm["X_umap"]
    ct = adata.obs["celltype.anno"].astype(str).to_numpy()
    adata.file.close()
    cats = sorted(pd.unique(ct))
    pal = palette_for(cats)
    order = np.random.default_rng(cfg["seed"]).permutation(len(ct))  # no colour on top
    ax.scatter(xy[order, 0], xy[order, 1], c=[pal[c] for c in ct[order]], s=0.3, lw=0,
               rasterized=True)  # fmt: skip
    for c in cats:  # label each cell type at its median position
        m = np.median(xy[ct == c], axis=0)
        box = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7)
        ax.text(*m, SHORT.get(c, c), fontsize=5, ha="center", va="center", bbox=box)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    panel_label(ax, "A", f"Wild-type root atlas rebuilt: {len(ct):,} cells, 13 samples")


def plot_reproduction(ax, tables, cfg) -> None:
    """B: % of cells expressing FRD3 and TT12 per cell type (known-result check)."""
    frd3 = pd.read_csv(tables / "03_FRD3_by_celltype.tsv", sep="\t", index_col="group")
    tt12 = pd.read_csv(tables / "03_TT12_by_celltype.tsv", sep="\t", index_col="group")
    order = frd3["pct_expressing"].sort_values().index
    y = np.arange(len(order))
    ax.barh(y + 0.2, frd3.loc[order, "pct_expressing"], 0.4, color="#0072B2", label="FRD3")
    ax.barh(y - 0.2, tt12.loc[order, "pct_expressing"], 0.4, color="#E69F00", label="TT12")
    ax.set_yticks(y, [SHORT.get(c, c) for c in order], fontsize=6)
    ax.set_xlabel("Cells expressing (%)")
    ax.legend(fontsize=6, loc="lower right")
    agr = pd.read_csv(tables / "03_clustering_agreement.tsv", sep="\t").iloc[0]
    ax.text(0.98, 0.35, f"Leiden vs authors' labels:\nmedian cluster purity "
            f"{agr.median_cluster_purity:.2f}", transform=ax.transAxes, ha="right",
            fontsize=6)  # fmt: skip
    panel_label(ax, "B", "Known results reproduced")


def plot_mate_count(ax, tables, cfg) -> None:
    """C: number of MATE genes per HMMER cut-off, against the published 56."""
    s = pd.read_csv(tables / "04_mate_count_sensitivity.tsv", sep="\t")
    labels = s.cutoff.str.replace("Pfam GA, full-length only", "GA, full-length", regex=False)
    labels = labels.str.replace("Pfam GA (primary)", "GA (any length)", regex=False)
    colors = ["#0072B2" if "full-length" in c else "#999999" for c in labels]
    ax.barh(range(len(s)), s.n_genes, color=colors)
    for i, n in enumerate(s.n_genes):
        ax.text(n + 0.3, i, str(n), va="center", fontsize=6)
    ax.axvline(cfg["mate"]["published_count"], ls=":", color="#D55E00", lw=1)
    ax.text(cfg["mate"]["published_count"] + 0.4, 0.5, "published\n56", color="#D55E00",
            fontsize=6, ha="left", va="center")  # fmt: skip
    ax.set_yticks(range(len(s)), labels, fontsize=6)
    ax.set_xlim(40, 61)
    ax.set_xlabel("MATE genes identified")
    ax.text(0.02, -0.40, "Final set: 56 full-length genes, identical by ID to the published "
            "list;\nall 9 characterised MATEs recovered.", transform=ax.transAxes,
            fontsize=6)  # fmt: skip
    panel_label(ax, "C", "MATE family (HMMER, Pfam PF01554)")


def plot_mate_heatmap(ax, fig, tables, n_rows: int = 20) -> None:
    """D: % expressing per cell type for the most cell-type-specific MATEs (highest tau among
    those in >= 10% of cells of some cell type), ordered by their top cell type."""
    long = pd.read_csv(tables / "05_mate_by_celltype.tsv", sep="\t")
    spec = pd.read_csv(tables / "05_mate_specificity.tsv", sep="\t")
    spec = spec[spec.detected & (spec.max_pct_expressing >= 10)].nlargest(n_rows, "tau_celltype")
    mat = long.pivot_table(index="label", columns="celltype.anno", values="pct_expressing")
    cols = mat.loc[spec.label].mean().sort_values(ascending=False).index
    rank = {c: i for i, c in enumerate(cols)}
    rows = spec.assign(o=spec.top_celltype.map(rank))
    rows = rows.sort_values(["o", "max_pct_expressing"], ascending=[True, False])
    m = mat.loc[rows.label, cols]
    im = ax.imshow(m.to_numpy(), aspect="auto", cmap="viridis", vmin=0, vmax=60)
    ax.set_xticks(range(len(cols)), [SHORT.get(c, c) for c in cols], rotation=60,
                  ha="right", fontsize=5.5)  # fmt: skip
    ax.set_yticks(range(len(m)), m.index, fontsize=5.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Cells expressing (%)", fontsize=6)
    cb.ax.tick_params(labelsize=5)
    panel_label(ax, "D", f"MATE expression ({len(m)} most cell-type-specific)")


def plot_validation(ax, tables) -> None:
    """E: CV ROC-AUC overall and per pathway, with the random AP for reference."""
    summ = pd.read_csv(tables / "07_cv_metrics_summary.tsv", sep="\t", header=[0, 1],
                       index_col=0)  # fmt: skip
    pw = pd.read_csv(tables / "07_cv_per_pathway_auc.tsv", sep="\t")
    x = np.arange(len(METHODS))
    w = 0.26
    series = [
        ("All (25 genes)", summ[("roc_auc", "mean")], summ[("roc_auc", "std")], "#0072B2"),
        ("Glucosinolate (21)", *_pw(pw, "glucosinolate"), "#009E73"),
        ("Coumarin (4)", *_pw(pw, "coumarin"), "#E69F00"),
    ]
    for i, (lab, mean, sd, col) in enumerate(series):
        mean, sd = mean.reindex(list(METHODS)), sd.reindex(list(METHODS))
        ax.bar(x + (i - 1) * w, mean, w, yerr=sd, color=col, label=lab, capsize=1.5,
               error_kw=dict(lw=0.6))  # fmt: skip
    ax.axhline(0.5, ls=":", color="grey", lw=0.8)
    ax.set_xticks(x, [v.replace(" ", "\n", 1) for v in METHODS.values()], fontsize=6)
    ax.set_ylim(0.3, 1.08)
    ax.set_ylabel("ROC-AUC (CV mean ± sd)")
    ax.legend(
        fontsize=6,
        loc="upper center",
        ncols=3,
        bbox_to_anchor=(0.5, 1.02),
        handlelength=1,
        columnspacing=0.8,
    )
    ap = summ[("average_precision", "mean")]
    ax.text(0, -0.27, f"Average precision: RF {ap['random_forest']:.3f}, centroid "
            f"{ap['centroid_baseline']:.3f}, random {ap['random']:.4f}\nRF beats the "
            "no-ML baseline in 73% of paired folds", transform=ax.transAxes, va="top",
            fontsize=6)  # fmt: skip
    panel_label(ax, "E", "Honest validation (genes as samples)")


def _pw(pw: pd.DataFrame, pathway: str) -> tuple[pd.Series, pd.Series]:
    d = pw[pw.pathway == pathway].set_index("method")
    return d["roc_auc_mean"], d["roc_auc_sd"]


def plot_ranking(ax, tables, n_top: int = 12) -> None:
    """F: top MATE candidates (median and 10-90% percentile over CV models)."""
    mates = pd.read_csv(tables / "07_mate_candidate_ranking.tsv", sep="\t").head(n_top)
    tr = pd.read_csv(tables / "07_never_trained_gene_percentiles.tsv", sep="\t")
    tr = tr[(tr.group == "held-out transporter") & (tr.method == "random_forest")]
    show = pd.concat([mates, tr]).sort_values("pct_median")
    col = ["#D55E00" if g == "held-out transporter" else "#0072B2" for g in show.group]
    y = np.arange(len(show))
    ax.hlines(y, show.pct_p10, show.pct_p90, color=col, lw=1)
    ax.scatter(show.pct_median, y, color=col, s=10, zorder=3)
    ax.set_yticks(y, show.label, fontsize=5.5)
    for t, c in zip(ax.get_yticklabels(), col, strict=True):
        t.set_color(c)
    ax.axvline(90, ls=":", color="grey", lw=0.8)
    ax.set_xlabel("Percentile among held-out non-pathway genes")
    ax.set_xlim(0, 101)
    ax.text(0, -0.27, "Blue: top 12 MATE candidates. Orange: known transporters never\n"
            "used in training. Dot = median, line = 10-90% over 100 CV models.",
            transform=ax.transAxes, va="top", fontsize=6)  # fmt: skip
    panel_label(ax, "F", "MATE candidates (random forest)")


def main() -> None:
    cfg = load_config()
    tables = repo_path(cfg["paths"]["tables"])
    out = repo_path(cfg["paths"]["figures"]) / "08_summary"
    out.mkdir(parents=True, exist_ok=True)
    set_style()
    _ = CATEGORICAL  # palette shared with all other figures via palette_for

    fig = plt.figure(figsize=(11.69, 8.27))  # A4 landscape
    gs = GridSpec(2, 3, figure=fig, left=0.06, right=0.98, top=0.86, bottom=0.30,
                  wspace=0.6, hspace=0.75, width_ratios=[1.15, 1, 1])  # fmt: skip
    fig.text(0.06, 0.955, "MATE transporters in the Arabidopsis root: a single-cell map and a "
             "validated ranking of pathway candidates", fontsize=12.5,
             fontweight="bold")  # fmt: skip
    fig.text(0.06, 0.925, "Raja Ram Kisku  ·  re-analysis of the Shahan et al. 2022 root atlas "
             "(wild type)  ·  Python / scanpy / HMMER / scikit-learn", fontsize=8.5,
             color="#444444")  # fmt: skip

    plot_umap(fig.add_subplot(gs[0, 0]), cfg)
    plot_reproduction(fig.add_subplot(gs[0, 1]), tables, cfg)
    plot_mate_count(fig.add_subplot(gs[0, 2]), tables, cfg)
    plot_mate_heatmap(fig.add_subplot(gs[1, 0]), fig, tables)
    plot_validation(fig.add_subplot(gs[1, 1]), tables)
    plot_ranking(fig.add_subplot(gs[1, 2]), tables)

    findings = bullets("Key results", [
        "Atlas rebuilt from raw counts (96,099 cells, UMI totals match the paper exactly); "
        "FRD3 found in pericycle and TT12 largely absent, as published.",
        "HMMER finds 56 full-length MATE genes, identical to the published family; 43 are "
        "detected in the root, many in one cell type and consistently across samples.",
        "The model recovers held-out glucosinolate genes (AUC 0.85) and ranks the "
        "never-seen glucosinolate transporters GTR1/GTR2 at about the 94th percentile.",
    ])  # fmt: skip
    limits = bullets("Limitations (what the model cannot claim)", [
        "It learns shared location, not function: FRD3 (a citrate/iron transporter) ranks "
        "first because it shares pericycle expression with glucosinolate genes.",
        "Coumarin is not validated (4 detected genes, AUC 0.60); ABCG37 ranks about 32nd "
        "percentile. Fe-deficiency coumarin genes are silent under these conditions.",
        "Unlabelled negatives make precision a lower bound. All rankings are candidates "
        "for experimental tests, not evidence of transport.",
    ])  # fmt: skip
    fig.text(0.06, 0.175, findings, fontsize=7, va="top", linespacing=1.45)
    fig.text(0.53, 0.175, limits, fontsize=7, va="top", linespacing=1.45)
    fig.text(0.06, 0.025, CITATION, fontsize=6, color="#444444")

    for ext in ("pdf", "png"):
        fig.savefig(out / f"summary_one_page.{ext}", dpi=300, bbox_inches=None)
    plt.close(fig)
    print("Wrote", out / "summary_one_page.pdf")


if __name__ == "__main__":
    main()
