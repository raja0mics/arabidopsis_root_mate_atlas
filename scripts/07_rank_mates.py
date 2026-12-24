"""Rank MATEs by how closely their root expression pattern matches known coumarin and
glucosinolate pathway genes, and check how far that ranking can be trusted.

Genes are the samples and their cell type x zone patterns (step 06) are the features.
The detected pathway genes from the config are the positives and all other detected
genes are negatives. The MATEs and three known pathway transporters (ABCG37, GTR1,
GTR2) are never used for training; the transporters act as an outside test.

Logistic regression and a random forest are compared with a no-ML baseline and with
random scores in repeated 5-fold CV. Each CV model also scores the MATEs, so every MATE
gets a spread of percentiles rather than a single rank.

A high score only means a gene is expressed where these pathway genes are. It makes
the gene a candidate, not a known transporter of these compounds.
"""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score, roc_curve

from mate_atlas.config import load_config, repo_path
from mate_atlas.ml import cross_validate
from mate_atlas.plotting import CATEGORICAL, save_figure, set_style

CITATION = "Data: Shahan et al. 2022 Dev Cell (GEO GSE152766; Data S3 labels)."
METHOD_LABELS = {
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "centroid_baseline": "Centroid similarity (no ML)",
    "random": "Random",
}


def main() -> None:
    cfg = load_config()
    mcfg = cfg["ml"]
    seed = cfg["seed"]
    proc = repo_path(cfg["paths"]["processed"])
    tables = repo_path(cfg["paths"]["tables"])
    figs = repo_path(cfg["paths"]["figures"]) / "07_rank_mates"
    set_style()

    feats = pd.read_csv(proc / "gene_features.tsv.gz", sep="\t", index_col=0)
    detection = pd.read_csv(proc / "gene_detection.tsv.gz", sep="\t", index_col=0)

    pos = pd.DataFrame(
        [dict(**g, pathway=pw) for pw, genes in mcfg["positives"].items() for g in genes]
    )
    pos["detected"] = pos["gene_id"].isin(feats.index)
    pos.to_csv(tables / "07_positive_genes.tsv", sep="\t", index=False)
    print("Positives dropped (not detected):", pos.loc[~pos.detected, "symbol"].tolist())
    pos = pos[pos.detected]
    print(pos.groupby("pathway").size().to_string())

    mates = pd.read_csv(tables / "04_mate_genes.tsv", sep="\t")
    names = {m["gene_id"]: m["symbol"] for m in cfg["mate"]["known_mates"]}
    transporters = pd.DataFrame(mcfg["heldout_transporters"])
    never_train = set(mates.gene_id) | set(transporters.gene_id)
    extra_ids = [g for g in [*mates.gene_id, *transporters.gene_id] if g in feats.index]

    train = feats.drop(index=[g for g in never_train if g in feats.index])
    y = pd.Series(train.index.isin(pos.gene_id).astype(int), index=train.index)
    print(
        f"Training genes: {len(y):,} ({y.sum()} positives, rate {y.mean():.4f}); "
        f"never-trained genes scored: {len(extra_ids)}"
    )

    metrics, oof, extra_pct = cross_validate(
        train, y, mcfg["cv_folds"], mcfg["cv_repeats"], seed, extra=feats.loc[extra_ids]
    )
    summary = metrics.groupby("method")[["roc_auc", "average_precision"]].agg(["mean", "std"])
    summary["random_ap_expected"] = metrics["positive_rate"].mean()
    summary = summary.loc[list(METHOD_LABELS)]
    print("\nCross-validation (mean, sd over folds x repeats):\n" + summary.round(4).to_string())
    summary.to_csv(tables / "07_cv_metrics_summary.tsv", sep="\t")
    metrics.to_csv(tables / "07_cv_metrics_per_fold.tsv", sep="\t", index=False)

    # Every method sees the same folds, so they can be compared fold by fold.
    ap = metrics.pivot_table(
        index=["repeat", "fold"], columns="method", values="average_precision"
    )
    paired = pd.Series(
        {
            m: (ap[m] > ap["centroid_baseline"]).mean()
            for m in ["logistic_regression", "random_forest"]
        },
        name="fraction_of_folds_AP_above_centroid_baseline",
    )
    print("\n" + paired.round(3).to_string())
    paired.to_csv(tables / "07_cv_paired_vs_baseline.tsv", sep="\t")

    rows = []
    for pw, ids in pos.groupby("pathway")["gene_id"]:
        for (method, rep), d in oof.groupby(["method", "repeat"]):
            d = d[(d.y == 0) | d.gene_id.isin(ids)]
            rows.append(
                dict(
                    pathway=pw,
                    method=method,
                    repeat=rep,
                    n_pos=int(d.y.sum()),
                    roc_auc=roc_auc_score(d.y, d.score),
                )
            )
    per_pw = (
        pd.DataFrame(rows)
        .groupby(["pathway", "method"])
        .agg(
            n_pos=("n_pos", "first"),
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_sd=("roc_auc", "std"),
        )
    )
    print("\nPer-pathway ROC-AUC (out-of-fold):\n" + per_pw.round(3).to_string())
    per_pw.to_csv(tables / "07_cv_per_pathway_auc.tsv", sep="\t")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.3))
    for color, (method, lab) in zip(CATEGORICAL, METHOD_LABELS.items(), strict=False):
        d = oof[(oof.method == method) & (oof.repeat == 0)]
        fpr, tpr, _ = roc_curve(d.y, d.score)
        prec, rec, _ = precision_recall_curve(d.y, d.score)
        ax1.plot(fpr, tpr, color=color, label=f"{lab} (AUC {auc(fpr, tpr):.2f})")
        ax2.plot(rec, prec, color=color, label=lab)
    ax1.plot([0, 1], [0, 1], ls=":", color="grey", lw=0.8)
    ax1.set_xlabel("False positive rate")
    ax1.set_ylabel("True positive rate")
    ax1.set_title("ROC (out-of-fold, CV repeat 1)")
    ax1.legend(fontsize=7, loc="lower right")
    ax2.axhline(y.mean(), ls=":", color="grey", lw=0.8, label="Random expectation")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision (lower bound; unlabelled negatives)")
    ax2.set_title("Precision-recall")
    ax2.set_yscale("log")
    ax2.legend(fontsize=7)
    fig.text(
        0,
        -0.04,
        f"Positives: {y.sum()} detected coumarin + glucosinolate genes; "
        f"negatives: {len(y) - y.sum():,} other detected genes. {CITATION}",
        fontsize=7,
    )
    save_figure(fig, figs, "roc_pr_curves")

    rank = (
        extra_pct.groupby(["gene_id", "method"])["percentile"]
        .describe(percentiles=[0.1, 0.5, 0.9])[["10%", "50%", "90%"]]
        .rename(columns={"10%": "pct_p10", "50%": "pct_median", "90%": "pct_p90"})
        .reset_index()
    )
    is_transporter = rank.gene_id.isin(transporters.gene_id)
    rank["group"] = is_transporter.map({True: "held-out transporter", False: "MATE"})
    lab = {**names, **dict(zip(transporters.gene_id, transporters.symbol, strict=True))}
    rank["label"] = rank.gene_id.map(lambda g: lab.get(g, g))
    rank = rank.join(detection, on="gene_id")
    rank.to_csv(tables / "07_never_trained_gene_percentiles.tsv", sep="\t", index=False)

    tr_rank = rank[rank.group == "held-out transporter"].sort_values(["method", "label"])
    print("\nHeld-out transporters, percentile among held-out negatives:")
    print(tr_rank.round(1).to_string(index=False))

    # The ranking uses whichever model had the best mean AP in CV, decided before
    # looking at the MATE list.
    primary = summary[("average_precision", "mean")].drop("random").idxmax()
    print(f"\nPrimary method (best mean AP in CV): {primary}")
    mate_rank = (
        rank[(rank.group == "MATE") & (rank.method == primary)]
        .sort_values("pct_median", ascending=False)
        .reset_index(drop=True)
    )
    mate_rank.index += 1
    mate_rank.to_csv(tables / "07_mate_candidate_ranking.tsv", sep="\t", index_label="rank")
    print(mate_rank.head(15).round(1).to_string())

    show = pd.concat([mate_rank, tr_rank[tr_rank.method == primary]])
    show = show[show.max_pct >= cfg["expression"]["min_pct"]].sort_values("pct_median")
    fig, ax = plt.subplots(figsize=(6, 0.18 * len(show) + 1.5))
    colors = ["#D55E00" if g == "held-out transporter" else "#0072B2" for g in show.group]
    ax.hlines(range(len(show)), show.pct_p10, show.pct_p90, color=colors, lw=1)
    ax.scatter(show.pct_median, range(len(show)), color=colors, s=12, zorder=3)
    ax.set_yticks(range(len(show)), show.label, fontsize=6)
    ax.axvline(90, ls=":", color="grey", lw=0.8)
    ax.set_xlim(0, 100)
    ax.set_xlabel(
        "Percentile among held-out non-pathway genes\n(median and 10-90% over CV models)"
    )
    ax.set_title(
        f"MATE candidates ({METHOD_LABELS[primary]});\n"
        "orange = known pathway transporters never seen in training",
        fontsize=8,
    )
    fig.text(0, -0.03, CITATION, fontsize=7)
    save_figure(fig, figs, "mate_candidate_ranking")


if __name__ == "__main__":
    main()
