"""Models, baseline and validation for ranking genes by pathway-like expression pattern.

Framing: each gene is one sample; its features are its expression pattern across
cell type x zone groups. Positives are known pathway genes; every other detected gene
is treated as a negative. Some "negatives" are surely unknown pathway genes
(positive-unlabelled data), so precision is a lower bound on the true precision.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_models(seed: int) -> dict:
    """The two classifiers compared. Class weights offset the ~1:800 imbalance.

    - Logistic regression (L2, C=0.1): a linear model whose weights per cell type x
      zone group can be read directly; strong regularisation because positives are few.
    - Random forest: can capture non-linear patterns (e.g. "on in cortex AND off in
      the meristem"); shallow leaves (min 5 genes) to limit overfitting to ~25 positives.
    """
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000),
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        ),
    }


def centroid_similarity(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray):
    """No-ML baseline: Pearson-like similarity (cosine on z-scored profiles) between each
    test gene and the mean profile of the training positives ("guilt by association")."""
    centroid = train_x[train_y == 1].mean(axis=0)
    num = test_x @ centroid
    den = np.linalg.norm(test_x, axis=1) * np.linalg.norm(centroid) + 1e-12
    return num / den


def cross_validate(
    x: pd.DataFrame,
    y: pd.Series,
    folds: int,
    repeats: int,
    seed: int,
    extra: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Repeated stratified k-fold CV of both models, the centroid baseline and a random score.

    ``extra`` holds genes that are never trained on (MATEs, held-out transporters). Each
    fold's model also scores them, and their score is turned into a percentile among
    that fold's held-out negatives. Over all folds this gives each extra gene a
    distribution of percentiles, i.e. a ranking with uncertainty.

    Returns
    -------
    metrics
        One row per (repeat, fold, method): ROC-AUC, average precision (AP) and the
        positive rate (the AP expected from random ranking).
    oof
        Out-of-fold scores per gene, method and repeat (for ROC/PR curves).
    extra_pct
        Per extra gene, method, repeat and fold: percentile among the fold's test negatives.
    """
    rng = np.random.default_rng(seed)
    cv = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
    xv, yv = x.to_numpy(), y.to_numpy()
    ex = extra.to_numpy() if extra is not None else np.empty((0, xv.shape[1]))
    rows, oof, extra_rows = [], [], []
    for i, (tr, te) in enumerate(cv.split(xv, yv)):
        rep, fold = divmod(i, folds)
        both = np.vstack([xv[te], ex])
        scores = {
            name: model.fit(xv[tr], yv[tr]).predict_proba(both)[:, 1]
            for name, model in make_models(seed + rep).items()
        }
        scores["centroid_baseline"] = centroid_similarity(xv[tr], yv[tr], both)
        scores["random"] = rng.random(len(both))
        neg = yv[te] == 0
        for name in list(scores):
            s_all = scores[name]
            scores[name] = s_all[: len(te)]
            if len(ex):
                pct = percentile_rank(pd.Series(s_all[len(te) :]), pd.Series(scores[name][neg]))
                extra_rows.append(pd.DataFrame(dict(gene_id=extra.index, method=name,
                                                    repeat=rep, fold=fold,
                                                    percentile=pct.to_numpy())))  # fmt: skip
        for name, s in scores.items():
            rows.append(
                dict(repeat=rep, fold=fold, method=name, roc_auc=roc_auc_score(yv[te], s),
                     average_precision=average_precision_score(yv[te], s),
                     positive_rate=yv[te].mean())
            )  # fmt: skip
            oof.append(pd.DataFrame(dict(gene_id=x.index[te], y=yv[te], method=name,
                                         repeat=rep, score=s)))  # fmt: skip
    extra_pct = pd.concat(extra_rows, ignore_index=True) if extra_rows else pd.DataFrame()
    return pd.DataFrame(rows), pd.concat(oof, ignore_index=True), extra_pct


def percentile_rank(scores: pd.Series, reference: pd.Series) -> pd.Series:
    """Percentile (0-100) of each score within ``reference`` scores; 100 = top.

    Ties count half (mid-rank). This matters for the random forest, which gives many
    genes exactly 0: counting ties as "below" would push every such gene to the
    percentile of the tie block instead of its middle.
    """
    ref = np.sort(reference.to_numpy())
    s = scores.to_numpy()
    below = np.searchsorted(ref, s, side="left")
    ties = np.searchsorted(ref, s, side="right") - below
    return pd.Series(100 * (below + 0.5 * ties) / len(ref), index=scores.index)
