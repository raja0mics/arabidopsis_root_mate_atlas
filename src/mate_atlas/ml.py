"""Classifiers, a simple baseline and cross-validation for ranking genes.

Each gene is one sample and its features are its expression pattern across cell type x
zone groups. Known pathway genes are the positives and every other detected gene is
treated as a negative. Some of those negatives are surely unknown pathway genes, so the
precision numbers are a lower bound.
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
    """Logistic regression and random forest, both weighted for the class imbalance.

    With only ~25 positives the logistic regression is strongly regularised (C=0.1)
    and the forest needs at least 5 genes per leaf.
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
    """Baseline without ML: cosine similarity to the average profile of the positives."""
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
    """Repeated stratified k-fold CV of both models, the baseline and random scores.

    Genes in `extra` (the MATEs and the held-out transporters) are never trained on.
    Every fold's model scores them, and each score is turned into a percentile among
    that fold's test negatives, which gives every extra gene a spread of ranks.

    Returns per-fold metrics, out-of-fold scores, and the percentiles of the extra genes.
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
                extra_rows.append(
                    pd.DataFrame(
                        dict(
                            gene_id=extra.index,
                            method=name,
                            repeat=rep,
                            fold=fold,
                            percentile=pct.to_numpy(),
                        )
                    )
                )

        for name, s in scores.items():
            rows.append(
                dict(
                    repeat=rep,
                    fold=fold,
                    method=name,
                    roc_auc=roc_auc_score(yv[te], s),
                    average_precision=average_precision_score(yv[te], s),
                    positive_rate=yv[te].mean(),
                )
            )
            oof.append(
                pd.DataFrame(dict(gene_id=x.index[te], y=yv[te], method=name, repeat=rep, score=s))
            )

    extra_pct = pd.concat(extra_rows, ignore_index=True) if extra_rows else pd.DataFrame()
    return pd.DataFrame(rows), pd.concat(oof, ignore_index=True), extra_pct


def percentile_rank(scores: pd.Series, reference: pd.Series) -> pd.Series:
    """Percentile (0-100) of each score among the reference scores.

    Ties count as half. The random forest gives many genes a score of exactly 0, and
    without this they would all land at the top of that tied block.
    """
    ref = np.sort(reference.to_numpy())
    s = scores.to_numpy()
    below = np.searchsorted(ref, s, side="left")
    ties = np.searchsorted(ref, s, side="right") - below
    return pd.Series(100 * (below + 0.5 * ties) / len(ref), index=scores.index)
