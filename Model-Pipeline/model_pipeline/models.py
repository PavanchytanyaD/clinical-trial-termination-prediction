"""Candidate model families, their hyperparameter searches and scoring.

To add a model, write a build function that returns an object with
fit(X, y, sample_weight) and predict_proba(X), add it to FAMILIES, and add
its search space to params.yaml under models. An entry there can reuse a
family under another name (family: xgboost) and set text_features: true to
also get the BioBERT text features.
"""

from __future__ import annotations

import itertools
import random
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import pandas as pd
    from lightgbm import LGBMClassifier
    from sklearn.pipeline import Pipeline
    from xgboost import XGBClassifier


# ---------------------------------------------------------------------------
# Model families. Each build_* takes (hyperparameters, labels, seed) and
# returns an untrained model.
# ---------------------------------------------------------------------------

def build_logreg(hp: dict[str, Any], y: np.ndarray, seed: int) -> Pipeline:
    """Scaled logistic regression, as in the data pipeline's baseline."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=float(hp.get("C", 1.0)),
                           class_weight="balanced", max_iter=2000,
                           random_state=seed))


def build_xgboost(hp: dict[str, Any], y: np.ndarray,
                  seed: int) -> XGBClassifier:
    """Gradient-boosted trees; scale_pos_weight balances the classes."""
    from xgboost import XGBClassifier

    # Weight stopped trials by (completed / stopped) to balance the classes.
    pos = max(int(np.sum(y)), 1)
    return XGBClassifier(**hp, scale_pos_weight=(len(y) - pos) / pos,
                         eval_metric="aucpr", tree_method="hist",
                         n_jobs=-1, random_state=seed)


def build_lightgbm(hp: dict[str, Any], y: np.ndarray,
                   seed: int) -> LGBMClassifier:
    """LightGBM gradient-boosted trees (leaf-wise growth, num_leaves);
    scale_pos_weight balances the classes as in build_xgboost. Row
    subsampling is applied on every tree (subsample_freq 1)."""
    from lightgbm import LGBMClassifier

    pos = max(int(np.sum(y)), 1)
    return LGBMClassifier(**hp, subsample_freq=1,
                          scale_pos_weight=(len(y) - pos) / pos,
                          n_jobs=-1, random_state=seed, verbose=-1)


def build_nn(hp: dict[str, Any], y: np.ndarray, seed: int) -> Pipeline:
    """Feed-forward network: scaled inputs, ReLU layers, L2 penalty (alpha)
    and early stopping on a held-out 10% of the training set. A single
    network's validation PR-AUC moves by about 0.02 with the random seed,
    so n_seeds networks with different seeds are trained and their
    probabilities averaged (soft voting). MLPClassifier has no
    class_weight, so fit() weights the classes to balance them
    (balance_classes)."""
    from sklearn.ensemble import VotingClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def network(s: int) -> MLPClassifier:
        """One neural network with the tuned settings and random seed s
        (several seeds are averaged).
        """
        return MLPClassifier(
            hidden_layer_sizes=tuple(hp.get("hidden_layer_sizes", (128,))),
            alpha=float(hp.get("alpha", 1.0)),
            learning_rate_init=float(hp.get("learning_rate_init", 1e-3)),
            batch_size=int(hp.get("batch_size", 256)),
            max_iter=int(hp.get("max_iter", 200)),
            early_stopping=True, validation_fraction=0.1,
            n_iter_no_change=10, random_state=s)

    n = int(hp.get("n_seeds", 5))
    model = make_pipeline(
        StandardScaler(),
        VotingClassifier([(f"seed{i}", network(seed + i)) for i in range(n)],
                         voting="soft", n_jobs=-1))
    # Marker read by fit(): balance the classes through sample weights.
    model.balance_classes = True
    return model


class Blend:
    """Weighted average of the stop probabilities of already trained
    models. Each member reads its own columns of the blend's input
    (columns: positions in X), so members trained on different feature
    sets (the NN on the text PCA, XGBoost on the text score) can be
    combined. Plain Python, so it pickles with joblib and loads wherever
    model_pipeline/ is on the path (the serving image copies it)."""

    def __init__(self, members: list[Any], columns: list[list[int]],
                 weights: list[float]) -> None:
        """Weights are normalised to sum to 1."""
        self.members = list(members)
        self.columns = [list(c) for c in columns]
        w = np.asarray(weights, dtype=float)
        self.weights = w / w.sum()

    def fit(self, X: np.ndarray, y: np.ndarray,
            sample_weight: np.ndarray | None = None) -> Blend:
        """Members are trained by the train stage; nothing to fit."""
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Weighted average of the members' stop probabilities, as
        [1 - p, p] columns."""
        X = np.asarray(X, dtype=float)
        p = sum(w * m.predict_proba(X[:, c])[:, 1]
                for m, c, w in zip(self.members, self.columns, self.weights))
        return np.column_stack([1 - p, p])


def build_blend(members: list[Any], columns: list[list[int]],
                hp: dict[str, Any]) -> Blend:
    """A Blend of trained models; hp["weights"] has one weight per member
    (equal weights if not given)."""
    weights = hp.get("weights") or [1.0] * len(members)
    if len(weights) != len(members):
        raise ValueError(f"{len(weights)} weights for {len(members)} "
                         "members")
    return Blend(members, columns, weights)


# Family name (params.yaml) -> build function. The blend family is not
# here: it combines other entries' trained models (train.py, blend_entry).
FAMILIES = {"logreg": build_logreg, "xgboost": build_xgboost,
            "lightgbm": build_lightgbm, "nn": build_nn}


# ---------------------------------------------------------------------------
# Training, search space and scoring
# ---------------------------------------------------------------------------

def balanced_weights(y: np.ndarray,
                     weights: np.ndarray | None = None) -> np.ndarray:
    """Per-trial weights that give both classes the same total weight,
    times the given weights."""
    y = np.asarray(y)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, float)
    out = w.copy()
    for cls in np.unique(y):
        mask = y == cls
        out[mask] *= w.sum() / (len(np.unique(y)) * w[mask].sum())
    return out


def fit(model: Any, X: np.ndarray, y: np.ndarray,
        weights: np.ndarray | None = None) -> Any:
    """Train model with optional per-trial weights; returns the fitted model."""
    if getattr(model, "balance_classes", False):
        weights = balanced_weights(y, weights)
    if hasattr(model, "steps"):   # sklearn Pipeline: weight the last step
        last = model.steps[-1][0]
        return model.fit(X, y, **{f"{last}__sample_weight": weights})
    return model.fit(X, y, sample_weight=weights)


def param_grid(spec: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """All combinations (search: grid) or n_iter distinct random ones
    (search: random) of the search space."""
    space = spec.get("space", {})
    keys = list(space)
    combos = [dict(zip(keys, values))
              for values in itertools.product(*(space[k] for k in keys))]
    if spec.get("search", "grid") == "random":
        n = min(int(spec.get("n_iter", 10)), len(combos))
        combos = random.Random(seed).sample(combos, n)
    return combos or [{}]


def predict(model: Any, X: np.ndarray) -> np.ndarray:
    """Predicted probability that each trial stops early."""
    return model.predict_proba(X)[:, 1]


def shift_for_groups(scores: np.ndarray, groups: np.ndarray | pd.Series,
                     cuts: dict[str, float], threshold: float) -> np.ndarray:
    """Apply per-group decision thresholds (the data pipeline's
    group_thresholds mitigation) to raw scores."""
    if not cuts:
        return scores
    # Imported only when needed: it lives in the data pipeline's code.
    from scripts.bias_model import shift_scores
    return shift_scores(scores, np.asarray(groups), cuts, threshold)


def score_candidate(candidate: dict[str, Any], model: Any, rows: pd.DataFrame,
                    columns: list[str], threshold: float) -> np.ndarray:
    """Scores of one candidate on a split, with its mitigation applied."""
    s = predict(model, rows[columns].to_numpy(dtype=float))
    for step in threshold_steps(candidate):
        s = shift_for_groups(s, rows[step["slice"]], step["cuts"], threshold)
    return s


def threshold_steps(candidate: dict[str, Any]) -> list[dict[str, Any]]:
    """Per-group thresholds of a candidate, one slice after the other."""
    if candidate.get("threshold_steps"):
        return candidate["threshold_steps"]
    # Older candidates store a single slice as threshold_slice + cuts.
    if candidate.get("cuts"):
        return [{"slice": candidate["threshold_slice"],
                 "cuts": candidate["cuts"]}]
    return []
