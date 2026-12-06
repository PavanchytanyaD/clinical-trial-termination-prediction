"""Stage train: hyperparameter search for every model family.

Each entry in params.yaml (models) is tuned with Optuna (tuning.py: grid
sampler for search: grid, seeded TPE for search: tpe) over its search
space, on the
structured features, plus the BioBERT text PCA features with
text_features: true and the text-only model's score (txt_score, see
data.text_score) with text_score: true. Every trial is trained on the
training set, scored on the validation set and logged to MLflow as a
nested run. The best trial per family (by validation
PR-AUC) is kept, and trained a second time with the bias stage's trial
weights (under-represented groups weighted up) as a mitigation candidate.

An entry with family: blend averages the best models of earlier entries
(members), each on its own columns; its search space is the members'
weights. Its reweighted version averages the members' reweighted models.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import joblib
import pandas as pd

from model_pipeline import data, metrics, tracking, tuning
from model_pipeline.models import FAMILIES, build_blend, fit, predict

if TYPE_CHECKING:
    import numpy as np

    from model_pipeline.config import Context

logger = logging.getLogger(__name__)


def run(ctx: Context) -> list[dict[str, Any]]:
    """Tune every model family; write candidates.json and return it."""
    seed = int(ctx.params["seed"])
    ev = ctx.params["evaluation"]
    train, val = data.load_split(ctx, "train"), data.load_split(ctx, "val")
    y, yv = train["label"].to_numpy(), val["label"].to_numpy()
    has_text = bool(data.load_text_columns(ctx))
    has_score = bool(data.load_text_columns(ctx, "text_score_columns"))

    trials, candidates, trained = [], [], {}
    for name, spec in ctx.params["models"].items():
        family = spec.get("family", name)
        blend = family == "blend"
        if not blend and family not in FAMILIES:
            logger.warning("no model code for %s; skipped", family)
            continue
        if blend:
            missing = [m for m in spec.get("members", [])
                       if m not in trained]
            if missing or not spec.get("members"):
                logger.warning("%s: members %s not trained; skipped", name,
                               missing or "missing")
                continue
            # The blend reads every column any member needs.
            members = [trained[m] for m in spec["members"]]
            text = any(m["text_features"] for m in members)
            score = any(m["text_score"] for m in members)
        else:
            text = bool(spec.get("text_features")) and has_text
            if spec.get("text_features") and not has_text:
                logger.warning("%s: no text features in this data version",
                               name)
            score = bool(spec.get("text_score")) and has_score
            if spec.get("text_score") and not has_score:
                logger.warning("%s: no text score in this data version "
                               "(data.embeddings.text_score)", name)
        columns = data.load_columns(ctx, {"text_features": text,
                                          "text_score": score})
        X = train[columns].to_numpy(dtype=float)
        Xv = val[columns].to_numpy(dtype=float)

        def make(hp: dict[str, Any], weights: np.ndarray | None = None) -> Any:
            """A trained model of this entry (weights: per-trial weights;
            a blend then uses its members' reweighted models)."""
            if not blend:
                return fit(FAMILIES[family](hp, y, seed), X, y, weights)
            key = "model" if weights is None else "reweighted"
            if any(m.get(key) is None for m in members):
                return None
            return build_blend(
                [m[key] for m in members],
                [[columns.index(c) for c in m["columns"]] for m in members],
                hp)

        # Optuna picks the hyperparameter sets; each is trained here and
        # scored on validation. Keep the best by validation PR-AUC.
        best = None

        def evaluate(number: int, hp: dict[str, Any]) -> float:
            nonlocal best
            model = make(hp)
            m = metrics.compute(yv, predict(model, Xv), ev["threshold"],
                                ev["top_k_share"])
            trials.append({"family": name, "trial": number, **hp,
                           **{f"val_{k}": v for k, v in m.items()}})
            tracking.log_trial(ctx, name, number, hp, m)
            logger.info("%s trial %d %s: val PR-AUC %.4f", name, number,
                        hp, m["pr_auc"])
            if best is None or m["pr_auc"] > best[2]["pr_auc"]:
                best = (hp, model, m)
            return float(m["pr_auc"])

        tuning.search(name, spec, seed, evaluate)

        # Save the best model of this family as a candidate.
        hp, model, m = best
        joblib.dump(model, ctx.path("models", f"{name}.joblib"))
        cand = {"name": name, "family": family, "params": hp,
                "text_features": text, "text_score": score}
        if blend:
            cand["members"] = list(spec["members"])
        candidates.append({**cand, "mitigation": "none",
                           "model_file": f"models/{name}.joblib"})
        trained[name] = {"model": model, "reweighted": None,
                         "columns": columns, "text_features": text,
                         "text_score": score}
        # Mitigation candidate: same settings, trained with the bias weights
        # (only when the bias stage actually weighted some trials up).
        weighted = None
        if train["weight"].gt(1.01).any():
            weighted = make(hp, train["weight"].to_numpy(dtype=float))
        if weighted is not None:
            joblib.dump(weighted,
                        ctx.path("models", f"{name}_reweighted.joblib"))
            trained[name]["reweighted"] = weighted
            candidates.append({
                **cand, "name": f"{name}+reweighted",
                "mitigation": "reweighted",
                "model_file": f"models/{name}_reweighted.joblib"})
        tracking.log_params(ctx, {f"best_{name}_{k}": v
                                  for k, v in hp.items()})

    pd.DataFrame(trials).to_csv(ctx.path("reports", "tuning_results.csv"),
                                index=False)
    ctx.write_json("candidates.json", candidates)
    logger.info("candidates: %s", [c["name"] for c in candidates])
    return candidates


def load_model(ctx: Context, candidate: dict[str, Any]) -> Any:
    """Load a candidate's saved model from the work folder."""
    return joblib.load(ctx.path(candidate["model_file"]))
