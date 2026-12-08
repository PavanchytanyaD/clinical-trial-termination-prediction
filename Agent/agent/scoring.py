"""Score a trial with the champion model package.

The package (model.joblib, calibrator.joblib, text_pca.joblib,
model_card.json) is loaded with Model-Pipeline/model_pipeline/artifact.py,
the same loader the model's serving container uses, so the agent scores a
trial exactly as the model pipeline does (checked: the test split gives the
model card's PR-AUC 0.467 and ROC-AUC 0.784).

Inputs of one trial: its 155 structured features from the data version
and its six BioBERT vectors (turned into the model's txt_* features by the
package's PCA). Outputs: the raw model score, the flag (score at or above
the model's threshold), the calibrated probability of stopping, a risk band
and, for a tree model, the features that push this trial's score up or down
(XGBoost's per-trial SHAP contributions).
"""

import sys
from functools import lru_cache

import numpy as np
import pandas as pd

from agent import config

_MP = config.REPO_ROOT / "Model-Pipeline"
if _MP.exists() and str(_MP) not in sys.path:
    sys.path.insert(0, str(_MP))

# Risk bands on the calibrated probability (the average stop rate is 18.5%).
BANDS = [(0.30, "high"), (0.15, "moderate"), (0.0, "low")]

# Smallest summed SHAP contribution shown as a driver, in either direction.
MIN_DRIVER = 0.02
# Most score-lowering drivers shown (raising drivers use drivers(top=...)).
MAX_DOWN_DRIVERS = 3

# One-hot families shown as one design element.
FAMILIES = ["study_type", "phase", "allocation", "intervention_model",
            "observational_model", "primary_purpose", "time_perspective",
            "masking", "gender", "lead_sponsor"]
NAMES = {
    "study_type": "study type", "phase": "phase", "allocation": "allocation",
    "intervention_model": "intervention model",
    "observational_model": "observational model",
    "primary_purpose": "primary purpose",
    "time_perspective": "time perspective", "masking": "masking (blinding)",
    "gender": "sex eligibility", "lead_sponsor": "lead sponsor type",
    "n_arms": "number of arms", "has_dmc": "data monitoring committee",
    "is_fda_regulated_drug": "FDA-regulated drug",
    "is_fda_regulated_device": "FDA-regulated device",
    "start_year": "planned start year",
    "registration_year": "registration year",
    "n_masked_roles": "number of masked roles",
    "n_facilities": "number of sites", "has_us_facility": "US site",
    "has_single_facility": "single site", "n_countries": "number of countries",
    "min_age_years": "minimum age", "max_age_years": "maximum age",
    "n_primary_outcomes": "number of primary outcomes",
    "n_secondary_outcomes": "number of secondary outcomes",
    "n_other_outcomes": "number of other outcomes",
    "healthy_volunteers": "healthy volunteers accepted",
    "adult": "adults eligible", "child": "children eligible",
    "older_adult": "older adults eligible",
    "n_inclusion": "number of inclusion criteria",
    "n_exclusion": "number of exclusion criteria",
    "criteria_words": "length of eligibility criteria",
    "eligibility_split_found": "eligibility text structure",
    "n_collaborators": "number of collaborators",
    "has_industry_collaborator": "industry collaborator",
    "has_nih_collaborator": "NIH collaborator",
    "n_interventions": "number of interventions",
    "n_conditions": "number of conditions", "n_areas": "number of areas",
}
TEXT_NAMES = {"title": "title wording", "brief_summary": "summary wording",
              "detailed_description": "description wording",
              "inclusion": "inclusion criteria wording",
              "exclusion": "exclusion criteria wording",
              "outcomes": "outcome wording"}


def element(column):
    """Readable design element of a feature column."""
    if column.startswith("txt_"):
        field = column[4:].rsplit("_", 1)[0]
        return TEXT_NAMES.get(field, f"{field} text")
    base = column.removesuffix("_missing")
    for fam in FAMILIES:
        if base.startswith(fam + "_"):
            return NAMES[fam]
    if base.startswith("has_") and base.endswith("_intervention"):
        return "intervention type"
    if base.startswith("area_"):
        return "therapeutic area"
    return NAMES.get(base, base.replace("_", " "))


def band(probability):
    """Risk band (high, moderate or low) of a calibrated probability of
    stopping.
    """
    for cut, name in BANDS:
        if probability >= cut:
            return name
    return "low"


class Scorer:
    """Scores trials of the data version with the champion model package."""
    def __init__(self, model_dir=None):
        """Load the model package and the trial features and BioBERT vectors it
        needs.
        """
        from model_pipeline.artifact import load

        self.model = load(model_dir or config.MODEL_DIR)
        d = config.DATA_DIR
        self.features = pd.read_csv(d / "structured_features.csv",
                                    dtype={"nct_id": str}) \
            .drop_duplicates("nct_id").set_index("nct_id")
        ids = (d / "embeddings" / "ids.txt").read_text().split()
        self.emb_row = {n: i for i, n in enumerate(ids)}
        fields = self.model.text["fields"] if self.model.text else []
        self.emb = {f: np.load(d / "embeddings" / f"{f}.npy", mmap_mode="r")
                    for f in fields}
        # Trials from outside the data version (ClinicalTrials.gov API):
        # nct_id -> (structured features, text vectors or None).
        self.external = {}
        self._means = None

    @property
    def card(self):
        """The model card: run id, candidate, threshold, data version and test
        metrics.
        """
        return self.model.card

    def known(self, nct_id):
        """True if the scorer has inputs for this trial."""
        return nct_id in self.features.index or nct_id in self.external

    def text_means(self):
        """Mean BioBERT vector per field over the training split, used when
        a trial's text cannot be embedded."""
        if self._means is None:
            from agent.index import assign_splits
            split = assign_splits(self.features.reset_index())
            train = [self.emb_row[n] for n in split[split == "train"].index
                     if n in self.emb_row]
            self._means = {f: np.asarray(a[train], dtype=np.float32)
                           .mean(axis=0) for f, a in self.emb.items()}
        return self._means

    def align_years(self, features):
        """Put a trial from any year on the model's calendar. The model was
        trained on trials registered in one year (2019), so the registration
        year is a constant there and a different value is far outside what
        the model has seen (the neural network member then gives nonsense).
        The trial is placed in the training registration year, and its
        start keeps its distance from registration (the only year signal the
        model could learn), within the training range of start years."""
        f = dict(features)
        reg = self.features["registration_year"]
        reg = reg[self.features["registration_year_missing"] == 0]
        start = self.features["start_year"]
        start = start[self.features["start_year_missing"] == 0]
        if f.get("registration_year_missing") or not len(reg):
            return f
        r0 = float(reg.median())
        shift = r0 - float(f["registration_year"])
        f["registration_year"] = r0
        if not f.get("start_year_missing") and len(start):
            f["start_year"] = float(np.clip(f["start_year"] + shift,
                                            start.min(), start.max()))
        return f

    def add_external(self, nct_id, features, vectors):
        """Inputs of a trial built from the registry (agent/ctgov.py), with
        its years aligned to the model's (align_years); with vectors None
        the text features use the training means."""
        self.external[nct_id] = (self.align_years(features), vectors)
        while len(self.external) > 500:
            self.external.pop(next(iter(self.external)))

    def values_row(self, values, vecs):
        """Feature vector in the model's column order from structured values
        and text vectors."""
        values = dict(values)
        if self.model.text is not None:
            values.update(self.model.text_values(vecs or {}))
        return np.array([float(values.get(c, np.nan))
                         for c in self.model.columns], dtype=float)

    def row(self, nct_id):
        """Feature vector of one trial in the model's column order."""
        if nct_id in self.features.index:
            values = self.features.loc[nct_id].to_dict()
            i = self.emb_row.get(nct_id)
            vecs = {} if i is None else {
                f: np.asarray(a[i], dtype=float) for f, a in self.emb.items()}
            return self.values_row(values, vecs)
        if nct_id in self.external:
            values, vecs = self.external[nct_id]
            return self.values_row(values, vecs if vecs is not None
                                   else self.text_means())
        raise KeyError(nct_id)

    def feature_source(self, nct_id):
        """Where a trial's inputs come from (kept in the JSON, not shown):
        the data version, the registry API or the page's form (a draft),
        with BioBERT vectors or with training-mean text vectors."""
        if nct_id in self.features.index:
            return "data_version"
        vecs = self.external.get(nct_id, (None, None))[1]
        src = "form" if nct_id.startswith("DRAFT") else "ctgov_api"
        return f"{src}+biobert" if vecs is not None else f"{src}+text_means"

    def drivers(self, x, top=5):
        """Design elements that raise and lower this trial's score (SHAP
        contributions of an XGBoost model, summed per element)."""
        try:
            import xgboost as xgb
            booster = self.model.model.get_booster()
        except (ImportError, AttributeError):
            return {"up": [], "down": []}
        dm = xgb.DMatrix(x.reshape(1, -1),
                         feature_names=booster.feature_names)
        contrib = booster.predict(dm, pred_contribs=True)[0][:-1]
        totals = {}
        for col, c in zip(self.model.columns, contrib):
            totals[element(col)] = totals.get(element(col), 0.0) + float(c)
        ranked = sorted(totals.items(), key=lambda kv: -kv[1])
        up = [{"element": k, "contribution": round(v, 3)}
              for k, v in ranked[:top] if v > MIN_DRIVER]
        down = [{"element": k, "contribution": round(v, 3)}
                for k, v in ranked[::-1][:MAX_DOWN_DRIVERS] if v < -MIN_DRIVER]
        return {"up": up, "down": down}

    def score(self, nct_id):
        """Model output for one trial: raw score, flag, calibrated
        probability, risk band and score drivers."""
        x = self.row(nct_id)
        raw = float(self.model.scores(x.reshape(1, -1))[0])
        cal = self.model.calibrated([raw])
        prob = float(cal[0]) if cal is not None else raw
        return {
            "feature_source": self.feature_source(nct_id),
            "model": self.model.name,
            "model_run": self.card.get("run_id"),
            "raw_score": round(raw, 4),
            "threshold": self.model.threshold,
            "flagged": raw >= self.model.threshold,
            "probability": round(prob, 4),
            "band": band(prob),
            "drivers": self.drivers(x),
        }


@lru_cache(maxsize=1)
def get_scorer():
    """A Scorer for the configured data version and model, downloading both
    first if needed (one per process).
    """
    from agent import data
    data.download()
    data.download_model()
    return Scorer()
