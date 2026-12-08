"""The trial index: every trial of the data version, with the finished trials
of the train and validation splits (the past) marked as searchable.

Build (downloads the data version first if needed):

    python -m agent.index            # writes .cache/index/<version>/

Files written:

    trials.parquet   one row per trial: id, split, status, why_stopped and
                     its themes, key design fields, cleaned text
    vectors.npy      BioBERT vectors of the search fields (title, brief
                     summary, inclusion criteria), centred on the index mean
                     and scaled to length 1, float16, one block per field
    meta.json        data version, field order, weights, counts

Raw BioBERT vectors all point in nearly the same direction (cosine about
0.9 for any two trials), so cosine similarity on them says little. Taking
away the mean vector of the index first spreads them out: two random trials
then score about 0, and the 99th percentile is about 0.45.

Search: text similarity is the weighted cosine over the search fields that
both trials have. Structured matches (same phase, a shared therapeutic area,
same sponsor class) add a small bonus to the ranking score.
"""

import json
import logging

import numpy as np
import pandas as pd

from agent import config, data
from agent.themes import classify

logger = logging.getLogger(__name__)

STOPPED = ("TERMINATED", "WITHDRAWN", "SUSPENDED")

# Design fields kept from the structured features (all known at
# registration; enrollment and site counts are left out because the
# registry overwrites them when a trial stops).
DESIGN_FIELDS = [
    "n_arms", "has_dmc", "is_fda_regulated_drug", "is_fda_regulated_device",
    "allocation_randomized", "intervention_model_single_group",
    "masking_none", "n_masked_roles", "primary_purpose_treatment",
    "min_age_years", "max_age_years", "healthy_volunteers",
    "n_inclusion", "n_exclusion", "criteria_words",
    "n_primary_outcomes", "n_secondary_outcomes",
    "lead_sponsor_industry", "lead_sponsor_other", "n_collaborators",
    "has_industry_collaborator", "n_conditions", "n_interventions",
    "has_drug_intervention", "has_device_intervention",
    "has_behavioral_intervention", "has_procedure_intervention",
]
SLICE_FIELDS = ["phase", "sponsor_class", "region", "therapeutic_area",
                "age_group"]


def assign_splits(features):
    """Split label per trial: train / val / test for finished trials by
    registration date (the model pipeline's split), else "unfinished"."""
    finished = features.loc[features["label"].notna(),
                            ["nct_id", "study_first_submitted_date"]]
    order = pd.to_datetime(finished["study_first_submitted_date"],
                           errors="coerce").fillna(pd.Timestamp.min)
    ordered = finished.assign(_o=order).sort_values(["_o", "nct_id"])
    n_test = max(1, int(round(len(ordered) * config.TEST_SHARE)))
    train_val = ordered.iloc[:-n_test]
    n_val = max(1, int(round(len(train_val) * config.VAL_SHARE
                             / (1 - config.TEST_SHARE))))
    split = pd.Series("unfinished", index=features["nct_id"].values)
    split[train_val.iloc[:-n_val]["nct_id"].values] = "train"
    split[train_val.iloc[-n_val:]["nct_id"].values] = "val"
    split[ordered.iloc[-n_test:]["nct_id"].values] = "test"
    return split


def _read_aact(name, cols):
    """Read some columns of one AACT table (pipe-separated) from the data
    version, or None if the table was not downloaded.
    """
    path = config.DATA_DIR / name
    if not path.exists():
        return None
    return pd.read_csv(path, sep="|", dtype=str, keep_default_na=False,
                       usecols=cols)


def build_table():
    """One row per trial of the data version: its split, outcome, stop reason
    and themes, design fields, slices (phase, sponsor, region, area), lead
    sponsor, conditions and cleaned text. Only finished train and validation
    trials are searchable (in_index).
    """
    d = config.DATA_DIR
    features = pd.read_csv(d / "structured_features.csv",
                           dtype={"nct_id": str}).copy()
    slices = pd.read_csv(d / "trial_slices.csv", dtype={"nct_id": str})
    studies = _read_aact("studies.txt", [
        "nct_id", "brief_title", "official_title", "overall_status",
        "why_stopped", "phase", "start_date", "study_first_submitted_date"])
    studies = studies.drop_duplicates("nct_id")
    texts = pd.read_json(d / "text_all.jsonl", lines=True,
                         dtype={"nct_id": str})
    texts = texts[["nct_id", *config.TEXT_FIELDS]]

    table = features[["nct_id", "label", *DESIGN_FIELDS]].copy()
    table["split"] = assign_splits(features).reindex(
        table["nct_id"]).values
    table = table.merge(
        studies.rename(columns={"phase": "phase_raw",
                                "study_first_submitted_date": "registered"}),
        on="nct_id", how="left")
    table = table.merge(slices[["nct_id", *SLICE_FIELDS]], on="nct_id",
                        how="left")
    table["phase"] = table["phase"].fillna("NA")
    sponsors = _read_aact("sponsors.txt", ["nct_id", "lead_or_collaborator",
                                           "name"])
    if sponsors is not None:
        lead = sponsors[sponsors["lead_or_collaborator"] == "lead"] \
            .drop_duplicates("nct_id").set_index("nct_id")["name"]
        table["lead_sponsor"] = table["nct_id"].map(lead).fillna("")
    conditions = _read_aact("conditions.txt", ["nct_id", "name"])
    if conditions is not None:
        cond = conditions.groupby("nct_id")["name"].apply(
            lambda s: "; ".join(list(dict.fromkeys(s))[:6]))
        table["conditions"] = table["nct_id"].map(cond).fillna("")
    table = table.merge(texts, on="nct_id", how="left")
    for col in config.TEXT_FIELDS:
        table[col] = table[col].fillna("")
    table["why_stopped"] = table["why_stopped"].fillna("").str.strip()
    table["stopped"] = table["overall_status"].isin(STOPPED)
    table["themes"] = [
        "|".join(classify(r)) if s else ""
        for r, s in zip(table["why_stopped"], table["stopped"])]
    table["in_index"] = (table["split"].isin(["train", "val"])
                         & table["label"].notna())
    return table


def build_vectors(table):
    """Centred, unit-length vectors of the search fields, aligned with the
    table rows; and the centring means."""
    d = config.DATA_DIR / "embeddings"
    ids = (d / "ids.txt").read_text().split()
    pos = pd.Series(np.arange(len(ids)), index=ids)
    pos = pos[~pos.index.duplicated()]
    rows = pos.reindex(table["nct_id"]).to_numpy()
    blocks, means = [], {}
    for field in config.SEARCH_FIELDS:
        raw = np.load(d / f"{field}.npy").astype(np.float32)
        vec = np.zeros((len(table), raw.shape[1]), dtype=np.float32)
        ok = ~np.isnan(rows)
        vec[ok] = raw[rows[ok].astype(int)]
        present = np.linalg.norm(vec, axis=1) > 0
        ref = present & table["in_index"].to_numpy()
        mean = vec[ref].mean(axis=0)
        vec[present] -= mean
        norms = np.linalg.norm(vec, axis=1, keepdims=True)
        vec = np.divide(vec, norms, out=np.zeros_like(vec),
                        where=norms > 0)
        blocks.append(vec.astype(np.float16))
        means[field] = mean
    return np.stack(blocks), means


def build(force=False):
    """Build the index of the data version into config.INDEX_DIR (downloading
    the data first if needed): the trial table, the search vectors, their
    centring means and meta.json with counts and the stop-reason theme
    rates. Skipped when already built, unless force.
    """
    out = config.INDEX_DIR
    if (out / "meta.json").exists() and not force:
        logger.info("index already built in %s", out)
        return out
    version = data.download()
    out.mkdir(parents=True, exist_ok=True)
    table = build_table()
    vectors, means = build_vectors(table)
    table.to_parquet(out / "trials.parquet", index=False)
    np.save(out / "vectors.npy", vectors)
    np.save(out / "means.npy", np.stack([means[f]
                                         for f in config.SEARCH_FIELDS]))
    idx = table[table["in_index"]]
    meta = {
        "data_version": config.DATA_VERSION,
        "source": version,
        "search_fields": config.SEARCH_FIELDS,
        "n_trials": int(len(table)),
        "n_index": int(len(idx)),
        "n_index_stopped": int(idx["stopped"].sum()),
        "splits": table["split"].value_counts().to_dict(),
        "index_stop_rate": float(idx["stopped"].mean()),
        "theme_rates": theme_rates(idx),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    logger.info("index: %d past trials (%d stopped) of %d", meta["n_index"],
                meta["n_index_stopped"], meta["n_trials"])
    return out


def theme_rates(rows):
    """Share of stopped trials with each theme."""
    stopped = rows[rows["stopped"]]
    counts = {}
    for themes in stopped["themes"]:
        for t in themes.split("|"):
            if t:
                counts[t] = counts.get(t, 0) + 1
    return {t: round(c / max(1, len(stopped)), 4)
            for t, c in sorted(counts.items(), key=lambda x: -x[1])}


class TrialIndex:
    """The built index, loaded in memory (about 200 MB)."""

    def __init__(self, folder=None):
        """Load the index from `folder` (default config.INDEX_DIR) and
        precompute the lookups search needs.
        """
        folder = folder or config.INDEX_DIR
        self.meta = json.loads((folder / "meta.json").read_text())
        self.table = pd.read_parquet(folder / "trials.parquet")
        self.vectors = np.load(folder / "vectors.npy").astype(np.float32)
        self.fields = list(self.meta["search_fields"])
        self.weights = np.array([self.meta["search_fields"][f]
                                 for f in self.fields], dtype=np.float32)
        self.row = pd.Series(np.arange(len(self.table)),
                             index=self.table["nct_id"].values)
        self.in_index = self.table["in_index"].to_numpy()
        self.stopped = self.table["stopped"].to_numpy()
        self.areas = [set(str(a).split("|")) if isinstance(a, str) else set()
                      for a in self.table["therapeutic_area"]]
        # Trials from the registry API (agent/ctgov.py), not in the data
        # version: nct_id -> (record, search vectors fields x dims).
        self.external = {}
        means = folder / "means.npy"
        self.means = np.load(means).astype(np.float32) if means.exists() \
            else None

    @classmethod
    def load(cls, build_if_missing=True):
        """The index of the configured data version, built first if it is not
        there yet.
        """
        if build_if_missing and not (config.INDEX_DIR / "meta.json").exists():
            build()
        return cls()

    def has(self, nct_id):
        """True if the trial is in the data version (any split)."""
        return nct_id in self.row.index

    def known(self, nct_id):
        """True if the trial is in the data version or was added from the
        registry API."""
        return self.has(nct_id) or nct_id in self.external

    def record(self, nct_id):
        """All fields of one trial as a dict."""
        if nct_id in self.external:
            return dict(self.external[nct_id][0])
        return self.table.iloc[int(self.row[nct_id])].to_dict()

    def search_vectors(self, vectors):
        """Centred, unit-length search-field vectors of a trial from its raw
        BioBERT vectors ({field: 768 numbers}), as build_vectors() makes
        them; zeros for a missing or empty field."""
        dims = self.vectors.shape[2]
        out = np.zeros((len(self.fields), dims), dtype=np.float32)
        for k, field in enumerate(self.fields):
            v = (vectors or {}).get(field)
            if v is None or self.means is None:
                continue
            v = np.asarray(v, dtype=np.float32)
            if np.linalg.norm(v) == 0:
                continue
            v = v - self.means[k]
            n = np.linalg.norm(v)
            out[k] = v / n if n > 0 else 0
        return out

    def add_external(self, record, vectors=None):
        """Add a trial built from the registry API so the agent can explain
        it; vectors are its raw BioBERT vectors (or None)."""
        self.external[record["nct_id"]] = (record,
                                           self.search_vectors(vectors))
        while len(self.external) > 500:
            self.external.pop(next(iter(self.external)))

    def _query(self, nct_id):
        """(row or None, search vectors, record, areas) of the trial being
        explained."""
        if nct_id in self.external:
            rec, q = self.external[nct_id]
            areas = set(str(rec.get("therapeutic_area") or "").split("|"))
            return None, q, rec, areas
        i = int(self.row[nct_id])
        return i, self.vectors[:, i, :], self.table.iloc[i], self.areas[i]

    def is_indexed(self, nct_id):
        """True if the trial is a finished past trial that search can return.
        """
        return self.has(nct_id) and bool(self.in_index[self.row[nct_id]])

    def text_similarity(self, nct_id):
        """Weighted centred cosine between one trial and every trial."""
        q = self._query(nct_id)[1]                  # fields x dims
        has_q = np.linalg.norm(q, axis=1) > 0
        sims = np.einsum("fnd,fd->fn", self.vectors, q)
        has_t = np.linalg.norm(self.vectors, axis=2) > 0
        w = (self.weights[:, None] * has_q[:, None] * has_t)
        total = w.sum(axis=0)
        return np.divide((w * sims).sum(axis=0), total,
                         out=np.zeros(len(total), dtype=np.float32),
                         where=total > 0)

    def search(self, nct_id, k_stopped=40, k_completed=60, pool=100):
        """Similar past trials: the top stopped ones (with a recorded
        reason), the top completed ones, and the stop rate among the
        `pool` most similar finished trials."""
        i, _, me, mine = self._query(nct_id)
        text = self.text_similarity(nct_id)
        bonus = np.zeros(len(text), dtype=np.float32)
        bonus += 0.05 * (self.table["phase"].to_numpy() == me["phase"])
        bonus += 0.03 * (self.table["sponsor_class"].to_numpy()
                         == me["sponsor_class"])
        bonus += 0.05 * np.array([bool(mine & a) for a in self.areas])
        score = text + bonus
        ok = self.in_index.copy()
        if i is not None:
            ok[i] = False
        has_reason = self.table["why_stopped"].to_numpy() != ""

        def top(mask, k):
            """The k best-ranked rows among those in `mask`, as (row, text
            similarity, ranking score).
            """
            idx = np.flatnonzero(mask)
            idx = idx[np.argsort(-score[idx])[:k]]
            return [(int(j), float(text[j]), float(score[j])) for j in idx]

        stopped = top(ok & self.stopped & has_reason, k_stopped)
        completed = top(ok & ~self.stopped, k_completed)
        nearest = top(ok, pool)
        rate = float(np.mean([self.stopped[j] for j, _, _ in nearest])) \
            if nearest else 0.0
        return {"stopped": stopped, "completed": completed,
                "pool_stop_rate": rate, "pool_size": len(nearest),
                "pool_rows": [j for j, _, _ in nearest]}


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(description="Build the trial index.")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    print(build(force=args.force))
