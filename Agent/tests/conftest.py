"""Test fixtures: a tiny index written to a temporary folder (hand-made
records, test-only), a stub scorer and a stub Claude. No network, no
data download, no LLM call."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# no BioBERT in the tests: text features use the training means
os.environ.setdefault("AGENT_TEXT_MODEL", "off")

from agent import config  # noqa: E402
from agent.index import TrialIndex  # noqa: E402

QUERY = "NCT90000001"


@pytest.fixture(autouse=True)
def no_registry(monkeypatch):
    """No network: the ClinicalTrials.gov API knows no study unless a test
    patches agent.ctgov.get_json."""
    from agent import ctgov

    def nothing(path, params=None, opener=None):
        raise ctgov.NotFound(path)
    monkeypatch.setattr(ctgov, "get_json", nothing)


def _record(nct, split, status, why, title, n_excl, single):
    stopped = status in ("TERMINATED", "WITHDRAWN", "SUSPENDED")
    from agent.themes import classify
    return {
        "nct_id": nct, "split": split, "overall_status": status,
        "label": None if split == "unfinished" else float(stopped),
        "why_stopped": why, "themes": "|".join(classify(why)) if stopped
        else "", "stopped": stopped,
        "in_index": split in ("train", "val"),
        "brief_title": title, "official_title": title, "phase": "PHASE2",
        "sponsor_class": "OTHER", "therapeutic_area": "neoplasms",
        "region": "US_ONLY", "age_group": "ADULT_ONLY",
        "lead_sponsor": "Test University", "conditions": "Cancer",
        "registered": "2019-05-01", "start_date": "2019-09-01",
        "n_arms": 1.0, "n_inclusion": 8.0, "n_exclusion": n_excl,
        "criteria_words": 200.0 + 10 * n_excl, "min_age_years": 18.0,
        "max_age_years": 75.0, "n_primary_outcomes": 1.0,
        "n_secondary_outcomes": 2.0, "n_collaborators": 0.0,
        "n_conditions": 1.0, "n_interventions": 1.0, "has_dmc": 0.0,
        "allocation_randomized": 0.0,
        "intervention_model_single_group": float(single),
        "masking_none": 1.0, "healthy_volunteers": 0.0,
        "lead_sponsor_industry": 0.0, "lead_sponsor_other": 1.0,
        "has_industry_collaborator": 0.0, "is_fda_regulated_drug": 1.0,
        "has_device_intervention": 0.0, "has_behavioral_intervention": 0.0,
        "title": title, "brief_summary": f"Summary of {title}.",
        "detailed_description": "", "inclusion": "", "exclusion": "",
        "outcomes": "",
    }


def tiny_records():
    rows = [_record(QUERY, "test", "TERMINATED", "Slow accrual",
                    "Query trial", 20, 1)]
    reasons = ["Slow accrual", "Lack of funding", "Poor recruitment",
               "Sponsor decision", "No participants enrolled",
               "Study halted due to COVID-19 pandemic"]
    for i, why in enumerate(reasons):
        rows.append(_record(f"NCT9100000{i}", "train", "TERMINATED", why,
                            f"Stopped trial {i}", 18, 1))
    for i in range(7):
        rows.append(_record(f"NCT9200000{i}", "val", "COMPLETED", "",
                            f"Completed trial {i}", 6, 0))
    rows.append(_record("NCT93000000", "test", "TERMINATED", "Toxicity",
                        "A test-split trial", 5, 0))
    return rows


@pytest.fixture
def tiny_index(tmp_path):
    rows = tiny_records()
    table = pd.DataFrame(rows)
    rng = np.random.default_rng(0)
    base = rng.normal(size=(3, 1, 16))
    vec = base + 0.3 * rng.normal(size=(3, len(rows), 16))
    vec /= np.linalg.norm(vec, axis=2, keepdims=True)
    table.to_parquet(tmp_path / "trials.parquet", index=False)
    np.save(tmp_path / "vectors.npy", vec.astype(np.float16))
    idx = table[table["in_index"]]
    meta = {"data_version": "test", "search_fields": config.SEARCH_FIELDS,
            "n_trials": len(table), "n_index": int(len(idx)),
            "index_stop_rate": float(idx["stopped"].mean()),
            "theme_rates": {"enrollment": 0.33, "covid": 0.22,
                            "operations": 0.19, "other": 0.17,
                            "sponsor_decision": 0.14, "funding": 0.12,
                            "efficacy": 0.04, "safety": 0.03}}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    return TrialIndex(tmp_path)


class StubScorer:
    card = {"run_id": "run-test"}

    def __init__(self):
        self.external = {}

    def add_external(self, nct_id, features, vectors):
        self.external[nct_id] = (features, vectors)

    def score(self, nct_id):
        return {"model": "stub",
                "feature_source": "ctgov_api+text_means"
                if nct_id in self.external else "data_version", "model_run": "run-test", "raw_score": 0.7,
                "threshold": 0.5, "flagged": True, "probability": 0.35,
                "band": "high",
                "drivers": {"up": [{"element": "number of exclusion "
                                               "criteria",
                                    "contribution": 0.2}],
                            "down": []}}


class StubLLM:
    """Returns queued replies in order and records the prompts."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def __call__(self, system, prompt, schema, model=None, **kw):
        self.calls.append({"system": system, "prompt": prompt})
        reply = self.replies.pop(0)
        return reply(prompt) if callable(reply) else reply


@pytest.fixture
def low_threshold(monkeypatch):
    """The tiny random vectors are less similar than real neighbours."""
    monkeypatch.setattr(config, "MIN_SIMILARITY", -1.0)
    monkeypatch.setattr(config, "MIN_EVIDENCE", 1)
