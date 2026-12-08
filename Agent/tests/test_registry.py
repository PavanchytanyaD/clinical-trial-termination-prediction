"""Trials from the ClinicalTrials.gov API v2 (agent/ctgov.py): the mapping
onto the pipeline's features, live scoring and the agent for a trial that
is not in the data version, the join proxy, and the login gate. The API is
mocked: no network."""

import asyncio
import copy

import numpy as np
import pytest
from fastapi.testclient import TestClient

from agent import accounts, ctgov
from agent.graph import Resources, build_graph
from agent.service import create_app

from conftest import QUERY, StubLLM, StubScorer

CODE = "test-code"
NEW = "NCT99990001"          # not in the tiny index
# A hand-made study in the API v2 shape (test-only values).
STUDY = {
    "protocolSection": {
        "identificationModule": {
            "nctId": NEW, "briefTitle": "Drug X for glioma",
            "officialTitle": "A Phase 2 Trial of Drug X in Recurrent Glioma"},
        "statusModule": {
            "overallStatus": "TERMINATED", "whyStopped": "Slow accrual",
            "startDateStruct": {"date": "2023-03"},
            "studyFirstSubmitDate": "2022-11-02"},
        "sponsorCollaboratorsModule": {
            "leadSponsor": {"name": "Test Pharma", "class": "INDUSTRY"},
            "collaborators": [{"name": "NCI", "class": "NIH"},
                              {"name": "Uni", "class": "OTHER"}]},
        "oversightModule": {"oversightHasDmc": True,
                            "isFdaRegulatedDrug": True,
                            "isFdaRegulatedDevice": False},
        "descriptionModule": {"briefSummary": "Tests drug X.",
                              "detailedDescription": ""},
        "conditionsModule": {"conditions": ["Glioma", "Brain Tumor"]},
        "designModule": {
            "studyType": "INTERVENTIONAL", "phases": ["PHASE1", "PHASE2"],
            "designInfo": {
                "allocation": "RANDOMIZED", "interventionModel": "PARALLEL",
                "primaryPurpose": "TREATMENT",
                "maskingInfo": {"masking": "DOUBLE",
                                "whoMasked": ["PARTICIPANT",
                                              "INVESTIGATOR"]}}},
        "armsInterventionsModule": {
            "armGroups": [{"label": "A"}, {"label": "B"}],
            "interventions": [{"type": "DRUG"}, {"type": "DRUG"},
                              {"type": "RADIATION"}]},
        "outcomesModule": {
            "primaryOutcomes": [{"measure": "PFS", "description": "months"}],
            "secondaryOutcomes": [{"measure": "OS"}, {"measure": "AEs"}]},
        "eligibilityModule": {
            "eligibilityCriteria": "Inclusion Criteria:\n\n* Age 18+\n* "
                                   "Glioma\n\nExclusion Criteria:\n\n* "
                                   "Pregnancy",
            "healthyVolunteers": False, "sex": "ALL",
            "minimumAge": "18 Years", "maximumAge": "6 Months",
            "stdAges": ["ADULT", "OLDER_ADULT"]},
        "contactsLocationsModule": {"locations": [
            {"facility": "Mayo", "city": "Rochester", "state": "Minnesota",
             "country": "United States", "status": "RECRUITING"},
            {"facility": "Charite", "city": "Berlin",
             "country": "Germany"}]},
    },
    "derivedSection": {
        "conditionBrowseModule": {
            "meshes": [{"term": "Glioma"}],
            "ancestors": [{"term": "Neoplasms"},
                          {"term": "Nervous System Diseases"}]}},
}


def registry(study=STUDY, search=None):
    """A stand-in for ctgov.get_json."""
    def get(path, params=None, opener=None):
        if path == f"/studies/{NEW}":
            return copy.deepcopy(study)
        if path == "/studies" and search is not None:
            search.append(params)
            return {"totalCount": 1, "nextPageToken": "TOKEN2", "studies": [
                copy.deepcopy(study)]}
        raise ctgov.NotFound(path)
    return get


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_USERS_DIR", str(tmp_path / "users"))
    monkeypatch.setenv("AGENT_SESSION_SECRET", "test-only-key")
    monkeypatch.setenv("AGENT_PASSCODE", CODE)
    for rl in (accounts.SIGNIN_PER_IP, accounts.SIGNIN_PER_EMAIL,
               accounts.SIGNUP_PER_IP):
        rl.hits.clear()


class StubExplainer:
    def __init__(self, index):
        self.resources = Resources(index=index, scorer=StubScorer(),
                                   use_llm=True)


def client(index):
    return TestClient(create_app(lambda: StubExplainer(index)),
                      base_url="https://testserver")


def sign_in(c):
    assert c.post("/api/auth/signup", json={
        "email": "ana@example.test",
        "password": "test-pass-123"}).status_code == 201


# ---------- the mapping onto the pipeline's features ----------

def test_features_follow_the_pipeline_definitions():
    b = ctgov.build(STUDY)
    f = b.features
    assert len([k for k in f if not k.startswith("txt_")]) == 155
    assert f["phase_phase1_phase2"] == 1 and f["phase_phase2"] == 0
    assert f["study_type_interventional"] == 1 and f["n_arms"] == 2
    assert f["has_dmc"] == 1 and f["is_fda_regulated_device"] == 0
    assert f["start_year"] == 2023 and f["registration_year"] == 2022
    assert f["allocation_randomized"] == 1 and f["masking_double"] == 1
    assert f["n_masked_roles"] == 2
    assert f["n_facilities"] == 2 and f["has_us_facility"] == 1
    assert f["has_single_facility"] == 0 and f["n_countries"] == 2
    assert f["min_age_years"] == 18 and f["max_age_years"] == 0.5
    assert f["n_primary_outcomes"] == 1 and f["n_secondary_outcomes"] == 2
    assert f["adult"] == 1 and f["child"] == 0
    assert f["n_inclusion"] == 2 and f["n_exclusion"] == 1
    assert f["lead_sponsor_industry"] == 1 and f["n_collaborators"] == 2
    assert f["has_nih_collaborator"] == 1
    assert f["has_industry_collaborator"] == 0
    assert f["n_interventions"] == 3 and f["has_drug_intervention"] == 1
    assert f["has_radiation_intervention"] == 1
    assert f["area_neoplasms"] == 1 and f["area_nervous_system_diseases"] == 1
    assert f["n_areas"] == 2 and f["n_conditions"] == 2
    assert f["n_facilities_missing"] == 0 and f["start_year_missing"] == 0


def test_text_and_record():
    b = ctgov.build(STUDY)
    assert b.texts["title"].startswith("A Phase 2 Trial")
    assert b.texts["inclusion"] == "Age 18+\nGlioma"
    assert b.texts["exclusion"] == "Pregnancy"
    assert b.texts["outcomes"] == "PFS: months\nOS\nAEs"
    r = b.record
    assert r["region"] == "US_AND_NON_US" and r["age_group"] == "ADULT_ONLY"
    assert r["therapeutic_area"] == "neoplasms|nervous system diseases"
    assert r["phase"] == "PHASE1/PHASE2" and r["in_index"] is False
    assert b.status == "TERMINATED" and b.why_stopped == "Slow accrual"


def test_no_sites_counts_zero_facilities():
    study = copy.deepcopy(STUDY)
    study["protocolSection"]["contactsLocationsModule"] = {}
    f = ctgov.build(study).features
    assert f["n_facilities"] == 0 and f["n_facilities_missing"] == 0
    assert f["has_us_facility_missing"] == 1


# ---------- live scoring of a trial outside the data version ----------

def test_live_score_from_the_registry(tiny_index, monkeypatch):
    monkeypatch.setattr(ctgov, "get_json", registry())
    with client(tiny_index) as c:
        sign_in(c)
        body = c.get(f"/api/live/{NEW}").json()
        assert body["title"] == "Drug X for glioma"
        assert body["score"]["feature_source"] == "ctgov_api+text_means"
        assert "overall_status" not in body and "why_stopped" not in body
        out = c.get(f"/api/outcome/{NEW}").json()
        assert out == {"overall_status": "TERMINATED",
                       "why_stopped": "Slow accrual"}
        enroll = c.get(f"/api/enrollment/{NEW}").json()
        assert enroll["recruiting"] is False
        assert c.get("/api/live/NCT99990002").status_code == 404


def test_registry_down_is_a_503(tiny_index, monkeypatch):
    def down(path, params=None, opener=None):
        raise ctgov.Unavailable("timeout")
    monkeypatch.setattr(ctgov, "get_json", down)
    with client(tiny_index) as c:
        sign_in(c)
        r = c.get(f"/api/live/{NEW}")
        assert r.status_code == 503 and "ClinicalTrials.gov" in r.json()[
            "detail"]


def test_agent_explains_a_registry_trial(tiny_index, low_threshold):
    b = ctgov.build(STUDY)
    scorer = StubScorer()
    scorer.add_external(NEW, b.features, None)
    tiny_index.add_external(b.record, None)
    llm = StubLLM([{"declined": False, "summary": "May stop.",
                    "likely_reasons": [], "risk_factors": [],
                    "design_suggestions": []}])
    res = Resources(index=tiny_index, scorer=scorer, llm_json=llm,
                    use_llm=True, review=False)
    state = asyncio.run(build_graph(res).ainvoke({"nct_id": NEW}))
    rep = state["report"]
    assert rep["nct_id"] == NEW and rep["title"] == "Drug X for glioma"
    assert "why_stopped" not in state["trial"]          # outcome hidden
    assert NEW not in [e["nct_id"] for e in state["pack"]["evidence"]]
    assert state["neighbors"]["stopped"]                 # found past trials


def test_search_vectors_are_centred_and_unit_length(tiny_index):
    tiny_index.means = np.ones((len(tiny_index.fields), 16),
                               dtype=np.float32)
    vec = {f: np.full(16, 3.0, dtype=np.float32) for f in tiny_index.fields}
    vec["title"] = np.zeros(16, dtype=np.float32)
    q = tiny_index.search_vectors(vec)
    assert np.allclose(np.linalg.norm(q[1:], axis=1), 1)
    assert np.linalg.norm(q[0]) == 0                       # empty field


# ---------- "Find a trial to join" ----------

def test_join_proxy(tiny_index, monkeypatch):
    calls = []
    monkeypatch.setattr(ctgov, "get_json", registry(search=calls))
    with client(tiny_index) as c:
        assert c.get("/api/join?cond=glioma").status_code == 401
        sign_in(c)
        body = c.get("/api/join", params={"cond": "glioma",
                                          "loc": "Berlin"}).json()
        assert body["total"] == 1 and body["next"] == "TOKEN2"
        row = body["studies"][0]
        assert row["nct_id"] == NEW and row["sponsor"] == "Test Pharma"
        assert row["locations"][0]["place"] == "Berlin, Germany"  # nearest
        assert calls[0]["query.locn"] == "Berlin"
        assert "RECRUITING" in calls[0]["filter.overallStatus"]
        c.get("/api/join", params={"cond": "glioma", "status": "recruiting",
                                   "page": "TOKEN2"})
        assert calls[1]["filter.overallStatus"] == "RECRUITING"
        assert calls[1]["pageToken"] == "TOKEN2"
        assert c.get("/api/join?cond=").status_code == 422
        assert c.get("/api/join?cond=x&status=all").status_code == 422
        assert c.get("/api/join?cond=x&page=a%20b").status_code == 422


def test_join_registry_down(tiny_index, monkeypatch):
    def down(path, params=None, opener=None):
        raise ctgov.Unavailable("timeout")
    monkeypatch.setattr(ctgov, "get_json", down)
    with client(tiny_index) as c:
        sign_in(c)
        assert c.get("/api/join?cond=glioma").status_code == 503


def test_cache_keeps_answers_briefly(monkeypatch):
    cache = ctgov.TTLCache(size=2, ttl=60)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.put("c", 3)
    assert cache.get("a") is None and cache.get("c") == 3
    now = [1000.0]
    monkeypatch.setattr(ctgov.time, "monotonic", lambda: now[0])
    cache.put("d", 4)
    now[0] += 61
    assert cache.get("d") is None


# ---------- the login gate ----------

SIGNED_IN_ONLY = ["/api/report/" + QUERY, "/api/browse", "/api/live/" + QUERY,
                  "/api/outcome/" + QUERY, "/api/enrollment/" + QUERY,
                  "/api/join?cond=glioma"]
MACHINE = ["/api/meta", "/api/trials", "/api/score/" + QUERY]


def test_signed_out_sees_only_the_landing_page(tiny_index):
    with client(tiny_index) as c:
        page = c.get("/")
        assert page.status_code == 200 and "Sign in" in page.text
        for word in ("NCT0", "analyze", "13,446", "24,235"):
            assert word not in page.text                   # no data
        assert c.get("/about").status_code == 200
        assert c.get("/health").status_code == 200
        for path in SIGNED_IN_ONLY + MACHINE:
            assert c.get(path).status_code == 401, path
        assert c.post("/predict", json={"instances": [QUERY]}
                      ).status_code == 401
        assert c.post("/api/explain/stream", json={"nct_id": QUERY}
                      ).status_code == 401
        assert c.post("/explain", json={"nct_id": QUERY}).status_code == 401


def test_machines_use_the_access_code(tiny_index):
    with client(tiny_index) as c:
        h = {"X-Access-Code": CODE}
        for path in MACHINE:
            assert c.get(path, headers=h).status_code == 200, path
        r = c.post("/predict", json={"instances": [QUERY]}, headers=h)
        assert r.json()["predictions"][0]["probability"] == 0.35
        # a wrong code, and the code alone for the app's endpoints
        assert c.get(MACHINE[2], headers={"X-Access-Code": "nope"}
                     ).status_code == 401
        for path in SIGNED_IN_ONLY:
            assert c.get(path, headers=h).status_code == 401, path


def test_no_configured_code_means_no_machine_access(tiny_index, monkeypatch):
    monkeypatch.delenv("AGENT_PASSCODE")
    with client(tiny_index) as c:
        assert c.get(MACHINE[2], headers={"X-Access-Code": ""}
                     ).status_code == 401


def test_live_runs_need_the_code_even_signed_in(tiny_index):
    with client(tiny_index) as c:
        sign_in(c)
        r = c.post("/api/explain/stream", json={"nct_id": QUERY})
        assert r.status_code == 401
        assert c.get(MACHINE[2]).status_code == 200     # session is enough


def test_years_are_aligned_to_the_training_year():
    import pandas as pd
    from agent.scoring import Scorer
    fake = type("S", (), {})()
    fake.features = pd.DataFrame({
        "registration_year": [2019.0] * 4, "registration_year_missing": [0] * 4,
        "start_year": [2015.0, 2019.0, 2020.0, 2030.0],
        "start_year_missing": [0] * 4})
    f = Scorer.align_years(fake, {"registration_year": 2025.0,
                                  "registration_year_missing": 0,
                                  "start_year": 2026.0,
                                  "start_year_missing": 0})
    assert f["registration_year"] == 2019 and f["start_year"] == 2020
    far = Scorer.align_years(fake, {"registration_year": 1990.0,
                                    "registration_year_missing": 0,
                                    "start_year": 2030.0,
                                    "start_year_missing": 0})
    assert far["start_year"] == 2030                     # clipped to range
    missing = {"registration_year": 0.0, "registration_year_missing": 1,
               "start_year": 2026.0, "start_year_missing": 0}
    assert Scorer.align_years(fake, missing) == missing
