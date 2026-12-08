"""Trials typed in on the page (agent/draft.py) and the PDF prefill
(agent/pdfread.py): the form gives exactly the inputs of the NCT fetch, the
endpoints validate and gate, and Claude's PDF answers are checked against
the document. Registry and Claude are mocked."""

import copy
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent import accounts, ctgov, draft, llm, pdfread
from agent.graph import Resources
from agent.service import create_app

from test_registry import NEW, STUDY, registry

CODE = "test-code"
PDF = (Path(__file__).parent / "fixtures" / "synopsis.pdf").read_bytes()


class FeatureScorer:
    """A scorer whose answer depends on every input, so two trials score
    the same only if their features and text vectors are the same."""
    card = {"run_id": "run-test"}

    def __init__(self):
        self.external = {}

    def add_external(self, nct_id, features, vectors):
        self.external[nct_id] = (features, vectors)

    def score(self, nct_id):
        f, v = self.external.get(nct_id, ({}, None))
        total = sum((i + 1) * float(f[k]) for i, k in enumerate(sorted(f)))
        p = (total % 997) / 997
        return {"model": "stub", "model_run": "run-test", "raw_score": p,
                "threshold": 0.5, "flagged": p >= .5, "probability": p,
                "band": "high" if p >= .3 else "low",
                "drivers": {"up": [], "down": []}}


class StubExplainer:
    def __init__(self, index):
        self.resources = Resources(index=index, scorer=FeatureScorer(),
                                   use_llm=True)


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_USERS_DIR", str(tmp_path / "users"))
    monkeypatch.setenv("AGENT_SESSION_SECRET", "test-only-key")
    monkeypatch.setenv("AGENT_PASSCODE", CODE)
    for rl in (accounts.SIGNIN_PER_IP, accounts.SIGNIN_PER_EMAIL,
               accounts.SIGNUP_PER_IP):
        rl.hits.clear()


def client(index):
    return TestClient(create_app(lambda: StubExplainer(index)),
                      base_url="https://testserver")


def sign_in(c):
    assert c.post("/api/auth/signup", json={
        "email": "ana@example.test",
        "password": "test-pass-123"}).status_code == 201


def variants():
    """The fixture study and edge cases of the mapping."""
    out = [copy.deepcopy(STUDY)]
    obs = copy.deepcopy(STUDY)                      # observational, no sites
    ps = obs["protocolSection"]
    ps["designModule"] = {"studyType": "OBSERVATIONAL", "designInfo": {
        "observationalModel": "COHORT", "timePerspective": "PROSPECTIVE"}}
    ps["contactsLocationsModule"] = {}
    ps["eligibilityModule"]["eligibilityCriteria"] = "* Adults\n* Smokers"
    ps["sponsorCollaboratorsModule"]["leadSponsor"]["class"] = "AMBIG"
    ps["eligibilityModule"]["maximumAge"] = "1 Year"
    out.append(obs)
    return out


# ---------- the form gives the same inputs as the NCT fetch ----------

@pytest.mark.parametrize("study", variants())
def test_form_equals_fetch(study):
    fetched = ctgov.build(study)
    d = draft.clean(draft.from_study(study))
    typed = ctgov.build_tables(draft.tables(d, "NCT99990001"))
    assert typed.features == fetched.features
    assert typed.texts == fetched.texts


def test_form_score_equals_fetch_score(tiny_index, monkeypatch):
    monkeypatch.setattr(ctgov, "get_json", registry())
    with client(tiny_index) as c:
        sign_in(c)
        live = c.get(f"/api/live/{NEW}").json()
        pre = c.get(f"/api/draft/prefill/{NEW}").json()
        assert pre["draft"]["phase"] == "PHASE1/PHASE2"
        assert pre["draft"]["inclusion"] == "Age 18+\nGlioma"
        typed = c.post("/api/draft/score", json={"draft": pre["draft"],
                                                 "source": "example"}).json()
        assert typed["score"]["probability"] == live["score"]["probability"]
        assert typed["score"]["raw_score"] == live["score"]["raw_score"]
        assert typed["source"] == "example"
        assert draft.DRAFT_RE.match(typed["draft_id"])
        # one changed field changes the score
        edited = dict(pre["draft"], n_arms=5)
        other = c.post("/api/draft/score", json={"draft": edited}).json()
        assert other["score"]["probability"] != typed["score"]["probability"]
        assert other["draft_id"] != typed["draft_id"]


# ---------- the form endpoints ----------

def test_form_definition(tiny_index):
    with client(tiny_index) as c:
        assert c.get("/api/draft/form").status_code == 401
        sign_in(c)
        body = c.get("/api/draft/form").json()
        groups = [g["group"] for g in body["groups"]]
        assert groups == ["Basics", "Design", "Sponsor & oversight",
                          "Participants", "Interventions & conditions",
                          "Dates", "Text"]
        keys = {f["key"] for g in body["groups"] for f in g["fields"]}
        assert {"phase", "masked_roles", "n_sites", "areas", "inclusion",
                "outcomes", "start_date", "registration_date"} <= keys
        phase = next(f for g in body["groups"] for f in g["fields"]
                     if f["key"] == "phase")
        assert ["PHASE1/PHASE2", "Phase 1 / phase 2"] in phase["options"]
        assert body["examples"] and body["pdf"]["per_day"] >= 1


def test_draft_validation(tiny_index):
    with client(tiny_index) as c:
        sign_in(c)
        ok = draft.defaults() | {"brief_title": "My trial"}
        r = c.post("/api/draft/score", json={"draft": ok})
        assert r.status_code == 200 and r.json()["source"] == "manual"
        assert r.json()["registered"]                 # today by default
        for bad in ({"phase": "PHASE9"}, {"n_arms": -1}, {"n_arms": 2.5},
                    {"start_date": "next spring"}, {"brief_title": ""},
                    {"areas": ["not an area"]},
                    {"brief_summary": "x" * 50000}):
            r = c.post("/api/draft/score", json={"draft": ok | bad})
            assert r.status_code == 422, bad
        assert c.post("/api/draft/score", json={"draft": ok,
                                                "source": "x"}
                      ).status_code == 422


def test_prefill_unknown_and_down(tiny_index, monkeypatch):
    with client(tiny_index) as c:
        sign_in(c)
        assert c.get("/api/draft/prefill/NCT99990009").status_code == 404
        assert c.get("/api/draft/prefill/abc").status_code == 422

        def down(path, params=None, opener=None):
            raise ctgov.Unavailable("timeout")
        monkeypatch.setattr(ctgov, "get_json", down)
        assert c.get(f"/api/draft/prefill/{NEW}").status_code == 503


def test_agent_run_for_a_draft_needs_code_and_matching_id(tiny_index):
    with client(tiny_index) as c:
        sign_in(c)
        d = draft.clean(draft.defaults() | {"brief_title": "My trial"})
        did = draft.draft_id(d)
        body = {"nct_id": did, "draft": d}
        assert c.post("/api/explain/stream", json=body).status_code == 401
        h = {"X-Access-Code": CODE}
        wrong = {"nct_id": did, "draft": d | {"n_arms": 7}}
        assert c.post("/api/explain/stream", json=wrong,
                      headers=h).status_code == 422


# ---------- the PDF prefill ----------

def test_pdf_text_and_limits():
    text = pdfread.pdf_text(PDF)
    assert "Drug Q" in text and "FEV1" in text
    with pytest.raises(pdfread.PdfError):
        pdfread.pdf_text(b"not a pdf at all")
    with pytest.raises(pdfread.PdfError):
        pdfread.pdf_text(b"%PDF-" + b"0" * (pdfread.MAX_BYTES + 1))
    with pytest.raises(pdfread.PdfError):
        pdfread.pdf_text(b"%PDF-1.4 broken")


def test_claude_answers_are_checked_against_the_document():
    text = pdfread.pdf_text(PDF)
    entries = [
        {"key": "phase", "value": "PHASE2", "quote": "Phase: Phase 2."},
        {"key": "n_arms", "value": "2", "quote": "Number of arms: 2"},
        {"key": "allocation", "value": "RANDOMIZED", "quote": "randomized"},
        {"key": "n_sites", "value": "12",
         "quote": "Planned number of sites: 12"},
        {"key": "brief_title", "value": "A Phase 2 Study of Drug Q in Adults "
         "With Asthma", "quote": "A Phase 2 Study of Drug Q"},
        # invented: the quote is not in the document
        {"key": "dmc", "value": "yes", "quote": "an independent DMC"},
        # not an allowed value
        {"key": "masking", "value": "BLIND", "quote": "double-blind"},
        # text that is not in the document
        {"key": "brief_summary", "value": "Drug Q cures asthma.",
         "quote": "Drug Q"},
        {"key": "min_age", "value": "eighteen", "quote": "aged 18"},
    ]
    got = pdfread.check(entries, text)
    assert got == {"phase": "PHASE2", "n_arms": 2,
                   "allocation": "RANDOMIZED", "n_sites": 12,
                   "brief_title": "A Phase 2 Study of Drug Q in Adults With "
                                  "Asthma"}


def test_pdf_endpoint(tiny_index, monkeypatch):
    calls = []

    async def fake_claude(system, prompt, schema, model=None, **kw):
        calls.append(prompt)
        assert "Drug Q" in prompt and schema["required"] == ["fields"]
        return {"fields": [
            {"key": "phase", "value": "PHASE2", "quote": "Phase: Phase 2."},
            {"key": "n_arms", "value": "2", "quote": "Number of arms: 2"},
            {"key": "dmc", "value": "yes", "quote": "invented"}]}
    monkeypatch.setattr(llm, "complete_json", fake_claude)
    import agent.service as service
    monkeypatch.setattr(service, "PDF_PER_DAY", 2)
    h = {"Content-Type": "application/pdf"}
    with client(tiny_index) as c:
        assert c.post("/api/draft/pdf", content=PDF,
                      headers=h).status_code == 401
        sign_in(c)
        r = c.post("/api/draft/pdf", content=PDF, headers=h)
        assert r.status_code == 200
        assert r.json()["values"] == {"phase": "PHASE2", "n_arms": 2}
        assert r.json()["filled"] == ["n_arms", "phase"]
        assert r.json()["uses_left_today"] == 1
        assert c.post("/api/draft/pdf", content=b"hello",
                      headers={"Content-Type": "text/plain"}
                      ).status_code == 415
        assert c.post("/api/draft/pdf", content=b"not a pdf",
                      headers=h).status_code == 422
        assert c.post("/api/draft/pdf", content=PDF,
                      headers=h).status_code == 200
        r = c.post("/api/draft/pdf", content=PDF, headers=h)
        assert r.status_code == 429                    # daily limit
    assert len(calls) == 2                              # no call when refused
