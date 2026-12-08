"""The FastAPI service with the explainer stubbed."""

import json

import pytest
from fastapi.testclient import TestClient

from agent import llm
from agent.graph import Resources
from agent.service import create_app

from conftest import QUERY, StubScorer


class StubExplainer:
    def __init__(self, index, fail=False):
        self.resources = Resources(index=index, scorer=StubScorer(),
                                   use_llm=True)
        self.fail = fail

    async def explain(self, nct_id):
        if self.fail:
            raise llm.LLMError("down")
        return {"nct_id": nct_id, "report": {"nct_id": nct_id},
                "markdown": f"# {nct_id}", "html": f"<h1>{nct_id}</h1>"}


CODE = "test-code"


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_USERS_DIR", str(tmp_path / "users"))
    monkeypatch.setenv("AGENT_SESSION_SECRET", "test-only-key")
    monkeypatch.setenv("AGENT_PASSCODE", CODE)


def client(index, fail=False, code=True):
    """A test client; machine calls send the access code."""
    return TestClient(create_app(lambda: StubExplainer(index, fail)),
                      base_url="https://testserver",
                      headers={"X-Access-Code": CODE} if code else {})


def sign_in(c):
    r = c.post("/api/auth/signup", json={"email": "ana@example.test",
                                         "password": "test-pass-123"})
    assert r.status_code == 201


def test_health(tiny_index):
    with client(tiny_index) as c:
        r = c.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok" and body["model_run"] == "run-test"


def test_explain_json(tiny_index):
    with client(tiny_index) as c:
        r = c.post("/explain", json={"nct_id": QUERY.lower()})
        assert r.status_code == 200
        assert r.json()["report"]["nct_id"] == QUERY


def test_explain_markdown_and_html(tiny_index):
    with client(tiny_index) as c:
        md = c.post("/explain", json={"nct_id": QUERY, "format": "markdown"})
        assert md.text.startswith("# ") and "markdown" in \
            md.headers["content-type"]
        html = c.post("/explain", json={"nct_id": QUERY, "format": "html"})
        assert "<h1>" in html.text


def test_bad_and_unknown_ids(tiny_index):
    with client(tiny_index) as c:
        assert c.post("/explain", json={"nct_id": "abc"}).status_code == 422
        assert c.post("/explain",
                      json={"nct_id": "NCT00000000"}).status_code == 404


def test_llm_down(tiny_index):
    with client(tiny_index, fail=True) as c:
        assert c.post("/explain", json={"nct_id": QUERY}).status_code == 503


def test_score_and_predict_log_predictions(tiny_index, tmp_path,
                                           monkeypatch, capsys):
    logged = tmp_path / "predictions"
    monkeypatch.setenv("AGENT_PREDICTIONS_DIR", str(logged))
    monkeypatch.setenv("AGENT_MODEL_VERSION", "7")
    with client(tiny_index) as c:
        r = c.get(f"/api/score/{QUERY.lower()}")
        assert r.status_code == 200
        assert r.json()["probability"] == 0.35
        assert c.get("/api/score/NCT00000000").status_code == 404
        r = c.post("/predict", json={"instances": [QUERY, "bad",
                                                   "NCT00000000"]})
        preds = r.json()["predictions"]
        assert preds[0]["flagged"] is True
        assert preds[1]["error"] and "NCT00000000" in preds[2]["error"]
        assert c.get("/health").json()["model_version"] == "7"
    files = sorted(logged.rglob("*.json"))
    assert len(files) == 2   # the two scored trials, not the errors
    rec = json.loads(files[0].read_text())
    assert rec["nct_id"] == QUERY and rec["model_version"] == "7"
    assert '"message": "prediction"' in capsys.readouterr().out


def test_enrollment_hides_finished_status(tiny_index):
    with client(tiny_index) as c:
        sign_in(c)
        body = c.get(f"/api/enrollment/{QUERY.lower()}").json()
        assert body == {"nct_id": QUERY, "recruiting": False,
                        "status": None, "conditions": "Cancer"}
        assert c.get("/api/enrollment/NCT00000000").status_code == 404


def test_enrollment_open_trial(tiny_index):
    nct = "NCT92000000"
    tiny_index.table.loc[tiny_index.table["nct_id"] == nct,
                         "overall_status"] = "RECRUITING"
    with client(tiny_index) as c:
        sign_in(c)
        body = c.get(f"/api/enrollment/{nct}").json()
        assert body["recruiting"] is True and body["status"] == "RECRUITING"


def test_pages(tiny_index):
    with client(tiny_index, code=False) as c:
        landing = c.get("/")
        about = c.get("/about")
        assert landing.status_code == 200 and about.status_code == 200
        assert 'href="/signin"' in landing.text and 'id="analyze"' \
            not in landing.text
        assert "About TrialSight" in about.text
        sign_in(c)
        app = c.get("/")
        assert 'id="analyze"' in app.text and 'href="/about"' in app.text
        assert app.headers["cache-control"] == "no-store"
