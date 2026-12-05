"""The FastAPI service with the explainer stubbed."""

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


def client(index, fail=False):
    return TestClient(create_app(lambda: StubExplainer(index, fail)))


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
