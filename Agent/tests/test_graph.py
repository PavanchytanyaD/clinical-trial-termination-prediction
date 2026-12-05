"""The LangGraph graph end to end on the tiny index, with Claude stubbed."""

import asyncio
import json

import pytest

from agent.graph import Resources, build_graph

from conftest import QUERY, StubLLM, StubScorer


def good_draft(prompt):
    text = prompt.split("(JSON):\n", 1)[1]
    pack, _ = json.JSONDecoder().raw_decode(text)
    ev = pack["evidence"][0]
    return {"declined": False, "summary": "May stop for slow enrollment.",
            "likely_reasons": [{
                "theme": "enrollment", "explanation": "Similar trials.",
                "citations": [{"nct_id": ev["nct_id"],
                               "quote": ev["recorded_reason"]}]}],
            "risk_factors": [{"factor": "Many exclusion criteria",
                              "explanation": "20 vs 6", "nct_ids": []}],
            "design_suggestions": ["Run a feasibility check."]}


BAD = {"declined": False, "summary": "x",
       "likely_reasons": [{"theme": "enrollment", "explanation": "x",
                           "citations": [{"nct_id": "NCT99999999",
                                          "quote": "invented"}]}],
       "risk_factors": [], "design_suggestions": []}


def run(index, llm, review=False):
    res = Resources(index=index, scorer=StubScorer(), llm_json=llm,
                    use_llm=True, review=review)
    return asyncio.run(build_graph(res).ainvoke({"nct_id": QUERY}))


def test_happy_path(tiny_index, low_threshold):
    llm = StubLLM([good_draft])
    state = run(tiny_index, llm)
    rep = state["report"]
    assert not rep["declined"]
    assert rep["citation_check"]["ok"]
    assert rep["citation_check"]["attempts"] == 1
    assert len(llm.calls) == 1
    assert rep["evidence"] and rep["score"]["band"] == "high"
    assert "## Likely reasons" in state["markdown"]
    assert state["html"].startswith("<!DOCTYPE html>")


def test_outcome_is_hidden_from_writer(tiny_index, low_threshold):
    llm = StubLLM([good_draft])
    state = run(tiny_index, llm)
    pack = state["pack"]
    assert "why_stopped" not in state["trial"]
    assert "overall_status" not in state["trial"]
    assert QUERY not in [e["nct_id"] for e in pack["evidence"]]
    # the test-split trial is not in the index, so never evidence
    assert "NCT93000000" not in llm.calls[0]["prompt"]


def test_retry_once_then_pass(tiny_index, low_threshold):
    llm = StubLLM([BAD, good_draft])
    state = run(tiny_index, llm)
    rep = state["report"]
    assert len(llm.calls) == 2
    assert "failed the citation check" in llm.calls[1]["prompt"]
    assert rep["citation_check"]["ok"]
    assert not rep["citation_check"]["first_attempt_ok"]


def test_two_failures_are_repaired(tiny_index, low_threshold):
    llm = StubLLM([BAD, BAD])
    state = run(tiny_index, llm)
    rep = state["report"]
    assert len(llm.calls) == 2
    assert rep["citation_check"]["repaired"]
    assert rep["likely_reasons"] == []          # unverified ones removed


def test_review_step_replaces_draft(tiny_index, low_threshold):
    def reviewed(prompt):
        d = good_draft(prompt)
        d["summary"] = "Reviewed summary."
        return d
    llm = StubLLM([good_draft, reviewed])
    state = run(tiny_index, llm, review=True)
    assert len(llm.calls) == 2
    assert "Draft explanation" in llm.calls[1]["prompt"]
    assert state["report"]["summary"] == "Reviewed summary."
    assert state["report"]["reviewed"]


def test_weak_evidence_declines_without_llm(tiny_index, monkeypatch):
    from agent import config
    monkeypatch.setattr(config, "MIN_SIMILARITY", 0.99)
    llm = StubLLM([])
    state = run(tiny_index, llm)
    assert state["report"]["declined"]
    assert llm.calls == []
    assert "declined" in state["markdown"]


def test_writer_can_decline(tiny_index, low_threshold):
    llm = StubLLM([{"declined": True, "decline_reason": "Not similar.",
                    "summary": "", "likely_reasons": [], "risk_factors": [],
                    "design_suggestions": []}])
    rep = run(tiny_index, llm)["report"]
    assert rep["declined"] and rep["decline_reason"] == "Not similar."


def test_code_only_mode(tiny_index, low_threshold):
    res = Resources(index=tiny_index, scorer=StubScorer(),
                    llm_json=StubLLM([]), use_llm=False)
    state = asyncio.run(build_graph(res).ainvoke({"nct_id": QUERY}))
    rep = state["report"]
    assert rep["writer"].startswith("code-only")
    assert rep["citation_check"]["ok"]


def test_unknown_trial(tiny_index):
    res = Resources(index=tiny_index, scorer=StubScorer(),
                    llm_json=StubLLM([]), use_llm=True)
    with pytest.raises(KeyError):
        asyncio.run(build_graph(res).ainvoke({"nct_id": "NCT00000000"}))
