from agent.citations import check, normalize, strip_invalid

from conftest import QUERY


def draft(cites, extra_text=""):
    return {"declined": False, "summary": "Summary. " + extra_text,
            "likely_reasons": [{"theme": "enrollment", "explanation": "x",
                                "citations": cites}],
            "risk_factors": [], "design_suggestions": []}


EVIDENCE = ["NCT91000000", "NCT91000001", "NCT91000002"]


def test_valid_quote_passes(tiny_index):
    r = check(draft([{"nct_id": "NCT91000000", "quote": "slow accrual"}]),
              tiny_index, EVIDENCE, QUERY)
    assert r["ok"] and r["n_valid"] == r["n_citations"] == 1


def test_partial_quote_passes(tiny_index):
    r = check(draft([{"nct_id": "NCT91000002", "quote": "recruitment"}]),
              tiny_index, EVIDENCE, QUERY)
    assert r["ok"]


def test_paraphrase_fails(tiny_index):
    r = check(draft([{"nct_id": "NCT91000000", "quote": "slow enrollment"}]),
              tiny_index, EVIDENCE, QUERY)
    assert not r["ok"] and "does not match" in r["problems"][0]


def test_unknown_trial_fails(tiny_index):
    r = check(draft([{"nct_id": "NCT99999999", "quote": "Slow accrual"}]),
              tiny_index, EVIDENCE, QUERY)
    assert not r["ok"] and "not in the data version" in r["problems"][0]


def test_test_split_and_self_citation_fail(tiny_index):
    r = check(draft([{"nct_id": "NCT93000000", "quote": "Toxicity"},
                     {"nct_id": QUERY, "quote": "Slow accrual"}]),
              tiny_index, EVIDENCE + ["NCT93000000"], QUERY)
    assert r["n_valid"] == 0 and len(r["problems"]) == 2


def test_trial_outside_evidence_fails(tiny_index):
    r = check(draft([{"nct_id": "NCT91000004",
                      "quote": "No participants enrolled"}]),
              tiny_index, EVIDENCE, QUERY)
    assert not r["ok"] and "not in the evidence" in r["problems"][0]


def test_ids_in_free_text_are_checked(tiny_index):
    r = check(draft([{"nct_id": "NCT91000000", "quote": "Slow accrual"}],
                    extra_text="See also NCT99999998."),
              tiny_index, EVIDENCE, QUERY)
    assert not r["ok"] and r["n_citations"] == 2


def test_reason_without_citation_fails(tiny_index):
    assert not check(draft([]), tiny_index, EVIDENCE, QUERY)["ok"]


def test_normalize():
    assert normalize('  "Slow\n  Accrual." ') == "slow accrual"
    assert normalize("75% \\< Participants") == "75% < participants"


def test_strip_invalid(tiny_index):
    d = draft([{"nct_id": "NCT91000000", "quote": "Slow accrual"},
               {"nct_id": "NCT91000001", "quote": "made up"}])
    r = check(d, tiny_index, EVIDENCE, QUERY)
    fixed = strip_invalid(d, r)
    assert len(fixed["likely_reasons"][0]["citations"]) == 1
    assert check(fixed, tiny_index, EVIDENCE, QUERY)["ok"]
