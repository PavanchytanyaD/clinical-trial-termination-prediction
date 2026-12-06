from agent.citations import check


class FakeIndex:
    """Minimal stand-in for the trial index used by check()."""

    def __init__(self, records, indexed):
        self.records = records
        self.indexed = set(indexed)

    def has(self, nct):
        return nct in self.records

    def is_indexed(self, nct):
        return nct in self.indexed

    def record(self, nct):
        return self.records[nct]


INDEX = FakeIndex(
    records={"NCT00000001": {"why_stopped": "Stopped due to slow enrollment."},
             "NCT00000002": {"why_stopped": "Sponsor decision."}},
    indexed=["NCT00000001", "NCT00000002"],
)
QUERY = "NCT99999999"


def _draft(nct, quote):
    return {"likely_reasons": [{"theme": "accrual", "explanation": "",
                                "citations": [{"nct_id": nct,
                                               "quote": quote}]}]}


def test_check_accepts_exact_quote_from_evidence():
    result = check(_draft("NCT00000001", "slow enrollment"), INDEX,
                   ["NCT00000001"], QUERY)
    assert result["ok"] is True
    assert result["n_citations"] == 1
    assert result["n_valid"] == 1
    assert result["problems"] == []


def test_check_rejects_quote_not_in_record():
    result = check(_draft("NCT00000001", "fast enrollment"), INDEX,
                   ["NCT00000001"], QUERY)
    assert result["ok"] is False
    assert result["n_valid"] == 0
    assert "does not match the record" in result["problems"][0]


def test_check_rejects_trial_not_in_evidence():
    result = check(_draft("NCT00000002", "sponsor decision"), INDEX,
                   ["NCT00000001"], QUERY)
    assert result["ok"] is False
    assert "not in the evidence given" in result["problems"][0]
