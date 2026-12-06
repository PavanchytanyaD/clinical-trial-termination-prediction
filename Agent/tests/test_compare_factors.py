from agent.compare import compare


def test_compare_skips_fields_with_too_few_trials():
    trial = {"n_arms": 4}
    stopped = [{"n_arms": 4}] * 4
    completed = [{"n_arms": 2}] * 5
    factors, table = compare(trial, stopped, completed)
    assert factors == []
    assert table == []


def test_compare_flags_numeric_field_on_stopped_side():
    trial = {"n_arms": 4}
    stopped = [{"n_arms": 4}] * 5
    completed = [{"n_arms": 2}] * 5
    factors, table = compare(trial, stopped, completed)
    assert len(table) == 1
    assert len(factors) == 1
    assert factors[0]["field"] == "n_arms"
    assert factors[0]["kind"] == "numeric"


def test_compare_flags_binary_field_on_stopped_side():
    trial = {"has_dmc": 1}
    stopped = [{"has_dmc": 1}] * 5
    completed = [{"has_dmc": 0}] * 5
    factors, table = compare(trial, stopped, completed)
    assert len(table) == 1
    assert len(factors) == 1
    assert factors[0]["field"] == "has_dmc"
    assert factors[0]["kind"] == "binary"
    assert "this trial yes" in factors[0]["text"]
