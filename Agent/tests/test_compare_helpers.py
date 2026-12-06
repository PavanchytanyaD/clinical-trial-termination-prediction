from agent.compare import _num, _values, design_of


def test_num_handles_missing_and_nan():
    assert _num(None) is None
    assert _num("abc") is None
    assert _num(float("nan")) is None
    assert _num("3") == 3.0


def test_values_skips_missing():
    rows = [{"n_arms": 2}, {"n_arms": None}, {"n_arms": "x"}, {}]
    assert _values(rows, "n_arms") == [2.0]


def test_design_of_keeps_only_known_fields_with_values():
    rec = {"n_arms": 2, "has_dmc": 1, "unknown": 5, "n_conditions": None}
    assert design_of(rec) == {"n_arms": 2.0, "has_dmc": 1.0}
