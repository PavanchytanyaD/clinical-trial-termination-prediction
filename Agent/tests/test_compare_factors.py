from agent.compare import compare


def test_compare_skips_fields_with_too_few_trials():
    trial = {"n_arms": 4}
    stopped = [{"n_arms": 4}] * 4
    completed = [{"n_arms": 2}] * 5
    factors, table = compare(trial, stopped, completed)
    assert factors == []
    assert table == []
