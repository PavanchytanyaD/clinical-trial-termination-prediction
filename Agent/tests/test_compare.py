from agent.compare import compare


def rows(n, **values):
    return [dict(values) for _ in range(n)]


def test_flags_trial_on_stopped_side():
    stopped = rows(10, n_exclusion=20.0, has_dmc=0.0)
    completed = rows(10, n_exclusion=6.0, has_dmc=1.0)
    factors, table = compare({"n_exclusion": 22.0, "has_dmc": 0.0},
                             stopped, completed)
    names = {f["field"] for f in factors}
    assert names == {"n_exclusion", "has_dmc"}
    assert len(table) == 2


def test_no_flag_when_trial_looks_completed():
    stopped = rows(10, n_exclusion=20.0)
    completed = rows(10, n_exclusion=6.0)
    factors, _ = compare({"n_exclusion": 5.0}, stopped, completed)
    assert factors == []


def test_needs_enough_neighbours():
    factors, table = compare({"n_exclusion": 22.0}, rows(3, n_exclusion=20.0),
                             rows(3, n_exclusion=6.0))
    assert factors == [] and table == []
