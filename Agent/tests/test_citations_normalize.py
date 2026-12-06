from agent.citations import normalize


def test_normalize_collapses_case_space_and_punctuation():
    assert normalize("  Low   Enrollment. ") == "low enrollment"


def test_normalize_handles_none():
    assert normalize(None) == ""


def test_normalize_removes_backslashes():
    assert normalize("sponsor\\ decision") == "sponsor decision"
