from agent.themes import classify


def test_enrollment():
    assert classify("Slow accrual") == ["enrollment"]
    assert "enrollment" in classify("No participants enrolled")


def test_multi_label():
    assert set(classify("Lack of recruitment, result of COVID-19 pandemic")) \
        == {"enrollment", "covid"}


def test_negated_safety_is_ignored():
    themes = classify("Sponsor decision to terminate early. Decision was not "
                      "based on safety or efficacy of the study product.")
    assert themes == ["sponsor_decision"]


def test_specific_reason_beats_generic_sponsor():
    assert classify("Terminated by sponsor due to slow enrollment") == \
        ["enrollment"]


def test_empty_and_unknown():
    assert classify("") == ["other"]
    assert classify("in error") == ["other"]


def test_safety_and_efficacy():
    assert classify("Unexpected toxicity") == ["safety"]
    assert classify("Futility analysis") == ["efficacy"]
