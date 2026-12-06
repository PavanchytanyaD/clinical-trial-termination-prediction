from agent.scoring import band, element


def test_band_thresholds():
    assert band(0.30) == "high"
    assert band(0.29) == "moderate"
    assert band(0.15) == "moderate"
    assert band(0.10) == "low"
    assert band(0.0) == "low"


def test_element_text_feature():
    assert element("txt_brief_summary_3") == "summary wording"
