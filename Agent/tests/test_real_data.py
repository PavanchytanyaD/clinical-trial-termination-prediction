"""Checks on the real data version; skipped when the local cache is not
built (run `python -m agent.index` first). Claude is stubbed."""

import asyncio

import pytest

from agent import config

pytestmark = pytest.mark.skipif(
    not (config.INDEX_DIR / "meta.json").exists()
    or not (config.MODEL_DIR / "model_card.json").exists(),
    reason="index or model not in the local cache")


@pytest.fixture(scope="module")
def resources():
    from agent.runner import default_resources
    return default_resources()


def test_index_matches_model_splits(resources):
    meta = resources.index.meta
    assert meta["splits"] == {"train": 10084, "val": 3362, "test": 3362,
                              "unfinished": 7427}
    t = resources.index.table
    assert not t[t["in_index"]]["split"].isin(["test", "unfinished"]).any()


def test_champion_reproduces_test_metrics(resources):
    import numpy as np
    from sklearn.metrics import average_precision_score
    t = resources.index.table
    test = t[t["split"] == "test"]
    scorer = resources.scorer
    x = np.stack([scorer.row(n) for n in test["nct_id"]])
    s = scorer.model.scores(x)
    pr = average_precision_score(test["stopped"].astype(int), s)
    assert abs(pr - scorer.card["test_metrics"]["pr_auc"]) < 1e-6 \
        if isinstance(scorer.card["test_metrics"], dict) else pr > 0.4


def test_graph_on_real_trial_with_stub_llm(resources):
    from agent.graph import Resources, build_graph
    from tests_stub import echo_first_evidence
    res = Resources(index=resources.index, scorer=resources.scorer,
                    llm_json=echo_first_evidence, use_llm=True, review=False)
    nct = "NCT04137159"
    state = asyncio.run(build_graph(res).ainvoke({"nct_id": nct}))
    assert state["report"]["citation_check"]["ok"]
    for e in state["pack"]["evidence"]:
        assert resources.index.is_indexed(e["nct_id"])
