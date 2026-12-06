"""Monitoring statistics and the retraining decision (no network)."""

import numpy as np
import yaml

from agent import monitor

TH = yaml.safe_load(monitor.THRESHOLDS.read_text())


def test_psi_same_distribution_is_zero():
    x = np.arange(1000, dtype=float)
    assert monitor.psi(x, x) == 0.0


def test_psi_flags_a_shift():
    ref = np.arange(1000, dtype=float)
    assert monitor.psi(ref, ref + 500) > 0.2       # half moved out of range
    assert monitor.psi(ref, ref[::2]) < 0.01      # same spread, fewer rows


def test_psi_binary_feature_keeps_both_values_apart():
    ref = np.array([0.0] * 80 + [1.0] * 20)
    cur = np.array([0.0] * 20 + [1.0] * 80)
    assert monitor.psi(ref, cur) > 1.0
    assert monitor.psi(ref, ref) == 0.0


def test_psi_ignores_missing_values():
    assert monitor.psi([np.nan, np.nan], [1.0]) is None
    assert monitor.psi([1.0, 2.0, np.nan], [1.0, 2.0]) == 0.0


def drift(shifted=0, score_psi=0.0):
    return {"n_features": 100, "n_shifted": shifted,
            "shifted_share": shifted / 100, "score_psi": score_psi}


BASE = {"pr_auc": 0.47, "roc_auc": 0.78}


def test_healthy_model_is_not_retrained():
    d = monitor.decide(BASE, {"pr_auc": 0.46, "roc_auc": 0.77, "n": 3000},
                       drift(), {"n": 0}, TH)
    assert d == {"retrain": False, "reasons": [], "notes": []}


def test_decay_triggers_retraining():
    d = monitor.decide(BASE, {"pr_auc": 0.40, "roc_auc": 0.77, "n": 3000},
                       drift(), {"n": 0}, TH)
    assert d["retrain"] and "pr_auc fell" in d["reasons"][0]


def test_decay_needs_enough_finished_trials():
    d = monitor.decide(BASE, {"pr_auc": 0.10, "roc_auc": 0.50, "n": 50},
                       drift(), {"n": 0}, TH)
    assert not d["retrain"] and "decay needs" in d["notes"][0]


def test_data_shift_triggers_retraining():
    d = monitor.decide(BASE, {"pr_auc": 0.47, "roc_auc": 0.78, "n": 3000},
                       drift(shifted=20), {"n": 0}, TH)
    assert d["retrain"] and "features shifted" in d["reasons"][0]
    d = monitor.decide(BASE, {"pr_auc": 0.47, "roc_auc": 0.78, "n": 3000},
                       drift(score_psi=0.5), {"n": 0}, TH)
    assert d["retrain"] and "score distribution" in d["reasons"][0]


def test_served_predictions_count_once_there_are_enough():
    few = {"n": 10, "score_psi": 3.0}
    d = monitor.decide(BASE, {"pr_auc": 0.47, "roc_auc": 0.78, "n": 3000},
                       drift(), few, TH)
    assert not d["retrain"] and "served predictions" in d["notes"][0]
    many = {"n": 80, "score_psi": 3.0}
    d = monitor.decide(BASE, {"pr_auc": 0.47, "roc_auc": 0.78, "n": 3000},
                       drift(), many, TH)
    assert d["retrain"] and "served scores shifted" in d["reasons"][0]
