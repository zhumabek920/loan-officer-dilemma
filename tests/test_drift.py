"""Тесты функций дрейфа."""
import numpy as np
import pandas as pd

from loan_model.drift import drift_report, ks_test, psi, psi_categorical


def test_psi_identical_is_near_zero():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) < 1e-6


def test_psi_detects_shift():
    rng = np.random.default_rng(1)
    assert psi(rng.normal(size=5000), rng.normal(1.0, 1, 5000)) > 0.25


def test_psi_categorical():
    ref = ["a"] * 50 + ["b"] * 50
    assert psi_categorical(ref, ref) < 1e-6
    assert psi_categorical(ref, ["a"] * 90 + ["b"] * 10) > 0.25


def test_ks_detects_shift():
    rng = np.random.default_rng(2)
    assert ks_test(rng.normal(size=2000), rng.normal(0.3, 1, 2000))[1] < 0.01


def test_drift_report_flags_alert():
    rng = np.random.default_rng(3)
    ref = pd.DataFrame({"x": rng.normal(size=1000), "c": rng.choice(["a", "b"], 1000)})
    cur = pd.DataFrame({"x": rng.normal(2, 1, 1000), "c": rng.choice(["a", "b"], 1000)})
    rep = drift_report(ref, cur, ["x"], ["c"]).set_index("feature")
    assert rep.loc["x", "status"] == "alert"
    assert rep.loc["c", "status"] == "ok"
