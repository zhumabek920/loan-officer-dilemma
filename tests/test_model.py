"""Тесты модели: «ворота качества» и справедливости, которые проверяет CI."""
import json
from pathlib import Path

import joblib

from loan_model.features import FEATURES, load_data

ROOT = Path(__file__).resolve().parents[1]
META = json.loads((ROOT / "models" / "metadata.json").read_text())


def test_metadata_complete():
    for key in ["model_version", "data_sha256", "params", "metrics", "sklearn_version"]:
        assert key in META


def test_quality_gate():
    """CI падает, если переобученная модель хуже согласованного минимума."""
    assert META["metrics"]["test_auc"] >= 0.70


def test_fairness_gate():
    """Разрыв в одобрении женщин и мужчин должен быть в пределах +-0.15."""
    assert abs(META["metrics"]["dp_diff_sex"]) <= 0.15


def test_model_does_not_use_gender():
    """Если поменять personal_status, прогноз не должен измениться."""
    model = joblib.load(ROOT / "models" / "model.joblib")
    df = load_data(ROOT / "data" / "german_credit.csv").head(50)
    a = model.predict_proba(df[FEATURES])[:, 1]
    df["personal_status"] = "male single"
    assert (a == model.predict_proba(df[FEATURES])[:, 1]).all()
