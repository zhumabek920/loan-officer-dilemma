"""Тесты API: работает ли сервис и правильно ли он отклоняет плохие запросы."""
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
VALID = {
    "checking_status": "<0",
    "duration": 6,
    "credit_history": "critical/other existing credit",
    "purpose": "radio/tv",
    "credit_amount": 1169.0,
    "savings_status": "no known savings",
    "employment": ">=7",
    "installment_commitment": 4,
    "other_parties": "none",
    "residence_since": 4,
    "property_magnitude": "real estate",
    "age": 67,
    "other_payment_plans": "none",
    "housing": "own",
    "existing_credits": 2,
    "job": "skilled",
    "num_dependents": 1,
    "own_telephone": "yes",
    "foreign_worker": "yes"
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_valid():
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["probability_default"] <= 1.0
    assert body["decision"] in {"approve", "refer_to_officer"}


def test_predict_is_deterministic():
    assert client.post("/predict", json=VALID).json() == client.post("/predict", json=VALID).json()


def test_unknown_category_rejected():
    assert client.post("/predict", json={**VALID, "checking_status": "a lot"}).status_code == 422


def test_negative_amount_rejected():
    assert client.post("/predict", json={**VALID, "credit_amount": -100}).status_code == 422


def test_missing_field_rejected():
    bad = dict(VALID)
    bad.pop("age")
    assert client.post("/predict", json=bad).status_code == 422


def test_gender_field_is_not_accepted():
    r = client.post("/predict", json={**VALID, "personal_status": "female div/dep/mar"})
    assert r.status_code == 422


def test_kill_switch(monkeypatch):
    monkeypatch.setenv("FORCE_REFER", "1")
    assert client.post("/predict", json=VALID).json()["decision"] == "refer_to_officer"
