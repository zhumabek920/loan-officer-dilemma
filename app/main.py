"""FastAPI-сервис: GET /health и POST /predict."""
import json
import os
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

MODEL_DIR = Path(os.getenv("MODEL_DIR", Path(__file__).resolve().parents[1] / "models"))
MODEL = joblib.load(MODEL_DIR / "model.joblib")
META = json.loads((MODEL_DIR / "metadata.json").read_text())
THRESHOLD = float(META["params"]["threshold"])
VERSION = META["model_version"]


class Applicant(BaseModel):
    """Заявка на кредит. Pydantic проверяет: допустимые категории, диапазоны чисел, отсутствие лишних полей.
    Поле пола (personal_status) не принимается: extra='forbid' вернёт ошибку 422."""

    model_config = ConfigDict(extra="forbid")
    checking_status: Literal['0<=X<200', '<0', '>=200', 'no checking']
    duration: int = Field(..., ge=1, le=120, description="срок кредита, мес.")
    credit_history: Literal['all paid', 'critical/other existing credit', 'delayed previously', 'existing paid', 'no credits/all paid']
    purpose: Literal['business', 'domestic appliance', 'education', 'furniture/equipment', 'new car', 'other', 'radio/tv', 'repairs', 'retraining', 'used car']
    credit_amount: float = Field(..., gt=0, le=1_000_000, description="сумма, DM")
    savings_status: Literal['100<=X<500', '500<=X<1000', '<100', '>=1000', 'no known savings']
    employment: Literal['1<=X<4', '4<=X<7', '<1', '>=7', 'unemployed']
    installment_commitment: int = Field(..., ge=1, le=4)
    other_parties: Literal['co applicant', 'guarantor', 'none']
    residence_since: int = Field(..., ge=1, le=4)
    property_magnitude: Literal['car', 'life insurance', 'no known property', 'real estate']
    age: int = Field(..., ge=18, le=100)
    other_payment_plans: Literal['bank', 'none', 'stores']
    housing: Literal['for free', 'own', 'rent']
    existing_credits: int = Field(..., ge=1, le=10)
    job: Literal['high qualif/self emp/mgmt', 'skilled', 'unemp/unskilled non res', 'unskilled resident']
    num_dependents: int = Field(..., ge=0, le=10)
    own_telephone: Literal['none', 'yes']
    foreign_worker: Literal['no', 'yes']


class Prediction(BaseModel):
    probability_default: float
    decision: Literal["approve", "refer_to_officer"]
    threshold: float
    model_version: str


app = FastAPI(title="Loan Officer's Dilemma - scoring API", version=VERSION)


@app.get("/health")
def health():
    """Проверка, что сервис жив и какая версия модели загружена."""
    return {"status": "ok", "model_version": VERSION, "force_refer": os.getenv("FORCE_REFER", "0") == "1"}


@app.post("/predict", response_model=Prediction)
def predict(applicant: Applicant):
    """Возвращает вероятность невозврата и решение: одобрить или передать кредитному офицеру."""
    x = pd.DataFrame([applicant.model_dump()])
    p = float(MODEL.predict_proba(x)[:, 1][0])
    # «рубильник»: FORCE_REFER=1 отправляет все заявки людям (экстренная остановка модели)
    approve = p < THRESHOLD and os.getenv("FORCE_REFER", "0") != "1"
    return Prediction(
        probability_default=p,
        decision="approve" if approve else "refer_to_officer",
        threshold=THRESHOLD,
        model_version=VERSION,
    )
