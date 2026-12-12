"""Признаки, модель и перевзвешивание. Один источник правды для обучения и для API."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

NUM_COLS = ['duration', 'credit_amount', 'installment_commitment', 'residence_since', 'age', 'existing_credits', 'num_dependents']
LOG_COLS = ['duration', 'credit_amount']
PLAIN_NUM = [c for c in NUM_COLS if c not in LOG_COLS]
CAT_COLS = ['checking_status', 'credit_history', 'purpose', 'savings_status', 'employment', 'other_parties', 'property_magnitude', 'other_payment_plans', 'housing', 'job', 'own_telephone', 'foreign_worker']
FEATURES = NUM_COLS + CAT_COLS          # personal_status (пол) намеренно НЕ входит в модель
CATEGORIES = {
    "checking_status": [
        "0<=X<200",
        "<0",
        ">=200",
        "no checking"
    ],
    "credit_history": [
        "all paid",
        "critical/other existing credit",
        "delayed previously",
        "existing paid",
        "no credits/all paid"
    ],
    "purpose": [
        "business",
        "domestic appliance",
        "education",
        "furniture/equipment",
        "new car",
        "other",
        "radio/tv",
        "repairs",
        "retraining",
        "used car"
    ],
    "savings_status": [
        "100<=X<500",
        "500<=X<1000",
        "<100",
        ">=1000",
        "no known savings"
    ],
    "employment": [
        "1<=X<4",
        "4<=X<7",
        "<1",
        ">=7",
        "unemployed"
    ],
    "other_parties": [
        "co applicant",
        "guarantor",
        "none"
    ],
    "property_magnitude": [
        "car",
        "life insurance",
        "no known property",
        "real estate"
    ],
    "other_payment_plans": [
        "bank",
        "none",
        "stores"
    ],
    "housing": [
        "for free",
        "own",
        "rent"
    ],
    "job": [
        "high qualif/self emp/mgmt",
        "skilled",
        "unemp/unskilled non res",
        "unskilled resident"
    ],
    "own_telephone": [
        "none",
        "yes"
    ],
    "foreign_worker": [
        "no",
        "yes"
    ]
}


def load_data(path):
    """Читает CSV и добавляет метку y_bad, пол и возрастную группу."""
    df = pd.read_csv(path)
    for c in CAT_COLS + ["personal_status", "class"]:
        df[c] = df[c].astype(str)
    df["y_bad"] = (df["class"] == "bad").astype(int)
    df["sex"] = np.where(df["personal_status"].str.startswith("female"), "female", "male")
    df["age_group"] = np.where(df["age"] < 25, "<25", "25+")
    return df


def make_model():
    """Логистическая регрессия: one-hot для категорий, log + стандартизация для чисел."""
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
            ("log", Pipeline([("log", FunctionTransformer(np.log1p)), ("sc", StandardScaler())]), LOG_COLS),
            ("num", StandardScaler(), PLAIN_NUM),
        ],
        sparse_threshold=0,
    )
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=5000))])


def reweigh(sex, y, alpha=1.0):
    """Перевзвешивание Kamiran & Calders: w = (P(пол) * P(класс) / P(пол, класс)) ** alpha."""
    sex, y = np.asarray(sex), np.asarray(y)
    w = np.ones(len(y))
    for g in np.unique(sex):
        for c in (0, 1):
            m = (sex == g) & (y == c)
            if m.any():
                w[m] = ((sex == g).mean() * (y == c).mean() / m.mean()) ** alpha
    return w
