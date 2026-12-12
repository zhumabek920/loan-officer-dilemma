"""Обнаружение дрейфа: PSI (Population Stability Index) и тест Колмогорова-Смирнова."""
import numpy as np
import pandas as pd
from scipy import stats

PSI_WARN, PSI_ALERT = 0.10, 0.25      # < 0.10 норма, 0.10-0.25 предупреждение, > 0.25 тревога


def psi(ref, cur, bins=10, eps=1e-4):
    """PSI для числового признака. Границы корзин - квантили эталонной выборки.
    PSI = сумма (доля_сейчас - доля_эталон) * ln(доля_сейчас / доля_эталон)."""
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        edges = np.array([ref.min(), ref.min() + 1])
    edges = np.concatenate([[-np.inf], edges[1:-1], [np.inf]])
    r = np.clip(np.histogram(ref, edges)[0] / len(ref), eps, None)
    c = np.clip(np.histogram(cur, edges)[0] / len(cur), eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def psi_categorical(ref, cur, eps=1e-4):
    """PSI для категориального признака: сравниваем доли категорий."""
    ref, cur = pd.Series(ref).astype(str), pd.Series(cur).astype(str)
    cats = sorted(set(ref) | set(cur))
    r = np.clip(ref.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy(), eps, None)
    c = np.clip(cur.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy(), eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def ks_test(ref, cur):
    """KS-тест: (статистика, p-value). Маленькое p-value -> распределения различаются."""
    res = stats.ks_2samp(np.asarray(ref, float), np.asarray(cur, float))
    return float(res.statistic), float(res.pvalue)


def status(value):
    return "alert" if value > PSI_ALERT else "warn" if value > PSI_WARN else "ok"


def drift_report(ref_df, cur_df, num_cols, cat_cols, ref_score=None, cur_score=None):
    """Таблица дрейфа по всем признакам и (если дано) по прогнозу модели."""
    rows = []
    for c in num_cols:
        p = psi(ref_df[c], cur_df[c])
        k, pv = ks_test(ref_df[c], cur_df[c])
        rows.append({"feature": c, "psi": p, "ks_p": pv, "status": status(p)})
    for c in cat_cols:
        p = psi_categorical(ref_df[c], cur_df[c])
        rows.append({"feature": c, "psi": p, "ks_p": np.nan, "status": status(p)})
    if ref_score is not None and cur_score is not None:
        p = psi(ref_score, cur_score)
        rows.append({"feature": "SCORE", "psi": p, "ks_p": ks_test(ref_score, cur_score)[1], "status": status(p)})
    return pd.DataFrame(rows)
