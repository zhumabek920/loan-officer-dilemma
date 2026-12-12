"""Обучение итоговой модели, оценка, сохранение и запись эксперимента в MLflow.

Запуск:  python -m loan_model.train --data data/german_credit.csv --out models
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from loan_model.features import FEATURES, load_data, make_model, reweigh


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/german_credit.csv")
    ap.add_argument("--out", default="models")
    ap.add_argument("--alpha", type=float, default=1.0, help="сила перевзвешивания (0 = выключено)")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--version", default="1.0.0")
    ap.add_argument("--no-mlflow", action="store_true")
    a = ap.parse_args(argv)

    # 1) данные и то же разбиение 70/30, что в ноутбуке
    df = load_data(a.data)
    tr_idx, te_idx = train_test_split(np.arange(len(df)), test_size=0.3, stratify=df["y_bad"], random_state=a.seed)
    tr, te = df.iloc[tr_idx], df.iloc[te_idx]

    # 2) обучение с перевзвешиванием (пол нужен только для весов)
    model = make_model()
    model.fit(tr[FEATURES], tr["y_bad"], clf__sample_weight=reweigh(tr["sex"], tr["y_bad"], a.alpha))

    # 3) оценка на test: качество + справедливость по полу
    p = model.predict_proba(te[FEATURES])[:, 1]
    y, sex = te["y_bad"].to_numpy(), te["sex"].to_numpy()
    approve = p < a.threshold
    metrics = {
        "test_auc": float(roc_auc_score(y, p)),
        "test_accuracy": float(accuracy_score(y, (p >= a.threshold).astype(int))),
        "approval_female": float(approve[sex == "female"].mean()),
        "approval_male": float(approve[sex == "male"].mean()),
    }
    metrics["dp_diff_sex"] = metrics["approval_female"] - metrics["approval_male"]

    # 4) сохраняем модель, эталонную выборку для мониторинга дрейфа и метаданные
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib")
    ref = tr[FEATURES].copy()
    ref["score"] = model.predict_proba(tr[FEATURES])[:, 1]
    ref.to_csv(out / "reference_sample.csv", index=False)
    meta = {
        "model_version": a.version,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "data_sha256": hashlib.sha256(Path(a.data).read_bytes()).hexdigest(),
        "sklearn_version": sklearn.__version__,
        "params": {"alpha": a.alpha, "threshold": a.threshold, "seed": a.seed},
        "metrics": metrics,
    }

    # 5) MLflow: параметры, метрики, файлы модели
    if not a.no_mlflow:
        try:
            import mlflow

            mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///" + str(Path("mlflow.db").resolve())))
            mlflow.set_experiment("loan-officer-dilemma")
            with mlflow.start_run(run_name=f"scorecard-v{a.version}") as run:
                mlflow.log_params({**meta["params"], "model_version": a.version, "data_sha256": meta["data_sha256"][:12]})
                mlflow.log_metrics(metrics)
                mlflow.log_artifacts(str(out), artifact_path="model_files")
                meta["mlflow_run_id"] = run.info.run_id
        except ImportError:
            print("mlflow не установлен - пропускаю логирование")
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
