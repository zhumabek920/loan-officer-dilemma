# Дилемма кредитного офицера — кредитный скоринг и справедливость (РК2, проект 5)

Тезис: **если удалить колонку пола, пол из данных не исчезнет.** Анализ — ноутбук в `notebooks/`,
отчёт — `reports/report.pdf`, Model Card — `MODEL_CARD.md` и `reports/model_card.pdf`.

## Быстрый старт
```bash
pip install -r requirements-dev.txt
python -m loan_model.train --data data/german_credit.csv --out models   # обучение + MLflow
pytest -q                                                                # 17 тестов
ruff check .                                                             # линтер
uvicorn app.main:app --port 8000                                         # API, документация: http://localhost:8000/docs
mlflow ui --backend-store-uri sqlite:///mlflow.db                        # интерфейс MLflow
```
Docker:
```bash
docker build -t loan-api:1.0.0 .
docker run -p 8000:8000 loan-api:1.0.0
curl localhost:8000/health
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{"checking_status": "<0", "duration": 6, "credit_history": "critical/other existing credit", "purpose": "radio/tv", "credit_amount": 1169.0, "savings_status": "no known savings", "employment": ">=7", "installment_commitment": 4, "other_parties": "none", "residence_since": 4, "property_magnitude": "real estate", "age": 67, "other_payment_plans": "none", "housing": "own", "existing_credits": 2, "job": "skilled", "num_dependents": 1, "own_telephone": "yes", "foreign_worker": "yes"}'
```

## API
* `GET /health` — статус, версия модели, состояние «рубильника».
* `POST /predict` — `probability_default`, `decision` (`approve` | `refer_to_officer`), порог, версия.
  Pydantic проверяет категории, диапазоны и запрещает лишние поля (поле `personal_status` -> ошибка 422).

## Текущая модель v1.0.0
Логистическая регрессия без пола + перевзвешивание (α = 1.0), порог 0.5.
Test AUC 0.783, точность 0.770, одобрение женщин 0.752 vs мужчин 0.769.

## CI (GitHub Actions)
`lint` (ruff) -> `test` (переобучение, ворота качества AUC ≥ 0.70 и справедливости |DP| ≤ 0.15, тесты API и дрейфа) ->
`build` (сборка Docker и проверка `/health`). **CI не проверяет:** реальный дрейф, задержку меток, справедливость на новых
клиентах, нагрузку и безопасность.

## Мониторинг
`loan_model/drift.py`: PSI по признакам и по прогнозу (< 0.10 норма, 0.10–0.25 предупреждение, > 0.25 тревога), KS-тест.
В симуляции кризиса первая тревога по признаку — при силе 0.5. **Дрейф концепции PSI не видит** — нужно следить и за
реальными исходами (AUC, факт vs прогноз доли невозвратов).

## План отката
1. **Версии.** Каждая модель — запуск в MLflow (параметры, метрики, хэш данных, файлы) и Docker-образ с тегом
   `loan-api:<версия>-<git sha>`.
2. **Когда откатывать.** `/health` не отвечает или > 1% ошибок 5 минут; PSI прогноза > 0.25 два дня подряд; AUC на реальных
   исходах упал > 0.05; разрыв в одобрении по полу > 0.10 и его ДИ не включает 0.
3. **Сразу (минуты).** `FORCE_REFER=1` — все заявки идут к людям, модель ничего не одобряет.
4. **Откат (< 30 мин).** Запустить предыдущий образ: `docker run … loan-api:<предыдущий-тег>`
   (или `kubectl rollout undo deployment/loan-api`), либо скачать прошлую модель
   `mlflow artifacts download -r <run_id>` и запустить с `MODEL_DIR=<папка>`.
5. **Код.** `git revert <commit>` -> CI сам переобучит, проверит и соберёт образ.
6. **Проверка.** `/health` показывает старую версию; распределение прогнозов как раньше (PSI < 0.1).
7. **Разбор** причины в течение 5 рабочих дней.

## Использование ИИ
Отредактируйте: укажите, где и как использовались ИИ-инструменты, и подтвердите, что вы запускали, проверили и можете
объяснить каждый результат.
