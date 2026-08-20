# Phishing Domain Detection

Detects whether a URL is legitimate or malicious (phishing) using an
XGBoost classifier trained on 11 lexical/service-based URL features.

This is based on the original project by Saurabh Naik
([source](https://github.com/saurabhznaikz/phishing_domain_detection_mlproject),
via [Krish Naik's Grand Complete Data Science Materials](https://github.com/krishnaik06/The-Grand-Complete-Data-Science-Materials)).
I didn't just deploy it as-is — I traced through the actual pipeline,
verified it end-to-end against the real dataset, and found two real bugs
in the production prediction code (details below).

## What's actually in this repo

- `src/` — Flask app + ML pipeline code (data preprocessing, model
  selection/tuning, prediction)
- `XGBoost.pkl` — the pre-trained model, ready to serve predictions
  immediately
- `Procfile`, `render.yaml`, `requirements-deploy.txt` — deployment config

## Dataset & model

- Mendeley phishing URL dataset, 88,647 rows, reduced from 74 raw
  features down to 11 via correlation-based pruning + variance
  thresholding
- Class imbalance handled with SMOTE (balances train/test to 50/50)
- Model selection: Optuna with an NSGA-II sampler, multi-objective
  (accuracy + ROC-AUC), searching across Logistic Regression, Random
  Forest, SVC, Naive Bayes, Decision Tree, and XGBoost simultaneously —
  XGBoost won

## Bugs I found in `stage_03_prediction.py` (the code the live `/predict` route calls)

**1. Meaningless "scaling" at inference.** It fits a brand-new
`StandardScaler` on the 11 submitted values against *each other*, rather
than reusing a scaler fit during training. There's no persisted
training-time scaler anywhere in the pipeline, so this line doesn't do
anything statistically meaningful.

**2. Swapped feature order.** The function builds its feature list with
`file_length` and `qty_underline_directory` in the wrong order relative
to what the model was actually trained on (confirmed via
`model.get_booster().feature_names`).

**Measured impact**, on the full 38,356-row test set (not a small
sample — those showed a lot of run-to-run variance):

| | Accuracy | F1 |
|---|---|---|
| True model performance (correct order, no bogus scaling) | 94.77% | 94.90% |
| Through the actual `/predict` logic as originally written | 89.66% | 90.00% |

## Running it locally

```
pip install flask flask-cors pandas numpy scikit-learn xgboost optuna pyyaml
python -m src.main
```
Visit `http://localhost:5000`. Note: this starts via `wsgiref.simple_server`,
so it won't print a "Running on..." banner — it's running silently once
the command returns, that's expected.

The `/train` route (which normally re-validates and re-inserts data via a
Cassandra Astra DB) is disabled here since it needs live cloud credentials
I don't have. Retraining works directly through the pipeline scripts
instead — see `src/ML_pipelines/`.

## Deploying (Render, no Docker)

1. Push this repo to GitHub (done).
2. render.com → New → Web Service → connect this repo.
3. It should auto-read `render.yaml`. If not, set manually:
   - Build command: `pip install -r requirements-deploy.txt`
   - Start command: `gunicorn --workers=3 --bind 0.0.0.0:$PORT src.main:app`
