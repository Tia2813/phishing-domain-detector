# Testing notes — what's real, what's confirmed, what I found

This is a straight copy of `krishnaik06/The-Grand-Complete-Data-Science-Materials`
→ `ML Projects/phishing-domain-detection-mlproject-end-to-end-project`, with two
one-line compatibility fixes (noted below) so it actually runs on a modern
Python/pandas instead of the pandas 1.3.5 this was originally written against.
Everything else — architecture, class names, logic, comments, DVC config,
schema validation, Cassandra DB integration — is untouched.

## What I actually ran and verified (not just read)

**Stage 1 — preprocessing** (`stage_01_data_preprocessing.py`), on the real
88,647-row dataset:
- Leak-safe split (train/test split happens *before* feature engineering)
- SMOTE — balances train to 43,504 / 43,504 (perfect 50/50), test to
  14,496 / 14,496
- IQR-based outlier capping on every feature
- Correlation-based feature pruning (drops features >85% correlated) +
  variance-threshold filtering — cuts 74 raw columns down to **11 features**
  (+ target), which matches the 11 fields in the actual web form exactly
- Runtime: 26 seconds

**Stage 2 — model selection & tuning** (`stage_02_model_selection_and_tuning.py`):
- Optuna, NSGA-II sampler, multi-objective (accuracy + ROC-AUC simultaneously)
- Search space includes the *algorithm itself* as a hyperparameter — Logistic
  Regression, Random Forest, SVC, Naive Bayes, Decision Tree, XGBoost, all in
  one CASH-style (Combined Algorithm Selection and Hyperparameter
  optimization) study, with 10-fold CV inside each of up to 10 trials
- Verified correct on a 600-row subsample: 10 trials in 10 seconds, XGBoost
  won at 96.2% CV accuracy

**A real, load-bearing performance issue at full scale:** one candidate in
the search, **SVC**, burned 3+ minutes of CPU without finishing a single CV
fold on the full ~78k-row training fold. SVC's fit time scales roughly
quadratically-to-cubically with row count, so a full `dvc repro` run of this
stage could realistically take hours. This is a genuine characteristic of
the original design (not something introduced here) — worth knowing if
you're asked "how long does training take."

## Two bugs found by actually running the numbers (not just reading code)

Both live in `src/ML_pipelines/stage_03_prediction.py`, the function the
Flask `/predict` route calls:

**Bug 1 — meaningless "scaling" at inference.** The function takes the
11 submitted values, reshapes them into a single column, and fits a *brand
new* `StandardScaler` on that column — standardizing the 11 numbers against
each other, rather than using the scaler (or lack thereof) the model was
actually trained with. There's no persisted training-time scaler anywhere
in the pipeline to reuse, so this line doesn't do anything statistically
meaningful.

**Bug 2 — swapped feature order.** The function builds its feature list as
`[..., qty_hyphen_directory, file_length, qty_underline_directory, ...]`,
but the model's actual trained feature order (confirmed via
`model.get_booster().feature_names`) is
`[..., qty_hyphen_directory, qty_underline_directory, file_length, ...]`.
Two columns are swapped, so every prediction is scored against values in the
wrong slots.

**Measured impact (on the full 38,356-row committed test set, not a small
sample — small samples showed a lot of variance from run to run):**

| | Accuracy | F1 | Precision | Recall |
|---|---|---|---|---|
| True model performance (correct feature order, no bogus scaling) | 94.77% | 94.90% | — | — |
| Through the actual buggy `/predict` logic | 89.66% | 90.00% | 87.18% | 93.01% |

So the bugs cost about 5 points of accuracy — real and measurable, but not
catastrophic. (An earlier 60-row spot-check I ran suggested a much bigger
gap; that was small-sample noise, not a stable estimate — the full-test-set
numbers above are the ones to trust and cite.)

## Compatibility fixes applied (2 lines total, logic unchanged)

In `stage_01_data_preprocessing.py`, both the train and test outlier-capping
loops now cast to `float64` before capping:
```python
train_data = train_data.astype("float64")
```
Pandas 2.x raises `LossySetitemError` when writing a float bound into an
int64 column; pandas 1.3.5 (what this was written against) silently
upcast. Same capping values either way — this just stops the crash.

## Not runnable without external credentials

The `/train` Flask route pipes through `src/training_Validation_Insertion.py`
→ `DataTypeValidation.py`, which connects to a **Cassandra Astra DB** cluster
(`from cassandra.cluster import Cluster`) to insert/validate raw data before
retraining. That needs real cloud DB credentials + the secure-connect bundle
(already in the repo) that only the original author has. `cassandra-driver`
needs to be `pip install`ed just so `main.py` can import successfully (the
import happens even though `/predict` itself never touches the DB), but
actually hitting `/train` will fail without real credentials.

## Requirements

The original `requirements.txt` pins old versions (pandas 1.3.5, etc.) that
won't install on modern Python. What was actually verified to work here:

```
flask flask-cors pandas numpy scikit-learn xgboost optuna imbalanced-learn
PyYAML python-dotenv gunicorn cassandra-driver
```

## How to run it

The code uses hardcoded Windows-style backslash paths (`\data\processed\...`)
built via string concatenation rather than `os.path.join` — so it only runs
correctly on Windows, which is what you're on.

**Fastest path (uses the pre-trained model already in the repo):**
```
pip install flask flask-cors pandas numpy scikit-learn xgboost cassandra-driver gunicorn
python -m src.main
```
Visit http://localhost:5000 — the form takes the 11 features listed above.

**Full retrain from scratch:**
```
pip install -r requirements.txt   (or the trimmed list above)
mkdir data\processed
copy notebooks\Input.csv data\processed\Input.csv
python -m src.ML_pipelines.stage_01_data_preprocessing --config=params.yaml
python -m src.ML_pipelines.stage_02_model_selection_and_tuning --config=params.yaml
```
Budget real time for stage 2 given the SVC issue above — consider it an
overnight run, not a quick one, unless you modify the search space.
