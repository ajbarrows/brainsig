# `brainsig` vs `brain_signature`: Pipeline Comparison

`brain_signature` (`ABCD/brain_signature`) is the ABCD analysis project that
`brainsig` was extracted from, and it is the reference implementation.
`brainsig` reproduces its neural signature pipeline in plain scikit-learn
(no BPt). This document records how each step corresponds, and what
`brainsig` still does not implement.

Since version 0.4.0, `brainsig` matches the `brain_signature` methods
described below. Results agree up to the random search: BPt samples
hyperparameter candidates with Nevergrad, `brainsig` with scikit-learn's
`RandomizedSearchCV`. The search space and number of candidates are the same,
but the sampled values differ.

---

## 1. Pipeline, step by step

| Step | `brain_signature` (BPt) | `brainsig` |
|---|---|---|
| Test split | `set_test_split(0.2, CVStrategy(groups=family))` → `GroupShuffleSplit` | `NeuralSignatureDataset(group_col=..., test_size=0.2)` → `GroupShuffleSplit` |
| Groups | Family ID; participants without one are their own family | `group_col`; missing → own group (`solo_<id>`); default: each subject |
| Outer CV | `bp.CV(splits=5, cv_strategy=groups)`: shuffled `KFold` over unique groups | `GroupedKFold(5)`: the same algorithm |
| Inner CV (search) | `bp.CV(splits=3, cv_strategy=groups)` | `GroupedKFold(3)` |
| Scaling | `bp.Scaler("robust", scope="float")` → `RobustScaler(quantile_range=(5, 95))` | `RobustScaler(quantile_range=(5, 95))` on numeric features |
| Categorical features | `OneHotEncoder(drop="if_binary")` | `OneHotEncoder(drop="if_binary")` |
| Residualization | BPt `LinearResidualizer(demean=True, dummy_code=True, fit_intercept=True)`, after scaling | `brainsig.LinearResidualizer`, after scaling: same model and output |
| Where preprocessing is fit | Inside the pipeline, on each training fold | Inside the pipeline, on each training fold |
| Classifier | `bp.Model("elastic", params=1)` → `LogisticRegression(solver="saga", max_iter=100)` | Same |
| Search space | `C ~ Log(1e-5, 1e5)`, `l1_ratio ~ Uniform(0.01, 1)`, `class_weight ∈ {None, "balanced"}` | Same distributions |
| Search | `ParamSearch()`: `RandomSearch`, `n_iter=10`, scorer `matthews` | `RandomizedSearchCV(n_iter=10, scoring="matthews_corrcoef")` |
| Outer metrics | `matthews`, `roc_auc`, `balanced_accuracy` | `mcc`, `auc`, `bacc` (same scorers) |
| Warnings | `mute_warnings=True` | `ConvergenceWarning` suppressed during fitting |

### Residualization detail

Both residualizers:

1. Dummy code categorical covariates with `OneHotEncoder(drop="first",
   handle_unknown="ignore")`. BPt treats `category` dtype as categorical;
   `brainsig` also treats string and object columns as categorical. **Integer
   site or scanner codes are treated as numbers by both**, so cast them to
   `category` first.
2. De-mean the covariates using the training-fold means.
3. Fit `LinearRegression(fit_intercept=True)` of all features on the covariates.
4. Return `X - prediction + intercept`, so each feature keeps its training mean.

---

## 2. Signature map (Haufe transform)

| | `brain_signature` | `brainsig` |
|---|---|---|
| Model | Refit of the tuned pipeline on the whole training split (`signature_method="refit"`) | `NeuralSignature.fit()` → `model_` |
| X | Raw training-split features (`get_Xy(subjects="train")`), before scaling and residualization | `dataset.X_train[feature_cols]`, raw |
| Prediction | `predict_proba(X)[:, class index of 1]` = P(condition 1) | Same, via `classes_` |
| Formula | `cov(X, y_pred)` per feature (`haufe_transform`) | `NeuralSignature._haufe_transform` (identical) |
| Legacy | `signature_method="best_fold"` | `compute_haufe_features(ds, method="best_fold")` |

Positive weights mean a feature is higher in condition 1 than in condition 0.

**Sign fix.** Both projects once used `predict_proba(X)[:, 0]`
(P(condition 0)), which reversed the sign of every weight relative to the
signature scores. `brain_signature` fixed this in commit `2ef14d2`; `brainsig`
fixed it in 0.4.0. In `brainsig` the bug existed only on the unreleased 0.3.0
`harmonize` branch, so no released version produced reversed maps.

`brainsig` computes the map over numeric features only. `brain_signature`'s
features are all numeric.

---

## 3. Signature scores

Both define the score as

`P(condition 1 | condition-1 data) - P(condition 1 | condition-0 data)`.

| Source | `brain_signature` | `brainsig` |
|---|---|---|
| Refit (default) | `score_source="refit"`: every participant scored by the training-split refit (in-sample for training participants) | `get_signature_scores(ds, source="refit")` |
| Out-of-fold | `score_source="oof"`: each training participant scored by the fold model that held them out; test participants by the mean of the fold models' probabilities | `get_signature_scores(ds, source="oof")` |
| Split label | `split` column (`train`/`test`) | `split` column |

Because the outer folds are grouped, both of a subject's condition rows are
held out by the same fold, so out-of-fold scores are correctly paired.

The out-of-fold and refit scores can differ in scale. Folds that select strong
regularization (small `C`) produce probabilities near 0.5. Because the
Matthews correlation used to select hyperparameters ignores calibration,
this is common.

---

## 4. Not implemented in `brainsig`

### ICC (intraclass correlation)

`brain_signature` measures the reliability of signature scores between runs
and across timepoints with `pyrelimri.icc.sumsq_icc`. It fits separate run1
and run2 refits to score the runs for the run-to-run ICCs.

A port would add `src/brainsig/reliability.py` with `compute_run_icc()` and
`compute_timepoint_icc()`, with `pyrelimri` as an optional `reliability`
extra.

### Run scopes

`brain_signature` fits models on run-specific feature sets
(`_all_`, `_run1_`, `_run2_` column scopes). `brainsig` fits whatever feature
columns it is given, so a run-specific model is a separate
`NeuralSignatureDataset` built from that run's columns.

### Pooled timepoints

`brain_signature` can pool timepoints into one model (`pool_timepoints=True`),
with a participant's visits grouped together. In `brainsig`, pass each visit
as a row with the participant (or family) as `group_col` and a unique
`subject_id_col` per visit.

---

## 5. Verification against real data

To check agreement on ABCD data, reproduce one contrast (e.g. N-Back `2b-0b`
at baseline):

1. Load the same processed parquet files used by `brain_signature`.
2. Build `NeuralSignatureDataset` with the same covariates `brain_signature`
   residualizes (age, sex, site and scanner as `category`, task motion),
   `group_col` set to the family ID, `test_size=0.2`.
3. `cross_validate()` and `fit()`, then `compute_haufe_features()` and
   `get_signature_scores()`.
4. Compare with the signature exported by `brain_signature`.

Expected: high but not perfect correlation of Haufe maps and of scores. The
remaining differences come from the random search samples, and from the test
split, which uses a different random number generator.
