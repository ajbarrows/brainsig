# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**brainsig** is a Python package for computing neural signatures from task-based fMRI data. It discriminates between two task conditions using elastic net regularized logistic regression and computes per-subject signature scores as the difference in predicted probabilities.

## Development Commands

This project uses **Hatch** for environment management and **UV** as the installer (see `pyproject.toml` for all environment definitions).

### Testing

```bash
hatch run +py=3.10 test:run                                              # run full test suite
hatch run +py=3.10 test:run tests/unit/test_model.py                     # run a single test file
hatch run +py=3.10 test:run -k "test_fit"                                # run tests matching a name
hatch run +py=3.10 test:run --cov=brainsig --cov-report=term-missing     # with coverage
```

### Linting and Formatting

```bash
hatch run style:check      # lint (ruff) + docstring check (pydoclint)
hatch run style:format     # auto-format with ruff
hatch run style:code       # ruff only
hatch run style:docstrings # pydoclint only
```

### Documentation

```bash
hatch run docs:build   # build HTML docs (Sphinx)
hatch run docs:serve   # live-reload docs server (watches src/brainsig)
```

### Other

```bash
hatch run build:check   # build wheel/sdist and verify with twine
hatch run audit:check   # dependency security audit with pip-audit
```

## Architecture

`brainsig` reproduces the neural signature pipeline of the `brain_signature` project (the reference implementation, built on BPt) in plain scikit-learn. `COMPARISON.md` maps each step between the two; keep it current when methods change.

Modules in `src/brainsig/`:

### `neural_dataset.py`: `NeuralSignatureDataset`
Wraps two DataFrames (condition 1 = positive class, condition 0 = negative class), one row per subject. Drops missing data, then splits subjects into train/test by **group** (`group_col`, e.g. family; default each subject) with `GroupShuffleSplit`. Holds the data **raw**: no scaling or residualization happens here. Exposes `X_train`/`X_test` (DataFrames: condition-1 rows then condition-0 rows, feature + covariate columns), `y_*`, `subjects_*`, `groups_*`, `condition1`/`condition0` (all subjects), `split`, `feature_cols`, `covariate_cols`.

### `model.py`: `NeuralSignature` (+ generic `ElasticNetClassifier`)
- **`NeuralSignature`** builds one pipeline per training set: `RobustScaler(quantile_range=(5, 95))` → `LinearResidualizer` (if covariates) → elastic net `LogisticRegression(saga, max_iter=100)`, tuned by `RandomizedSearchCV` (10 candidates, `C ~ LogUniform(1e-5, 1e5)`, `l1_ratio ~ U(0.01, 1)`, `class_weight ∈ {None, "balanced"}`, MCC, 3 grouped inner folds). `cross_validate()` runs 5 grouped outer folds; `fit()` refits on the whole training split. Signature score = `P(c1 | c1 data) - P(c1 | c0 data)`; `get_signature_scores(source="refit"|"oof")`. `compute_haufe_features()` = covariance of **raw** training features with the refit's P(condition 1) (look up the class-1 column via `classes_`; never `[:, 0]`).
- **`ElasticNetClassifier`**: multi-target classifier for preprocessed `Dataset` arrays, same search space, stratified folds.

### `residualizer.py`: `LinearResidualizer`
Port of BPt's `LinearResidualizer`: dummy codes categorical covariates (`drop="first"`), de-means covariates, returns `X - prediction + intercept`, drops covariate columns.

### `cv.py`
`GroupedKFold` (shuffled `KFold` over unique groups, as BPt) and `group_train_test_split`.

### `dataset.py`: `Dataset`
Generic tabular preprocessor (robust scaling, one-hot encoding, row-level split) for `ElasticNetClassifier`. Not used by `NeuralSignature`.

### Typical workflow

```python
ds = NeuralSignatureDataset(
    df_condition1, df_condition0, subject_id_col="subject_id",
    covariate_cols=["age", "sex", "site"], group_col="family_id",
)
sig = NeuralSignature()
sig.cross_validate(ds)        # grouped nested CV performance
sig.fit(ds)                   # refit on the training split
weights = sig.compute_haufe_features(ds)
scores = sig.get_signature_scores(ds)  # every subject, with train/test split
```

## Code Style

- **Ruff** with all rules enabled; line length 88. Per-file ignores are defined in `pyproject.toml` for `__init__.py`, tests, and scikit-learn convention overrides.
- **Docstrings**: NumPy style, validated by `pydoclint`. Parameters, types, and return sections are required.
- Pre-commit hooks enforce formatting before commits (`.pre-commit-config.yaml`).
