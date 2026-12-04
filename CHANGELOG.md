# Changelog

All notable changes to `brainsig` are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/) (before 1.0.0, a minor version may
break the API).

## [0.4.0] - Unreleased

Brings the `NeuralSignature` pipeline into line with `brain_signature`, the
reference implementation. `COMPARISON.md` maps each step between the two.
This release changes the API.

### Fixed

- Haufe feature weights now use the probability of condition 1, looked up
  through `classes_`, instead of `predict_proba(...)[:, 0]`. The old code
  reversed the sign of every weight. This bug existed only on the unreleased
  0.3.0 branch.
- Cross-validation no longer splits a subject's two condition rows across
  folds. The outer and inner folds now keep each group together.
- Out-of-fold signature scores pair each subject's condition-1 and
  condition-0 predictions. `get_cv_signature_scores` paired rows from
  different subjects.
- Categorical covariates (such as site) are one-hot encoded before
  residualization, instead of being treated as numbers.
- Scaling and residualization are fit within each training fold, so
  cross-validation estimates no longer use information from held-out rows.

### Changed

- `NeuralSignatureDataset` holds raw data. `X_train`, `X_test`, `condition1`
  and `condition0` are DataFrames of feature and covariate columns. Scaling
  and residualization moved into the `NeuralSignature` pipeline.
- `NeuralSignatureDataset` splits train and test subjects by group with
  `GroupShuffleSplit`. The new `group_col` argument (for example, a family ID)
  groups subjects; by default each subject is its own group.
- `NeuralSignature` fits `RobustScaler(quantile_range=(5, 95))`, then
  `LinearResidualizer` (when there are covariates), then elastic net logistic
  regression, inside every fold.
- Hyperparameter search matches `brain_signature`: a random search of 10
  candidates over `C ~ LogUniform(1e-5, 1e5)`, `l1_ratio ~ Uniform(0.01, 1)`
  and `class_weight` in `{None, "balanced"}`, with 3 inner folds, Matthews
  correlation, and `saga` with `max_iter=100`. `ElasticNetClassifier` uses the
  same search. The `cs` and `l1_ratios` arguments are replaced by `c_range`,
  `l1_ratio_range`, `class_weights` and `n_iter`.
- `compute_haufe_features` uses the model refit on the whole training split
  and the raw (unscaled, unresidualized) training features. Pass
  `method="best_fold"` for the best outer-fold model instead.
- `LinearResidualizer` matches BPt's: it de-means covariates and adds the
  intercept back, so each feature keeps its training mean.
- The default outer-CV metrics of `NeuralSignature` are `mcc`, `auc` and
  `bacc` (previously `acc`, `f1` and `auc`).
- `NeuralSignature` no longer wraps `ElasticNetClassifier`. The refit model
  is `model_`, its hyperparameters `best_params_`, and the CV results
  `cv_results_`.
- `NeuralSignature` requires a `NeuralSignatureDataset`; the generic
  `Dataset` no longer works with it.
- `Dataset` scales numeric features with `RobustScaler(quantile_range=(5, 95))`.

### Added

- `get_signature_scores(dataset, source="refit" | "oof")`: scores every
  subject, with a `split` column.
- `brainsig.cv`: `GroupedKFold` and `group_train_test_split`.
- `scipy` and `joblib`, which `brainsig` imports directly, are now declared
  dependencies (both were already installed through scikit-learn).

### Development

- Removed unused dependencies: `ipykernel` (it was a required install
  dependency on `main` after 0.2.1, but no release included it), the
  `reliability` extra (`pyrelimri`), `sphinx-design`, `sphinx-copybutton`,
  `pytest-raises` and `pytest-xdist`. The `build` extra is gone; the hatch
  `build` and `audit` environments list `twine` and `pip-audit` directly.
- The test workflow runs on every pull request and push to `main`: ruff,
  pydoclint, a documentation build with warnings as errors, a package build
  check and a dependency audit, then the tests on Linux, macOS and Windows with
  Python 3.10 and 3.13. All of these pass.
- The release workflow runs the full test workflow before publishing, and
  stops if the release tag does not match the version in `pyproject.toml`.
- Removed the Codecov upload, which used Codecov's retired bash uploader.
- Every function signature is fully type-annotated, and docstring types match
  the annotations, as pydoclint now checks.
- Fixed `hatch run build:check` on hatch 1.10 and later.

### Removed

- `NeuralSignature.get_cv_signature_scores`; use
  `get_signature_scores(dataset, source="oof")`.
- `NeuralSignatureDataset`'s `preprocessor` argument and its `preprocessor`
  and `residualizer_` attributes.
- `NeuralSignature.classifier`.

## [0.3.0] - Not released

Developed on the `harmonize` branch and never tagged or merged; superseded by
0.4.0.

### Added

- `LinearResidualizer` and `covariate_cols` on `NeuralSignatureDataset`.
- Haufe transform: `get_best_cv_model`, `compute_haufe_features`.

### Changed

- `RobustScaler` instead of `StandardScaler`.

## [0.2.1] - 2026-02-20

### Added

- ROC curve methods, `save` and `load`.

### Changed

- `get_model_scores` split into full-dataset and cross-validation variants.

## [0.2.0] - 2026-02-17

### Added

- `NeuralSignatureDataset` for paired-condition data with a subject-level
  train/test split.

### Fixed

- Preprocessing is fit on the training split only.

## [0.1.0-beta] - 2025-11-05

First release: `Dataset`, `ElasticNetClassifier` and `NeuralSignature`.

[0.4.0]: https://github.com/ajbarrows/brainsig/compare/v0.2.1...match-brain-signature
[0.2.1]: https://github.com/ajbarrows/brainsig/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/ajbarrows/brainsig/compare/v0.1.0-beta...v0.2.0
[0.1.0-beta]: https://github.com/ajbarrows/brainsig/releases/tag/v0.1.0-beta
