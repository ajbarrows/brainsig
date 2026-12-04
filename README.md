# brainsig

[![Latest PyPI Version](https://img.shields.io/pypi/v/brainsig.svg)](https://pypi.org/project/brainsig/)
[![Supported Python Versions](https://img.shields.io/pypi/pyversions/brainsig.svg)](https://pypi.org/project/brainsig/)
[![Tests](https://github.com/ajbarrows/brainsig/actions/workflows/test.yml/badge.svg)](https://github.com/ajbarrows/brainsig/actions/workflows/test.yml)
[![Documentation](https://readthedocs.org/projects/brainsig/badge/?version=latest)](https://brainsig.readthedocs.io/en/latest/?badge=latest)

`brainsig` computes **neural signatures** from task-based fMRI data. It trains an
elastic net classifier to tell two task conditions apart (for example, 2-back vs.
0-back), then gives you:

- a **signature score** for each subject: how much more the model's
  probability of condition 1 rises for that subject's condition-1 data than for
  their condition-0 data, `P(condition 1 | condition-1 data) - P(condition 1 | condition-0 data)`;
- a **signature map**: Haufe-transformed feature weights, where positive means a
  feature is higher in condition 1 than in condition 0.

It is a standalone scikit-learn version of the pipeline used for the ABCD Study
analyses in `brain_signature`. [COMPARISON.md](COMPARISON.md) maps each step
between the two.

## Installation

```bash
pip install brainsig
```

The example below uses the 0.4.0 API. Until 0.4.0 is on PyPI, install it from
GitHub:

```bash
pip install git+https://github.com/ajbarrows/brainsig.git
```

## Quick start

Prepare one DataFrame per condition, with one row per subject and the same
subjects and columns in both: brain features, covariates, a subject ID and,
optionally, a family ID.

```python
import pandas as pd
from brainsig import NeuralSignature, NeuralSignatureDataset

cond1 = pd.read_csv("condition1.csv")  # e.g. 2-back
cond0 = pd.read_csv("condition0.csv")  # e.g. 0-back
for df in (cond1, cond0):
    df["site"] = df["site"].astype("category")  # see "Covariates" below

ds = NeuralSignatureDataset(
    cond1,
    cond0,
    subject_id_col="subject_id",
    covariate_cols=["age", "sex", "site"],
    group_col="family_id",
    random_state=42,
)

sig = NeuralSignature(random_state=42)
cv_results = sig.cross_validate(ds)  # grouped nested cross-validation
sig.fit(ds)                          # refit on the whole training split

sig.get_cv_model_scores()            # per-fold MCC, ROC AUC, balanced accuracy
sig.get_model_scores(ds)             # performance on the held-out test split

weights = sig.compute_haufe_features(ds)  # signature map, one weight per feature
scores = sig.get_signature_scores(ds)     # one score per subject, with train/test split
```

## How it works

1. **Train/test split.** Subjects are split 80/20 by group, so all members of a
   family (or each subject, if `group_col` is not given) land on the same side
   with both of their condition rows.
2. **Model.** For each training set, a pipeline robust-scales the features
   (5th–95th percentile range), removes covariate effects by linear regression,
   and fits an elastic net logistic regression. Hyperparameters (`C`,
   `l1_ratio`, `class_weight`) are chosen by a random search over grouped inner
   folds.
3. **Evaluation.** `cross_validate` estimates performance with 5 grouped outer
   folds. The whole pipeline, including scaling and residualization, is refit
   in every fold.
4. **Signature.** `fit` refits the pipeline on all training subjects. The
   signature map is the covariance of each raw feature with the refit model's
   predicted probability of condition 1 (Haufe et al., 2014).
5. **Scores.** `get_signature_scores` scores every subject with the refit
   model (`source="refit"`, the default), or each training subject with the
   cross-validation model that held them out (`source="oof"`).

### Covariates

Covariates in `covariate_cols` are regressed out of the brain features inside
the pipeline; they are never used as predictors. Categorical covariates are
one-hot encoded. A column counts as categorical if its dtype is `category`,
string or object, so **convert site or scanner codes stored as integers to
`category`**, or they will be treated as numbers.

## Documentation

Full documentation: [brainsig.readthedocs.io](https://brainsig.readthedocs.io/en/latest/).
Changes between versions are listed in [CHANGELOG.md](CHANGELOG.md).

## Development

The project uses [Hatch](https://hatch.pypa.io/):

```bash
hatch run +py=3.10 test:run   # tests
hatch run style:check         # lint and docstring checks
hatch run docs:serve          # live documentation preview
```

## Reference

Haufe, S., Meinecke, F., Görgen, K., Dähne, S., Haynes, J.-D., Blankertz, B.,
& Bießmann, F. (2014). On the interpretation of weight vectors of linear models
in multivariate neuroimaging. *NeuroImage, 87*, 96–110.
https://doi.org/10.1016/j.neuroimage.2013.10.067

## Copyright

- Copyright © 2025 Tony Barrows.
- Free software distributed under the [MIT License](./LICENSE).
