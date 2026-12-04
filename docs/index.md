# brainsig

## Overview

A package for computing "neural signatures" from fMRI data.

## Features

- **Paired-condition datasets**: missing-data handling and a train/test split that keeps families (or subjects) together
- **Elastic net signatures**: scaling, covariate residualization and an elastic net classifier, refit within every grouped cross-validation fold
- **Signature scores and maps**: per-subject scores (refit or out-of-fold) and Haufe-transformed feature weights

## Quick Start

```python
import pandas as pd
from brainsig import NeuralSignature, NeuralSignatureDataset

# One row per subject in each condition; same subjects and columns in both
cond1 = pd.read_csv("condition1.csv")
cond0 = pd.read_csv("condition0.csv")
for df in (cond1, cond0):
    df["site"] = df["site"].astype("category")  # dummy coded when residualizing

ds = NeuralSignatureDataset(
    cond1,
    cond0,
    subject_id_col="subject_id",
    covariate_cols=["age", "sex", "site"],
    group_col="family_id",
    random_state=42,
)

sig = NeuralSignature(random_state=42)
sig.cross_validate(ds)                # grouped nested CV
sig.fit(ds)                           # refit on the training split
print(sig.get_model_scores(ds))       # test-split performance

weights = sig.compute_haufe_features(ds)  # positive = higher in condition 1
scores = sig.get_signature_scores(ds)     # P(c1 | c1 data) - P(c1 | c0 data)
```

## API Reference

The API documentation is automatically generated from the source code docstrings.

```{toctree}
:maxdepth: 3
:caption: API Documentation

autoapi/brainsig/index
autoapi/brainsig/dataset/index
autoapi/brainsig/model/index
autoapi/brainsig/neural_dataset/index
autoapi/brainsig/residualizer/index
autoapi/brainsig/cv/index
```

## Copyright

- Copyright © 2025 Tony Barrows.
- Free software distributed under the MIT License.
