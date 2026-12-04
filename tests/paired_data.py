"""Synthetic paired-condition data for tests."""

import numpy as np
import pandas as pd


def make_paired_dfs(
    n_subjects: int = 120,
    n_features: int = 8,
    effect: float = 1.0,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Paired condition DataFrames in which roi0 rises and roi1 falls in condition 1.

    Pairs of subjects share a family. Every feature also depends on a
    categorical site covariate and a numeric age covariate.
    """
    rng = np.random.default_rng(seed)
    subjects = [f"sub-{i:03d}" for i in range(n_subjects)]
    families = [f"fam-{i // 2:03d}" for i in range(n_subjects)]
    site = pd.Categorical(rng.choice(["A", "B", "C"], n_subjects))
    age = rng.normal(10.0, 1.0, n_subjects)
    site_effect = pd.Series(site).map({"A": 0.0, "B": 2.0, "C": -2.0}).to_numpy()

    def condition(shift: float) -> pd.DataFrame:
        X = rng.normal(size=(n_subjects, n_features))
        X += site_effect.astype(float)[:, None] + 0.5 * age[:, None]
        X[:, 0] += shift
        X[:, 1] -= shift
        df = pd.DataFrame(X, columns=[f"roi{i}" for i in range(n_features)])
        return df.assign(subject_id=subjects, family=families, site=site, age=age)

    return condition(effect), condition(0.0)
