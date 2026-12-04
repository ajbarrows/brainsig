"""Integration tests for the complete neural signature workflow."""

import numpy as np
import pandas as pd
import pytest
from paired_data import make_paired_dfs

from brainsig import NeuralSignature, NeuralSignatureDataset

def fast_sig() -> NeuralSignature:
    """NeuralSignature with a small search, for speed."""
    return NeuralSignature(
        inner_folds=2, outer_folds=3, n_iter=3, n_jobs=1, random_state=42,
    )


def build_dataset(cond1, cond0, **kwargs: object) -> NeuralSignatureDataset:
    """NeuralSignatureDataset with the shared test defaults."""
    params = {
        "subject_id_col": "subject_id",
        "covariate_cols": ["site", "age"],
        "group_col": "family",
        "random_state": 42,
        "verbose": False,
    }
    params.update(kwargs)
    return NeuralSignatureDataset(cond1, cond0, **params)


class TestEndToEnd:
    """The documented workflow, from DataFrames to scores and weights."""

    def test_full_workflow(self):
        cond1, cond0 = make_paired_dfs(n_subjects=160, seed=1)
        ds = build_dataset(cond1, cond0)
        sig = fast_sig()

        cv = sig.cross_validate(ds)
        sig.fit(ds)

        assert len(cv["estimator"]) == 3
        assert cv["test_auc"].mean() > 0.6
        assert sig.get_model_scores(ds).query("metric == 'auc'")["value"].item() > 0.6

        scores = sig.get_signature_scores(ds)
        assert len(scores) == len(ds.subject_ids)
        assert scores["signature_score"].mean() > 0

        oof = sig.get_signature_scores(ds, source="oof")
        assert oof["signature_score"].mean() > 0
        assert np.corrcoef(scores["signature_score"], oof["signature_score"])[0, 1] > 0

        haufe = sig.compute_haufe_features(ds)
        assert haufe.idxmax() == "roi0"
        assert haufe.idxmin() == "roi1"

    def test_covariate_only_signal_is_removed(self):
        """A feature that differs by condition only through a covariate gets ~0."""
        rng = np.random.default_rng(5)
        n = 200
        subjects = [f"s{i}" for i in range(n)]
        cov1 = rng.normal(size=n)
        cov0 = cov1 - 2.0  # covariate differs between conditions

        def frame(cov: np.ndarray, shift: float) -> pd.DataFrame:
            X = rng.normal(size=(n, 3))
            X[:, 0] += 3.0 * cov  # only covariate-driven
            X[:, 1] += shift
            columns = ["cov_driven", "true_signal", "noise"]
            return pd.DataFrame(X, columns=columns).assign(
                subject_id=subjects, motion=cov,
            )

        ds = NeuralSignatureDataset(
            frame(cov1, 1.0), frame(cov0, 0.0), subject_id_col="subject_id",
            covariate_cols=["motion"], random_state=0, verbose=False,
        )
        sig = fast_sig()
        sig.fit(ds)
        coefs = pd.Series(sig.model_[-1].coef_[0], index=ds.feature_cols)
        assert abs(coefs["true_signal"]) > 5 * abs(coefs["cov_driven"])


class TestScenarios:
    """Less typical inputs."""

    def test_no_covariates_no_groups(self):
        cond1, cond0 = make_paired_dfs(n_subjects=80, seed=2)
        ds = NeuralSignatureDataset(
            cond1.drop(columns=["site", "age", "family"]),
            cond0.drop(columns=["site", "age", "family"]),
            subject_id_col="subject_id", random_state=0, verbose=False,
        )
        sig = fast_sig()
        sig.cross_validate(ds)
        sig.fit(ds)
        assert len(sig.get_signature_scores(ds)) == 80

    def test_uninformative_data(self):
        cond1, cond0 = make_paired_dfs(n_subjects=80, effect=0.0, seed=3)
        ds = build_dataset(cond1, cond0)
        sig = fast_sig()
        sig.fit(ds)
        scores = sig.get_signature_scores(ds)
        assert not scores["signature_score"].isna().any()

    def test_categorical_feature(self):
        cond1, cond0 = make_paired_dfs(n_subjects=80, seed=4)
        rng = np.random.default_rng(4)
        cond1["strategy"] = rng.choice(["x", "y", "z"], len(cond1))
        cond0["strategy"] = rng.choice(["x", "y", "z"], len(cond0))
        ds = build_dataset(cond1, cond0)
        sig = fast_sig()
        sig.fit(ds)
        names = list(sig.model_[:-1].get_feature_names_out())
        assert any(name.startswith("strategy_") for name in names)
        # Haufe map covers numeric features only
        assert "strategy" not in sig.compute_haufe_features(ds).index

    def test_missing_data_drops_pairs(self):
        cond1, cond0 = make_paired_dfs(n_subjects=80, seed=5)
        cond1.loc[[0, 5], "roi2"] = np.nan
        ds = build_dataset(cond1, cond0)
        assert ds.dropped_summary["subjects_dropped"] == 2
        sig = fast_sig()
        sig.fit(ds)
        assert len(sig.get_signature_scores(ds)) == 78


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_parallel_search_matches_serial(n_jobs):
    cond1, cond0 = make_paired_dfs(n_subjects=60, seed=6)
    ds = build_dataset(cond1, cond0)
    sig = NeuralSignature(
        inner_folds=2, outer_folds=3, n_iter=3, n_jobs=n_jobs, random_state=1,
    )
    sig.fit(ds)
    reference = NeuralSignature(
        inner_folds=2, outer_folds=3, n_iter=3, n_jobs=1, random_state=1,
    )
    reference.fit(ds)
    assert sig.best_params_ == reference.best_params_
