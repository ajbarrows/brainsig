"""Unit tests for NeuralSignature (the brain_signature pipeline)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from brainsig.model import NeuralSignature
from brainsig.neural_dataset import NeuralSignatureDataset
from brainsig.residualizer import LinearResidualizer


def small_sig(**kwargs) -> NeuralSignature:
    """Fast NeuralSignature for tests."""
    params = {
        "inner_folds": 2,
        "outer_folds": 3,
        "n_iter": 3,
        "n_jobs": 1,
        "random_state": 0,
    }
    params.update(kwargs)
    return NeuralSignature(**params)


class TestDefaults:
    """Defaults reproduce brain_signature's BPt configuration."""

    def test_search_defaults(self):
        sig = NeuralSignature()
        assert sig.inner_folds == 3
        assert sig.outer_folds == 5
        assert sig.n_iter == 10
        assert sig.inner_scoring == "matthews_corrcoef"
        assert sig.c_range == (1e-5, 1e5)
        assert sig.l1_ratio_range == (0.01, 1.0)
        assert sig.class_weights == (None, "balanced")
        assert sig.max_iter == 100

    def test_outer_scoring_defaults(self):
        assert NeuralSignature().outer_scoring == {
            "mcc": "matthews_corrcoef",
            "auc": "roc_auc",
            "bacc": "balanced_accuracy",
        }

    def test_unfitted_state(self):
        sig = NeuralSignature()
        assert sig.model_ is None
        assert sig.cv_results_ is None
        assert sig.signature_scores is None


class TestPipeline:
    """The pipeline scales, then residualizes, then classifies."""

    def test_step_order(self, neural_dataset):
        pipe = NeuralSignature().build_pipeline(neural_dataset)
        assert list(pipe.named_steps) == ["preprocess", "residualize", "classifier"]

    def test_robust_scaler_range(self, neural_dataset):
        pipe = NeuralSignature().build_pipeline(neural_dataset)
        scaler = pipe.named_steps["preprocess"].transformers[0][1]
        assert scaler.quantile_range == (5.0, 95.0)

    def test_residualizer_uses_covariates(self, neural_dataset):
        pipe = NeuralSignature().build_pipeline(neural_dataset)
        resid = pipe.named_steps["residualize"]
        assert isinstance(resid, LinearResidualizer)
        assert resid.covariate_cols == ["site", "age"]

    def test_no_residualizer_without_covariates(self, paired_dfs_cov):
        cond1, cond0 = paired_dfs_cov
        ds = NeuralSignatureDataset(
            cond1.drop(columns=["site", "age"]),
            cond0.drop(columns=["site", "age"]),
            subject_id_col="subject_id", random_state=0, verbose=False,
        )
        pipe = NeuralSignature().build_pipeline(ds)
        assert pipe.named_steps["residualize"] == "passthrough"

    def test_covariates_are_not_predictors(self, fitted):
        sig, ds = fitted
        names = list(sig.model_[:-1].get_feature_names_out())
        assert names == ds.feature_cols
        assert sig.model_[-1].coef_.shape == (1, len(ds.feature_cols))


class TestFit:
    """fit() refits on the training split and predicts the test split."""

    def test_model_is_pipeline(self, fitted):
        sig, _ = fitted
        assert isinstance(sig.model_, Pipeline)
        assert set(sig.best_params_) == {
            "classifier__C", "classifier__l1_ratio", "classifier__class_weight",
        }

    def test_test_predictions(self, fitted):
        sig, ds = fitted
        assert len(sig.predictions_["y_pred_proba"]) == len(ds.y_test)
        np.testing.assert_array_equal(sig.predictions_["y_true"], ds.y_test)

    def test_model_scores(self, fitted):
        sig, ds = fitted
        scores = sig.get_model_scores(ds)
        assert set(scores["metric"]) == {"mcc", "auc", "bacc"}
        assert (scores["partition"] == "test_holdout").all()
        auc = scores.loc[scores["metric"] == "auc", "value"].item()
        assert auc > 0.6

    def test_roc_curve(self, fitted):
        sig, _ = fitted
        curve = sig.get_roc_curve()
        assert {"fpr", "tpr", "threshold"} <= set(curve.columns)


class TestCrossValidate:
    """Outer and inner CV keep groups (and subjects' paired rows) together."""

    def test_outer_folds_group_disjoint(self, fitted):
        sig, ds = fitted
        for train, test in zip(
            sig.cv_results_["indices"]["train"],
            sig.cv_results_["indices"]["test"],
            strict=True,
        ):
            assert not set(ds.groups_train[train]) & set(ds.groups_train[test])
            assert not set(ds.subjects_train[train]) & set(ds.subjects_train[test])

    def test_folds_cover_training_rows(self, fitted):
        sig, ds = fitted
        test_rows = np.concatenate(sig.cv_results_["indices"]["test"])
        np.testing.assert_array_equal(np.sort(test_rows), np.arange(len(ds.y_train)))

    def test_results_structure(self, fitted):
        sig, _ = fitted
        res = sig.cv_results_
        assert len(res["estimator"]) == 3
        assert len(res["best_params"]) == 3
        for partition in ("train", "test"):
            for metric in ("mcc", "auc", "bacc"):
                assert res[f"{partition}_{metric}"].shape == (3,)

    def test_cv_model_scores(self, fitted):
        sig, _ = fitted
        scores = sig.get_cv_model_scores()
        assert set(scores.columns) == {"cv_fold", "value", "partition", "metric"}
        assert set(scores["partition"]) == {"train", "test"}

    def test_cv_roc_curves(self, fitted):
        sig, ds = fitted
        curves = sig.get_cv_roc_curves(ds)
        assert set(curves["cv_fold"]) == {0, 1, 2}

    def test_coefficients(self, fitted):
        sig, ds = fitted
        coefs = sig.get_coefficients()
        assert coefs.index.name == "cv_fold"
        assert list(coefs.columns) == ds.feature_cols
        assert (sig.get_coefficients(exponentiate=True) > 0).all().all()

    def test_requires_cv(self, neural_dataset):
        sig = small_sig()
        for method in (sig.get_cv_model_scores, sig.get_coefficients):
            with pytest.raises(ValueError, match="cross_validate"):
                method()
        with pytest.raises(ValueError, match="cross_validate"):
            sig.get_best_cv_model()

    def test_best_cv_model(self, fitted):
        sig, _ = fitted
        est, train_idx = sig.get_best_cv_model(metric="auc")
        best = int(np.argmax(sig.cv_results_["test_auc"]))
        assert est is sig.cv_results_["estimator"][best]
        np.testing.assert_array_equal(
            train_idx, sig.cv_results_["indices"]["train"][best],
        )

    def test_best_cv_model_invalid_metric(self, fitted):
        sig, _ = fitted
        with pytest.raises(ValueError, match="not found"):
            sig.get_best_cv_model(metric="nonexistent")


class TestSignatureScores:
    """Signature scores are P(c1 | c1 data) - P(c1 | c0 data), paired by subject."""

    def test_refit_scores_every_subject(self, fitted):
        sig, ds = fitted
        scores = sig.get_signature_scores(ds)
        np.testing.assert_array_equal(scores["subject_id"], ds.subject_ids)
        np.testing.assert_array_equal(scores["split"], ds.split)
        np.testing.assert_allclose(
            scores["signature_score"],
            scores["condition1_prob"] - scores["condition0_prob"],
        )
        assert scores["signature_score"].mean() > 0

    def test_refit_matches_manual(self, fitted):
        sig, ds = fitted
        cols = ds.feature_cols + ds.covariate_cols
        expected = (
            sig.model_.predict_proba(ds.condition1[cols])[:, 1]
            - sig.model_.predict_proba(ds.condition0[cols])[:, 1]
        )
        scores = sig.get_signature_scores(ds, source="refit")
        np.testing.assert_allclose(scores["signature_score"], expected)

    def test_oof_uses_held_out_fold_model(self, fitted):
        sig, ds = fitted
        scores = sig.get_signature_scores(ds, source="oof").set_index("subject_id")
        cols = ds.feature_cols + ds.covariate_cols
        subject_pos = {s: i for i, s in enumerate(ds.subject_ids)}
        for est, test in zip(
            sig.cv_results_["estimator"],
            sig.cv_results_["indices"]["test"],
            strict=True,
        ):
            subject = ds.subjects_train[test][0]
            i = subject_pos[subject]
            expected = (
                est.predict_proba(ds.condition1[cols].iloc[[i]])[0, 1]
                - est.predict_proba(ds.condition0[cols].iloc[[i]])[0, 1]
            )
            assert scores.loc[subject, "signature_score"] == pytest.approx(expected)

    def test_oof_test_subjects_use_fold_mean(self, fitted):
        sig, ds = fitted
        scores = sig.get_signature_scores(ds, source="oof")
        cols = ds.feature_cols + ds.covariate_cols
        i = int(np.flatnonzero(ds.split == "test")[0])
        p1 = np.mean([
            est.predict_proba(ds.condition1[cols].iloc[[i]])[0, 1]
            for est in sig.cv_results_["estimator"]
        ])
        assert scores["condition1_prob"].iloc[i] == pytest.approx(p1)

    def test_invalid_source(self, fitted):
        sig, ds = fitted
        with pytest.raises(ValueError, match="source"):
            sig.get_signature_scores(ds, source="bogus")

    def test_compute_signature_scores_on_new_data(self, fitted):
        sig, ds = fitted
        new1 = ds.condition1.iloc[:5]
        new0 = ds.condition0.iloc[:5]
        ids = [f"new-{i}" for i in range(5)]
        scores = sig.compute_signature_scores(new1, new0, subject_ids=ids)
        assert list(scores["subject_id"]) == ids
        assert sig.signature_scores is scores

    def test_errors(self, fitted):
        sig, ds = fitted
        with pytest.raises(ValueError, match="Data shapes must match"):
            sig.compute_signature_scores(ds.condition1.iloc[:5], ds.condition0.iloc[:4])
        with pytest.raises(ValueError, match="Number of subject_ids"):
            sig.compute_signature_scores(
                ds.condition1.iloc[:5], ds.condition0.iloc[:5], subject_ids=["a"],
            )
        with pytest.raises(ValueError, match="Model must be fitted"):
            small_sig().compute_signature_scores(ds.condition1, ds.condition0)


class TestHaufe:
    """Haufe map: refit model, raw training features, P(condition 1)."""

    def test_transform_is_covariance(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(200, 6))
        y = rng.normal(size=200)
        expected = ((X - X.mean(0)) * (y - y.mean())[:, None]).mean(0)
        np.testing.assert_allclose(NeuralSignature._haufe_transform(X, y), expected)

    def test_transform_chunked_matches_full(self):
        rng = np.random.default_rng(1)
        X = rng.normal(loc=1000.0, size=(80, 13))
        y = rng.normal(size=80)
        np.testing.assert_allclose(
            NeuralSignature._haufe_transform(X, y, chunk_size=4),
            NeuralSignature._haufe_transform(X, y, chunk_size=100),
        )

    def test_points_toward_condition_1(self, fitted):
        sig, ds = fitted
        haufe = sig.compute_haufe_features(ds)
        assert haufe["roi0"] > 0
        assert haufe["roi1"] < 0

    def test_refit_on_raw_training_features(self, fitted):
        sig, ds = fitted
        cols = ds.feature_cols + ds.covariate_cols
        y_pred = sig.model_.predict_proba(ds.X_train[cols])[:, 1]
        raw = ds.X_train[ds.feature_cols].to_numpy(dtype=float)
        expected = NeuralSignature._haufe_transform(raw, y_pred)
        haufe = sig.compute_haufe_features(ds)
        assert list(haufe.index) == ds.feature_cols
        np.testing.assert_allclose(haufe.to_numpy(), expected)

    def test_best_fold_method(self, fitted):
        sig, ds = fitted
        est, train_idx = sig.get_best_cv_model(metric="auc")
        cols = ds.feature_cols + ds.covariate_cols
        X = ds.X_train[cols].iloc[train_idx]
        expected = NeuralSignature._haufe_transform(
            X[ds.feature_cols].to_numpy(dtype=float), est.predict_proba(X)[:, 1],
        )
        haufe = sig.compute_haufe_features(ds, method="best_fold")
        np.testing.assert_allclose(haufe.to_numpy(), expected)

    def test_invalid_method(self, fitted):
        sig, ds = fitted
        with pytest.raises(ValueError, match="method"):
            sig.compute_haufe_features(ds, method="bogus")

    def test_requires_fit(self, neural_dataset):
        with pytest.raises(ValueError, match="fit"):
            small_sig().compute_haufe_features(neural_dataset)


class TestPersistence:
    """save() / load() round trip."""

    def test_round_trip(self, fitted, tmp_path):
        sig, ds = fitted
        path = tmp_path / "sig.joblib"
        sig.save(path)
        loaded = NeuralSignature.load(path)
        pd.testing.assert_frame_equal(
            loaded.get_signature_scores(ds), sig.get_signature_scores(ds),
        )
