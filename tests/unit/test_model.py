"""Unit tests for ElasticNetClassifier and NeuralSignature classes."""

import numpy as np
import pandas as pd
import pytest

from brainsig.dataset import Dataset
from brainsig.model import ElasticNetClassifier

@pytest.fixture
def binary_dataset():
    """Create a binary classification dataset."""
    np.random.seed(42)
    n_samples = 100
    n_features = 10

    X = np.random.randn(n_samples, n_features)
    # Create separable classes
    y = (X[:, 0] + X[:, 1] > 0).astype(int)

    df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(n_features)])
    df["target"] = y

    return Dataset(df, target="target", test_size=0.2, random_state=42, verbose=False)


@pytest.fixture
def multiclass_dataset():
    """Create a multiclass classification dataset."""
    np.random.seed(42)
    n_samples = 150
    n_features = 8

    X = np.random.randn(n_samples, n_features)
    # Create 3 separable classes
    y = np.zeros(n_samples, dtype=int)
    y[X[:, 0] + X[:, 1] > 1] = 2
    y[(X[:, 0] + X[:, 1] <= 1) & (X[:, 0] + X[:, 1] > -1)] = 1

    df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(n_features)])
    df["target"] = y

    return Dataset(df, target="target", test_size=0.2, random_state=42, verbose=False)


class TestElasticNetClassifierInitialization:
    """Test ElasticNetClassifier initialization."""

    def test_default_initialization(self):
        """Defaults match brain_signature's BPt search."""
        classifier = ElasticNetClassifier()

        assert classifier.inner_folds == 3
        assert classifier.outer_folds == 5
        assert classifier.inner_scoring == "matthews_corrcoef"
        assert classifier.n_iter == 10
        assert classifier.c_range == (1e-5, 1e5)
        assert classifier.l1_ratio_range == (0.01, 1.0)
        assert classifier.class_weights == (None, "balanced")
        assert classifier.max_iter == 100
        assert classifier.n_jobs == -1
        assert classifier.random_state == 42

    def test_custom_parameters(self):
        """Test initialization with custom parameters."""
        classifier = ElasticNetClassifier(
            inner_folds=2,
            outer_folds=4,
            n_iter=3,
            c_range=(0.1, 10),
            l1_ratio_range=(0.5, 1.0),
            max_iter=500,
            random_state=123,
        )

        assert classifier.inner_folds == 2
        assert classifier.outer_folds == 4
        assert classifier.n_iter == 3
        assert classifier.c_range == (0.1, 10)
        assert classifier.l1_ratio_range == (0.5, 1.0)
        assert classifier.max_iter == 500
        assert classifier.random_state == 123

    def test_cv_scheme_initialization(self):
        """Test that CV schemes are properly initialized."""
        classifier = ElasticNetClassifier()

        assert classifier.inner_cv.n_splits == 3
        assert classifier.outer_cv.n_splits == 5

    def test_search_space(self):
        """The search samples C, l1_ratio and class_weight like BPt."""
        search = ElasticNetClassifier(n_iter=7).define_model()
        dists = search.param_distributions
        assert search.n_iter == 7
        assert dists["class_weight"] == [None, "balanced"]
        assert dists["C"].support() == (1e-5, 1e5)
        assert dists["l1_ratio"].support() == (0.01, 1.0)
        assert search.estimator.solver == "saga"
        assert search.estimator.max_iter == 100


class TestElasticNetClassifierFitting:
    """Test model fitting."""

    def test_fit_binary_classification(self, binary_dataset):
        """Test fitting on binary classification data."""
        classifier = ElasticNetClassifier(
            inner_folds=2, outer_folds=2, random_state=42
        )
        classifier.fit_model(binary_dataset)

        assert len(classifier.models) == 1
        assert len(classifier.target_names) == 1
        assert "target" in classifier.models

    def test_fit_stores_dataset(self, binary_dataset):
        """Test that dataset is stored when keep_dataset=True."""
        classifier = ElasticNetClassifier()
        classifier.fit_model(binary_dataset, keep_dataset=True)

        assert classifier.dataset is not None
        assert classifier.dataset == binary_dataset

    def test_fit_no_dataset_storage(self, binary_dataset):
        """Test that dataset is not stored when keep_dataset=False."""
        classifier = ElasticNetClassifier()
        classifier.fit_model(binary_dataset, keep_dataset=False)

        assert classifier.dataset is None

    def test_fitted_model_has_attributes(self, binary_dataset):
        """Test that fitted model has expected attributes."""
        classifier = ElasticNetClassifier(random_state=42)
        classifier.fit_model(binary_dataset)

        model = classifier.models["target"]
        assert hasattr(model, "coef_")
        assert hasattr(model, "intercept_")
        assert hasattr(model, "predict")
        assert hasattr(model, "predict_proba")


class TestElasticNetClassifierPrediction:
    """Test model prediction."""

    def test_predict_binary(self, binary_dataset):
        """Test prediction on binary classification."""
        classifier = ElasticNetClassifier(random_state=42)
        classifier.fit_model(binary_dataset)
        predictions = classifier.predict(binary_dataset)

        assert "target" in predictions
        assert "y_pred" in predictions["target"]
        assert "y_pred_proba" in predictions["target"]
        assert "y_true" in predictions["target"]

        # Check shapes
        assert len(predictions["target"]["y_pred"]) == len(binary_dataset.y_test)
        assert predictions["target"]["y_pred_proba"].shape[0] == len(
            binary_dataset.y_test
        )

    def test_prediction_values_valid(self, binary_dataset):
        """Test that predictions are valid."""
        classifier = ElasticNetClassifier(random_state=42)
        classifier.fit_model(binary_dataset)
        predictions = classifier.predict(binary_dataset)

        y_pred = predictions["target"]["y_pred"]
        y_proba = predictions["target"]["y_pred_proba"]

        # Predictions should be 0 or 1
        assert set(y_pred).issubset({0, 1})
        # Probabilities should sum to 1
        np.testing.assert_array_almost_equal(y_proba.sum(axis=1), 1.0)
        # Probabilities should be in [0, 1]
        assert (y_proba >= 0).all()
        assert (y_proba <= 1).all()


class TestElasticNetClassifierCrossValidation:
    """Test cross-validation."""

    def test_cross_validate_binary(self, binary_dataset):
        """Test cross-validation on binary data."""
        classifier = ElasticNetClassifier(
            inner_folds=2, outer_folds=2, random_state=42
        )
        cv_results = classifier.cross_validate(binary_dataset)

        assert "target" in cv_results
        assert "estimator" in cv_results["target"]
        assert "test_acc" in cv_results["target"]
        assert "test_f1" in cv_results["target"]
        assert "test_auc" in cv_results["target"]

    def test_cv_returns_estimators(self, binary_dataset):
        """Test that CV returns fitted estimators."""
        classifier = ElasticNetClassifier(
            inner_folds=2, outer_folds=3, random_state=42
        )
        cv_results = classifier.cross_validate(binary_dataset)

        estimators = cv_results["target"]["estimator"]
        assert len(estimators) == 3  # outer_folds
        assert all(hasattr(est, "coef_") for est in estimators)

    def test_cv_scores_shape(self, binary_dataset):
        """Test that CV scores have correct shape."""
        classifier = ElasticNetClassifier(
            inner_folds=2, outer_folds=3, random_state=42
        )
        cv_results = classifier.cross_validate(binary_dataset)

        assert len(cv_results["target"]["test_acc"]) == 3
        assert len(cv_results["target"]["test_f1"]) == 3
        assert len(cv_results["target"]["test_auc"]) == 3


class TestElasticNetClassifierCoefficients:
    """Test coefficient extraction."""

    def test_get_cv_coefs(self, binary_dataset):
        """Test getting coefficients from CV models."""
        classifier = ElasticNetClassifier(
            inner_folds=2, outer_folds=2, random_state=42
        )
        classifier.cross_validate(binary_dataset)
        coefs = classifier.get_cv_coefs(binary_dataset)

        assert isinstance(coefs, pd.DataFrame)
        assert "cv_fold" in coefs.index.names
        assert "target_variable" in coefs.index.names
        assert len(coefs) > 0

    def test_coefs_exponentiate(self, binary_dataset):
        """Test coefficient exponentiation (odds ratios)."""
        classifier = ElasticNetClassifier(
            inner_folds=2, outer_folds=2, random_state=42
        )
        classifier.cross_validate(binary_dataset)

        coefs_normal = classifier.get_cv_coefs(binary_dataset, exponentiate=False)
        coefs_exp = classifier.get_cv_coefs(binary_dataset, exponentiate=True)

        # Odds ratios are the exponentiated coefficients
        pd.testing.assert_frame_equal(coefs_exp, np.exp(coefs_normal))
        assert (coefs_exp > 0).all().all()




class TestElasticNetClassifierReports:
    """Score tables and ROC curves for binary and multiclass targets."""

    @pytest.fixture(params=["binary", "multiclass"])
    def fitted(self, request, binary_dataset, multiclass_dataset):
        dataset = {"binary": binary_dataset, "multiclass": multiclass_dataset}[
            request.param
        ]
        classifier = ElasticNetClassifier(
            inner_folds=2, outer_folds=3, n_iter=3, n_jobs=1, random_state=0,
        )
        classifier.fit_model(dataset)
        classifier.predict(dataset)
        classifier.cross_validate(dataset)
        return classifier, dataset

    def test_model_scores(self, fitted):
        classifier, dataset = fitted
        scores = classifier.get_model_scores(dataset)
        n_classes = len(np.unique(dataset.y_test))
        assert len(scores) == 3 * n_classes  # acc, f1, auc per class
        assert set(scores["metric"]) == {"acc", "f1", "auc"}
        assert (scores["partition"] == "test_holdout").all()
        assert scores["value"].between(0, 1).all()

    def test_cv_model_scores(self, fitted):
        classifier, dataset = fitted
        scores = classifier.get_cv_model_scores(dataset)
        assert set(scores["partition"]) == {"train", "test"}
        assert set(scores["metric"]) == {"acc", "f1", "auc"}
        assert set(scores["cv_fold"]) == {0, 1, 2}

    def test_roc_curve(self, fitted):
        classifier, dataset = fitted
        curve = classifier.get_roc_curve(dataset)
        n_classes = len(np.unique(dataset.y_test))
        expected_labels = n_classes - 1 if n_classes == 2 else n_classes
        assert curve["target_label"].nunique() == expected_labels
        assert curve["fpr"].between(0, 1).all()
        assert curve["tpr"].between(0, 1).all()

    def test_cv_roc_curves(self, fitted):
        classifier, dataset = fitted
        curves = classifier.get_cv_roc_curves(dataset)
        assert set(curves["cv_fold"]) == {0, 1, 2}
        assert set(curves["partition"]) == {"train", "test"}

    def test_reports_empty_before_fitting(self, binary_dataset):
        classifier = ElasticNetClassifier()
        assert classifier.get_model_scores(binary_dataset).empty
        assert classifier.get_roc_curve(binary_dataset).empty
        assert classifier.get_cv_model_scores(binary_dataset).empty
